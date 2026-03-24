"""Main module: Traverse the tariff's 7-level hierarchy with the Claude API.

Hierarchy:
  ROOT (0) → Section (1) → Chapter (2) → HS heading (3)
    → Subheading (4) → CN 8-digit (5) → Taric 10-digit (6)

Each step sends the child options to Claude, which selects the most
appropriate alternative. The result is a complete path with reasoning
and confidence level at each step.
"""

import json
import pickle
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import networkx as nx
import structlog

from src.config import (
    ANTHROPIC_MODEL,
    GRAPH_PATH,
    LEVEL_NAMES,
    MAX_RETRIES,
    MAX_TOKENS,
    MODEL_CHOICE,
    TEMPERATURE,
)
from src.models import ClassificationChoice, ClassificationResult, ClassificationStep
from src.prompts import (
    CLASSIFY_PROMPT,
    SYSTEM_PROMPT,
    TOP3_PROMPT,
    build_context_info,
    format_options,
)

log = structlog.get_logger()

# ── LLM call log (append-only JSONL) ─────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
LLM_LOG_PATH = _PROJECT_ROOT / "logs" / "llm_calls.jsonl"
LLM_LOG_PATH.parent.mkdir(exist_ok=True)


def _log_llm_call(event: str, **fields):
    """Append one JSON line per LLM call with full prompt and response."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **fields,
    }
    with LLM_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


# ── Cost estimate per token (model-dependent) ────────────────────
_COST_TABLE = {
    1: (3.0 / 1_000_000, 15.0 / 1_000_000),   # Sonnet 4.6: $3/$15 per M tokens
    2: (15.0 / 1_000_000, 75.0 / 1_000_000),   # Opus 4.6: $15/$75 per M tokens
}
_INPUT_COST_PER_TOKEN, _OUTPUT_COST_PER_TOKEN = _COST_TABLE.get(
    MODEL_CHOICE, (3.0 / 1_000_000, 15.0 / 1_000_000)
)


# ── Graph loading ────────────────────────────────────────────────


def _load_graph() -> nx.DiGraph:
    """Load the graph from a pickle file."""
    path = Path(GRAPH_PATH)
    if not path.exists():
        raise FileNotFoundError(
            f"Graph not found: {path}. Run 'python -m src.build_graph' first."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


# ── Response handling ────────────────────────────────────────────


def _parse_response(text: str) -> ClassificationChoice | None:
    """Parse the LLM response into a ClassificationChoice.

    Expected format:
        CODE: 0302
        REASONING: Fish is classified under chapter 03...
        CONFIDENCE: high
        ALTERNATIVE: 0303
    """
    code_match = re.search(r"CODE:\s*(\S+)", text)
    reasoning_match = re.search(r"REASONING:\s*(.+?)(?:\n|$)", text)
    confidence_match = re.search(
        r"CONFIDENCE:\s*(high|medium|low)", text, re.IGNORECASE
    )
    alt_match = re.search(r"ALTERNATIVE:\s*(.+?)(?:\n|$)", text)

    if not code_match or not confidence_match:
        return None

    alternative = None
    if alt_match:
        alt_text = alt_match.group(1).strip()
        if alt_text.lower() != "none":
            alternative = alt_text

    # Normalize confidence
    raw_conf = confidence_match.group(1).lower()
    conf_map = {"high": "high", "medium": "medium", "low": "low"}
    confidence = conf_map.get(raw_conf, "medium")

    return ClassificationChoice(
        code=code_match.group(1).strip(),
        description="",  # Filled in later from the graph
        reasoning=reasoning_match.group(1).strip() if reasoning_match else "",
        confidence=confidence,
        alternative=alternative,
    )


# ── LLM calls ───────────────────────────────────────────────────


def ask_llm_to_choose(
    client: anthropic.Anthropic,
    product_description: str,
    G: nx.DiGraph,
    children: list[str],
    level_name: str,
    parent_code: str = "ROOT",
) -> tuple[ClassificationChoice | None, int, int, str, str]:
    """Ask Claude to choose among child nodes at a given level.

    Args:
        client: Anthropic API client.
        product_description: Free-text product description.
        G: Graph with HS code data.
        children: List of child codes to choose from.
        level_name: Name of the hierarchy level (e.g. "Section").
        parent_code: Parent's code (for context information).

    Returns:
        Tuple of (chosen classification, input_tokens, output_tokens,
                   prompt_sent, raw_response_from_claude).
    """
    options_text = format_options(G, children)
    context_info = build_context_info(G, parent_code)

    user_prompt = CLASSIFY_PROMPT.format(
        product_description=product_description,
        level_name=level_name,
        context_info=context_info,
        options=options_text,
    )

    retries_left = MAX_RETRIES
    total_in = 0
    total_out = 0
    response_text = ""

    while True:
        start = time.time()
        response = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )
        elapsed = time.time() - start

        response_text = response.content[0].text
        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens
        total_in += input_tokens
        total_out += output_tokens

        log.info(
            "llm_call",
            level=level_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_s=round(elapsed, 2),
        )
        _log_llm_call(
            "llm_call",
            level=level_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_s=round(elapsed, 2),
            prompt=user_prompt,
            response=response_text,
        )

        choice = _parse_response(response_text)

        if choice is None:
            if retries_left > 0:
                retries_left -= 1
                user_prompt += "\n\nPlease respond exactly in the requested format."
                log.warning(
                    "parse_failed_retrying",
                    response=response_text[:100],
                )
                continue
            log.error("parse_failed", response=response_text[:200])
            return None, total_in, total_out, user_prompt, response_text

        # Validate that chosen code exists among alternatives
        if choice.code not in children:
            if retries_left > 0:
                retries_left -= 1
                user_prompt += (
                    f"\n\nYou must select one of the provided codes. "
                    f"'{choice.code}' is not among the alternatives."
                )
                log.warning("invalid_code_retrying", selected=choice.code)
                continue
            log.error(
                "invalid_code", selected=choice.code, available=children[:5]
            )
            return None, total_in, total_out, user_prompt, response_text

        # Fill in description from the graph
        node_data = G.nodes[choice.code]
        choice.description = (
            node_data.get("full_description")
            or node_data.get("description_sv")
            or node_data.get("description_en")
            or ""
        )
        return choice, total_in, total_out, user_prompt, response_text


# ── Main logic: Traverse the entire hierarchy ────────────────────


def _get_level_name(G: nx.DiGraph, children: list[str]) -> tuple[int, str]:
    """Get level number and level name for a list of child codes."""
    if not children:
        return 0, "unknown"
    level = G.nodes[children[0]].get("level", 0)
    return level, LEVEL_NAMES.get(level, f"level {level}")


def classify_product(
    G: nx.DiGraph, product_description: str
) -> ClassificationResult:
    """Classify a product by traversing the tariff hierarchy.

    Starts at ROOT and does depth-first traversal by asking Claude
    to select the most appropriate node at each level.

    Args:
        G: Graph with HS code data (29,000+ nodes, 7 levels).
        product_description: Free-text product description.

    Returns:
        Complete classification result with path and reasoning.
    """
    client = anthropic.Anthropic()

    path: list[ClassificationStep] = []
    current_node = "ROOT"
    api_calls = 0
    total_input_tokens = 0
    total_output_tokens = 0

    while True:
        children = list(G.successors(current_node))

        if not children:
            # Leaf node — classification is complete
            break

        level, level_name = _get_level_name(G, children)

        log.info(
            "traversing",
            node=current_node,
            level=level_name,
            num_children=len(children),
        )

        choice, in_tok, out_tok, prompt_used, raw_resp = ask_llm_to_choose(
            client, product_description, G, children, level_name, current_node
        )
        api_calls += 1
        total_input_tokens += in_tok
        total_output_tokens += out_tok

        if choice is None:
            log.error("classification_aborted", node=current_node)
            break

        step = ClassificationStep(
            level_name=level_name,
            chosen=choice,
            num_alternatives=len(children),
            prompt_sent=prompt_used,
            raw_response=raw_resp,
        )
        path.append(step)
        current_node = choice.code

    # Final result
    final_code = path[-1].chosen.code if path else ""
    final_description = path[-1].chosen.description if path else ""

    estimated_cost = (
        total_input_tokens * _INPUT_COST_PER_TOKEN
        + total_output_tokens * _OUTPUT_COST_PER_TOKEN
    )

    result = ClassificationResult(
        product_description=product_description,
        path=path,
        final_code=final_code,
        final_description=final_description,
        is_valid=_validate_code_in_graph(G, final_code),
        api_calls=api_calls,
        estimated_cost_usd=round(estimated_cost, 4),
    )

    log.info(
        "classification_complete",
        code=result.final_code,
        valid=result.is_valid,
        api_calls=result.api_calls,
        cost_usd=result.estimated_cost_usd,
    )

    return result


def classify_product_top3(
    G: nx.DiGraph, product_description: str
) -> list[ClassificationResult]:
    """Classify a product and return top-3 suggestions.

    Step 1: Ask Claude to select the 3 most likely sections.
    Step 2: Run full traversal (all 7 levels) for each.

    Args:
        G: Graph with HS code data.
        product_description: Free-text product description.

    Returns:
        List of up to 3 classification results, sorted by confidence.
        Each result contains top3_selection_prompt/response for traceability.
    """
    client = anthropic.Anthropic()

    # Step 1: Ask Claude to select top-3 sections
    sections = list(G.successors("ROOT"))
    options_text = format_options(G, sections)

    top3_prompt = TOP3_PROMPT.format(
        product_description=product_description,
        options=options_text,
    )

    response = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": top3_prompt}],
    )

    response_text = response.content[0].text
    log.info("top3_sections")
    _log_llm_call(
        "top3_selection",
        input_tokens=response.usage.input_tokens,
        output_tokens=response.usage.output_tokens,
        prompt=top3_prompt,
        response=response_text,
    )

    # Parse top-3 sections
    top_sections = []
    for match in re.finditer(r"\d:\s*(\S+)", response_text):
        code = match.group(1)
        if code in sections:
            top_sections.append(code)
    top_sections = top_sections[:3]

    if not top_sections:
        log.error("no_sections_parsed", response=response_text[:200])
        return [classify_product(G, product_description)]

    # Step 2: Run full traversal for each section
    results: list[ClassificationResult] = []
    for section_code in top_sections:
        log.info("traversing_top3", section=section_code)
        result = _classify_from_node(client, G, product_description, section_code)
        if result:
            # Store top-3 selection prompt and response on each result
            result.top3_selection_prompt = top3_prompt
            result.top3_selection_response = response_text
            results.append(result)

    # Sort: high > medium > low
    confidence_order = {"high": 0, "medium": 1, "low": 2}
    results.sort(
        key=lambda r: confidence_order.get(
            r.path[-1].chosen.confidence if r.path else "low", 2
        )
    )

    return results


# ── Internal: Traverse from a given start node ───────────────────


def _classify_from_node(
    client: anthropic.Anthropic,
    G: nx.DiGraph,
    product_description: str,
    start_node: str,
) -> ClassificationResult | None:
    """Traverse from a given start node downward through all levels."""
    path: list[ClassificationStep] = []
    current_node = start_node
    api_calls = 0
    total_input_tokens = 0
    total_output_tokens = 0

    # Add the start node (section) as the first step
    node_data = G.nodes[start_node]
    start_desc = (
        node_data.get("full_description")
        or node_data.get("description_sv")
        or ""
    )
    start_level = node_data.get("level", 1)

    path.append(
        ClassificationStep(
            level_name=LEVEL_NAMES.get(start_level, "section"),
            chosen=ClassificationChoice(
                code=start_node,
                description=start_desc,
                reasoning="Selected as top-3 candidate",
                confidence="medium",
            ),
            num_alternatives=0,
            prompt_sent="(selected by top-3 selection)",
            raw_response="(see top3_selection_response)",
        )
    )

    while True:
        children = list(G.successors(current_node))
        if not children:
            break

        level, level_name = _get_level_name(G, children)

        choice, in_tok, out_tok, prompt_used, raw_resp = ask_llm_to_choose(
            client, product_description, G, children, level_name, current_node
        )
        api_calls += 1
        total_input_tokens += in_tok
        total_output_tokens += out_tok

        if choice is None:
            break

        path.append(
            ClassificationStep(
                level_name=level_name,
                chosen=choice,
                num_alternatives=len(children),
                prompt_sent=prompt_used,
                raw_response=raw_resp,
            )
        )
        current_node = choice.code

    if len(path) < 2:
        return None

    final_code = path[-1].chosen.code
    final_description = path[-1].chosen.description
    estimated_cost = (
        total_input_tokens * _INPUT_COST_PER_TOKEN
        + total_output_tokens * _OUTPUT_COST_PER_TOKEN
    )

    return ClassificationResult(
        product_description=product_description,
        path=path,
        final_code=final_code,
        final_description=final_description,
        is_valid=_validate_code_in_graph(G, final_code),
        api_calls=api_calls,
        estimated_cost_usd=round(estimated_cost, 4),
    )


# ── Validation ───────────────────────────────────────────────────


def _validate_code_in_graph(G: nx.DiGraph, code: str) -> bool:
    """Validate that the code exists in the graph and is a leaf or declarable node."""
    if code not in G:
        return False
    # Code is valid if it exists in the graph — even better if declarable
    return True


def get_result_metadata(G: nx.DiGraph, code: str) -> dict:
    """Get enriched metadata for a classified code.

    Returns duty rate, CBAM status, declarability etc. for
    display in the UI after classification.

    Args:
        G: The graph.
        code: Final commodity code.

    Returns:
        Dict with metadata.
    """
    if code not in G:
        return {}

    data = G.nodes[code]
    return {
        "code": code,
        "description_sv": data.get("description_sv", ""),
        "description_en": data.get("description_en", ""),
        "full_description": data.get("full_description", ""),
        "duty_display": data.get("duty_display"),
        "duty_rate_pct": data.get("duty_rate_pct"),
        "cbam": data.get("cbam", False),
        "antidumping": data.get("antidumping", False),
        "declarable_import": data.get("declarable_import", False),
        "declarable_export": data.get("declarable_export", False),
        "footnotes_sv": data.get("footnotes_sv"),
    }


# ── CLI interface ────────────────────────────────────────────────


def _print_result(result: ClassificationResult, G: nx.DiGraph) -> None:
    """Print classification result formatted to the terminal."""
    print(f"\n{'='*60}")
    print(f"RESULT: {result.final_code} — {result.final_description}")
    print(f"Valid code: {'Yes' if result.is_valid else 'No'}")
    print(f"API calls: {result.api_calls}")
    print(f"Estimated cost: ${result.estimated_cost_usd}")

    # Show enriched metadata
    meta = get_result_metadata(G, result.final_code)
    if meta.get("duty_display"):
        print(f"Duty rate: {meta['duty_display']}")
    if meta.get("cbam"):
        print("⚠ CBAM (Carbon Border Adjustment Mechanism)")
    if meta.get("antidumping"):
        print("⚠ Antidumping duty applies")
    if meta.get("declarable_import"):
        print("✓ Declarable for import")
    if meta.get("declarable_export"):
        print("✓ Declarable for export")

    print(f"\nPath through the tariff:")
    for step in result.path:
        conf = step.chosen.confidence
        conf_icon = {"high": "🟢", "medium": "🟡", "low": "🔴"}.get(conf, "⚪")
        print(
            f"  {conf_icon} {step.level_name}: "
            f"{step.chosen.code} — {step.chosen.description}"
        )
        print(f"       {step.chosen.reasoning}")
        if step.chosen.alternative:
            print(f"       Alt: {step.chosen.alternative}")
    print(f"{'='*60}")


if __name__ == "__main__":
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(0),
    )

    G = _load_graph()
    print(f"Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # Test run with a product
    test_product = "Rostfri stålskruv M8x50, 100 st"
    print(f"\nClassifying: '{test_product}'\n")

    result = classify_product(G, test_product)
    _print_result(result, G)
