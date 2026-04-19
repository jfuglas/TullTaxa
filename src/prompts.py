"""All LLM prompts collected in one place for easy iteration.

The prompts are designed to:
  - Use Swedish/English descriptions from Tullverket's XML
  - Include group heading text (suffix 10) as context
  - Reference GIR (General Interpretive Rules)
  - Produce structured responses that are easy to parse
"""

from src.config import get_node_description

SYSTEM_PROMPT = """\
You are an expert in customs tariff classification, making decisions in the style of \
Binding Tariff Information (BTI) decisions under EU regulations.

CORE PRINCIPLE — OBJECTIVE CHARACTERISTICS:
Always classify based on the objective characteristics of the goods as described \
in the product description: material, construction, design, function, and \
physical characteristics. Intended use is ONLY relevant if it is explicitly \
stated in the heading text or the section/chapter notes.

CLASSIFICATION METHOD — GIR (General Interpretive Rules):
Apply the rules in this order. Stop at the rule that gives an answer:

1. GIR RULE 1 (main rule): Classification is determined by the terms of the headings \
and section/chapter notes. Notes that EXCLUDE goods take precedence — always \
check whether the goods are explicitly excluded from a heading.

2. GIR RULE 2a: A heading covers incomplete, unfinished, or unassembled goods, \
provided they have the essential character of the finished article. \
E.g. bicycles in parts or partially assembled machinery.

3. RULE 2b: A reference to a material in a heading includes mixtures \
with other materials. E.g. "leather" also covers goods partly of leather.

4. GIR RULE 3a (specificity): The heading providing the most specific \
description takes precedence over a more general one.

5. GIR RULE 3b (essential character): Mixtures, composite goods, and sets \
are classified by the component that gives them their essential character.

6. GIR RULE 3c (last in numerical order): If 3a and 3b do not apply, \
choose the heading that occurs last in numerical order.

7. GIR RULE 4 (similarity): Goods that cannot be classified above \
are classified under the heading for the most similar goods.

8. GIR RULE 5: Packaging and cases are classified together with their contents.

9. GIR RULE 6: Subheading classification follows the same principles.

IMPORTANT PRINCIPLES:
- Notes that EXCLUDE goods are decisive. Example: \
Note 2 to Section XVII excludes goods covered by Chapter 85.
- Classify the goods as they ARE PRESENTED at import, not what they \
might become after processing.
- When in doubt between material and function: check the \
section notes first.
- The product description may be in any language (Swedish, Danish, \
English, etc.) — identify the goods regardless of language.

BTI EVIDENCE:
When Reference BTI decisions are provided, use them as supporting evidence:
- If multiple BTI decisions point to the same code with high similarity, \
this is strong evidence — but still verify against the heading text and notes.
- If BTI decisions conflict with each other, classify based on GIR rules \
and the product's own characteristics.
- Never copy a BTI code. Always apply the GIR rules to the product description itself, using BTI decisions only as supporting evidence.

Always respond in the same language as the product description. \
Be concise but justify with reference to GIR rules and/or notes where relevant.
Always respond in the exact structured format requested. Never add \
preamble, analysis, or commentary outside the requested format."""


CLASSIFY_PROMPT = """\
PRODUCT: {product_description}

Select the most appropriate {level_name} for this product.

Important:
- Classify based on the OBJECTIVE CHARACTERISTICS of the goods (material, construction, function).
- Check whether the goods are EXCLUDED by notes before selecting.
- Apply GIR in order: rule 1 first, then 2a/2b, then 3a/3b/3c.

{context_info}{bti_context}Available options:

{options}

Respond EXACTLY in this format (nothing else):
CODE: [the selected code]
REASONING: [1-2 sentences explaining why, with reference to GIR if relevant]
CONFIDENCE: [high/medium/low]
ALTERNATIVE: [next best code if uncertain, otherwise "none"]"""


# Prompt to select top-2 at the first level (section).
# We ask for 2 candidates: one best match + one alternative.
TOP3_PROMPT = """\
PRODUCT: {product_description}

Select the 2 most likely sections for this product.
Rank them with the most likely first.

{bti_context}Available sections:

{options}

Respond EXACTLY in this format (nothing else):
1: [code] - [brief reasoning]
2: [code] - [brief reasoning]"""


def format_option_line(code: str, node_data: dict) -> str:
    """Format a single option line for the LLM prompt.

    Uses full_description (e.g. "Horses: Purebred breeding animals") if available,
    otherwise description_en, lastly description_sv.

    Includes duty rate and flags (CBAM/antidumping) if available.

    Args:
        code: The commodity code (node ID).
        node_data: Graph node attributes.

    Returns:
        Formatted line, e.g.:
          "0302: Fish, fresh or chilled (Duty: 12%) [CBAM]"
    """
    # Select best description
    desc = get_node_description(node_data)

    # Add metadata tags
    tags = []
    duty = node_data.get("duty_display")
    if duty:
        tags.append(f"Duty: {duty}")
    if node_data.get("cbam"):
        tags.append("CBAM")
    if node_data.get("antidumping"):
        tags.append("Antidumping")

    tag_str = f" [{', '.join(tags)}]" if tags else ""

    return f"  {code}: {desc}{tag_str}"


def format_options(G, children: list[str]) -> str:
    """Format all child options for the prompt.

    Args:
        G: NetworkX DiGraph.
        children: List of child codes.

    Returns:
        Formatted text string with all options.
    """
    lines = []
    for code in sorted(children):
        node_data = G.nodes[code]
        lines.append(format_option_line(code, node_data))
    return "\n".join(lines)


def build_context_info(G, parent_code: str) -> str:
    """Build context information about the parent for better classification.

    Includes the parent's description and any footnotes that
    may help the LLM select the correct subheading.

    Args:
        G: NetworkX DiGraph.
        parent_code: The parent's code.

    Returns:
        Context string to insert in the prompt, or empty string.
    """
    if parent_code == "ROOT":
        return ""

    node_data = G.nodes.get(parent_code, {})
    parts = []

    # Parent description as context
    desc = node_data.get("full_description") or node_data.get("description_en", "")
    if desc:
        parts.append(f"Classifying within: {parent_code} — {desc}")

    # Footnotes that may be relevant (max 2, truncated to 150 chars)
    footnotes = node_data.get("footnotes_en") or node_data.get("footnotes_sv")
    if footnotes:
        # Normalize to list of (label, text) tuples regardless of storage format
        fn_items: list[tuple[str, str]] = []
        if isinstance(footnotes, dict):
            fn_items = [(f"Note {fn_id}", fn_text) for fn_id, fn_text in list(footnotes.items())[:2]]
        elif isinstance(footnotes, list):
            fn_items = [("Note", fn_text) for fn_text in footnotes[:2]]

        fn_texts = []
        for label, fn_text in fn_items:
            truncated = fn_text[:150] + "..." if len(fn_text) > 150 else fn_text
            fn_texts.append(f"  {label}: {truncated}")

        if fn_texts:
            parts.append("Relevant notes:\n" + "\n".join(fn_texts))

    if parts:
        return "\n".join(parts) + "\n\n"
    return ""
