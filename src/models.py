"""Pydantic models for structured LLM classification output."""

from typing import Literal

from pydantic import BaseModel


class ClassificationChoice(BaseModel):
    """A single classification choice at one level of the tariff hierarchy.

    Produced by parsing the LLM's structured response (CODE/REASONING/CONFIDENCE/ALTERNATIVE).
    The `description` field is filled from the graph after LLM selection, not by the LLM itself.
    """

    code: str                                      # Selected HS/CN/Taric code
    description: str                               # Filled from graph node after selection
    reasoning: str                                 # LLM's 1-2 sentence justification
    confidence: Literal["high", "medium", "low"]   # LLM's self-assessed confidence
    alternative: str | None = None                 # Next-best code if uncertain


class ClassificationStep(BaseModel):
    """One step in the hierarchical traversal (section → chapter → ... → leaf).

    Stores the full prompt and raw LLM response for traceability and debugging.
    """

    level_name: str                   # E.g. "Chapter (2-digit)"
    chosen: ClassificationChoice      # The selected code at this level
    num_alternatives: int             # How many options were presented
    prompt_sent: str = ""             # Full user prompt sent to the LLM
    raw_response: str = ""            # Raw text response from the LLM
    bti_matches: list[dict] = []     # BTI references used as RAG context


class ClassificationResult(BaseModel):
    """Complete classification result with the full path through the tariff tree.

    The top3_selection_prompt/response fields are only populated when using
    the top-3 flow (classify_product_top3), not the single-path flow.
    """

    product_description: str            # Original input text
    path: list[ClassificationStep]      # Each step from section to leaf
    final_code: str                     # Leaf code (most specific)
    final_description: str              # Description of the leaf code
    is_valid: bool                      # Whether the code exists in the graph
    api_calls: int                      # Total API calls for this result
    top3_selection_prompt: str = ""     # Prompt used for top-3 section selection
    top3_selection_response: str = ""   # Raw response from top-3 selection
    bti_matches_top3: list[dict] = []  # BTI matches used in top-3 selection
