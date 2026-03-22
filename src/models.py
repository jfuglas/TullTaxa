"""Pydantic models for structured LLM classification output."""

from typing import Literal

from pydantic import BaseModel


class ClassificationChoice(BaseModel):
    """A classification choice at one level of the tariff hierarchy."""

    code: str
    description: str
    reasoning: str
    confidence: Literal["high", "medium", "low"]
    alternative: str | None = None


class ClassificationStep(BaseModel):
    """One step in the hierarchical traversal."""

    level_name: str
    chosen: ClassificationChoice
    num_alternatives: int
    prompt_sent: str = ""
    raw_response: str = ""


class ClassificationResult(BaseModel):
    """Complete classification result with path through the tree."""

    product_description: str
    path: list[ClassificationStep]
    final_code: str
    final_description: str
    is_valid: bool
    api_calls: int
    estimated_cost_usd: float
    top3_selection_prompt: str = ""
    top3_selection_response: str = ""
