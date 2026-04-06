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


# ── PDF extraction models ──────────────────────────────────────


class ExtractedProduct(BaseModel):
    """A single product extracted from a PDF document (invoice, packing list).

    All fields except `description` are optional — not every invoice
    includes quantity, price, or origin information. The `selected` flag
    controls whether this product is included in batch classification.
    """

    description: str                    # Product description text (required)
    quantity: float | None = None       # Quantity
    unit: str | None = None             # Unit of measure (kg, pcs, m, etc.)
    unit_price: float | None = None     # Price per unit
    currency: str | None = None         # ISO currency code (EUR, USD, etc.)
    total_value: float | None = None    # Line total value
    origin_country: str | None = None   # Country of origin
    selected: bool = True               # Whether user selected for classification


class DocumentMetadata(BaseModel):
    """Metadata about the uploaded PDF and the extraction API call."""

    filename: str
    page_count: int | None = None
    file_size_bytes: int
    extraction_model: str               # e.g. "claude-sonnet-4-6"
    extraction_time_s: float
    input_tokens: int = 0
    output_tokens: int = 0


class ExtractionResult(BaseModel):
    """Complete result of PDF product extraction.

    On success: `products` is populated, `error` is None.
    On failure: `products` is empty, `error` describes what went wrong.
    """

    products: list[ExtractedProduct]
    metadata: DocumentMetadata
    raw_response: str = ""              # Raw LLM response for debugging
    error: str | None = None            # Error message if extraction failed


# ── PDF extraction context (for MongoDB logging) ──────────────


class ExtractionContext(BaseModel):
    """PDF extraction context attached to each classification session.

    When a product is classified from a PDF batch, this context links the
    classification session back to the source PDF extraction. Stored as
    the ``pdf_extraction`` field in each ``classification_logs`` document.

    For single-product mode (no PDF), this is not created — the field
    is ``None`` in the MongoDB document.
    """

    extraction_id: str                  # UUID linking to pdf_extractions collection
    filename: str                       # Original PDF filename
    product_index: int                  # 0-based position in the extraction
    extraction_model: str               # e.g. "claude-sonnet-4-6"
    extraction_tokens: dict             # {"input": int, "output": int}
    extraction_latency_s: float         # Extraction API call duration
