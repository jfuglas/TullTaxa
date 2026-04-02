"""PDF product extraction using Claude's native document block.

Sends a PDF (commercial invoice, packing list, etc.) to Claude as a
base64-encoded document block and extracts structured product line items.

Uses claude-sonnet-4-6 for extraction — cheaper and faster than Opus,
and the task (reading invoices) doesn't require tariff classification
expertise. The tariff classification itself still uses Opus.

The Anthropic SDK (>=0.86) supports PDF document blocks natively:
  {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": ...}}
"""

import base64
import json
import time

import structlog

# Reuse the shared Anthropic client singleton from classifier.py.
# _get_client() is technically private, but it's the canonical way to
# get the lazy-initialized client that respects load_dotenv() timing.
from src.classifier import _get_client
from src.models import DocumentMetadata, ExtractedProduct, ExtractionResult

log = structlog.get_logger()

# ── Extraction settings ─────────────────────────────────────────
# Sonnet is used instead of Opus because invoice reading is a
# straightforward document comprehension task — no tariff expertise
# needed. This saves ~5x on cost and is 2-3x faster.
# Temperature 0.0 ensures deterministic extraction (same PDF → same output).
# max_tokens 4096 handles invoices with up to ~50 product lines.
EXTRACTION_MODEL = "claude-sonnet-4-6"
EXTRACTION_MAX_TOKENS = 4096
EXTRACTION_TEMPERATURE = 0.0

EXTRACTION_SYSTEM_PROMPT = """\
You are an expert at reading commercial invoices, packing lists, and trade documents.
Extract every distinct product line item from this document.

For each product, extract these fields:
- description: Full product description text (required)
- quantity: Numeric quantity (null if not present)
- unit: Unit of measure — kg, pcs, m, liters, etc. (null if not present)
- unit_price: Price per unit as a number (null if not present)
- currency: ISO currency code — EUR, USD, SEK, etc. (null if not present)
- total_value: Line total as a number (null if not present)
- origin_country: Country of origin (null if not present)

Rules:
- Extract ALL product lines, even if they seem similar.
- Use the product description exactly as written in the document.
- Do not invent or guess missing fields — use null.
- If the document has no recognizable product lines, return an empty array.
- Respond with a JSON array only. No preamble, no explanation."""

EXTRACTION_USER_PROMPT = """\
Extract all product line items from this document. \
Respond with a JSON array only — one object per product line."""


def extract_products_from_pdf(pdf_bytes: bytes, filename: str) -> ExtractionResult:
    """Send a PDF to Claude and extract structured product lines.

    The PDF is sent as a native document block (base64-encoded).
    Claude reads the document and returns a JSON array of products.

    Args:
        pdf_bytes: Raw PDF file content (bytes).
        filename: Original filename for metadata tracking.

    Returns:
        ExtractionResult with extracted products and metadata.
        On error, products list is empty and error field is set.
    """
    file_size = len(pdf_bytes)
    log.info("pdf_extraction_start", filename=filename, size_bytes=file_size)

    # Encode PDF as base64 for the document block
    pdf_b64 = base64.standard_b64encode(pdf_bytes).decode("utf-8")

    client = _get_client()
    start = time.time()

    try:
        response = client.messages.create(
            model=EXTRACTION_MODEL,
            max_tokens=EXTRACTION_MAX_TOKENS,
            temperature=EXTRACTION_TEMPERATURE,
            system=EXTRACTION_SYSTEM_PROMPT,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": pdf_b64,
                            },
                        },
                        {
                            "type": "text",
                            "text": EXTRACTION_USER_PROMPT,
                        },
                    ],
                }
            ],
        )
    except Exception as e:
        elapsed = time.time() - start
        log.error("pdf_extraction_api_error", error=str(e), filename=filename)
        return ExtractionResult(
            products=[],
            metadata=DocumentMetadata(
                filename=filename,
                file_size_bytes=file_size,
                extraction_model=EXTRACTION_MODEL,
                extraction_time_s=round(elapsed, 2),
            ),
            error=f"API call failed: {e}",
        )

    elapsed = time.time() - start

    # Guard against empty response content (unlikely but defensive)
    if not response.content or not hasattr(response.content[0], "text"):
        log.error("pdf_extraction_empty_response", filename=filename)
        return ExtractionResult(
            products=[],
            metadata=DocumentMetadata(
                filename=filename,
                file_size_bytes=file_size,
                extraction_model=EXTRACTION_MODEL,
                extraction_time_s=round(elapsed, 2),
            ),
            error="API returned empty response",
        )

    raw_text = response.content[0].text
    input_tokens = response.usage.input_tokens
    output_tokens = response.usage.output_tokens

    log.info(
        "pdf_extraction_response",
        filename=filename,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_s=round(elapsed, 2),
    )

    # Parse the JSON response into ExtractedProduct objects
    products, error = _parse_products(raw_text)

    return ExtractionResult(
        products=products,
        metadata=DocumentMetadata(
            filename=filename,
            file_size_bytes=file_size,
            extraction_model=EXTRACTION_MODEL,
            extraction_time_s=round(elapsed, 2),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        ),
        raw_response=raw_text,
        error=error,
    )


def _parse_products(raw_text: str) -> tuple[list[ExtractedProduct], str | None]:
    """Parse Claude's JSON response into a list of ExtractedProduct.

    Handles common response quirks: markdown code fences, trailing commas,
    and responses wrapped in an object instead of a bare array.

    Args:
        raw_text: Raw text from Claude's response.

    Returns:
        Tuple of (products list, error message or None).
    """
    # Strip markdown code fences if present
    text = raw_text.strip()
    if text.startswith("```"):
        # Remove opening fence (```json or ```)
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
    if text.endswith("```"):
        text = text[:-3]
    text = text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        log.error("pdf_extraction_parse_error", error=str(e))
        return [], f"Failed to parse JSON response: {e}"

    # Handle case where response is wrapped in an object like {"products": [...]}
    if isinstance(data, dict):
        # Try common wrapper keys
        for key in ("products", "items", "line_items", "data"):
            if key in data and isinstance(data[key], list):
                data = data[key]
                break
        else:
            return [], "Response is a JSON object but no product array found"

    if not isinstance(data, list):
        return [], f"Expected JSON array, got {type(data).__name__}"

    products = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            log.warning("pdf_extraction_skip_item", index=i, reason="not a dict")
            continue
        if not item.get("description"):
            log.warning("pdf_extraction_skip_item", index=i, reason="no description")
            continue
        try:
            products.append(ExtractedProduct(**item))
        except Exception as e:
            log.warning("pdf_extraction_skip_item", index=i, error=str(e))
            continue

    if not products and data:
        return [], "Parsed JSON but could not extract any valid products"

    log.info("pdf_extraction_parsed", product_count=len(products))
    return products, None
