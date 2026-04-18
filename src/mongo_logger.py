"""Session-scoped MongoDB classification logger.

Logs the complete classification session to MongoDB Atlas as a single
atomic document. This includes every prompt sent to Claude, every
response received, token counts, latencies, and RAG matches used.

**Why a single document?** Each classification session produces one
top-2 selection + up to 2 traversals (each with 5-6 LLM calls). By
accumulating all data in memory and writing once at the end, we get:
  - Atomic writes: no partial/orphaned records if something crashes
  - Simple queries: one document = one classification session
  - Low write overhead: single insert_one() instead of 15+ writes

**Collection**: tulltaxa.classification_logs
**Indexes**: session_id (unique), timestamp, results_summary.final_code,
             product_description (text) — created by scripts/create_log_indexes.py

**Graceful degradation**: If MongoDB is unavailable, finalize_session()
logs a warning and the classification result is still returned to the
user. The JSONL log in logs/llm_calls.jsonl serves as a local fallback.

**Document schema** (simplified):
  {
    session_id:          UUID string
    timestamp:           UTC datetime
    product_description: input text
    product_embedding:   [float x 1024] (for future analytics)
    model:               e.g. "claude-opus-4-6"
    temperature:         e.g. 0.1
    pdf_extraction:      { extraction_id, filename, product_index, tokens, ... } or None
    top3_selection:      { prompt, response, parsed_sections, tokens, bti_matches }
    traversals:          [ { section_code, steps: [...], final_code } ]
    results_summary:     [ { rank, final_code, confidence, is_valid } ]
    totals:              { api_calls, total_time_s, tokens, rag_queries }
  }

**PDF storage**: Uploaded PDFs are stored in the ``pdf_extractions`` collection
as BSON Binary. Each classification session linked to a PDF includes the
extraction metadata in its ``pdf_extraction`` field, and pushes its session_id
back to the PDF document's ``classification_session_ids`` array.
"""

import uuid
import time
from datetime import datetime, timezone

import structlog

log = structlog.get_logger()

# Reuse the MongoDB connection singleton from rag.py to avoid
# creating a second connection to the same Atlas cluster.
from src.rag import _get_mongo_collection, MONGO_DB

LOG_COLLECTION = "classification_logs"
PDF_COLLECTION = "pdf_extractions"


class MongoSessionLogger:
    """Accumulates classification data in memory, writes to MongoDB at session end.

    Usage flow (called by classifier.py):
      1. __init__()           — creates the session document skeleton
      2. set_embedding()      — stores the Voyage AI embedding + metadata
      3. log_top3_selection() — logs the initial section selection step
      4. For each section traversal:
         a. start_traversal() — returns an index for this traversal
         b. log_step()        — called once per tree level (chapter, HS4, etc.)
         c. finalize_traversal() — sets the final code for this traversal
      5. finalize_session()   — writes the complete document to MongoDB
    """

    def __init__(
        self,
        product_description: str,
        model: str,
        temperature: float,
        extraction_context: dict | None = None,
    ):
        """Initialize a new session logger.

        Args:
            product_description: The product text being classified.
            model: Anthropic model name (e.g. "claude-opus-4-6").
            temperature: LLM temperature setting (e.g. 0.1).
            extraction_context: Optional dict with PDF extraction metadata.
                When present, links this classification session to a PDF
                extraction in the ``pdf_extractions`` collection. Keys:
                extraction_id, filename, product_index, extraction_model,
                extraction_tokens, extraction_latency_s.
                None for single-product mode (no PDF).
        """
        self.session_id = str(uuid.uuid4())
        self.start_time = time.time()
        # Store extraction_id for the back-link update after session write
        self.extraction_id = (
            extraction_context.get("extraction_id") if extraction_context else None
        )
        self.doc = {
            "session_id": self.session_id,
            "timestamp": datetime.now(timezone.utc),
            "product_description": product_description,
            "product_embedding": None,  # Set by set_embedding()
            "model": model,
            "temperature": temperature,
            "pdf_extraction": extraction_context,  # None for single-product mode
            "rag_embedding": None,      # Voyage AI call metadata
            "top3_selection": None,     # Set by log_top3_selection()
            "traversals": [],           # Appended by start_traversal()
            "results_summary": [],      # Set by finalize_session()
            "totals": {
                "api_calls": 0,
                "total_time_s": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "rag_queries": 0,
                "rag_matches_used": 0,
                "voyage_embedding_calls": 0,
            },
        }

    def set_embedding(self, embedding: list[float] | None, latency_s: float, model: str):
        """Store the product embedding and Voyage AI call metadata.

        The embedding itself is stored for future analytics (e.g. clustering
        classified products). The latency and model info help track API performance.

        Args:
            embedding: 1024-dim vector, or None if Voyage AI was unavailable.
            latency_s: Time taken for the embedding API call.
            model: Voyage AI model name (e.g. "voyage-3-large").
        """
        self.doc["product_embedding"] = embedding
        self.doc["rag_embedding"] = {
            "latency_s": round(latency_s, 3),
            "model": model,
            "dimensions": len(embedding) if embedding else 0,
        }
        if embedding:
            self.doc["totals"]["voyage_embedding_calls"] = 1

    def log_top3_selection(
        self,
        prompt: str,
        response: str,
        parsed_sections: list[str],
        input_tokens: int,
        output_tokens: int,
        latency_s: float,
        bti_matches: list[dict],
    ):
        """Log the top-2 section selection step (first LLM call).

        This is the initial call where Claude picks the 2 most likely
        sections from the 21 available. The prompt includes BTI context
        from RAG (if available) to guide section selection.

        Args:
            prompt: Full prompt text sent to Claude.
            response: Raw response text from Claude.
            parsed_sections: List of section codes parsed from response (e.g. ["XV", "XVI", "XIII"]).
            input_tokens: Tokens in the prompt.
            output_tokens: Tokens in the response.
            latency_s: API call duration in seconds.
            bti_matches: BTI matches injected as RAG context (may be empty).
        """
        self.doc["top3_selection"] = {
            "timestamp": datetime.now(timezone.utc),
            "prompt": prompt,
            "response": response,
            "parsed_sections": parsed_sections,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_s": round(latency_s, 2),
            "bti_matches": _clean_bti_matches(bti_matches),
        }
        self.doc["totals"]["api_calls"] += 1
        self.doc["totals"]["total_input_tokens"] += input_tokens
        self.doc["totals"]["total_output_tokens"] += output_tokens
        self.doc["totals"]["rag_queries"] += 1 if bti_matches else 0
        self.doc["totals"]["rag_matches_used"] += len(bti_matches)

    def start_traversal(self, section_code: str) -> int:
        """Start a new section traversal. Returns the traversal index.

        Called once per section (up to 2 times for top-2 flow).
        The returned index is used to identify this traversal in
        subsequent log_step() and finalize_traversal() calls.

        Args:
            section_code: Section being traversed (e.g. "XV").

        Returns:
            Zero-based index into the traversals array.
        """
        traversal = {
            "section_code": section_code,
            "steps": [],
            "final_code": None,
            "final_description": None,
            "is_valid": False,
            "api_calls": 0,
        }
        self.doc["traversals"].append(traversal)
        return len(self.doc["traversals"]) - 1

    def log_step(
        self,
        traversal_idx: int,
        level_name: str,
        level_number: int,
        parent_code: str,
        options_presented: list[str],
        prompt: str,
        response: str,
        parsed_choice: dict | None,
        input_tokens: int,
        output_tokens: int,
        latency_s: float,
        bti_matches: list[dict],
    ):
        """Log one tree traversal step (one LLM call at one hierarchy level).

        Called for each level traversed: chapter → HS heading → subheading → CN8 → Taric10.
        Stores the full prompt, response, parsed choice, and any BTI matches
        used as RAG context at this level.

        Args:
            traversal_idx: Index returned by start_traversal().
            level_name: Human-readable level (e.g. "Chapter (2-digit)").
            level_number: Numeric level (2=chapter, 3=HS4, 4=HS6, 5=CN8, 6=Taric10).
            parent_code: Code of the parent node being expanded.
            options_presented: List of child codes Claude chose from.
            prompt: Full prompt sent to Claude.
            response: Raw response from Claude.
            parsed_choice: Dict with code, description, reasoning, confidence, alternative.
            input_tokens: Tokens in the prompt.
            output_tokens: Tokens in the response.
            latency_s: API call duration in seconds.
            bti_matches: BTI matches injected as RAG context at this level.
        """
        step = {
            "level_name": level_name,
            "level_number": level_number,
            "parent_code": parent_code,
            "timestamp": datetime.now(timezone.utc),
            "options_presented": options_presented,
            "prompt": prompt,
            "response": response,
            "parsed": parsed_choice,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_s": round(latency_s, 2),
            "bti_matches": _clean_bti_matches(bti_matches),
        }
        self.doc["traversals"][traversal_idx]["steps"].append(step)
        self.doc["traversals"][traversal_idx]["api_calls"] += 1
        self.doc["totals"]["api_calls"] += 1
        self.doc["totals"]["total_input_tokens"] += input_tokens
        self.doc["totals"]["total_output_tokens"] += output_tokens
        if bti_matches:
            self.doc["totals"]["rag_queries"] += 1
            self.doc["totals"]["rag_matches_used"] += len(bti_matches)

    def finalize_traversal(
        self, traversal_idx: int, final_code: str, final_description: str, is_valid: bool
    ):
        """Mark a traversal as complete with its final classification result.

        Args:
            traversal_idx: Index returned by start_traversal().
            final_code: The leaf code reached (e.g. "7318155198").
            final_description: Description of the leaf code.
            is_valid: Whether the code exists in the tariff graph.
        """
        t = self.doc["traversals"][traversal_idx]
        t["final_code"] = final_code
        t["final_description"] = final_description
        t["is_valid"] = is_valid

    def finalize_session(self, results_summary: list[dict]):
        """Write the complete session document to MongoDB.

        This is the only write operation — everything else is in-memory.
        If MongoDB is unavailable, the error is logged as a warning and
        the classification result is still returned to the user.

        Args:
            results_summary: List of dicts with rank, final_code, confidence, is_valid
                for each of the top-2 results (sorted by confidence).
        """
        self.doc["totals"]["total_time_s"] = round(time.time() - self.start_time, 2)
        self.doc["results_summary"] = results_summary

        try:
            collection = _get_mongo_collection(LOG_COLLECTION)
            collection.insert_one(self.doc)
            log.info("session_logged", session_id=self.session_id)
        except Exception as e:
            log.warning("session_log_failed", error=str(e), session_id=self.session_id)
            return  # Skip back-link if the session itself failed to write

        # Push this session_id back to the pdf_extractions document
        # so we can query "which classifications came from this PDF?"
        # Non-critical: if this fails, the forward link (classification →
        # PDF) still works, and back-links can be rebuilt by querying
        # classification_logs by extraction_id.
        if self.extraction_id:
            self._update_pdf_extraction_backlink()

    def _update_pdf_extraction_backlink(self):
        """Push this session's ID onto the PDF extraction's back-link array.

        Appends ``self.session_id`` to the ``classification_session_ids``
        array in the ``pdf_extractions`` document identified by
        ``self.extraction_id``.  Failure is non-critical and only logged.
        """
        try:
            pdf_col = _get_mongo_collection(PDF_COLLECTION)
            pdf_col.update_one(
                {"extraction_id": self.extraction_id},
                {"$push": {"classification_session_ids": self.session_id}},
            )
        except Exception as e:
            log.warning(
                "pdf_backlink_failed",
                error=str(e),
                extraction_id=self.extraction_id,
                session_id=self.session_id,
            )


# ── PDF extraction persistence ─────────────────────────────────


def save_pdf_extraction(
    extraction_id: str,
    pdf_bytes: bytes,
    extraction_result,
) -> None:
    """Store a PDF and its extraction metadata in MongoDB.

    Creates one document in the ``pdf_extractions`` collection.  The raw
    PDF is stored as ``bson.Binary`` (no base64 overhead, no GridFS needed
    — trade invoices are well under MongoDB's 16 MB document limit).

    The ``classification_session_ids`` array starts empty and is populated
    incrementally by :meth:`MongoSessionLogger._update_pdf_extraction_backlink`
    as products from this extraction are classified.

    Args:
        extraction_id: UUID string that will be shared with child
            ``classification_logs`` documents via ``pdf_extraction.extraction_id``.
        pdf_bytes: Raw PDF file content.
        extraction_result: An ``ExtractionResult`` instance from
            :func:`src.pdf_extractor.extract_products_from_pdf`.

    Raises:
        No exceptions — failures are logged as warnings and swallowed
        so that classification can proceed even if storage fails.
    """
    # Lazy import to avoid circular dependency:
    # mongo_logger → pdf_extractor → classifier → mongo_logger
    from src.pdf_extractor import EXTRACTION_SYSTEM_PROMPT, EXTRACTION_USER_PROMPT
    from bson import Binary

    meta = extraction_result.metadata
    doc = {
        "extraction_id": extraction_id,
        "timestamp": datetime.now(timezone.utc),
        "filename": meta.filename,
        "file_size_bytes": meta.file_size_bytes,
        "pdf_binary": Binary(pdf_bytes),
        "extraction": {
            "model": meta.extraction_model,
            "temperature": 0.0,
            "input_tokens": meta.input_tokens,
            "output_tokens": meta.output_tokens,
            "latency_s": meta.extraction_time_s,
            "raw_response": extraction_result.raw_response,
            "system_prompt": EXTRACTION_SYSTEM_PROMPT,
            "user_prompt": EXTRACTION_USER_PROMPT,
            "error": extraction_result.error,
        },
        "products_extracted": [
            p.model_dump() for p in extraction_result.products
        ],
        "classification_session_ids": [],
    }

    try:
        collection = _get_mongo_collection(PDF_COLLECTION)
        collection.insert_one(doc)
        log.info(
            "pdf_extraction_saved",
            extraction_id=extraction_id,
            filename=meta.filename,
            products=len(extraction_result.products),
        )
    except Exception as e:
        log.warning(
            "pdf_extraction_save_failed",
            error=str(e),
            extraction_id=extraction_id,
        )


# ── Helpers ────────────────────────────────────────────────────


def _clean_bti_matches(matches: list[dict]) -> list[dict]:
    """Strip embedding vectors from BTI matches before logging to MongoDB.

    The raw search results from search_ebti() don't include the embedding
    (it's excluded in the $project stage), but this function also truncates
    product_text to 200 chars and rounds the score to 4 decimals to keep
    the logged document compact.

    Args:
        matches: Raw BTI match dicts from search_ebti().

    Returns:
        Cleaned list with only bti_reference, full_code, product_text, score.
    """
    return [
        {
            "bti_reference": m.get("bti_reference", ""),
            "full_code": m.get("full_code", ""),
            "product_text": (m.get("product_text") or "")[:200],
            "score": round(m.get("score", 0), 4),
        }
        for m in matches
    ]
