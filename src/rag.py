"""RAG module: Voyage AI embeddings + MongoDB Atlas vector search.

This module provides Retrieval-Augmented Generation (RAG) capabilities
for the TullTaxa classifier. It connects two external services:

1. **Voyage AI** (voyage-3-large model, 1024 dimensions):
   Generates vector embeddings for product descriptions. The same model
   was used to pre-embed all 116,683 EBTI (Binding Tariff Information)
   decisions stored in MongoDB, ensuring compatible vector spaces.

2. **MongoDB Atlas** (vector search index on `ebti_decisions` collection):
   Performs cosine-similarity search over the pre-embedded EBTI decisions
   to find historically classified products similar to the new query.

The found BTI decisions are formatted as context and injected into the
LLM prompts, giving Claude real-world precedent for classification.

**Asymmetric search**: Queries use `input_type="query"` while stored
documents were embedded with `input_type="document"` — this is how
Voyage AI's asymmetric embedding model is designed to work, and it
improves retrieval quality for short queries against longer documents.

**Graceful degradation**: If either Voyage AI or MongoDB is unavailable,
all functions return safe defaults (None or empty list) and log a
warning. The classifier continues without RAG context.

Environment variables required (loaded from .env):
  - VOYAGE_API_KEY: Voyage AI API key for embedding generation
  - MONGO_URI: MongoDB Atlas connection string (SRV format)
"""

import os

import structlog

log = structlog.get_logger()

# ── Lazy-initialized singletons ─────────────────────────────────
# Both clients are created once on first use and reused for all.
# subsequent calls within the same process. This avoids reconnecting
# on every classification step. The mongo_logger.py module also
# imports _get_mongo_collection() to reuse the same MongoDB connection.
_voyage_client = None
_mongo_client = None

# ── Constants ───────────────────────────────────────────────────
# Voyage AI model — must match the model used when generating the
# embeddings stored in MongoDB (scripts/generate_embeddings.py).
VOYAGE_MODEL = "voyage-3-large"

# MongoDB database and collection names
MONGO_DB = "tulltaxa"
EBTI_COLLECTION = "ebti_decisions"

# RAG search parameters:
# - MIN_SCORE: Minimum cosine similarity (0-1) to include a match.
#   Below 0.75, matches tend to be too vague to be useful.
# - MAX_CONTEXT_CHARS: Maximum characters for the BTI context block
#   injected into the prompt. Keeps token usage reasonable.
# - TOP_K_SECTIONS: Number of BTI matches at section level (broader
#   search, no chapter filter — helps pick the right section).
# - TOP_K_LEVEL: Number of BTI matches at HS4+ tree levels (narrower
#   search, filtered by chapter — helps pick the right subheading).
RAG_MIN_SCORE = 0.75
RAG_MAX_CONTEXT_CHARS = 1500
RAG_TOP_K_SECTIONS = 5
RAG_TOP_K_LEVEL = 3


def _get_voyage_client():
    """Return a cached Voyage AI client, creating it on first call.

    Returns None if VOYAGE_API_KEY is not set, which disables all RAG
    functionality (the caller checks for None and skips embedding).
    """
    global _voyage_client
    if _voyage_client is None:
        import voyageai
        api_key = os.getenv("VOYAGE_API_KEY")
        if not api_key:
            log.warning("rag_disabled", reason="VOYAGE_API_KEY not set")
            return None
        _voyage_client = voyageai.Client(api_key=api_key)
    return _voyage_client


def _get_mongo_collection(collection_name: str = EBTI_COLLECTION):
    """Return a cached MongoDB collection handle, connecting on first call.

    The MONGO_URI is read lazily from the environment (not at import time)
    so that load_dotenv() in gui/app.py has time to run before we need it.
    Raises RuntimeError if MONGO_URI is not configured.
    """
    global _mongo_client
    if _mongo_client is None:
        mongo_uri = os.getenv("MONGO_URI", "")
        if not mongo_uri:
            log.warning("mongo_disabled", reason="MONGO_URI not set in .env")
            raise RuntimeError("MONGO_URI not configured")
        from pymongo import MongoClient
        _mongo_client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
    return _mongo_client[MONGO_DB][collection_name]


def generate_embedding(text: str) -> list[float] | None:
    """Generate a 1024-dim embedding for a product description.

    Uses input_type="query" for asymmetric search (the EBTI documents
    in MongoDB were embedded with input_type="document").

    Args:
        text: Product description to embed.

    Returns:
        1024-dimensional float vector, or None if Voyage AI is
        unavailable or the API returns an unexpected response.
    """
    try:
        vo = _get_voyage_client()
        if vo is None:
            return None
        result = vo.embed([text], model=VOYAGE_MODEL, input_type="query")
        # Validate response: Voyage AI should return exactly one embedding
        # for our single input text. Guard against empty/malformed responses.
        if not result.embeddings:
            log.warning("embedding_empty_response")
            return None
        return result.embeddings[0]
    except Exception as e:
        log.warning("embedding_failed", error=str(e))
        return None


def search_ebti(
    embedding: list[float],
    limit: int = RAG_TOP_K_SECTIONS,
    min_score: float = RAG_MIN_SCORE,
    chapter_filter: str | None = None,
) -> list[dict]:
    """Vector search for similar EBTI decisions in MongoDB Atlas.

    Uses the Atlas $vectorSearch aggregation stage with a pre-built
    vector index ("vector_index") on the product_text_embedding field.

    The search pipeline:
      1. $vectorSearch — cosine similarity against 116K EBTI embeddings,
         optionally pre-filtered by chapter code (requires the chapter
         field to be indexed as a filter in the Atlas vector index).
      2. $project — select only the fields we need (drops the 1024-dim
         embedding vector to save memory/bandwidth).
      3. $match — post-filter by minimum similarity score.

    Args:
        embedding: 1024-dim query vector (from generate_embedding).
        limit: Max results to return (default 5 for sections, 3 for levels).
        min_score: Minimum cosine similarity (0-1). Default 0.75.
        chapter_filter: If set, restrict search to this 2-digit HS chapter.
            Requires the Atlas vector index to have "chapter" as a filter field.

    Returns:
        List of dicts with keys: bti_reference, full_code, product_text, score.
        Empty list on any failure (logged as warning).
    """
    try:
        collection = _get_mongo_collection()

        # Build the $vectorSearch stage. The "filter" key is part of the
        # MongoDB Atlas $vectorSearch API — it pre-filters documents before
        # the vector comparison, which is more efficient than post-filtering.
        vector_search = {
            "$vectorSearch": {
                "index": "vector_index",
                "path": "product_text_embedding",
                "queryVector": embedding,
                "numCandidates": 100,
                "limit": limit,
            }
        }

        # Add chapter pre-filter if specified (e.g. "73" for iron/steel).
        # This narrows the search to BTI decisions within the same chapter,
        # giving more relevant matches at the HS heading level and below.
        if chapter_filter:
            vector_search["$vectorSearch"]["filter"] = {"chapter": chapter_filter}

        pipeline = [
            vector_search,
            # Project only needed fields (exclude the large embedding vector)
            {
                "$project": {
                    "bti_reference": 1,
                    "full_code": 1,
                    "product_text": 1,
                    "score": {"$meta": "vectorSearchScore"},
                    "_id": 0,
                }
            },
            # Post-filter: drop matches below the minimum similarity threshold
            {"$match": {"score": {"$gte": min_score}}},
        ]

        results = list(collection.aggregate(pipeline))
        log.info(
            "rag_search",
            matches=len(results),
            chapter_filter=chapter_filter,
            top_score=round(results[0]["score"], 3) if results else 0,
        )
        return results

    except Exception as e:
        log.warning("rag_search_failed", error=str(e))
        return []


def format_bti_context(matches: list[dict], max_chars: int = RAG_MAX_CONTEXT_CHARS) -> str:
    """Format BTI matches into a context block for injection into the LLM prompt.

    The formatted block looks like:
        Reference BTI decisions (similar products with confirmed classification):
          [BTI GB123456789] Code 7318155198: Stainless steel screws... (85% match)
          [BTI SE987654321] Code 7318121099: Hexagon bolts of steel... (82% match)

        Use these as supporting evidence, but classify based on the product's own characteristics.

    The "classify based on own characteristics" instruction prevents Claude from
    blindly copying the BTI code — it should still apply GIR rules.

    Args:
        matches: List of BTI match dicts from search_ebti().
        max_chars: Maximum total characters for the context block.
            Prevents excessive token usage on large match sets.

    Returns:
        Formatted string to inject into the prompt, or empty string
        if no matches (leaves the prompt unchanged from non-RAG behavior).
    """
    if not matches:
        return ""

    lines = []
    total_len = 0
    header = (
        "Reference BTI decisions (similar products with confirmed classification):\n"
    )
    total_len += len(header)

    for m in matches:
        # Truncate product text to keep context compact
        product = (m.get("product_text") or "")[:120].replace("\n", " ").strip()
        score_pct = int(m["score"] * 100)
        line = f"  [BTI {m['bti_reference']}] Code {m['full_code']}: {product} ({score_pct}% match)\n"

        if total_len + len(line) > max_chars:
            break
        lines.append(line)
        total_len += len(line)

    if not lines:
        return ""

    footer = "\nUse these as supporting evidence, but classify based on the product's own characteristics.\n\n"
    return header + "".join(lines) + footer
