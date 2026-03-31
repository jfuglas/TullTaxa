"""RAG module: Voyage AI embeddings + MongoDB Atlas vector search.

Generates embeddings for new product descriptions using the same model
(voyage-3-large) used to embed the EBTI decisions, then searches for
similar BTI decisions to use as classification context.
"""

import os

import structlog

log = structlog.get_logger()

# Lazy-initialized singletons
_voyage_client = None
_mongo_client = None

VOYAGE_MODEL = "voyage-3-large"
MONGO_DB = "tulltaxa"
EBTI_COLLECTION = "ebti_decisions"

RAG_MIN_SCORE = 0.75
RAG_MAX_CONTEXT_CHARS = 1500
RAG_TOP_K_SECTIONS = 5  # broader search for top-3 section selection
RAG_TOP_K_LEVEL = 3     # narrower search at tree levels


def _get_voyage_client():
    """Return a cached Voyage AI client."""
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
    """Return a cached MongoDB collection."""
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

    Uses input_type="query" (asymmetric search — EBTI docs were
    embedded with input_type="document").

    Returns None if Voyage AI is unavailable.
    """
    try:
        vo = _get_voyage_client()
        if vo is None:
            return None
        result = vo.embed([text], model=VOYAGE_MODEL, input_type="query")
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

    Args:
        embedding: 1024-dim query vector.
        limit: Max results to return.
        min_score: Minimum cosine similarity score (0-1).
        chapter_filter: If set, restrict to this 2-digit chapter code.

    Returns:
        List of dicts with bti_reference, full_code, product_text, score.
        Empty list on failure.
    """
    try:
        collection = _get_mongo_collection()

        vector_search = {
            "$vectorSearch": {
                "index": "vector_index",
                "path": "product_text_embedding",
                "queryVector": embedding,
                "numCandidates": 100,
                "limit": limit,
            }
        }

        if chapter_filter:
            vector_search["$vectorSearch"]["filter"] = {"chapter": chapter_filter}

        pipeline = [
            vector_search,
            {
                "$project": {
                    "bti_reference": 1,
                    "full_code": 1,
                    "product_text": 1,
                    "score": {"$meta": "vectorSearchScore"},
                    "_id": 0,
                }
            },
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
    """Format BTI matches into a concise context block for the LLM prompt.

    Returns empty string if no matches (prompt remains unchanged).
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
