"""Session-scoped MongoDB classification logger.

Accumulates all classification data (prompts, responses, RAG matches,
tokens, latencies) in memory during a classification session, then
writes a single document to MongoDB Atlas at the end.

Collection: tulltaxa.classification_logs
"""

import uuid
import time
from datetime import datetime, timezone

import structlog

log = structlog.get_logger()

# Reuse the MongoDB client from rag.py
from src.rag import _get_mongo_collection, MONGO_DB

LOG_COLLECTION = "classification_logs"


class MongoSessionLogger:
    """Accumulates classification data and writes to MongoDB at session end."""

    def __init__(self, product_description: str, model: str, temperature: float):
        self.session_id = str(uuid.uuid4())
        self.start_time = time.time()
        self.doc = {
            "session_id": self.session_id,
            "timestamp": datetime.now(timezone.utc),
            "product_description": product_description,
            "product_embedding": None,
            "model": model,
            "temperature": temperature,
            "rag_embedding": None,
            "top3_selection": None,
            "traversals": [],
            "results_summary": [],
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
        """Store the product embedding and Voyage AI call metadata."""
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
        """Log the top-3 section selection step."""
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
        """Start a new traversal. Returns the traversal index."""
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
        """Log one tree traversal step."""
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
        """Complete a traversal with its final result."""
        t = self.doc["traversals"][traversal_idx]
        t["final_code"] = final_code
        t["final_description"] = final_description
        t["is_valid"] = is_valid

    def finalize_session(self, results_summary: list[dict]):
        """Build totals, write the complete document to MongoDB."""
        self.doc["totals"]["total_time_s"] = round(time.time() - self.start_time, 2)
        self.doc["results_summary"] = results_summary

        try:
            collection = _get_mongo_collection(LOG_COLLECTION)
            collection.insert_one(self.doc)
            log.info("session_logged", session_id=self.session_id)
        except Exception as e:
            log.warning("session_log_failed", error=str(e), session_id=self.session_id)


def _clean_bti_matches(matches: list[dict]) -> list[dict]:
    """Strip embedding vectors from BTI matches before logging."""
    return [
        {
            "bti_reference": m.get("bti_reference", ""),
            "full_code": m.get("full_code", ""),
            "product_text": (m.get("product_text") or "")[:200],
            "score": round(m.get("score", 0), 4),
        }
        for m in matches
    ]
