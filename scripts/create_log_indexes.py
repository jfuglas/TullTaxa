"""Create indexes on classification_logs and pdf_extractions in MongoDB Atlas.

Run once: python scripts/create_log_indexes.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from pymongo import MongoClient, ASCENDING

MONGO_URI = os.getenv("MONGO_URI")
if not MONGO_URI:
    print("ERROR: MONGO_URI not set in .env")
    sys.exit(1)

client = MongoClient(MONGO_URI)
db = client["tulltaxa"]
col = db["classification_logs"]

print("Creating indexes on tulltaxa.classification_logs...")

col.create_index("session_id", unique=True, name="idx_session_id")
print("  Created: idx_session_id (unique)")

col.create_index([("timestamp", ASCENDING)], name="idx_timestamp")
print("  Created: idx_timestamp")

col.create_index("results_summary.final_code", name="idx_final_code")
print("  Created: idx_final_code")

col.create_index(
    [("product_description", "text")],
    name="idx_product_text",
)
print("  Created: idx_product_text (text index)")

# Sparse index on classification_logs for PDF-linked sessions.
# Only indexes documents that have a pdf_extraction field (sparse=True),
# so single-product classifications don't bloat the index.
col.create_index(
    "pdf_extraction.extraction_id",
    name="idx_pdf_extraction_id",
    sparse=True,
)
print("  Created: idx_pdf_extraction_id (sparse)")

print("\nAll classification_logs indexes:")
for idx in col.list_indexes():
    print(f"  {idx['name']}: {idx['key']}")

# ── pdf_extractions collection ──────────────────────────────────
print("\nCreating indexes on tulltaxa.pdf_extractions...")
pdf_col = db["pdf_extractions"]

pdf_col.create_index("extraction_id", unique=True, name="idx_extraction_id")
print("  Created: idx_extraction_id (unique)")

pdf_col.create_index([("timestamp", ASCENDING)], name="idx_pdf_timestamp")
print("  Created: idx_pdf_timestamp")

pdf_col.create_index("filename", name="idx_pdf_filename")
print("  Created: idx_pdf_filename")

print("\nAll pdf_extractions indexes:")
for idx in pdf_col.list_indexes():
    print(f"  {idx['name']}: {idx['key']}")

client.close()
print("\nDone.")
