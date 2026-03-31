"""Create indexes on the classification_logs collection in MongoDB Atlas.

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

print("\nAll indexes:")
for idx in col.list_indexes():
    print(f"  {idx['name']}: {idx['key']}")

client.close()
print("\nDone.")
