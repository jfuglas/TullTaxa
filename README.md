# TullTaxa AI

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Built with Claude](https://img.shields.io/badge/Built%20with-Claude-d97757.svg)](https://www.anthropic.com/)

AI-powered customs tariff classification for EU imports and exports.

TullTaxa AI assigns the correct HS / CN / Taric commodity code to a product
description by traversing the official EU Combined Nomenclature
(7 hierarchy levels, ~29,000 nodes) with Claude as the decision-making
engine, grounded by ~116,000 historical Binding Tariff Information (BTI)
decisions retrieved via vector search.

## Features

- **Hierarchical Top-2 classification** — Claude picks the two most likely
  HS sections for a product, then walks each branch down to the 10-digit
  Taric code, returning both paths so users can compare alternatives.
- **RAG over EBTI decisions** — Voyage AI embeddings + MongoDB Atlas
  vector search retrieve real precedent decisions and inject them as
  prompt context.
- **PDF invoice extraction** — Upload a commercial invoice or packing
  list; Claude Sonnet extracts product line items into an editable table
  for batch classification.
- **Structured logging** — Every prompt, response, and confidence level
  is written to local JSONL and (optionally) to MongoDB for analytics.
- **Streamlit UI** — Two-column wide-layout web app for single-product
  and batch flows.
- **Graceful degradation** — Voyage AI and MongoDB are both optional;
  the classifier still runs without them, just without BTI context.

## Architecture

```
User input (product description or PDF)
        |
        v
Streamlit GUI (gui/app.py)
        |
        v
Classifier (src/classifier.py)
   |--- Voyage AI: embed product description
   |--- MongoDB Atlas: vector search for similar BTI decisions
   |--- Claude API: top-2 section selection + hierarchical traversal
        |
        v
Up to 2 classification paths (best match + alternative)
        |
        v
MongoSessionLogger: atomic write to classification_logs
```

For full details on each layer, see [docs/WIKI.md](docs/WIKI.md).

## Tech stack

| Component   | Technology                                        |
|-------------|---------------------------------------------------|
| LLM         | Claude Opus 4.6 (`claude-opus-4-6`)               |
| Embeddings  | Voyage AI `voyage-3-large` (1024 dim)             |
| Graph       | NetworkX DiGraph, 7-level tariff tree             |
| Database    | MongoDB Atlas (vector index + session logs)       |
| Web UI      | Streamlit (wide layout, two-column)               |
| Models      | Pydantic v2 (structured classifier output)        |
| Language    | Python 3.11+                                      |
| Deployment  | Railway (Nixpacks-detected Python buildpack)      |

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/jfuglas/TullTaxa.git
cd TullTaxa
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# then edit .env and fill in at least ANTHROPIC_API_KEY

# 3. Run the web UI
streamlit run gui/app.py
# Opens http://localhost:8501
```

The pre-built tariff graph (`graph.pickle`, ~9 MB) is committed to the
repo, so the app starts immediately on the first run — you do not need
the source XML files unless you want to rebuild the graph.

## Environment variables

| Variable             | Required | Purpose                                              |
|----------------------|----------|------------------------------------------------------|
| `ANTHROPIC_API_KEY`  | Yes      | Claude API access for classification and PDF extraction |
| `VOYAGE_API_KEY`     | No       | Voyage AI embeddings for RAG over EBTI decisions     |
| `MONGO_URI`          | No       | MongoDB Atlas — required for BTI vector search and session logging |

Without `VOYAGE_API_KEY` or `MONGO_URI`, the classifier still works
end-to-end but skips the corresponding feature with a logged warning.

## Repository layout

```
TullTaxa/
├── src/
│   ├── classifier.py      # Top-2 hierarchical classification engine
│   ├── config.py          # Model, paths, hierarchy levels, measure types
│   ├── prompts.py         # SYSTEM, CLASSIFY, TOP3 prompts
│   ├── models.py          # Pydantic models (ClassificationResult, etc.)
│   ├── rag.py             # Voyage AI + MongoDB vector search
│   ├── mongo_logger.py    # Atomic per-session MongoDB logging
│   ├── pdf_extractor.py   # PDF -> product list via Claude document blocks
│   ├── validator.py       # Code & path validation against the graph
│   ├── xml_parser.py      # Tullverket XML streaming parser
│   └── build_graph.py     # XML -> NetworkX DiGraph builder
├── gui/
│   └── app.py             # Streamlit UI (single product + PDF batch)
├── scripts/               # MongoDB setup utilities
├── tests/                 # Test suite + JSONL result log
├── docs/
│   └── WIKI.md            # Full project documentation
├── graph.pickle           # Pre-built tariff graph (~9 MB, committed)
├── requirements.txt       # pip dependencies (source of truth)
├── pyproject.toml         # Poetry metadata
├── Procfile               # Railway start command
└── railway.json           # Railway deployment config
```

## Documentation

In-depth documentation lives in [docs/WIKI.md](docs/WIKI.md):

1. Overview & Architecture
2. Classification Engine
3. RAG & EBTI Data
4. PDF Upload & Batch Classification
5. Deployment & Configuration
6. Customs Domain Knowledge

For advanced flows (rebuilding the graph from Tullverket XML, generating
EBTI embeddings, creating MongoDB indexes), see
[Deployment & Configuration](docs/WIKI.md#5-deployment--configuration).

## License

Released under the [MIT License](LICENSE).

## Disclaimer

TullTaxa AI provides classification **suggestions** intended as decision
support. It is not legal advice and is not a substitute for a Binding
Tariff Information (BTI / BKB) ruling from the customs authority. For
legally binding classifications, apply for a BTI through your national
customs office (in Sweden: Tullverket).
