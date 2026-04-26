# TullTaxa AI — Project Wiki

In-depth documentation for developers and operators of TullTaxa AI.
Originally maintained as a Notion workspace; this single document is
the canonical mirror in the public repository.

## Contents

1. [Overview & Architecture](#1-overview--architecture)
2. [Classification Engine](#2-classification-engine)
3. [RAG & EBTI Data](#3-rag--ebti-data)
4. [PDF Upload & Batch Classification](#4-pdf-upload--batch-classification)
5. [Deployment & Configuration](#5-deployment--configuration)
6. [Customs Domain Knowledge](#6-customs-domain-knowledge)

---

## 1. Overview & Architecture

### What is TullTaxa AI?

TullTaxa AI is an AI-powered customs tariff classification system that
automatically determines the correct HS / CN / Taric commodity codes
for imported goods. It uses Claude to traverse the official EU
Combined Nomenclature hierarchy (~29,181 nodes) and references
~116,683 historical Binding Tariff Information (BTI) decisions via
vector search for improved accuracy.

### Tech stack

| Component   | Technology                                        | Purpose                                                       |
|-------------|---------------------------------------------------|---------------------------------------------------------------|
| LLM         | Claude Opus 4.6 (`claude-opus-4-6`)               | Tariff classification decisions at each hierarchy level       |
| Embeddings  | Voyage AI `voyage-3-large` (1024 dim)             | Semantic search over historical BTI decisions                 |
| Graph       | NetworkX DiGraph                                  | 7-level tariff tree (~29,181 nodes, ~29,180 edges)            |
| Database    | MongoDB Atlas                                     | Vector search index + classification session logging          |
| Web UI      | Streamlit (wide layout)                           | Two-column GUI with single-product and PDF upload modes       |
| Models      | Pydantic v2                                       | Structured classification output and validation               |
| Deployment  | Railway (Nixpacks)                                | Automatic deployment from GitHub                              |
| Language    | Python 3.11+                                      | All backend logic                                             |

The default model is **Opus** (`MODEL_CHOICE = 2` in
[`src/config.py`](../src/config.py)). Switch to Sonnet 4.6 by setting
`MODEL_CHOICE = 1` for cheaper, faster classification.

### Architecture flow

```
User input (product description or PDF)
        |
        v
Streamlit GUI (gui/app.py)
        |
        v
Classifier (src/classifier.py)
   |--- Voyage AI: generate embedding for product
   |--- MongoDB Atlas: vector search for similar BTI decisions
   |--- Claude API: top-2 section selection + hierarchical traversal
        |
        v
Results: up to 2 classification paths (best match + alternative)
        |
        v
MongoSessionLogger: atomic session write to classification_logs
```

### Tariff hierarchy (7 levels)

| Level | Name        | Code length    | Example                               |
|-------|-------------|----------------|---------------------------------------|
| 0     | ROOT        | —              | All goods                             |
| 1     | Section     | Roman numeral  | XV (Base metals)                      |
| 2     | Chapter     | 2 digits       | 73 (Articles of iron or steel)        |
| 3     | HS heading  | 4 digits       | 7318 (Screws, bolts, nuts...)         |
| 4     | Subheading  | 6 digits       | 731815 (Other screws and bolts)       |
| 5     | CN code     | 8 digits       | 73181558 (Specific bolt type)         |
| 6     | Taric code  | 10 digits      | 7318155800 (EU-specific detail)       |

### Project file structure

| File                                            | Purpose                                                                 |
|-------------------------------------------------|-------------------------------------------------------------------------|
| [`src/classifier.py`](../src/classifier.py)     | Core classification engine: top-2 flow, tree traversal, Claude API calls |
| [`src/config.py`](../src/config.py)             | Centralized config: model choice, file paths, hierarchy mappings        |
| [`src/rag.py`](../src/rag.py)                   | RAG module: Voyage AI embeddings + MongoDB vector search                |
| [`src/prompts.py`](../src/prompts.py)           | All LLM prompts: SYSTEM, CLASSIFY, TOP3                                  |
| [`src/models.py`](../src/models.py)             | Pydantic models: ClassificationResult, ExtractedProduct, etc.           |
| [`src/mongo_logger.py`](../src/mongo_logger.py) | Atomic MongoDB session logging (`MongoSessionLogger` class)              |
| [`src/pdf_extractor.py`](../src/pdf_extractor.py) | PDF product extraction via Claude Sonnet document blocks              |
| [`src/validator.py`](../src/validator.py)       | Code validation, path validation, metadata lookup                        |
| [`src/xml_parser.py`](../src/xml_parser.py)     | Streams Tullverket XML files with `iterparse`                            |
| [`src/build_graph.py`](../src/build_graph.py)   | Builds tariff graph from Tullverket XML                                  |
| [`gui/app.py`](../gui/app.py)                   | Streamlit GUI: single-product + PDF upload modes                         |
| [`graph.pickle`](../graph.pickle)               | Pre-built tariff graph (loaded at startup, committed to repo)            |

Description language: All LLM prompts use English-first descriptions
(`full_description` → `description_en` → `description_sv`). Graph nodes
store both Swedish and English text. **`graph.pickle` must be rebuilt
from XML after any change to description-selection logic.**

---

## 2. Classification Engine

### Top-2 classification flow

The classifier uses a "Top-2" approach rather than a single path. This
provides the user with an alternative and handles ambiguous products
better.

1. **Section selection** — Claude receives all 21 HS sections and picks
   the 2 most likely for the product. RAG context (5 similar BTI
   decisions) is included.
2. **Full traversal (×2)** — For each selected section, the classifier
   walks down the tree level by level (chapter → HS4 → subheading →
   CN8 → Taric10). At each level, Claude sees all child codes with
   descriptions and picks the best match.
3. **Sort & return** — The 2 results are sorted by the final step's
   confidence (high > medium > low).

Typical performance: **9–13 API calls, 20–45 seconds total**.

### 21 HS sections

| Code  | Section name                                                                              | Chapters |
|-------|-------------------------------------------------------------------------------------------|----------|
| I     | Live animals; animal products                                                              | 1–5      |
| II    | Vegetable products                                                                         | 6–14     |
| III   | Animal or vegetable fats and oils                                                          | 15       |
| IV    | Prepared foodstuffs; beverages, spirits and vinegar; tobacco                               | 16–24    |
| V     | Mineral products                                                                           | 25–27    |
| VI    | Products of the chemical or allied industries                                              | 28–38    |
| VII   | Plastics and articles thereof; rubber and articles thereof                                 | 39–40    |
| VIII  | Raw hides and skins, leather, furskins and articles thereof                                | 41–43    |
| IX    | Wood and articles of wood; wood charcoal; cork; manufactures of straw                      | 44–46    |
| X     | Pulp of wood; paper and paperboard and articles thereof                                    | 47–49    |
| XI    | Textiles and textile articles                                                              | 50–63    |
| XII   | Footwear, headgear, umbrellas; prepared feathers; artificial flowers                       | 64–67    |
| XIII  | Articles of stone, plaster, cement, ceramics, glass and glassware                          | 68–70    |
| XIV   | Natural or cultured pearls, precious stones, precious metals; imitation jewellery; coin    | 71       |
| XV    | Base metals and articles of base metal                                                     | 72–83    |
| XVI   | Machinery and mechanical appliances; electrical equipment                                  | 84–85    |
| XVII  | Vehicles, aircraft, vessels and associated transport equipment                             | 86–89    |
| XVIII | Optical, photographic, measuring, medical instruments; clocks; musical instruments         | 90–92    |
| XIX   | Arms and ammunition; parts and accessories thereof                                         | 93       |
| XX    | Miscellaneous manufactured articles                                                        | 94–96    |
| XXI   | Works of art, collectors' pieces and antiques                                              | 97       |

### Prompt design

#### `SYSTEM_PROMPT`

Instructs Claude to classify as BTI decisions under EU regulations.
Key directives:

- Classify by **objective characteristics** (material, construction,
  function) — not intended use.
- Apply **GIR rules** (General Interpretive Rules) in order: 1 first,
  then 2(a)/2(b), then 3(a)/3(b)/3(c), and so on.
- Use BTI evidence as supporting precedent — never blindly copy codes.
- Respond in the exact structured format with no preamble.

#### `CLASSIFY_PROMPT`

Sent at each tree level. Contains:

- The product description.
- Parent context (description + footnotes).
- BTI context from RAG (if available).
- All child options with descriptions, duty rates, and CBAM /
  antidumping flags.

Expected response format:

```
CODE: [selected code]
REASONING: [1-2 sentences with GIR reference]
CONFIDENCE: [high/medium/low]
ALTERNATIVE: [next best code or "none"]
```

### Retry logic

- **Parse failure** — If Claude's response doesn't match the expected
  format, append a format hint and retry (`MAX_RETRIES = 1`).
- **Invalid code** — If Claude picks a code not in the available
  options (e.g. hallucinating chapter 85 when only 94/95/96 are
  available), append a correction and retry.

Common causes of invalid codes:

- LLM responds with `CODE: none` (confusion with the `ALTERNATIVE`
  field).
- LLM hallucinates a code from its own HS knowledge instead of
  selecting from the provided options.
- LLM jumps ahead to a deeper-level code (e.g. 10-digit when
  choosing between 6-digit options).

### Output models

Defined in [`src/models.py`](../src/models.py):

- **`ClassificationChoice`** — `code`, `description`, `reasoning`,
  `confidence` (`high`/`medium`/`low`), `alternative`.
- **`ClassificationStep`** — One level in the traversal:
  `level_name`, `chosen` (a `ClassificationChoice`),
  `num_alternatives`, `prompt_sent`, `raw_response`, `bti_matches`.
- **`ClassificationResult`** — Complete path from section to leaf:
  `product_description`, `path` (list of steps), `final_code`,
  `final_description`, `is_valid`, `api_calls`.

---

## 3. RAG & EBTI Data

### What is EBTI / BTI?

**EBTI** (European Binding Tariff Information) is a database of
~116,683 historical classification decisions made by EU customs
authorities. Each decision contains:

- A product description.
- The assigned HS / CN / Taric code.
- Classification justification referencing GIR rules.
- The issuing country and reference number.

**BTI** decisions are legally binding for up to 6 years across the
entire EU. Only the holder can invoke the legal binding directly,
but EU case law (Sony C-153/10) established that BTI decisions can
be used as **evidence** by third parties.

TullTaxa AI uses these historical decisions as **RAG context** to
improve Claude's classification accuracy.

### Embedding pipeline

| Setting                    | Value                                                  |
|----------------------------|--------------------------------------------------------|
| Model                      | Voyage AI `voyage-3-large`                             |
| Dimensions                 | 1024                                                   |
| Input type (query)         | `query` (asymmetric — optimized for short queries)     |
| Input type (stored docs)   | `document`                                             |
| Storage                    | MongoDB Atlas — `tulltaxa.ebti_decisions`              |
| Document count             | ~116,683                                               |
| Index type                 | Atlas Vector Search (cosine similarity)                |
| Filter field               | `chapter` (used at deeper traversal levels)            |

### RAG injection points

RAG context is injected at two points during classification:

#### Point 1: Section selection (broad search)

- **When**: Top-2 section selection.
- **Matches**: 5 most similar BTI decisions.
- **Filter**: None (searches the entire EBTI collection).
- **Purpose**: Help Claude pick the right sections.

#### Point 2: Tree traversal (filtered search)

- **When**: HS heading (level 3) and deeper.
- **Matches**: 3 most similar BTI decisions per call.
- **Filter**: By selected chapter code (e.g. chapter `73`).
- **Purpose**: Provide chapter-specific precedent for fine-grained
  classification.

### Key constants

Defined in [`src/rag.py`](../src/rag.py):

| Constant                | Value | Reason                                                                |
|-------------------------|-------|-----------------------------------------------------------------------|
| `RAG_MIN_SCORE`         | 0.75  | Cosine similarity threshold; below this, matches are too vague        |
| `RAG_MAX_CONTEXT_CHARS` | 1500  | Keeps token usage reasonable                                          |
| `RAG_TOP_K_SECTIONS`    | 5     | Broad matches for section selection                                   |
| `RAG_TOP_K_LEVEL`       | 3     | Focused matches for tree traversal                                    |

### Graceful degradation

Both Voyage AI and MongoDB are **optional**. If either service is
unavailable:

- **Voyage AI down**: skip embedding, classify without BTI context.
- **MongoDB down**: skip logging, classification still works.
- All external calls are wrapped in `try/except` with `structlog`
  warnings.
- Local JSONL logging (`logs/llm_calls.jsonl`) serves as fallback.

The classifier **always works** — RAG just makes it more accurate.

---

## 4. PDF Upload & Batch Classification

TullTaxa AI supports uploading commercial invoices and packing lists
as PDF files. Claude reads the document and extracts structured
product line items for batch classification.

**Pipeline**: Upload PDF → Claude Sonnet extracts products → user
reviews/edits → batch classify all selected products.

### Extraction engine

| Setting       | Value                                                 |
|---------------|-------------------------------------------------------|
| Model         | `claude-sonnet-4-6` (cheaper / faster than Opus)      |
| Temperature   | `0.0` (deterministic extraction)                      |
| Max tokens    | `4096` (handles ~50 product lines)                    |
| Input format  | Native PDF document block (base64-encoded)            |

The PDF is sent as a base64 document block using the Anthropic SDK's
native support (`anthropic >= 0.86`). Claude reads the full document
visually and returns a JSON array of products.

### Extracted fields per product

| Field             | Type                          | Required          |
|-------------------|-------------------------------|-------------------|
| `description`     | string                        | Yes               |
| `quantity`        | number                        | No                |
| `unit`            | string (`kg`, `pcs`, `m`, …)  | No                |
| `unit_price`      | number                        | No                |
| `currency`        | string (`EUR`, `USD`, `SEK`)  | No                |
| `total_value`     | number                        | No                |
| `origin_country`  | string                        | No                |
| `selected`        | bool                          | Yes (default true) |

### GUI: product review table

After extraction, products are displayed in an editable
`st.data_editor` table. Users can:

- Edit product descriptions before classification.
- Toggle the `selected` checkbox to include/exclude products.
- Review quantities, prices, and origin countries.
- Re-extract if the PDF was read incorrectly.

### Batch classification

When the user clicks **Classify selected products**, the system
runs `classify_product_top3()` sequentially for each selected
product.

**Progress UI**:

- `st.status()` — expandable status container showing the current
  product.
- `st.progress()` — progress bar.
- `st.empty()` — real-time text updates.

**Error handling**: Each product is classified independently. If one
product fails, the error is captured and classification continues for
the remaining products.

**Results display**: Batch results show a summary row (total, success
count, average confidence), per-product expanders with confidence
icons, full classification path and reasoning, and a re-classify
button per product.

### Data models & key files

Defined in [`src/models.py`](../src/models.py):

- **`ExtractedProduct`** — one product line from the PDF.
- **`DocumentMetadata`** — filename, file size, extraction model,
  timing, token usage.
- **`ExtractionResult`** — products list + metadata + raw response +
  error.

| File                                              | Purpose                                                  |
|---------------------------------------------------|----------------------------------------------------------|
| [`src/pdf_extractor.py`](../src/pdf_extractor.py) | PDF extraction via Claude Sonnet document blocks         |
| [`src/models.py`](../src/models.py)               | Pydantic models for extraction results                   |
| [`gui/app.py`](../gui/app.py)                     | PDF upload UI, product editor, batch classification loop |

---

## 5. Deployment & Configuration

### Railway deployment

TullTaxa AI is deployed on Railway using Nixpacks (auto-detected
Python buildpack).

| File                                  | Purpose                                              |
|---------------------------------------|------------------------------------------------------|
| [`Procfile`](../Procfile)             | Streamlit start command with port binding            |
| [`railway.json`](../railway.json)     | Nixpacks builder, `ON_FAILURE` restart policy        |
| [`requirements.txt`](../requirements.txt) | Python dependencies (the deploy source of truth) |

### Environment variables

| Variable             | Purpose                                                                                                  |
|----------------------|----------------------------------------------------------------------------------------------------------|
| `ANTHROPIC_API_KEY`  | Claude API access (required)                                                                             |
| `VOYAGE_API_KEY`     | Voyage AI embeddings for RAG (optional)                                                                  |
| `MONGO_URI`          | MongoDB Atlas connection string. All scripts read this from `.env` — never hardcode credentials in code. |

Loaded via `python-dotenv` locally and Railway's environment UI in
production.

### MongoDB Atlas setup

- Shared (M0) cluster on Atlas.
- IP allowlist: `0.0.0.0/0` (required for Railway dynamic IPs).
- EBTI collection: ~116,683 documents.
- Vector search index: 1024 dimensions, cosine similarity.

### Model configuration

All settings in [`src/config.py`](../src/config.py):

| Setting        | Value                  |
|----------------|------------------------|
| `MODEL_CHOICE` | `2` (Opus 4.6)         |
| `TEMPERATURE`  | `0.1`                  |
| `MAX_TOKENS`   | `400`                  |
| `MAX_RETRIES`  | `1`                    |

Cost reference: Sonnet 4.6 ($3/$15 per M tokens, fast) vs Opus 4.6
($5/$25 per M tokens, best accuracy). Switch by editing
`MODEL_CHOICE` and redeploying.

### Key dependencies

`anthropic`, `streamlit`, `networkx`, `voyageai`, `pymongo[srv]`,
`pandas`, `pydantic`, `structlog`, `python-dotenv`.

Note: `lxml` and `openpyxl` are **not** listed in `requirements.txt`
— [`src/xml_parser.py`](../src/xml_parser.py) uses Python's standard
library `xml.etree.ElementTree`.

### Local development

```bash
# 1. Clone, install dependencies, and configure environment
git clone https://github.com/jfuglas/TullTaxa.git
cd TullTaxa
pip install -r requirements.txt
cp .env.example .env   # then fill in API keys

# 2. (Optional) Place Tullverket XML files in TullTaxaXML/
#    Skip this step if graph.pickle is already present.

# 3. (Optional) Rebuild the graph from XML
python -m src.build_graph

# 4. Run the web UI
streamlit run gui/app.py
```

The pre-built `graph.pickle` is committed to the repo so deployments
skip the build step. **Rebuild required** whenever XML source files
are updated, or when description-language logic changes (e.g. the
EN/SV preference order). Run step 3 above and commit the new pickle.

### Bootstrapping the RAG corpus from scratch

The repo ships only the pre-built tariff graph — it does **not** ship
the ~116k EBTI decisions or their embeddings. To enable the RAG path
you need to provision MongoDB Atlas + Voyage AI yourself and load the
data.

**Step 1 — Provision MongoDB Atlas.** Free M0 cluster, allowlist
`0.0.0.0/0` (Railway dynamic IPs), database `tulltaxa`.

**Step 2 — Create the vector search index.** On the
`ebti_decisions` collection, create an Atlas Vector Search index
named `vector_index`:

```json
{
  "fields": [
    {
      "type": "vector",
      "path": "product_text_embedding",
      "numDimensions": 1024,
      "similarity": "cosine"
    },
    { "type": "filter", "path": "chapter" }
  ]
}
```

**Step 3 — Get a Voyage AI API key** at
https://www.voyageai.com/. Set `VOYAGE_API_KEY` in `.env`.

**Step 4 — Download the EBTI dataset.** The EU publishes annual CSVs
(2004–present) via the EBTI portal (DDS2-EBTI export). Drop the
unzipped files under `DDS2-EBTI_Full/` (gitignored).

**Step 5 — Load and embed.** Two helper scripts handle this. They
are gitignored because they previously contained connection strings;
recreate them locally with this expected behaviour:

- `scripts/upload_ebti_to_mongodb.py` — for each `EBTI_YYYY.csv`,
  normalise rows and bulk-insert into `tulltaxa.ebti_decisions`. At
  minimum each document needs `bti_reference`, `full_code` (10-digit
  Taric code as string), `chapter` (first 2 digits as string), and
  `product_text` (concatenated description fields).
- `scripts/generate_embeddings.py` — iterate over rows missing
  `product_text_embedding`, embed `product_text` with
  `vo.embed(..., model="voyage-3-large", input_type="document")`,
  and write the 1024-dim vector back to the document. Batch in
  groups of ~128 for throughput.

**Step 6 — Indexes for log queries.**
`python -m scripts.create_log_indexes` creates indexes on the
`classification_logs` collection for fast analytics queries.

**Step 7 — Verify.** Run a classification and look for
`rag_search matches=N top_score=…` log lines. `rag_disabled` /
`mongo_disabled` warnings mean env vars are not loaded;
`matches=0` for everything means the vector-search index is
mis-named or the `product_text_embedding` field path is wrong.

### Tests

```bash
python -m tests.run_test_suite
# Appends results to tests/test_results.jsonl
```

---

## 6. Customs Domain Knowledge

### What is customs tariff classification?

Every product imported into or exported from the EU must be assigned
a **commodity code** (also called HTS or CN code). This numeric code
determines:

- Duty rate (how much tax is paid).
- Trade restrictions (licenses, quotas, prohibitions).
- Statistical tracking (trade flow analysis).
- Regulatory requirements (CBAM, EUDR, antidumping duties, etc.).

Wrong classification can lead to fines, seized goods, delayed
shipments, and back-payment of duties with interest.

### The Harmonized System (HS)

The classification system is based on the **Harmonized System (HS)**
maintained by the World Customs Organization (WCO). It is structured
in levels:

| Level       | Digits         | Maintained by  | Example              |
|-------------|----------------|----------------|----------------------|
| Section     | Roman numeral  | WCO            | Section IV           |
| Chapter     | 2              | WCO            | Chapter 18 (Cocoa)   |
| Heading     | 4              | WCO            | 1806 (Chocolate)     |
| Subheading  | 6              | WCO            | 1806.31              |
| CN code     | 8              | European Union | 1806.31.00           |
| TARIC code  | 10             | European Union | 1806.31.00.00        |

The first 6 digits (HS code) are used worldwide. Digits 7–8 are
EU-specific (Combined Nomenclature). Digits 9–10 are TARIC codes
used for EU-specific regulatory measures.

### GIR — General Interpretive Rules

Classification must follow the **6 General Interpretive Rules (GIR)**
in strict order:

1. **Rule 1** — Classify according to the terms of the headings and
   any relevant section or chapter notes.
2. **Rule 2(a)** — Incomplete or unassembled goods are classified as
   the complete article if they have the essential character of the
   finished product.
3. **Rule 2(b)** — Any reference to a material includes mixtures or
   combinations of that material.
4. **Rule 3(a)** — The most specific heading takes precedence over a
   more general one.
5. **Rule 3(b)** — Composite goods or sets are classified according
   to the component that gives them their essential character.
6. **Rule 3(c)** — When Rules 3(a) and 3(b) do not apply, classify
   under the heading that appears last in numerical order.

Rules 4, 5, and 6 cover goods not covered by the above (most akin
goods, packaging, and subheading classification).

### BTI / BKB — Binding Tariff Information

A **Binding Tariff Information (BTI)** decision (in Swedish:
*Bindande Klassificeringsbesked — BKB*) is an official, legally
binding ruling issued by an EU customs authority (in Sweden:
Tullverket).

- Valid for **up to 6 years** from the date of issue.
- Legally binding on all EU customs authorities.
- Published in the central **EBTI database**.
- TullTaxa AI uses ~116,000 real EBTI decisions as grounding context
  for classification.

BTI decisions provide strong precedent but are not absolute — the
system still verifies against the official heading text, notes, and
GIR rules.

### Key EU regulations

| Regulation                                            | What it affects                                                                                |
|-------------------------------------------------------|------------------------------------------------------------------------------------------------|
| CBAM (Carbon Border Adjustment Mechanism)             | Carbon-intensive imports (steel, cement, aluminium, fertilizers, electricity, hydrogen)        |
| EUDR (EU Deforestation Regulation)                    | Products linked to deforestation (cattle, cocoa, coffee, oil palm, rubber, soya, wood)         |
| Antidumping duties                                    | Products sold below fair market value (specific to country + product)                          |
| Autonomous tariff suspensions                         | Reduced duties for materials not produced in the EU                                            |

TullTaxa AI flags CBAM, EUDR, and antidumping measures on classified
products.

### Key external resources

- **Tullverket** (Swedish Customs) — Swedish tariff data, XML
  distributions.
- **TARIC consultation** — EU official tariff database.
- **EBTI database** — Published BTI decisions across all EU member
  states.
- **WCO** — World Customs Organization, maintainer of the HS
  nomenclature.
