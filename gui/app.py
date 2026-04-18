"""Streamlit GUI for the TullTaxa AI tariff classifier.

Two input modes, both using a two-column wide layout:

  **Single product mode** (default):
    - LEFT column:  Product description input, trade details, classify button
    - RIGHT column: Best match result (expanded), alternative results

  **PDF upload mode**:
    - LEFT column:  PDF file uploader, extract button
    - RIGHT column: Extraction metadata, editable product table,
                    classify-all button (Phase 2 placeholder)

Run: streamlit run gui/app.py
"""

import sys
import pickle
import time
import uuid
from pathlib import Path

# Ensure project root is on sys.path so `src.*` imports work
# regardless of working directory when Streamlit launches.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, _PROJECT_ROOT)

# Load .env (contains ANTHROPIC_API_KEY) before any src imports
from dotenv import load_dotenv
load_dotenv(Path(_PROJECT_ROOT) / ".env", override=True)

import anthropic
import pandas as pd
import streamlit as st

from src.classifier import classify_product_top3
from src.config import GRAPH_PATH
from src.mongo_logger import save_pdf_extraction
from src.pdf_extractor import extract_products_from_pdf

# ── Page config ──────────────────────────────────────────────────

st.set_page_config(
    page_title="TullTaxa AI — Tariff Classifier",
    page_icon="📦",
    layout="wide",
)

# ── Cache the graph so it loads only once ────────────────────────


@st.cache_resource
def load_graph():
    """Load the tariff graph from pickle, cached across Streamlit reruns."""
    path = Path(GRAPH_PATH)
    if not path.exists():
        st.error(f"Graph not found: {path}. Run `python -m src.build_graph` first.")
        st.stop()
    with open(path, "rb") as f:
        return pickle.load(f)


G = load_graph()

# ── Country list (ISO 3166-1) ────────────────────────────────────

COUNTRIES = [
    "", "Afghanistan", "Albania", "Algeria", "Andorra", "Angola",
    "Antigua and Barbuda", "Argentina", "Armenia", "Australia", "Austria",
    "Azerbaijan", "Bahamas", "Bahrain", "Bangladesh", "Barbados", "Belarus",
    "Belgium", "Belize", "Benin", "Bhutan", "Bolivia",
    "Bosnia and Herzegovina", "Botswana", "Brazil", "Brunei", "Bulgaria",
    "Burkina Faso", "Burundi", "Cabo Verde", "Cambodia", "Cameroon",
    "Canada", "Central African Republic", "Chad", "Chile", "China",
    "Colombia", "Comoros", "Congo (DRC)", "Congo (Republic)", "Costa Rica",
    "Croatia", "Cuba", "Cyprus", "Czech Republic", "Denmark", "Djibouti",
    "Dominica", "Dominican Republic", "Ecuador", "Egypt", "El Salvador",
    "Equatorial Guinea", "Eritrea", "Estonia", "Eswatini", "Ethiopia",
    "EU", "Fiji", "Finland", "France", "Gabon", "Gambia", "Georgia",
    "Germany", "Ghana", "Greece", "Grenada", "Guatemala", "Guinea",
    "Guinea-Bissau", "Guyana", "Haiti", "Honduras", "Hungary", "Iceland",
    "India", "Indonesia", "Iran", "Iraq", "Ireland", "Israel", "Italy",
    "Ivory Coast", "Jamaica", "Japan", "Jordan", "Kazakhstan", "Kenya",
    "Kiribati", "Kosovo", "Kuwait", "Kyrgyzstan", "Laos", "Latvia",
    "Lebanon", "Lesotho", "Liberia", "Libya", "Liechtenstein", "Lithuania",
    "Luxembourg", "Madagascar", "Malawi", "Malaysia", "Maldives", "Mali",
    "Malta", "Marshall Islands", "Mauritania", "Mauritius", "Mexico",
    "Micronesia", "Moldova", "Monaco", "Mongolia", "Montenegro", "Morocco",
    "Mozambique", "Myanmar", "Namibia", "Nauru", "Nepal", "Netherlands",
    "New Zealand", "Nicaragua", "Niger", "Nigeria", "North Korea",
    "North Macedonia", "Norway", "Oman", "Pakistan", "Palau", "Palestine",
    "Panama", "Papua New Guinea", "Paraguay", "Peru", "Philippines",
    "Poland", "Portugal", "Qatar", "Romania", "Russia", "Rwanda",
    "Saint Kitts and Nevis", "Saint Lucia",
    "Saint Vincent and the Grenadines", "Samoa", "San Marino",
    "Sao Tome and Principe", "Saudi Arabia", "Senegal", "Serbia",
    "Seychelles", "Sierra Leone", "Singapore", "Slovakia", "Slovenia",
    "Solomon Islands", "Somalia", "South Africa", "South Korea",
    "South Sudan", "Spain", "Sri Lanka", "Sudan", "Suriname", "Sweden",
    "Switzerland", "Syria", "Taiwan", "Tajikistan", "Tanzania", "Thailand",
    "Timor-Leste", "Togo", "Tonga", "Trinidad and Tobago", "Tunisia",
    "Turkey", "Turkmenistan", "Tuvalu", "Uganda", "Ukraine",
    "United Arab Emirates", "United Kingdom", "United States", "Uruguay",
    "Uzbekistan", "Vanuatu", "Vatican City", "Venezuela", "Vietnam",
    "Yemen", "Zambia", "Zimbabwe",
]

# ── Currency list (major world + European) ───────────────────────

CURRENCIES = [
    "EUR", "USD", "GBP", "JPY", "CNY", "CHF", "CAD", "AUD", "KRW",
    "INR", "BRL", "MXN", "SGD", "HKD", "TRY", "RUB", "ZAR", "SAR",
    "AED", "SEK", "NOK", "DKK", "PLN", "CZK", "HUF", "RON", "BGN",
    "HRK", "ISK",
]

# ── Confidence display helpers ───────────────────────────────────

CONF_DISPLAY = {
    "high":   {"icon": "🟢", "label": "High"},
    "medium": {"icon": "🟡", "label": "Medium"},
    "low":    {"icon": "🔴", "label": "Low"},
}


# ── Helper: render one classification result ─────────────────────

def _render_result(result, rank_label, expanded_path=False, show_top3_bti=False):
    """Render a single classification result with path and BTI evidence.

    Args:
        result: ClassificationResult object.
        rank_label: Display label (e.g. "Best match", "Alternative #2").
        expanded_path: Whether the classification path is expanded by default.
        show_top3_bti: Whether to show the section-level BTI evidence.
    """
    if not result.path:
        return

    final_conf = result.path[-1].chosen.confidence
    icon = CONF_DISPLAY.get(final_conf, {}).get("icon", "⚪")

    st.subheader(f"{icon} {rank_label}: `{result.final_code}`")
    st.write(f"**{result.final_description}**")

    # Path through the tariff (expandable)
    with st.expander("Classification path", expanded=expanded_path):
        for step in result.path:
            s_icon = CONF_DISPLAY.get(step.chosen.confidence, {}).get("icon", "⚪")
            s_conf = CONF_DISPLAY.get(step.chosen.confidence, {}).get("label", "?")
            st.markdown(
                f"{s_icon} **{step.level_name}**: `{step.chosen.code}` — "
                f"{step.chosen.description}"
            )
            st.caption(
                f"Reasoning: {step.chosen.reasoning}  \n"
                f"Confidence: {s_conf}"
                + (f"  |  Alternative: {step.chosen.alternative}" if step.chosen.alternative else "")
            )
            # Show BTI evidence if RAG was used at this step
            if step.bti_matches:
                with st.expander(f"Supporting BTI evidence ({len(step.bti_matches)} matches)", expanded=False):
                    for bti in step.bti_matches:
                        score_pct = int(bti.get("score", 0) * 100)
                        product = (bti.get("product_text") or "")[:150].replace("\n", " ")
                        st.caption(
                            f"**{bti['bti_reference']}** — Code `{bti['full_code']}` ({score_pct}% match)  \n"
                            f"{product}"
                        )

    # Show top-2 BTI evidence (section-level RAG)
    if show_top3_bti and result.bti_matches_top3:
        with st.expander(f"BTI evidence used for section selection ({len(result.bti_matches_top3)} matches)", expanded=False):
            for bti in result.bti_matches_top3:
                score_pct = int(bti.get("score", 0) * 100)
                product = (bti.get("product_text") or "")[:150].replace("\n", " ")
                st.caption(
                    f"**{bti['bti_reference']}** — Code `{bti['full_code']}` ({score_pct}% match)  \n"
                    f"{product}"
                )

    st.caption(
        f"API calls: {result.api_calls}  |  "
        f"Valid: {'Yes' if result.is_valid else 'No'}"
    )


# ── UI Layout ───────────────────────────────────────────────────

st.title("TullTaxa AI — Tariff Classifier")

# Two main columns: LEFT = input, RIGHT = results
col_left, col_right = st.columns([2, 3], gap="large")

# ── Initialize session state for PDF mode ───────────────────────
# These keys persist across Streamlit reruns so extracted products
# survive mode switches and data_editor interactions.
#   extraction_result: ExtractionResult from pdf_extractor (or None)
#   edited_products:   list[dict] — user-editable copy of extracted products

if "extraction_result" not in st.session_state:
    st.session_state.extraction_result = None
if "edited_products" not in st.session_state:
    st.session_state.edited_products = None
if "batch_results" not in st.session_state:
    st.session_state.batch_results = None
if "extraction_id" not in st.session_state:
    st.session_state.extraction_id = None

# ── LEFT COLUMN: Mode selector ──────────────────────────────────
# The mode toggle sits at the top of the left column. Each mode
# renders its own input widgets below (text area vs file uploader).

with col_left:
    input_mode = st.radio(
        "Input mode",
        ["Single product", "PDF upload"],
        horizontal=True,
    )

    st.caption(f"Graph: {G.number_of_nodes():,} nodes  |  Top-2 classification")

# ── Single product mode ─────────────────────────────────────────

if input_mode == "Single product":
    with col_left:
        st.markdown("#### Product input")

        product_desc = st.text_area(
            "Product description",
            height=150,
            max_chars=2000,
            placeholder="Enter a product description in any language...",
        )

        # Trade details (placeholders — not used in classification yet)
        with st.expander("Trade details (not yet used)", expanded=False):
            td1, td2 = st.columns(2)
            with td1:
                export_country = st.selectbox("Export country", COUNTRIES, index=COUNTRIES.index("EU"))
            with td2:
                import_country = st.selectbox("Import country", COUNTRIES, index=0)

            td3, td4 = st.columns([2, 1])
            with td3:
                product_value = st.number_input("Product value", min_value=0.0, value=0.0, step=100.0)
            with td4:
                currency = st.selectbox("Currency", CURRENCIES, index=0)

        classify_pressed = st.button(
            "Classify", type="primary", disabled=not product_desc.strip(), use_container_width=True
        )

    # ── Classification logic ────────────────────────────────────

    results = None
    elapsed = 0.0

    if classify_pressed:
        with st.spinner("Classifying... (this takes 30-60 seconds)"):
            start = time.time()
            try:
                results = classify_product_top3(G, product_desc.strip())
            except anthropic.AuthenticationError:
                st.error("API key is missing or invalid. Check ANTHROPIC_API_KEY.")
                st.stop()
            except anthropic.RateLimitError:
                st.error("API rate limit reached. Wait a moment and try again.")
                st.stop()
            except anthropic.APIConnectionError:
                st.error("Could not connect to Anthropic API. Check your internet connection.")
                st.stop()
            except Exception as e:
                st.error(f"Classification failed: {e}")
                st.stop()
            elapsed = time.time() - start

    # ── Display results ─────────────────────────────────────────

    if results is not None:
        if not results:
            st.error("Classification failed — no results returned.")
        else:
            total_api = sum(r.api_calls for r in results)

            with col_right:
                m1, m2 = st.columns(2)
                m1.metric("API calls", total_api)
                m2.metric("Time", f"{elapsed:.1f}s")
                st.divider()
                _render_result(results[0], "Best match", expanded_path=True, show_top3_bti=True)

            with col_right:
                if len(results) > 1:
                    st.divider()
                    st.markdown("#### Alternatives")
                    for i, result in enumerate(results[1:], start=2):
                        _render_result(result, f"Alternative #{i}", expanded_path=False)
                        if i < len(results):
                            st.divider()
    elif classify_pressed:
        st.error("Classification failed — no results returned.")

# ── PDF upload mode ─────────────────────────────────────────────
# Flow: upload PDF → extract products → review/edit → classify (Phase 2)
#
# The extraction sends the PDF as a base64 document block to Claude
# Sonnet, which reads the invoice and returns structured JSON. Results
# are stored in session state so they survive Streamlit reruns.

elif input_mode == "PDF upload":
    with col_left:
        st.markdown("#### Upload commercial invoice")

        uploaded_file = st.file_uploader(
            "Upload a PDF",
            type=["pdf"],
            help="Commercial invoice, packing list, or similar trade document (max 16 MB).",
        )

        extract_pressed = st.button(
            "Extract products",
            type="primary",
            disabled=uploaded_file is None,
            use_container_width=True,
        )

    # ── Run extraction (on button press) ───────────────────────
    # Reads PDF bytes, sends to Claude Sonnet, stores result in
    # session state. The edited_products list is a mutable copy
    # (list[dict]) that st.data_editor can modify in place.

    if extract_pressed and uploaded_file is not None:
        pdf_bytes = uploaded_file.read()

        # Enforce 16 MB limit (MongoDB BSON document size limit)
        if len(pdf_bytes) > 16 * 1024 * 1024:
            st.error("PDF exceeds 16 MB limit. Please upload a smaller file.")
        else:
            with st.spinner("Extracting products from PDF... (10-30 seconds)"):
                result = extract_products_from_pdf(pdf_bytes, uploaded_file.name)
                st.session_state.extraction_result = result
                st.session_state.batch_results = None  # Clear stale batch results

                # Save PDF and extraction metadata to MongoDB for permanent audit trail.
                # The extraction_id links this PDF to all classification sessions
                # that are later created from its extracted products.
                extraction_id = str(uuid.uuid4())
                st.session_state.extraction_id = extraction_id
                try:
                    save_pdf_extraction(extraction_id, pdf_bytes, result)
                except Exception:
                    st.warning("PDF could not be saved to database (classification still works).")

                if result.products:
                    # Convert Pydantic models to plain dicts for data_editor
                    st.session_state.edited_products = [
                        p.model_dump() for p in result.products
                    ]
                else:
                    st.session_state.edited_products = None

    # ── Display extraction results ─────────────────────────────

    extraction = st.session_state.extraction_result
    classify_batch = False  # Will be set True by button press if products exist

    if extraction is not None:
        # ── Right column: extraction metadata ──────────────────
        with col_right:
            if extraction.error:
                st.error(f"Extraction failed: {extraction.error}")
            else:
                st.success(
                    f"Extracted **{len(extraction.products)}** products "
                    f"from **{extraction.metadata.filename}**"
                )

            # Metrics row: product count, extraction time, token usage
            m1, m2, m3 = st.columns(3)
            m1.metric("Products", len(extraction.products))
            m2.metric("Time", f"{extraction.metadata.extraction_time_s:.1f}s")
            m3.metric(
                "Tokens",
                f"{extraction.metadata.input_tokens + extraction.metadata.output_tokens:,}",
            )
            st.caption(
                f"Model: {extraction.metadata.extraction_model}  |  "
                f"File: {extraction.metadata.file_size_bytes / 1024:.0f} KB"
            )

        # ── Right column: editable product table ───────────────
        # Uses st.data_editor for inline editing. Users can:
        #   - Toggle "Classify?" checkbox to include/exclude products
        #   - Edit any cell (description, quantity, etc.)
        #   - Add or remove rows via num_rows="dynamic"
        # Edits are synced back to session state on every rerun.

        if st.session_state.edited_products:
            with col_right:
                st.divider()
                st.markdown("#### Extracted products — review & edit")
                st.caption(
                    "Edit descriptions, toggle selection, or remove rows before classification."
                )

                df = pd.DataFrame(st.session_state.edited_products)

                # Reorder columns: checkbox first, description prominent, rest after
                display_cols = ["selected", "description", "quantity", "unit",
                                "unit_price", "currency", "total_value", "origin_country"]
                display_cols = [c for c in display_cols if c in df.columns]
                df = df[display_cols]

                edited_df = st.data_editor(
                    df,
                    use_container_width=True,
                    num_rows="dynamic",  # Allow adding/removing rows
                    column_config={
                        "selected": st.column_config.CheckboxColumn("Classify?", default=True),
                        "description": st.column_config.TextColumn("Description", width="large"),
                        "quantity": st.column_config.NumberColumn("Qty"),
                        "unit": st.column_config.TextColumn("Unit", width="small"),
                        "unit_price": st.column_config.NumberColumn("Unit price"),
                        "currency": st.column_config.TextColumn("Curr.", width="small"),
                        "total_value": st.column_config.NumberColumn("Total"),
                        "origin_country": st.column_config.TextColumn("Origin", width="small"),
                    },
                )

                # Sync edits back to session state
                st.session_state.edited_products = edited_df.to_dict("records")

                # Count how many products the user has selected for classification
                selected_count = sum(
                    1 for p in st.session_state.edited_products if p.get("selected", True)
                )

                st.divider()
                # ── Batch classify button ──────────────────────────
                classify_batch = st.button(
                    f"Classify {selected_count} selected products",
                    type="primary",
                    disabled=selected_count == 0,
                    use_container_width=True,
                )

    # ── Batch classification loop ──────────────────────────────
    # Runs sequentially through selected products. Each call to
    # classify_product_top3() takes 30-60s and creates its own
    # MongoDB session. Progress is shown via st.status + st.progress.

    if classify_batch and st.session_state.edited_products:
        # Filter to selected products with non-empty descriptions
        selected = [
            (i, p) for i, p in enumerate(st.session_state.edited_products)
            if p.get("selected", True) and p.get("description", "").strip()
        ]
        st.session_state.batch_results = []

        with col_right:
            with st.status(f"Classifying {len(selected)} products...", expanded=True) as status:
                progress = st.progress(0.0)
                label = st.empty()

                for idx, (prod_idx, product) in enumerate(selected):
                    desc = product["description"].strip()
                    label.write(f"**[{idx + 1}/{len(selected)}]** {desc[:80]}...")
                    progress.progress(idx / len(selected))

                    # Build extraction context so the classification session
                    # links back to the source PDF in MongoDB.
                    extraction_context = None
                    if st.session_state.extraction_id and st.session_state.extraction_result:
                        meta = st.session_state.extraction_result.metadata
                        extraction_context = {
                            "extraction_id": st.session_state.extraction_id,
                            "filename": meta.filename,
                            "product_index": prod_idx,
                            "extraction_model": meta.extraction_model,
                            "extraction_tokens": {
                                "input": meta.input_tokens,
                                "output": meta.output_tokens,
                            },
                            "extraction_latency_s": meta.extraction_time_s,
                        }

                    start = time.time()
                    try:
                        results = classify_product_top3(
                            G, desc, extraction_context=extraction_context,
                        )
                        error = None
                    except Exception as e:
                        results = None
                        error = str(e)

                    st.session_state.batch_results.append({
                        "description": desc,
                        "product_index": prod_idx,
                        "results": results,
                        "error": error,
                        "elapsed": time.time() - start,
                    })

                progress.progress(1.0)
                ok = sum(1 for r in st.session_state.batch_results if r["results"])
                fail = len(st.session_state.batch_results) - ok
                status.update(
                    label=f"Done: {ok} classified, {fail} failed",
                    state="complete" if fail == 0 else "error",
                    expanded=False,
                )

    # ── Batch results display ──────────────────────────────────
    # Renders whenever batch_results is populated (persists across
    # Streamlit reruns). Each product gets an expander with the
    # best-match code in the header for quick scanning.

    if st.session_state.batch_results:
        with col_right:
            st.divider()
            st.markdown("#### Classification results")

            # Summary metrics
            batch = st.session_state.batch_results
            total = len(batch)
            success = sum(1 for r in batch if r["results"])
            failed = total - success
            total_time = sum(r["elapsed"] for r in batch)
            total_api = sum(
                sum(cr.api_calls for cr in r["results"])
                for r in batch if r["results"]
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Products", total)
            m2.metric("Success", success)
            m3.metric("Total time", f"{total_time:.0f}s")
            m4.metric("API calls", total_api)

            # Per-product expanders
            for entry in batch:
                if entry["error"]:
                    with st.expander(f"❌ {entry['description'][:60]}"):
                        st.error(f"Classification failed: {entry['error']}")
                        st.caption(f"Time: {entry['elapsed']:.1f}s")
                elif entry["results"]:
                    best = entry["results"][0]
                    conf = best.path[-1].chosen.confidence if best.path else "?"
                    icon = CONF_DISPLAY.get(conf, {}).get("icon", "⚪")
                    header = f"{icon} {best.final_code} — {entry['description'][:50]}"

                    with st.expander(header):
                        _render_result(best, "Best match", expanded_path=False)
                        if len(entry["results"]) > 1:
                            st.divider()
                            for i, alt in enumerate(entry["results"][1:], 2):
                                _render_result(alt, f"Alternative #{i}", expanded_path=False)
                        st.caption(f"Time: {entry['elapsed']:.1f}s")

            # Re-classify button
            if st.button("Re-classify selected products", use_container_width=True):
                st.session_state.batch_results = None
                st.rerun()

    elif not extract_pressed:
        # No extraction yet — show onboarding instructions in right column
        with col_right:
            st.markdown("#### How it works")
            st.markdown(
                "1. Upload a commercial invoice or packing list (PDF)\n"
                "2. Click **Extract products** — AI reads the document\n"
                "3. Review and edit the extracted product list\n"
                "4. Classify all selected products at once"
            )
