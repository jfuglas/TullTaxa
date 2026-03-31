"""Streamlit GUI for the TullTaxa AI tariff classifier.

Run: streamlit run gui/app.py
"""

import sys
import pickle
import time
from pathlib import Path

# Ensure project root is on sys.path so `src.*` imports work
# regardless of working directory when Streamlit launches.
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, _PROJECT_ROOT)

# Load .env (contains ANTHROPIC_API_KEY) before any src imports
from dotenv import load_dotenv
load_dotenv(Path(_PROJECT_ROOT) / ".env", override=True)

import anthropic
import streamlit as st

from src.classifier import classify_product_top3
from src.config import GRAPH_PATH

# ── Page config ──────────────────────────────────────────────────

st.set_page_config(
    page_title="TullTaxa AI — Tariff Classifier",
    page_icon="📦",
    layout="centered",
)

# ── Cache the graph so it loads only once ────────────────────────


@st.cache_resource
def load_graph():
    """Load the tariff graph from pickle, cached across Streamlit reruns.

    The @st.cache_resource decorator ensures the graph (~9 MB pickle)
    is loaded only once and shared across all sessions. Calls st.stop()
    if the pickle file is missing.
    """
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
# Maps confidence level → icon and label for the UI

CONF_DISPLAY = {
    "high":   {"icon": "🟢", "label": "High"},
    "medium": {"icon": "🟡", "label": "Medium"},
    "low":    {"icon": "🔴", "label": "Low"},
}

# ── UI ───────────────────────────────────────────────────────────

st.title("📦 TullTaxa AI — Tariff Classifier")
st.caption(f"Graph: {G.number_of_nodes():,} nodes  |  Top-3 classification")

# Product description input
product_desc = st.text_area(
    "Product description",
    height=120,
    max_chars=2000,
    placeholder="Enter a product description in any language...",
)

# Trade details (placeholders — not used in classification yet)
with st.expander("Trade details (not yet used in classification)", expanded=False):
    col1, col2 = st.columns(2)
    with col1:
        export_country = st.selectbox("Export country", COUNTRIES, index=COUNTRIES.index("EU"))
    with col2:
        import_country = st.selectbox("Import country", COUNTRIES, index=0)

    col3, col4 = st.columns([2, 1])
    with col3:
        product_value = st.number_input("Product value", min_value=0.0, value=0.0, step=100.0)
    with col4:
        currency = st.selectbox("Currency", CURRENCIES, index=0)

# Classify button
if st.button("Classify", type="primary", disabled=not product_desc.strip()):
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

    if not results:
        st.error("Classification failed — no results returned.")
    else:
        # Summary bar
        total_api = sum(r.api_calls for r in results)

        st.divider()
        m1, m2 = st.columns(2)
        m1.metric("API calls", total_api)
        m2.metric("Time", f"{elapsed:.1f}s")

        # Results
        st.divider()
        for i, result in enumerate(results):
            if not result.path:
                continue

            final_conf = result.path[-1].chosen.confidence
            icon = CONF_DISPLAY.get(final_conf, {}).get("icon", "⚪")
            rank = "Best match" if i == 0 else f"Alternative #{i + 1}"

            st.subheader(f"{icon} {rank}: `{result.final_code}`")
            st.write(f"**{result.final_description}**")

            # Path through the tariff (expandable)
            with st.expander("Classification path", expanded=(i == 0)):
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

            # Show top-3 BTI evidence (section-level RAG)
            if i == 0 and result.bti_matches_top3:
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
            if i < len(results) - 1:
                st.divider()
