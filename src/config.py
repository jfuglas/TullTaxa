"""Centralized configuration for the tariff classifier.

All tunable constants (model, paths, measure types, hierarchy mappings)
and shared helpers live here so every module imports from one place.
"""

from pathlib import Path

# ── LLM settings ─────────────────────────────────────────────────
# Change this number to switch model:
#   1 = Sonnet 4.6  ($3/$15 per M tokens — fast, good accuracy)
#   2 = Opus 4.6    ($5/$25 per M tokens — slower, best accuracy)
MODEL_CHOICE = 2

_MODELS = {
    1: "claude-sonnet-4-6",
    2: "claude-opus-4-6",
}
ANTHROPIC_MODEL = _MODELS[MODEL_CHOICE]

TEMPERATURE = 0.1
MAX_TOKENS = 400
MAX_RETRIES = 1  # Retries on failed response parsing

# ── File paths ───────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRAPH_PATH = str(_PROJECT_ROOT / "graph.pickle")

# Swedish Customs (Tullverket) XML files (full distribution)
XML_DIR = _PROJECT_ROOT / "TullTaxaXML"
GOODS_NOMENCLATURE_XML = XML_DIR / "GoodsNomenclature_f80e2294-90ce-4748-82e3-69f6f7412d3a_260302.xml.xml"
DECLARABLE_XML = XML_DIR / "DeclarableGoodsNomenclature_f80e2294-90ce-4748-82e3-69f6f7412d3a_260302.xml.xml"
MEASURE_XML = XML_DIR / "Measure_f80e2294-90ce-4748-82e3-69f6f7412d3a_260302.xml.xml"
FOOTNOTE_XML = XML_DIR / "Footnote_f80e2294-90ce-4748-82e3-69f6f7412d3a_260302.xml.xml"
MEASURE_TYPE_XML = XML_DIR / "MeasureType_f80e2294-90ce-4748-82e3-69f6f7412d3a_260302.xml.xml"

# Fallback: NomenclatureSV.xlsx (if XML files are missing)
NOMENCLATURE_XLSX_PATH = _PROJECT_ROOT / "NomenclatureSV.xlsx"

# ── Measure types to extract ─────────────────────────────────────
# Series C = duties
MEASURE_TYPE_THIRD_COUNTRY_DUTY = "103"
MEASURE_TYPE_AUTONOMOUS_SUSPENSION = "112"

# Series D = antidumping
MEASURE_TYPES_ANTIDUMPING = {"551", "552", "554"}

# Series B = restrictions/controls
MEASURE_TYPE_CBAM = "775"
MEASURE_TYPES_EUDR = {"776", "777"}

# All measure types we extract from Measure.xml
MEASURE_TYPES_TO_EXTRACT = (
    {MEASURE_TYPE_THIRD_COUNTRY_DUTY, MEASURE_TYPE_AUTONOMOUS_SUSPENSION}
    | MEASURE_TYPES_ANTIDUMPING
    | {MEASURE_TYPE_CBAM}
    | MEASURE_TYPES_EUDR
)

# ── Hierarchy levels ─────────────────────────────────────────────
# Mapping: number of significant digits in code → graph level
HIER_POS_TO_LEVEL = {2: 2, 4: 3, 6: 4, 8: 5, 10: 6}

LEVEL_NAMES = {
    0: "ROOT",
    1: "Section",
    2: "Chapter (2-digit)",
    3: "HS heading (4-digit)",
    4: "Subheading (6-digit)",
    5: "CN code (8-digit)",
    6: "Taric code (10-digit)",
}

# ── Hierarchy navigation ────────────────────────────────────────
# Maps code length → parent code length (walk up the tree)
PARENT_LENGTHS = {10: 8, 8: 6, 6: 4, 4: 2}

# ── Confidence sorting ──────────────────────────────────────────
# Lower value = higher confidence (used for sorting results)
CONFIDENCE_ORDER = {"high": 0, "medium": 1, "low": 2}


# ── Shared helpers ──────────────────────────────────────────────


def get_node_description(node_data: dict) -> str:
    """Return the best available description from a graph node's attributes.

    Prefers the official EU Combined Nomenclature English text,
    falling back to Swedish if English is missing.

    Args:
        node_data: Dictionary of graph node attributes.

    Returns:
        The best available description string.
    """
    return (
        node_data.get("full_description")      # Heading + leaf, e.g. "Horses: Purebred breeding animals"
        or node_data.get("description_en")     # Official EU CN English text
        or node_data.get("description_sv")     # Swedish fallback
        or ""
    )
