"""Parsing of Tullverket's XML files (full distribution).

Streams large XML files with iterparse for low memory usage.
Based on BaseDataExport.xsd and Tariff_Fildistribution_Specifikation_EN_2.9.pdf.

Exports:
    - parse_goods_nomenclature()  → commodity codes with SV/EN descriptions
    - parse_declarable()          → declarable codes (import/export)
    - parse_measures()            → duty rates, CBAM, antidumping
    - parse_footnotes()           → footnote texts (SV/EN)
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import structlog

from src.config import MEASURE_TYPES_TO_EXTRACT, PARENT_LENGTHS

log = structlog.get_logger()

# Namespace used by Tullverket in all XML files
NS = "http://www.arcticgroup.se/tariff/arctictariff/export"


def _attr(name: str) -> str:
    """Build a fully qualified attribute name with Tullverket's namespace."""
    return f"{{{NS}}}{name}"


# ── Dataclasses for parsed elements ──────────────────────────────


@dataclass
class GoodsNomenclatureItem:
    """A commodity code from GoodsNomenclature.xml.

    Fields extracted per BaseDataExport.xsd:
      - goodsNomenclatureCode: 10-digit code (pattern [0-9]{10})
      - productLineSuffix: "80" = declarable, "10"/"20" = heading
      - quantityIndents: indentation level (pattern [0-9]{2})
      - description_sv/en: descriptions per language
      - footnote_ids: associated footnotes (footnoteType + footnoteId)
      - group_ids: group memberships (type:id)
      - national: 0 = EU code, 1 = national
    """

    code: str                        # 10 digits, e.g. "0101210000"
    suffix: str                      # "80", "10", "20" etc.
    indent: int                      # quantityIndents as int
    description_sv: str              # Swedish description
    description_en: str              # English description
    national: bool                   # True = national code
    date_start: str                  # Validity start date
    date_end: str | None             # None = still active
    footnote_ids: list[str] = field(default_factory=list)
    group_ids: list[str] = field(default_factory=list)


@dataclass
class DeclarableCode:
    """A declarable code from DeclarableGoodsNomenclature.xml."""

    code: str                        # 8 or 10 digits
    code_type: str                   # "E" = export, "I" = import
    date_start: str


@dataclass
class MeasureItem:
    """A relevant measure from Measure.xml (filtered)."""

    goods_code: str                  # 10-digit commodity code
    measure_type: str                # E.g. "103", "775", "552"
    geo_area: str                    # Geographical area, e.g. "1011"
    date_start: str
    date_end: str | None             # None = active
    duty_amount: float | None        # Duty rate (if measureComponent exists)
    duty_expression: str | None      # "01" = ad valorem, "04" = specific etc.
    measurement_unit: str | None     # E.g. "TNE", "DTN"
    monetary_unit: str | None        # E.g. "EUR", "SEK"
    national: bool


@dataclass
class FootnoteItem:
    """A footnote from Footnote.xml."""

    footnote_type: str               # E.g. "NC", "TN", "TM"
    footnote_id: str                 # E.g. "018", "053"
    description_sv: str
    description_en: str


# ── Parsers ───────────────────────────────────────────────────────


def parse_goods_nomenclature(xml_path: Path) -> Iterator[GoodsNomenclatureItem]:
    """Stream commodity codes from GoodsNomenclature.xml.

    Yields:
        GoodsNomenclatureItem for each <goodsNomenclature> element.
        Takes the latest (newest) description period per language.

    Memory-efficient: uses iterparse and clears elements continuously.
    """
    log.info("parsing_goods_nomenclature", file=str(xml_path))
    count = 0
    errors = 0

    for event, elem in ET.iterparse(str(xml_path), events=["end"]):
        if elem.tag != _attr("goodsNomenclature"):
            continue

        try:
            code = elem.get(_attr("goodsNomenclatureCode"), "")
            suffix = elem.get(_attr("productLineSuffix"), "")
            national_val = elem.get(_attr("national"), "0")
            date_start = elem.get(_attr("dateStart"), "")
            date_end = elem.get(_attr("dateEnd"))

            # Get indent from goodsNomenclatureIndent
            indent_elem = elem.find(_attr("goodsNomenclatureIndent"))
            indent = 0
            if indent_elem is not None:
                qi = indent_elem.get(_attr("quantityIndents"), "00")
                indent = int(qi)

            # Get descriptions — take latest period (last in XML = newest)
            desc_sv = ""
            desc_en = ""
            for period in elem.findall(_attr("goodsNomenclatureDescriptionPeriod")):
                for desc in period.findall(_attr("goodsNomenclatureDescription")):
                    lang = desc.get(_attr("languageId"), "")
                    text = desc.get(_attr("description"), "")
                    if lang == "SV":
                        desc_sv = text
                    elif lang == "EN":
                        desc_en = text

            # Get footnote associations
            footnote_ids = []
            for fn in elem.findall(_attr("goodsNomenclatureFootnoteAssociation")):
                fn_type = fn.get(_attr("footnoteType"), "")
                fn_id = fn.get(_attr("footnoteId"), "")
                footnote_ids.append(f"{fn_type}{fn_id}")

            # Get group memberships
            group_ids = []
            for grp in elem.findall(_attr("goodsNomenclatureGroupMembership")):
                grp_type = grp.get(_attr("goodsNomenclatureGroupType"), "")
                grp_id = grp.get(_attr("goodsNomenclatureGroupId"), "")
                group_ids.append(f"{grp_type}:{grp_id}")

            count += 1
            yield GoodsNomenclatureItem(
                code=code,
                suffix=suffix,
                indent=indent,
                description_sv=desc_sv,
                description_en=desc_en,
                national=national_val == "1",
                date_start=date_start,
                date_end=date_end,
                footnote_ids=footnote_ids,
                group_ids=group_ids,
            )

        except Exception:
            errors += 1
            log.warning("parse_error_goods", code=elem.get(_attr("goodsNomenclatureCode"), "?"))

        finally:
            # Free memory — critical for 34 MB XML
            elem.clear()

    log.info(
        "goods_nomenclature_complete",
        count=count,
        errors=errors,
    )


def parse_declarable(xml_path: Path) -> Iterator[DeclarableCode]:
    """Stream declarable codes from DeclarableGoodsNomenclature.xml.

    Type E = export code (8-digit CN), Type I = import code (10-digit Taric).
    """
    log.info("parsing_declarable", file=str(xml_path))
    count = 0

    for event, elem in ET.iterparse(str(xml_path), events=["end"]):
        if elem.tag != _attr("declarableGoodsNomenclature"):
            continue

        code = elem.get(_attr("goodsNomenclatureCode"), "")
        code_type = elem.get(_attr("type"), "")
        date_start = elem.get(_attr("dateStart"), "")

        count += 1
        yield DeclarableCode(code=code, code_type=code_type, date_start=date_start)
        elem.clear()

    log.info("declarable_complete", count=count)


def parse_measures(xml_path: Path) -> Iterator[MeasureItem]:
    """Stream relevant measures from Measure.xml (783,000+ elements).

    Filters to only measure types in MEASURE_TYPES_TO_EXTRACT:
      - 103: Third-country duty (ad valorem or specific)
      - 112: Autonomous duty suspension
      - 551/552/554: Antidumping
      - 775: CBAM
      - 776/777: EUDR

    Filters active measures, but includes CBAM/EUDR/antidumping
    even with dateEnd (to flag which codes are COVERED).

    Yields:
        MeasureItem with duty rate components (if they exist).
    """
    # Types to include even with dateEnd (flags, not duty calculation)
    from src.config import MEASURE_TYPE_CBAM, MEASURE_TYPES_ANTIDUMPING, MEASURE_TYPES_EUDR

    include_with_end_date = {MEASURE_TYPE_CBAM} | MEASURE_TYPES_ANTIDUMPING | MEASURE_TYPES_EUDR

    log.info("parsing_measures", file=str(xml_path))
    count = 0
    skipped = 0

    for event, elem in ET.iterparse(str(xml_path), events=["end"]):
        if elem.tag != _attr("measure"):
            continue

        measure_type = elem.get(_attr("measureType"), "")
        date_end = elem.get(_attr("dateEnd"))

        # Filter: only relevant types
        if measure_type not in MEASURE_TYPES_TO_EXTRACT:
            skipped += 1
            elem.clear()
            continue

        # Active filter: duties (103/112) require active, flags (CBAM etc) always included
        if date_end is not None and measure_type not in include_with_end_date:
            skipped += 1
            elem.clear()
            continue

        goods_code = elem.get(_attr("goodsNomenclatureCode"), "")
        geo_area = elem.get(_attr("geographicalAreaId"), "")
        date_start = elem.get(_attr("dateStart"), "")
        national_val = elem.get(_attr("national"), "0")

        # Extract duty rate component (measureComponent)
        # A measure can have multiple components — we take the primary (lowest sequence)
        duty_amount = None
        duty_expression = None
        measurement_unit = None
        monetary_unit = None

        for comp in elem.findall(_attr("measureComponent")):
            da = comp.get(_attr("dutyAmount"))
            if da is not None:
                duty_amount = float(da)
                duty_expression = comp.get(_attr("dutyExpressionId"), "")
                measurement_unit = comp.get(_attr("measurementUnitCode")) or None
                monetary_unit = comp.get(_attr("monetaryUnitCode")) or None
                break  # Take first (primary) component

        count += 1
        yield MeasureItem(
            goods_code=goods_code,
            measure_type=measure_type,
            geo_area=geo_area,
            date_start=date_start,
            date_end=None,
            duty_amount=duty_amount,
            duty_expression=duty_expression,
            measurement_unit=measurement_unit,
            monetary_unit=monetary_unit,
            national=national_val == "1",
        )
        elem.clear()

    log.info(
        "measures_complete",
        extracted=count,
        skipped=skipped,
    )


def parse_footnotes(xml_path: Path) -> dict[str, FootnoteItem]:
    """Parse Footnote.xml into a lookup dict: "NC018" → FootnoteItem.

    Returns a dict instead of iterator — 4,570 footnotes fit in memory.
    Takes the latest (newest) description period per language.
    """
    log.info("parsing_footnotes", file=str(xml_path))
    result: dict[str, FootnoteItem] = {}

    for event, elem in ET.iterparse(str(xml_path), events=["end"]):
        if elem.tag != _attr("footnote"):
            continue

        fn_type = elem.get(_attr("footnoteType"), "")
        fn_id = elem.get(_attr("footnoteId"), "")
        key = f"{fn_type}{fn_id}"

        # Get latest description per language
        desc_sv = ""
        desc_en = ""
        for period in elem.findall(_attr("footnoteDescriptionPeriod")):
            for desc in period.findall(_attr("footnoteDescription")):
                lang = desc.get(_attr("languageId"), "")
                text = desc.get(_attr("description"), "")
                if lang == "SV":
                    desc_sv = text
                elif lang == "EN":
                    desc_en = text

        result[key] = FootnoteItem(
            footnote_type=fn_type,
            footnote_id=fn_id,
            description_sv=desc_sv,
            description_en=desc_en,
        )
        elem.clear()

    log.info("footnotes_complete", count=len(result))
    return result


# ── Helper functions ──────────────────────────────────────────────


def significant_code(code10: str, hier_pos: int) -> str:
    """Extract the significant part of a 10-digit code.

    Examples:
        significant_code("0101210000", 6) → "010121"
        significant_code("0101291010", 10) → "0101291010"
        significant_code("0100000000", 2) → "01"
    """
    return code10[:hier_pos]


def determine_hier_pos(code10: str) -> int:
    """Determine hierarchy position (Hier. Pos.) based on trailing zeros.

    A 10-digit code with 8 trailing zeros → Hier.Pos 2 (chapter)
    A 10-digit code with 6 trailing zeros → Hier.Pos 4 (HS heading)
    etc.

    Returns:
        2, 4, 6, 8 or 10.
    """
    stripped = code10.rstrip("0")
    sig_len = len(stripped)

    if sig_len <= 2:
        return 2
    elif sig_len <= 4:
        return 4
    elif sig_len <= 6:
        return 6
    elif sig_len <= 8:
        return 8
    else:
        return 10


def find_parent_code(sig_code: str) -> str | None:
    """Find the nearest parent by walking up the hierarchy.

    Examples:
        find_parent_code("0101291010") → "01012910"  (CN8)
        find_parent_code("01012910")   → "010129"    (HS6)
        find_parent_code("010129")     → "0101"      (HS4)
        find_parent_code("0101")       → "01"        (chapter)
        find_parent_code("01")         → None        (chapter connects to section)
    """
    code_len = len(sig_code)

    if code_len in PARENT_LENGTHS:
        return sig_code[: PARENT_LENGTHS[code_len]]

    return None


def _format_amount(amount: float) -> str:
    """Format a numeric duty amount, dropping '.0' for whole numbers.

    Args:
        amount: The duty amount value.

    Returns:
        String representation without unnecessary decimals.
    """
    return str(int(amount)) if amount == int(amount) else str(amount)


def format_duty(
    duty_amount: float | None,
    duty_expression: str | None,
    measurement_unit: str | None,
    monetary_unit: str | None,
) -> str | None:
    """Format a duty rate as a readable string.

    Handles two cases:
      - Ad valorem (percentage): no unit → "6.5%"
      - Specific duty (with unit): "2.6 EUR/TNE"

    Args:
        duty_amount: The duty rate value (None = no duty component).
        duty_expression: Duty expression ID ("01" = ad valorem, "04" = specific, etc.).
        measurement_unit: Unit code (e.g. "TNE", "DTN"), or None for ad valorem.
        monetary_unit: Currency code (e.g. "EUR"), or None for ad valorem.

    Returns:
        Formatted string, or None if duty_amount is None.
    """
    if duty_amount is None:
        return None

    amount_str = _format_amount(duty_amount)

    # Ad valorem (percentage) — no unit means percentage rate
    if not measurement_unit and not monetary_unit:
        return f"{amount_str}%"

    # Specific duty with unit (e.g. "2.6 EUR/TNE")
    parts = [amount_str]
    if monetary_unit:
        parts.append(monetary_unit)
    if measurement_unit:
        parts.append(f"/{measurement_unit}")

    return " ".join(parts).replace(" /", "/")
