"""Build a NetworkX DiGraph from Tullverket's XML files.

Primary source: GoodsNomenclature.xml + DeclarableGoodsNomenclature.xml + Measure.xml
Fallback: pyhscodes (if XML files are missing)

The graph represents the tariff hierarchy with 7 levels:
  ROOT (0) → Section (1) → Chapter (2) → HS heading (3)
    → Subheading (4) → CN code (5) → Taric code (6)
"""

from __future__ import annotations

import pickle
import time
from collections import defaultdict
from pathlib import Path

import networkx as nx
import structlog

from src.config import (
    DECLARABLE_XML,
    FOOTNOTE_XML,
    GOODS_NOMENCLATURE_XML,
    GRAPH_PATH,
    HIER_POS_TO_LEVEL,
    LEVEL_NAMES,
    MEASURE_TYPE_AUTONOMOUS_SUSPENSION,
    MEASURE_TYPE_CBAM,
    MEASURE_TYPE_THIRD_COUNTRY_DUTY,
    MEASURE_TYPES_ANTIDUMPING,
    MEASURE_TYPES_EUDR,
    MEASURE_XML,
)
from src.xml_parser import (
    DeclarableCode,
    GoodsNomenclatureItem,
    MeasureItem,
    determine_hier_pos,
    find_parent_code,
    format_duty,
    parse_declarable,
    parse_footnotes,
    parse_goods_nomenclature,
    parse_measures,
    significant_code,
)

log = structlog.get_logger()


# ── Section definitions (fixed, 21 sections) ─────────────────────
# Chapter-to-section mapping per the HS nomenclature.
# Source: pyhscodes.sections / Tullverket's CN structure.

SECTION_DEFINITIONS: list[dict] = [
    {"id": "I",     "name": "Live animals; animal products",                                                         "name_sv": "Levande djur och animalieprodukter",                     "chapters": range(1, 6)},
    {"id": "II",    "name": "Vegetable products",                                                                    "name_sv": "Vegetabiliska produkter",                                "chapters": range(6, 15)},
    {"id": "III",   "name": "Animal or vegetable fats and oils",                                                     "name_sv": "Animaliska och vegetabiliska fetter och oljor",           "chapters": range(15, 16)},
    {"id": "IV",    "name": "Prepared foodstuffs; beverages, spirits and vinegar; tobacco",                           "name_sv": "Livsmedelsberedningar; drycker; tobak",                   "chapters": range(16, 25)},
    {"id": "V",     "name": "Mineral products",                                                                      "name_sv": "Mineraliska produkter",                                   "chapters": range(25, 28)},
    {"id": "VI",    "name": "Products of the chemical or allied industries",                                          "name_sv": "Kemiska produkter",                                       "chapters": range(28, 39)},
    {"id": "VII",   "name": "Plastics and articles thereof; rubber and articles thereof",                              "name_sv": "Plast och plastvaror; gummi och gummivaror",              "chapters": range(39, 41)},
    {"id": "VIII",  "name": "Raw hides and skins, leather, furskins and articles thereof",                            "name_sv": "Hudar, skinn och lädervaror",                             "chapters": range(41, 44)},
    {"id": "IX",    "name": "Wood and articles of wood; wood charcoal; cork; manufactures of straw",                  "name_sv": "Trä och trävaror; kork; flätverk",                        "chapters": range(44, 47)},
    {"id": "X",     "name": "Pulp of wood; paper and paperboard and articles thereof",                                "name_sv": "Pappersmassa; papper och papp",                           "chapters": range(47, 50)},
    {"id": "XI",    "name": "Textiles and textile articles",                                                          "name_sv": "Textilvaror",                                             "chapters": range(50, 64)},
    {"id": "XII",   "name": "Footwear, headgear, umbrellas; prepared feathers; artificial flowers",                   "name_sv": "Skodon; hattar; paraplyer; konstgjorda blommor",          "chapters": range(64, 68)},
    {"id": "XIII",  "name": "Articles of stone, plaster, cement, ceramics, glass and glassware",                      "name_sv": "Varor av sten, gips, cement, glas och keramik",           "chapters": range(68, 71)},
    {"id": "XIV",   "name": "Natural or cultured pearls, precious stones, precious metals; imitation jewellery; coin", "name_sv": "Äkta pärlor, ädelstenar och metaller; bijouterier; mynt", "chapters": range(71, 72)},
    {"id": "XV",    "name": "Base metals and articles of base metal",                                                 "name_sv": "Oädla metaller och varor av oädla metaller",              "chapters": range(72, 84)},
    {"id": "XVI",   "name": "Machinery and mechanical appliances; electrical equipment",                               "name_sv": "Maskiner och apparater; elektrisk materiel",              "chapters": range(84, 86)},
    {"id": "XVII",  "name": "Vehicles, aircraft, vessels and associated transport equipment",                          "name_sv": "Fordon, luftfartyg och fartyg",                           "chapters": range(86, 90)},
    {"id": "XVIII", "name": "Optical, photographic, measuring, medical instruments; clocks; musical instruments",      "name_sv": "Optiska instrument; ur; musikinstrument",                 "chapters": range(90, 93)},
    {"id": "XIX",   "name": "Arms and ammunition; parts and accessories thereof",                                     "name_sv": "Vapen och ammunition",                                   "chapters": range(93, 94)},
    {"id": "XX",    "name": "Miscellaneous manufactured articles",                                                    "name_sv": "Diverse varor",                                           "chapters": range(94, 97)},
    {"id": "XXI",   "name": "Works of art, collectors' pieces and antiques",                                          "name_sv": "Konstverk, samlarföremål och antikviteter",               "chapters": range(97, 98)},
]

# Build chapter → section lookup
_CHAPTER_TO_SECTION: dict[int, str] = {}
for sec in SECTION_DEFINITIONS:
    for ch in sec["chapters"]:
        _CHAPTER_TO_SECTION[ch] = sec["id"]


def _chapter_num(code2: str) -> int | None:
    """Convert a 2-digit chapter string to int, or None."""
    try:
        return int(code2)
    except ValueError:
        return None


# ── Step 1: Build base graph from GoodsNomenclature.xml ──────────


def _build_base_graph(xml_path: Path) -> nx.DiGraph:
    """Build graph with nodes and edges from GoodsNomenclature.xml.

    Steps:
      1. Create ROOT + section nodes
      2. Iterate all suffix-80 items → create nodes
      3. Collect suffix-10/20/30 items → group_text per code
      4. Connect edges: child → parent via code length
      5. Connect chapters → sections
    """
    G = nx.DiGraph()

    # ROOT
    G.add_node("ROOT", description_sv="Alla varor", description_en="All goods", level=0)

    # Sections (level 1)
    for sec in SECTION_DEFINITIONS:
        G.add_node(
            sec["id"],
            description_sv=sec["name_sv"],
            description_en=sec["name"],
            level=1,
        )
        G.add_edge("ROOT", sec["id"])

    log.info("sections_added", count=len(SECTION_DEFINITIONS))

    # Collect all items in two passes:
    # Pass 1: suffix 80 → nodes
    # Pass 2: suffix 10/20/30 → group_text

    # We must stream twice (or collect all) — collect in memory
    # (~34 MB XML yields ~34,000 items, ~100 MB in memory = OK)
    suffix_80_items: list[GoodsNomenclatureItem] = []
    group_texts: dict[str, str] = {}     # code10 → heading text (SV)
    group_texts_en: dict[str, str] = {}  # code10 → heading text (EN)
    best_suffix: dict[str, str] = {}     # code10 → lowest suffix seen (to prefer "10" over "20"/"30")

    for item in parse_goods_nomenclature(xml_path):
        if item.suffix == "80":
            suffix_80_items.append(item)
        else:
            # Suffix 10/20/30 = group heading — save as context
            # If multiple suffixes exist for the same code, keep the lowest (prefer 10 over 20/30)
            if item.code not in best_suffix or item.suffix < best_suffix[item.code]:
                group_texts[item.code] = item.description_sv
                group_texts_en[item.code] = item.description_en
                best_suffix[item.code] = item.suffix

    log.info(
        "items_collected",
        suffix_80=len(suffix_80_items),
        group_headings=len(group_texts),
    )

    # Create nodes from suffix 80
    codes_added = 0
    skipped = 0

    for item in suffix_80_items:
        # Determine hierarchy level
        hier_pos = determine_hier_pos(item.code)
        graph_level = HIER_POS_TO_LEVEL.get(hier_pos)
        if graph_level is None:
            skipped += 1
            continue

        sig = significant_code(item.code, hier_pos)

        # Build full_description: "Horses: Purebred breeding animals"
        grp_sv = group_texts.get(item.code, "")
        grp_en = group_texts_en.get(item.code, "")
        if grp_en and item.description_en:
            full_desc = f"{grp_en}: {item.description_en}"
        elif grp_sv and item.description_sv:
            full_desc = f"{grp_sv}: {item.description_sv}"
        else:
            full_desc = item.description_en or item.description_sv

        G.add_node(
            sig,
            description_sv=item.description_sv,
            description_en=item.description_en,
            group_text_sv=grp_sv or None,
            group_text_en=grp_en or None,
            full_description=full_desc,
            level=graph_level,
            indent=item.indent,
            code10=item.code,
            product_line_suffix=item.suffix,
            national=item.national,
            date_start=item.date_start,
            footnote_ids=item.footnote_ids,
            group_ids=item.group_ids,
            # These are filled in later by the enrich steps
            declarable_import=False,
            declarable_export=False,
            duty_rate_pct=None,
            duty_specific=None,
            cbam=False,
            antidumping=False,
            eudr=False,
        )
        codes_added += 1

    log.info("nodes_added", count=codes_added, skipped=skipped)

    # Connect edges: child → parent
    edges_added = 0
    orphans = 0

    for node_id in list(G.nodes()):
        if node_id == "ROOT" or G.nodes[node_id].get("level") == 1:
            continue  # Sections are already connected

        data = G.nodes[node_id]
        level = data.get("level", 0)

        if level == 2:
            # Chapter → section
            ch_num = _chapter_num(node_id)
            section_id = _CHAPTER_TO_SECTION.get(ch_num) if ch_num else None
            if section_id and section_id in G:
                G.add_edge(section_id, node_id)
                edges_added += 1
            else:
                # Special chapters (98, 99) → ROOT
                G.add_edge("ROOT", node_id)
                edges_added += 1
                log.debug("chapter_without_section", code=node_id)
        else:
            # HS4/HS6/CN8/Taric10 → parent via code length
            parent = find_parent_code(node_id)
            if parent and parent in G:
                G.add_edge(parent, node_id)
                edges_added += 1
            else:
                # Gap — search upward until parent is found
                found = False
                current = parent
                while current:
                    if current in G:
                        G.add_edge(current, node_id)
                        edges_added += 1
                        found = True
                        break
                    current = find_parent_code(current)

                if not found:
                    # Last resort: connect to ROOT
                    G.add_edge("ROOT", node_id)
                    edges_added += 1
                    orphans += 1

    log.info("edges_added", count=edges_added, orphans=orphans)
    return G


# ── Step 2: Enrich with declarability ────────────────────────────


def _enrich_declarable(G: nx.DiGraph, xml_path: Path) -> None:
    """Mark nodes as declarable (import/export) from DeclarableGoodsNomenclature.xml.

    Codes may be 8-digit (export/CN) or 10-digit (import/Taric). Tries exact
    match first, then pads to 10 digits and resolves the significant part.
    """
    import_count = 0
    export_count = 0

    for item in parse_declarable(xml_path):
        code = item.code

        # Resolve to graph node: try exact match, then padded
        node_id = None
        if code in G:
            node_id = code
        else:
            padded = code.ljust(10, "0")
            hier_pos = determine_hier_pos(padded)
            sig = significant_code(padded, hier_pos)
            if sig in G:
                node_id = sig

        if node_id is None:
            continue

        if item.code_type == "I":
            G.nodes[node_id]["declarable_import"] = True
            import_count += 1
        elif item.code_type == "E":
            G.nodes[node_id]["declarable_export"] = True
            export_count += 1

    log.info("declarability_added", import_codes=import_count, export_codes=export_count)


# ── Step 3: Enrich with measures (duties, CBAM, antidumping) ─────


def _enrich_measures(G: nx.DiGraph, xml_path: Path) -> None:
    """Add duty rates, CBAM, antidumping, and EUDR flags from Measure.xml.

    Processes 783,000+ measure elements but only extracts types defined in
    MEASURE_TYPES_TO_EXTRACT (103, 112, 551/552/554, 775, 776/777).
    Third-country duty (103) with geo "1011" (all countries) is preferred.
    """
    duty_count = 0
    cbam_count = 0
    antidump_count = 0
    eudr_count = 0
    suspension_count = 0

    # Collect all duty rates per code (there may be multiple measures per code)
    # We use third-country duty (103) as standard duty, with 1011 (all countries) as geo
    duty_by_code: dict[str, MeasureItem] = {}

    for measure in parse_measures(xml_path):
        code = measure.goods_code

        # Match against graph node (10-digit → significant)
        hier_pos = determine_hier_pos(code)
        sig = significant_code(code, hier_pos)
        if sig not in G:
            continue

        mt = measure.measure_type

        if mt == MEASURE_TYPE_THIRD_COUNTRY_DUTY:
            # Third-country duty — prioritize geo "1011" (all countries)
            if sig not in duty_by_code or measure.geo_area == "1011":
                duty_by_code[sig] = measure
                duty_count += 1

        elif mt == MEASURE_TYPE_AUTONOMOUS_SUSPENSION:
            suspension_count += 1

        elif mt == MEASURE_TYPE_CBAM:
            G.nodes[sig]["cbam"] = True
            cbam_count += 1

        elif mt in MEASURE_TYPES_ANTIDUMPING:
            G.nodes[sig]["antidumping"] = True
            antidump_count += 1

        elif mt in MEASURE_TYPES_EUDR:
            G.nodes[sig]["eudr"] = True
            eudr_count += 1

    # Apply duty rates
    for sig, measure in duty_by_code.items():
        duty_str = format_duty(
            measure.duty_amount,
            measure.duty_expression,
            measure.measurement_unit,
            measure.monetary_unit,
        )
        # Ad valorem (percentage only, no unit) → duty_rate_pct
        if measure.duty_amount is not None and not measure.measurement_unit:
            G.nodes[sig]["duty_rate_pct"] = measure.duty_amount
        # Specific duty (with unit) → duty_specific
        if measure.measurement_unit:
            G.nodes[sig]["duty_specific"] = duty_str
        # Always save formatted string
        G.nodes[sig]["duty_display"] = duty_str

    log.info(
        "measures_added",
        duty_rates=len(duty_by_code),
        cbam=cbam_count,
        antidumping=antidump_count,
        eudr=eudr_count,
        suspensions=suspension_count,
    )


# ── Step 4: Enrich with footnotes ────────────────────────────────


def _enrich_footnotes(G: nx.DiGraph, xml_path: Path) -> None:
    """Copy footnote texts (SV/EN) from the parsed lookup to graph nodes.

    Only nodes that have footnote_ids associations (set during base graph build)
    receive footnote text. The footnote lookup (~4,570 items) fits in memory.
    """
    footnotes = parse_footnotes(xml_path)
    enriched = 0

    for node_id, data in G.nodes(data=True):
        fn_ids = data.get("footnote_ids", [])
        if not fn_ids:
            continue

        fn_texts_sv = []
        fn_texts_en = []
        for fn_key in fn_ids:
            fn = footnotes.get(fn_key)
            if fn:
                if fn.description_sv:
                    fn_texts_sv.append(fn.description_sv)
                if fn.description_en:
                    fn_texts_en.append(fn.description_en)

        if fn_texts_sv or fn_texts_en:
            G.nodes[node_id]["footnotes_sv"] = fn_texts_sv
            G.nodes[node_id]["footnotes_en"] = fn_texts_en
            enriched += 1

    log.info("footnotes_added", enriched_nodes=enriched, total_footnotes=len(footnotes))


# ── Main function: build complete graph ───────────────────────────


def build_graph_from_xml() -> nx.DiGraph:
    """Build complete graph from Tullverket's XML files.

    Pipeline:
      1. GoodsNomenclature.xml → nodes + edges + SV/EN descriptions
      2. DeclarableGoodsNomenclature.xml → declarable import/export
      3. Measure.xml → duty rates, CBAM, antidumping, EUDR
      4. Footnote.xml → footnote texts

    Returns:
        A DiGraph with ~22,000 nodes and rich metadata per node.

    Raises:
        FileNotFoundError: If any XML file is missing.
    """
    t_start = time.time()

    # Check that XML files exist
    for path, name in [
        (GOODS_NOMENCLATURE_XML, "GoodsNomenclature"),
        (DECLARABLE_XML, "DeclarableGoodsNomenclature"),
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"{name} missing: {path}\n"
                f"Download from https://distr.tullverket.se/distr/tulltaxan/xml/tot/"
            )

    # Step 1: Base graph
    log.info("step_1_base_graph")
    G = _build_base_graph(GOODS_NOMENCLATURE_XML)

    # Step 2: Declarability
    log.info("step_2_declarability")
    _enrich_declarable(G, DECLARABLE_XML)

    # Step 3: Measures (optional — file is 736 MB)
    if MEASURE_XML.exists():
        log.info("step_3_measures", file_size_mb=round(MEASURE_XML.stat().st_size / 1024 / 1024))
        _enrich_measures(G, MEASURE_XML)
    else:
        log.warning("measure_xml_missing", path=str(MEASURE_XML))

    # Step 4: Footnotes (optional)
    if FOOTNOTE_XML.exists():
        log.info("step_4_footnotes")
        _enrich_footnotes(G, FOOTNOTE_XML)
    else:
        log.warning("footnote_xml_missing", path=str(FOOTNOTE_XML))

    elapsed = time.time() - t_start
    log.info("graph_built", seconds=round(elapsed, 1))

    return G


# ── Fallback: pyhscodes (as before) ──────────────────────────────


def build_hs_graph() -> nx.DiGraph:
    """Build a simplified 3-level graph from pyhscodes (fallback if XML is missing).

    Only covers sections → chapters → HS4 → HS6. Does not include CN8/Taric10
    or duty/CBAM data. Used when the full Tullverket XML files are not available.
    """
    import pyhscodes

    G = nx.DiGraph()
    G.add_node("ROOT", description_sv="Alla varor", description_en="All goods", level=0)

    # Sections — use our definitions for bilingual names, fall back to pyhscodes
    _sec_en = {s["id"]: s["name"]    for s in SECTION_DEFINITIONS}
    _sec_sv = {s["id"]: s["name_sv"] for s in SECTION_DEFINITIONS}
    for section in pyhscodes.sections:
        G.add_node(
            section.section,
            description_sv=_sec_sv.get(section.section, section.name),
            description_en=_sec_en.get(section.section, section.name),
            display_name=section.display_name,
            level=1,
        )
        G.add_edge("ROOT", section.section)

    # Codes
    _level_map = {"2": 2, "4": 3, "6": 4}
    for code in pyhscodes.hscodes:
        if code.hscode == "TOTAL":
            continue
        graph_level = _level_map.get(str(code.level))
        if graph_level is None:
            continue

        G.add_node(
            code.hscode,
            description_sv=code.description,
            description_en=code.description,
            level=graph_level,
            section=code.section,
            cbam=bool(code.CBAM),
            eudr=bool(code.EUDR),
        )

        if code.is_chapter:
            parent = code.section if code.section != "TOTAL" and code.section in G else "ROOT"
            G.add_edge(parent, code.hscode)
        elif code.parent in G:
            G.add_edge(code.parent, code.hscode)

    return G


# ── Statistics ────────────────────────────────────────────────────


def print_statistics(G: nx.DiGraph) -> None:
    """Print detailed statistics: node counts per level, declarability, measures, and descriptions."""
    print(f"\n{'='*60}")
    print("GRAPH STATISTICS — Tariff tree structure")
    print(f"{'='*60}")
    print(f"Total nodes:  {G.number_of_nodes():>8}")
    print(f"Total edges:  {G.number_of_edges():>8}")

    # Nodes per level
    level_counts: dict[int, int] = defaultdict(int)
    for _, data in G.nodes(data=True):
        level_counts[data.get("level", -1)] += 1

    print(f"\n{'Level':<35} {'Count':>8}")
    print(f"{'-'*45}")
    for lvl in sorted(level_counts):
        name = LEVEL_NAMES.get(lvl, f"Level {lvl}")
        print(f"  {name:<33} {level_counts[lvl]:>8}")

    # Declarability
    decl_import = sum(1 for _, d in G.nodes(data=True) if d.get("declarable_import"))
    decl_export = sum(1 for _, d in G.nodes(data=True) if d.get("declarable_export"))
    print(f"\n{'Declarability':<35}")
    print(f"  {'Import (Taric 10-digit)':<33} {decl_import:>8}")
    print(f"  {'Export (CN 8-digit)':<33} {decl_export:>8}")

    # Measures
    has_duty = sum(1 for _, d in G.nodes(data=True) if d.get("duty_rate_pct") is not None or d.get("duty_specific"))
    has_cbam = sum(1 for _, d in G.nodes(data=True) if d.get("cbam"))
    has_antidump = sum(1 for _, d in G.nodes(data=True) if d.get("antidumping"))
    has_eudr = sum(1 for _, d in G.nodes(data=True) if d.get("eudr"))
    has_footnotes = sum(1 for _, d in G.nodes(data=True) if d.get("footnotes_sv"))

    print(f"\n{'Enriched data':<35}")
    print(f"  {'With duty rate':<33} {has_duty:>8}")
    print(f"  {'CBAM flagged':<33} {has_cbam:>8}")
    print(f"  {'Antidumping':<33} {has_antidump:>8}")
    print(f"  {'EUDR':<33} {has_eudr:>8}")
    print(f"  {'With footnotes':<33} {has_footnotes:>8}")

    # Bilingual descriptions
    has_sv = sum(1 for _, d in G.nodes(data=True) if d.get("description_sv"))
    has_en = sum(1 for _, d in G.nodes(data=True) if d.get("description_en"))
    has_group = sum(1 for _, d in G.nodes(data=True) if d.get("group_text_sv"))
    print(f"\n{'Descriptions':<35}")
    print(f"  {'With Swedish text':<33} {has_sv:>8}")
    print(f"  {'With English text':<33} {has_en:>8}")
    print(f"  {'With group heading':<33} {has_group:>8}")

    # Orphan nodes (except ROOT)
    orphans = [n for n in G.nodes() if G.in_degree(n) == 0 and n != "ROOT"]
    if orphans:
        print(f"\n  WARNING: {len(orphans)} nodes without parent: {orphans[:10]}")
    else:
        print(f"\n  OK: No orphan nodes (except ROOT)")

    print(f"{'='*60}\n")


def print_sample_nodes(G: nx.DiGraph, codes: list[str] | None = None) -> None:
    """Show detailed attributes for a sample of nodes (for verification)."""
    if codes is None:
        codes = ["01", "0101", "010121", "01012910", "0901", "8518", "7318"]

    print(f"\n{'='*60}")
    print("SAMPLE NODES")
    print(f"{'='*60}")

    for code in codes:
        if code not in G:
            print(f"\n  {code}: NOT IN GRAPH")
            continue

        data = G.nodes[code]
        level_name = LEVEL_NAMES.get(data.get("level", -1), "?")
        print(f"\n  {code} ({level_name})")
        print(f"    SV: {data.get('description_sv', '-')}")
        print(f"    EN: {data.get('description_en', '-')}")
        if data.get("group_text_sv"):
            print(f"    Heading: {data['group_text_sv']}")
        if data.get("full_description"):
            print(f"    Full: {data['full_description']}")
        if data.get("duty_display"):
            print(f"    Duty: {data['duty_display']}")
        if data.get("cbam"):
            print(f"    [!] CBAM")
        if data.get("antidumping"):
            print(f"    [!] Antidumping")
        if data.get("eudr"):
            print(f"    [!] EUDR")
        if data.get("declarable_import"):
            print(f"    [V] Declarable import")
        if data.get("declarable_export"):
            print(f"    [V] Declarable export")
        if data.get("footnote_ids"):
            print(f"    Footnotes: {data['footnote_ids']}")

        children = list(G.successors(code))
        if children:
            print(f"    Children ({len(children)}): {children[:5]}{'...' if len(children) > 5 else ''}")

    print(f"\n{'='*60}\n")


# ── CLI: build and save graph ─────────────────────────────────────


if __name__ == "__main__":
    structlog.configure(
        wrapper_class=structlog.make_filtering_bound_logger(0),
    )

    # Select data source: XML (primary) or pyhscodes (fallback)
    if GOODS_NOMENCLATURE_XML.exists():
        log.info("building_graph_from_xml", source="Tullverket XML")
        G = build_graph_from_xml()
    else:
        log.warning(
            "xml_missing_using_pyhscodes",
            path=str(GOODS_NOMENCLATURE_XML),
        )
        G = build_hs_graph()

    # Statistics
    print_statistics(G)
    print_sample_nodes(G)

    # Save
    output_path = Path(GRAPH_PATH)
    with open(output_path, "wb") as f:
        pickle.dump(G, f)

    size_mb = output_path.stat().st_size / 1024 / 1024
    log.info("graph_saved", path=str(output_path), size_mb=round(size_mb, 1))
