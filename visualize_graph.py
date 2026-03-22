"""Visualize the tariff graph interactively in the browser.

Creates two views:
  1. Overview graph: ROOT → Sections → Chapters (levels 0-2)
  2. Deep dive: A complete branch from section down to Taric 10-digit

Run: python visualize_graph.py
Opens HTML files automatically in the browser.
"""

import pickle
import webbrowser
from pathlib import Path

import networkx as nx
from pyvis.network import Network


def load_graph() -> nx.DiGraph:
    """Load the graph from pickle."""
    with open("graph.pickle", "rb") as f:
        return pickle.load(f)


# ── Color scheme per level ────────────────────────────────────────

LEVEL_COLORS = {
    0: "#1a1a2e",   # ROOT — dark blue
    1: "#16213e",   # Section — navy
    2: "#0f3460",   # Chapter — blue
    3: "#533483",   # HS heading — purple
    4: "#e94560",   # Subheading — red
    5: "#f39c12",   # CN 8-digit — orange
    6: "#27ae60",   # Taric 10-digit — green
}

LEVEL_SIZES = {
    0: 50,   # ROOT
    1: 35,   # Section
    2: 25,   # Chapter
    3: 18,   # HS heading
    4: 14,   # Subheading
    5: 11,   # CN
    6: 8,    # Taric
}

LEVEL_NAMES = {
    0: "ROOT",
    1: "Section",
    2: "Chapter",
    3: "HS heading (4)",
    4: "Subheading (6)",
    5: "CN code (8)",
    6: "Taric code (10)",
}


def _node_label(G: nx.DiGraph, node_id: str, max_desc: int = 40) -> str:
    """Build a compact node label."""
    data = G.nodes[node_id]
    desc = data.get("description_sv", "")
    if len(desc) > max_desc:
        desc = desc[:max_desc] + "..."
    return f"{node_id}\n{desc}"


def _node_title(G: nx.DiGraph, node_id: str) -> str:
    """Build a detailed hover tooltip (HTML)."""
    data = G.nodes[node_id]
    level = data.get("level", -1)
    lines = [
        f"<b>{node_id}</b> ({LEVEL_NAMES.get(level, '?')})",
        f"<b>SV:</b> {data.get('description_sv', '-')}",
        f"<b>EN:</b> {data.get('description_en', '-')}",
    ]
    if data.get("group_text_sv"):
        lines.append(f"<b>Heading:</b> {data['group_text_sv']}")
    if data.get("duty_display"):
        lines.append(f"<b>Duty:</b> {data['duty_display']}")
    if data.get("cbam"):
        lines.append("<b style='color:red'>CBAM</b>")
    if data.get("antidumping"):
        lines.append("<b style='color:orange'>Antidumping</b>")
    if data.get("declarable_import"):
        lines.append("Declarable import")
    if data.get("declarable_export"):
        lines.append("Declarable export")

    children = list(G.successors(node_id))
    lines.append(f"<b>Children:</b> {len(children)}")

    return "<br>".join(lines)


# ── View 1: Overview (ROOT → Sections → Chapters) ────────────────


def create_overview(G: nx.DiGraph, output: str = "graf_oversikt.html") -> None:
    """Create overview graph: ROOT + sections + all chapters."""
    net = Network(
        height="900px",
        width="100%",
        directed=True,
        bgcolor="#0d1117",
        font_color="#c9d1d9",
        heading="Tariff: Overview (ROOT -> Sections -> Chapters)",
    )
    net.barnes_hut(gravity=-3000, spring_length=200, spring_strength=0.01)

    # Add nodes: levels 0, 1, 2
    for node_id, data in G.nodes(data=True):
        level = data.get("level", -1)
        if level > 2:
            continue

        label = _node_label(G, node_id, max_desc=50)
        title = _node_title(G, node_id)
        color = LEVEL_COLORS.get(level, "#999")
        size = LEVEL_SIZES.get(level, 10)

        # Show number of children under chapter
        if level == 2:
            descendants = len(list(nx.descendants(G, node_id)))
            label += f"\n({descendants} codes)"

        net.add_node(
            node_id,
            label=label,
            title=title,
            color=color,
            size=size,
            font={"size": 10 if level >= 2 else 14},
        )

    # Add edges (levels 0-2 only)
    for u, v in G.edges():
        u_level = G.nodes[u].get("level", -1)
        v_level = G.nodes[v].get("level", -1)
        if u_level <= 2 and v_level <= 2:
            net.add_edge(u, v, color="#30363d")

    net.save_graph(output)
    print(f"Overview saved: {output}")


# ── View 2: Deep dive (a complete branch) ────────────────────────


def create_deep_dive(
    G: nx.DiGraph,
    start_chapter: str = "85",
    start_hs4: str = "8518",
    output: str = "graf_djupdykning.html",
) -> None:
    """Create deep dive graph: a specific branch down to Taric level.

    Default: chapter 85 → 8518 (microphones/speakers) with all sublevels.
    """
    net = Network(
        height="900px",
        width="100%",
        directed=True,
        bgcolor="#0d1117",
        font_color="#c9d1d9",
        heading=f"Tariff: Deep dive {start_hs4} ({G.nodes[start_hs4].get('description_sv', '')})",
    )
    net.barnes_hut(gravity=-2000, spring_length=150, spring_strength=0.02)

    # Collect all nodes in the branch: start_hs4 + all descendants
    branch_nodes = {start_hs4} | set(nx.descendants(G, start_hs4))

    # Also add parents upward (for context)
    # HS4 → chapter → section → ROOT
    current = start_chapter
    parents = ["ROOT"]
    for node_id, data in G.nodes(data=True):
        if data.get("level") == 1:
            # Check if chapter is a child of this section
            if start_chapter in G.successors(node_id):
                parents.append(node_id)
                break
    parents.append(start_chapter)
    branch_nodes.update(parents)

    # Add nodes
    for node_id in branch_nodes:
        if node_id not in G:
            continue
        data = G.nodes[node_id]
        level = data.get("level", -1)

        label = _node_label(G, node_id, max_desc=35)
        title = _node_title(G, node_id)
        color = LEVEL_COLORS.get(level, "#999")
        size = LEVEL_SIZES.get(level, 8)

        # Mark CBAM/antidumping with special color
        if data.get("cbam"):
            color = "#e74c3c"  # Red
        elif data.get("antidumping"):
            color = "#e67e22"  # Orange

        net.add_node(
            node_id,
            label=label,
            title=title,
            color=color,
            size=size,
            font={"size": 9 if level >= 5 else 11},
        )

    # Add edges
    for u, v in G.edges():
        if u in branch_nodes and v in branch_nodes:
            net.add_edge(u, v, color="#30363d")

    net.save_graph(output)
    print(f"Deep dive saved: {output}")


# ── View 3: Complete branch with duty info ────────────────────────


def create_duty_view(
    G: nx.DiGraph,
    start_code: str = "7318",
    output: str = "graf_tull.html",
) -> None:
    """Show a branch with duty rates, CBAM and antidumping highlighted."""
    net = Network(
        height="900px",
        width="100%",
        directed=True,
        bgcolor="#0d1117",
        font_color="#c9d1d9",
        heading=f"Tariff: Duty rates & flags for {start_code} ({G.nodes[start_code].get('description_sv', '')})",
    )
    net.barnes_hut(gravity=-1500, spring_length=120, spring_strength=0.03)

    # Collect branch
    branch_nodes = {start_code} | set(nx.descendants(G, start_code))

    # Add parents
    parent = start_code[:2]  # chapter
    branch_nodes.add(parent)

    for node_id in branch_nodes:
        if node_id not in G:
            continue
        data = G.nodes[node_id]
        level = data.get("level", -1)

        desc = data.get("description_sv", "")
        if len(desc) > 30:
            desc = desc[:30] + "..."

        # Build label with duty info
        label_parts = [node_id, desc]
        if data.get("duty_display"):
            label_parts.append(f"Duty: {data['duty_display']}")

        label = "\n".join(label_parts)
        title = _node_title(G, node_id)

        # Color based on status
        if data.get("cbam"):
            color = "#e74c3c"   # Red = CBAM
            label += "\n[CBAM]"
        elif data.get("antidumping"):
            color = "#e67e22"   # Orange = antidumping
            label += "\n[Antidumping]"
        elif data.get("duty_rate_pct") is not None and data["duty_rate_pct"] == 0:
            color = "#27ae60"   # Green = duty-free
        elif data.get("duty_rate_pct") is not None and data["duty_rate_pct"] > 10:
            color = "#c0392b"   # Dark red = high duty
        else:
            color = LEVEL_COLORS.get(level, "#999")

        size = LEVEL_SIZES.get(level, 8)

        net.add_node(
            node_id,
            label=label,
            title=title,
            color=color,
            size=size,
            font={"size": 9},
        )

    for u, v in G.edges():
        if u in branch_nodes and v in branch_nodes:
            net.add_edge(u, v, color="#30363d")

    net.save_graph(output)
    print(f"Duty view saved: {output}")


# ── View 4: Statistics summary ────────────────────────────────────


def create_stats_summary(G: nx.DiGraph, output: str = "graf_statistik.html") -> None:
    """Create a simple HTML page with graph statistics and tree structure."""
    from collections import defaultdict

    level_counts = defaultdict(int)
    for _, data in G.nodes(data=True):
        level_counts[data.get("level", -1)] += 1

    decl_import = sum(1 for _, d in G.nodes(data=True) if d.get("declarable_import"))
    decl_export = sum(1 for _, d in G.nodes(data=True) if d.get("declarable_export"))
    has_duty = sum(1 for _, d in G.nodes(data=True) if d.get("duty_rate_pct") is not None or d.get("duty_specific"))
    has_cbam = sum(1 for _, d in G.nodes(data=True) if d.get("cbam"))
    has_antidump = sum(1 for _, d in G.nodes(data=True) if d.get("antidumping"))
    has_fn = sum(1 for _, d in G.nodes(data=True) if d.get("footnotes_sv"))
    has_group = sum(1 for _, d in G.nodes(data=True) if d.get("group_text_sv"))

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>TullTaxa AI - Graph Statistics</title>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; background: #0d1117; color: #c9d1d9;
         max-width: 900px; margin: 40px auto; padding: 20px; }}
  h1 {{ color: #58a6ff; border-bottom: 1px solid #30363d; padding-bottom: 10px; }}
  h2 {{ color: #8b949e; margin-top: 30px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 10px 0; }}
  th, td {{ border: 1px solid #30363d; padding: 8px 14px; text-align: left; }}
  th {{ background: #161b22; color: #58a6ff; }}
  tr:nth-child(even) {{ background: #161b22; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 4px;
            font-size: 12px; margin: 2px; }}
  .badge-cbam {{ background: #e74c3c; color: white; }}
  .badge-antidump {{ background: #e67e22; color: white; }}
  .badge-duty {{ background: #27ae60; color: white; }}
  .tree {{ font-family: monospace; font-size: 14px; line-height: 1.8; }}
  .tree .l0 {{ color: #58a6ff; font-weight: bold; }}
  .tree .l1 {{ color: #8b949e; padding-left: 20px; }}
  .tree .l2 {{ color: #c9d1d9; padding-left: 40px; }}
  .tree .l3 {{ color: #bc8cff; padding-left: 60px; }}
  .tree .l4 {{ color: #f97583; padding-left: 80px; }}
  .tree .l5 {{ color: #f0883e; padding-left: 100px; }}
  .tree .l6 {{ color: #56d364; padding-left: 120px; }}
</style></head><body>
<h1>TullTaxa AI - Graph Statistics</h1>
<p>Built from Tullverket's XML files (GoodsNomenclature, DeclarableGoodsNomenclature, Measure, Footnote)</p>

<h2>Overview</h2>
<table>
  <tr><th>Metric</th><th>Count</th></tr>
  <tr><td>Total nodes</td><td><b>{G.number_of_nodes():,}</b></td></tr>
  <tr><td>Total edges</td><td>{G.number_of_edges():,}</td></tr>
</table>

<h2>Tree levels</h2>
<table>
  <tr><th>Level</th><th>Description</th><th>Count</th><th>Color</th></tr>
  <tr><td>0</td><td>ROOT</td><td>{level_counts[0]}</td><td style="background:{LEVEL_COLORS[0]}; width:40px"></td></tr>
  <tr><td>1</td><td>Sections</td><td>{level_counts[1]}</td><td style="background:{LEVEL_COLORS[1]}; width:40px"></td></tr>
  <tr><td>2</td><td>Chapters (2-digit)</td><td>{level_counts[2]}</td><td style="background:{LEVEL_COLORS[2]}; width:40px"></td></tr>
  <tr><td>3</td><td>HS headings (4-digit)</td><td>{level_counts[3]}</td><td style="background:{LEVEL_COLORS[3]}; width:40px"></td></tr>
  <tr><td>4</td><td>Subheadings (6-digit)</td><td>{level_counts[4]}</td><td style="background:{LEVEL_COLORS[4]}; width:40px"></td></tr>
  <tr><td>5</td><td>CN codes (8-digit)</td><td>{level_counts[5]}</td><td style="background:{LEVEL_COLORS[5]}; width:40px"></td></tr>
  <tr><td>6</td><td>Taric codes (10-digit)</td><td>{level_counts[6]}</td><td style="background:{LEVEL_COLORS[6]}; width:40px"></td></tr>
</table>

<h2>Enriched data</h2>
<table>
  <tr><th>Category</th><th>Count</th></tr>
  <tr><td>Declarable import (Taric)</td><td>{decl_import:,}</td></tr>
  <tr><td>Declarable export (CN)</td><td>{decl_export:,}</td></tr>
  <tr><td>With duty rate</td><td>{has_duty:,}</td></tr>
  <tr><td><span class="badge badge-cbam">CBAM</span></td><td>{has_cbam}</td></tr>
  <tr><td><span class="badge badge-antidump">Antidumping</span></td><td>{has_antidump}</td></tr>
  <tr><td>With footnotes</td><td>{has_fn:,}</td></tr>
  <tr><td>With group heading</td><td>{has_group:,}</td></tr>
</table>

<h2>Example branch: 8518 (Speakers/microphones)</h2>
<div class="tree">
"""
    # Show an example branch: ROOT → XVI → 85 → 8518 → all children
    def _tree_line(node_id: str, level: int, G: nx.DiGraph) -> str:
        data = G.nodes.get(node_id, {})
        desc = data.get("description_sv", "")
        if len(desc) > 60:
            desc = desc[:60] + "..."
        extras = []
        if data.get("duty_display"):
            extras.append(f"Duty: {data['duty_display']}")
        if data.get("cbam"):
            extras.append('<span class="badge badge-cbam">CBAM</span>')
        if data.get("declarable_import"):
            extras.append("Import")
        extra_str = f" [{', '.join(extras)}]" if extras else ""
        prefix = "|- " if level > 0 else ""
        return f'<div class="l{level}">{prefix}<b>{node_id}</b> {desc}{extra_str}</div>\n'

    html += _tree_line("ROOT", 0, G)
    html += _tree_line("XVI", 1, G)
    html += _tree_line("85", 2, G)
    html += _tree_line("8518", 3, G)
    for hs6 in sorted(G.successors("8518")):
        html += _tree_line(hs6, 4, G)
        for kn8 in sorted(G.successors(hs6)):
            html += _tree_line(kn8, 5, G)
            for taric in sorted(G.successors(kn8)):
                html += _tree_line(taric, 6, G)

    # Add branch: 7318 (screws, CBAM-flagged)
    html += """</div>
<h2>Example branch: 7318 (Screws, CBAM)</h2>
<div class="tree">
"""
    html += _tree_line("ROOT", 0, G)
    html += _tree_line("XV", 1, G)
    html += _tree_line("73", 2, G)
    html += _tree_line("7318", 3, G)
    for hs6 in sorted(G.successors("7318"))[:6]:
        html += _tree_line(hs6, 4, G)
        for kn8 in sorted(G.successors(hs6))[:4]:
            html += _tree_line(kn8, 5, G)
            for taric in sorted(G.successors(kn8))[:3]:
                html += _tree_line(taric, 6, G)

    html += """</div>
<h2>Example branch: 0901 (Coffee)</h2>
<div class="tree">
"""
    html += _tree_line("ROOT", 0, G)
    html += _tree_line("II", 1, G)
    html += _tree_line("09", 2, G)
    html += _tree_line("0901", 3, G)
    for hs6 in sorted(G.successors("0901")):
        html += _tree_line(hs6, 4, G)
        for kn8 in sorted(G.successors(hs6)):
            html += _tree_line(kn8, 5, G)
            for taric in sorted(G.successors(kn8)):
                html += _tree_line(taric, 6, G)

    html += "</div>\n</body></html>"

    with open(output, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Statistics saved: {output}")


# ── Main ──────────────────────────────────────────────────────────


if __name__ == "__main__":
    G = load_graph()
    print(f"Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges\n")

    # 1. Statistics + tree structure (HTML)
    create_stats_summary(G)

    # 2. Interactive overview (ROOT → sections → chapters)
    create_overview(G)

    # 3. Deep dive: 8518 (speakers)
    create_deep_dive(G, start_chapter="85", start_hs4="8518")

    # 4. Duty view: 7318 (screws, CBAM-flagged)
    create_duty_view(G, start_code="7318")

    # Open in browser
    for f in ["graf_statistik.html", "graf_oversikt.html", "graf_djupdykning.html", "graf_tull.html"]:
        if Path(f).exists():
            webbrowser.open(str(Path(f).resolve()))
