"""Validate commodity codes against the tariff graph.

Replaces pyhscodes-based validation with graph-based validation,
supporting all 7 levels (incl. CN 8-digit and Taric 10-digit).
"""

import networkx as nx


def validate_code(G: nx.DiGraph, code: str) -> bool:
    """Check if a commodity code exists in the graph.

    Args:
        G: NetworkX DiGraph with the tariff hierarchy.
        code: Commodity code to validate (2-10 digits).

    Returns:
        True if the code exists, otherwise False.
    """
    return code in G


def validate_path(path: list[dict], G: nx.DiGraph) -> bool:
    """Verify that each step in the path is a child of the previous one.

    Args:
        path: List of steps, each step has a "code" key.
        G: NetworkX DiGraph to validate against.

    Returns:
        True if the entire path is valid.
    """
    for i in range(1, len(path)):
        parent_code = path[i - 1]["code"]
        child_code = path[i]["code"]
        if not G.has_edge(parent_code, child_code):
            return False
    return True


def get_code_info(G: nx.DiGraph, code: str) -> dict | None:
    """Get all information about a commodity code from the graph.

    Args:
        G: NetworkX DiGraph.
        code: Commodity code to look up.

    Returns:
        Dict with the code's metadata, or None if it doesn't exist.
    """
    if code not in G:
        return None

    data = G.nodes[code]
    predecessors = list(G.predecessors(code))
    return {
        "code": code,
        "description_sv": data.get("description_sv", ""),
        "description_en": data.get("description_en", ""),
        "full_description": data.get("full_description", ""),
        "level": data.get("level"),
        "group_text_sv": data.get("group_text_sv"),
        "duty_display": data.get("duty_display"),
        "duty_rate_pct": data.get("duty_rate_pct"),
        "cbam": data.get("cbam", False),
        "antidumping": data.get("antidumping", False),
        "declarable_import": data.get("declarable_import", False),
        "declarable_export": data.get("declarable_export", False),
        "footnotes_sv": data.get("footnotes_sv"),
        "parent": predecessors[0] if predecessors else None,
        "children": sorted(list(G.successors(code))),
    }


def is_declarable(G: nx.DiGraph, code: str, direction: str = "import") -> bool:
    """Check if the code is declarable for import or export.

    Args:
        G: NetworkX DiGraph.
        code: Commodity code.
        direction: "import" or "export".

    Returns:
        True if the code is declarable.
    """
    if code not in G:
        return False
    key = f"declarable_{direction}"
    return G.nodes[code].get(key, False)


def get_ancestors(G: nx.DiGraph, code: str) -> list[str]:
    """Get all ancestors up the hierarchy.

    Args:
        G: NetworkX DiGraph.
        code: Commodity code.

    Returns:
        List of ancestors from nearest to ROOT.
    """
    ancestors = []
    current = code
    while True:
        parents = list(G.predecessors(current))
        if not parents:
            break
        parent = parents[0]
        ancestors.append(parent)
        current = parent
    return ancestors
