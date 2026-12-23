"""
Classes and types for edges
"""

from .definitions import EDGE_TYPES, Edges

from .stale import (
    Staleness,
    get_ancestors,
    get_new_nodes,
    get_stale_nodes,
    get_latest_edges_wrapper,
    resolve_names,
)
