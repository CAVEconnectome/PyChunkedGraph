"""
Splits of an object that holds an active supervoxel edge no cx edge stands for: one the
merge that brought its two ends together did not read, being outside the merge's box. A
split that rebuilds one end takes the edge up, and every node that should hold it does.
"""

import numpy as np
import pytest

from ...helpers import SV, build_graph
from ....graph import basetypes, operation
from ....graph.edges import Edges
from ....graph.edits import err_dump
from .test_random_edits import _breaches, _held_by_one_side, _show_stored


def _parts(cg, sv: dict[str, int]) -> list[set[str]]:
    """The names of each object's supervoxels, once every tree is judged whole and every
    cx edge is looked at from both its ends."""
    roots = cg.get_roots(list(sv.values()))
    assert _breaches(cg, np.unique(roots)) == []
    parts = [{n for n, one in zip(sv, roots) if one == root} for root in set(roots)]
    assert _held_by_one_side(cg, [{sv[n] for n in part} for part in parts]) == set()
    return sorted(parts, key=min)


def _merged_then_cut(
    gen_graph, monkeypatch, chunks, joined, apart, merged, sources, sinks
) -> list[set[str]]:
    """
    The objects left by a merge and a multicut in a six layer graph: `chunks` gives each
    supervoxel its level 2 chunk along x and y, `joined` the edges of the first two
    objects with their affinities, `apart` the one between them that joins nothing. The
    merge of `merged` is at its ends' own coordinates, so it reads no chunk of `apart`.
    """
    monkeypatch.setattr(err_dump, "dump_err_artifact", lambda cg, op_id, payload: None)
    # Nothing stored is damaged, so an edit that would be repaired has failed.
    monkeypatch.setattr(operation.GraphEditOperation, "_repeatable", lambda self: False)
    places = {name: SV(*at) for name, at in chunks.items()}
    cg, sv = build_graph(gen_graph, n_layers=6, supervoxels=places, edges=joined)
    ends = np.array([sv[name] for name in apart], dtype=basetypes.NODE_ID)
    pair = Edges(ends, ends[::-1], affinities=np.full(2, 0.9, dtype=np.float32))
    cg.mock_edges = cg.mock_edges + pair
    cg.meta.custom_data["split_bounding_offset"] = (10**6, 10**6, 10**6)
    files, size = cg.mock_edges, np.array(cg.meta.graph_config.CHUNK_SIZE)

    def of(names) -> dict[str, list]:
        at = [np.array((*chunks[name], 0)) * size + size // 2 for name in names]
        return [sv[name] for name in names], [one.tolist() for one in at]

    (one, other), (at_one, at_other) = of(merged)
    cg.add_edges(
        "user",
        [one, other],
        affinities=[0.3],
        source_coords=[at_one],
        sink_coords=[at_other],
    )
    assert _parts(cg, sv) == [set(sv)]
    _show_stored(cg, files, np.array(list(sv.values()), dtype=basetypes.NODE_ID))
    (source_ids, source_coords), (sink_ids, sink_coords) = of(sources), of(sinks)
    cg.remove_edges(
        "user",
        source_ids=source_ids,
        sink_ids=sink_ids,
        source_coords=source_coords,
        sink_coords=sink_coords,
        path_augment=False,
        disallow_isolating_cut=False,
    )
    return _parts(cg, sv)


@pytest.mark.timeout(60)
def test_the_other_end_gets_the_edge_at_a_layer_it_held_none_at(gen_graph, monkeypatch):
    """
    a1 ━━ x4 ━━ ...      `p` is cut from `a`, `d` from `f`: `p`'s new node holds `c`
    ┃           ┃        at layer 4 by the edge the merge of `f` and `d` did not
    p ┅┅ c ━━━ d         read, and `c`, which held none there, is no root's child.
    """
    parts = _merged_then_cut(
        gen_graph,
        monkeypatch,
        chunks={
            "p": (3, 0),
            "a": (3, 1),
            "e": (4, 1),
            "f": (5, 1),
            "c": (4, 0),
            "d": (5, 0),
        },
        joined=[("p", "a", 0.2), ("a", "e", 0.9), ("e", "f", 0.9), ("c", "d", 0.9)],
        apart=("p", "c"),
        merged=("f", "d"),
        sources=["e"],
        sinks=["p", "d"],
    )
    assert parts == [{"a", "e", "f"}, {"c", "d", "p"}]


@pytest.mark.timeout(60)
def test_the_nodes_over_the_other_end_get_the_edge_too(gen_graph, monkeypatch):
    """
    p ┅┅ x       `x` is cut from `y`, `r` from `z`: `x`'s new node holds `p` at
    ┃    ┃       layer 5 and has no node between, so nothing it is a partner of
    o    y       is the layer 3 node over `p`, which the edit keeps.
    ┃    ┃
    r    z
    """
    parts = _merged_then_cut(
        gen_graph,
        monkeypatch,
        chunks={
            "p": (7, 1),
            "o": (7, 2),
            "r": (7, 3),
            "x": (8, 1),
            "y": (8, 2),
            "z": (8, 3),
        },
        joined=[("p", "o", 0.9), ("o", "r", 0.9), ("x", "y", 0.2), ("y", "z", 0.9)],
        apart=("p", "x"),
        merged=("r", "z"),
        sources=["y"],
        sinks=["p"],
    )
    assert parts == [{"o", "p", "r", "x"}, {"y", "z"}]


@pytest.mark.timeout(60)
def test_a_replaced_partner_gives_no_edge_that_was_never_held(gen_graph, monkeypatch):
    """
    i ━━ k ━━ j ━━ p     `p` holds the one node over the rest. Cut from `k`, `j`
    ┆              ┊     takes its place; `f`, which the pair to `p` leads to too,
    h ━━ g ━━ f ┅┅┅┘     never held `p`, and the cut leaves it in another object.
    """
    parts = _merged_then_cut(
        gen_graph,
        monkeypatch,
        chunks={
            "p": (8, 1),
            "j": (7, 1),
            "k": (6, 1),
            "i": (5, 1),
            "f": (7, 2),
            "g": (6, 2),
            "h": (5, 2),
        },
        joined=[
            ("p", "j", 0.9),
            ("j", "k", 0.2),
            ("k", "i", 0.9),
            ("f", "g", 0.9),
            ("g", "h", 0.9),
        ],
        apart=("p", "f"),
        merged=("i", "h"),
        sources=["k"],
        sinks=["g"],
    )
    assert parts == [{"f", "g", "h"}, {"i", "k"}, {"j", "p"}]
