"""
A cross edge with nothing behind it that a stored node holds and the node across does not:
on a node above level 2 none of whose children holds it, or on a level 2 node no active
supervoxel edge backs it for. An edit that makes both its ends anew meets it as a new node
holding an edge its own children do not; the stored node it stands on is what the gate
names and the repair replaces.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from ..helpers import SV, above, build_graph, edges, partners, write_cell
from .test_repair import _assert_one_parent_each, _runs
from .test_repair import applied, dumps  # pylint: disable=unused-import
from .test_rejoin import _objects
from ...graph import attributes
from ...graph.edits.repair import check, gate
from ...graph.edits.repair.records import Damage, Finding

_CX = attributes.Connectivity.CrossChunkEdge


def _ring(gen_graph, *across: tuple[str, str]) -> SimpleNamespace:
    """
    An object round the corner four layer 4 chunks share, `across` more supervoxel edges
    of it; `held` lists the level 2 node and the layer 3 node over `k`, each beside the
    one over `c`:

                x=1     x=2    x=3       x=4
        y=3     k ───── j ──── a━a1 ┅┅┅┅ q
                                         ┊
        y=4     c ───── d ──── b━b1 ┅┅┅┅ r
    """
    places = {"k": (1, 3), "j": (2, 3), "a": (3, 3), "q": (4, 3)}
    places |= {"c": (1, 4), "d": (2, 4), "b": (3, 4), "r": (4, 4)}
    supervoxels = {name: SV(x=x, y=y) for name, (x, y) in places.items()}
    supervoxels |= {"a1": SV(x=3, y=3, seg=1), "b1": SV(x=3, y=4, seg=1)}
    pairs = [*map(tuple, ("kj", "ja", "aq", "qr", "rb", "bd", "dc")), *across]
    pairs += [("a", "a1"), ("b", "b1")]
    cg, sv = build_graph(
        gen_graph,
        n_layers=5,
        supervoxels=supervoxels,
        edges=[(one, other, 0.5) for one, other in pairs],
    )
    held = [(cg.get_parent(sv["k"]), cg.get_parent(sv["c"]))]
    held.append((above(cg, sv["k"]), above(cg, sv["c"])))
    layers = cg.get_chunk_layers(np.array(held).ravel()).tolist()
    assert layers == [2, 2, 3, 3]
    return SimpleNamespace(cg=cg, sv=sv, held=held)


@pytest.fixture
def named(monkeypatch) -> list[list[Finding]]:
    """What the gate of each run found, a run with none left out."""
    found, real = [], gate.damaged

    def noted(tree, findings, made):
        found.append(findings)
        return real(tree, findings, made)

    monkeypatch.setattr(gate, "damaged", noted)
    return found


def _split_at_both_ends(graph) -> None:
    """Cut `a1` from `a` and `b1` from `b`: the layer 4 nodes of both are made anew."""
    sv = graph.sv
    cut = [(sv["a1"], sv["a"]), (sv["b1"], sv["b"])]
    graph.cg.remove_edges("user", atomic_edges=cut, mincut=False)


@pytest.mark.timeout(180)
@pytest.mark.parametrize("lowest", [1, 0], ids=["above level 2", "from level 2 up"])
def test_the_node_a_false_edge_stands_on_is_named_and_replaced(
    gen_graph, applied, named, lowest
):
    """The split goes through on its retry, and the edge is in no node of its trees."""
    graph = _ring(gen_graph)
    cg, sv = graph.cg, graph.sv
    for holder, partner in graph.held[lowest:]:
        write_cell(cg, holder, _CX[4], edges([holder, partner]))
    del applied[:]
    _split_at_both_ends(graph)
    assert _runs(applied) == ["strict", "retry"] and len(named) == 1
    kind = Damage.NO_CHILD_EDGE if lowest else Damage.NO_SUPERVOXEL_EDGE
    lone = [one for one in named[0] if one.kind is not Damage.CROSS_EDGES_NOT_LIFTED]
    assert lone == [Finding(kind, 4, graph.held[lowest])]
    assert _objects(cg, sv) == [set("abcdjkqr"), {"a1"}, {"b1"}]
    holder = above(cg, sv["k"])
    assert holder != graph.held[1][0] and partners(cg, holder, 4) == []
    assert partners(cg, cg.get_parent(sv["k"]), 4) == []
    assert (above(cg, sv["c"]) == graph.held[1][1]) == bool(lowest)
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_an_edge_a_supervoxel_edge_backs_is_never_named(gen_graph, applied, named):
    """The nodes over `c` lost their half of its true edge to `k`: the split fails, no
    half told false and no node replaced."""
    graph = _ring(gen_graph, ("k", "c"))
    cg, sv = graph.cg, graph.sv
    for holder, partner in graph.held:
        assert partners(cg, holder, 4) == [partner]
        write_cell(cg, partner, _CX[4], np.zeros((0, 2), dtype=np.uint64))
    parents = {name: cg.get_parent(sv[name]) for name in sv}
    with pytest.raises(RuntimeError):
        _split_at_both_ends(graph)
    kinds = {one.kind for found in named for one in found}
    assert kinds == {Damage.CROSS_EDGES_NOT_LIFTED}
    assert _objects(cg, sv) == [set(sv)]
    assert {name: cg.get_parent(sv[name]) for name in sv} == parents


@pytest.mark.timeout(180)
def test_a_holder_whose_proof_cannot_be_read_is_not_named(
    gen_graph, applied, named, monkeypatch
):
    """Two level 2 nodes that list one supervoxel are a finding of their own: the false
    edge stays the new node's, and the edit fails as it did."""

    def conflicting(*args):
        raise ValueError("Found conflicting parents.")

    graph = _ring(gen_graph)
    holder, partner = graph.held[1]
    write_cell(graph.cg, holder, _CX[4], edges([holder, partner]))
    monkeypatch.setattr(check, "_false_edge", conflicting)
    with pytest.raises(RuntimeError, match="could not prove sure"):
        _split_at_both_ends(graph)
    assert {one.kind for one in named[0]} == {Damage.CROSS_EDGES_NOT_LIFTED}
