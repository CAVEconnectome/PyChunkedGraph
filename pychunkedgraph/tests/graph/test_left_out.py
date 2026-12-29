"""
An edge an edit left out: it made the level 2 node at one end anew while the pair read
inactive, and the node across still holds the one it took the place of. A split or a
repair that makes the node anew again brings the two together, and takes no pair that
only touches for such an edge.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from ..helpers import SV, above, build_graph, edges, partners, write_cell
from .test_rejoin import _objects
from .test_repair import _assert_one_parent_each, _runs
from .test_repair import applied, dumps  # pylint: disable=unused-import
from ...graph import attributes
from ...graph.edges import Edges
from ...graph.edits.repair import check

_CX = attributes.Connectivity.CrossChunkEdge


#: Where `_left_out`'s supervoxels sit, by the layer of the edge left out: at layer 2 the
#: node across holds a level 2 node, at layer 3 it can hold a layer 3 one.
_PLACES = {
    2: {
        "a": SV(x=2),
        "b": SV(x=2, y=1),
        "c": SV(x=3),
        "d": SV(x=3, y=1),
        "m": SV(x=4),
        "n": SV(x=4, y=1),
        "z": SV(x=4, seg=2),
    },
    3: {
        "a": SV(x=2, y=1),
        "b": SV(x=2, y=2),
        "c": SV(x=3, y=1),
        "d": SV(x=3, y=2),
        "m": SV(x=4, y=1),
        "n": SV(x=4, y=2),
        "z": SV(x=4, y=1, seg=2),
    },
}


def _left_out(gen_graph, layer: int) -> SimpleNamespace:
    """
    One object, whose edge at `layer` between `a` and `b` an edit left out, which its log
    row does not say: `a`'s node was made anew without it, and `b`'s holds the one before,
    or at layer 3 the one then over it. Only `m` and `n` join the halves now, above the
    two nodes that should be one:

        x=2     x=3            x=4
        a ───── c ──────────── m     z, an object of its own
        ┊ left out             │
        b ───── d ──────────── n
    """
    pairs = [("a", "c"), ("b", "d"), ("c", "m"), ("d", "n"), ("m", "n"), ("a", "b")]
    cg, sv = build_graph(
        gen_graph,
        n_layers=5,
        supervoxels=_PLACES[layer],
        edges=[(*pair, 0.5) for pair in pairs],
    )
    old = cg.get_parent(sv["a"]) if layer == 2 else above(cg, sv["a"])
    assert cg.get_chunk_layer(old) == layer
    made = cg.remove_edges("user", atomic_edges=[(sv["a"], sv["b"])], mincut=False)
    unsaid = edges([sv["m"], sv["z"]])
    write_cell(cg, made.operation_id, attributes.OperationLogs.RemovedEdge, unsaid)
    b = cg.get_parent(sv["b"])
    held = [*partners(cg, b, layer), old]
    write_cell(cg, b, _CX[layer], edges(*[[b, one] for one in held]))
    assert _objects(cg, sv) == [set(sv) - {"z"}, {"z"}]
    assert not _under_one(cg, sv["a"], sv["b"], layer)
    return SimpleNamespace(cg=cg, sv=sv)


def _under_one(cg, one: np.uint64, other: np.uint64, layer: int) -> bool:
    """Whether two supervoxels share a node one layer above `layer`."""
    return np.unique(cg.get_roots([one, other], stop_layer=layer + 1)).size == 1


@pytest.mark.timeout(180)
@pytest.mark.parametrize("layer", [2, 3])
@pytest.mark.parametrize("damaged", [False, True])
def test_a_split_keeps_an_edge_only_the_node_across_holds(
    gen_graph, applied, damaged, layer
):
    """
    `a` is cut from `c`, all its node holds: it stays with `b`, under one node, and the
    object is whole. With `damaged`, `c`'s node holds a false edge too, so the first run
    fails before it asks, and the first repaired run gives the edge back to both ends,
    which the next one finds under two parents.
    """
    graph = _left_out(gen_graph, layer)
    cg, sv = graph.cg, graph.sv
    if damaged:
        c = cg.get_parent(sv["c"])
        held = [cg.get_parent(sv["m"]), cg.get_parent(sv["z"])]
        write_cell(cg, c, _CX[4], edges(*[[c, one] for one in held]))
    del applied[:]
    cg.remove_edges("user", atomic_edges=[(sv["a"], sv["c"])], mincut=False)
    assert _runs(applied) == ["strict", "retry", "retry"][: 3 if damaged else 2]
    assert _objects(cg, sv) == [set(sv) - {"z"}, {"z"}]
    a, b = cg.get_parent(sv["a"]), cg.get_parent(sv["b"])
    assert partners(cg, a, layer) == [b] and a in partners(cg, b, layer)
    assert _under_one(cg, sv["a"], sv["b"], layer)
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_lost_edge_two_objects_share_makes_them_one_again(gen_graph, applied):
    """
    A fault parted one object at the pair `a`, `b`, which no edit was asked to cut: it cut
    `a`'s level 2 node in two and left the pair out, and the nodes over `b` hold those
    before. Nothing takes the place of the upper one, but the pair says that the two
    belong together. An edit led there, as `a`'s root lists the node over `b`, joins them:

        x=2       x=3                x=4     x=5
        c1━c ──── a  ┄┄┄ left out ┄┄ b ───── d
           └───── a1
    """
    supervoxels = {"c": SV(x=2), "c1": SV(x=2, seg=1), "b": SV(x=4), "d": SV(x=5)}
    pairs = [("c", "c1"), ("c", "a"), ("c", "a1"), ("a", "a1"), ("a", "b"), ("b", "d")]
    cg, sv = build_graph(
        gen_graph,
        n_layers=5,
        supervoxels=supervoxels | {"a": SV(x=3), "a1": SV(x=3, seg=1)},
        edges=[(*pair, 0.5) for pair in pairs],
    )
    before = [cg.get_parent(sv["a"]), above(cg, sv["a"])]
    assert cg.get_chunk_layers(before).tolist() == [2, 3]
    asked, unsaid = [sv["a"], sv["a1"]], [sv["a"], sv["b"]]
    cut = cg.remove_edges("user", atomic_edges=[asked, unsaid], mincut=False)
    write_cell(cg, cut.operation_id, attributes.OperationLogs.RemovedEdge, edges(asked))
    over_b = above(cg, sv["b"])
    for node, one in zip([cg.get_parent(sv["b"]), over_b], before):
        write_cell(cg, node, _CX[4], edges([node, one]))
    root = cg.get_root(sv["a"])
    listed = np.append(cg.get_children(root), over_b).astype(np.uint64)
    write_cell(cg, root, attributes.Hierarchy.Child, listed)
    assert _objects(cg, sv) == [{"a", "a1", "c", "c1"}, {"b", "d"}]
    del applied[:]
    cg.remove_edges("user", atomic_edges=[(sv["c"], sv["c1"])], mincut=False)
    assert _runs(applied)[0] == "strict" and set(_runs(applied)[1:]) == {"retry"}
    assert _objects(cg, sv) == [{"a", "a1", "b", "c", "d"}, {"c1"}]
    _assert_one_parent_each(cg, sv.values())


def _told_above(gen_graph, held: str, beside: bool, two=False) -> SimpleNamespace:
    """
    A fault parted one object at the pair `a`, `b`, which no edit was asked to cut. The
    layer 3 node over `b` still names the one that was over `a`, and none of its children
    leads there; the level 2 nodes at the pair's ends in `held` hold the edge yet. With
    `beside`, another child of that node has an edge at the pair's layer, to `a2`. With
    `two`, the fault parted `b` from `a3` of the chunk of `a` too, an object of its own
    since, and `a3`'s node holds that edge yet:

        x=2     x=3            x=4     x=5     x=6
        c ───── a ┄ left out ┄ b ───── d ───── e━e1
        └────── a1             │
                a2 ─────────── b2
    """
    supervoxels = {
        "c": SV(x=2),
        "a": SV(x=3),
        "a1": SV(x=3, seg=1),
        "b": SV(x=4),
        "d": SV(x=5),
        "e": SV(x=6),
        "e1": SV(x=6, seg=1),
    }
    pairs = [("c", "a"), ("c", "a1"), ("a", "a1"), ("a", "b"), ("b", "d")]
    pairs += [("d", "e"), ("e", "e1")]
    if beside:
        supervoxels |= {"a2": SV(x=3, y=1), "b2": SV(x=4, y=1)}
        pairs += [("a2", "b2"), ("b2", "b")]
    if two:
        supervoxels["a3"] = SV(x=3, seg=2)
        pairs += [("a", "a3"), ("a3", "b")]
    cg, sv = build_graph(
        gen_graph,
        n_layers=5,
        supervoxels=supervoxels,
        edges=[(*pair, 0.5) for pair in pairs],
    )
    was_over_a = above(cg, sv["a"])
    asked, unsaid = [[sv["a"], sv["a1"]]], [[sv["a"], sv["b"]]]
    if two:
        asked, unsaid = [*asked, [sv["a"], sv["a3"]]], [*unsaid, [sv["a3"], sv["b"]]]
    cut = cg.remove_edges("user", atomic_edges=[*asked, *unsaid], mincut=False)
    said = edges(*asked)
    write_cell(cg, cut.operation_id, attributes.OperationLogs.RemovedEdge, said)
    a, b, over_b = cg.get_parent(sv["a"]), cg.get_parent(sv["b"]), above(cg, sv["b"])
    for name, node, other in (("a", a, b), ("b", b, a)):
        if name in held:
            write_cell(cg, node, _CX[4], edges([node, other]))
    if two:
        a3 = cg.get_parent(sv["a3"])
        write_cell(cg, a3, _CX[4], edges([a3, b]))
    names = [*partners(cg, over_b, 4), was_over_a]
    write_cell(cg, over_b, _CX[4], edges(*[[over_b, one] for one in names]))
    near, apart = {"a", "a1", "c"}, {frozenset({"a3"})} if two else set()
    assert _sets(cg, sv) == {frozenset(near), frozenset(sv) - near - {"a3"}} | apart
    return SimpleNamespace(cg=cg, sv=sv)


def _sets(cg, sv: dict[str, np.uint64]) -> set[frozenset[str]]:
    """The names of each object's supervoxels, in no order."""
    return set(map(frozenset, _objects(cg, sv)))


@pytest.mark.timeout(180)
@pytest.mark.parametrize("beside", [False, True])
@pytest.mark.parametrize("held", ["a", "b", "ab", ""])
def test_a_name_no_child_leads_to_is_told_by_the_pairs(
    gen_graph, applied, held, beside
):
    """
    An edit across the object from the lost edge meets the name alone. Where a level 2
    node at either end of the pair holds the edge, in the edit's own object or in the
    other, the two are one again and both ends hold it; where none does, no pair stands
    behind the name, and it is dropped.
    """
    graph = _told_above(gen_graph, held, beside)
    cg, sv = graph.cg, graph.sv
    del applied[:]
    cg.remove_edges("user", atomic_edges=[(sv["e"], sv["e1"])], mincut=False)
    assert _runs(applied)[0] == "strict" and set(_runs(applied)[1:]) == {"retry"}
    near, rest = frozenset({"a", "a1", "c"}), frozenset(sv) - {"e1"}
    left = {rest} if held else {near, rest - near}
    assert _sets(cg, sv) == left | {frozenset({"e1"})}
    if held:
        a, b = cg.get_parent(sv["a"]), cg.get_parent(sv["b"])
        assert partners(cg, a, 4) == [b] and a in partners(cg, b, 4)
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
@pytest.mark.parametrize("why", ["unread", "in no live object", "one of two in none"])
def test_a_name_nothing_can_settle_ends_the_edit(gen_graph, monkeypatch, why):
    """
    A pair stands behind the name, but a read of it fails, as on a supervoxel two nodes
    list, or no live object holds its far end, whose root an edit replaced; or two pairs
    do, and one of the far ends is in none. The edit is refused, and the objects stay as
    they were.
    """
    two = why == "one of two in none"
    graph = _told_above(gen_graph, "a", True, two)
    cg, sv = graph.cg, graph.sv
    if why == "unread":
        monkeypatch.setattr(check, "joining", lambda *_: None)
    else:
        root, other = cg.get_root(sv["a3" if two else "a"]), cg.get_root(sv["b"])
        write_cell(cg, root, attributes.Hierarchy.NewParent, np.array([other]))
    before = _objects(cg, sv)
    with pytest.raises(RuntimeError, match="could not prove sure"):
        cg.remove_edges("user", atomic_edges=[(sv["e"], sv["e1"])], mincut=False)
    assert _objects(cg, sv) == before


@pytest.mark.timeout(180)
def test_an_edge_held_by_a_node_a_repair_takes_a_child_from_is_kept(gen_graph):
    """
    `b`'s node has lost its edge to `a`, and `a`'s holds it by a layer 3 node alone, that
    over `d` of another object, which lists `b`'s node too. A repair takes `b`'s node from
    its list, and the edge is held still, by what that node was made over:

        x=0     x=1     x=2     x=3
        f ───── b ───── a       z, an object of its own
        e ───── d, another
    """
    supervoxels = {"f": SV(), "b": SV(x=1), "a": SV(x=2), "z": SV(x=3)}
    supervoxels |= {"e": SV(seg=1), "d": SV(x=1, seg=1)}
    pairs = [("f", "b"), ("b", "a"), ("e", "d")]
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels=supervoxels,
        edges=[(*pair, 0.5) for pair in pairs],
    )
    a, b, listing = cg.get_parent(sv["a"]), cg.get_parent(sv["b"]), above(cg, sv["d"])
    write_cell(cg, a, _CX[3], edges([a, listing]))
    write_cell(cg, b, _CX[3], edges())
    listed = np.append(cg.get_children(listing), b).astype(np.uint64)
    write_cell(cg, listing, attributes.Hierarchy.Child, listed)
    cg.add_edges("user", [sv["a"], sv["z"]], affinities=[0.3])
    assert _objects(cg, sv) == [{"a", "b", "f", "z"}, {"d", "e"}]
    _assert_one_parent_each(cg, sv.values())


def _touching(gen_graph, both: bool) -> SimpleNamespace:
    """
    One sound object, `c` cut from `d` in it, and with `both` `h` from `k`. `b`'s node
    still holds the layer 3 node that was over `a`, its partner, and over `t`, which only
    touches it; with `both`, `t`'s the one that was over `g`, its partner, and over `b`:

        x=0     x=1     x=2     x=3     x=4
        h ───── b ───── a ───── c ───── m
        ╎ cut     ┈┈┈┈┈         ╎ cut   ┃
        k ───── g ───── t ───── d ───── n
    """
    pairs = [("a", "c"), ("t", "d"), ("c", "d"), ("a", "b"), ("c", "m"), ("d", "n")]
    pairs += [("m", "n"), ("b", "e"), ("b", "h"), ("h", "k"), ("k", "g"), ("t", "g")]
    pairs = pairs if both else pairs[:-4]
    supervoxels = {
        "a": SV(x=2),
        "t": SV(x=2, seg=1),
        "c": SV(x=3),
        "d": SV(x=3, seg=1),
        "b": SV(x=1),
        "e": SV(x=1, seg=1),
        "z": SV(x=1, seg=2),
        "m": SV(x=4),
        "n": SV(x=4, seg=1),
    }
    if both:
        supervoxels |= {"h": SV(), "k": SV(y=1), "g": SV(x=1, y=1)}
    cg, sv = build_graph(
        gen_graph,
        n_layers=5,
        supervoxels=supervoxels,
        edges=[(*pair, 0.5) for pair in pairs],
    )
    ends = np.array([[sv["t"], sv["b"]], [sv["b"], sv["t"]]], dtype=np.uint64)
    cg.mock_edges += Edges(*ends.T)
    # A layer 3 node each cell holds: as an edit that made it left it there, and as the
    # splits after, which part it, leave it in a cell of no node they give an edge to.
    held = {"b": above(cg, sv["a"])} | ({"t": above(cg, sv["g"])} if both else {})
    assert held["b"] == above(cg, sv["t"])
    for cut in [("c", "d"), ("h", "k")][: 1 + both]:
        cg.remove_edges("user", atomic_edges=[tuple(sv[n] for n in cut)], mincut=False)
    for name, over in held.items():
        node = cg.get_parent(sv[name])
        write_cell(cg, node, _CX[3], edges([node, over]))
    assert _objects(cg, sv) == [set(sv) - {"z"}, {"z"}]
    assert np.unique(cg.get_roots([sv["b"], sv["t"]], stop_layer=4)).size == 2
    return SimpleNamespace(cg=cg, sv=sv)


@pytest.mark.timeout(180)
@pytest.mark.parametrize("both", [False, True])
@pytest.mark.parametrize("edit", ["merge", "split"])
def test_a_pair_that_only_touches_is_no_edge_left_out(gen_graph, dumps, edit, both):
    """
    `b` and `t` read apart, and `b`'s node still holds the node replaced over `t`, `t`'s
    with `both` the one over `b`: the next merge or split at `b` runs once, and joins the
    two no more than before.
    """
    graph = _touching(gen_graph, both)
    cg, sv = graph.cg, graph.sv
    if edit == "merge":
        cg.add_edges("user", [sv["b"], sv["z"]], affinities=[0.3])
        assert _objects(cg, sv) == [set(sv)]
    else:
        cg.remove_edges("user", atomic_edges=[(sv["b"], sv["e"])], mincut=False)
        assert _objects(cg, sv) == [set(sv) - {"e", "z"}, {"e"}, {"z"}]
    assert not dumps, "damage found in a sound graph"
    assert partners(cg, cg.get_parent(sv["b"]), 3) == [cg.get_parent(sv["a"])]
    t, held = cg.get_parent(sv["t"]), partners(cg, cg.get_parent(sv["t"]), 3)
    assert cg.get_parent(sv["b"]) not in held and (both or not held), t
