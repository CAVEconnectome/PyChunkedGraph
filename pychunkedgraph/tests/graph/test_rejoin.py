"""
What a repair makes of a tree an edit left with two nodes over the children of one, or
with a replaced branch beside its replacement: one node, one branch, and the objects the
same edit leaves on the graph undamaged, whether a cell holds a node as it is now or one
it took the place of, whether one end alone holds the edge between them or both, and
whether the two are in one object or in two. And what it does not take for that: a cross
edge no supervoxel edge stands behind, and one at another layer than theirs.
"""

from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from ..helpers import SV, above, build_graph, edges, fake_timestamp, partners
from ..helpers import write_cell
from .test_repair import _assert_one_parent_each, _runs, _split
from .test_repair import applied, dumps  # pylint: disable=unused-import
from ...graph import attributes, get_valid_timestamp
from ...graph.edges import Edges
from ...graph.edges.stale import Staleness
from ...graph.exceptions import LockingError
from ...graph.edits.repair import check, rejoin
from ...graph.edits.repair.exceptions import DamagedHierarchy
from ...graph.edits.repair.judging import Met
from ...graph.edits.repair.records import Damage, Finding

_CHILD, _PARENT = attributes.Hierarchy.Child, attributes.Hierarchy.Parent
_CX = attributes.Connectivity.CrossChunkEdge


def _made(cg, like: int, children, layer: int, held, at) -> int:
    """A new node in `like`'s chunk over `children`, holding `held` at `layer`, as an
    edit at the time `at` writes one: each child's parent cell goes to it."""
    node = cg.id_client.create_node_id(cg.get_chunk_id(like))
    write_cell(cg, node, _CHILD, np.array(children, dtype=np.uint64), at)
    write_cell(cg, node, _CX[layer], edges(*[[node, one] for one in held]), at)
    for child in children:
        write_cell(cg, child, _PARENT, node, at)
    return node


def _listed(cg, parent: int, child: int, at) -> None:
    """`child` in `parent`'s list beside those it has, with it as its parent, at `at`."""
    held = [*cg.get_children(parent), child]
    write_cell(cg, parent, _CHILD, np.array(held, dtype=np.uint64), at)
    write_cell(cg, child, _PARENT, parent, at)


def _before(cg, *nodes: int) -> int:
    """The node `nodes`, level 2 nodes of one chunk, took the place of: over their
    supervoxels a day before the graph was built, with the cx edges they hold and the
    parent of the first."""
    at = fake_timestamp() - timedelta(days=1)
    old = cg.id_client.create_node_id(cg.get_chunk_id(nodes[0]))
    under = np.sort(np.concatenate([cg.get_children(node) for node in nodes]))
    write_cell(cg, old, _CHILD, under, at)
    write_cell(cg, old, _PARENT, cg.get_parent(nodes[0]), at)
    for one in under:
        write_cell(cg, one, _PARENT, old, at)
    for cells in cg.get_cross_chunk_edges(nodes).values():
        for layer, held in cells.items():
            write_cell(cg, old, _CX[layer], edges(*([old, one] for _, one in held)), at)
    return old


def _parted(gen_graph, *, with_m=True, wide=False) -> SimpleNamespace:
    """
    An object whose layer 3 node X over `a`, `b` and `c` an edit left as it was, beside
    the node Y it made over `b` and `c`:

        x=0       x=1             x=2
        a1━a ──── b━b1 ┅┅┅┅┅┅┅┅┅┅ m
        c ────────┘
        d, an object of its own

    Only a cross edge to `m` joins X and Y; without `m` the root lists the two alone.
    `wide` adds `b2`, a level 2 node beside `b`'s that `a` joins, and `m1` beside `m`.
    """
    supervoxels = {
        "a": SV(),
        "c": SV(seg=1),
        "d": SV(seg=2),
        "a1": SV(seg=3),
        "b": SV(x=1),
        "b1": SV(x=1, seg=1),
    }
    pairs = [("a", "b", 0.5), ("c", "b", 0.5), ("b", "b1", 0.5), ("a", "a1", 0.5)]
    if with_m:
        supervoxels["m"] = SV(x=2)
        pairs.append(("b", "m", 0.5))
    if wide:
        supervoxels |= {"b2": SV(x=1, seg=2), "m1": SV(x=2, seg=1)}
        pairs += [("a", "b2", 0.5), ("m", "m1", 0.5)]
    cg, sv = build_graph(gen_graph, n_layers=4, supervoxels=supervoxels, edges=pairs)
    x, root = above(cg, sv["a"]), cg.get_root(sv["a"])
    m = [above(cg, sv["m"])] if with_m else []
    assert above(cg, sv["b"]) == above(cg, sv["c"]) == x not in m
    at = get_valid_timestamp(None)
    y = _made(cg, x, [cg.get_parent(sv["b"]), cg.get_parent(sv["c"])], 3, m, at)
    _listed(cg, root, y, at)
    for node in [cg.get_parent(sv["m"]), *m] if with_m else []:
        write_cell(cg, node, _CX[3], edges([node, x], [node, y]), at)
    return SimpleNamespace(cg=cg, sv=sv, x=x, y=y, m=m, root=root)


def _parted_by_a_missed_name(gen_graph, holds: str) -> SimpleNamespace:
    """
    `_parted`'s wide object, X and Y made by one edit that missed what `a`'s cell holds: X
    lists `a` and `b2` alone. `a`'s cell holds the node before `b`'s, for "two" the one
    before both `b`'s and `b2`'s, or for "now" `b`'s own; `b`'s holds `a`'s node, for
    "both" the one before it, and for "alone" and "now" neither.
    """
    graph = _parted(gen_graph, wide=True)
    cg, sv = graph.cg, graph.sv
    a, b, b2, c = (cg.get_parent(sv[name]) for name in ("a", "b", "b2", "c"))
    held = [b, b2] if holds == "now" else [_before(cg, b), b2]
    held = [_before(cg, b, b2)] if holds == "two" else held
    write_cell(cg, a, _CX[2], edges(*[[a, one] for one in held]))
    if holds in ("both", "alone", "now"):
        back = [[b, _before(cg, a)]] if holds == "both" else []
        write_cell(cg, b, _CX[2], edges([b, c], *back))
    write_cell(cg, graph.x, _CHILD, np.sort(np.array([a, b2], dtype=np.uint64)))
    write_cell(cg, graph.x, _CX[3], edges())
    for node, held in ((cg.get_parent(sv["m"]), b), (graph.m[0], graph.y)):
        write_cell(cg, node, _CX[3], edges([node, held]))
    return graph


def _taken(graph) -> dict[int, int]:
    """The children `rejoined` moves in the stored tree under `graph`'s root."""
    judged = Staleness(graph.cg, None)
    tree = check.judge_stored(graph.cg, [graph.root], None, None, judged)[0]
    return rejoin.rejoined(graph.cg, tree, None)[1]


def _objects(cg, sv) -> list[set[str]]:
    """The names of the supervoxels under each root, the largest object first."""
    held = {}
    for name, one in sv.items():
        held.setdefault(int(cg.get_root(one)), set()).add(name)
    return sorted(held.values(), key=lambda names: (-len(names), sorted(names)))


@pytest.mark.timeout(180)
@pytest.mark.parametrize("edit", ["merge", "split"])
def test_a_repair_puts_two_halves_of_one_node_together(gen_graph, applied, edit):
    """
    `a`, under X, and `b`, under Y, hold each other at layer 2: after a merge or a split
    there one layer 3 node holds both, and the object is whole.
    """
    graph = _parted(gen_graph)
    cg, sv = graph.cg, graph.sv
    del applied[:]
    if edit == "merge":
        cg.add_edges("user", [sv["b"], sv["d"]], affinities=[0.3])
        assert _objects(cg, sv) == [set(sv)]
    else:
        _split(cg, sv["b"], sv["b1"])
        assert _runs(applied) == ["strict", "retry"]
        assert _objects(cg, sv) == [{"a", "a1", "b", "c", "m"}, {"b1"}, {"d"}]
    assert above(cg, sv["a"]) == above(cg, sv["b"]) == above(cg, sv["c"])
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_two_halves_no_other_node_joins_are_put_together(gen_graph):
    """
    The root's children, X and Y, hold no cross edge, and a supervoxel edge joins what
    is under them: they fall apart only where the edit left two nodes, so the merge is
    repaired and not refused.
    """
    graph = _parted(gen_graph, with_m=False)
    cg, sv = graph.cg, graph.sv
    cg.add_edges("user", [sv["b"], sv["d"]], affinities=[0.3])
    assert _objects(cg, sv) == [set(sv)]
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_two_halves_over_two_halves_are_put_together(gen_graph):
    """
    `b` and `c` are each in a layer 3 chunk of its own, `a` and `a1` in a third:

        a1━a━b
           ┗━c

    One edit left the layer 4 node P over the three beside the node it made over `b`'s and
    `c`'s, which `a` alone joins. Another left `a`'s layer 3 node beside one over `a1`,
    which holds no cross edge. The node that takes P's children has them all in one group,
    `b`'s and `c`'s, which P still lists, are in two: the merge is repaired, not refused.
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=5,
        supervoxels={
            "a": SV(x=1, y=1),
            "a1": SV(y=1),
            "b": SV(x=2, y=1),
            "c": SV(x=1, y=2),
            "d": SV(x=1, y=1, seg=1),
        },
        edges=[("a", one, 0.5) for one in ("a1", "b", "c")],
    )
    over, b, c = (above(cg, sv[name]) for name in "abc")
    p, root, at = cg.get_parent(over), cg.get_root(sv["a"]), get_valid_timestamp(None)
    assert [cg.get_chunk_layer(node) for node in (over, b, c, p)] == [3, 3, 3, 4]
    _listed(cg, root, _made(cg, p, [b, c], 4, [], at), at)
    _listed(cg, p, _made(cg, over, [cg.get_parent(sv["a1"])], 3, [], at), at)
    cg.add_edges("user", [sv["a"], sv["d"]], affinities=[0.3])
    assert _objects(cg, sv) == [set(sv)]
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_split_drops_no_edge_a_wrong_parent_hides(gen_graph, applied):
    """
    Every child of X and Y is at an end of a cut pair, so no damaged node stays beside
    the new ones, and the pair of `a` and `b` reads inactive. The split fails before it
    makes a node, and the retry leaves `a` and `b`, which it does not cut, in one object.
    """
    graph = _parted(gen_graph)
    cg, sv = graph.cg, graph.sv
    del applied[:]
    cut = [(sv["a1"], sv["a"]), (sv["c"], sv["b"])]
    cg.remove_edges("user", atomic_edges=cut, mincut=False)
    assert _runs(applied) == ["strict", "retry"]
    assert _objects(cg, sv) == [{"a", "b", "b1", "m"}, {"a1"}, {"c"}, {"d"}]
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
@pytest.mark.parametrize(
    "holds, edit",
    [(holds, edit) for holds in ("one", "both", "two") for edit in ("merge", "split")]
    + [("alone", "split"), ("now", "merge"), ("now", "split")],
)
def test_no_edit_drops_an_edge_a_cell_holds_by_a_replaced_node(gen_graph, holds, edit):
    """
    The pair of `a` and `b` reads inactive, and `a`'s cell holds no node of `b`'s now: a
    merge at `b`, and a split at `a` and at `m`, whose cell holds `b`'s node by its ID,
    leave the two in one object, under one layer 3 node. The word of `a`'s cell needs no
    other: a cut makes the node at each end anew.
    """
    graph = _parted_by_a_missed_name(gen_graph, holds)
    cg, sv = graph.cg, graph.sv
    if edit == "merge":
        cg.add_edges("user", [sv["b"], sv["d"]], affinities=[0.3])
        assert _objects(cg, sv) == [set(sv)]
    else:
        cut = [(sv["a1"], sv["a"]), (sv["m1"], sv["m"])]
        cg.remove_edges("user", atomic_edges=cut, mincut=False)
        apart = {"a1", "d", "m1"}
        assert _objects(cg, sv) == [set(sv) - apart, *({one} for one in sorted(apart))]
    assert above(cg, sv["a"]) == above(cg, sv["b"]) == above(cg, sv["b2"])
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_ends_whose_parents_sit_higher_than_their_edge_come_under_one(gen_graph):
    """
    An edit left out the edge of `a` and `b` at layer 2, which its log row does not say,
    and `a`'s cell still holds the node `b`'s took the place of. Each has its parent at
    the layer of its next cross edge, `a`, to `m`, at layer 4, and `b`, to `n`, at layer
    5; `m` and `n` keep the object whole. A split of `a1` from `a` leaves `a` and `b`
    under one layer 3 node.
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=7,
        supervoxels={
            "a": SV(x=6, y=3),
            "a1": SV(x=6, y=3, seg=1),
            "b": SV(x=7, y=3),
            "m": SV(x=6, y=4),
            "n": SV(x=8, y=3),
        },
        edges=[
            (one, other, 0.5) for one, other in ("ab", "am", "bn", "mn", ("a", "a1"))
        ],
    )
    before = cg.get_parent(sv["b"])
    cut = [(sv["a"], sv["b"])]
    made = cg.remove_edges("user", atomic_edges=cut, mincut=False)
    unsaid = edges([sv["a"], sv["m"]])
    write_cell(cg, made.operation_id, attributes.OperationLogs.RemovedEdge, unsaid)
    assert [cg.get_chunk_layer(above(cg, sv[name])) for name in "ab"] == [4, 5]
    a = cg.get_parent(sv["a"])
    write_cell(cg, a, _CX[2], edges([a, before]))
    cg.remove_edges("user", atomic_edges=[(sv["a1"], sv["a"])], mincut=False)
    assert _objects(cg, sv) == [set("abmn"), {"a1"}]
    assert above(cg, sv["a"]) == above(cg, sv["b"])
    assert cg.get_chunk_layer(above(cg, sv["a"])) == 3
    _assert_one_parent_each(cg, sv.values())


def test_a_shared_parent_takes_no_node_from_those_over_it():
    """
    Random trees and edges between their nodes: once each edge's ends share the first node
    over them above its layer, every parent sits above its child, and what was over a node
    is over it still, or the node that took its children is.
    """
    rng, top = np.random.default_rng(5), 7
    for _ in range(300):
        layers = np.append(np.sort(rng.integers(2, top, 14)), top)
        up = [rng.choice(np.flatnonzero(layers > layer)) for layer in layers[:-1]]
        up, lists = np.array([*up, -1]), np.column_stack([up, np.arange(14)])
        tree = SimpleNamespace(nodes=layers, layers=layers, lists=lists)
        parents, ends = rejoin._Parents(tree, up), rng.integers(0, 14, (5, 2)).tolist()

        def line(node: int, over: np.ndarray, layer: int = 0) -> list[int]:
            """`node` and every node over it, those above `layer`."""
            held = [node]
            while over[held[-1]] >= 0:
                held.append(int(over[held[-1]]))
            return [at for at in held if layers[at] > layer]

        def parted() -> list[tuple[int, int, int]]:
            into, over = parents.arrays()
            rows = [
                (max(layers[one], layers[other]), one, other) for one, other in ends
            ]
            firsts = [
                [line(into[end], over, at)[0] for end in both] for at, *both in rows
            ]
            return [row for row, (one, other) in zip(rows, firsts) if one != other]

        while left := parted():
            for row in left:
                parents.share(*row)
        into, over = parents.arrays()
        for node in set(range(14)) - parents.into.keys():
            assert layers[over[node]] > layers[node]
            assert {into[at] for at in line(node, up)} <= set(line(node, over))


@pytest.mark.timeout(180)
def test_no_partner_keeps_the_name_of_a_node_a_repair_empties(gen_graph):
    """`m` held both X and Y; after it, `m` holds the one node over their children."""
    graph = _parted(gen_graph)
    cg, sv = graph.cg, graph.sv
    cg.add_edges("user", [sv["b"], sv["d"]], affinities=[0.3])
    assert partners(cg, above(cg, sv["m"]), 3) == [above(cg, sv["a"])]


@pytest.mark.timeout(120)
def test_the_node_with_more_children_takes_the_others(gen_graph):
    graph = _parted(gen_graph)
    kept = graph.cg.get_parent(graph.sv["a"])
    assert _taken(graph) == {int(kept): int(graph.y)}


@pytest.mark.timeout(120)
@pytest.mark.parametrize("layer", [2, 3])
def test_a_cross_edge_one_end_holds_puts_its_ends_together(gen_graph, layer):
    """At the layer its ends' chunks part at, 2: at another it is no edge of theirs."""
    graph = _parted(gen_graph)
    cg, sv = graph.cg, graph.sv
    a, b, c = (cg.get_parent(sv[name]) for name in "abc")
    write_cell(cg, b, _CX[2], edges([b, c]))
    if layer == 3:
        write_cell(cg, a, _CX[2], edges())
        write_cell(cg, a, _CX[3], edges([a, b]))
    assert partners(cg, a, layer) == [b]
    assert _taken(graph) == ({a: graph.y} if layer == 2 else {})


@pytest.mark.timeout(120)
def test_a_cross_edge_with_no_supervoxel_edge_puts_nothing_together(
    gen_graph, monkeypatch
):
    graph = _parted(gen_graph)
    monkeypatch.setattr(rejoin, "backed", lambda cg, asked, ts: asked[:, 0] == 0)
    assert _taken(graph) == {}


@pytest.mark.timeout(120)
def test_a_cross_edge_between_two_objects_puts_them_together(gen_graph):
    """Y under a root of its own: an edit left it there, and none cut `a` from `b`."""
    graph = _parted(gen_graph)
    cg = graph.cg
    write_cell(cg, graph.root, _CHILD, np.array([graph.x, *graph.m]))
    other = _made(cg, graph.root, [graph.y], 3, [], get_valid_timestamp(None))
    judged = Staleness(cg, None)
    roots = [graph.root, other]
    tree = check.judge_stored(cg, roots, None, None, judged)[0]
    taken = rejoin.rejoined(cg, tree, None)[1]
    assert taken == {cg.get_parent(graph.sv["a"]): graph.y, graph.y: graph.root}


def _beside(gen_graph) -> SimpleNamespace:
    """
    An object with a branch over `c` and `c1` an edit replaced, left in the root's list
    beside the branch it made of the two and `e`:

        x=1          x=2
        n━n1 ┅┅┅┅┅┅┅ c━c1
        p ┅┅┅┅┅┅┅┅┅┅┅┻━e
        d, an object of its own, at x=2
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels={
            "n": SV(x=1),
            "n1": SV(x=1, seg=1),
            "p": SV(x=1, seg=2),
            "c": SV(x=2),
            "c1": SV(x=2, seg=1),
            "e": SV(x=2, seg=2),
            "d": SV(x=2, seg=3),
        },
        edges=[("n", "n1", 0.5), ("n", "c", 0.5), ("p", "c", 0.5), ("c", "c1", 0.5)],
    )
    cg.mock_edges += Edges([sv["c"], sv["e"]], [sv["e"], sv["c"]])
    old, over, root = cg.get_parent(sv["c"]), above(cg, sv["c"]), cg.get_root(sv["c"])
    n, p = (cg.get_parent(sv[name]) for name in ("n", "p"))
    n3, p3 = above(cg, sv["n"]), above(cg, sv["p"])
    at = get_valid_timestamp(None)
    new = _made(cg, old, [sv["c"], sv["c1"], sv["e"]], 3, [n, p], at)
    new_over = _made(cg, over, [new], 3, [n3, p3], at)
    _listed(cg, root, new_over, at)
    for node in (n, p):
        write_cell(cg, node, _CX[3], edges([node, old], [node, new]), at)
    for node in (n3, p3):
        write_cell(cg, node, _CX[3], edges([node, over], [node, new_over]), at)
    return SimpleNamespace(cg=cg, sv=sv, old=old, over=over, new=new, root=root)


@pytest.mark.timeout(120)
def test_a_replaced_node_live_trees_hold_the_supervoxels_of_is_told(gen_graph):
    """One of its supervoxels under no live tree, and it is made anew over that one."""
    graph = _beside(gen_graph)
    cg, stale = graph.cg, np.array([graph.old], dtype=np.uint64)
    assert rejoin.held_elsewhere(cg, stale, None)[0].tolist() == [graph.old]
    write_cell(cg, graph.sv["c1"], _PARENT, graph.old)
    gone, rows = rejoin.held_elsewhere(cg, stale, None)
    assert gone.size == 0 and rows.tolist() == [[graph.old, graph.sv["c"]]]


@pytest.mark.timeout(120)
def test_a_supervoxel_whose_new_tree_is_still_written_is_under_no_node_yet(gen_graph):
    """The node a replaced one's supervoxels are under now climbs to a root with no row:
    the repair would make a second node over them."""
    graph = _beside(gen_graph)
    cg, stale = graph.cg, np.array([graph.old], dtype=np.uint64)
    coming = cg.id_client.create_node_id(cg.get_chunk_id(graph.root), root_chunk=True)
    write_cell(cg, cg.get_parent(graph.new), _PARENT, coming)
    with pytest.raises(LockingError, match=str(coming)):
        rejoin.held_elsewhere(cg, stale, None)


@pytest.mark.timeout(120)
def test_a_cell_that_holds_a_replaced_node_of_the_tree_holds_its_replacement(gen_graph):
    """`n`'s holds the replaced one of the two alone."""
    graph = _beside(gen_graph)
    cg, node = graph.cg, graph.cg.get_parent(graph.sv["n"])
    write_cell(cg, node, _CX[3], edges([node, graph.old]))
    asked = check.Asked(cg, None)
    tree = check.judge_stored(cg, [graph.root], None, None, asked.stale)[0]
    tree = asked.named_now(tree)
    held = tree.cx_partner[tree.nodes[tree.cx_node] == node]
    assert set(held.tolist()) == {graph.old, graph.new}
    assert asked.unresolved == []


@pytest.mark.timeout(180)
def test_a_repair_drops_a_branch_beside_its_replacement(gen_graph):
    """
    A merge at the replacement: each supervoxel is under one level 2 node after it, and
    the replaced branch is in no tree.
    """
    graph = _beside(gen_graph)
    cg, sv = graph.cg, graph.sv
    cg.add_edges("user", [sv["c"], sv["d"]], affinities=[0.3])
    assert _objects(cg, sv) == [set(sv)]
    root = cg.get_root(sv["c"])
    assert not {graph.old, graph.over} & set(cg.get_children(root).tolist())
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_repair_drops_a_branch_told_above_level_2_alone(gen_graph):
    """
    The level 2 nodes across hold the replacement alone, and those over them the replaced
    branch's upper node beside it, so only that one is known to be replaced: a merge at the
    replacement drops the branch.
    """
    graph = _beside(gen_graph)
    cg, sv = graph.cg, graph.sv
    for name in ("n", "p"):
        node = cg.get_parent(sv[name])
        write_cell(cg, node, _CX[3], edges([node, graph.new]))
    cg.add_edges("user", [sv["c"], sv["d"]], affinities=[0.3])
    assert _objects(cg, sv) == [set(sv)]
    root = cg.get_root(sv["c"])
    assert not {graph.old, graph.over} & set(cg.get_children(root).tolist())
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_repair_drops_a_branch_its_own_round_is_the_first_to_meet(gen_graph):
    """
    A cross edge `b`-`z` with no supervoxel edge behind it stops a merge at `b` before it
    reads what the node over `f` holds: the upper node of a replaced branch over `g`, deep
    in the tree, beside its replacement's. The round that repairs the first meets it.
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=5,
        supervoxels={
            "a": SV(x=3),
            "k": SV(x=3, y=1),
            "g": SV(x=3, y=2),
            "b": SV(x=4),
            "h": SV(x=4, y=1),
            "f": SV(x=4, y=2),
            "d": SV(x=4, seg=1),
            "z": SV(x=5),
        },
        edges=[(*pair, 0.5) for pair in ("ab", "ak", "kg", "bh", "hf", "gf")],
    )
    old, over = cg.get_parent(sv["g"]), above(cg, sv["g"])
    (k, f, b, h, z), at = cg.get_parents([sv[one] for one in "kfbhz"]), None
    k3, f3 = above(cg, sv["k"]), above(cg, sv["f"])
    new = _made(cg, old, [sv["g"]], 4, [f], at)
    new_over = _made(cg, over, [new], 4, [f3], at)
    _listed(cg, cg.get_parent(over), new_over, at)
    for node, layer, *held in (
        (new, 3, k),
        (new_over, 3, k3),
        (k, 3, new),
        (k3, 3, new_over),
        (f, 4, new),
        (f3, 4, over, new_over),
        (b, 2, h, z),
    ):
        write_cell(cg, node, _CX[layer], edges(*[[node, one] for one in held]), at)
    cg.add_edges("user", [sv["b"], sv["d"]], affinities=[0.3])
    assert _objects(cg, sv) == [set(sv) - {"z"}, {"z"}]
    assert over not in cg.get_children(cg.get_parent(new_over))
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_replaced_branch_no_cell_holds_parts_no_children(gen_graph):
    """
    The replaced branch and the rest hold no cross edge between them, and a supervoxel
    edge joins the two: the root's children fall apart by that branch alone, which a merge
    at the replacement drops.
    """
    graph = _beside(gen_graph)
    cg, sv = graph.cg, graph.sv
    new_over = above(cg, sv["c"])
    for name in ("n", "p"):
        for node, held in (
            (cg.get_parent(sv[name]), graph.new),
            (above(cg, sv[name]), new_over),
        ):
            write_cell(cg, node, _CX[3], edges([node, held]))
    for node in (graph.old, graph.over):
        write_cell(cg, node, _CX[3], edges())
    cg.add_edges("user", [sv["c"], sv["d"]], affinities=[0.3])
    assert _objects(cg, sv) == [set(sv)]
    _assert_one_parent_each(cg, sv.values())


def _elsewhere(gen_graph) -> SimpleNamespace:
    """
    `_beside`'s object with the replacement of the branch between `n` and `p` in another:

        x=1          x=2
        n━n1 ┅┅┅┅┅┅┅ c
        p ┅┅┅┅┅┅┅┅┅┅┅┘
    """
    graph = _beside(gen_graph)
    cg, sv = graph.cg, graph.sv
    new_over = above(cg, sv["c"])
    n3, p3 = above(cg, sv["n"]), above(cg, sv["p"])
    write_cell(cg, graph.root, _CHILD, np.array([n3, graph.over, p3]))
    _made(cg, graph.root, [new_over], 3, [], get_valid_timestamp(None))
    for node in (new_over, graph.new):
        write_cell(cg, node, _CX[3], edges())
    for node in (cg.get_parent(sv["n"]), cg.get_parent(sv["p"])):
        write_cell(cg, node, _CX[3], edges([node, graph.old]))
    for node in (n3, p3):
        write_cell(cg, node, _CX[3], edges([node, graph.over]))
    return graph


@pytest.mark.timeout(180)
@pytest.mark.parametrize("joined", [True, False])
def test_what_a_replaced_branch_joined_goes_with_its_replacement(
    gen_graph, applied, joined
):
    """
    A split at `n`: `n` and `p` come under one root with `c`, whose edges to them no edit
    cut. With no supervoxel edge behind those, `n` is left no cross edge, and `p`, whose
    root the split replaces though no new node stands beside `p`, has a root of its own.
    """
    graph = _elsewhere(gen_graph)
    cg, sv = graph.cg, graph.sv
    if not joined:
        ends = np.array([sv[name] for name in "npc"], dtype=np.uint64)
        between = np.isin(cg.mock_edges.get_pairs(), ends).all(axis=1)
        cg.mock_edges = cg.mock_edges[~between]
    del applied[:]
    _split(cg, sv["n"], sv["n1"])
    assert _runs(applied)[0] == "strict" and _runs(applied)[-1] == "retry"
    left = {name: sv[name] for name in ("n", "n1", "p", "c")}
    parted = [{"c", "n", "p"}, {"n1"}] if joined else [{"c"}, {"n"}, {"n1"}, {"p"}]
    assert _objects(cg, left) == parted
    assert graph.root not in cg.get_roots(list(left.values()))
    _assert_one_parent_each(cg, left.values())


@pytest.mark.timeout(180)
def test_a_node_made_anew_takes_no_supervoxel_from_a_live_tree(gen_graph):
    """
    The replacement holds `c` and `e` alone, and no live tree but the replaced node's
    holds `c1`: a split at `n` makes that node anew over `c1`, and `c` stays with `e`.
    """
    graph = _elsewhere(gen_graph)
    cg, sv = graph.cg, graph.sv
    write_cell(cg, graph.new, _CHILD, np.sort(np.array([sv["c"], sv["e"]])))
    write_cell(cg, sv["c1"], _PARENT, graph.old)
    _split(cg, sv["n"], sv["n1"])
    over = cg.get_parent(sv["c"])
    assert over == cg.get_parent(sv["e"])
    assert cg.get_parent(sv["c1"]) not in (graph.old, graph.new, over)
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_node_dropped_under_a_parent_whose_children_fall_apart_is_not_made_anew(
    gen_graph,
):
    """
    A layer 3 node lists `k`'s and `k1`'s level 2 nodes, which nothing joins, and one the
    node over `c` and `e`, another object's, took the place of: a merge at `k` parts the
    first two and drops the third, and the other object stays as it is.
    """
    coords = {
        "k": SV(),
        "k1": SV(seg=1),
        "d": SV(seg=2),
        "c": SV(x=1),
        "e": SV(x=1, seg=1),
    }
    cg, sv = build_graph(
        gen_graph, n_layers=4, supervoxels=coords, edges=[("c", "e", 0.5)]
    )
    k, k1, live = (cg.get_parent(sv[name]) for name in ("k", "k1", "c"))
    root, over = cg.get_root(sv["k"]), cg.get_parent_chunk_id(k, 3)
    over = cg.id_client.create_node_id(over)
    for parent, children in ((over, [k, k1, _before(cg, live)]), (root, [over])):
        write_cell(cg, parent, _CHILD, np.sort(np.array(children, dtype=np.uint64)))
        for child in children:
            write_cell(cg, child, _PARENT, parent)
    cg.add_edges("user", [sv["k"], sv["d"]], affinities=[0.3])
    assert cg.get_parent(sv["c"]) == live
    assert _objects(cg, sv) == [{"c", "e"}, {"d", "k"}, {"k1"}]
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_child_parted_from_its_sibling_goes_where_its_cross_edges_start(gen_graph):
    """
    A layer 4 node lists the layer 3 nodes over `m` and `m1` and over `k` and `k1`, which
    nothing joins, and the second's first cross edge, to `z`, lies at layer 5: a merge at
    `m` parts the two, and the node over `k` and `k1` has its parent at that layer.
    """
    coords = {
        "m": SV(x=4),
        "m1": SV(x=5),
        "d": SV(x=4, seg=1),
        "k1": SV(x=6),
        "k": SV(x=7),
        "z": SV(x=8),
    }
    pairs = [("m", "m1", 0.5), ("k", "k1", 0.5), ("k", "z", 0.5)]
    cg, sv = build_graph(gen_graph, n_layers=6, supervoxels=coords, edges=pairs)
    edited, parted = above(cg, sv["m"]), above(cg, sv["k"])
    top = cg.get_parent(parted)
    assert [cg.get_chunk_layer(node) for node in (edited, parted, top)] == [3, 3, 5]
    over = cg.id_client.create_node_id(cg.get_parent_chunk_id(parted, 4))
    held = cg.get_cross_chunk_edges([parted])[parted][5][:, 1]
    write_cell(cg, over, _CX[5], edges(*[[over, one] for one in held]))
    for parent, children in ((over, [edited, parted]), (top, [over])):
        write_cell(cg, parent, _CHILD, np.sort(np.array(children, dtype=np.uint64)))
        for child in children:
            write_cell(cg, child, _PARENT, parent)
    cg.add_edges("user", [sv["m"], sv["d"]], affinities=[0.3])
    assert above(cg, sv["k"]) == above(cg, sv["k1"])
    assert cg.get_chunk_layer(cg.get_parent(above(cg, sv["k"]))) == 5
    assert _objects(cg, sv) == [{"d", "m", "m1"}, {"k", "k1", "z"}]
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(60)
def test_a_first_runs_word_on_its_own_result_is_no_finding_to_prove(gen_graph):
    """It leads the judging to its stored node, and what the judging finds decides."""
    cg, sv = build_graph(gen_graph, n_layers=4, supervoxels={"a": SV(), "b": SV(x=1)})
    stored, new = int(cg.get_parent(sv["a"])), int(cg.get_parent(sv["a"])) + 7
    twice = Finding(Damage.LISTED_TWICE, 2, [stored])
    own = Finding(Damage.CROSS_EDGES_NOT_LIFTED, 3, [new, stored])
    found = DamagedHierarchy.of("the first run", [twice, own], [new])
    met = Met(cg, found, None)
    assert met.findings == (twice,)
    assert stored in met.seeds
