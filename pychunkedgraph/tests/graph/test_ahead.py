"""
What an edit's gate judges below the edit's path, worked out beside the build: the walk
and the evidence are those the gate would work out itself, whatever the edit, and nothing
begun beside an edit outlives it.
"""

from dataclasses import fields

import numpy as np
import pytest
from kvdbclient import overlap

from ..helpers import SV, above, build_graph, partners, spy
from ...graph import cache, types
from ...graph.edges import Edges
from ...graph.edits import edits
from ...graph.edits.repair import check, gate, proof
from ...graph.edits.repair.records import Damage, Finding
from .test_check import _interior, _listed, _path, _skipping
from .test_repair import _named, _split, _two_objects

pytestmark = pytest.mark.usefixtures("no_dumps")


@pytest.fixture
def both(monkeypatch) -> list[bool]:
    """
    Every first run's gate reads its tree with the walk made ahead and without it, the two
    compared field by field; whether each took the walk, in order.
    """
    took, read_tree, takes = [], gate.read_tree, check._Walk.takes

    def noted(self, ahead):
        took.append(takes(self, ahead))
        return took[-1]

    def compared(cg, roots, path, time_stamp, writes, *, ahead=None, judged=None):
        alone = read_tree(cg, roots, path, time_stamp, writes, judged=judged)
        tree = read_tree(
            cg, roots, path, time_stamp, writes, ahead=ahead, judged=judged
        )
        for one in fields(check.Tree):
            left, right = getattr(tree, one.name), getattr(alone, one.name)
            assert left.dtype == right.dtype and np.array_equal(left, right), one.name
        return tree

    monkeypatch.setattr(check._Walk, "takes", noted)
    monkeypatch.setattr(gate, "read_tree", compared)
    return took


def _merge(cg, one: int, other: int):
    return cg.add_edges("user", [one, other], affinities=[0.3])


def _far_named(gen_graph):
    """
    One object in a seven layer graph, and `w`, another. Double lines are faces of layer
    6 chunks; each supervoxel along the top is joined to the next, `14` to `m` too:

               x=14   x=15 ║ x=16   x=17  ...  x=24
        y=15    14 ─── 15 ═╬═ 16 ─── 17 ─ ... ─ 24
              ═════════════╬══════
        y=16    m      w   ║

    The layer 3 node over `14` and `15`, a child of the layer 6 one, holds that over `16`
    and `17`, three levels below its own.
    """
    row = [str(x) for x in range(14, 25)]
    cg, sv = build_graph(
        gen_graph,
        n_layers=7,
        supervoxels={
            **{name: SV(x=int(name), y=15) for name in row},
            "m": SV(x=14, y=16),
            "w": SV(x=15, y=16),
        },
        edges=[("14", "m", 0.5), *((*two, 0.5) for two in zip(row, row[1:]))],
    )
    holder, far, root = above(cg, sv["15"]), above(cg, sv["16"]), cg.get_root(sv["m"])
    assert far in partners(cg, holder, 6)
    for node, layers in ((holder, [3, 6]), (far, [3, 4, 5, 6])):
        over = [node]
        while cg.get_parent(over[-1]) != root:
            over.append(cg.get_parent(over[-1]))
        assert [cg.get_chunk_layer(one) for one in over] == layers
    return cg, sv


#: A graph, and the edit made on it: its two supervoxels, cut apart or joined.
_EDITS = {
    "a split beside other branches": (_two_objects, _split, ("m", "m1")),
    "a split at the end of a branch": (_two_objects, _split, ("r", "s")),
    "a merge of two objects": (_two_objects, _merge, ("q", "w")),
    "a split under skipped layers": (_skipping, _split, ("a1", "a")),
    "a split leaving a far part alone": (_interior, _split, ("a2", "a1")),
    "a split at the top": (_interior, _split, ("a", "b")),
    "a merge into a far part": (_interior, _merge, ("a", "w")),
    "a merge beside a far name": (_far_named, _merge, ("m", "w")),
}


@pytest.mark.timeout(180)
@pytest.mark.parametrize("name", _EDITS)
def test_a_tree_with_the_walk_made_ahead_is_the_tree_read_alone(gen_graph, both, name):
    build, edit, ends = _EDITS[name]
    cg, sv = build(gen_graph)[:2]
    edit(cg, *(sv[end] for end in ends))
    assert both == [True]


@pytest.mark.timeout(180)
@pytest.mark.parametrize("twice", [False, True], ids=["once", "twice"])
def test_a_node_a_second_branch_lists_is_met_as_one_walk_meets_it(
    gen_graph, both, twice
):
    """
    `t`'s level 2 node, listed by its parent and by the one over `r`: which lists it first
    is the order of one walk, so a walk made ahead of the path's is not taken.
    """
    cg, sv = _two_objects(gen_graph)
    if twice:
        _listed(cg, above(cg, sv["r"]), cg.get_parent(sv["t"]))
    path = _path(cg, sv["r"])
    listed = cg.get_children(path[cg.get_chunk_layers(path) > 2], flatten=True)
    walk = check.walk_ahead(cg, np.setdiff1d(listed, path), None, None)
    root = [cg.get_root(sv["r"])]
    gate.read_tree(cg, root, path, None, None, ahead=walk)
    assert both == [not twice]


@pytest.mark.timeout(180)
@pytest.mark.parametrize("name", _EDITS)
def test_the_gate_works_out_no_evidence_of_its_own(gen_graph, monkeypatch, name):
    """Every level 2 node it asks of was asked beside the build: one left out costs the
    gate a read of edge files and a climb."""
    build, edit, ends = _EDITS[name]
    cg, sv = build(gen_graph)[:2]
    asked, during = [], []
    spy(
        monkeypatch,
        proof,
        "edge_file_pairs",
        lambda _, nodes, *__, **___: asked.append(nodes),
    )
    real = gate.check_edit

    def checked(*args):
        # What was begun is waited for before the gate asks anything.
        for begun in list(overlap.begun()):
            begun.result()
        waited = len(asked)
        real(*args)
        during.append((waited, len(asked)))

    monkeypatch.setattr(gate, "check_edit", checked)
    edit(cg, *(sv[end] for end in ends))
    assert during and all(after == waited for waited, after in during)
    nodes = np.concatenate(asked)
    assert np.unique(nodes).size == nodes.size, "a node's evidence worked out twice"


@pytest.mark.timeout(180)
def test_a_merge_s_gate_climbs_to_what_storage_names_beside_the_build(
    gen_graph, monkeypatch
):
    """However deep under a node the merge keeps: a climb after the build is a wait."""
    cg, sv = _far_named(gen_graph)
    far, climbed, during = int(above(cg, sv["16"])), [], []
    spy(
        monkeypatch,
        check,
        "get_ancestors",
        lambda _, nodes, *__: climbed.append(nodes.tolist()),
    )
    real = gate.check_edit

    def checked(*args):
        for begun in list(overlap.begun()):
            begun.result()
        waited = len(climbed)
        real(*args)
        during.append((waited, len(climbed)))

    monkeypatch.setattr(gate, "check_edit", checked)
    _merge(cg, sv["m"], sv["w"])
    assert climbed == [[far]] and during == [(1, 1)]


class TestEvidence:
    """The supervoxel edges that count for level 2 nodes, each worked out once."""

    @pytest.fixture
    def graph(self, gen_graph):
        cg, sv = _two_objects(gen_graph)
        return cg, {name: int(cg.get_parent(node)) for name, node in sv.items()}

    def _alone(self, cg, nodes):
        nodes = np.array(nodes, dtype=np.uint64)
        return proof.Evidence(cg, None, types.empty_2d).of(nodes)

    def test_what_was_begun_is_what_is_asked_and_the_rest_is_worked_out(
        self, graph, monkeypatch
    ):
        cg, level2 = graph
        asked = np.unique([level2[name] for name in ("q", "r", "s", "w")])
        asked = asked.astype(np.uint64)
        expected = self._alone(cg, asked)
        assert expected[1].size
        read = []
        spy(
            monkeypatch,
            proof,
            "edge_file_pairs",
            lambda _, nodes, *__, **___: read.append(nodes.tolist()),
        )
        with cache.edit_scope(cg):
            evidence = proof.Evidence(cg, None, types.empty_2d)
            evidence.begin(asked[:2])
            evidence.begin(asked[1:2])
            for _ in range(2):
                found = evidence.of(asked)
                for one, other in zip(found, expected):
                    assert one.dtype == other.dtype and np.array_equal(one, other)
        assert read == [asked[:2].tolist(), asked[2:].tolist()]

    def test_a_node_s_error_is_raised_where_the_node_is_asked(self, graph, monkeypatch):
        """Two nodes begun together list one supervoxel, and one is asked alone."""
        cg, level2 = graph
        one, other = sorted((level2["s"], level2["t"]))
        lists = cg.get_children(np.array([one, other], dtype=np.uint64))
        _listed(cg, one, lists[np.uint64(other)][0])
        with cache.edit_scope(cg):
            evidence = proof.Evidence(cg, None, types.empty_2d)
            evidence.begin(np.array([one, other], dtype=np.uint64))
            holders, _ = evidence.of(np.array([other], dtype=np.uint64))
            assert set(holders.tolist()) == {other}
            with pytest.raises(ValueError, match="conflicting parents"):
                evidence.of(np.array([one, other], dtype=np.uint64))

    @pytest.fixture
    def facing(self, gen_graph, monkeypatch):
        """
        `a`'s level 2 node, at x 3 of a five layer graph, and the layer 3 node over `f`
        and `g`, at x 4 and 5: `a`-`f` joins them at layer 4. Before it, `a`'s chunk holds
        an edge to each of `b` to `e`, beside `f`, which joins nothing. With the graph,
        the two nodes and how many pairs each climb was asked for.
        """
        names = "bcdefh"
        cg, sv = build_graph(
            gen_graph,
            n_layers=5,
            supervoxels={
                "a": SV(x=3),
                **{name: SV(x=4, seg=at) for at, name in enumerate(names)},
                "g": SV(x=5),
            },
            edges=[("a", "f", 0.5), ("f", "g", 0.5), ("a", "h", 0.5), ("f", "h", 0.5)],
        )
        apart = [sv[name] for name in "bcde"]
        cg.mock_edges = Edges([sv["a"]] * len(apart), apart) + cg.mock_edges
        climbed = []
        spy(
            monkeypatch,
            proof,
            "active_pairs",
            lambda _, pairs, *__, **___: climbed.append(len(pairs)),
        )
        return cg, int(cg.get_parent(sv["a"])), int(above(cg, sv["f"])), climbed

    def test_one_edge_proves_a_cross_edge(self, facing):
        """Two join `a`'s node and the one over `f` and `h`, which lists both far ends."""
        cg, node, over, climbed = facing
        (low,) = [one for one in cg.get_children(over) if cg.get_children(one).size > 1]
        evidence = proof.Evidence(cg, None, types.empty_2d)
        assert proof.unbacked(cg, [node], [4], [low], evidence) == []
        assert climbed == [1]

    def test_every_edge_is_asked_where_the_first_ones_prove_nothing(self, facing):
        """The first `_FIRST_EDGES` with a far end in the partner's chunk join nothing."""
        cg, node, over, climbed = facing
        evidence = proof.Evidence(cg, None, types.empty_2d)
        assert proof.unbacked(cg, [node], [4], [over], evidence) == []
        assert climbed == [proof._FIRST_EDGES, 6]
        apart = int(cg.get_parent(cg.mock_edges.node_ids2[0]))
        found = proof.unbacked(cg, [node], [4], [apart], evidence)
        assert found == [Finding(Damage.NO_SUPERVOXEL_EDGE, 4, [node, apart])]


class _Broken(Exception):
    """A failure of the edit's own, not damage."""


@pytest.mark.timeout(180)
@pytest.mark.parametrize(
    "owner, name",
    [
        (edits.CreateParentNodes, "_refuse_unbacked"),
        (edits.CreateParentNodes, "_create_new_parents"),
        (edits.CreateParentNodes, "check_new_nodes"),
        (gate, "check_edit"),
        (gate, "judge"),
        (edits, "pending_rows"),
    ],
    ids=lambda one: one if isinstance(one, str) else one.__name__.rsplit(".", 1)[-1],
)
def test_what_was_begun_beside_an_edit_ends_with_it(
    gen_graph, monkeypatch, owner, name
):
    """A later read of the thread going on with a dead edit's walk."""
    cg, sv = _two_objects(gen_graph)
    begun = []
    spy(monkeypatch, overlap, "beside", begun.append)

    def broken(*_, **__):
        raise _Broken(name)

    monkeypatch.setattr(owner, name, broken)
    with pytest.raises(Exception, match=name):
        _split(cg, sv["m"], sv["m1"])
    assert begun and overlap.begun() == []
    assert int(cg.get_root(sv["m"])) == int(cg.get_root(sv["m1"]))


@pytest.mark.timeout(180)
@pytest.mark.parametrize("what", ["walk_ahead", "partners_elsewhere"])
def test_a_walk_ahead_that_fails_leaves_the_gate_its_own(gen_graph, monkeypatch, what):
    cg, sv = _two_objects(gen_graph)
    _named(cg, cg.get_parent(sv["r"]), 3, cg.get_parent(sv["w"]))
    read, trees = gate.read_tree, []

    def noted(*args, ahead=None, judged=None):
        assert ahead is None
        trees.append(read(*args, judged=judged))
        return trees[-1]

    def broken(*_, **__):
        raise _Broken(what)

    monkeypatch.setattr(gate, "read_tree", noted)
    monkeypatch.setattr(gate, what, broken)
    _split(cg, sv["m"], sv["m1"])
    assert trees, "the damage beside the split is still met"
    assert cg.get_root(sv["m1"]) != cg.get_root(sv["m"]) == cg.get_root(sv["r"])


@pytest.mark.timeout(120)
def test_a_stitch_mode_edit_begins_no_walk_beside_it(gen_graph, monkeypatch):
    """No gate judges it, so a walk made ahead of one is work for nothing: it begins one
    read alone, that of the nodes over its supervoxels, which its lock has dropped."""
    cg, sv = _two_objects(gen_graph)
    begun = []
    spy(monkeypatch, overlap, "beside", begun.append)
    cg.add_edges("user", [sv["q"], sv["w"]], affinities=[0.3], stitch_mode=True)
    assert len(begun) == 1 and cg.get_root(sv["q"]) == cg.get_root(sv["w"])


def _row(gen_graph):
    """`x` with one partner over each of two faces, `p` at layer 4 and `r` at layer 5."""
    return build_graph(
        gen_graph,
        n_layers=6,
        supervoxels={
            "x": SV(x=3, y=7),
            "y": SV(x=2, y=7),
            "p": SV(x=4, y=7),
            "r": SV(x=3, y=8),
        },
        edges=[("x", "p", 0.9), ("x", "r", 0.9)],
    )


@pytest.mark.timeout(180)
def test_partners_of_every_layer_are_asked_beside_the_build(
    gen_graph, both, monkeypatch
):
    """Level 2 partners held above level 2, each rewritten at its own layer."""
    cg, sv = _row(gen_graph)
    begun = []
    begin = proof.Evidence.begin

    def noted(self, nodes):
        begun.append(set(np.asarray(nodes).tolist()))
        begin(self, nodes)

    monkeypatch.setattr(proof.Evidence, "begin", noted)
    _merge(cg, sv["x"], sv["y"])
    assert both == [True]
    kept = {int(cg.get_parent(sv["p"])), int(cg.get_parent(sv["r"]))}
    assert begun[1] - begun[0] == kept
