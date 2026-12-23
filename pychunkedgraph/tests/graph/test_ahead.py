"""
What an edit's gate judges below the edit's path, worked out beside the build: the walk
and the evidence are those the gate would work out itself, whatever the edit, and nothing
begun beside an edit outlives it.
"""

from dataclasses import fields

import numpy as np
import pytest
from kvdbclient import overlap

from ..helpers import SV, above, build_graph, spy
from ...graph import cache, types
from ...graph.edits import edits, err_dump
from ...graph.edits.repair import check, gate, proof
from .test_check import _interior, _listed, _path, _skipping
from .test_repair import _named, _split, _two_objects


@pytest.fixture(autouse=True)
def no_dumps(monkeypatch) -> None:
    """No error dump an edit makes is written anywhere."""
    monkeypatch.setattr(err_dump, "dump_err_artifact", lambda cg, op_id, payload: None)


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

    def compared(cg, roots, path, time_stamp, writes, *, ahead=None):
        alone = read_tree(cg, roots, path, time_stamp, writes)
        tree = read_tree(cg, roots, path, time_stamp, writes, ahead=ahead)
        for one in fields(check.Tree):
            left, right = getattr(tree, one.name), getattr(alone, one.name)
            assert left.dtype == right.dtype and np.array_equal(left, right), one.name
        return tree

    monkeypatch.setattr(check._Walk, "takes", noted)
    monkeypatch.setattr(gate, "read_tree", compared)
    return took


def _merge(cg, one: int, other: int):
    return cg.add_edges("user", [one, other], affinities=[0.3])


#: A graph, and the edit made on it: its two supervoxels, cut apart or joined.
_EDITS = {
    "a split beside other branches": (_two_objects, _split, ("m", "m1")),
    "a split at the end of a branch": (_two_objects, _split, ("r", "s")),
    "a merge of two objects": (_two_objects, _merge, ("q", "w")),
    "a split under skipped layers": (_skipping, _split, ("a1", "a")),
    "a split leaving a far part alone": (_interior, _split, ("a2", "a1")),
    "a split at the top": (_interior, _split, ("a", "b")),
    "a merge into a far part": (_interior, _merge, ("a", "w")),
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
    walk = check.walk_ahead(cg, np.setdiff1d(listed, path), None)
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

    def noted(*args, ahead=None):
        assert ahead is None
        trees.append(read(*args))
        return trees[-1]

    def broken(*_, **__):
        raise _Broken(what)

    monkeypatch.setattr(gate, "read_tree", noted)
    monkeypatch.setattr(gate, what, broken)
    _split(cg, sv["m"], sv["m1"])
    assert trees, "the damage beside the split is still met"
    assert cg.get_root(sv["m1"]) != cg.get_root(sv["m"]) == cg.get_root(sv["r"])


@pytest.mark.timeout(120)
def test_a_stitch_mode_edit_begins_nothing_beside_it(gen_graph, monkeypatch):
    """No gate judges it, so a walk made ahead of one is work for nothing."""
    cg, sv = _two_objects(gen_graph)
    begun = []
    spy(monkeypatch, overlap, "beside", begun.append)
    cg.add_edges("user", [sv["q"], sv["w"]], affinities=[0.3], stitch_mode=True)
    assert begun == [] and cg.get_root(sv["q"]) == cg.get_root(sv["w"])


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
