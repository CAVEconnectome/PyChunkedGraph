"""
Which supervoxel pairs are edges of an object still, `history.still_edges`: told by what
the level 2 nodes over their ends hold, by what the operation log says was cut and by what
a merge wrote since, never by the parents over them.
"""

import copy
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from ..helpers import SV, above, build_graph, edges, fake_timestamp, partners
from ..helpers import spy, to_label, write_cell
from ...graph import attributes, serializers
from ...graph.cache import forget, request_scope
from ...graph.edges import Edges
from ...graph.edges.utils import active_pairs
from ...graph.edits.repair import proof
from ...graph.edits.repair.exceptions import DamagedHierarchy
from ...graph.edits.repair.history import still_edges, untouched_joins
from ...graph.edits.repair.proof import backed
from ...ingest.upgrade import atomic_layer
from .test_repair import _split

_CX = attributes.Connectivity.CrossChunkEdge


@pytest.fixture
def ring(gen_graph):
    """
    `a`, `b` and `c` joined in a ring, each in a chunk of its own under one layer 3 node,
    each with a neighbour in its chunk; `t` touches `b` and `u`, and no edge ever joined
    any two of the three:

        y=1   c━c1
              ┃ ╲
        y=0   a━a1 ━━ b━b1
              t ┄┄┄┄┄ ┘
              └┄┄┄┄┄┄ u
              x=0     x=1
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels={
            "a": SV(),
            "a1": SV(seg=1),
            "t": SV(seg=2),
            "b": SV(x=1),
            "b1": SV(x=1, seg=1),
            "u": SV(x=1, seg=2),
            "c": SV(y=1),
            "c1": SV(y=1, seg=1),
        },
        edges=[(*pair, 0.5) for pair in ("ab", "bc", "ca")]
        + [(one, f"{one}1", 0.5) for one in "abc"],
    )
    for one in "bu":
        cg.mock_edges += Edges([sv["t"], sv[one]], [sv[one], sv["t"]])
    return cg, sv


def _still(cg, sv, *pairs) -> list[bool]:
    """Whether each of `pairs`, two names, is an edge still; the same from either end."""
    rows = edges(*([sv[one], sv[other]] for one, other in pairs))
    told = still_edges(cg, rows, None)
    assert told.tolist() == still_edges(cg, rows[:, ::-1], None).tolist()
    return told.tolist()


@contextmanager
def _out_of_reach(cg, *pairs):
    """Leave `pairs` out of the edge files, as too far from the points of a merge made
    inside for it to find them."""
    files, left = cg.mock_edges, {frozenset(map(int, pair)) for pair in pairs}
    found = [frozenset(pair) not in left for pair in files.get_pairs().tolist()]
    cg.mock_edges = files[np.array(found)]
    yield
    cg.mock_edges = files


def _hold(cg, node: int, *held: int) -> None:
    """Damage `node`'s cx edges at layer 2 to hold `held` alone."""
    write_cell(cg, node, _CX[2], edges(*([node, one] for one in held)))


@pytest.mark.timeout(120)
def test_no_pair_is_told_of_none(ring):
    assert still_edges(ring[0], edges(), None).tolist() == []


@pytest.mark.timeout(120)
def test_a_pair_with_an_end_no_node_ever_listed_is_none(ring):
    """An edge file can hold a supervoxel the ingest was given in no chunk. The pairs asked
    with it are told as ever."""
    cg, sv = ring
    never = to_label(cg, 1, 1, 0, 0, 9)
    pairs = edges([sv["a"], never], [sv["a"], sv["b"]])
    assert still_edges(cg, pairs, None).tolist() == [False, True]


@pytest.mark.timeout(120)
def test_an_edge_of_the_graph_is_one_and_a_pair_that_only_touches_is_none(ring):
    cg, sv = ring
    assert _still(cg, sv, "ab", "bc", "ca", "tb") == [True, True, True, False]


@pytest.mark.timeout(120)
@pytest.mark.parametrize("holder, other", ["ab", "ba"])
def test_an_edge_one_end_alone_holds_is_one_still(ring, holder, other):
    """An edit left it out at the other end, and none was asked to cut it."""
    cg, sv = ring
    _hold(cg, cg.get_parent(sv[other]), cg.get_parent(sv["c"]))
    assert partners(cg, cg.get_parent(sv[holder]), 2)
    assert _still(cg, sv, "ab", "ca", "tb") == [True, True, False]


@pytest.mark.timeout(120)
@pytest.mark.parametrize("anew", ["forgotten", "written"])
def test_a_request_works_a_pair_out_once_until_a_row_can_be_another(ring, anew):
    """Either way round, and whatever else is asked with it: a repair asks of the same
    pairs at each of its steps. What another process writes meanwhile is met once the rows
    are forgotten, and what the request writes itself at once."""
    cg, sv = ring
    pair, other = [sv["a"], sv["b"]], [sv["b"], sv["c"]]
    another = copy.copy(cg)
    with request_scope(cg):
        assert still_edges(cg, [pair], None).tolist() == [True]
        for node in cg.get_parents(pair):
            _hold(another, node)
        assert still_edges(cg, [pair[::-1], other], None).tolist() == [True, True]
        if anew == "forgotten":
            forget(cg, cg.get_parents(pair))
        else:
            for node in cg.get_parents(pair):
                _hold(cg, node)
        assert still_edges(cg, [pair, other], None).tolist() == [False, True]


@pytest.mark.timeout(120)
def test_an_edge_neither_end_holds_is_none(ring):
    cg, sv = ring
    for name in "ab":
        _hold(cg, cg.get_parent(sv[name]), cg.get_parent(sv["c"]))
    assert _still(cg, sv, "ab", "bc") == [False, True]


@pytest.mark.timeout(120)
def test_an_edge_held_by_a_node_replaced_since_is_one_still(ring):
    """`a`'s cell alone holds `b`'s node, the one before a split of `b1` from `b`."""
    cg, sv = ring
    a, before, c = (cg.get_parent(sv[name]) for name in "abc")
    _split(cg, sv["b"], sv["b1"])
    now = cg.get_parent(sv["b"])
    assert now != before
    _hold(cg, a, before, c)
    _hold(cg, now, c)
    assert _still(cg, sv, "ab", "tb") == [True, False]


@pytest.mark.timeout(120)
@pytest.mark.parametrize("both", [True, False])
def test_a_node_above_level_2_stands_for_a_pair_someone_joined_alone(ring, both):
    """
    It lies over nodes that only touch, too: `t` joins `c1`, far from `b`, and then `b`'s
    cell holds the node over `a`, `b`, `c` and `t`, and `a`'s and `t`'s that same node or
    nothing.
    """
    cg, sv = ring
    with _out_of_reach(cg, (sv["t"], sv["b"])):
        cg.add_edges("user", [sv["t"], sv["c1"]], affinities=[0.3])
    over = above(cg, sv["b"])
    assert {above(cg, sv[name]) for name in "act"} == {over}
    _hold(cg, cg.get_parent(sv["b"]), over)
    for name in "at":
        _hold(cg, cg.get_parent(sv[name]), *([over] if both else []))
    assert _still(cg, sv, "ab", "tb") == [True, False]


@pytest.mark.timeout(120)
@pytest.mark.parametrize("merged", [False, True])
def test_a_pair_a_split_cut_is_none_though_its_object_stays_whole(ring, merged):
    """
    The ring holds `a` and `b` together past the cut. A split of `a1` then gives the node
    it makes over `a` the pair back, as its two ends share a parent, and a merge with `t`
    keeps it in the node it makes: no edit joined the two.
    """
    cg, sv = ring
    _split(cg, sv["a"], sv["b"])
    assert cg.get_root(sv["a"]) == cg.get_root(sv["b"])
    assert _still(cg, sv, "ab", "bc", "ca") == [False, True, True]
    _split(cg, sv["a"], sv["a1"])
    if merged:
        cg.add_edges("user", [sv["a"], sv["t"]], affinities=[0.3])
    held = partners(cg, cg.get_parent(sv["a"]), 2)
    assert cg.get_parent(sv["b"]) in held
    assert active_pairs(cg, edges([sv["a"], sv["b"]]), None).all()
    assert _still(cg, sv, "ab", "bc", "ca") == [False, True, True]


@pytest.fixture
def twins(gen_graph):
    """
    Two pairs that join the nodes over `a` and `b`, one's ends always under the same nodes
    as the other's, each node with a neighbour of its own:

        x=0        x=1
        a2━a ━━━━━ b━b2
           ┃       ┃
           a1 ━━━━ b1
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels={
            "a": SV(),
            "a1": SV(seg=1),
            "a2": SV(seg=2),
            "b": SV(x=1),
            "b1": SV(x=1, seg=1),
            "b2": SV(x=1, seg=2),
        },
        edges=[(*pair, 0.5) for pair in (("a", "b"), ("a1", "b1"))]
        + [(one, f"{one}{beside}", 0.5) for one in "ab" for beside in (1, 2)],
    )
    return cg, sv, edges([sv["a"], sv["b"]], [sv["a1"], sv["b1"]])


@pytest.mark.timeout(120)
@pytest.mark.parametrize("cut", [0, 1])
def test_a_cut_is_of_the_pair_it_names_and_no_other_of_its_nodes(
    twins, monkeypatch, cut
):
    """
    A split asked to cut one of the two makes both nodes anew, and the other, which holds
    them together, is an edge still. So is the edge between the two nodes, and its own
    pairs tell it, with no proof, which reads all of both sides.
    """
    cg, sv, pairs = twins
    assert still_edges(cg, pairs, None).tolist() == [True, True]
    cg.remove_edges("user", atomic_edges=[pairs[cut].tolist()], mincut=False)
    a, b = cg.get_parents([sv["a"], sv["b"]])
    assert cg.get_parents([sv["a1"], sv["b1"]]).tolist() == [a, b]
    left = [at != cut for at in (0, 1)]
    assert still_edges(cg, pairs, None).tolist() == left
    assert still_edges(cg, pairs[::-1], None).tolist() == left[::-1]
    proofs = []
    spy(monkeypatch, proof, "_none_joined", lambda cg, asked, *_: proofs.extend(asked))
    assert backed(cg, np.array([[a, 2, b]], dtype=np.uint64), None).tolist() == [True]
    assert proofs == []


@pytest.mark.timeout(120)
@pytest.mark.parametrize("ends", [("a", "b"), ("a1", "b1")])
def test_a_pair_joined_again_after_its_cut_is_an_edge(ring, ends):
    """
    By a merge of the two ends, or of their neighbours in the same nodes: it makes the
    nodes over both anew with every pair of the one object they are in from then on.
    """
    cg, sv = ring
    cut = [(sv["a"], sv["b"]), (sv["a"], sv["c"])]
    cg.remove_edges("user", atomic_edges=cut, mincut=False)
    assert cg.get_root(sv["a"]) != cg.get_root(sv["b"])
    assert _still(cg, sv, "ab", "ca") == [False, False]
    cg.add_edges("user", [sv[name] for name in ends], affinities=[0.3])
    assert _still(cg, sv, "ab", "ca", "tb") == [True, True, False]


@pytest.mark.timeout(120)
def test_a_pair_a_merge_elsewhere_made_active_stays_cut(ring):
    """A merge of `c1` with `b1`, which does not find the pair of `a` and `b` near its
    points, makes one object of the two a cut left them in, and a split of `a1` a node
    over `a` that holds `b`'s: the merge's own pair is what joins the two sides."""
    cg, sv = ring
    cut = [(sv["a"], sv["b"]), (sv["c"], sv["b"])]
    cg.remove_edges("user", atomic_edges=cut, mincut=False)
    with _out_of_reach(cg, (sv["a"], sv["b"])):
        cg.add_edges("user", [sv["c1"], sv["b1"]], affinities=[0.3])
    assert _still(cg, sv, "ab", "ca") == [False, True]
    _split(cg, sv["a"], sv["a1"])
    assert cg.get_parent(sv["b"]) in partners(cg, cg.get_parent(sv["a"]), 2)
    assert _still(cg, sv, "ab", "ca") == [False, True]
    assert still_edges(cg, edges([sv["c1"], sv["b1"]]), None).all()


def _lose_the_edit(cg, *nodes: int) -> None:
    """Damage `nodes`, one edit's, to lead first to a node under no root, as an edit that
    left them out of its own trees wrote them: no root names who made them."""
    for node in nodes:
        stray = cg.id_client.create_node_id(cg.get_chunk_id(cg.get_parent(node)))
        write_cell(cg, node, attributes.Hierarchy.Parent, stray, fake_timestamp())


@pytest.mark.timeout(120)
@pytest.mark.parametrize("lost", ["a", "b", "ab"])
def test_a_cut_is_told_by_the_root_over_either_end_and_else_ends_the_repair(ring, lost):
    """The nodes the split made over `a` and `b` hold each other again. Where no root
    names the edit that parted the two, a cut and a loss look the same."""
    cg, sv = ring
    _split(cg, sv["a"], sv["b"])
    ends = [cg.get_parent(sv[name]) for name in "ab"]
    _lose_the_edit(cg, *(cg.get_parent(sv[name]) for name in lost))
    for node, other in (ends, ends[::-1]):
        _hold(cg, node, other, cg.get_parent(sv["c"]))
    assert _still(cg, sv, "bc", "ca") == [True, True]
    if lost == "ab":
        with pytest.raises(DamagedHierarchy, match="no record tells what the edit"):
            _still(cg, sv, "ab")
    else:
        assert _still(cg, sv, "ab") == [False]


@pytest.mark.timeout(120)
def test_an_undo_and_a_redo_of_a_split_say_what_it_said(ring):
    """The undo joins what the split cut, and the redo cuts it again, by the split's own
    row, whatever damage puts back."""
    cg, sv = ring
    cut = [(sv["a"], sv["b"]), (sv["a"], sv["c"])]
    split = cg.remove_edges("user", atomic_edges=cut, mincut=False).operation_id
    cg.undo_operation("user", split)
    assert _still(cg, sv, "ab", "ca", "tb") == [True, True, False]
    cg.redo_operation("user", split)
    assert _still(cg, sv, "ab", "ca") == [False, False]
    a, b = cg.get_parent(sv["a"]), cg.get_parent(sv["b"])
    _hold(cg, a, b)
    _hold(cg, b, a, cg.get_parent(sv["c"]))
    assert _still(cg, sv, "ab", "bc") == [False, True]


@pytest.mark.timeout(120)
def test_a_pair_the_undo_of_a_merge_cut_is_none(ring):
    """It cuts every pair the merge made active, and its own row names them, whatever
    damage holds one again."""
    cg, sv = ring
    merge = cg.add_edges("user", [sv["t"], sv["b"]], affinities=[0.3]).operation_id
    assert _still(cg, sv, "tb") == [True]
    cg.undo_operation("user", merge)
    assert _still(cg, sv, "tb", "ab", "bc") == [False, True, True]
    _hold(cg, cg.get_parent(sv["t"]), cg.get_parent(sv["b"]))
    assert _still(cg, sv, "tb") == [False]


@pytest.mark.timeout(120)
def test_an_edit_no_root_names_that_left_a_pair_as_it_was_is_no_word_on_it(ring):
    """It made the nodes over `a` and `b` anew, to part each from its neighbour."""
    cg, sv = ring
    cut = [(sv["a"], sv["a1"]), (sv["b"], sv["b1"])]
    cg.remove_edges("user", atomic_edges=cut, mincut=False)
    _lose_the_edit(cg, *(cg.get_parent(sv[name]) for name in "ab"))
    assert _still(cg, sv, "ab", "bc", "ca", "tb") == [True, True, True, False]


@pytest.mark.timeout(120)
def test_what_an_edit_no_root_names_did_each_pair_s_own_supervoxels_tell(twins):
    """
    It made both nodes anew, to part each from its neighbour, and left the two pairs as
    they were. Where the one over `b` lists `b1` no more, nothing says that it did not cut
    the pair there; of the other pair it still says nothing.
    """
    cg, sv, pairs = twins
    cut = [(sv["a"], sv["a2"]), (sv["b"], sv["b2"])]
    cg.remove_edges("user", atomic_edges=cut, mincut=False)
    a, b = cg.get_parents([sv["a"], sv["b"]])
    _lose_the_edit(cg, a, b)
    assert still_edges(cg, pairs, None).tolist() == [True, True]
    write_cell(cg, b, attributes.Hierarchy.Child, np.array([sv["b"]], dtype=np.uint64))
    assert still_edges(cg, pairs[:1], None).tolist() == [True]
    with pytest.raises(DamagedHierarchy, match="no record tells what the edit"):
        still_edges(cg, pairs, None)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("cut", [False, True])
def test_a_pair_an_edit_no_root_names_put_in_ends_the_repair(ring, cut):
    """Whether that edit joined the pair or gave it, as a split gives what reads active,
    nothing says: on a pair the ingest did not join, nor on one a split cut since."""
    cg, sv = ring
    pair = ("a" if cut else "t"), "b"
    if cut:
        both = [(sv["a"], sv["b"]), (sv["a"], sv["c"])]
        cg.remove_edges("user", atomic_edges=both, mincut=False)
    cg.add_edges("user", [sv[name] for name in pair], affinities=[0.3])
    assert _still(cg, sv, pair) == [True]
    _lose_the_edit(cg, *(cg.get_parent(sv[name]) for name in pair))
    with pytest.raises(DamagedHierarchy, match="no record tells what the edit"):
        _still(cg, sv, pair)


def _told_by_the_nodes(cg, one: int, other: int) -> list[bool]:
    """What `untouched_joins` says of the edge between two level 2 nodes, from each end."""
    assert other in partners(cg, one, 2) and one in partners(cg, other, 2)
    return untouched_joins(cg, [one, other], [2, 2], [other, one], None).tolist()


@pytest.mark.timeout(120)
@pytest.mark.parametrize("taken", ["a", "a1"])
def test_a_node_one_of_whose_supervoxels_another_took_is_touched(ring, taken):
    """Whichever it is, though the node's list is what the ingest made it: an edit that
    took it can have cut the pair."""
    cg, sv = ring
    a, b = cg.get_parents([sv["a"], sv["b"]])
    assert _told_by_the_nodes(cg, a, b) == [True, True]
    write_cell(cg, sv[taken], attributes.Hierarchy.Parent, cg.get_parent(sv["c"]))
    assert _told_by_the_nodes(cg, a, b) == [False, False]


@pytest.mark.timeout(120)
def test_only_an_edge_of_the_ingest_between_two_nodes_of_its_own_is_told_by_them(ring):
    """Not what a node holds by a later cell, as damage writes it; nor what a node an edit
    made holds from its beginning, as that can be what a split gave it."""
    cg, sv = ring

    def told(*names) -> list[bool]:
        node, partner = cg.get_parents([sv[name] for name in names])
        assert partner in partners(cg, node, 2)
        return untouched_joins(cg, [node], [2], [partner], None).tolist()

    assert told("a", "b") == told("b", "a") == [True]
    _hold(cg, cg.get_parent(sv["t"]), cg.get_parent(sv["b"]))
    assert told("t", "b") == [False]
    _split(cg, sv["a"], sv["a1"])
    assert told("a", "b") == told("b", "a") == [False]


@pytest.mark.timeout(120)
def test_a_pair_a_split_alone_gave_is_none(ring):
    """`t` joins `c1`, far from `b`: then `t` and `b`, which only touch, share a parent,
    and the split of `b1` gives the node it makes over `b` that pair, and `t`'s with it.
    What reads active by the parents is no word on a pair, as they can be wrong."""
    cg, sv = ring
    with _out_of_reach(cg, (sv["t"], sv["b"])):
        cg.add_edges("user", [sv["t"], sv["c1"]], affinities=[0.3])
    assert active_pairs(cg, edges([sv["t"], sv["b"]]), None).all()
    _split(cg, sv["b"], sv["b1"])
    assert cg.get_parent(sv["t"]) in partners(cg, cg.get_parent(sv["b"]), 2)
    assert _still(cg, sv, "tb", "ab", "bc") == [False, True, True]
    assert still_edges(cg, edges([sv["t"], sv["c1"]]), None).all()


@pytest.mark.timeout(120)
def test_a_merge_s_word_is_in_one_end_s_cell_at_least(gen_graph):
    """
    `a`, alone up to layer 4, joins `b`, which has a neighbour under its layer 3 node: the
    merge itself puts that node in the place of `b`'s in the cell of `a`'s, and leaves
    `a`'s in the cell of `b`'s. No edge can have both so: each end would need a parent
    below the other's.
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=6,
        supervoxels={"a": SV(x=3), "b": SV(x=4), "b1": SV(x=5), "t": SV(x=4, seg=1)},
        edges=[("b", "b1", 0.5)],
    )
    cg.mock_edges += Edges([sv["a"], sv["t"]], [sv["t"], sv["a"]])
    assert _still(cg, sv, "ab") == [False]
    cg.add_edges("user", [sv["a"], sv["b"]], affinities=[0.3])
    a, b = cg.get_parent(sv["a"]), cg.get_parent(sv["b"])
    assert cg.get_chunk_layer(above(cg, sv["b"])) == 3
    assert partners(cg, a, 4) == [above(cg, sv["b"])] and partners(cg, b, 4) == [a]
    assert _still(cg, sv, "ab", "at") == [True, False]


@pytest.mark.timeout(120)
def test_a_cut_pair_joined_through_a_node_of_one_end_s_chunk_is_an_edge(ring):
    """`a` is cut from the rest, `t` joins `b`, then `a` joins `t` in their chunk, a merge
    that finds no pair of `a`'s near its points. The node over the two holds `b`'s, which
    stays as it was, and the pair is active."""
    cg, sv = ring
    cut = [(sv["a"], sv["b"]), (sv["a"], sv["c"])]
    cg.remove_edges("user", atomic_edges=cut, mincut=False)
    cg.add_edges("user", [sv["t"], sv["b"]], affinities=[0.3])
    assert _still(cg, sv, "ab", "tb") == [False, True]
    before = cg.get_parent(sv["b"])
    with _out_of_reach(cg, *cut):
        cg.add_edges("user", [sv["a"], sv["t"]], affinities=[0.3])
    assert cg.get_parent(sv["a"]) == cg.get_parent(sv["t"])
    assert cg.get_parent(sv["b"]) == before
    assert active_pairs(cg, edges([sv["a"], sv["b"]]), None).all()
    assert _still(cg, sv, "ab", "tb") == [True, True]


@pytest.mark.timeout(120)
def test_the_first_try_of_an_edit_finished_later_is_told_by_its_time(ring):
    """The first try, whose process died, lost the pair of `a` and `b` and left its nodes
    under no root; the second, which its row names, kept it. The row has both times."""
    cg, sv = ring
    _split(cg, sv["a"], sv["b"])
    first = [cg.get_parent(sv[name]) for name in "ab"]
    when = cg.get_node_timestamps(np.array(first[:1]), return_numpy=False)[0]
    _lose_the_edit(cg, *first)
    cut = [(sv["a"], sv["a1"]), (sv["b"], sv["b1"])]
    second = cg.remove_edges("user", atomic_edges=cut, mincut=False)
    ends = [cg.get_parent(sv[name]) for name in "ab"]
    for node, other in (ends, ends[::-1]):
        _hold(cg, node, other, cg.get_parent(sv["c"]))
    with pytest.raises(DamagedHierarchy, match="no record tells what the edit"):
        _still(cg, sv, "ab")
    tries = attributes.OperationLogs.OperationTimeStamp
    write_cell(cg, second.operation_id, tries, when, when)
    assert _still(cg, sv, "ab", "bc") == [True, True]


@pytest.mark.timeout(120)
def test_a_node_whose_edges_were_written_after_its_ingest_ends_the_repair(ring):
    """As a migration writes them, later than the node's first parent: they are not the
    ingest's word on which pairs it joined."""
    cg, sv = ring
    node = cg.get_parent(sv["a"])
    earlier = fake_timestamp() - timedelta(minutes=5)
    write_cell(cg, node, attributes.Hierarchy.Parent, cg.get_parent(node), earlier)
    with pytest.raises(DamagedHierarchy, match="not written by the ingest"):
        _still(cg, sv, "ab")


@pytest.mark.timeout(120)
def test_a_chunk_ingest_built_twice_is_no_edit_s(ring):
    """The first try of the job that built `a`'s chunk left its node over `a`, and no root
    names an operation for the node of the second."""
    cg, sv = ring
    node = cg.get_parent(sv["a"])
    first = cg.id_client.create_node_id(cg.get_chunk_id(node))
    earlier = fake_timestamp() - timedelta(minutes=5)
    write_cell(cg, sv["a"], attributes.Hierarchy.Parent, first, earlier)
    lives = cg.get_parents([sv["a"]], current=False)[0]
    assert [one for one, _ in lives] == [node, first]
    assert _still(cg, sv, "ab", "bc", "ca", "tb") == [True, True, True, False]


def _migrated(cg, monkeypatch, ingest_end) -> None:
    """
    Make `cg` a graph a migration brought to version 3, which dated the end of its ingest
    `ingest_end`: each level 2 node keeps the supervoxel pairs behind its first edges
    alone, as version 2 stored them, and the upgrade writes its cells from those.
    """
    files = cg.mock_edges.get_pairs()
    chunks = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    for coords in chunks:
        chunk = cg.get_chunk_id(layer=2, x=coords[0], y=coords[1], z=coords[2])
        for node, row in cg.range_read_chunk(chunk).items():
            child, cells = row[attributes.Hierarchy.Child][0], row.get(_CX[2], ())
            if not cells:
                continue
            first = cells[-1]
            out = files[np.isin(files[:, 0], child.value)]
            far = cg.get_parents(out[:, 1], time_stamp=first.timestamp)
            stored = out[np.isin(far, first.value[:, 1])]
            pairs = attributes.Connectivity.AtomicCrossChunkEdge[2]
            write_cell(cg, node, pairs, stored, child.timestamp)
            times = [cell.timestamp for cell in cells]
            key = serializers.serialize_uint64(node)
            cg.client.delete_cells([(key, _CX[2], times)])
    cg.meta.custom_data["earliest_ts"] = ingest_end.isoformat()
    monkeypatch.setattr(type(cg), "get_earliest_timestamp", lambda graph: ingest_end)
    for coords in chunks:
        monkeypatch.setattr(atomic_layer, "CHILDREN", {})
        atomic_layer.update_chunk(cg, coords)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("dated", [True, False])
def test_a_migrated_graph_says_what_it_said_or_ends_the_repair(
    ring, monkeypatch, dated
):
    """
    A migration that dates the ingest by the first edit writes the cells of its nodes
    later than their first parents, and no word is taken from them. One that finds no
    edit to date it by writes them at the times version 2 did, from the pairs it stored:
    they say what the graph said, and so do those of the nodes an edit made in both.
    """
    cg, sv = ring
    cut = [(sv["a"], sv["b"]), (sv["a"], sv["c"])]
    cg.remove_edges("user", atomic_edges=cut, mincut=False)
    cg.add_edges("user", [sv["t"], sv["u"]], affinities=[0.3])
    _split(cg, sv["c"], sv["c1"])
    said = _still(cg, sv, "ab", "bc", "ca", "tu")
    assert said == [False, True, False, True]
    epoch = datetime.fromtimestamp(0, timezone.utc)
    _migrated(cg, monkeypatch, cg.get_earliest_timestamp() if dated else epoch)
    if dated:
        # Of `t` and `u`, alone after the ingest, the merge's nodes alone have cells.
        assert _still(cg, sv, "tu") == [True]
        with pytest.raises(DamagedHierarchy, match="not written by the ingest"):
            _still(cg, sv, "bc")
    else:
        assert _still(cg, sv, "ab", "bc", "ca", "tu") == said


@pytest.mark.timeout(120)
@pytest.mark.parametrize("fragment", [False, True])
def test_a_cut_stands_where_damage_alone_puts_the_pair_back(
    ring, monkeypatch, fragment
):
    """
    `a` is cut from the rest and merged with `t`, and the nodes over `a` and `b` hold each
    other again: that merge is no word on `b`, whose object it left as it was. Nor is it
    once `a` is a part of a supervoxel split since, whose ID no log row names.
    """
    cg, sv = ring
    cut = [(sv["a"], sv["b"]), (sv["a"], sv["c"])]
    cg.remove_edges("user", atomic_edges=cut, mincut=False)
    cg.add_edges("user", [sv["a"], sv["t"]], affinities=[0.3])
    a, b = cg.get_parent(sv["a"]), cg.get_parent(sv["b"])
    _hold(cg, a, b)
    _hold(cg, b, a, cg.get_parent(sv["c"]))
    if fragment:
        whole, sv["a"] = sv["a"], np.uint64(sv["a"] + 50)
        for node, when in cg.get_parents([whole], current=False)[0]:
            write_cell(cg, sv["a"], attributes.Hierarchy.Parent, node, when)
        former = np.array([whole], dtype=np.uint64)
        write_cell(cg, sv["a"], attributes.Hierarchy.FormerIdentity, former)
        monkeypatch.setattr(type(cg.meta), "ocdbt_seg", True)
    assert _still(cg, sv, "ab", "bc") == [False, True]
