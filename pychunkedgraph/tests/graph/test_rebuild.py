"""
The repair's rebuild: an edit whose strict first run met damage runs again as a rebuild
of the trees it locked, and of the live trees beside them it could lock all at once,
from their level 2 nodes and supervoxel pairs.
"""

import copy
from datetime import timedelta

import numpy as np
import pytest

from ..helpers import StorageReads, above, edges, fake_timestamp, partners, spy
from ..helpers import while_written
from ..helpers import write_cell
from ...graph import attributes, operation, waiting_edits
from ...graph.edges import Edges
from ...graph.edits import unfinished
from ...graph.edits.repair import judging, rebuild
from ...graph.edits.repair.exceptions import DamagedHierarchy
from ...graph.edits.repair.records import Damage, Finding
from ...graph.exceptions import LockingError
from .test_repair import _PARENT, _STATES, _assert_one_parent_each
from .test_repair import _false_name, _flags, _kept_partner, _named, _over_a_gap
from .test_repair import _runs, _split, _two_objects
from .test_repair import applied, dumps

_CHILD = attributes.Hierarchy.Child
_CX = attributes.Connectivity.CrossChunkEdge

#: An operation id no edit of these tests draws.
_ANOTHER_EDIT = np.uint64(999_999)
_STATUS = attributes.OperationLogs.StatusCodes


@pytest.mark.timeout(180)
@pytest.mark.parametrize("again", [False, True])
@pytest.mark.parametrize("joined", ["file", "fake"])
def test_a_cut_pair_stays_cut_through_a_rebuild(gen_graph, applied, joined, again):
    """
    A kept partner across a pair an earlier split cut, an edge of the graph's files or
    one a merge stored: the rebuild leaves the pair out as the log says it was cut, so
    the two objects stay apart, also where the nodes over its ends hold each other
    again, and the split lands.
    """
    cg, sv = _over_a_gap(gen_graph, joined=joined)
    _split(cg, sv["a"], sv["c"])
    other = int(cg.get_root(sv["c"]))
    _kept_partner(cg, sv["a"], sv["c"])
    if again:
        ends = cg.get_parent(sv["a"]), cg.get_parent(sv["c"])
        _named(cg, ends[0], 3, ends[1])
        _named(cg, ends[1], 3, ends[0])
    del applied[:]
    _split(cg, sv["b"], sv["b1"])
    assert _runs(applied) == ["strict", "retry"]
    assert applied[1]["repair"].beside == [other]
    assert cg.get_root(sv["c"]) == cg.get_root(sv["d"]) != cg.get_root(sv["a"])
    assert cg.get_root(sv["b1"]) != cg.get_root(sv["b"]) == cg.get_root(sv["a"])
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_node_another_object_took_goes_back_to_what_its_edges_join(
    gen_graph, applied
):
    """
    A level 2 node the edit's tree lists while its own parent cell climbs to another
    live object: the retry locks that object too, and puts the node back beside `r`,
    from which no edit cut it. The other object keeps what its own edges join.
    """
    cg, sv = _two_objects(gen_graph)
    other = int(cg.get_root(sv["w"]))
    write_cell(cg, cg.get_parent(sv["s"]), _PARENT, above(cg, sv["w"]))
    del applied[:]
    _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict", "retry"]
    assert applied[1]["repair"].beside == [other]
    roots = {at: int(cg.get_root(sv[at])) for at in ("r", "r1", "s", "q", "w", "v")}
    assert roots["s"] == roots["r"] == roots["q"] != roots["r1"]
    assert roots["w"] == roots["v"] not in {roots["r"], roots["r1"], other}
    _assert_one_parent_each(cg, sv.values())


def _read_by_parent_step(monkeypatch, read) -> list[object]:
    """What `read(cg)` answers inside the edit as each parent step a repair builds is
    made, in order: storage as the parent step reads it."""
    seen = []
    spy(
        monkeypatch,
        rebuild,
        "CreateParentNodes",
        lambda cg, **named: seen.append(read(cg)),
    )
    return seen


@pytest.mark.timeout(180)
def test_a_child_whose_parent_cell_names_a_dead_tree_stays_with_its_live_lister(
    gen_graph, applied, monkeypatch
):
    """
    A level 2 node the edit's tree lists while its parent cell points to a node under a
    root an earlier edit replaced: the retry keeps it under the live node with it as a
    child, so the live tree holds it, and the dead root is no root the edit replaces.
    """
    cg, sv = _two_objects(gen_graph)
    dead = above(cg, sv["w"])
    gone = int(cg.get_root(sv["w"]))
    _split(cg, sv["w"], sv["v"])
    node = int(cg.get_parent(sv["s"]))
    listing_parent = int(cg.get_parent(node))
    write_cell(cg, node, _PARENT, dead)
    former = int(cg.get_root(sv["r"]))
    seen = _read_by_parent_step(
        monkeypatch, lambda graph: int(graph.get_parent(node, stored=True))
    )
    del applied[:]
    _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict", "retry"]
    assert applied[1]["repair"].beside == []
    assert seen[0] == listing_parent
    roots = {at: int(cg.get_root(sv[at])) for at in ("r", "r1", "s", "q", "t")}
    assert roots["s"] == roots["r"] == roots["q"] == roots["t"] != roots["r1"]
    assert _flags(cg, [former, gone]) == {former: _STATES.REPAIRED.value}
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
@pytest.mark.parametrize("joined", [True, False])
def test_a_child_two_live_parents_list_goes_where_its_edges_or_else_its_cell_say(
    gen_graph, applied, monkeypatch, joined
):
    """
    A level 2 node the parent over the split lists while its parent cell points to a
    live node of the other object, which lists it too: the retry puts it back beside `r`,
    from which no edit cut it. With no supervoxel edge between the two, which their cells
    hold by damage alone, it corrects the child list of the parent over the split to leave
    it out, and rebuilds it in the tree its parent cell points to, where nothing joins it.
    """
    cg, sv = _two_objects(gen_graph)
    if not joined:
        ends = np.array([sv["r"], sv["s"]], dtype=np.uint64)
        between = np.isin(cg.mock_edges.get_pairs(), ends).all(axis=1)
        cg.mock_edges = cg.mock_edges[~between]
        nodes = cg.get_parents(ends)
        for node, other in (nodes, nodes[::-1]):
            held = [[node, one] for one in partners(cg, node, 2)]
            made = [edge for edge in held if edge[1] != other]
            _, began = cg.get_parents([node], current=False)[0][-1]
            write_cell(cg, node, _CX[2], edges(*made), began)
            write_cell(cg, node, _CX[2], edges(*held))
    kept, keeper = int(cg.get_parent(sv["s"])), int(above(cg, sv["w"]))
    listing_parent, other = int(above(cg, sv["r"])), int(cg.get_root(sv["w"]))
    write_cell(cg, kept, _PARENT, keeper)
    write_cell(cg, keeper, _CHILD, np.append(cg.get_children(keeper), np.uint64(kept)))
    listed = cg.get_children(listing_parent).tolist()
    seen = _read_by_parent_step(
        monkeypatch,
        lambda graph: graph.get_children(listing_parent, stored=True).tolist(),
    )
    del applied[:]
    _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict", "retry"]
    assert applied[1]["repair"].beside == [other]
    assert kept in listed
    roots = {at: int(cg.get_root(sv[at])) for at in ("r", "r1", "s", "w", "v")}
    if joined:
        assert roots["s"] == roots["r"] != roots["r1"]
    else:
        assert seen[0] == [child for child in listed if child != kept]
        assert roots["s"] not in {roots["r"], roots["r1"], roots["w"]}
    assert roots["w"] == roots["v"] not in {roots["r"], roots["r1"], other}
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_lister_keeping_no_child_is_dropped_from_its_lister(gen_graph, applied):
    """
    The layer 3 node over `q` lists only `q`'s level 2 node, whose parent cell points to
    the live node over `t`, beside the split's kept sibling `s` that fails its first
    run: the retry makes no node in that layer 3 node's place, its root drops it, and
    every new node has a child.
    """
    cg, sv = _two_objects(gen_graph)
    listing_parent = int(above(cg, sv["q"]))
    write_cell(cg, cg.get_parent(sv["q"]), _PARENT, above(cg, sv["t"]))
    write_cell(cg, cg.get_parent(sv["s"]), _PARENT, above(cg, sv["w"]))
    del applied[:]
    _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict", "retry"]
    roots = {at: int(cg.get_root(sv[at])) for at in ("q", "r", "t", "r1", "s", "w")}
    assert roots["q"] == roots["r"] == roots["t"] == roots["s"] != roots["r1"]
    assert roots["w"] not in {roots["r"], roots["r1"]}
    assert listing_parent not in cg.get_children(roots["q"])
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_an_end_no_live_object_holds_keeps_the_edge_to_itself(gen_graph, applied):
    """
    `s`'s level 2 node is in no live tree: the parent over `r` lists it no more, and its
    parent cell points to a node under a root an earlier edit replaced. A split of `r`
    makes `r`'s node anew without the edge, which `s`'s own cell keeps for the edit that
    finds where `s` belongs.
    """
    cg, sv = _two_objects(gen_graph)
    dead, node = above(cg, sv["w"]), cg.get_parent(sv["s"])
    _split(cg, sv["w"], sv["v"])
    before, over = cg.get_parent(sv["r"]), above(cg, sv["r"])
    kept = cg.get_children(over)
    write_cell(cg, over, _CHILD, kept[kept != node])
    write_cell(cg, node, _PARENT, dead)
    del applied[:]
    _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict", "retry"]
    assert partners(cg, cg.get_parent(sv["r"]), 2) == []
    assert partners(cg, node, 2) == [before] and cg.get_parent(node) == dead
    left = {name: one for name, one in sv.items() if name != "s"}
    whole = {int(cg.get_root(left[name])) for name in ("r", "q", "u", "t", "m")}
    assert len(whole) == 1 and cg.get_root(sv["r1"]) not in whole
    _assert_one_parent_each(cg, left.values())


@pytest.mark.timeout(120)
def test_a_clean_edit_never_looks_beside(gen_graph, applied, monkeypatch):
    """An edit whose strict first run passes never reads the trees beside its own."""

    def unread(*args, **named):
        raise AssertionError("a clean edit read the trees beside its own")

    monkeypatch.setattr(operation, "judge_involved", unread)
    cg, sv = _two_objects(gen_graph)
    _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict"]


@pytest.mark.timeout(180)
def test_a_tree_beside_another_edit_holds_fails_the_edit(gen_graph, applied):
    """
    The kept partner's object held for good by another operation's indefinite lock: the
    retry cannot lock every tree beside, so the edit fails before any rebuild, nothing
    is written, its root reads invalid, and the other object keeps its root and lock.
    """
    cg, sv = _over_a_gap(gen_graph)
    former, other = int(cg.get_root(sv["a"])), int(cg.get_root(sv["c"]))
    _kept_partner(cg, sv["a"], sv["c"])
    assert cg.client.lock_root_indefinitely(np.uint64(other), _ANOTHER_EDIT)
    del applied[:]
    with pytest.raises(LockingError, match=str(other)):
        _split(cg, sv["b"], sv["b1"])
    assert _runs(applied) == ["strict"]
    assert cg.get_root(sv["b1"]) == cg.get_root(sv["b"]) == former
    assert cg.get_root(sv["c"]) == other
    assert not cg.client.lock_root(np.uint64(other), _ANOTHER_EDIT + np.uint64(1))
    assert _flags(cg, [former, other]) == {former: _STATES.INVALID.value}


def _once_the_edit_began(monkeypatch, act) -> None:
    """Run `act` once, after the next edit took its time and before its first run."""
    waiting = [act]
    spy(
        monkeypatch,
        operation.GraphEditOperation,
        "_apply_scoped",
        lambda *args, **named: waiting.pop()() if waiting else None,
    )


@pytest.mark.timeout(180)
def test_a_tree_beside_edited_since_the_edit_began_fails_the_edit(
    gen_graph, applied, monkeypatch
):
    """
    The object beside is split after this edit took its time and before its first run: the
    split's newer cells would hide the repair's, so the edit fails and changes neither
    object, and the same edit asked again is written.
    """
    cg, sv = _over_a_gap(gen_graph, wide="end")
    former = int(cg.get_root(sv["a"]))
    _kept_partner(cg, sv["a"], sv["c"])
    other = copy.copy(cg)
    _once_the_edit_began(monkeypatch, lambda: _split(other, sv["d"], sv["d1"]))
    with pytest.raises(LockingError, match="after this edit began"):
        _split(cg, sv["b"], sv["b1"])
    assert "retry" not in _runs(applied)
    beside = int(cg.get_root(sv["c"]))
    assert cg.get_root(sv["b"]) == cg.get_root(sv["b1"]) == former
    assert beside == cg.get_root(sv["d"]) != cg.get_root(sv["d1"])
    _assert_one_parent_each(cg, sv.values())
    del applied[:]
    _split(cg, sv["b"], sv["b1"])
    assert _runs(applied) == ["strict", "retry"]
    assert applied[1]["repair"].beside == [beside]
    assert cg.get_root(sv["b"]) != cg.get_root(sv["b1"])
    assert cg.get_root(sv["c"]) == cg.get_root(sv["d"]) != beside
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_node_of_a_tree_an_edit_still_writes_is_taken_by_no_repair(
    gen_graph, applied, monkeypatch
):
    """
    This edit's root lists a node of an object another edit is writing, whose own parent is
    a new root with no row yet: a repair would take it for a dead tree's and keep it, and
    two objects would hold it. The edit fails, and passes once the other's last row is in.
    """
    cg, sv = _over_a_gap(gen_graph, wide="end")
    former, listed = int(cg.get_root(sv["a"])), above(cg, sv["c"])
    children = np.append(cg.get_children(former), listed)
    write_cell(cg, former, _CHILD, children.astype(np.uint64))
    other, refused = copy.copy(cg), []

    def split():
        with pytest.raises(LockingError, match="not finished writing") as failed:
            _split(other, sv["b"], sv["b1"])
        refused.append(str(failed.value))

    while_written(monkeypatch, cg.client, split)
    made = _split(cg, sv["d"], sv["d1"])
    assert cg.get_parent(listed) in made.new_root_ids
    assert len(refused) == 1 and str(cg.get_parent(listed)) in refused[0]
    assert cg.get_root(sv["b"]) == cg.get_root(sv["b1"]) == former
    del applied[:]
    _split(cg, sv["b"], sv["b1"])
    assert _runs(applied) == ["strict", "retry"]
    assert cg.get_parent(listed) in made.new_root_ids or cg.get_root(sv["c"]) != former
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_level_2_node_changed_since_the_edit_began_fails_the_edit(
    gen_graph, applied, monkeypatch
):
    """
    A supervoxel split whose edit then failed changes a level 2 node's children and leaves
    its root as old as it was: a repair that would replace that node fails the edit.
    """
    cg, sv = _two_objects(gen_graph)
    node, former = cg.get_parent(sv["s"]), int(cg.get_root(sv["r"]))
    write_cell(cg, node, _PARENT, above(cg, sv["w"]))
    children = cg.get_children(node)
    _once_the_edit_began(monkeypatch, lambda: write_cell(cg, node, _CHILD, children))
    with pytest.raises(LockingError, match="after this edit began"):
        _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict"]
    assert cg.get_root(sv["r"]) == cg.get_root(sv["r1"]) == former


@pytest.mark.timeout(180)
def test_a_repair_judges_what_storage_holds_once_it_holds_every_tree(
    gen_graph, applied, monkeypatch
):
    """
    A repair built on a row the first run read, or a judging made before the object beside
    was locked: either can be half of another edit's write.
    """
    cg, sv = _over_a_gap(gen_graph)
    own, other = int(cg.get_root(sv["a"])), int(cg.get_root(sv["c"]))
    holder, *_ = _kept_partner(cg, sv["a"], sv["c"])
    reads, judged = StorageReads(monkeypatch, cg.client), []

    def judging(graph, roots, parent_ts, met):
        judged.append(met.asked)
        reads.phase = len(judged)

    spy(monkeypatch, operation, "judge_involved", judging)
    del applied[:]
    _split(cg, sv["b"], sv["b1"])
    assert len(judged) == 2 and applied[1]["repair"].beside == [other]
    # What the first was told of stale nodes is asked again too.
    assert judged[0] is not judged[1]
    assert {own, holder} <= reads.asked[1]
    path = set(applied[1]["repair"].scope.path.tolist())
    assert {own, other} <= path <= reads.asked[2]


@pytest.mark.timeout(180)
def test_a_path_node_with_no_children_cell_stops_no_repair(
    gen_graph, applied, monkeypatch
):
    """An id no row holds has no time, so it is not one changed after the edit began."""
    cg, sv = _two_objects(gen_graph)
    _false_name(cg, sv["s"], sv["u"], sv["u1"])
    lost = cg.id_client.create_node_id(cg.get_chunk_id(cg.get_parent(sv["s"])))
    path = judging.Scope.path.fget
    with_lost = property(lambda scope: np.append(path(scope), lost))
    monkeypatch.setattr(judging.Scope, "path", with_lost)
    del applied[:]
    _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict", "retry"]
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_supervoxel_a_split_replaced_is_under_no_node_a_repair_makes(
    gen_graph, applied, monkeypatch
):
    """
    A supervoxel an earlier split replaced keeps its parent cell, and the edge files its
    pairs: a repair that remakes that parent leaves it out, as the split did.
    """
    cg, sv = _two_objects(gen_graph)
    over_s, _ = _false_name(cg, sv["s"], sv["u"], sv["u1"])
    replaced = np.uint64(sv["s"] + 40)
    write_cell(cg, replaced, _PARENT, over_s)
    write_cell(cg, replaced, attributes.Hierarchy.NewIdentity, np.array([sv["s"]]))
    one, other = np.array([sv["s"]]), np.array([replaced])
    cg.mock_edges += Edges(one.astype(np.uint64), other)
    monkeypatch.setattr(type(cg.meta), "ocdbt_seg", True)
    del applied[:]
    _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict", "retry"]
    remade = cg.get_parent(sv["s"])
    assert remade != over_s and cg.get_children(remade).tolist() == [sv["s"]]


def _dies(monkeypatch, cg, edit, landed) -> int:
    """Run `edit` as in a process that dies between its two writes, or in the second once
    the rows of `landed` are in; its operation's ID."""

    def die():
        raise RuntimeError("the process is gone")

    while_written(monkeypatch, cg.client, die, landed=landed)
    with pytest.raises(RuntimeError, match="gone"):
        edit()
    return int(cg.id_client.get_max_operation_id())


@pytest.mark.timeout(180)
@pytest.mark.parametrize("replaced", [False, True])
def test_the_next_edit_finishes_a_repaired_one_whose_write_died(
    gen_graph, applied, monkeypatch, replaced
):
    """
    The write that died leaves the edit's object and the one it repaired beside it locked
    for good, with new nodes over their supervoxels and no root there: no edit goes on.
    Once its process counts as dead, the next edit on the one beside repairs again under
    those locks, writes the dead edit and opens both, also where the two old roots already
    say an edit `replaced` them; then it goes on itself.
    """
    cg, sv = _over_a_gap(gen_graph)
    own, other = int(cg.get_root(sv["a"])), int(cg.get_root(sv["c"]))
    # The edit is finished as of just before it, so on damage older than it alone.
    _kept_partner(cg, sv["a"], sv["c"], fake_timestamp() + timedelta(days=1))
    landed = [own, other] if replaced else []
    died = _dies(monkeypatch, cg, lambda: _split(cg, sv["b"], sv["b1"]), landed)
    assert cg.is_latest_roots(np.array([own, other])).any() != replaced
    monkeypatch.setattr(waiting_edits.waiting, "WAIT_S", 0)
    for one, two in (("a", "b"), ("c", "c1")):
        with pytest.raises(LockingError):
            _split(cg, sv[one], sv[two])
    for root in (own, other):
        assert not cg.client.lock_root(np.uint64(root), _ANOTHER_EDIT)
    del applied[:]
    sent = []
    cg.publish_finished = lambda user_id, result: sent.append(result)
    monkeypatch.setattr(unfinished, "DEAD_AFTER", timedelta(0))
    _split(cg, sv["c"], sv["c1"])
    assert _runs(applied) == ["strict", "retry", "strict"]
    assert applied[1]["repair"].beside == [other]
    assert cg.get_root(sv["a"]) == cg.get_root(sv["b"]) != cg.get_root(sv["b1"])
    assert cg.get_root(sv["c"]) != cg.get_root(sv["c1"])
    assert [made.operation_id for made in sent] == [died]
    assert cg.get_root(sv["b1"]) in sent[0].new_root_ids
    _assert_one_parent_each(cg, sv.values())
    log, _ = cg.client.read_log_entry(died)
    assert log[attributes.OperationLogs.Status] == _STATUS.SUCCESS.value
    column = attributes.Concurrency.IndefiniteLock
    assert not cg.client.read_nodes(node_ids=[own, other], properties=column)


@pytest.mark.timeout(180)
@pytest.mark.parametrize("closed", ["neither", "its own", "one by another's write"])
def test_a_replay_repairs_no_tree_its_write_did_not_leave_locked(
    gen_graph, applied, closed
):
    """A replay takes no lock, so another edit may be on such a tree: the damage it meets
    fails it, and both objects stay as they were."""
    cg, sv = _over_a_gap(gen_graph)
    holder, *_ = _kept_partner(cg, sv["a"], sv["c"])
    own, other = int(cg.get_root(sv["a"])), int(cg.get_root(sv["c"]))
    replayed = cg.id_client.create_operation_id()
    if closed != "neither":
        assert cg.client.lock_root_indefinitely(np.uint64(own), replayed)
    if closed == "one by another's write":
        assert cg.client.lock_root_indefinitely(np.uint64(other), _ANOTHER_EDIT)
    edit = operation.SplitOperation(
        cg, user_id="user", removed_edges=[[sv["b"], sv["b1"]]]
    )
    edit.privileged_mode = True
    del applied[:]
    refused = own if closed == "neither" else other
    with pytest.raises(LockingError, match=str(refused)):
        edit.execute(operation_id=replayed)
    assert _runs(applied) == ["strict"]
    assert cg.get_root(sv["b1"]) == cg.get_root(sv["b"]) == own
    assert cg.get_root(sv["c"]) == other and cg.get_parent(holder) == own


@pytest.mark.timeout(180)
def test_a_child_two_live_parents_list_under_no_live_stored_parent_fails_the_edit(
    gen_graph, applied
):
    """
    A level 2 node two live nodes list while its own parent cell names a node of a root an
    earlier edit replaced: no stored fact says which holds it, so nothing is written.
    """
    cg, sv = _two_objects(gen_graph)
    dead, node = above(cg, sv["w"]), cg.get_parent(sv["s"])
    _split(cg, sv["w"], sv["v"])
    lister = above(cg, sv["t"])
    write_cell(cg, lister, _CHILD, np.append(cg.get_children(lister), node))
    write_cell(cg, node, _PARENT, dead)
    former = int(cg.get_root(sv["r"]))
    del applied[:]
    with pytest.raises(RuntimeError, match="no stored fact picks which live parent"):
        _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict", "retry"]
    assert cg.get_root(sv["r"]) == cg.get_root(sv["r1"]) == former


@pytest.mark.timeout(180)
def test_a_repair_that_would_leave_a_root_no_child_is_refused(gen_graph):
    """
    A root whose one level 2 node an edit replaced, its supervoxel held by another live
    tree since: nothing stored says the root's object ends.
    """
    cg, sv = _over_a_gap(gen_graph)
    _split(cg, sv["c"], sv["c1"])
    root, stale = cg.get_root(sv["c1"]), cg.get_parent(sv["c1"])
    over = cg.get_parent(sv["b"])
    listed = np.append(cg.get_children(over), sv["c1"]).astype(np.uint64)
    write_cell(cg, over, _CHILD, listed)
    write_cell(cg, sv["c1"], _PARENT, over)
    first = DamagedHierarchy("met", [Finding(Damage.STALE_NODE, 2, [stale])])
    first.level2 = np.array([stale], dtype=np.uint64)
    roots = np.array([root], dtype=np.uint64)
    scope = judging.judge_involved(cg, roots, None, judging.Met(cg, first, None))
    with pytest.raises(DamagedHierarchy, match="no child"):
        rebuild._damaged(cg, scope, None)


@pytest.mark.timeout(60)
def test_a_supervoxel_two_remade_nodes_list_goes_to_its_stored_parent(gen_graph):
    """And to the first that lists it when its parent is neither."""
    cg, sv = _two_objects(gen_graph)
    one, other = cg.get_parent(sv["u"]), cg.get_parent(sv["r"])
    listed = np.append(cg.get_children(one), sv["r"]).astype(np.uint64)
    write_cell(cg, one, _CHILD, listed)
    none = np.zeros((0, 2), dtype=np.uint64)
    pair = np.array([one, other], dtype=np.uint64)

    def holder() -> int:
        svs, holders = rebuild._listing(cg, pair, none, None)
        assert np.unique(svs).size == svs.size
        return int(holders[svs == sv["r"]][0])

    assert holder() == other
    write_cell(cg, sv["r"], _PARENT, cg.get_parent(sv["m"]))
    assert holder() == one


@pytest.mark.timeout(60)
def test_chunks_with_no_edge_file_give_no_pair(gen_graph, tmp_path, monkeypatch):
    cg, sv = _two_objects(gen_graph)
    cg.mock_edges = None
    sources = cg.meta.data_source._replace(EDGES=f"file://{tmp_path}")
    monkeypatch.setattr(cg.meta, "_data_source", sources)
    node = cg.get_parent(sv["r"])
    found = rebuild._touching_pairs(
        cg, np.array([node], dtype=np.uint64), cg.get_children(node), None
    )
    assert found.shape == (0, 2) and found.dtype == np.uint64
