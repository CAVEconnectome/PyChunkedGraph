"""
An edit's first run runs with repair on, and its outcome is the verdict: the edit runs
once more, the retry, only when that run repaired all the damage it met and the gate
passed the repaired tree; any other damage fails the edit after one run.

Each test writes one kind of damage into a small graph, as a table holds it, and runs a
user's split over it: nothing below `ChunkedGraph.remove_edges` is called directly.
"""

from collections.abc import Iterable
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from cachetools import LRUCache

from ..helpers import SV, above, build_graph, edges, partners, spy, write_cell
from ...graph import attributes, get_valid_timestamp, operation
from ...graph.edits import cutting, err_dump
from ...graph import serializers
from ...graph.edges import Edges, stale
from ...graph.edges.utils import active_pairs
from ...graph.exceptions import ListedTwice, LockingError
from ...graph.edits.repair import check, proof, rebuild
from ...graph.edits.repair.exceptions import DamagedHierarchy
from ...graph.edits.repair.records import Damage, Finding, Repair
from ...graph.edits.repair import state

_PARENT = attributes.Hierarchy.Parent
_CROSS_EDGES = attributes.Connectivity.CrossChunkEdge
_INTEGRITY = attributes.Hierarchy.Integrity
_STATES = attributes.Hierarchy.IntegrityStates
_LOGS = attributes.OperationLogs
# Cells an edit that fails still leaves: the ids it drew, the locks it took and the
# flag on the roots it found damaged.
_NOT_HIERARCHY = {
    (column.family_id, column.key)
    for column in (
        attributes.Concurrency.Counter,
        attributes.Concurrency.Lock,
        attributes.Concurrency.IndefiniteLock,
        _INTEGRITY,
    )
}


def _two_objects(gen_graph):
    """
    Two objects over three level 2 chunks in a row along x, in a four layer graph:

        x=1      x=2         x=3
        q ┅┅┅┅┅┅ r━r1 ────── s
        ┗┅┅┅┅┅┅┅ u━u1 ────── t
                 m━m1 ───────┘
                 w ───────── v

    `q`-`r` and `q`-`u` cross at layer 3, every edge between x=2 and x=3 at layer 2.
    One layer 3 node holds `r`, `r1` and `s`, another `u`, `u1`, `t`, `m` and `m1`, and
    `w` with `v` is the other object.
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels={
            "q": SV(x=1),
            "r": SV(x=2),
            "r1": SV(x=2, seg=1),
            "u": SV(x=2, seg=2),
            "u1": SV(x=2, seg=3),
            "m": SV(x=2, seg=4),
            "m1": SV(x=2, seg=5),
            "w": SV(x=2, seg=6),
            "s": SV(x=3),
            "t": SV(x=3, seg=1),
            "v": SV(x=3, seg=2),
        },
        edges=[
            ("r", "r1", 0.5),
            ("u", "u1", 0.5),
            ("m", "m1", 0.5),
            ("r", "s", 0.5),
            ("u", "t", 0.5),
            ("m", "t", 0.5),
            ("w", "v", 0.5),
            ("q", "r", 0.5),
            ("q", "u", 0.5),
        ],
    )
    over = {name: above(cg, node) for name, node in sv.items()}
    assert over["r"] == over["r1"] == over["s"] != over["u"]
    assert over["u"] == over["u1"] == over["t"] == over["m"] == over["m1"]
    assert over["w"] == over["v"] and cg.get_chunk_layer(over["v"]) == 3
    assert cg.get_chunk_layer(over["s"]) == cg.get_chunk_layer(over["t"]) == 3
    assert cg.get_root(sv["q"]) == cg.get_root(sv["s"]) == cg.get_root(sv["m"])
    assert cg.get_root(sv["q"]) != cg.get_root(sv["w"])
    return cg, sv


def _over_a_gap(gen_graph, joined: str = "", wide: str = "", twice: bool = False):
    """
    Two objects over chunks in a row along x, in a four layer graph:

        x=0      x=1            x=2         x=3
        a0 ───── a ┅┅┅┅┅┅┅┅┅┅┅ b━b1
              d1━d ┅┅┅┅┅┅┅┅┅┅┅ c━c1 ────── c2

    `a`-`b` and `d`-`c` cross at layer 3, and no edge of the graph joins `a` to `c`.
    `a0` is there when `wide` is "node" and `c2` when it is "name", so the layer 3 node
    over `a`, or the one over `c`, holds two level 2 nodes; `d1` when it is "end", so
    `d` can be split from it with the node over `c` kept. `joined` joins `a` to `c`:
    "file" by an edge of the graph, "fake" by a merge across the gap; `twice` joins `a`
    to `b1` too.
    """
    supervoxels = {
        "a": SV(x=1),
        "d": SV(x=1, seg=1),
        "b": SV(x=2),
        "b1": SV(x=2, seg=1),
        "c": SV(x=2, seg=2),
        "c1": SV(x=2, seg=3),
    }
    edges = [("a", "b", 0.5), ("b", "b1", 0.5), ("d", "c", 0.5), ("c", "c1", 0.5)]
    if wide == "node":
        supervoxels["a0"] = SV(x=0)
        edges.append(("a0", "a", 0.5))
    if wide == "name":
        supervoxels["c2"] = SV(x=3)
        edges.append(("c", "c2", 0.5))
    if wide == "end":
        supervoxels["d1"] = SV(x=1, seg=2)
        edges.append(("d", "d1", 0.5))
    if joined == "file":
        edges.append(("a", "c", 0.5))
    if twice:
        edges.append(("a", "b1", 0.5))
    cg, sv = build_graph(gen_graph, n_layers=4, supervoxels=supervoxels, edges=edges)
    if joined == "fake":
        cg.add_edges("user", [sv["a"], sv["c"]], affinities=[0.3])
    assert (cg.get_root(sv["a"]) == cg.get_root(sv["c"])) == bool(joined)
    layers = cg.get_chunk_layers(np.array([above(cg, sv[at]) for at in "abcd"]))
    assert layers.tolist() == [3, 3, 3, 3]
    return cg, sv


def _named(cg, node: int, layer: int, name: int, time_stamp=None) -> None:
    """Damage `node`'s cell at `layer` to add `name` as a partner beside those held."""
    held = cg.get_cross_chunk_edges([node])[node].get(layer, edges())
    named = np.concatenate([held, edges([node, name])])
    write_cell(cg, node, _CROSS_EDGES[layer], named, time_stamp)


def _split(cg, one: int, other: int):
    """Cut the edge between two supervoxels, as a user's split does."""
    return cg.remove_edges("user", source_ids=one, sink_ids=other, mincut=False)


def _false_name(cg, s: int, u: int, u1: int) -> tuple[int, int]:
    """
    Damage `s`'s level 2 node to hold as a partner, at layer 2, the level 2 node a split
    of `u` from `u1` replaces: no supervoxel pair of `s` lies under it. Returns the node
    and the partner.
    """
    node, gone = cg.get_parent(s), cg.get_parent(u)
    _split(cg, u, u1)
    _named(cg, node, 2, gone)
    return node, gone


def _assert_one_parent_each(cg, supervoxels) -> None:
    """
    Every node over `supervoxels` is in the child list of one node, the one its parent
    pointer points to, and the trees of their roots hold every one of the supervoxels.
    """
    supervoxels = np.array(list(supervoxels), dtype=np.uint64)
    frontier = np.unique(cg.get_roots(supervoxels))
    listed: dict[int, int] = {}
    while frontier.size:
        below = [np.array([], dtype=np.uint64)]
        for parent, children in cg.get_children(frontier).items():
            twice = set(children.tolist()) & set(listed)
            assert not twice, f"{twice} are listed by {parent} and by another node"
            listed.update(dict.fromkeys(children.tolist(), int(parent)))
            assert (cg.get_parents(children) == parent).all(), (parent, children)
            below.append(children[cg.get_chunk_layers(children) > 1])
        frontier = np.concatenate(below)
    assert set(supervoxels.tolist()) <= set(listed)


def _claimed_twice(cg, t: int, r: int, every: Iterable[int]) -> tuple[int, int]:
    """
    Damage `t`'s level 2 node into two parents' child lists: its own, the one its parent
    pointer points to, and the one over `r`; `every` holds every supervoxel of the graph.
    Returns that node and the parent keeping it.
    """
    kept, keeper = cg.get_parent(t), above(cg, t)
    listing_parent = above(cg, r)
    listed = np.append(cg.get_children(listing_parent), kept)
    write_cell(cg, listing_parent, attributes.Hierarchy.Child, listed)
    with pytest.raises(AssertionError):
        _assert_one_parent_each(cg, every)
    return kept, keeper


def _stored_cells(
    cg,
) -> dict[bytes, dict[tuple[str, bytes], list[tuple[bytes, object]]]]:
    """Every stored cell by row and column, as value and time stamp, the ids an edit
    draws and the locks it takes left out."""
    read = cg.client.read_all_rows()
    read.consume_all()
    stored = {}
    for key, row in read.rows.items():
        cells = {
            (family, column): [(cell.value, cell.timestamp) for cell in held]
            for family, columns in row.cells.items()
            for column, held in columns.items()
            if (family, column) not in _NOT_HIERARCHY
        }
        if cells:
            stored[key] = cells
    return stored


def _listed_twice(cg, q: int, r: int) -> int:
    """
    Damage the layer 3 node over `q` to list its first child twice. No rebuild reads
    that list, so only the walk of a new root over the node meets it. Returns the node.
    """
    listing_parent = above(cg, q)
    assert cg.get_chunk_layer(listing_parent) == 3 and listing_parent != above(cg, r)
    children = cg.get_children(listing_parent)
    write_cell(
        cg,
        listing_parent,
        attributes.Hierarchy.Child,
        np.append(children, children[:1]),
    )
    return listing_parent


def _flags(cg, roots) -> dict[int, int]:
    """The integrity state each of `roots` holds, a root with no flag cell left out."""
    rows = cg.client.read_nodes(
        node_ids=np.array(roots, dtype=np.uint64), properties=[_INTEGRITY]
    )
    return {int(root): int(cells[_INTEGRITY][0].value) for root, cells in rows.items()}


def _failure_text(cg, operation_id: int) -> str:
    """The exception text of an operation's log row, which reads as failed."""
    log, _ = cg.client.read_log_entry(operation_id)
    assert log[_LOGS.Status] == _LOGS.StatusCodes.EXCEPTION.value
    return log[_LOGS.OperationException]


def _assert_failed_first_run(
    cg, applied: list[dict[str, object]], former: int, found: Finding
) -> None:
    """
    The edit ran once, strict, failed on `found` and was not retried: its log row states
    it as what the first run met and as what failed, with no repair run, and `former`,
    the root it would have replaced, reads invalid.
    """
    assert _runs(applied) == ["strict"]
    told = _failure_text(cg, applied[0]["operation_id"]).split("\n")
    assert told[0] == f"damaged hierarchy, {state._stated([found])}"
    assert told[1] == "repair not run"
    assert told[2].startswith("failed on DamagedHierarchy: ")
    assert told[3] == state._stated([found])
    assert _flags(cg, [former]) == {former: _STATES.INVALID.value}


class _Died(BaseException):
    """What ends a process in the middle of an edit: no handler of the edit takes it."""


def _runs(applied: list[dict[str, object]]) -> list[str]:
    """For each `_apply` that ran: "strict", "first" with repair on, or "retry"."""
    return [
        (
            "strict"
            if run.get("repair") is None
            else "retry" if run["repair"].retry else "first"
        )
        for run in applied
    ]


def _retried(run) -> bool:
    """Whether `run`, a run's repair keyword, is the retry's."""
    return run is not None and run.retry


@pytest.fixture
def applied(monkeypatch) -> list[dict[str, object]]:
    """The keywords of each `_apply` of a split, in the order they ran; each runs."""
    calls = []
    spy(
        monkeypatch,
        operation.SplitOperation,
        "_apply",
        lambda self, **given: calls.append(given),
    )
    return calls


@pytest.fixture(autouse=True)
def dumps(monkeypatch) -> list[dict[str, object]]:
    """The payload of each error dump an edit made, none of them written anywhere."""
    made = []
    monkeypatch.setattr(
        err_dump, "dump_err_artifact", lambda cg, op_id, payload: made.append(payload)
    )
    return made


@pytest.mark.timeout(120)
def test_an_edit_that_meets_no_damage_runs_once(gen_graph, applied, dumps):
    """
    A consistent hierarchy costs an edit nothing: one `_apply`, strict, and no dump.
    """
    cg, sv = _two_objects(gen_graph)
    _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict"]
    assert set(applied[0]) == {"operation_id", "timestamp"}
    assert not dumps
    assert cg.get_root(sv["r1"]) != cg.get_root(sv["r"]) == cg.get_root(sv["t"])
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(120)
def test_a_kept_sibling_fails_the_first_run(gen_graph, applied, dumps, first_run_only):
    """
    A node in the child list of one of the split's old IDs while its own parent pointer
    points to another: the strict first run of an edit that cannot run again fails on
    it, and nothing is regrouped.
    """
    cg, sv = _two_objects(gen_graph)
    former = int(cg.get_root(sv["r"]))
    kept, keeper = _claimed_twice(cg, sv["t"], sv["r"], sv.values())
    with pytest.raises(RuntimeError, match="are children of an old ID"):
        _split(cg, sv["r"], sv["r1"])
    assert [dump["exception_class"] for dump in dumps] == ["DamagedHierarchy"]
    assert cg.get_parent(kept) == keeper and cg.get_root(sv["r1"]) == former
    _assert_failed_first_run(
        cg, applied, former, Finding(Damage.KEPT_SIBLING, 2, [kept])
    )


def _kept_partner(cg, a: int, c: int, time_stamp=None) -> tuple[int, int, int]:
    """
    Damage the layer 3 node over `a`, which a split of `b` from `b1` groups, to hold at
    layer 3 the live layer 3 node over `c`, which the other object's root keeps. Returns
    the holding node, that partner and its keeper.
    """
    holder, partner = above(cg, a), above(cg, c)
    _named(cg, holder, 3, partner, time_stamp)
    return int(holder), int(partner), int(cg.get_parent(partner))


@pytest.mark.timeout(180)
@pytest.mark.parametrize("joined", ["file", "fake"])
def test_a_kept_partner_a_supervoxel_edge_joins_fails_the_first_run(
    gen_graph, applied, dumps, joined, first_run_only
):
    """
    A kept partner across an edge that was cut, an edge of the graph's files or one a
    merge stored: the strict first run of an edit that cannot run again fails on it,
    and nothing is written.
    """
    cg, sv = _over_a_gap(gen_graph, joined=joined)
    _split(cg, sv["a"], sv["c"])
    former = int(cg.get_root(sv["a"]))
    holder, partner, keeper = _kept_partner(cg, sv["a"], sv["c"])
    del dumps[:], applied[:]
    with pytest.raises(RuntimeError, match="share a cross edge"):
        _split(cg, sv["b"], sv["b1"])
    assert [dump["exception_class"] for dump in dumps] == ["DamagedHierarchy"]
    assert cg.get_parent(partner) == keeper and cg.get_root(sv["b1"]) == former
    assert partner in partners(cg, holder, 3)
    _assert_failed_first_run(
        cg, applied, former, Finding(Damage.KEPT_PARTNER, 3, [partner])
    )


def _asked(monkeypatch) -> list[list[int]]:
    """The nodes of each call to the reader of supervoxel edges, in the order asked."""
    asked, read = [], proof._edge_pairs

    def spied(graph, nodes, parent_ts):
        asked.append(nodes.tolist())
        return read(graph, nodes, parent_ts)

    monkeypatch.setattr(proof, "_edge_pairs", spied)
    return asked


@pytest.mark.timeout(180)
def test_an_undamaged_split_whose_cut_pair_shares_a_root_passes(
    gen_graph, applied, dumps
):
    """
    The split of a pair `a` still joins, with no damage: its strict first run passes
    with one new root, no error and no flag.
    """
    cg, sv = _over_a_gap(gen_graph, twice=True)
    former = int(cg.get_root(sv["a"]))
    del applied[:], dumps[:]
    _split(cg, sv["b"], sv["b1"])
    root = int(cg.get_root(sv["b"]))
    assert _runs(applied) == ["strict"] and not dumps
    assert root == cg.get_root(sv["b1"]) == cg.get_root(sv["a"]) != former
    assert not _flags(cg, [former, root])


@pytest.mark.timeout(120)
def test_a_node_another_object_keeps_fails_the_first_run(
    gen_graph, applied, first_run_only
):
    """
    The keeping parent is under the other object's root: the strict first run of an
    edit that cannot run again fails on the node.
    """
    cg, sv = _two_objects(gen_graph)
    former = int(cg.get_root(sv["m"]))
    kept, other = cg.get_parent(sv["u"]), above(cg, sv["w"])
    write_cell(cg, kept, _PARENT, other)
    refused = (
        rf"inconsistent hierarchy at layer 2: \[{kept}\] are children of an old ID"
    )
    with pytest.raises(RuntimeError, match=refused):
        _split(cg, sv["m"], sv["m1"])
    assert cg.get_parent(kept) == other
    assert cg.get_root(sv["m1"]) == cg.get_root(sv["m"])
    _assert_failed_first_run(
        cg, applied, former, Finding(Damage.KEPT_SIBLING, 2, [kept])
    )


@pytest.mark.timeout(120)
def test_a_first_run_that_fails_is_the_last(gen_graph, applied, dumps, first_run_only):
    """A first run that fails on damage ends an edit that cannot run again: one run, and
    of all it stated only its log row is stored."""
    cg, sv = _two_objects(gen_graph)
    write_cell(cg, cg.get_parent(sv["u"]), _PARENT, above(cg, sv["w"]))
    before = _stored_cells(cg)
    with pytest.raises(RuntimeError, match="inconsistent hierarchy"):
        _split(cg, sv["m"], sv["m1"])
    assert _runs(applied) == ["strict"] and len(dumps) == 1
    after = _stored_cells(cg)
    log_row = serializers.serialize_uint64(applied[0]["operation_id"])
    assert set(after) - set(before) == {log_row}
    assert {key: after[key] for key in before} == before


@pytest.mark.timeout(120)
def test_a_lost_lock_stops_the_retry(gen_graph, applied, dumps, monkeypatch):
    """A root lock that cannot be renewed once the strict first run met damage fails the
    edit with the locking error, before any retry."""
    cg, sv = _two_objects(gen_graph)
    node, gone = _false_name(cg, sv["s"], sv["u"], sv["u1"])
    monkeypatch.setattr(cg.client, "renew_locks", lambda roots, operation_id: False)
    del applied[:], dumps[:]
    with pytest.raises(LockingError, match="renew"):
        _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict"] and len(dumps) == 1
    assert int(gone) in partners(cg, node, 2)


@pytest.mark.timeout(120)
def test_an_edit_that_cannot_run_again_is_never_given_a_lock_renewal(
    gen_graph, applied, monkeypatch, first_run_only
):
    """Damage an edit that cannot run again meets ends it before the locks are renewed."""
    cg, sv = _two_objects(gen_graph)
    _claimed_twice(cg, sv["t"], sv["r"], sv.values())
    renewals = []
    monkeypatch.setattr(
        cg.client, "renew_locks", lambda roots, operation_id: renewals.append(roots)
    )
    with pytest.raises(RuntimeError, match="are children of an old ID"):
        _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict"] and not renewals


@pytest.mark.timeout(180)
def test_a_failed_rebuild_and_a_failed_check_take_one_path(
    gen_graph, monkeypatch, first_run_only
):
    """
    Damage the parents' rebuild meets and damage only the walk of the new roots meets
    reach the same handler from the strict first run, each as a finding saying what was
    met.
    """
    met = []
    rerun = operation.GraphEditOperation._rerun

    def spied(self, lock, timestamp, found, repair):
        assert repair is None
        met.extend(found.findings)
        return rerun(self, lock, timestamp, found, repair)

    monkeypatch.setattr(operation.GraphEditOperation, "_rerun", spied)
    cg, sv = _two_objects(gen_graph)
    _listed_twice(cg, sv["q"], sv["r"])
    with pytest.raises(RuntimeError, match="inconsistent: LISTED_TWICE"):
        _split(cg, sv["m"], sv["m1"])
    kept, _ = _claimed_twice(cg, sv["t"], sv["r"], sv.values())
    with pytest.raises(RuntimeError, match="are children of an old ID"):
        _split(cg, sv["r"], sv["r1"])
    assert met == [
        Finding(Damage.LISTED_TWICE, 2, [cg.get_parent(sv["q"])]),
        Finding(Damage.KEPT_SIBLING, 2, [kept]),
    ]


@pytest.mark.timeout(120)
def test_a_clean_edit_flags_no_root_and_writes_no_more(gen_graph, applied, monkeypatch):
    """
    An edit that meets no damage runs `_apply` once, strict, makes its three writes,
    the log row as created, its rows and the log row as done, and leaves no root
    flagged.
    """
    cg, sv = _two_objects(gen_graph)
    former = cg.get_root(sv["r"])
    writes, write = [], cg.client._write_rows

    def counted(rows, **named):
        writes.append(len(rows))
        return write(rows, **named)

    monkeypatch.setattr(cg.client, "_write_rows", counted)
    _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict"] and len(writes) == 3
    assert not _flags(cg, [former, cg.get_root(sv["r"]), cg.get_root(sv["r1"])])
    assert all(state.roots_in_state(cg, held).size == 0 for held in _STATES)


@pytest.mark.timeout(120)
def test_a_repaired_edit_leaves_the_root_it_replaced_repaired(gen_graph, applied):
    """The root a retried edit replaced reads repaired; its new roots hold no flag."""
    cg, sv = _two_objects(gen_graph)
    _false_name(cg, sv["s"], sv["u"], sv["u1"])
    former = int(cg.get_root(sv["r"]))
    del applied[:]
    _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict", "retry"]
    assert _flags(cg, [former]) == {former: _STATES.REPAIRED.value}
    assert not _flags(cg, [cg.get_root(sv["r"]), cg.get_root(sv["r1"])])
    assert state.roots_in_state(cg, _STATES.REPAIRED).tolist() == [former]


@pytest.mark.timeout(120)
def test_a_clean_edit_s_log_row_holds_no_text(gen_graph, applied):
    """An edit that met no damage leaves its log row's exception column empty."""
    cg, sv = _two_objects(gen_graph)
    del applied[:]
    _split(cg, sv["r"], sv["r1"])
    log, _ = cg.client.read_log_entry(applied[0]["operation_id"])
    assert log[_LOGS.Status] == _LOGS.StatusCodes.SUCCESS.value
    assert log[_LOGS.OperationException] == ""


def test_a_stitch_edit_never_runs_twice():
    """A stitch mode edit that met damage is not run again: no check follows its run."""
    stitching = SimpleNamespace(stitch_mode=True, seg_bboxes=None)
    plain = SimpleNamespace(stitch_mode=False, seg_bboxes=None)
    repeatable = operation.GraphEditOperation._repeatable
    assert not repeatable(stitching)
    assert repeatable(plain)


@pytest.mark.timeout(120)
def test_an_edit_that_cannot_run_again_leaves_the_root_invalid(
    gen_graph, applied, monkeypatch
):
    """
    An edit no retry can repeat runs strict, as before, and fails as that run did, its
    root left invalid and its log row holding what that run found.
    """
    cg, sv = _two_objects(gen_graph)
    former = int(cg.get_root(sv["r"]))
    kept, _ = _claimed_twice(cg, sv["t"], sv["r"], sv.values())
    monkeypatch.setattr(operation.SplitOperation, "_repeatable", lambda self: False)
    with pytest.raises(RuntimeError, match="are children of an old ID"):
        _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict"] and "repair" not in applied[0]
    assert _flags(cg, [former]) == {former: _STATES.INVALID.value}
    told = _failure_text(cg, applied[0]["operation_id"]).split("\n")
    assert told[1] == "repair not run" and told[2].startswith("failed on Damaged")
    assert told[0] == (
        f"damaged hierarchy, layer 2: [{kept}] (1 in all) {Damage.KEPT_SIBLING.value}"
    )


@pytest.mark.timeout(120)
def test_the_root_reads_invalid_when_the_retry_starts(gen_graph, monkeypatch):
    """The mark of a clean verdict is stored before the retry is entered."""
    cg, sv = _two_objects(gen_graph)
    _false_name(cg, sv["s"], sv["u"], sv["u1"])
    former = int(cg.get_root(sv["r"]))
    seen, apply = [], operation.SplitOperation._apply

    def spied(self, *, repair=None, **given):
        if _retried(repair):
            seen.append(_flags(cg, [former]))
        return apply(self, repair=repair, **given)

    monkeypatch.setattr(operation.SplitOperation, "_apply", spied)
    _split(cg, sv["r"], sv["r1"])
    assert seen == [{former: _STATES.INVALID.value}]


@pytest.mark.timeout(120)
def test_a_process_that_dies_in_the_retry_leaves_the_root_invalid(
    gen_graph, applied, monkeypatch
):
    """
    A retry ended by what no handler takes writes nothing more: the root stays invalid
    and the log row as it was created, with no text.
    """
    cg, sv = _two_objects(gen_graph)
    _false_name(cg, sv["s"], sv["u"], sv["u1"])
    former = int(cg.get_root(sv["r"]))
    apply = operation.SplitOperation._apply
    del applied[:]

    def dying(self, *, repair=None, **given):
        if _retried(repair):
            raise _Died()
        return apply(self, repair=repair, **given)

    monkeypatch.setattr(operation.SplitOperation, "_apply", dying)
    with pytest.raises(_Died):
        _split(cg, sv["r"], sv["r1"])
    assert _flags(cg, [former]) == {former: _STATES.INVALID.value}
    log, _ = cg.client.read_log_entry(applied[0]["operation_id"])
    assert log[_LOGS.Status] == _LOGS.StatusCodes.CREATED.value
    assert log[_LOGS.OperationException] == ""


@pytest.mark.timeout(120)
def test_roots_in_state_returns_exactly_the_roots_in_a_state(gen_graph):
    """
    Three roots in three states: the read of a state returns its root alone, judged by
    each root's newest flag, and a state no root holds returns none.
    """
    cg, sv = _two_objects(gen_graph)
    _split(cg, sv["r"], sv["r1"])
    invalid, repaired, attempted = (int(cg.get_root(sv[at])) for at in ("r", "r1", "w"))
    now = get_valid_timestamp(None)
    rows = state.mark(cg, [invalid], _STATES.REPAIR_ATTEMPTED, now - timedelta(hours=1))
    rows += state.mark(cg, [invalid], _STATES.INVALID, now)
    rows += state.mark(cg, [repaired], _STATES.REPAIRED, now)
    rows += state.mark(cg, [attempted], _STATES.REPAIR_ATTEMPTED, now)
    cg.client.write(rows)
    assert state.roots_in_state(cg, _STATES.INVALID).tolist() == [invalid]
    assert state.roots_in_state(cg, _STATES.REPAIRED).tolist() == [repaired]
    assert state.roots_in_state(cg, _STATES.REPAIR_ATTEMPTED).tolist() == [attempted]
    assert state.roots_in_state(cg, _STATES.VALID).size == 0


@pytest.mark.timeout(120)
def test_the_log_text_is_bounded(gen_graph):
    """
    A finding of 10,000 nodes, met by the strict run and again by the last one, with a
    repair that made as many roots, gives a short text that holds the count.
    """
    cg, sv = _two_objects(gen_graph)
    nodes = [cg.get_parent(sv["s"])] * 10_000
    many = Finding(Damage.KEPT_SIBLING, 2, nodes)
    found = DamagedHierarchy(f"{nodes} have another parent", [many])
    repair = Repair(rebuilt=list(range(1, 10_001)))
    text = state.failure_text(cg, [cg.get_root(sv["s"])], found, repair, found)
    assert len(text) < 4000 and text.count("(10000 in all)") == 3


def test_a_finding_is_stated_as_its_layer_its_nodes_and_its_kind():
    """The line a log text gives a finding, written out whole."""
    found = Finding(Damage.LISTED_TWICE, 2, [5, 7])
    assert state._stated([found]) == (
        "layer 2: [5, 7] (2 in all) are listed by two parents, or twice by one"
    )


@pytest.mark.timeout(120)
def test_a_walk_lists_every_level_2_node_under_a_side(gen_graph):
    """The walk of a root returns every level 2 node under it, however many there are."""
    cg, sv = _over_a_gap(gen_graph, wide="node")
    root = np.array([cg.get_root(sv["a"])], dtype=np.uint64)
    level2 = {int(cg.get_parent(sv[at])) for at in ("a0", "a", "b")}
    assert set(proof._level2_under(cg, root).tolist()) == level2


@pytest.mark.timeout(120)
@pytest.mark.parametrize("cached", [False, True])
def test_the_walk_lists_the_same_level_2_nodes_with_the_children_cache_set_or_not(
    gen_graph, monkeypatch, cached
):
    """
    The walk of a root returns every level 2 node under it with the stale step's
    children cache unset, and with it set and holding each node's children above level 2.
    """
    cg, sv = _over_a_gap(gen_graph, wide="node")
    root = np.array([cg.get_root(sv["a"])], dtype=np.uint64)
    level2 = {int(cg.get_parent(sv[at])) for at in ("a0", "a", "b")}
    monkeypatch.setattr(stale, "CHILDREN_CACHE", LRUCache(1024) if cached else None)
    level = root
    while level.size:
        level = np.concatenate(list(stale._children(cg, level).values()))
        level = level[cg.get_chunk_layers(level) > 2]
    assert set(proof._level2_under(cg, root).tolist()) == level2


def _level2(cg, *supervoxels: int) -> list[np.ndarray]:
    """For each of `supervoxels`, its level 2 node, as a side of one node."""
    return [np.array([cg.get_parent(at)], dtype=np.uint64) for at in supervoxels]


@pytest.mark.timeout(120)
def test_only_the_slab_of_a_side_is_read_for_edge_files(gen_graph, monkeypatch):
    """
    The layer 3 node over `c` holds `c`, next to `a` and `d`, and `c2`, two chunks from
    them: read against the nodes over `a` and `d`, only `c`'s level 2 node goes to the
    reader of edge files, and the verdict is the one read with no spy.
    """
    cg, sv = _over_a_gap(gen_graph, wide="name")
    side = np.array([above(cg, sv["c"])], dtype=np.uint64)
    other = np.array([above(cg, sv["a"]), above(cg, sv["d"])], dtype=np.uint64)
    unspied = proof._apart(cg, [(side, other)], None).tolist()
    asked = _asked(monkeypatch)
    assert proof._apart(cg, [(side, other)], None).tolist() == unspied
    assert asked == [[int(cg.get_parent(sv["c"]))]]


@pytest.mark.timeout(120)
def test_sides_that_touch_nowhere_are_apart_with_no_edge_file_read(
    gen_graph, monkeypatch
):
    """
    The level 2 nodes of `a0` and of `c`, two chunks apart with no edge between them,
    are proved apart with no call to the reader of edge files.
    """
    cg, sv = _over_a_gap(gen_graph, wide="node")
    asked = _asked(monkeypatch)
    assert proof._apart(cg, [_level2(cg, sv["a0"], sv["c"])], None).tolist() == [True]
    assert asked == []


@pytest.mark.timeout(180)
@pytest.mark.parametrize("merged", [True, False])
def test_a_merge_across_chunks_two_apart_joins_its_sides_from_then_on(
    gen_graph, merged
):
    """
    A merge of `a0` to `c`, two chunks apart, by a fake edge: the level 2 nodes of the two
    are not apart. With no merge they are apart, and so they are as they stood before it,
    asked as of then.
    """
    cg, sv = _over_a_gap(gen_graph, wide="node")
    sides = _level2(cg, sv["a0"], sv["c"])
    if merged:
        cg.add_edges("user", [sv["a0"], sv["c"]], affinities=[0.3])
        made = _level2(cg, sv["a0"], sv["c"])
        assert made[1][0] != sides[1][0]
        created = cg.get_node_timestamps(made[1], return_numpy=False)[0]
        earlier = created - timedelta(milliseconds=1)
        assert proof._apart(cg, [sides], earlier).tolist() == [True]
        sides = made
    assert proof._apart(cg, [sides], None).tolist() == [not merged]


@pytest.mark.timeout(120)
@pytest.mark.parametrize("stated", [True, False])
def test_a_pair_the_open_edit_adds_across_chunks_two_apart_joins(
    gen_graph, monkeypatch, stated
):
    """
    The level 2 nodes of `a0` and of `c`, two chunks apart, with the open edit stating
    the pair of the two: not apart. With no pair stated they are apart.
    """
    cg, sv = _over_a_gap(gen_graph, wide="node")
    pairs = edges([sv["a0"], sv["c"]]) if stated else edges()
    monkeypatch.setattr(proof, "added_pairs", lambda graph: pairs)
    sides = _level2(cg, sv["a0"], sv["c"])
    assert proof._apart(cg, [sides], None).tolist() == [not stated]


@pytest.mark.timeout(180)
def test_beyond_the_slab_only_nodes_in_a_chunk_edits_touched_are_read(
    gen_graph, monkeypatch
):
    """
    A merge of `d` to `a0` stores its fake edge on the row of the chunk of `d` and `a`:
    of the level 2 nodes of `a` and of `c`, that of `a` is selected. With the open edit
    stating a pair with an end in the chunk of `c`, both are.
    """
    cg, sv = _over_a_gap(gen_graph, wide="node")
    cg.add_edges("user", [sv["d"], sv["a0"]], affinities=[0.3])
    side = np.concatenate(_level2(cg, sv["a"], sv["c"]))
    assert proof._edited(cg, side, None).tolist() == side[:1].tolist()
    pairs = edges([sv["b"], sv["a0"]])
    monkeypatch.setattr(proof, "added_pairs", lambda graph: pairs)
    assert proof._edited(cg, side, None).tolist() == side.tolist()


@pytest.mark.timeout(180)
def test_the_far_ends_under_the_other_side_are_those_of_the_whole_side(
    gen_graph, monkeypatch
):
    """
    A merge of `a0` to `c` by a fake edge: of the level 2 nodes of `a0` and of `a` before
    it, read against that of `c` then, the far ends under `c`'s node just before the
    merge are those every supervoxel edge of the whole side gives.
    """
    cg, sv = _over_a_gap(gen_graph, wide="node")
    side = np.concatenate(_level2(cg, sv["a0"], sv["a"]))
    (other,) = _level2(cg, sv["c"])
    cg.add_edges("user", [sv["a0"], sv["c"]], affinities=[0.3])
    (made,) = _level2(cg, sv["c"])
    created = cg.get_node_timestamps(made, return_numpy=False)[0]
    before = created - timedelta(milliseconds=1)
    pairs, asked = proof._edge_pairs(cg, side, None), _asked(monkeypatch)
    # `c` lies under another node now, so no edge ends the read.
    assert proof._none_joined(cg, [proof._Sides(side, other, other)], None).all()
    read, whole = (
        np.concatenate([pairs[node][:, 1] for node in nodes])
        for nodes in (sum(asked, []), side.tolist())
    )
    under = []
    for far in (read, whole):
        under.append(set(far[stale._joined(cg, far, other, before) != 0].tolist()))
    assert under[0] == under[1] == {int(sv["c"])}


@pytest.mark.timeout(60)
def test_what_joins_two_nodes_is_not_told_where_a_read_cannot(gen_graph, monkeypatch):
    """As where two level 2 nodes list one supervoxel: that is not the same as none."""
    cg, sv = _two_objects(gen_graph)
    (v,), (w,), (m,) = _level2(cg, sv["v"], sv["w"], sv["m"])
    assert proof.joining(cg, v, w, None).tolist() == [[sv["v"], sv["w"]]]
    assert proof.joining(cg, v, m, None).tolist() == []

    def unread(*_):
        raise ListedTwice(np.array([v, w], dtype=np.uint64))

    monkeypatch.setattr(proof, "_edge_pairs", unread)
    assert proof.joining(cg, v, w, None) is None


@pytest.mark.timeout(120)
@pytest.mark.parametrize("joined", [True, False])
def test_a_proof_stops_at_its_first_batch_with_a_joining_edge(
    gen_graph, monkeypatch, joined
):
    """
    The level 2 nodes of `q` and of `v`, read a chunk a batch against those of `s` and
    of `w` or `m`: `v`'s, in the chunk of `s`, is read first. With `w`, which `v` joins,
    that batch alone is read; with `m` both are, and the sides are apart.
    """
    cg, sv = _two_objects(gen_graph)
    monkeypatch.setattr(proof, "_FIRST_BATCH", 1)
    (near,), (far,) = _level2(cg, sv["v"], sv["q"])
    side = np.array([far, near], dtype=np.uint64)
    other = np.concatenate(_level2(cg, sv["s"], sv["w"] if joined else sv["m"]))
    asked = _asked(monkeypatch)
    assert proof._apart(cg, [(side, other)], None).tolist() == [not joined]
    assert asked == ([[int(near)]] if joined else [[int(near)], [int(far)]])


@pytest.mark.timeout(120)
def test_each_batch_after_the_first_reads_twice_as_many_chunks(gen_graph, monkeypatch):
    """
    The level 2 nodes of `q`, `r` and `s`, in three chunks, against `w`'s, in the chunk
    of `r`: with a first batch of one chunk, `r`'s is read alone, then the two beside it
    together.
    """
    cg, sv = _two_objects(gen_graph)
    monkeypatch.setattr(proof, "_FIRST_BATCH", 1)
    left, near, right = (int(cg.get_parent(sv[name])) for name in ("q", "r", "s"))
    side = np.array([left, near, right], dtype=np.uint64)
    (other,) = _level2(cg, sv["w"])
    batches = [batch.tolist() for batch in proof._batches(cg, side, other)]
    assert batches == [[near], [left, right]]


def _side_by_side(gen_graph, joined: bool):
    """
    Two layer 3 nodes side by side in a four layer graph, each over two chunks along y:

        y=1   p1 ┅┅┅┅┅┅ n1
              │          │
        y=0   p0 ┅┅┅┅┅┅ n0
              x=1        x=2

    `p0`-`p1` and `n0`-`n1` join within each layer 3 node; `joined` adds `p0`-`n0` and
    `p1`-`n1`, which cross at layer 3.
    """
    edges = [("p0", "p1", 0.5), ("n0", "n1", 0.5)]
    if joined:
        edges += [("p0", "n0", 0.5), ("p1", "n1", 0.5)]
    supervoxels = {
        "p0": SV(x=1),
        "p1": SV(x=1, y=1),
        "n0": SV(x=2),
        "n1": SV(x=2, y=1),
    }
    return build_graph(gen_graph, n_layers=4, supervoxels=supervoxels, edges=edges)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("joined", [True, False])
def test_the_shared_read_of_a_node_s_side_stops_once_each_partner_is_joined(
    gen_graph, monkeypatch, joined
):
    """
    The layer 3 node over `n0` and `n1` against the one over `p0` and `p1`, two level 2
    nodes a side: the tie reads the node's side a chunk a batch. Joined, its first batch
    joins the partner and the read stops; apart, both are read and the partner is false.
    """
    cg, sv = _side_by_side(gen_graph, joined)
    monkeypatch.setattr(proof, "_FIRST_BATCH", 1)
    node, partner = (int(above(cg, sv[name])) for name in ("n0", "p0"))
    asked = _asked(monkeypatch)
    assert proof._unjoined(cg, [[node, partner]], None).tolist() == [not joined]
    assert len(asked) == (1 if joined else 2)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("cut", [(), ("p0", "n0"), ("p1", "n1")])
def test_an_edge_no_edit_touched_is_met_with_no_edge_file_read(
    gen_graph, monkeypatch, cut
):
    """
    The two layer 3 nodes, joined by `p0`-`n0` and by `p1`-`n1`, as ingest left them: a
    true pair stands behind their edge, and no edge file is read to tell. With one pair
    cut the other stands behind it still. With both cut none does, though every cell holds
    what it held before.
    """
    cg, sv = _side_by_side(gen_graph, True)
    held = {name: partners(cg, cg.get_parent(sv[name]), 3) for name in sv}
    asked = _asked(monkeypatch)

    def told() -> list[bool]:
        del asked[:]
        node, partner = (above(cg, sv[name]) for name in ("p0", "n0"))
        return proof.backed(
            cg, np.array([[node, 3, partner]], np.uint64), None
        ).tolist()

    assert told() == [True] and asked == []
    if not cut:
        return
    left = {"p0": "p1", "n0": "n1", "p1": "p0", "n1": "n0"}
    cg.remove_edges("user", atomic_edges=[[sv[one] for one in cut]], mincut=False)
    assert told() == [True]
    others = [sv[left[one]] for one in cut]
    cg.remove_edges("user", atomic_edges=[others], mincut=False)
    for name, over in (("p0", "n0"), ("p1", "n1"), ("n0", "p0"), ("n1", "p1")):
        node, other = cg.get_parent(sv[name]), cg.get_parent(sv[over])
        assert held[name] and not partners(cg, node, 3)
        column = attributes.Connectivity.CrossChunkEdge[3]
        write_cell(cg, node, column, edges([node, other]))
    assert told() == [False] and asked


@pytest.mark.timeout(120)
@pytest.mark.parametrize("joined", ["file", ""])
def test_on_a_tie_the_node_side_is_read_and_the_partner_judged(
    gen_graph, monkeypatch, joined
):
    """
    The level 2 nodes of `a` and of `c`, one each: the side of `a`, the node's, is read,
    and `c`'s node is proved apart from it only when no edge joins `a` to `c`.
    """
    cg, sv = _over_a_gap(gen_graph, joined=joined)
    (node,), (partner,) = _level2(cg, sv["a"], sv["c"])
    asked = _asked(monkeypatch)
    assert proof._unjoined(cg, [[node, partner]], None).tolist() == [not joined]
    assert asked == [[int(node)]]


@pytest.mark.timeout(120)
def test_every_edge_asked_of_is_proved_in_the_same_reads(gen_graph, monkeypatch):
    """
    The level 2 node of `a` against two partners of one level 2 node each: `c2`'s, two
    chunks away with no edge, and `c`'s, beside it with an edge; and `c`'s against `a`'s.
    One read of `a`'s and `c`'s nodes serves all: `c2`'s is apart from `a`'s, not `c`'s.
    """
    cg, sv = _over_a_gap(gen_graph, joined="file", wide="name")
    (node,), (far,), (near,) = _level2(cg, sv["a"], sv["c2"], sv["c"])
    asked, held = _asked(monkeypatch), [[node, far], [node, near], [near, node]]
    assert proof._unjoined(cg, held, None).tolist() == [True, False, False]
    assert asked == [sorted([int(node), int(near)])]


@pytest.mark.timeout(180)
def test_a_false_level_2_name_is_rebuilt_away(gen_graph, applied, dumps):
    """
    A level 2 cell holding a stale node no supervoxel pair of its node lies under: the
    strict first run fails on it and is dumped, and the retry's rebuild states the cell
    from the node's own pairs.
    """
    cg, sv = _two_objects(gen_graph)
    over_s, _ = _false_name(cg, sv["s"], sv["u"], sv["u1"])
    del applied[:], dumps[:]
    _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict", "retry"]
    assert [dump["exception_class"] for dump in dumps] == ["DamagedHierarchy"]
    assert cg.get_parent(sv["s"]) != over_s
    assert partners(cg, cg.get_parent(sv["s"]), 2) == [cg.get_parent(sv["r"])]
    assert cg.get_root(sv["r1"]) != cg.get_root(sv["r"]) == cg.get_root(sv["t"])
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_false_name_at_level_2_and_above_is_rebuilt_away(gen_graph, applied):
    """
    A level 2 cell holding a stale node of another object, and its parent's cell
    holding that node's stale parent: the retry's rebuild states neither, and the split
    lands.
    """
    cg, sv = _over_a_gap(gen_graph)
    low = cg.get_parent(sv["a"])
    gone, gone_above = cg.get_parent(sv["c"]), above(cg, sv["c"])
    _split(cg, sv["c"], sv["c1"])
    _named(cg, low, 3, gone)
    _named(cg, above(cg, sv["a"]), 3, gone_above)
    del applied[:]
    _split(cg, sv["b"], sv["b1"])
    assert _runs(applied) == ["strict", "retry"]
    assert cg.get_parent(sv["a"]) != low
    assert partners(cg, cg.get_parent(sv["a"]), 3) == [cg.get_parent(sv["b"])]
    assert partners(cg, above(cg, sv["a"]), 3) == [above(cg, sv["b"])]
    assert cg.get_root(sv["b1"]) != cg.get_root(sv["b"]) == cg.get_root(sv["a"])
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_kept_partner_no_supervoxel_edge_joins_is_rebuilt_with_its_tree(
    gen_graph, applied
):
    """
    A grouped node holds a cx edge to a node of another object, which its own parent
    keeps, and no supervoxel edge joins the two: the retry locks that object's root
    beside the edit's, rebuilds both trees, and neither holds the other as a partner.
    """
    cg, sv = _over_a_gap(gen_graph)
    other = int(cg.get_root(sv["c"]))
    _kept_partner(cg, sv["a"], sv["c"])
    del applied[:]
    _split(cg, sv["b"], sv["b1"])
    assert _runs(applied) == ["strict", "retry"]
    assert applied[1]["repair"].beside == [other]
    assert partners(cg, above(cg, sv["a"]), 3) == [above(cg, sv["b"])]
    assert cg.get_root(sv["c"]) == cg.get_root(sv["d"]) != other
    assert cg.get_root(sv["b1"]) != cg.get_root(sv["b"]) == cg.get_root(sv["a"])
    assert _flags(cg, [other]) == {other: _STATES.REPAIRED.value}
    _assert_one_parent_each(cg, sv.values())


@pytest.fixture
def cut_and_whole(gen_graph):
    """
    `a` and `b`, which a split cut and `c` holds in one object, beside another object:

        y=1   c━c1    u━u1
              ┃ ╲
        y=0   a━a1    b
              x=0     x=1
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels={
            "a": SV(),
            "a1": SV(seg=1),
            "b": SV(x=1),
            "c": SV(y=1),
            "c1": SV(y=1, seg=1),
            "u": SV(x=1, y=1),
            "u1": SV(x=1, y=1, seg=1),
        },
        edges=[(*pair, 0.5) for pair in ("ab", "bc", "ca")]
        + [(one, f"{one}1", 0.5) for one in "acu"],
    )
    _split(cg, sv["a"], sv["b"])
    return cg, sv


@pytest.mark.timeout(180)
@pytest.mark.parametrize("by_parents", [False, True])
def test_a_node_a_repair_makes_holds_no_pair_a_split_cut(
    cut_and_whole, applied, monkeypatch, by_parents
):
    """
    A split of `a1` from `a` that a false partner of `c`'s node makes a repair gives the
    node it makes over `a` no edge to `b`. One that took the parents' word for the pair,
    whose ends share one, is refused, and nothing is written.
    """
    cg, sv = cut_and_whole
    _false_name(cg, sv["c"], sv["u"], sv["u1"])
    del applied[:]
    before = cg.get_parent(sv["a"])
    if by_parents:
        monkeypatch.setattr(rebuild, "still_edges", active_pairs)
        with pytest.raises(RuntimeError, match="NO_SUPERVOXEL_EDGE"):
            _split(cg, sv["a"], sv["a1"])
        assert cg.get_parents([sv["a"], sv["a1"]]).tolist() == [before, before]
        return
    _split(cg, sv["a"], sv["a1"])
    assert _runs(applied) == ["strict", "retry"]
    a, c = cg.get_parents([sv["a"], sv["c"]])
    assert a != before and partners(cg, a, 2) == [c]


@pytest.mark.timeout(180)
def test_a_kept_node_goes_on_holding_a_pair_cut_in_an_object_that_stayed_whole(
    cut_and_whole, applied
):
    """
    A split of `a1` gave the node it made over `a` the cut pair back, whose ends share a
    parent. A split at `c` that a false partner there makes a repair writes `c`'s new node
    into the cells of `a`'s and `b`'s, and leaves what else they hold: one retry, and
    neither is made anew.
    """
    cg, sv = cut_and_whole
    _split(cg, sv["a"], sv["a1"])
    a, b = cg.get_parents([sv["a"], sv["b"]])
    assert b in partners(cg, a, 2) and cg.get_root(sv["a"]) == cg.get_root(sv["b"])
    _false_name(cg, sv["c"], sv["u"], sv["u1"])
    del applied[:]
    _split(cg, sv["c"], sv["c1"])
    assert _runs(applied) == ["strict", "retry"]
    assert cg.get_parents([sv["a"], sv["b"]]).tolist() == [a, b]
    assert set(partners(cg, a, 2)) == {b, cg.get_parent(sv["c"])}
    assert cg.get_root(sv["c1"]) != cg.get_root(sv["c"]) == cg.get_root(sv["a"])
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
@pytest.mark.parametrize(
    "far, near, cut, other",
    [("a", "b", "b1", "c"), ("d", "c", "c1", "b")],
    ids=["one", "the other"],
)
def test_a_repaired_merge_gives_its_own_object_first(
    gen_graph, dumps, far, near, cut, other
):
    """
    A merge that repairs the other object beside its own makes two roots, the merged
    object's first, whichever of the two it joins: a viewer shows the first alone.
    """
    cg, sv = _over_a_gap(gen_graph)
    _split(cg, sv[near], sv[cut])
    _kept_partner(cg, sv[far], sv[other])
    del dumps[:]
    made = cg.add_edges("user", [sv[near], sv[cut]], affinities=[0.3])
    assert len(dumps) == 1
    merged = cg.get_root(sv[near])
    assert merged == cg.get_root(sv[cut]) == cg.get_root(sv[far])
    assert made.new_root_ids.tolist() == [merged, cg.get_root(sv[other])]


@pytest.mark.timeout(180)
def test_a_repaired_split_may_leave_its_object_whole(gen_graph, applied):
    """
    The kept partner no supervoxel edge joins, with `b` joined to `b1` through `a` too:
    the retry cuts the pair and lands, as an undamaged split does, `b` and `b1` still
    under one root and that object's nodes holding none of the other's.
    """
    cg, sv = _over_a_gap(gen_graph, twice=True)
    former, other = int(cg.get_root(sv["a"])), int(cg.get_root(sv["c"]))
    _kept_partner(cg, sv["a"], sv["c"])
    del applied[:]
    _split(cg, sv["b"], sv["b1"])
    assert _runs(applied) == ["strict", "retry"]
    root = cg.get_root(sv["a"])
    assert cg.get_root(sv["b"]) == cg.get_root(sv["b1"]) == root != former
    assert cg.get_root(sv["c"]) == cg.get_root(sv["d"]) not in (root, other)
    assert cg.get_parent(sv["b"]) != cg.get_parent(sv["b1"])
    over = {above(cg, sv["b"]), above(cg, sv["b1"])}
    assert set(partners(cg, above(cg, sv["a"]), 3)) == over
    assert _flags(cg, [former, other]) == {
        former: _STATES.REPAIRED.value,
        other: _STATES.REPAIRED.value,
    }
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(120)
def test_a_repaired_edit_s_log_row_says_what_it_rebuilt(gen_graph, applied):
    """
    The log row of an edit a retry let through reads as a success, and its text states
    what the strict first run met, then the roots the retry's rebuild made.
    """
    cg, sv = _two_objects(gen_graph)
    _false_name(cg, sv["s"], sv["u"], sv["u1"])
    del applied[:]
    _split(cg, sv["r"], sv["r1"])
    log, _ = cg.client.read_log_entry(applied[0]["operation_id"])
    assert log[_LOGS.Status] == _LOGS.StatusCodes.SUCCESS.value
    told = log[_LOGS.OperationException].split("\n")
    made = sorted({int(cg.get_root(sv["r"])), int(cg.get_root(sv["r1"]))})
    assert len(told) == 2 and told[0].startswith("damaged hierarchy, ")
    assert told[1] == (
        f"retry's repair repaired the damaged nodes, making roots [{made[0]}, {made[1]}]"
        " (2 in all)"
    )


@pytest.mark.timeout(120)
def test_a_failed_repair_leaves_the_own_root_repair_attempted(
    gen_graph, applied, monkeypatch
):
    """
    A retry whose rebuild fails leaves the edit's own root repair attempted, the root it
    locked beside unflagged and free, and its log row recording the root of another
    object that the node it failed on sits under.
    """
    cg, sv = _two_objects(gen_graph)
    former, other = int(cg.get_root(sv["m"])), int(cg.get_root(sv["w"]))
    kept = cg.get_parent(sv["u"])
    write_cell(cg, kept, _PARENT, above(cg, sv["w"]))

    def refused(*args, **named):
        raise DamagedHierarchy("refused", [Finding(Damage.KEPT_SIBLING, 2, [kept])])

    monkeypatch.setattr(operation, "repair_edit", refused)
    with pytest.raises(RuntimeError, match="refused"):
        _split(cg, sv["m"], sv["m1"])
    assert _runs(applied) == ["strict", "retry"]
    assert applied[1]["repair"].beside == [other]
    assert _flags(cg, [former, other]) == {former: _STATES.REPAIR_ATTEMPTED.value}
    text = _failure_text(cg, applied[0]["operation_id"])
    assert f"{kept} is under root {other}, not a root of this edit" in text.split("\n")
    _split(cg, sv["w"], sv["v"])
    assert cg.get_root(sv["w"]) != cg.get_root(sv["v"])


@pytest.mark.timeout(120)
def test_a_lost_lock_leaves_the_root_invalid(gen_graph, applied, monkeypatch):
    """
    A root lock that cannot be renewed stops the retry before any repair runs: the root
    stays invalid, and the log row says what the first run met, that no repair ran and
    what stopped the retry.
    """
    cg, sv = _two_objects(gen_graph)
    _false_name(cg, sv["s"], sv["u"], sv["u1"])
    former = int(cg.get_root(sv["r"]))
    monkeypatch.setattr(cg.client, "renew_locks", lambda roots, operation_id: False)
    del applied[:]
    with pytest.raises(LockingError, match="renew"):
        _split(cg, sv["r"], sv["r1"])
    assert _flags(cg, [former]) == {former: _STATES.INVALID.value}
    told = _failure_text(cg, applied[0]["operation_id"]).split("\n")
    assert told[0].startswith("damaged hierarchy, ")
    assert told[1:] == [
        "repair not run",
        "failed on LockingError: Could not renew locks before the retry.",
    ]


@pytest.mark.timeout(120)
def test_a_final_damage_failure_leaves_a_log_row_a_person_can_read(
    gen_graph, applied, first_run_only
):
    """
    A walk that fails the strict first run of an edit that cannot run again: the log
    row reads failed, and its text says what the run met, that no repair ran and what
    failed, each with its nodes.
    """
    cg, sv = _two_objects(gen_graph)
    _listed_twice(cg, sv["q"], sv["r"])
    del applied[:]
    with pytest.raises(RuntimeError, match="inconsistent: LISTED_TWICE"):
        _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict"]
    told = _failure_text(cg, applied[0]["operation_id"]).split("\n")
    listed = Finding(Damage.LISTED_TWICE, 2, [cg.get_parent(sv["q"])])
    assert told[0] == f"damaged hierarchy, {state._stated([listed])}"
    assert told[1] == "repair not run"
    assert told[2].startswith("failed on DamagedHierarchy: ")
    assert told[2].endswith("is inconsistent: LISTED_TWICE")
    assert told[3] == state._stated([listed])
    assert len(told) == 4


def _at(cg, supervoxel) -> list[list[int]]:
    """A point in `supervoxel`'s chunk, as a request names one."""
    size = np.array(cg.meta.graph_config.CHUNK_SIZE)
    chunk = cg.get_chunk_coordinates(np.uint64(supervoxel))
    return [(chunk * size + size // 2).tolist()]


def _multicut(cg, one: int, other: int):
    return cg.remove_edges(
        "user",
        source_ids=[one],
        sink_ids=[other],
        source_coords=_at(cg, one),
        sink_coords=_at(cg, other),
        disallow_isolating_cut=False,
    )


@pytest.fixture
def cuts(monkeypatch) -> list[dict[str, object]]:
    """As `applied`, of a multicut."""
    calls = []
    spy(
        monkeypatch,
        operation.MulticutOperation,
        "_apply",
        lambda self, **given: calls.append(given),
    )
    return calls


@pytest.mark.timeout(180)
def test_a_repaired_multicut_cuts_what_it_was_asked(gen_graph, cuts):
    """
    A multicut between points, on a tree with a false name: its first run fails, and the
    retry cuts the same pair and states the damaged node's cell from its own pairs.
    """
    cg, sv = _two_objects(gen_graph)
    over_s, _ = _false_name(cg, sv["s"], sv["u"], sv["u1"])
    cg.meta.custom_data["split_bounding_offset"] = (10**6, 10**6, 10**6)
    _multicut(cg, sv["r"], sv["r1"])
    assert _runs(cuts) == ["strict", "retry"]
    assert cg.get_parent(sv["s"]) != over_s
    assert cg.get_root(sv["r1"]) != cg.get_root(sv["r"]) == cg.get_root(sv["t"])
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_repaired_undo_joins_what_the_edit_parted(gen_graph, dumps):
    """
    The undo of a split, on a tree damaged since: its first run fails, and the retry joins
    the pair again and states the damaged node's cell from its own pairs.
    """
    cg, sv = _two_objects(gen_graph)
    parted = _split(cg, sv["r"], sv["r1"])
    over_s, _ = _false_name(cg, sv["s"], sv["u"], sv["u1"])
    del dumps[:]
    cg.undo_operation("user", parted.operation_id)
    assert [dump["exception_class"] for dump in dumps] == ["DamagedHierarchy"]
    assert cg.get_parent(sv["s"]) != over_s
    assert cg.get_root(sv["r1"]) == cg.get_root(sv["r"]) == cg.get_root(sv["t"])
    _assert_one_parent_each(cg, sv.values())


def _with_a_node_put_back(gen_graph):
    """
    The two objects, `u1` parted from `u` since and touching `m1`; the level 2 node the
    split replaced, over both, listed again beside the one now over `u`. Returns the graph,
    its supervoxels, that node, and what a preview of the cut of `u` from `m` gave before.
    """
    cg, sv = _two_objects(gen_graph)
    cg.meta.custom_data["split_bounding_offset"] = (10**6, 10**6, 10**6)
    ends = np.array([[sv["u1"], sv["m1"]], [sv["m1"], sv["u1"]]], dtype=np.uint64)
    cg.mock_edges += Edges(*ends.T, affinities=np.full(2, 0.9, dtype=np.float32))
    gone = cg.get_parent(sv["u"])
    _split(cg, sv["u"], sv["u1"])
    parts = _parts_shown(cg, sv["u"], sv["m"])
    listing_parent = above(cg, sv["u"])
    listed = np.append(cg.get_children(listing_parent), gone)
    write_cell(cg, listing_parent, attributes.Hierarchy.Child, listed)
    return cg, sv, gone, parts


def _parts_shown(cg, one: int, other: int) -> tuple[list[list[int]], bool]:
    """What the preview of a multicut shows: the parts, and whether it isolates a point."""
    parts, illegal = cutting.run_split_preview(
        cg,
        np.array([one], dtype=np.uint64),
        np.array([other], dtype=np.uint64),
        _at(cg, one),
        _at(cg, other),
        bb_offset=(10**6, 10**6, 10**6),
        disallow_isolating_cut=False,
    )
    return sorted(sorted(map(int, part)) for part in parts), illegal


@pytest.mark.timeout(180)
@pytest.mark.parametrize("cut", [("u", "m"), ("r1", "r")])
def test_a_split_between_points_repairs_an_object_that_keeps_a_replaced_node(
    gen_graph, cuts, cut
):
    """
    The box holds two level 2 nodes that list `u`, the replaced one `u1` too, which another
    object holds now. The first run works its cut out past them and fails, also where the
    cut is away from them; the retry judges the object along the cut too, drops that node,
    and cuts what the object has with no damage, no pair of `u1` in it.
    """
    cg, sv, gone, _ = _with_a_node_put_back(gen_graph)
    other, (one, two) = cg.get_root(sv["u1"]), cut
    over = cg.get_parent(sv[one])
    made = _multicut(cg, sv[one], sv[two])
    assert _runs(cuts) == ["strict", "retry"]
    assert np.isin([gone, over], cuts[1]["repair"].scope.path).all()
    log, _ = cg.client.read_log_entry(made.operation_id)
    assert sv["u1"] not in log[_LOGS.RemovedEdge]
    assert str(gone) in log[_LOGS.OperationException]
    assert cg.get_root(sv[one]) != cg.get_root(sv[two]) == cg.get_root(sv["m1"])
    assert cg.get_root(sv["u"]) == cg.get_root(sv["q"]) == cg.get_root(sv["s"])
    assert cg.get_root(sv["u1"]) == other
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_the_preview_of_a_split_shows_past_a_replaced_node(gen_graph):
    cg, sv, _, parts = _with_a_node_put_back(gen_graph)
    assert _parts_shown(cg, sv["u"], sv["m"]) == parts


@pytest.mark.timeout(180)
def test_two_live_nodes_that_list_one_supervoxel_fail_a_split_as_an_error(
    gen_graph, cuts
):
    """No edit replaced either, so nothing stored says which is wrong: no retry runs, and
    no root is flagged."""
    cg, sv = _two_objects(gen_graph)
    cg.meta.custom_data["split_bounding_offset"] = (10**6, 10**6, 10**6)
    former, over_r = int(cg.get_root(sv["r"])), cg.get_parent(sv["r"])
    listed = np.append(cg.get_children(over_r), sv["m"])
    write_cell(cg, over_r, attributes.Hierarchy.Child, listed)
    with pytest.raises(Exception, match="conflicting parents"):
        _multicut(cg, sv["r"], sv["r1"])
    assert _runs(cuts) == ["strict"]
    assert cg.get_root(sv["r"]) == former and _flags(cg, [former]) == {}


@pytest.mark.timeout(180)
def test_no_supervoxel_is_split_in_an_object_that_keeps_a_replaced_node(
    gen_graph, monkeypatch
):
    """That write no retry can repeat, so the edit fails before planning it."""
    cg, sv, _, _ = _with_a_node_put_back(gen_graph)
    needed = cutting.SvSplitRequired(sv_remapping={})
    monkeypatch.setattr(operation, "run_multicut", lambda *_, **__: needed)
    planned = []
    monkeypatch.setattr(
        operation.sv_split.edits, "plan_sv_splits", lambda *_, **__: planned.append(1)
    )
    with pytest.raises(RuntimeError, match="conflicting parents"):
        _multicut(cg, sv["u"], sv["m"])
    assert planned == []


@pytest.mark.timeout(180)
def test_a_supervoxel_listed_twice_is_damage_wherever_a_reader_meets_it(
    gen_graph, applied, monkeypatch
):
    """The proof of the edit's cx partners meets the replaced node beside the one now over
    its supervoxel: the edit is repaired as one whose own checks found it."""
    cg, sv, gone, _ = _with_a_node_put_back(gen_graph)
    met = [ListedTwice(np.array([gone, cg.get_parent(sv["u"])], dtype=np.uint64))]
    spy(
        monkeypatch,
        proof.Evidence,
        "of",
        lambda *_: (_ for _ in ()).throw(met.pop()) if met else None,
    )
    del applied[:]
    _split(cg, sv["r"], sv["r1"])
    assert _runs(applied) == ["strict", "retry"]
    assert cg.get_root(sv["r1"]) != cg.get_root(sv["r"]) == cg.get_root(sv["u"])
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(120)
@pytest.mark.parametrize("other", ["replaced", "live"])
def test_a_supervoxel_a_node_the_run_made_lists_too_is_judged_by_the_stored_one(
    gen_graph, other
):
    """Storage has no row of a node the run made. The other is damage where an edit had
    replaced it; where none had, nothing stored says which is wrong."""
    cg, sv, gone, _ = _with_a_node_put_back(gen_graph)
    made = int(cg.id_client.create_node_id(cg.get_chunk_id(gone)))
    stored = int(gone if other == "replaced" else cg.get_parent(sv["u"]))
    met = ListedTwice(np.array([stored, made], dtype=np.uint64))
    met.created = frozenset([made])
    damaged = check.listed_twice_damage(cg, met, None)
    if other == "live":
        assert damaged is None
    else:
        assert damaged.findings == (Finding(Damage.STALE_NODE, 2, [stored]),)
        assert damaged.created == met.created


@pytest.mark.timeout(120)
def test_a_supervoxel_two_nodes_list_leaves_a_proof_undecided(gen_graph):
    """
    No supervoxel edge joins the two objects, which proves a cross edge between them
    false; once two level 2 nodes of the side read list one supervoxel, no reader says
    whose its edges are, and nothing is proved.
    """
    cg, sv = _two_objects(gen_graph)
    held = [[cg.get_root(sv["w"]), cg.get_root(sv["r"])]]
    assert proof._unjoined(cg, held, None).tolist() == [True]
    node = cg.get_parent(sv["v"])
    listed = np.append(cg.get_children(node), sv["w"]).astype(np.uint64)
    write_cell(cg, node, attributes.Hierarchy.Child, listed)
    assert proof._unjoined(cg, held, None).tolist() == [False]


@pytest.mark.timeout(60)
def test_a_cross_edge_to_a_node_with_no_row_is_proved_false(gen_graph):
    """A write that died can leave one. Nothing lies under it, so no supervoxel edge leads
    there."""
    cg, sv = _two_objects(gen_graph)
    chunk = cg.get_parent_chunk_id(cg.get_parent(sv["q"]), 3)
    held = [[cg.get_parent(sv["r"]), cg.id_client.create_node_id(chunk)]]
    assert proof._unjoined(cg, held, None).tolist() == [True]


def test_a_root_that_cannot_be_read_is_left_out_of_a_failure_s_text(monkeypatch):
    """Describing a failure never replaces it."""

    def unread(*args):
        raise KeyError("no such row")

    monkeypatch.setattr(state, "roots_of", unread)
    assert state._under_other_roots(None, [1], [2]) == []
