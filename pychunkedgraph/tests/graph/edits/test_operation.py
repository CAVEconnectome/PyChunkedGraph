"""Integration tests for GraphEditOperation and its subclasses.

Tests operation type identification from log records, operation inversion,
undo/redo chain resolution, ID validation, and execute error handling
-- all using real graph operations through the BigTable emulator.
"""

import contextlib
import copy
import time
from types import SimpleNamespace

import fastremap
import numpy as np
import pytest
from kvdbclient import read_scope
from kvdbclient.base import counter_key

from ...helpers import SV, NoMetaGraph, build_graph
from ...helpers import spy, store_graph, to_label
from ..test_check import _two_rounds
from ..test_repair import _flags, _named, _split, _two_objects
from ....graph import attributes, basetypes, cache
from ....graph import operation as operation_module
from ....graph.cache import edit_scope, new_nodes, request_scope
from ....graph.edits import edits, err_dump, locks
from ....graph.edits.dry_run import dry_run_scope
from ....graph.edits.ids import IdMaker
from ....graph.edits.repair import check, gate, proof
from ....graph.edits.repair.exceptions import DamagedHierarchy
from ....graph.edits.repair.records import Damage, Finding, Repair
from ....graph.edits.sv_split.edits import copy_parents_and_add_lineage
from ....graph.operation import (
    GraphEditOperation,
    MergeOperation,
    MulticutOperation,
    SplitOperation,
    RedoOperation,
    UndoOperation,
)
from ....graph.exceptions import (
    LockingError,
    PreconditionError,
    PostconditionError,
)


def _pairs(edges) -> set[frozenset[int]]:
    """Pairs of supervoxels, whichever end is first."""
    return set(map(frozenset, np.asarray(edges).tolist()))


_LOGS = attributes.OperationLogs


class TestLogRecord:
    """The operation a log row tells of, read back from it."""

    @pytest.mark.parametrize(
        "columns, as_split, kind",
        [
            ([_LOGS.UndoOperationID, _LOGS.RemovedEdge], True, UndoOperation),
            ([_LOGS.RedoOperationID, _LOGS.AddedEdge], True, RedoOperation),
            ([_LOGS.AddedEdge], True, MergeOperation),
            ([_LOGS.RemovedEdge], False, SplitOperation),
            ([_LOGS.RemovedEdge, _LOGS.BoundingBoxOffset], True, SplitOperation),
            ([_LOGS.RemovedEdge, _LOGS.BoundingBoxOffset], False, MulticutOperation),
            ([_LOGS.BoundingBoxOffset], True, MulticutOperation),
        ],
    )
    def test_a_row_s_columns_tell_its_kind(self, columns, as_split, kind):
        row = dict.fromkeys(columns, np.array([[1, 2]], dtype=np.uint64))
        found = GraphEditOperation.get_log_record_type(row, multicut_as_split=as_split)
        assert found is kind

    @pytest.mark.parametrize("row", [{}, {_LOGS.UserID: "test_user"}])
    def test_a_row_of_no_operation_raises(self, row):
        with pytest.raises(TypeError, match="Could not determine"):
            GraphEditOperation.from_log_record(None, row)

    @pytest.mark.timeout(120)
    def test_each_operation_joins_or_parts_and_is_read_back_from_its_row(
        self, connected_pair
    ):
        """With its user and its pair, and what takes it back."""
        cg, sv = connected_pair
        user, a, b = "test_user", sv["a"], sv["b"]
        ends, made = dict(source_ids=a, sink_ids=b), []
        points = dict(source_coords=[0, 0, 0], sink_coords=[512, 0, 0])
        steps = [
            (lambda: cg.remove_edges(user, **ends, mincut=False), SplitOperation),
            (lambda: cg.undo_operation(user, made[0]), UndoOperation),
            (lambda: cg.redo_operation(user, made[0]), RedoOperation),
            (lambda: cg.add_edges(user, [a, b], affinities=[0.3]), MergeOperation),
            (lambda: cg.undo_operation(user, made[3]), UndoOperation),
            (lambda: cg.redo_operation(user, made[3]), RedoOperation),
            (lambda: cg.remove_edges(user, **ends, **points), MulticutOperation),
            (lambda: cg.undo_operation(user, made[6]), UndoOperation),
        ]
        superseded = {1: 0, 2: 0, 4: 3, 5: 3, 7: 6}
        for at, (step, kind) in enumerate(steps):
            joins = at % 2 == 1
            made.append(step().operation_id)
            assert bool(cg.get_root(a) == cg.get_root(b)) is joins
            named = dict(multicut_as_split=kind is not MulticutOperation)
            told = GraphEditOperation.from_operation_id(cg, made[at], **named)
            assert type(told) is kind and told.user_id == user
            asked = told.added_edges if joins else told.removed_edges
            assert _pairs(asked) == {frozenset([a, b])}
            back = told.invert()
            if at in superseded:
                of = {UndoOperation: RedoOperation, RedoOperation: UndoOperation}
                assert type(back) is of[kind]
                assert told.superseded_operation_id == made[superseded[at]]
                assert back.superseded_operation_id == made[superseded[at]]
            else:
                assert type(back) is (SplitOperation if joins else MergeOperation)
                asked = back.removed_edges if joins else back.added_edges
                assert _pairs(asked) == {frozenset([a, b])} and back.user_id == user
        as_split = GraphEditOperation.from_operation_id(cg, made[6])
        assert type(as_split) is SplitOperation and not as_split.privileged_mode
        named = dict(privileged_mode=True)
        assert GraphEditOperation.from_operation_id(
            cg, made[6], **named
        ).privileged_mode

    @pytest.mark.timeout(60)
    def test_a_chain_of_undos_and_redos_is_of_the_one_edit_at_its_end(
        self, split_then_undo
    ):
        """So none of them is undone or redone itself."""
        cg, split, undone = split_then_undo
        redone = cg.redo_operation("test_user", split).operation_id
        undo, redo = (
            GraphEditOperation.undo_operation,
            GraphEditOperation.redo_operation,
        )
        for ask, operation, kind in (
            (undo, undone.operation_id, RedoOperation),
            (redo, undone.operation_id, UndoOperation),
            (undo, redone, UndoOperation),
            (redo, redone, RedoOperation),
        ):
            told = ask(cg, user_id="test_user", operation_id=operation)
            assert type(told) is kind and told.superseded_operation_id == split
            for kind in (UndoOperation, RedoOperation):
                with pytest.raises(ValueError, match=f"{kind.__name__} received"):
                    kind(
                        cg,
                        user_id="test_user",
                        superseded_operation_id=operation,
                        multicut_as_split=True,
                    )

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize("other", [SV(seg=1), SV(x=1)], ids=["one chunk", "two"])
    def test_a_merge_of_two_objects_no_edge_joins_is_undone_and_redone(
        self, gen_graph, other
    ):
        """What its undo cuts is its own pair, which it stored: one way round alone where
        both ends lie in one chunk."""
        cg, sv = build_graph(gen_graph, 3, {"a": SV(), "b": other})
        merge = cg.add_edges("test_user", list(sv.values()), affinities=[0.3])
        asked = dict(user_id="test_user", operation_id=merge.operation_id)
        undo = GraphEditOperation.undo_operation(cg, **asked)
        assert _pairs(undo.removed_edges) == {frozenset(sv.values())}
        for take, objects in ((cg.undo_operation, 2), (cg.redo_operation, 1)):
            take("test_user", merge.operation_id)
            assert len(set(cg.get_roots(list(sv.values())))) == objects

    @pytest.mark.timeout(60)
    def test_an_edit_that_failed_is_neither_undone_nor_made_again(
        self, connected_pair, monkeypatch
    ):
        """Its log row says it began, not that it succeeded."""
        cg, sv = connected_pair

        def refused(lock):
            raise LockingError("held by another")

        with monkeypatch.context() as patch:
            patch.setattr(locks.IndefiniteRootLock, "__enter__", refused)
            with pytest.raises(LockingError, match="held by another"):
                ends = dict(source_ids=sv["a"], sink_ids=sv["b"])
                cg.remove_edges("test_user", **ends, mincut=False)
        failed, root = cg.id_client.get_max_operation_id(), cg.get_root(sv["a"])
        for take in (cg.undo_operation, cg.redo_operation):
            assert take("test_user", failed).new_root_ids.size == 0
            assert set(cg.get_roots(list(sv.values()))) == {root}

    @pytest.mark.timeout(60)
    def test_the_undo_of_a_split_undone_already_makes_nothing(self, split_then_undo):
        cg, split, undone = split_then_undo
        again = cg.undo_operation("test_user", split)
        assert again.operation_id is None and again.new_root_ids.size == 0
        assert cg.is_latest_roots(undone.new_root_ids).all()


class TestWhatIsAsked:
    @pytest.mark.timeout(30)
    @pytest.mark.parametrize(
        "kind, edges",
        [(MergeOperation, "added_edges"), (SplitOperation, "removed_edges")],
    )
    def test_a_pair_of_one_supervoxel_is_refused(self, two_apart, kind, edges):
        cg, sv = two_apart
        asked = {edges: [[sv["a0"], sv["a0"]]]}
        with pytest.raises(PreconditionError, match="self-loop"):
            kind(cg, user_id="user", source_coords=None, sink_coords=None, **asked)

    @pytest.mark.timeout(30)
    def test_no_points_and_no_affinities_are_none(self, two_apart):
        cg, sv = two_apart
        none = np.empty((0, 3), dtype=np.int64)
        asked = MergeOperation(
            cg,
            user_id="test_user",
            added_edges=[[sv["a0"], sv["a1"]]],
            source_coords=none,
            sink_coords=none,
            affinities=np.array([], dtype=np.float32),
        )
        assert asked.source_coords is asked.sink_coords is asked.affinities is None

    @pytest.mark.timeout(30)
    def test_a_merge_needs_two_objects_and_a_split_one(self, connected_pair):
        cg, sv = connected_pair
        ends = dict(source_ids=sv["a"], sink_ids=sv["b"], mincut=False)
        with pytest.raises(PreconditionError, match="different objects"):
            cg.add_edges("test_user", list(sv.values()), affinities=[0.3])
        cg.remove_edges("test_user", **ends)
        with pytest.raises(PreconditionError, match="same object"):
            cg.remove_edges("test_user", **ends)

    @pytest.mark.timeout(30)
    @pytest.mark.parametrize(
        "error", [PreconditionError, PostconditionError, RuntimeError]
    )
    def test_an_edit_that_fails_leaves_none_open(
        self, two_apart, no_dumps, monkeypatch, error
    ):
        cg, sv = two_apart

        def failing(self, **_):
            raise error("it failed")

        monkeypatch.setattr(MergeOperation, "_apply", failing)
        with pytest.raises(error, match="it failed"):
            cg.add_edges("test_user", list(sv.values()), affinities=[0.3])
        with edit_scope(cg):
            pass

    @pytest.mark.timeout(30)
    def test_a_failed_edit_logs_exception_and_frees_its_roots(
        self, two_apart, no_dumps, monkeypatch
    ):
        """A failure after locking leaves the graph untouched, so a retry lands."""
        cg, sv = two_apart
        pair = list(sv.values())

        def failing(self, **_):
            raise ValueError("it failed")

        with monkeypatch.context() as patch:
            patch.setattr(MergeOperation, "_apply", failing)
            with pytest.raises(Exception, match="it failed"):
                cg.add_edges("test_user", pair, affinities=[0.3])
        assert cg.get_root(pair[0]) != cg.get_root(pair[1])
        op = cg.client.get_max_operation_id()
        status = cg.client.read_node(op, properties=_LOGS.Status)
        assert status[0].value == _LOGS.StatusCodes.EXCEPTION.value
        cg.add_edges("test_user", pair, affinities=[0.3])
        assert cg.get_root(pair[0]) == cg.get_root(pair[1])


def _listed(value) -> list[int]:
    """A cell's IDs as one flat list, a scalar's too."""
    return np.atleast_1d(np.asarray(value, dtype=basetypes.NODE_ID)).ravel().tolist()


def _placeholder(cg, node) -> bool:
    """Whether `node`'s segment lies in its chunk's top, held for placeholders."""
    floor = int(cg.get_segment_id_limit(node)) - IdMaker.RESERVED
    return int(node) ^ int(cg.get_chunk_id(node)) > floor


@pytest.mark.usefixtures("no_dumps")
class TestNewIds:
    """An edit's new IDs: placeholders through the build, real ones written."""

    @pytest.mark.timeout(60)
    def test_a_counter_set_back_still_writes_fresh_ids(self, gen_graph):
        """
        i.2: a level 2 chunk's counter set back hands out the IDs an earlier edit
        stored: the one read before the write finds them, the counter is asked again,
        and the edit lands on fresh IDs, the stored rows left as they were.
        """
        cg, sv = _two_objects(gen_graph)
        chunk = cg.get_chunk_id(node_id=cg.get_parent(sv["w"]))
        assert chunk == cg.get_chunk_id(node_id=cg.get_parent(sv["r"]))
        before = int(cg.id_client.get_max_node_id(chunk))
        first = _split(cg, sv["r"], sv["r1"])
        taken = [
            int(n) for n in first.new_lvl2_ids if cg.get_chunk_id(node_id=n) == chunk
        ]
        assert before + 1 in taken
        after = int(cg.id_client.get_max_node_id(chunk))
        cg.id_client._get_ids_range(counter_key(chunk), before - after)
        assert int(cg.id_client.get_max_node_id(chunk)) == before
        held = {node: cg.get_children(np.uint64(node)).tolist() for node in taken}

        second = _split(cg, sv["w"], sv["v"])
        made = [int(n) for n in second.new_lvl2_ids]
        assert made and not set(made) & set(taken)
        assert cg.get_parent(sv["w"]) in made
        assert cg.get_root(sv["w"]) != cg.get_root(sv["v"])
        assert {n: cg.get_children(np.uint64(n)).tolist() for n in taken} == held
        assert cg.get_parent(sv["r"]) in first.new_lvl2_ids

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize("left", ["cells", "roots"])
    def test_a_holder_left_unswapped_fails_the_edit_with_nothing_written(
        self, gen_graph, monkeypatch, left
    ):
        """
        i.1: a holder of a new ID the swap misses, the stated cells or the roots the
        lineage rows and the caller read, reaching storage as a placeholder: the guard
        raises before the write, and the graph reads as before.
        """
        cg, sv = _two_objects(gen_graph)
        parent, root = cg.get_parent(sv["w"]), cg.get_root(sv["w"])
        swap, made = edits.swap_ids, {}

        def missing(cg_, real, also):
            made.update(real)
            if left == "cells":
                return [
                    fastremap.remap(a, real, preserve_missing_labels=True) for a in also
                ]
            return [also[0], *swap(cg_, real, also)[1:]]

        monkeypatch.setattr(edits, "swap_ids", missing)
        with pytest.raises(RuntimeError, match="placeholder IDs left"):
            _split(cg, sv["w"], sv["v"])
        assert made
        assert cg.get_parent(sv["w"]) == parent and cg.get_root(sv["w"]) == root
        assert cg.get_root(sv["v"]) == root
        written = np.array(list(made.values()), dtype=basetypes.NODE_ID)
        assert not cg.client.read_nodes(node_ids=written)

    @pytest.mark.timeout(60)
    def test_an_edit_writes_the_cells_it_built_through_the_id_map(
        self, gen_graph, monkeypatch
    ):
        """
        i.3: a cell the swap changes beyond its IDs, or leaves out: the rows an edit
        writes are those it built on placeholders, each ID through the map, the caller
        gets the real IDs, and storage reads the new nodes back.
        """
        cg, sv = _two_objects(gen_graph)
        swap, seen = edits.swap_ids, {}

        def recorded(cg_, real, also):
            seen["before"], seen["real"] = cache.written_rows(cg_), real
            swapped = swap(cg_, real, also)
            seen["after"] = cache.written_rows(cg_)
            return swapped

        monkeypatch.setattr(edits, "swap_ids", recorded)
        result = _split(cg, sv["w"], sv["v"])
        real = seen["real"]
        assert all(_placeholder(cg, node) for node in real)
        assert not any(_placeholder(cg, node) for node in real.values())
        mapped = {
            (int(real.get(node, node)), time_stamp): {
                column: _listed(
                    fastremap.remap(
                        np.atleast_1d(np.asarray(value, dtype=basetypes.NODE_ID)),
                        real,
                        preserve_missing_labels=True,
                    )
                )
                for column, value in row.items()
            }
            for (node, time_stamp), row in seen["before"].items()
        }
        after = {
            (int(node), time_stamp): {
                column: _listed(value) for column, value in row.items()
            }
            for (node, time_stamp), row in seen["after"].items()
        }
        assert mapped == after
        made = {int(node) for node in real.values()}
        returned = [*result.new_root_ids, *result.new_lvl2_ids]
        assert returned and {int(node) for node in returned} <= made
        child = attributes.Hierarchy.Child
        for (node, _), row in after.items():
            if node in made:
                assert cg.get_children(np.uint64(node)).tolist() == row[child]

    @pytest.mark.timeout(180)
    def test_each_round_takes_its_own_placeholders_and_only_the_last_is_made_real(
        self, gen_graph, monkeypatch
    ):
        """
        i.5: a round of a retry handing out a placeholder an earlier run did, or a run
        the checks fail drawing real IDs: the strict run and the round the checks fail
        keep their placeholders, and only the round that writes draws from a counter.
        """
        cg, sv, unread = _two_rounds(gen_graph)
        opened, drawn = [], []
        spy(monkeypatch, IdMaker, "open_round", opened.append)
        spy(
            monkeypatch,
            IdMaker,
            "real_ids",
            lambda maker, cg_: drawn.append(maker.rounds[-1]),
        )
        checked, rounds = edits._checked, []

        def failing_once(cg_, create_parents, new_roots, *, check):
            if create_parents._repaired:
                rounds.append(create_parents)
                if len(rounds) == 1:
                    raise DamagedHierarchy("met by a repaired run", [unread])
            return checked(cg_, create_parents, new_roots, check=check)

        monkeypatch.setattr(edits, "_checked", failing_once)
        _split(cg, sv["m"], sv["m1"])
        maker = opened[0]
        assert len(opened) == 3 and all(one is maker for one in opened)
        handed = [
            np.concatenate([ids for kept in one.values() for ids in kept])
            for one in maker.rounds
        ]
        assert len(handed) == 3 and all(part.size for part in handed)
        every = np.concatenate(handed)
        assert np.unique(every).size == every.size
        assert len(drawn) == 1 and drawn[0] is maker.rounds[-1]
        assert cg.get_root(sv["m1"]) != cg.get_root(sv["m"]) == cg.get_root(sv["r"])

    @pytest.mark.timeout(60)
    def test_a_dry_run_returns_placeholders_and_calls_no_counter(
        self, gen_graph, monkeypatch
    ):
        """
        i.6: a dry run drawing IDs from a counter, a write it never makes: it returns
        placeholders, which no row holds, and every counter reads as before.
        """
        cg, sv = _two_objects(gen_graph)
        chunk = cg.get_chunk_id(node_id=cg.get_parent(sv["w"]))
        top = cg.get_chunk_id(layer=cg.meta.layer_count)

        def counters():
            return (
                int(cg.id_client.get_max_node_id(chunk)),
                int(cg.id_client.get_max_node_id(top, root_chunk=True)),
            )

        held, root = counters(), cg.get_root(sv["w"])
        drawn = []
        spy(
            monkeypatch,
            type(cg.id_client),
            "create_node_ids",
            lambda *args, **kwargs: drawn.append(args),
        )
        with dry_run_scope():
            result = _split(cg, sv["w"], sv["v"])
        assert not drawn and counters() == held
        returned = [*result.new_root_ids, *result.new_lvl2_ids]
        assert len(result.new_root_ids) == 2 and len(result.new_lvl2_ids) >= 2
        assert all(_placeholder(cg, node) for node in returned)
        nodes = np.array(returned, dtype=basetypes.NODE_ID)
        assert not cg.client.read_nodes(node_ids=nodes)
        assert cg.get_root(sv["w"]) == cg.get_root(sv["v"]) == root


@pytest.mark.usefixtures("no_dumps")
class TestRequestScope:
    """One read cache over an edit's every run, the caller's when one is open."""

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize("opened", [False, True])
    def test_an_edit_reads_through_one_cache_the_caller_s_when_open(
        self, two_apart, monkeypatch, opened
    ):
        """
        i.2: an edit reading its roots past any cache, making a second cache under one
        its caller opened, or leaving its own on the graph.
        """
        cg, sv = two_apart
        client, seen = cg.client, []
        for name in ("_update_root_ids", "_apply"):
            spy(
                monkeypatch,
                MergeOperation,
                name,
                lambda op, **given: seen.append(op.cg.client),
            )
        with request_scope(cg) if opened else contextlib.nullcontext():
            caller = cg.client
            cg.add_edges("test_user", [sv["a0"], sv["a1"]], affinities=[0.3])
        assert isinstance(seen[0], read_scope.CachedClient)
        assert all(one is seen[0] for one in seen)
        assert (seen[0] is caller) is opened
        assert cg.client is client

    @pytest.mark.timeout(180)
    def test_a_repair_round_reads_the_marks_its_rerun_wrote(
        self, gen_graph, monkeypatch
    ):
        """
        i.4: a repair round answered from a root's row as the edit's cache kept it before
        the rerun marked the root invalid, or opening on the first run's new nodes.
        """
        cg, sv, _ = _two_rounds(gen_graph)
        invalid = attributes.Hierarchy.IntegrityStates.INVALID
        marked, rounds = [], []

        def at_mark(cg_, roots, held, time):
            if held is invalid:
                marked.append([int(root) for root in roots])

        def at_round(op, *, operation_id, timestamp, repair=None):
            if repair is not None and repair.retry:
                rounds.append((new_nodes(op.cg).size, _flags(op.cg, marked[0])))

        spy(monkeypatch, operation_module, "mark", at_mark)
        spy(monkeypatch, operation_module.SplitOperation, "_apply", at_round)
        _split(cg, sv["m"], sv["m1"])
        assert marked and rounds
        assert rounds[0] == (0, {root: invalid.value for root in marked[0]})

    @pytest.mark.timeout(120)
    def test_a_root_replaced_before_the_lock_moves_the_edit_to_its_successor(
        self, gen_graph
    ):
        """
        i.7: an edit whose root another edit replaced after the request read it failing
        for the rows its request kept, or writing on the replaced root: it merges onto
        the successor, as an edit with no request scope does.
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=2,
            atomic_chunk_bounds=np.array([1, 1, 1]),
            supervoxels={"a": SV(), "b": SV(seg=1), "c": SV(seg=2)},
        )
        a, b, c = sv["a"], sv["b"], sv["c"]
        other = copy.copy(cg)
        with request_scope(cg):
            cg.get_roots(np.array([a, b], dtype=basetypes.NODE_ID))
            other.add_edges("other_user", [b, c], affinities=[0.3])
            cg.add_edges("test_user", [a, b], affinities=[0.3])
        assert cg.get_root(a) == cg.get_root(b) == cg.get_root(c)

    @pytest.mark.timeout(120)
    def test_a_supervoxel_split_before_the_lock_is_read_under_it(
        self, gen_graph, monkeypatch
    ):
        """
        i.8: an edit whose request read its tree before another edit split a supervoxel
        there and failed, the root left in place: its new node takes the split's parts,
        never the supervoxel they replaced.
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a": SV(), "b": SV(seg=1), "c": SV(seg=2)},
            edges=[("a", "b", 0.5)],
        )
        monkeypatch.setattr(cg.meta, "_ocdbt_seg", True)
        a, b, c = sv["a"], sv["b"], sv["c"]
        parts = [to_label(cg, 1, 0, 0, 0, seg) for seg in (7, 8)]
        other = copy.copy(cg)
        with request_scope(cg):
            root = cg.get_roots(np.array([a, c], dtype=basetypes.NODE_ID))[0]
            with edit_scope(other):
                rows = copy_parents_and_add_lineage(other, 999, {b: parts})
            other.client.write(rows)
            cg.add_edges("test_user", [a, c], affinities=[0.3])
        assert root != cg.get_root(a)
        assert sorted(cg.get_children(cg.get_parent(a))) == sorted([a, c, *parts])


def test_an_error_dump_that_cannot_be_built_never_raises():
    class Unprintable:
        def __str__(self):
            raise ValueError("no text")

    op = SimpleNamespace(source_ids=[1, 2], sink_ids=None)
    assert err_dump.payload_summary(op) == ""
    assert err_dump.build_err_payload(op, "no id", ValueError("x")) == {}
    assert err_dump.dump_err_artifact(NoMetaGraph(), 1, {Unprintable(): 1}) is None


def test_an_error_dump_lands_under_errors_and_reads_back(tmp_path):
    meshes = f"file://{tmp_path}/meshes/graphene_meshes"
    cg = store_graph(f"file://{tmp_path}/ws", meshes)
    payload = {"op_id": 42, "ids": np.array([1, 2], dtype=np.uint64)}
    url = err_dump.dump_err_artifact(cg, 42, payload)
    assert url == f"file://{tmp_path}/meshes/graphene_diagnostics/g1/errors/42.json"
    assert err_dump.read_err_artifact(cg, 42) == {"op_id": 42, "ids": [1, 2]}


@pytest.mark.timeout(30)
def test_a_successful_edit_s_log_row_holds_its_duration(split_then_merge_ops):
    cg, merge_op_id, split_op_id = split_then_merge_ops
    for op_id in (merge_op_id, split_op_id):
        log_record, _ = cg.client.read_log_entry(op_id)
        assert 0 <= int(log_record[attributes.OperationLogs.Duration]) < 600_000


@pytest.mark.timeout(30)
def test_storage_selects_edits_by_their_duration(split_then_merge_ops):
    cg, merge_op_id, split_op_id = split_then_merge_ops
    ids = [merge_op_id, split_op_id]
    kept = cg.client.read_log_entries(operation_ids=ids, min_duration_ms=0)
    assert set(kept) == set(ids)
    assert cg.client.read_log_entries(operation_ids=ids, min_duration_ms=10**9) == {}


#: The least milliseconds a gate takes under `slow_gate`.
_GATE_MS = 150


@pytest.fixture
def slow_gate(monkeypatch):
    """Every gate, a first run's and a repair's own, takes `_GATE_MS` at least."""
    spy(monkeypatch, gate, "check_edit", lambda *_: time.sleep(_GATE_MS / 1000))


@pytest.fixture
def damaged_split(gen_graph, no_dumps):
    """`_two_objects` with a false cx edge the gate alone of a split's first run meets:
    `r`'s level 2 node names `w`'s, of the other object, at layer 3. Returns the graph
    and that split of `m` from `m1`."""
    cg, sv = _two_objects(gen_graph)
    _named(cg, int(cg.get_parent(sv["r"])), 3, int(cg.get_parent(sv["w"])))
    return cg, lambda: _split(cg, sv["m"], sv["m1"])


def _took(cg, operation_id=None) -> dict[str, int]:
    """The times in the log row of `operation_id`, or of the graph's last operation."""
    logs = cg.client.read_log_entries()
    log = logs[max(logs) if operation_id is None else operation_id]
    named = {
        "edit": _LOGS.Duration,
        "gate": _LOGS.GateDuration,
        "repair": _LOGS.RepairDuration,
    }
    return {name: int(log[column]) for name, column in named.items() if column in log}


@pytest.mark.timeout(120)
def test_every_operation_s_log_row_holds_its_own_gate_s_time(connected_pair, slow_gate):
    """
    A gate whose time stays with the operation an undo or a redo runs, or that an edit
    function gets untimed: each edit's row, whichever operation ran it, holds its gate's
    time, within the edit's own, and no repair's.
    """
    cg, sv = connected_pair
    user, a, b = "test_user", sv["a"], sv["b"]
    split = cg.remove_edges(user, source_ids=a, sink_ids=b, mincut=False)
    edits_done = [
        split,
        cg.undo_operation(user, split.operation_id),
        cg.redo_operation(user, split.operation_id),
        merge := cg.add_edges(user, [a, b], affinities=[0.3]),
        cg.undo_operation(user, merge.operation_id),
        cg.redo_operation(user, merge.operation_id),
        cg.remove_edges(
            user,
            source_ids=a,
            sink_ids=b,
            source_coords=[0, 0, 0],
            sink_coords=list(cg.meta.graph_config.CHUNK_SIZE),
            mincut=True,
        ),
    ]
    for done in edits_done:
        took = _took(cg, done.operation_id)
        assert set(took) == {"edit", "gate"}
        assert _GATE_MS <= took["gate"] <= took["edit"]


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "slow, of_the_gate",
    [("the walk", True), ("a partner's edges", True), ("a new node's edges", False)],
)
def test_an_edit_s_gate_time_holds_its_own_work_beside_the_build_and_no_other(
    gen_graph, monkeypatch, slow, of_the_gate
):
    """The gate's work made to look free by moving it into the build, or the build's own
    counted as the gate's; the build asks for its new nodes' edges, gate or no gate."""
    cg, sv = _two_objects(gen_graph)
    owner, name = proof, "edge_file_pairs"
    if slow == "the walk":
        owner, name = gate, "walk_ahead"
    waited = []

    def wait(graph, nodes, *_, **__):
        made = bool(np.isin(nodes, new_nodes(graph)).any())
        if slow == "the walk" or made == (slow == "a new node's edges"):
            waited.append(nodes)
            time.sleep(_GATE_MS / 1000)

    spy(monkeypatch, owner, name, wait)
    _split(cg, sv["m"], sv["m1"])
    took = _took(cg)
    assert waited and _GATE_MS <= took["edit"]
    assert (took["gate"] >= _GATE_MS) == of_the_gate


@pytest.mark.timeout(180)
def test_a_repaired_edit_s_log_row_holds_its_gate_s_and_its_repair_s_time_apart(
    damaged_split, slow_gate
):
    """A repair's own gate counted as the first run's too, or its time running on into
    the write: the two times never overlap, so both fit in the edit's."""
    cg, split = damaged_split
    split()
    took = _took(cg)
    assert set(took) == {"edit", "gate", "repair"}
    assert min(took["gate"], took["repair"]) >= _GATE_MS
    # Each is rounded on its own, so their sum may pass the edit's by one.
    assert took["gate"] + took["repair"] <= took["edit"] + 1


@pytest.mark.timeout(180)
def test_a_repair_of_damage_met_before_the_gate_leaves_no_gate_s_time(
    gen_graph, no_dumps, slow_gate
):
    """The gate of a repair's own run kept as the first run's, which never reached it."""
    cg, sv, _ = _two_rounds(gen_graph)
    _split(cg, sv["m"], sv["m1"])
    took = _took(cg)
    assert set(took) == {"edit", "repair"}
    assert took["repair"] >= _GATE_MS


@pytest.mark.timeout(180)
@pytest.mark.parametrize("repeatable", [True, False])
def test_a_damaged_edit_that_fails_keeps_its_gate_s_time_and_its_repair_s(
    damaged_split, monkeypatch, slow_gate, repeatable
):
    """A failed repair's row without the repair's time, or a repair's time on an edit
    that could not run again, so none started."""

    def refused(*_args, **_named):
        time.sleep(_GATE_MS / 1000)
        raise ValueError("refused")

    cg, split = damaged_split
    monkeypatch.setattr(operation_module, "repair_edit", refused)
    if not repeatable:
        monkeypatch.setattr(SplitOperation, "_repeatable", lambda self: False)
    with pytest.raises(Exception):
        split()
    took = _took(cg)
    assert set(took) == ({"gate", "repair"} if repeatable else {"gate"})
    assert min(took.values()) >= _GATE_MS


class TestGateOff:
    """`PCG_EDIT_GATE_ENABLED` off: no gate, no repair, and no time of either."""

    @pytest.fixture(autouse=True)
    def ran(self, monkeypatch) -> list[str]:
        """Each part of the gate or the repair an edit ran, by name."""
        ran = []
        monkeypatch.setattr(gate, "GATED", False)
        for owner, name in (
            (gate, "check_edit"),
            (gate, "walk_ahead"),
            (operation_module, "judge_involved"),
            (operation_module, "repair_edit"),
        ):
            spy(monkeypatch, owner, name, lambda *_, name=name, **__: ran.append(name))
        return ran

    @pytest.mark.timeout(120)
    def test_damage_the_gate_alone_sees_is_not_looked_for(self, damaged_split, ran):
        cg, split = damaged_split
        split()
        assert ran == []
        assert set(_took(cg)) == {"edit"}

    @pytest.mark.timeout(120)
    def test_damage_the_rebuild_meets_fails_the_edit_with_no_retry(
        self, gen_graph, no_dumps, ran
    ):
        cg, sv, _ = _two_rounds(gen_graph)
        root = int(cg.get_root(sv["m"]))
        with pytest.raises(RuntimeError):
            _split(cg, sv["m"], sv["m1"])
        assert ran == []
        assert int(cg.get_root(sv["m"])) == root == int(cg.get_root(sv["m1"]))
        invalid = attributes.Hierarchy.IntegrityStates.INVALID
        assert _flags(cg, [root]) == {root: invalid.value}
        log = cg.client.read_log_entries()
        status = log[max(log)][_LOGS.Status]
        assert status == _LOGS.StatusCodes.EXCEPTION.value
        assert _took(cg) == {}


@pytest.mark.timeout(30)
def test_an_edit_that_fails_before_its_gate_leaves_no_time_in_its_log_row(
    connected_pair, monkeypatch
):
    cg, sv = connected_pair

    def broken(self, **_kwargs):
        raise ValueError("broken")

    monkeypatch.setattr(SplitOperation, "_apply", broken)
    with pytest.raises(Exception):
        cg.remove_edges("test_user", source_ids=sv["a"], sink_ids=sv["b"], mincut=False)
    assert _took(cg) == {}


def test_an_undo_s_retry_repairs_its_edit_from_the_judging_its_repair_carries(
    monkeypatch,
):
    """The split an undo of a merge runs repairs from the trees the retry judged."""
    seen = {}
    monkeypatch.setattr(
        operation_module, "repair_edit", lambda cg, **named: seen.update(named) or 7
    )
    split = SplitOperation.__new__(SplitOperation)
    split.cg = SimpleNamespace(get_roots=lambda ids, **_: np.zeros(len(ids), np.uint64))
    split.parent_ts = None
    split.removed_edges = np.empty((0, 2), dtype=np.uint64)
    undo = UndoOperation.__new__(UndoOperation)
    undo.applied = split
    repair = Repair(retry=True, scope="judged")
    assert undo._apply(operation_id=1, timestamp=None, repair=repair) == 7
    assert seen["scope"] == "judged"


@pytest.mark.timeout(180)
def test_a_first_run_lineage_finding_leaves_the_repair_to_run(
    gen_graph, no_dumps, monkeypatch
):
    """
    A first run's gate meets stored damage and a `LINEAGE` finding on only that
    run's new roots: the retry judges the stored damage alone, so the repair runs and
    the edit lands. The damage sits in `r`'s level 2 node at layer 3, the layer of the
    node over it that the split's new root lists, where the gate judges it.
    """
    lineage, judge_involved, first = check.lineage, operation_module.judge_involved, []

    def own_roots_too(cg, tree, new, repaired=False):
        found = lineage(cg, tree, new, repaired)
        if repaired:
            return found
        top = cg.meta.layer_count
        return found + [Finding(Damage.LINEAGE, top, tree.nodes[tree.up < 0])]

    def judged(cg, roots, parent_ts, met):
        first.append(met.findings)
        return judge_involved(cg, roots, parent_ts, met)

    monkeypatch.setattr(check, "lineage", own_roots_too)
    monkeypatch.setattr(operation_module, "judge_involved", judged)
    cg, sv = _two_objects(gen_graph)
    node, partner = int(cg.get_parent(sv["r"])), int(cg.get_parent(sv["w"]))
    _named(cg, node, 3, partner)
    _split(cg, sv["m"], sv["m1"])
    assert set(first) == {(Finding(Damage.PARTNER_ELSEWHERE, 3, [node, partner]),)}
    assert cg.get_root(sv["m1"]) != cg.get_root(sv["m"]) == cg.get_root(sv["r"])
