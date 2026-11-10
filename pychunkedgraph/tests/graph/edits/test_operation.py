"""Integration tests for GraphEditOperation and its subclasses.

Tests operation type identification from log records, operation inversion,
undo/redo chain resolution, ID validation, and execute error handling
-- all using real graph operations through the BigTable emulator.
"""

import contextlib
import copy
import time
from math import inf
from types import SimpleNamespace

import fastremap
import numpy as np
import pytest
from kvdbclient import read_scope
from kvdbclient.base import counter_key

from ...helpers import SV, NoMetaGraph, StorageReads, build_graph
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
    PreconditionError,
    PostconditionError,
)


def _build_two_sv_disconnected(gen_graph):
    """2-layer graph, two disconnected SVs in the same chunk."""
    return build_graph(
        gen_graph,
        n_layers=2,
        atomic_chunk_bounds=np.array([1, 1, 1]),
        supervoxels={"a0": SV(), "a1": SV(seg=1)},
    )


def _build_two_sv_connected(gen_graph):
    """2-layer graph, two connected SVs in the same chunk."""
    return build_graph(
        gen_graph,
        n_layers=2,
        atomic_chunk_bounds=np.array([1, 1, 1]),
        supervoxels={"a0": SV(), "a1": SV(seg=1)},
        edges=[("a0", "a1", 0.5)],
    )


def _build_cross_chunk(gen_graph):
    """4-layer graph with cross-chunk edges suitable for MulticutOperation."""
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels={"a0": SV(), "a1": SV(seg=1), "b": SV(x=1)},
        edges=[("a0", "a1", 0.5), ("a0", "b", inf)],
    )
    return cg, sv["a0"], sv["a1"]


# ===========================================================================
# Existing tests (log record types, inversion, undo/redo chain)
# ===========================================================================
class TestOperationFromLogRecord:
    """Test that GraphEditOperation.from_log_record correctly identifies operation types."""

    @pytest.mark.timeout(30)
    def test_merge_log_record_type(self, split_then_merge_ops):
        """MergeOperation should be correctly identified from a real merge log record."""
        cg, merge_op_id, _ = split_then_merge_ops
        log_record, _ = cg.client.read_log_entry(merge_op_id)
        op_type = GraphEditOperation.get_log_record_type(log_record)
        assert op_type is MergeOperation

    @pytest.mark.timeout(30)
    def test_split_log_record_type(self, split_then_merge_ops):
        """SplitOperation should be correctly identified from a real split log record."""
        cg, _, split_op_id = split_then_merge_ops
        log_record, _ = cg.client.read_log_entry(split_op_id)
        op_type = GraphEditOperation.get_log_record_type(log_record)
        assert op_type is SplitOperation

    @pytest.mark.timeout(30)
    def test_merge_from_log_record(self, split_then_merge_ops):
        """from_log_record should return a MergeOperation for a real merge log."""
        cg, merge_op_id, _ = split_then_merge_ops
        log_record, _ = cg.client.read_log_entry(merge_op_id)
        graph_op = GraphEditOperation.from_log_record(cg, log_record)
        assert isinstance(graph_op, MergeOperation)

    @pytest.mark.timeout(30)
    def test_split_from_log_record(self, split_then_merge_ops):
        """from_log_record should return a SplitOperation for a real split log."""
        cg, _, split_op_id = split_then_merge_ops
        log_record, _ = cg.client.read_log_entry(split_op_id)
        graph_op = GraphEditOperation.from_log_record(cg, log_record)
        assert isinstance(graph_op, SplitOperation)

    @pytest.mark.timeout(30)
    def test_unknown_log_record_fails(self, gen_graph):
        """TypeError when encountering a log record with no recognizable operation columns."""
        cg = gen_graph(n_layers=3)
        fake_record = {attributes.OperationLogs.UserID: "test_user"}
        with pytest.raises(TypeError):
            GraphEditOperation.from_log_record(cg, fake_record)


class TestOperationInversion:
    """Test that operation inversion produces the correct inverse type and edges."""

    @pytest.mark.timeout(30)
    def test_invert_merge_produces_split(self, split_then_merge_ops):
        """Inverse of a MergeOperation should be a SplitOperation with matching edges."""
        cg, merge_op_id, _ = split_then_merge_ops
        log_record, _ = cg.client.read_log_entry(merge_op_id)
        merge_op = GraphEditOperation.from_log_record(cg, log_record)
        inverted = merge_op.invert()
        assert isinstance(inverted, SplitOperation)
        assert np.all(np.equal(merge_op.added_edges, inverted.removed_edges))

    @pytest.mark.timeout(30)
    def test_invert_split_produces_merge(self, split_then_merge_ops):
        """Inverse of a SplitOperation should be a MergeOperation with matching edges."""
        cg, _, split_op_id = split_then_merge_ops
        log_record, _ = cg.client.read_log_entry(split_op_id)
        split_op = GraphEditOperation.from_log_record(cg, log_record)
        inverted = split_op.invert()
        assert isinstance(inverted, MergeOperation)
        assert np.all(np.equal(split_op.removed_edges, inverted.added_edges))


class TestUndoRedoChainResolution:
    """Test undo/redo chain resolution through real graph operations."""

    @pytest.mark.timeout(30)
    def test_undo_log_record_type(self, split_then_undo):
        """Undo operation log record should be identified as UndoOperation."""
        cg, _, undo_result = split_then_undo
        log_record, _ = cg.client.read_log_entry(undo_result.operation_id)
        op_type = GraphEditOperation.get_log_record_type(log_record)
        assert op_type is UndoOperation

    @pytest.mark.timeout(30)
    def test_undo_from_log_resolves_correctly(self, split_then_undo):
        """from_log_record on an undo record should resolve the chain to an UndoOperation."""
        cg, split_op_id, undo_result = split_then_undo
        log_record, _ = cg.client.read_log_entry(undo_result.operation_id)
        resolved_op = GraphEditOperation.from_log_record(cg, log_record)
        # Undo of a split -> UndoOperation whose inverse is a MergeOperation
        assert isinstance(resolved_op, UndoOperation)

    @pytest.mark.timeout(30)
    def test_redo_after_undo(self, split_then_undo):
        """Redo of the original split (after undo) should produce a RedoOperation log."""
        cg, split_op_id, undo_result = split_then_undo

        # Redo the original split (which was undone)
        redo_result = cg.redo_operation("test_user", split_op_id)
        assert redo_result.operation_id is not None
        redo_log, _ = cg.client.read_log_entry(redo_result.operation_id)
        resolved_op = GraphEditOperation.from_log_record(cg, redo_log)
        assert isinstance(resolved_op, RedoOperation)

    @pytest.mark.timeout(30)
    def test_undo_redo_chain_prevention(self, split_then_undo):
        """Direct UndoOperation/RedoOperation on undo/redo targets should raise ValueError."""
        cg, _, undo_result = split_then_undo

        # Direct UndoOperation on an undo record should fail
        with pytest.raises(ValueError):
            UndoOperation(
                cg,
                user_id="test_user",
                superseded_operation_id=undo_result.operation_id,
                multicut_as_split=True,
            )

        # Direct RedoOperation on an undo record should also fail
        with pytest.raises(ValueError):
            RedoOperation(
                cg,
                user_id="test_user",
                superseded_operation_id=undo_result.operation_id,
                multicut_as_split=True,
            )


# ===========================================================================
# NEW: Multicut log record type identification (lines 151-153)
# ===========================================================================
class TestGetLogRecordTypeMulticut:
    """Synthetic tests for MulticutOperation identification in get_log_record_type."""

    def test_bbox_only_is_multicut(self):
        """BoundingBoxOffset with no RemovedEdge -> MulticutOperation (line 152-153)."""
        log = {attributes.OperationLogs.BoundingBoxOffset: np.array([10, 10, 10])}
        assert GraphEditOperation.get_log_record_type(log) is MulticutOperation

    def test_removed_edge_with_bbox_multicut_as_split_true(self):
        """RemovedEdge + BoundingBoxOffset + multicut_as_split=True -> SplitOperation (line 150)."""
        log = {
            attributes.OperationLogs.RemovedEdge: np.array([[1, 2]], dtype=np.uint64),
            attributes.OperationLogs.BoundingBoxOffset: np.array([10, 10, 10]),
        }
        assert (
            GraphEditOperation.get_log_record_type(log, multicut_as_split=True)
            is SplitOperation
        )

    def test_removed_edge_with_bbox_multicut_as_split_false(self):
        """RemovedEdge + BoundingBoxOffset + multicut_as_split=False -> MulticutOperation (line 151)."""
        log = {
            attributes.OperationLogs.RemovedEdge: np.array([[1, 2]], dtype=np.uint64),
            attributes.OperationLogs.BoundingBoxOffset: np.array([10, 10, 10]),
        }
        assert (
            GraphEditOperation.get_log_record_type(log, multicut_as_split=False)
            is MulticutOperation
        )

    def test_undo_log_record(self):
        """UndoOperationID in log -> UndoOperation."""
        log = {attributes.OperationLogs.UndoOperationID: np.uint64(42)}
        assert GraphEditOperation.get_log_record_type(log) is UndoOperation

    def test_redo_log_record(self):
        """RedoOperationID in log -> RedoOperation."""
        log = {attributes.OperationLogs.RedoOperationID: np.uint64(42)}
        assert GraphEditOperation.get_log_record_type(log) is RedoOperation

    def test_empty_log_raises_type_error(self):
        """Empty log record should raise TypeError (line 154)."""
        with pytest.raises(TypeError, match="Could not determine"):
            GraphEditOperation.get_log_record_type({})


# ===========================================================================
# NEW: from_log_record MulticutOperation path (lines 235-251)
# ===========================================================================
class TestFromLogRecordMulticutPath:
    """Test from_log_record for the MulticutOperation path with multicut_as_split=False."""

    @pytest.mark.timeout(60)
    def test_multicut_from_log_record(self, gen_graph):
        """A multicut operation's log, read back with multicut_as_split=False,
        should be reconstructed as MulticutOperation (lines 235-249)."""
        cg, sv0, sv1 = _build_cross_chunk(gen_graph)
        source_coords = [[0, 0, 0]]
        sink_coords = [[512, 0, 0]]
        try:
            mc_result = cg.remove_edges(
                "test_user",
                source_ids=sv0,
                sink_ids=sv1,
                source_coords=source_coords,
                sink_coords=sink_coords,
                mincut=True,
            )
        except (PreconditionError, PostconditionError):
            pytest.skip("Multicut not feasible in this small test graph")

        log, _ = cg.client.read_log_entry(mc_result.operation_id)
        op = GraphEditOperation.from_log_record(cg, log, multicut_as_split=False)
        assert isinstance(op, MulticutOperation)

        # With default multicut_as_split=True -> SplitOperation
        op2 = GraphEditOperation.from_log_record(cg, log, multicut_as_split=True)
        assert isinstance(op2, SplitOperation)


# ===========================================================================
# NEW: from_operation_id (lines 278-281)
# ===========================================================================
class TestFromOperationId:
    """Test GraphEditOperation.from_operation_id round-trip."""

    @pytest.mark.timeout(30)
    def test_from_operation_id_merge(self, gen_graph):
        """from_operation_id should reconstruct a MergeOperation."""
        cg, sv = _build_two_sv_disconnected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]
        result = cg.add_edges("test_user", [sv0, sv1], affinities=[0.3])
        op = GraphEditOperation.from_operation_id(cg, result.operation_id)
        assert isinstance(op, MergeOperation)
        # privileged_mode defaults to False
        assert op.privileged_mode is False

    @pytest.mark.timeout(30)
    def test_from_operation_id_privileged(self, gen_graph):
        """from_operation_id with privileged_mode=True should propagate the flag (line 280)."""
        cg, sv = _build_two_sv_disconnected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]
        result = cg.add_edges("test_user", [sv0, sv1], affinities=[0.3])
        op = GraphEditOperation.from_operation_id(
            cg, result.operation_id, privileged_mode=True
        )
        assert op.privileged_mode is True

    @pytest.mark.timeout(30)
    def test_from_operation_id_split(self, gen_graph):
        """from_operation_id should reconstruct a SplitOperation."""
        cg, sv = _build_two_sv_connected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]
        result = cg.remove_edges(
            "test_user", source_ids=sv0, sink_ids=sv1, mincut=False
        )
        op = GraphEditOperation.from_operation_id(cg, result.operation_id)
        assert isinstance(op, SplitOperation)


# ===========================================================================
# NEW: MulticutOperation.invert() (line 974-981)
# ===========================================================================
class TestMulticutInversion:
    """Test MulticutOperation.invert() returns a MergeOperation."""

    @pytest.mark.timeout(30)
    def test_multicut_invert(self, gen_graph):
        """MulticutOperation.invert() -> MergeOperation with removed_edges as added_edges."""
        cg, sv0, sv1 = _build_cross_chunk(gen_graph)
        mc_op = MulticutOperation(
            cg,
            user_id="test_user",
            source_ids=[sv0],
            sink_ids=[sv1],
            source_coords=[[0, 0, 0]],
            sink_coords=[[512, 0, 0]],
            bbox_offset=[240, 240, 24],
            removed_edges=np.array([[sv0, sv1]], dtype=np.uint64),
        )
        inverted = mc_op.invert()
        assert isinstance(inverted, MergeOperation)
        np.testing.assert_array_equal(inverted.added_edges, mc_op.removed_edges)


# ===========================================================================
# NEW: ID validation -- self-loops and overlapping IDs (lines 593-596, 732-733, 871-875)
# ===========================================================================
class TestIDValidation:
    """Test PreconditionError on self-loops and overlapping IDs."""

    @pytest.mark.timeout(30)
    def test_merge_self_loop_raises(self, gen_graph):
        """added_edges where source == sink should raise PreconditionError (line 596)."""
        cg, sv = _build_two_sv_disconnected(gen_graph)
        sv0 = sv["a0"]
        with pytest.raises(PreconditionError, match="self-loop"):
            MergeOperation(
                cg,
                user_id="test_user",
                added_edges=[[sv0, sv0]],
                source_coords=None,
                sink_coords=None,
            )

    @pytest.mark.timeout(30)
    def test_split_self_loop_raises(self, gen_graph):
        """removed_edges where source == sink should raise PreconditionError (line 733)."""
        cg, sv = _build_two_sv_connected(gen_graph)
        sv0 = sv["a0"]
        with pytest.raises(PreconditionError, match="self-loop"):
            SplitOperation(
                cg,
                user_id="test_user",
                removed_edges=[[sv0, sv0]],
                source_coords=None,
                sink_coords=None,
            )


# ===========================================================================
# NEW: Empty coords / affinities normalization (lines 82, 86, 593)
# ===========================================================================
class TestEmptyCoordsAffinities:
    """Empty source/sink coords and affinities should be normalized to None."""

    @pytest.mark.timeout(30)
    def test_empty_source_coords_becomes_none(self, gen_graph):
        """source_coords with size 0 should be stored as None (line 82)."""
        cg, sv = _build_two_sv_disconnected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]
        op = MergeOperation(
            cg,
            user_id="test_user",
            added_edges=[[sv0, sv1]],
            source_coords=np.array([], dtype=np.int64).reshape(0, 3),
            sink_coords=np.array([], dtype=np.int64).reshape(0, 3),
        )
        assert op.source_coords is None
        assert op.sink_coords is None

    @pytest.mark.timeout(30)
    def test_empty_affinities_becomes_none(self, gen_graph):
        """affinities with size 0 should be stored as None (line 593)."""
        cg, sv = _build_two_sv_disconnected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]
        op = MergeOperation(
            cg,
            user_id="test_user",
            added_edges=[[sv0, sv1]],
            source_coords=None,
            sink_coords=None,
            affinities=np.array([], dtype=np.float32),
        )
        assert op.affinities is None


# ===========================================================================
# NEW: Merge / Split preconditions via execute (lines 618, 765)
# ===========================================================================
def _listed(value) -> list[int]:
    """A cell's IDs as one flat list, a scalar's too."""
    return np.atleast_1d(np.asarray(value, dtype=basetypes.NODE_ID)).ravel().tolist()


def _placeholder(cg, node) -> bool:
    """Whether `node`'s segment lies in its chunk's top, held for placeholders."""
    floor = int(cg.get_segment_id_limit(node)) - IdMaker.RESERVED
    return int(node) ^ int(cg.get_chunk_id(node)) > floor


class TestNewIds:
    """An edit's new IDs: placeholders through the build, real ones written."""

    @pytest.fixture(autouse=True)
    def _no_dumps(self, monkeypatch):
        monkeypatch.setattr(err_dump, "dump_err_artifact", lambda *args: None)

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


class TestEditPreconditions:
    """Test precondition errors raised during _apply."""

    @pytest.mark.timeout(30)
    def test_merge_same_segment_raises(self, gen_graph):
        """Merging SVs already in the same root raises PreconditionError (line 618)."""
        cg, sv = _build_two_sv_connected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]
        with pytest.raises(PreconditionError, match="different objects"):
            cg.add_edges("test_user", [sv0, sv1], affinities=[0.3])

    @pytest.mark.timeout(30)
    def test_split_different_roots_raises(self, gen_graph):
        """Splitting SVs from different roots raises PreconditionError (line 765)."""
        cg, sv = _build_two_sv_disconnected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]
        with pytest.raises(PreconditionError, match="same object"):
            cg.remove_edges("test_user", source_ids=sv0, sink_ids=sv1, mincut=False)


# ===========================================================================
# NEW: Undo / Redo via actual operations (lines 1160-1175, 1245-1259, etc.)
# ===========================================================================
class TestUndoRedoExecute:
    """End-to-end undo/redo tests that verify graph state after execute."""

    def _build_connected_cross_chunk(self, gen_graph):
        """Build a 3-layer graph with between-chunk edge -- suitable for split+undo."""
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a": SV(), "b": SV(x=1)},
            edges=[("a", "b", 0.5)],
        )
        return cg, sv["a"], sv["b"]

    @pytest.mark.timeout(60)
    def test_undo_split_restores_root(self, gen_graph):
        """After split + undo, the SVs should share a root again (lines 1160-1175)."""
        cg, sv0, sv1 = self._build_connected_cross_chunk(gen_graph)
        assert cg.get_root(sv0) == cg.get_root(sv1)

        split_result = cg.remove_edges(
            "test_user", source_ids=sv0, sink_ids=sv1, mincut=False
        )
        assert cg.get_root(sv0) != cg.get_root(sv1)

        undo_result = cg.undo_operation("test_user", split_result.operation_id)
        assert cg.get_root(sv0) == cg.get_root(sv1)

    @pytest.mark.timeout(60)
    def test_redo_split_after_undo(self, gen_graph):
        """After split + undo, redo the split directly (lines 1036-1043, 1094-1106)."""
        cg, sv0, sv1 = self._build_connected_cross_chunk(gen_graph)

        split_result = cg.remove_edges(
            "test_user", source_ids=sv0, sink_ids=sv1, mincut=False
        )
        assert cg.get_root(sv0) != cg.get_root(sv1)

        undo_result = cg.undo_operation("test_user", split_result.operation_id)
        assert cg.get_root(sv0) == cg.get_root(sv1)

        # Redo the original split directly
        redo_result = cg.redo_operation("test_user", split_result.operation_id)
        # The redo should succeed and re-apply the split
        assert redo_result.operation_id is not None

    @pytest.mark.timeout(60)
    def test_undo_of_undo_resolves_to_redo(self, gen_graph):
        """Undoing an undo should resolve to a RedoOperation (lines 102-108)."""
        cg, sv0, sv1 = self._build_connected_cross_chunk(gen_graph)
        split_result = cg.remove_edges(
            "test_user", source_ids=sv0, sink_ids=sv1, mincut=False
        )
        undo_result = cg.undo_operation("test_user", split_result.operation_id)

        op = GraphEditOperation.undo_operation(
            cg, user_id="test_user", operation_id=undo_result.operation_id
        )
        assert isinstance(op, RedoOperation)


# ===========================================================================
# NEW: UndoOperation / RedoOperation .invert() (lines 1087, 1228)
# ===========================================================================
class TestUndoRedoInvert:
    """Test invert() on UndoOperation and RedoOperation."""

    @pytest.mark.timeout(60)
    def test_undo_invert_is_redo(self, gen_graph):
        """UndoOperation.invert() -> RedoOperation (line 1228)."""
        cg, sv = _build_two_sv_disconnected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]
        merge_result = cg.add_edges("test_user", [sv0, sv1], affinities=[0.3])

        undo_op = GraphEditOperation.undo_operation(
            cg, user_id="test_user", operation_id=merge_result.operation_id
        )
        assert isinstance(undo_op, UndoOperation)
        inverted = undo_op.invert()
        assert isinstance(inverted, RedoOperation)
        assert inverted.superseded_operation_id == undo_op.superseded_operation_id

    @pytest.mark.timeout(60)
    def test_redo_invert_is_undo(self, gen_graph):
        """RedoOperation.invert() -> UndoOperation (line 1087)."""
        cg, sv = _build_two_sv_disconnected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]
        merge_result = cg.add_edges("test_user", [sv0, sv1], affinities=[0.3])

        redo_op = GraphEditOperation.redo_operation(
            cg, user_id="test_user", operation_id=merge_result.operation_id
        )
        assert isinstance(redo_op, RedoOperation)
        inverted = redo_op.invert()
        assert isinstance(inverted, UndoOperation)
        assert inverted.superseded_operation_id == redo_op.superseded_operation_id


# ===========================================================================
# NEW: UndoOperation / RedoOperation edge attributes (lines 1040-1043, 1172-1175)
# ===========================================================================
class TestUndoRedoEdgeAttributes:
    """Verify that undo/redo operations carry the correct edge attributes."""

    @pytest.mark.timeout(60)
    def test_undo_merge_has_removed_edges(self, gen_graph):
        """Undoing a merge -> inverse is SplitOp -> undo should have removed_edges (line 1175)."""
        cg, sv = _build_two_sv_disconnected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]
        merge_result = cg.add_edges("test_user", [sv0, sv1], affinities=[0.3])

        undo_op = GraphEditOperation.undo_operation(
            cg, user_id="test_user", operation_id=merge_result.operation_id
        )
        assert hasattr(undo_op, "removed_edges")
        assert undo_op.removed_edges.shape[1] == 2

    @pytest.mark.timeout(60)
    def test_undo_split_has_added_edges(self, gen_graph):
        """Undoing a split -> inverse is MergeOp -> undo should have added_edges (line 1173)."""
        cg, sv = _build_two_sv_connected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]
        split_result = cg.remove_edges(
            "test_user", source_ids=sv0, sink_ids=sv1, mincut=False
        )

        undo_op = GraphEditOperation.undo_operation(
            cg, user_id="test_user", operation_id=split_result.operation_id
        )
        assert hasattr(undo_op, "added_edges")
        assert undo_op.added_edges.shape[1] == 2

    @pytest.mark.timeout(60)
    def test_redo_merge_has_added_edges(self, gen_graph):
        """RedoOperation for a merge should have added_edges (line 1040-1041)."""
        cg, sv = _build_two_sv_disconnected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]
        merge_result = cg.add_edges("test_user", [sv0, sv1], affinities=[0.3])

        redo_op = GraphEditOperation.redo_operation(
            cg, user_id="test_user", operation_id=merge_result.operation_id
        )
        assert isinstance(redo_op, RedoOperation)
        assert hasattr(redo_op, "added_edges")
        assert redo_op.added_edges.shape[1] == 2

    @pytest.mark.timeout(60)
    def test_redo_split_has_removed_edges(self, gen_graph):
        """RedoOperation for a split should have removed_edges (line 1042-1043)."""
        cg, sv = _build_two_sv_connected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]
        split_result = cg.remove_edges(
            "test_user", source_ids=sv0, sink_ids=sv1, mincut=False
        )

        redo_op = GraphEditOperation.redo_operation(
            cg, user_id="test_user", operation_id=split_result.operation_id
        )
        assert isinstance(redo_op, RedoOperation)
        assert hasattr(redo_op, "removed_edges")
        assert redo_op.removed_edges.shape[1] == 2


# ===========================================================================
# NEW: Undo / Redo log record type from actual operations
# ===========================================================================
class TestUndoRedoLogRecordTypes:
    """Verify that actual undo/redo operations produce correct log record types."""

    def _build_and_split(self, gen_graph):
        """Build a cross-chunk graph and split it -- suitable for undo/redo."""
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a": SV(), "b": SV(x=1)},
            edges=[("a", "b", 0.5)],
        )
        sv0, sv1 = sv["a"], sv["b"]
        split_result = cg.remove_edges(
            "test_user", source_ids=sv0, sink_ids=sv1, mincut=False
        )
        return cg, sv0, sv1, split_result

    @pytest.mark.timeout(60)
    def test_redo_log_type(self, gen_graph):
        """Redo operation log should be identified as RedoOperation."""
        cg, sv0, sv1, split_result = self._build_and_split(gen_graph)
        undo_result = cg.undo_operation("test_user", split_result.operation_id)

        # Redo the split that was just undone
        redo_result = cg.redo_operation("test_user", split_result.operation_id)
        assert redo_result.operation_id is not None

        log, _ = cg.client.read_log_entry(redo_result.operation_id)
        assert GraphEditOperation.get_log_record_type(log) is RedoOperation


# ===========================================================================
# NEW: execute() error handling -- a failed apply leaves no edit open
# ===========================================================================
class TestExecuteErrorHandling:
    """Test that execute() leaves no edit open on the graph when its apply step fails."""

    @pytest.mark.timeout(30)
    def test_execute_precondition_error_closes_edit(self, gen_graph):
        """Trigger PreconditionError during merge (same-segment merge): no edit stays open."""
        cg, sv = _build_two_sv_connected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]

        # Merging already-connected SVs raises PreconditionError
        with pytest.raises(PreconditionError, match="different objects"):
            cg.add_edges("test_user", [sv0, sv1], affinities=[0.3])

        # After the error no edit is open on the graph: a new one opens
        with edit_scope(cg):
            pass

    @pytest.mark.timeout(30)
    def test_execute_postcondition_error_closes_edit(self, gen_graph):
        """PostconditionError during execute should also leave no edit open."""
        from unittest.mock import patch

        cg, sv = _build_two_sv_disconnected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]

        # Mock _apply to raise PostconditionError
        with patch.object(
            MergeOperation,
            "_apply",
            side_effect=PostconditionError("test postcondition error"),
        ):
            with pytest.raises(PostconditionError, match="test postcondition error"):
                cg.add_edges("test_user", [sv0, sv1], affinities=[0.3])

        with edit_scope(cg):
            pass

    @pytest.mark.timeout(30)
    def test_execute_assertion_error_closes_edit(self, gen_graph):
        """AssertionError/RuntimeError during execute should also leave no edit open."""
        from unittest.mock import patch

        cg, sv = _build_two_sv_disconnected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]

        # Mock _apply to raise RuntimeError; skip the best-effort error-artifact
        # dump (a doomed GCS write to the read-only watershed bucket in tests).
        with patch.object(
            MergeOperation, "_apply", side_effect=RuntimeError("test runtime error")
        ), patch(
            "pychunkedgraph.graph.edits.err_dump.dump_err_artifact", return_value=None
        ):
            with pytest.raises(RuntimeError, match="test runtime error"):
                cg.add_edges("test_user", [sv0, sv1], affinities=[0.3])

        with edit_scope(cg):
            pass

    @pytest.mark.timeout(30)
    def test_a_failed_edit_logs_exception_and_frees_its_roots(self, gen_graph):
        """A failure after locking leaves the graph untouched, so a retry lands."""
        from unittest.mock import patch

        cg, sv = _build_two_sv_disconnected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]
        with patch.object(
            MergeOperation, "_apply", side_effect=ValueError("test failure")
        ), patch.object(err_dump, "dump_err_artifact", return_value=None):
            with pytest.raises(Exception, match="test failure"):
                cg.add_edges("test_user", [sv0, sv1], affinities=[0.3])

        assert cg.get_root(sv0) != cg.get_root(sv1)
        op = cg.client.get_max_operation_id()
        status = cg.client.read_node(op, properties=attributes.OperationLogs.Status)
        assert status[0].value == attributes.OperationLogs.StatusCodes.EXCEPTION.value
        cg.add_edges("test_user", [sv0, sv1], affinities=[0.3])
        assert cg.get_root(sv0) == cg.get_root(sv1)


class TestRequestScope:
    """One read cache over an edit's every run, the caller's when one is open."""

    @pytest.fixture(autouse=True)
    def _no_dumps(self, monkeypatch):
        monkeypatch.setattr(err_dump, "dump_err_artifact", lambda *args: None)

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize("opened", [False, True])
    def test_an_edit_reads_through_one_cache_the_caller_s_when_open(
        self, gen_graph, monkeypatch, opened
    ):
        """
        i.2: an edit reading its roots past any cache, making a second cache under one
        its caller opened, or leaving its own on the graph.
        """
        cg, sv = _build_two_sv_disconnected(gen_graph)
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


# ===========================================================================
# NEW: UndoOperation.execute() edge validation (lines 1245-1267)
# ===========================================================================
class TestUndoEdgeValidation:
    """Test UndoOperation.execute() edge validation logic."""

    def _build_connected_cross_chunk(self, gen_graph):
        """Build a 3-layer graph with between-chunk edge suitable for split+undo."""
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a": SV(), "b": SV(x=1)},
            edges=[("a", "b", 0.5)],
        )
        return cg, sv["a"], sv["b"]

    @pytest.mark.timeout(60)
    def test_undo_split_restores_edges(self, gen_graph):
        """After undo of a split, edges should be active again."""
        cg, sv0, sv1 = self._build_connected_cross_chunk(gen_graph)

        # Verify initially connected
        assert cg.get_root(sv0) == cg.get_root(sv1)

        # Split
        split_result = cg.remove_edges(
            "test_user", source_ids=sv0, sink_ids=sv1, mincut=False
        )
        assert cg.get_root(sv0) != cg.get_root(sv1)

        # Undo the split
        undo_result = cg.undo_operation("test_user", split_result.operation_id)
        assert undo_result.operation_id is not None

        # Edges should be active again -- the SVs share a root
        assert cg.get_root(sv0) == cg.get_root(sv1)

    @pytest.mark.timeout(60)
    def test_undo_merge_via_undo_operation_class(self, gen_graph):
        """UndoOperation on a merge constructs with inverse being SplitOperation."""
        cg, sv = _build_two_sv_disconnected(gen_graph)
        sv0, sv1 = sv["a0"], sv["a1"]

        # Merge
        merge_result = cg.add_edges("test_user", [sv0, sv1], affinities=[0.3])
        assert cg.get_root(sv0) == cg.get_root(sv1)

        # Build the UndoOperation manually to inspect its structure
        undo_op = GraphEditOperation.undo_operation(
            cg, user_id="test_user", operation_id=merge_result.operation_id
        )
        assert isinstance(undo_op, UndoOperation)
        # The inverse of a merge is a split, so removed_edges should be set
        assert hasattr(undo_op, "removed_edges")
        assert undo_op.removed_edges.shape[1] == 2

    @pytest.mark.timeout(60)
    def test_undo_noop_when_split_already_undone(self, gen_graph):
        """UndoOperation.execute() with edges already active returns early (lines 1253-1258)."""
        cg, sv0, sv1 = self._build_connected_cross_chunk(gen_graph)

        # Split
        split_result = cg.remove_edges(
            "test_user", source_ids=sv0, sink_ids=sv1, mincut=False
        )

        # First undo
        undo_result1 = cg.undo_operation("test_user", split_result.operation_id)
        assert cg.get_root(sv0) == cg.get_root(sv1)

        # Second undo of the same split -- the inverse is a MergeOp
        # and since those edges are already active, it should return early
        # (lines 1253-1258: if np.all(a): early return with empty Result)
        undo_result2 = cg.undo_operation("test_user", split_result.operation_id)
        # The early return path returns a Result with operation_id=None and empty arrays
        assert undo_result2.operation_id is None
        assert len(undo_result2.new_root_ids) == 0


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


_LOGS = attributes.OperationLogs
# The least milliseconds a gate takes under `slow_gate`: past the 100 by which an undo of
# a merge reads the graph before it, so the edit before that merge is stored by then.
_GATE_MS = 150


@pytest.fixture
def slow_gate(monkeypatch):
    """Every gate, a first run's and a repair's own, takes `_GATE_MS` at least."""
    spy(monkeypatch, gate, "check_edit", lambda *_: time.sleep(_GATE_MS / 1000))


@pytest.fixture
def damaged_split(gen_graph, monkeypatch):
    """`_two_objects` with a false cx edge the gate alone of a split's first run meets:
    `r`'s level 2 node names `w`'s, of the other object, at layer 3. Returns the graph
    and that split of `m` from `m1`."""
    monkeypatch.setattr(err_dump, "dump_err_artifact", lambda *args: None)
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
    gen_graph, monkeypatch, slow_gate
):
    """The gate of a repair's own run kept as the first run's, which never reached it."""
    monkeypatch.setattr(err_dump, "dump_err_artifact", lambda *args: None)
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
        self, gen_graph, monkeypatch, ran
    ):
        monkeypatch.setattr(err_dump, "dump_err_artifact", lambda *args: None)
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
    undo.inverse_superseded_operation = split
    repair = Repair(retry=True, scope="judged")
    assert undo._apply(operation_id=1, timestamp=None, repair=repair) == 7
    assert seen["scope"] == "judged"


@pytest.mark.timeout(180)
def test_a_first_run_lineage_finding_leaves_the_repair_to_run(gen_graph, monkeypatch):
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
    monkeypatch.setattr(err_dump, "dump_err_artifact", lambda *args: None)
    cg, sv = _two_objects(gen_graph)
    node, partner = int(cg.get_parent(sv["r"])), int(cg.get_parent(sv["w"]))
    _named(cg, node, 3, partner)
    _split(cg, sv["m"], sv["m1"])
    assert set(first) == {(Finding(Damage.PARTNER_ELSEWHERE, 3, [node, partner]),)}
    assert cg.get_root(sv["m1"]) != cg.get_root(sv["m"]) == cg.get_root(sv["r"])
