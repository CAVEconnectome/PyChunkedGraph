# pylint: disable=invalid-name, missing-docstring, too-many-lines, protected-access, broad-exception-raised

import time
from abc import ABC, abstractmethod
from collections import namedtuple
from dataclasses import replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING
from typing import Callable
from typing import Dict
from typing import List
from typing import NamedTuple
from typing import Type
from typing import Tuple
from typing import Union
from typing import Any
from typing import Optional
from typing import Sequence

import numpy as np
from pychunkedgraph import get_logger

from .edits import err_dump
from .edits import locks
from .edits import edits
from .edits import sv_split
from .edits import unfinished
from . import types
from .ocdbt import write_seg_chunks
from .edits.dry_run import is_dry_run
from pychunkedgraph.graph import attributes
from .edges.utils import get_edges_status
from pychunkedgraph.graph import basetypes
from pychunkedgraph.graph import serializers
from .cache import edit_scope, forget, new_nodes, replaced_level2, request_scope
from .cache import state_level2
from .edits.ids import IdMaker
from .edits.cutting import Cut, SvSplitRequired, local_graph, run_multicut
from .exceptions import ListedTwice
from .exceptions import LockingError
from .exceptions import PreconditionError
from .exceptions import PostconditionError
from .edits.repair import gate
from .edits.repair.check import listed_twice_damage
from .edits.repair.exceptions import DamagedHierarchy
from .edits.repair.records import Repair
from .edits.repair.state import States, failure_text, mark, repair_text
from .edits.repair.judging import Met, Scope, judge_involved, sort_findings
from .edits.repair.rebuild import repair_edit
from .utils import get_bounding_box as get_bbox, assert_same_root
from pychunkedgraph.graph import get_valid_timestamp

if TYPE_CHECKING:
    from .chunkedgraph import ChunkedGraph

logger = get_logger(__name__)

#: The most rounds a damaged edit's retry repairs in before its one write: the most
#: any edit of the replay of the unrepaired edits used.
_REPAIR_ROUNDS = 6
#: Edits finish within this of their op time, a known bound nothing enforces.
MAX_EDIT_AGE = timedelta(minutes=21)


class _Finishing(NamedTuple):
    """What the write that finishes a dead edit does beside an edit's own: send its
    message, and replace the new roots an earlier try landed."""

    publish: Callable
    landed: np.ndarray


def _log_edit_done(edit: "GraphEditOperation", result, elapsed: float) -> None:
    """One line: the edit's table, ID and type, its roots before and after, its time."""
    kind = type(edit).__name__.removesuffix("Operation").lower()
    old = ",".join(map(str, result.old_root_ids))
    new = ",".join(map(str, result.new_root_ids))
    named = f"{edit.cg.graph_id} {result.operation_id} {kind}"
    logger.note(f"{named} {old} -> {new} {elapsed:.2f}s")


class GraphEditOperation(ABC):
    __slots__ = [
        "cg",
        "user_id",
        "source_coords",
        "sink_coords",
        "parent_ts",
        "privileged_mode",
        "_repaired",
        "_ids",
        "_log_created",
        "_gate_s",
        "_repair_started",
        "_repair_ended",
        "_replay_held",
        "_finishing",
    ]
    #: `new_lvl2_ids` is what the edit's message hands the mesh worker to climb from: its
    #: new level 2 nodes, and one it kept under each node it made over kept children.
    Result = namedtuple(
        "Result",
        ["operation_id", "new_root_ids", "new_lvl2_ids", "old_root_ids", "seg_bbox"],
        defaults=(None,),
    )

    def __init__(
        self,
        cg: "ChunkedGraph",
        *,
        user_id: str,
        source_coords: Optional[Sequence[Sequence[int]]] = None,
        sink_coords: Optional[Sequence[Sequence[int]]] = None,
    ) -> None:
        super().__init__()
        self.cg = cg
        self.user_id = user_id
        self.source_coords = None
        self.sink_coords = None
        # `parent_ts` is the timestamp to get parents/roots
        # after an operation fails while persisting changes.
        # When that happens, parents/roots before the operation must be used to fix it.
        # it is passed as an argument to `GraphEditOperation.execute()`
        self.parent_ts = None
        # `privileged_mode` if True, override locking.
        # This is intended to be used in extremely rare cases to fix errors
        # caused by failed writes.
        self.privileged_mode = False
        # What the first run met and the retry left out, once the retry let this edit
        # through: the text of its log row's exception column, empty for an edit that
        # met no damage.
        self._repaired = ""
        # The operation's maker of new IDs: each run takes placeholders from it, its
        # sequence running on across runs, and a writing `finish` makes the last run's real.
        self._ids = IdMaker()
        # The monotonic clock when this run wrote its log row, the start of its duration.
        self._log_created = None
        # The seconds the first run's gate took; None when it did not run.
        self._gate_s = None
        # The monotonic clock when a repair started, and when it let the edit through.
        self._repair_started = None
        self._repair_ended = None
        # The roots a replay's repair held, which the write that died left locked for good.
        self._replay_held = types.empty_1d
        # Set by `finish` on the edit it runs again.
        self._finishing: Optional[_Finishing] = None

        if source_coords is not None:
            self.source_coords = np.atleast_2d(source_coords).astype(
                basetypes.COORDINATES
            )
            if self.source_coords.size == 0:
                self.source_coords = None
        if sink_coords is not None:
            self.sink_coords = np.atleast_2d(sink_coords).astype(basetypes.COORDINATES)
            if self.sink_coords.size == 0:
                self.sink_coords = None

    @classmethod
    def _resolve_undo_chain(
        cls,
        cg: "ChunkedGraph",
        *,
        user_id: str,
        operation_id: np.uint64,
        is_undo: bool,
        multicut_as_split: bool,
    ):
        log_record, _ = cg.client.read_log_entry(operation_id)
        log_record_type = cls.get_log_record_type(log_record)

        while log_record_type in (RedoOperation, UndoOperation):
            if log_record_type is RedoOperation:
                operation_id = log_record[attributes.OperationLogs.RedoOperationID]
            else:
                is_undo = not is_undo
                operation_id = log_record[attributes.OperationLogs.UndoOperationID]
            log_record, _ = cg.client.read_log_entry(operation_id)
            log_record_type = cls.get_log_record_type(log_record)

        if is_undo:
            return UndoOperation(
                cg,
                user_id=user_id,
                superseded_operation_id=operation_id,
                multicut_as_split=multicut_as_split,
            )
        else:
            return RedoOperation(
                cg,
                user_id=user_id,
                superseded_operation_id=operation_id,
                multicut_as_split=multicut_as_split,
            )

    @staticmethod
    def get_log_record_type(
        log_record: Dict[attributes._Attribute, Union[np.ndarray, np.number]],
        *,
        multicut_as_split=True,
    ) -> Type["GraphEditOperation"]:
        """Guesses the type of GraphEditOperation given a log record dictionary.
        :param log_record: log record dictionary
        :type log_record: Dict[attributes._Attribute, Union[np.ndarray, np.number]]
        :param multicut_as_split: If true, treat MulticutOperation as SplitOperation

        :return: The type of the matching GraphEditOperation subclass
        :rtype: Type["GraphEditOperation"]
        """
        if attributes.OperationLogs.UndoOperationID in log_record:
            return UndoOperation
        if attributes.OperationLogs.RedoOperationID in log_record:
            return RedoOperation
        if attributes.OperationLogs.AddedEdge in log_record:
            return MergeOperation
        if attributes.OperationLogs.RemovedEdge in log_record:
            if (
                multicut_as_split
                or attributes.OperationLogs.BoundingBoxOffset not in log_record
            ):
                return SplitOperation
            return MulticutOperation
        if attributes.OperationLogs.BoundingBoxOffset in log_record:
            return MulticutOperation
        raise TypeError("Could not determine graph operation type.")

    @classmethod
    def from_log_record(
        cls,
        cg: "ChunkedGraph",
        log_record: Dict[attributes._Attribute, Union[np.ndarray, np.number]],
        *,
        multicut_as_split: bool = True,
    ) -> "GraphEditOperation":
        """Generates the correct GraphEditOperation given a log record dictionary.
        :param cg: The "ChunkedGraph" instance
        :type cg: "ChunkedGraph"
        :param log_record: log record dictionary
        :type log_record: Dict[attributes._Attribute, Union[np.ndarray, np.number]]
        :param multicut_as_split: If true, don't recalculate MultiCutOperation, just
            use the resulting removed edges and generate SplitOperation instead (faster).
        :type multicut_as_split: bool

        :return: The matching GraphEditOperation subclass
        :rtype: "GraphEditOperation"
        """

        def _optional(column):
            try:
                return log_record[column]
            except KeyError:
                return None

        log_record_type = cls.get_log_record_type(
            log_record, multicut_as_split=multicut_as_split
        )
        user_id = log_record[attributes.OperationLogs.UserID]

        if log_record_type is UndoOperation:
            superseded_operation_id = log_record[
                attributes.OperationLogs.UndoOperationID
            ]
            return cls.undo_operation(
                cg,
                user_id=user_id,
                operation_id=superseded_operation_id,
                multicut_as_split=multicut_as_split,
            )

        if log_record_type is RedoOperation:
            superseded_operation_id = log_record[
                attributes.OperationLogs.RedoOperationID
            ]
            return cls.redo_operation(
                cg,
                user_id=user_id,
                operation_id=superseded_operation_id,
                multicut_as_split=multicut_as_split,
            )

        source_coords = _optional(attributes.OperationLogs.SourceCoordinate)
        sink_coords = _optional(attributes.OperationLogs.SinkCoordinate)

        if log_record_type is MergeOperation:
            added_edges = log_record[attributes.OperationLogs.AddedEdge]
            affinities = _optional(attributes.OperationLogs.Affinity)
            return MergeOperation(
                cg,
                user_id=user_id,
                source_coords=source_coords,
                sink_coords=sink_coords,
                added_edges=added_edges,
                affinities=affinities,
            )

        if log_record_type is SplitOperation:
            removed_edges = log_record[attributes.OperationLogs.RemovedEdge]
            return SplitOperation(
                cg,
                user_id=user_id,
                source_coords=source_coords,
                sink_coords=sink_coords,
                removed_edges=removed_edges,
            )

        if log_record_type is MulticutOperation:
            bbox_offset = log_record[attributes.OperationLogs.BoundingBoxOffset]
            source_ids = log_record[attributes.OperationLogs.SourceID]
            sink_ids = log_record[attributes.OperationLogs.SinkID]
            removed_edges = log_record[attributes.OperationLogs.RemovedEdge]
            return MulticutOperation(
                cg,
                user_id=user_id,
                source_coords=source_coords,
                sink_coords=sink_coords,
                bbox_offset=bbox_offset,
                source_ids=source_ids,
                sink_ids=sink_ids,
                removed_edges=removed_edges,
            )

        raise TypeError("Could not determine graph operation type.")

    @classmethod
    def from_operation_id(
        cls,
        cg: "ChunkedGraph",
        operation_id: np.uint64,
        *,
        multicut_as_split: bool = True,
        privileged_mode: Optional[bool] = False,
    ):
        """Generates the correct GraphEditOperation given a operation ID.
        :param cg: The "ChunkedGraph" instance
        :type cg: "ChunkedGraph"
        :param operation_id: The operation ID
        :type operation_id: np.uint64
        :param multicut_as_split: If true, don't recalculate MultiCutOperation, just
            use the resulting removed edges and generate SplitOperation instead (faster).
        :type multicut_as_split: bool

        `privileged_mode` if True, override locking.
        This is intended to be used in extremely rare cases to fix errors
        caused by failed writes.

        :return: The matching GraphEditOperation subclass
        :rtype: "GraphEditOperation"
        """
        log, _ = cg.client.read_log_entry(operation_id)
        operation = cls.from_log_record(cg, log, multicut_as_split=multicut_as_split)
        operation.privileged_mode = privileged_mode
        return operation

    @classmethod
    def undo_operation(
        cls,
        cg: "ChunkedGraph",
        *,
        user_id: str,
        operation_id: np.uint64,
        multicut_as_split: bool = True,
    ) -> Union["UndoOperation", "RedoOperation"]:
        """Create a GraphEditOperation that, if executed, would undo the changes introduced by
            operation_id.

        NOTE: If operation_id is an UndoOperation, this function might return an instance of
              RedoOperation instead (depending on how the Undo/Redo chain unrolls)

        :param cg: The "ChunkedGraph" instance
        :type cg: "ChunkedGraph"
        :param user_id: User that should be associated with this undo operation
        :type user_id: str
        :param operation_id: The operation ID to be undone
        :type operation_id: np.uint64
        :param multicut_as_split: If true, don't recalculate MultiCutOperation, just
            use the resulting removed edges and generate SplitOperation instead (faster).
        :type multicut_as_split: bool

        :return: A GraphEditOperation that, if executed, will undo the change introduced by
            operation_id.
        :rtype: Union["UndoOperation", "RedoOperation"]
        """
        return cls._resolve_undo_chain(
            cg,
            user_id=user_id,
            operation_id=operation_id,
            is_undo=True,
            multicut_as_split=multicut_as_split,
        )

    @classmethod
    def redo_operation(
        cls,
        cg: "ChunkedGraph",
        *,
        user_id: str,
        operation_id: np.uint64,
        multicut_as_split=True,
    ) -> Union["UndoOperation", "RedoOperation"]:
        """Create a GraphEditOperation that, if executed, would redo the changes introduced by
            operation_id.

        NOTE: If operation_id is an UndoOperation, this function might return an instance of
              UndoOperation instead (depending on how the Undo/Redo chain unrolls)

        :param cg: The "ChunkedGraph" instance
        :type cg: "ChunkedGraph"
        :param user_id: User that should be associated with this redo operation
        :type user_id: str
        :param operation_id: The operation ID to be redone
        :type operation_id: np.uint64
        :param multicut_as_split: If true, don't recalculate MultiCutOperation, just
            use the resulting removed edges and generate SplitOperation instead (faster).
        :type multicut_as_split: bool

        :return: A GraphEditOperation that, if executed, will redo the changes introduced by
            operation_id.
        :rtype: Union["UndoOperation", "RedoOperation"]
        """
        return cls._resolve_undo_chain(
            cg,
            user_id=user_id,
            operation_id=operation_id,
            is_undo=False,
            multicut_as_split=multicut_as_split,
        )

    @abstractmethod
    def _update_root_ids(self) -> np.ndarray:
        """Retrieves and validates the most recent root IDs affected by this GraphEditOperation.
        :return: New most recent root IDs
        :rtype: np.ndarray
        """

    @abstractmethod
    def _sides(self) -> Tuple[np.ndarray, np.ndarray]:
        """The supervoxels this edit joins to, or parts from, each other."""

    def _is_made(self) -> bool:
        """Whether its sides already are as this edit asks, by their roots now; never for
        an undo, whose own run answers it."""
        return False

    @abstractmethod
    def _apply(
        self, *, operation_id, timestamp, repair: Repair | None = None
    ) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        """Initiates the graph operation calculation, strict in an edit's first run, and
        with `repair` in the retry that damage the first run met starts.
        :return: New root IDs, new Lvl2 node IDs, and affected records
        :rtype: Tuple[np.ndarray, np.ndarray, List[Any]]
        """

    def _repeatable(self) -> bool:
        """
        Whether `_apply` can run once more, as the retry of a damaged first run: not with
        the gate off, which turns the repair off with it, not for a dry run, which holds
        no lock, not in stitch mode, which no check of the whole tree follows, nor once
        it wrote a supervoxel split, which no retry can repeat.
        """
        if not gate.GATED or is_dry_run() or getattr(self, "stitch_mode", False):
            return False
        return not getattr(self, "seg_bboxes", None)

    def _apply_scoped(
        self, lock: locks.RootLock, timestamp: datetime, *, repair: Repair | None = None
    ) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        """
        One run of `_apply` in an edit scope of its own, a round of the operation's maker
        of new IDs, its failure dumped and raised as the edit's. A run lets the
        `DamagedHierarchy` it met out undumped, its `created` holding the run's new IDs
        and its `level2` the stored nodes it was replacing,
        whichever check raised it: the strict first run's for `execute` to send down the
        one path every damage failure takes, a round's for `_rerun` to judge.
        `repair.retry` tells a round from the first run, whose gate's seconds the
        operation keeps. A supervoxel two level 2 nodes list is such damage, wherever a
        reader meets it, when an edit replaced one of the two.
        """
        retry = repair is not None and repair.retry
        try:
            with edit_scope(self.cg, ids=self._ids) as edit:
                try:
                    if repair is None:
                        return self._apply(
                            operation_id=lock.operation_id, timestamp=timestamp
                        )
                    return self._apply(
                        operation_id=lock.operation_id,
                        timestamp=timestamp,
                        repair=repair,
                    )
                except (DamagedHierarchy, ListedTwice) as err:
                    # The edit's record of what it created and replaces ends with its
                    # scope.
                    err.created = frozenset(new_nodes(self.cg).tolist())
                    err.level2 = replaced_level2(self.cg)
                    raise
                finally:
                    if not retry:
                        self._gate_s = edit.gate_s
        except PreconditionError as err:
            raise PreconditionError(err) from err
        except PostconditionError as err:
            raise PostconditionError(err) from err
        except (AssertionError, RuntimeError) as err:
            if isinstance(err, DamagedHierarchy):
                raise
            self._dump(lock, err)
            raise RuntimeError(err) from err
        except Exception as err:
            if isinstance(err, ListedTwice):
                damaged = listed_twice_damage(self.cg, err, self.parent_ts)
                if damaged is not None:
                    raise damaged from err
            if retry and isinstance(err, LockingError):
                # A tree the repair would take from is another edit's, as `_judge_held` says.
                raise
            self._dump(lock, err)
            if not retry:
                # A retry's failure is written once, with what the repair did.
                self._persist_failure(lock, timestamp, repr(err))
            raise Exception(err) from err

    def _dump(self, lock: locks.RootLock, err: Exception, final: bool = True) -> None:
        """Dump `err`, this edit's failure being handled, and log it when `final`."""
        dump_url = err_dump.dump_err_artifact(
            self.cg,
            lock.operation_id,
            err_dump.build_err_payload(self, lock.operation_id, err),
        )
        if final:
            logger.error(
                f"<{lock.operation_id}> {type(self).__name__} failed: "
                f"{type(err).__name__}: {err}"
                f"{err_dump.payload_summary(self)} dump={dump_url}"
            )

    def _timing_row(self, operation_id, *, succeeded: bool) -> list[Any]:
        """The log row's timing cells, in whole milliseconds: the first run's gate when
        it ran, the repair, up to now while it runs, when one started, and, on a row that
        `succeeded`, the edit since this run wrote the row. Empty when none is due."""
        logs, now, took = attributes.OperationLogs, time.monotonic(), {}
        if succeeded and self._log_created is not None:
            took[logs.Duration] = now - self._log_created
        if self._gate_s is not None:
            took[logs.GateDuration] = self._gate_s
        if self._repair_started is not None:
            ended = now if self._repair_ended is None else self._repair_ended
            took[logs.RepairDuration] = ended - self._repair_started
        if not took:
            return []
        cells = {column: np.uint64(round(s * 1000)) for column, s in took.items()}
        row_key = serializers.serialize_uint64(operation_id)
        return [self.cg.client.mutate_row(row_key, cells)]

    def _persist_failure(
        self, lock: locks.RootLock, timestamp: datetime, text: str
    ) -> None:
        """Write the edit's log row as failed, `text` in its exception column, with the
        time its gate and its repair took."""
        failed = self._create_log_record(
            operation_id=lock.operation_id,
            new_root_ids=types.empty_1d,
            timestamp=None,
            operation_ts=timestamp,
            status=attributes.OperationLogs.StatusCodes.EXCEPTION.value,
            exception=text,
        )
        timing = self._timing_row(lock.operation_id, succeeded=False)
        self._persist_rows([failed, *timing])

    def _rerun(
        self,
        lock: locks.RootLock,
        timestamp: datetime,
        found: DamagedHierarchy,
        repair: Repair | None,
    ) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        """
        The one path of an edit whose first run met damage, whichever check raised it:
        its roots marked invalid and the damage `found` dumped. An edit its first run
        left unable to run again, as a multicut that wrote its supervoxel split, ends with
        no retry; otherwise the root locks are renewed and the retry repairs in at most
        `_REPAIR_ROUNDS` rounds. Each round judges every tree involved along the edit's
        path and what the runs met so far, `Met`, holding them all, `_judge_held`; then its
        run replaces each damaged node with the edit applied, writing nothing. A run that
        returns is the edit's; one raising damage with stored findings not met before, each
        of a kind a sort can prove, starts the next round with them added, which ends as
        the run did when its judging finds nothing new. What `_judge_held` refuses, any
        other raise, a raise with no such findings, or the last round's fails the edit,
        nothing of it written. What fails from here is the edit's last failure:
        `_fail_damaged` records it, with the last round's `repair`.
        """
        again = self._repeatable()
        if again:
            # The repair's time counts from here: the marks and the dump are part of it.
            self._repair_started = time.monotonic()
        # A replay locked nothing.
        roots = lock.root_ids if lock.privileged_mode else lock.locked_root_ids
        self._persist_rows(mark(self.cg, roots, States.INVALID, timestamp))
        self._dump(lock, found, final=not again)
        try:
            if not again:
                raise RuntimeError(found) from found
            if lock.privileged_mode:
                lock.hold(roots)
            elif not self.cg.client.renew_locks(roots, lock.operation_id):
                raise LockingError("Could not renew locks before the retry.")
            # What the first run read of a tree beside its own can be half of a write.
            forget(self.cg)
            met = Met(self.cg, found, self.parent_ts)
            raised, beside = found, []
            for number in range(1, _REPAIR_ROUNDS + 1):
                scope, locked = self._judge_held(lock, roots, met, timestamp)
                if not met.judged(scope):
                    self._dump(lock, raised)
                    raise RuntimeError(raised) from raised
                beside = beside + locked
                repair = Repair(retry=True, beside=beside, scope=scope)
                try:
                    applied = self._apply_scoped(lock, timestamp, repair=repair)
                except DamagedHierarchy as damaged:
                    raised = damaged
                    if not met.raised(damaged) or number == _REPAIR_ROUNDS:
                        # An operation has one dump object: the ending raise's.
                        self._dump(lock, damaged)
                        raise RuntimeError(damaged) from damaged
                    continue
                self._repaired = repair_text(found, repair)
                self._repair_ended = time.monotonic()
                if lock.privileged_mode:
                    self._replay_held = lock.locked_root_ids
                return applied
        except Exception as err:
            self._fail_damaged(lock, roots, timestamp, found, repair, err)
            raise

    def _rebuilt(
        self,
        operation_id,
        timestamp: datetime,
        repair: Repair,
        *,
        added: np.ndarray = types.empty_2d,
        removed: np.ndarray = types.empty_2d,
    ) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        """The retry's repair of the damaged nodes, the edit's pairs `added` or `removed`."""
        return repair_edit(
            self.cg,
            scope=repair.scope,
            added=added,
            removed=removed,
            operation_id=operation_id,
            time_stamp=timestamp,
            parent_ts=self.parent_ts,
            repair=repair,
            check=gate.check_edit,
        )

    def _judge_held(
        self, lock: locks.RootLock, roots: np.ndarray, met: Met, timestamp: datetime
    ) -> Tuple[Scope, List[int]]:
        """
        A round's judging of every tree involved, `lock` holding each of them, and the
        roots newly locked for it. A judging that leads to a root not held locks it and is
        made again from storage: what is read of a tree before its lock can be half of
        another edit's write. A finding not proved sure fails the edit with no further
        repair. So does a node of these trees made or changed at `timestamp`, the edit's
        time, or later: its cells would hide those the edit writes there.
        """
        beside = []
        while True:
            scope = judge_involved(self.cg, roots, self.parent_ts, met)
            sure, unsure = sort_findings(self.cg, scope, self.parent_ts)
            if unsure or not sure:
                unproved = DamagedHierarchy(
                    "damage the judging could not prove sure; no repair runs",
                    unsure or scope.findings,
                )
                raise RuntimeError(unproved) from unproved
            left = np.setdiff1d(scope.roots, lock.locked_root_ids)
            if left.size == 0:
                break
            lock.hold(left)
            beside += left.tolist()
            forget(self.cg)
            met.ask_anew()
        # A node with no children cell has no time: old damage, as no write still lands on
        # a tree held.
        children = self.cg.client.read_nodes(
            node_ids=scope.path, properties=attributes.Hierarchy.Child
        )
        if any(
            cells and cells[0].timestamp >= timestamp for cells in children.values()
        ):
            raise LockingError("A tree to repair changed after this edit began.")
        return replace(scope, findings=sure), beside

    def _fail_damaged(
        self,
        lock: locks.RootLock,
        roots: np.ndarray,
        timestamp: datetime,
        found: DamagedHierarchy,
        repair: Repair | None,
        err: Exception,
    ) -> None:
        """
        Record the last failure of an edit that met damage under its own `roots`: its log
        row as failed, the text saying what the first run met, what the retry's `repair`
        did and what failed; then `roots` as repair attempted when `repair`, the retry's,
        is given at all.
        """
        text = failure_text(self.cg, roots, found, repair, err.__cause__ or err)
        self._persist_failure(lock, timestamp, text)
        if repair is not None:
            self._persist_rows(mark(self.cg, roots, States.REPAIR_ATTEMPTED, timestamp))

    @abstractmethod
    def _create_log_record(
        self,
        *,
        operation_id,
        timestamp,
        operation_ts,
        new_root_ids,
        status=1,
        exception="",
    ) -> Any:
        """Creates a log record with all necessary information to replay the current
            GraphEditOperation
        :return: Bigtable row containing the log record
        :rtype: row mutation object
        """

    @abstractmethod
    def invert(self) -> "GraphEditOperation":
        """Creates a GraphEditOperation that would cancel out changes introduced by the current
            GraphEditOperation
        :return: The inverse of GraphEditOperation
        :rtype: GraphEditOperation
        """

    def execute_past_dead(self) -> "GraphEditOperation.Result":
        """
        Execute this edit, finishing first each edit whose process died in its write and
        left an object of this one locked for good. When what this edit asks is made by
        then, as for the same edit asked again, its result is the finished edit's, with no
        level 2 nodes, as that one's message is sent.
        """
        try:
            return self.execute()
        except Exception:
            # A run that wrote its log row held its objects, so no dead edit did.
            finished = self._finish_dead() if self._log_created is None else None
            if finished is None:
                raise
        if self._is_made():
            return finished._replace(new_lvl2_ids=types.empty_1d)
        return self.execute()

    def _finish_dead(self) -> Optional["GraphEditOperation.Result"]:
        """
        Finish the edits whose processes died holding objects of this one; the last one's
        result. None with no such edit, for a graph object that has nobody to tell what is
        made of one, and where a damaged edit is not run again either.

        One that is not finished, by this process or another, refuses this edit and says
        so; what failed is for the log alone.
        """
        publish = self.cg.publish_finished
        if publish is None or not self._repeatable():
            return None
        # What this edit kept can be from before the one that holds its objects.
        forget(self.cg)
        roots = self.cg.get_whole_roots(np.concatenate(self._sides()))
        roots, finished = np.unique(roots[roots != 0]), None
        for dead in unfinished.dead_holders(self.cg, roots):
            try:
                finished = self.finish(self.cg, dead, publish)
            except Exception:
                logger.exception(
                    f"finishing operation {dead}, dead in its write, failed"
                )
                finished = None
            if finished is None:
                raise LockingError(unfinished.told(dead))
            for root in roots:
                # One its repair held beside its own objects can stand as it was.
                self.cg.client.unlock_indefinitely_locked_root(root, dead)
            forget(self.cg)
        return finished

    @classmethod
    def finish(
        cls, cg: "ChunkedGraph", operation_id: np.uint64, publish: Callable
    ) -> Optional["GraphEditOperation.Result"]:
        """
        Finish the edit `operation_id`, whose process died in its write, for the next edit
        that meets its locks. It runs once more on the graph as of just before it, judged
        and repaired as any edit, and writes at the present time, above every cell it and
        any try left. One whose write never began is only released, and one that ended is
        left as it is.

        None when another process tries it, or did a short while ago, and for one that
        ever began a supervoxel split: this run would split what that split.

        `publish(user_id, result)` sends its message, before the log row that opens its
        objects is written. New roots that did land are replaced by this run's; one that
        an edit of an earlier version, which took it for whole, replaced since fails the
        call.
        """
        operation_id, logs = np.uint64(operation_id), attributes.OperationLogs
        columns = [*logs.all(), attributes.Concurrency.IndefiniteLock]
        row = cg.client.read_node(operation_id, properties=columns)
        if unfinished.has_ended(cg, operation_id):
            none = types.empty_1d
            return cls.Result(operation_id, row[logs.RootID][0].value, none, none)
        if unfinished.began_split(cg, operation_id):
            return None
        if not unfinished.claim(cg, operation_id, row):
            return None
        return cls._finish_claimed(cg, operation_id, publish, row)

    @classmethod
    def _finish_claimed(
        cls, cg, operation_id, publish, row
    ) -> "GraphEditOperation.Result":
        """`finish`, once no other process can: the cells of its log row are in `row`."""
        logs = attributes.OperationLogs
        log = {column: cells[0].value for column, cells in row.items()}
        # A redo cuts the pairs its multicut cut, as `ChunkedGraph.redo_operation` does.
        operation = cls.from_log_record(
            cg, log, multicut_as_split=logs.RedoOperationID in log
        )
        operation.privileged_mode = True
        # Each try logs its own time; the first is the edit's.
        before = row[logs.OperationTimeStamp][-1].value - timedelta(milliseconds=1)
        old_roots = np.unique(
            cg.get_roots(
                np.concatenate(operation._sides()), assert_roots=True, time_stamp=before
            )
        )
        landed = types.empty_1d
        result = cls.Result(operation_id, log[logs.RootID], landed, old_roots)
        # It writes once it holds them all, and lets go of one once it has written.
        if unfinished.held_by(cg, old_roots, operation_id).all():
            landed = unfinished.landed_roots(cg, operation_id, old_roots)
            operation._finishing = _Finishing(publish, landed)
            result = operation.execute(operation_id=operation_id, parent_ts=before)
        for root in np.unique([*old_roots, *landed, *operation._replay_held]):
            cg.client.unlock_root(root, operation_id)
            cg.client.unlock_indefinitely_locked_root(root, operation_id)
        return result

    def execute(
        self, *, operation_id=None, parent_ts=None, override_ts=None
    ) -> "GraphEditOperation.Result":
        """
        Executes current GraphEditOperation:
        * Calls the subclass's _update_root_ids method
        * Locks root IDs normally
        * Calls the subclass's _apply method, strict; damage it meets, in an edit that
          can run again, renews the root locks and runs _apply once more as a rebuild
          of the locked trees with the edit applied, written once the gate passes it
        * Calls the subclass's _create_log_record method
        * Lock roots indefinitely to prevent corruption in case persisting changes fails
          Such an edit is finished by the next one on its roots, `execute_past_dead`.
        * Persist changes
        * Release indefinite locks
        * Releases normal root ID lock

        `parent_ts` is the timestamp to get parents/roots
        for normal edits it is None, which means latest parents/roots
        But after an operation fails while persisting changes,
        parents/roots before the operation must be used to fix it.
        `override_ts` can be used to preserve proper timestamp in such cases.

        The whole run reads through one `request_scope` on the graph object, a Flask
        handler's when one is open, so the roots `_update_root_ids` reads are read once
        for every run and round of the edit.
        """
        self.parent_ts = parent_ts
        t_edit_start = time.time()
        with request_scope(self.cg):
            root_ids = self._update_root_ids()
            # The lock judges its roots from storage, so a root another edit replaced
            # since this request read it leads the lock to its successors.
            forget(self.cg, root_ids)
            with locks.RootLock(
                self.cg,
                root_ids,
                operation_id=operation_id,
                privileged_mode=self.privileged_mode,
            ) as lock:
                locked = {int(root) for root in lock.locked_root_ids}
                moved = locked != {int(root) for root in root_ids}
                # The rows kept from before the lock are the locked trees' own while their
                # roots are, but where supervoxels can be split: a split writes the rows
                # of its supervoxels and their parents under a root it leaves in place
                # when it then fails.
                if lock.lock_acquired and (moved or self.cg.meta.ocdbt_seg):
                    forget(self.cg)
                self.cg.meta.custom_data["operation_id"] = operation_id
                timestamp = self.cg.client.get_consolidated_lock_timestamp(
                    lock.locked_root_ids,
                    np.array([lock.operation_id] * len(lock.locked_root_ids)),
                )
                if timestamp is None:
                    timestamp = get_valid_timestamp(timestamp)

                log_record_before_edit = self._create_log_record(
                    operation_id=lock.operation_id,
                    new_root_ids=types.empty_1d,
                    timestamp=timestamp,
                    operation_ts=override_ts if override_ts else timestamp,
                    status=attributes.OperationLogs.StatusCodes.CREATED.value,
                )
                self._persist_rows([log_record_before_edit])
                self._log_created = time.monotonic()

                edit_ts = override_ts if override_ts else timestamp
                try:
                    applied = self._apply_scoped(lock, edit_ts)
                except DamagedHierarchy as found:
                    applied = self._rerun(lock, edit_ts, found, None)
                new_root_ids, new_lvl2_ids, affected_records = applied
                if is_dry_run():
                    # return without persisting changes
                    return GraphEditOperation.Result(
                        operation_id=lock.operation_id,
                        new_root_ids=new_root_ids,
                        new_lvl2_ids=new_lvl2_ids,
                        old_root_ids=root_ids,
                    )

                result = self._write(
                    lock,
                    override_ts if override_ts else timestamp,
                    new_root_ids,
                    new_lvl2_ids,
                    affected_records,
                    root_ids,
                )
                _log_edit_done(self, result, time.time() - t_edit_start)
                return result

    def _write(
        self,
        lock: locks.RootLock,
        timestamp: datetime,
        new_root_ids: np.ndarray,
        new_lvl2_ids: np.ndarray,
        affected_records: list,
        old_root_ids: np.ndarray,
    ):
        """
        Helper to persist changes after an edit. The log row of an edit a repair run let
        through keeps, in its exception column, what was found and what was left out.

        The rows of its roots, new and old, land after every other, with the last log row,
        which ends the edit: until then no edit locks a new root of it, `RootLock`. A write
        that finishes a dead edit sends its message before that log row.
        """
        new_root_ids = np.array(new_root_ids, dtype=basetypes.NODE_ID)
        new_lvl2_ids = np.array(new_lvl2_ids, dtype=basetypes.NODE_ID)
        statuses = attributes.OperationLogs.StatusCodes

        def log_row(status):
            return self._create_log_record(
                operation_id=lock.operation_id,
                new_root_ids=new_root_ids,
                timestamp=None,
                operation_ts=timestamp,
                status=status.value,
                exception=self._repaired,
            )

        # this must be written first to indicate writing has started.
        log_record_after_edit = log_row(statuses.WRITE_STARTED)
        result = GraphEditOperation.Result(
            operation_id=lock.operation_id,
            new_root_ids=new_root_ids,
            new_lvl2_ids=new_lvl2_ids,
            old_root_ids=old_root_ids,
            # Only set when the operation actually ran SV splits (MulticutOperation
            # populates this; other operations leave the attr absent and it defaults
            # to None via the Result namedtuple's default).
            seg_bbox=getattr(self, "seg_bboxes", None) or None,
        )

        with locks.IndefiniteRootLock(
            self.cg,
            lock.operation_id,
            lock.locked_root_ids,
            privileged_mode=lock.privileged_mode,
            future_root_ids_d=lock.future_root_ids_d,
        ):
            # indefinite lock for writing, if a node instance or pod dies during this
            # the roots must stay locked indefinitely to prevent further corruption.
            roots = [*new_root_ids, *old_root_ids, *lock.locked_root_ids]
            roots = {serializers.serialize_uint64(root) for root in roots}
            last = [row for row in affected_records if row.row_key in roots]
            rest = [row for row in affected_records if row.row_key not in roots]
            if self._finishing is not None:
                last += self._replace_landed(lock.operation_id, new_root_ids, timestamp)
            self.cg.client.write(
                [log_record_after_edit, *rest],
                # A replay has no lock of its own to renew.
                [] if lock.privileged_mode else lock.locked_root_ids,
                operation_id=lock.operation_id,
                slow_retry=False,
            )
            timing = self._timing_row(lock.operation_id, succeeded=True)
            try:
                if self._finishing is not None:
                    self.cg.client.write(last)
                    self._finishing.publish(self.user_id, result)
                    last = []
                self.cg.client.write([*last, log_row(statuses.SUCCESS), *timing])
            except Exception:
                # Some of these can be in storage, the log row's among them.
                self.cg.client.write([log_row(statuses.WRITE_STARTED)])
                raise
        return result

    def _replace_landed(self, operation_id, new_root_ids, timestamp) -> List[Any]:
        """Lock for good the new roots an earlier try landed; the rows that give each the
        roots replacing it."""
        landed = self._finishing.landed
        unfinished.hold_for(self.cg, operation_id, landed)
        cells = {
            attributes.Hierarchy.NewParent: new_root_ids,
            attributes.OperationLogs.OperationID: operation_id,
        }
        keys = [serializers.serialize_uint64(root) for root in landed]
        return [self.cg.client.mutate_row(key, cells, timestamp) for key in keys]

    def _persist_rows(self, rows):
        """Persist BT mutation rows; no-op under ``PCG_DRY_RUN=1``."""
        if is_dry_run():
            return
        self.cg.client.write(rows)


class MergeOperation(GraphEditOperation):
    """Merge Operation: Connect *known* pairs of supervoxels by adding a (weighted) edge.

    :param cg: The "ChunkedGraph" object
    :type cg: "ChunkedGraph"
    :param user_id: User ID that will be assigned to this operation
    :type user_id: str
    :param added_edges: Supervoxel IDs of all added edges [[source, sink]]
    :type added_edges: Sequence[Sequence[np.uint64]]
    :param source_coords: world space coordinates in nm,
        corresponding to IDs in added_edges[:,0], defaults to None
    :type source_coords: Optional[Sequence[Sequence[int]]], optional
    :param sink_coords: world space coordinates in nm,
        corresponding to IDs in added_edges[:,1], defaults to None
    :type sink_coords: Optional[Sequence[Sequence[int]]], optional
    :param affinities: edge weights for newly added edges,
        entries corresponding to added_edges, defaults to None
    :type affinities: Optional[Sequence[np.float32]], optional
    """

    __slots__ = [
        "source_ids",
        "sink_ids",
        "added_edges",
        "affinities",
        "bbox_offset",
        "allow_same_segment_merge",
        "stitch_mode",
    ]

    def __init__(
        self,
        cg: "ChunkedGraph",
        *,
        user_id: str,
        added_edges: Sequence[Sequence[np.uint64]],
        source_coords: Sequence[Sequence[int]],
        sink_coords: Sequence[Sequence[int]],
        bbox_offset: Tuple[int, int, int] = (240, 240, 24),
        affinities: Optional[Sequence[np.float32]] = None,
        allow_same_segment_merge: Optional[bool] = False,
        stitch_mode: bool = False,
    ) -> None:
        super().__init__(
            cg, user_id=user_id, source_coords=source_coords, sink_coords=sink_coords
        )
        self.added_edges = np.atleast_2d(added_edges).astype(basetypes.NODE_ID)
        self.bbox_offset = np.atleast_1d(bbox_offset).astype(basetypes.COORDINATES)
        self.allow_same_segment_merge = allow_same_segment_merge
        self.stitch_mode = stitch_mode

        self.affinities = None
        if affinities is not None:
            self.affinities = np.atleast_1d(affinities).astype(basetypes.EDGE_AFFINITY)
            if self.affinities.size == 0:
                self.affinities = None

        if np.any(np.equal(self.added_edges[:, 0], self.added_edges[:, 1])):
            raise PreconditionError("Requested merge contains at least 1 self-loop.")

        layers = self.cg.get_chunk_layers(self.added_edges.ravel())
        assert np.sum(layers) == layers.size, "Supervoxels expected."

    def _sides(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.added_edges[:, 0], self.added_edges[:, 1]

    def _is_made(self) -> bool:
        one, other = (self.cg.get_roots(side) for side in self._sides())
        return not self.allow_same_segment_merge and bool(np.all(one == other))

    def _update_root_ids(self) -> np.ndarray:
        root_ids = np.unique(
            self.cg.get_roots(
                self.added_edges.ravel(), assert_roots=True, time_stamp=self.parent_ts
            )
        )
        return root_ids

    def _apply(
        self, *, operation_id, timestamp, repair: Repair | None = None
    ) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        sv_ids = self.added_edges.ravel()
        roots = self.cg.get_roots(sv_ids, assert_roots=True, time_stamp=self.parent_ts)
        root_ids = set(roots)
        if len(root_ids) < 2 and not self.allow_same_segment_merge:
            raise PreconditionError(
                f"[MergeOperation._apply] Supervoxels must belong to different "
                f"objects. sv_id->root: {dict(zip(sv_ids.tolist(), roots.tolist()))}"
            )

        atomic_edges = self.added_edges
        fake_edge_rows = []
        if not self.stitch_mode:
            bbox = get_bbox(self.source_coords, self.sink_coords, self.bbox_offset)
            edges = self.cg.get_subgraph(
                root_ids,
                bbox=bbox,
                bbox_is_coordinate=True,
                edges_only=True,
                time_stamp=self.parent_ts,
            )

            if self.allow_same_segment_merge:
                inactive_edges = types.empty_2d
            else:
                inactive_edges = edits.merge_preprocess(
                    self.cg,
                    subgraph_edges=edges,
                    supervoxels=self.added_edges.ravel(),
                    parent_ts=self.parent_ts,
                )

            atomic_edges, fake_edge_rows = edits.check_fake_edges(
                self.cg,
                atomic_edges=self.added_edges,
                inactive_edges=inactive_edges,
                time_stamp=timestamp,
                parent_ts=self.parent_ts,
            )

        if repair is not None and repair.retry:
            new_roots, new_l2_ids, rows = self._rebuilt(
                operation_id, timestamp, repair, added=atomic_edges
            )
            return new_roots, new_l2_ids, fake_edge_rows + rows
        new_roots, new_l2_ids, rows = edits.add_edges(
            self.cg,
            atomic_edges=atomic_edges,
            operation_id=operation_id,
            time_stamp=timestamp,
            parent_ts=self.parent_ts,
            allow_same_segment_merge=self.allow_same_segment_merge,
            stitch_mode=self.stitch_mode,
            check=gate.gate,
            ahead=gate.ahead,
        )
        return new_roots, new_l2_ids, fake_edge_rows + rows

    def _create_log_record(
        self,
        *,
        operation_id: np.uint64,
        timestamp: datetime,
        operation_ts: datetime,
        new_root_ids: Sequence[np.uint64],
        status: int = 1,
        exception: str = "",
    ) -> Any:
        val_dict = {
            attributes.OperationLogs.UserID: self.user_id,
            attributes.OperationLogs.RootID: new_root_ids,
            attributes.OperationLogs.AddedEdge: self.added_edges,
            attributes.OperationLogs.Status: status,
            attributes.OperationLogs.OperationException: exception,
            attributes.OperationLogs.OperationTimeStamp: operation_ts,
        }
        if self.source_coords is not None:
            val_dict[attributes.OperationLogs.SourceCoordinate] = self.source_coords
        if self.sink_coords is not None:
            val_dict[attributes.OperationLogs.SinkCoordinate] = self.sink_coords
        if self.affinities is not None:
            val_dict[attributes.OperationLogs.Affinity] = self.affinities
        return self.cg.client.mutate_row(
            serializers.serialize_uint64(operation_id), val_dict, timestamp
        )

    def invert(self) -> "SplitOperation":
        return SplitOperation(
            self.cg,
            user_id=self.user_id,
            removed_edges=self.added_edges,
            source_coords=self.source_coords,
            sink_coords=self.sink_coords,
        )


class SplitOperation(GraphEditOperation):
    """Split Operation: Cut *known* pairs of supervoxel that are directly connected by an edge.

    :param cg: The "ChunkedGraph" object
    :type cg: "ChunkedGraph"
    :param user_id: User ID that will be assigned to this operation
    :type user_id: str
    :param removed_edges: Supervoxel IDs of all removed edges [[source, sink]]
    :type removed_edges: Sequence[Sequence[np.uint64]]
    :param source_coords: world space coordinates in nm, corresponding to IDs in
        removed_edges[:,0], defaults to None
    :type source_coords: Optional[Sequence[Sequence[int]]], optional
    :param sink_coords: world space coordinates in nm, corresponding to IDs in
        removed_edges[:,1], defaults to None
    :type sink_coords: Optional[Sequence[Sequence[int]]], optional
    """

    __slots__ = ["removed_edges", "bbox_offset"]

    def __init__(
        self,
        cg: "ChunkedGraph",
        *,
        user_id: str,
        removed_edges: Sequence[Sequence[np.uint64]],
        source_coords: Optional[Sequence[Sequence[int]]] = None,
        sink_coords: Optional[Sequence[Sequence[int]]] = None,
        bbox_offset: Tuple[int] = (240, 240, 24),
    ) -> None:
        super().__init__(
            cg, user_id=user_id, source_coords=source_coords, sink_coords=sink_coords
        )
        self.removed_edges = np.atleast_2d(removed_edges).astype(basetypes.NODE_ID)
        self.bbox_offset = np.atleast_1d(bbox_offset).astype(basetypes.COORDINATES)
        if np.any(np.equal(self.removed_edges[:, 0], self.removed_edges[:, 1])):
            raise PreconditionError("Requested split contains at least 1 self-loop.")

        layers = self.cg.get_chunk_layers(self.removed_edges.ravel())
        assert np.sum(layers) == layers.size, "IDs must be supervoxels."

    def _sides(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.removed_edges[:, 0], self.removed_edges[:, 1]

    def _is_made(self) -> bool:
        one, other = (self.cg.get_roots(side) for side in self._sides())
        return bool(np.all(one != other))

    def _update_root_ids(self) -> np.ndarray:
        sv_ids = self.removed_edges.ravel()
        roots = self.cg.get_roots(sv_ids, assert_roots=True, time_stamp=self.parent_ts)
        return assert_same_root(sv_ids, roots, source="SplitOperation._update_root_ids")

    def _apply(
        self, *, operation_id, timestamp, repair: Repair | None = None
    ) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        sv_ids = self.removed_edges.ravel()
        roots = self.cg.get_roots(sv_ids, assert_roots=True, time_stamp=self.parent_ts)
        assert_same_root(sv_ids, roots, source="SplitOperation._apply")
        if repair is not None and repair.retry:
            return self._rebuilt(
                operation_id, timestamp, repair, removed=self.removed_edges
            )

        return edits.remove_edges(
            self.cg,
            operation_id=operation_id,
            atomic_edges=self.removed_edges,
            time_stamp=timestamp,
            parent_ts=self.parent_ts,
            check=gate.gate,
            ahead=gate.ahead,
        )

    def _create_log_record(
        self,
        *,
        operation_id: np.uint64,
        timestamp: datetime,
        operation_ts: datetime,
        new_root_ids: Sequence[np.uint64],
        status: int = 1,
        exception: str = "",
    ) -> Any:
        val_dict = {
            attributes.OperationLogs.UserID: self.user_id,
            attributes.OperationLogs.RootID: new_root_ids,
            attributes.OperationLogs.RemovedEdge: self.removed_edges,
            attributes.OperationLogs.Status: status,
            attributes.OperationLogs.OperationException: exception,
            attributes.OperationLogs.OperationTimeStamp: operation_ts,
        }
        if self.source_coords is not None:
            val_dict[attributes.OperationLogs.SourceCoordinate] = self.source_coords
        if self.sink_coords is not None:
            val_dict[attributes.OperationLogs.SinkCoordinate] = self.sink_coords

        return self.cg.client.mutate_row(
            serializers.serialize_uint64(operation_id), val_dict, timestamp
        )

    def invert(self) -> "MergeOperation":
        return MergeOperation(
            self.cg,
            user_id=self.user_id,
            added_edges=self.removed_edges,
            source_coords=self.source_coords,
            sink_coords=self.sink_coords,
        )


class MulticutOperation(GraphEditOperation):
    """
    Multicut Operation: Apply min-cut algorithm to identify suitable edges for removal
        in order to separate two groups of supervoxels.

    :param cg: The "ChunkedGraph" object
    :type cg: "ChunkedGraph"
    :param user_id: User ID that will be assigned to this operation
    :type user_id: str
    :param source_ids: Supervoxel IDs that should be separated from supervoxel IDs in sink_ids
    :type souce_ids: Sequence[np.uint64]
    :param sink_ids: Supervoxel IDs that should be separated from supervoxel IDs in source_ids
    :type sink_ids: Sequence[np.uint64]
    :param source_coords: world space coordinates in nm, corresponding to IDs in source_ids
    :type source_coords: Sequence[Sequence[int]]
    :param sink_coords: world space coordinates in nm, corresponding to IDs in sink_ids
    :type sink_coords: Sequence[Sequence[int]]
    :param bbox_offset: Padding for min-cut bounding box, applied to min/max coordinates
        retrieved from source_coords and sink_coords, defaults to None
    :type bbox_offset: Sequence[int]
    """

    __slots__ = [
        "source_ids",
        "sink_ids",
        "removed_edges",
        "bbox_offset",
        "path_augment",
        "disallow_isolating_cut",
        # Base-resolution bboxes of SV splits done as part of this op, one
        # per rep. Populated only when the multicut hit SvSplitRequired and
        # split_supervoxels actually ran. Surfaced on the Result so the
        # downsample worker knows which regions to re-mip.
        "seg_bboxes",
    ]

    def __init__(
        self,
        cg: "ChunkedGraph",
        *,
        user_id: str,
        source_ids: Sequence[np.uint64],
        sink_ids: Sequence[np.uint64],
        source_coords: Sequence[Sequence[int]],
        sink_coords: Sequence[Sequence[int]],
        bbox_offset: Sequence[int],
        removed_edges: Sequence[Sequence[np.uint64]] = types.empty_2d,
        path_augment: bool = True,
        disallow_isolating_cut: bool = True,
    ) -> None:
        super().__init__(
            cg, user_id=user_id, source_coords=source_coords, sink_coords=sink_coords
        )
        self.removed_edges = removed_edges
        self.source_ids = np.atleast_1d(source_ids).astype(basetypes.NODE_ID)
        self.sink_ids = np.atleast_1d(sink_ids).astype(basetypes.NODE_ID)
        self.bbox_offset = np.atleast_1d(bbox_offset).astype(basetypes.COORDINATES)
        self.path_augment = path_augment
        self.disallow_isolating_cut = disallow_isolating_cut
        self.seg_bboxes = []

        ids = np.concatenate([self.source_ids, self.sink_ids]).astype(basetypes.NODE_ID)
        layers = self.cg.get_chunk_layers(ids)
        assert np.sum(layers) == layers.size, "IDs must be supervoxels."

    def _sides(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.source_ids, self.sink_ids

    def _is_made(self) -> bool:
        one, other = (self.cg.get_roots(side) for side in self._sides())
        return not np.isin(one, other).any()

    def _update_root_ids(self) -> np.ndarray:
        sink_and_source_ids = np.concatenate((self.source_ids, self.sink_ids)).astype(
            basetypes.NODE_ID
        )
        roots = self.cg.get_roots(
            sink_and_source_ids, assert_roots=True, time_stamp=self.parent_ts
        )
        return assert_same_root(
            sink_and_source_ids,
            roots,
            source="MulticutOperation._update_root_ids",
        )

    def _apply(
        self, *, operation_id, timestamp, repair: Repair | None = None
    ) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        result, twice = self._run_multicut(operation_id)
        if isinstance(result, SvSplitRequired):
            if twice.size:
                # No retry can repeat a supervoxel split, so none is written here.
                raise ListedTwice(twice)
            # Running under GraphEditOperation.execute's RootLock — no same-root
            # edit can interleave between the SV split and the retry multicut.
            # `plan_sv_splits` returns the chunk scope for both locks below,
            # `split_supervoxels` is a pure planner that computes the full
            # payload. Writes happen here inside nested L2 chunk locks:
            #   - `L2ChunkLock` (temporal) spans the seg reads (inside
            #     `split_supervoxels`) and the writes, so no concurrent
            #     op can mutate our chunks mid-compute.
            #   - `IndefiniteL2ChunkLock` is scoped tightly to the writes
            #     only. A worker death inside it leaves the indefinite
            #     cell set on every chunk row in scope, blocking future
            #     splits there: nothing clears them.
            tasks, chunk_ids = sv_split.edits.plan_sv_splits(
                self.cg,
                sv_remapping=result.sv_remapping,
                source_ids=self.source_ids,
                sink_ids=self.sink_ids,
                source_coords=self.source_coords,
                sink_coords=self.sink_coords,
            )
            with locks.L2ChunkLock(
                self.cg,
                chunk_ids,
                operation_id,
                privileged_mode=self.privileged_mode,
            ):
                sv_result = sv_split.edits.split_supervoxels(
                    self.cg,
                    tasks=tasks,
                    sv_remapping=result.sv_remapping,
                    source_ids=self.source_ids,
                    sink_ids=self.sink_ids,
                    operation_id=operation_id,
                    timestamp=timestamp,
                    parent_ts=self.parent_ts,
                )
                with locks.IndefiniteL2ChunkLock(
                    self.cg,
                    chunk_ids,
                    operation_id,
                    privileged_mode=self.privileged_mode,
                ):
                    write_seg_chunks(self.cg.meta, sv_result.seg_writes)
                    self._persist_rows(sv_result.bigtable_rows)
            self.seg_bboxes = sv_result.seg_bboxes
            self.source_ids = sv_result.source_ids_fresh
            self.sink_ids = sv_result.sink_ids_fresh
            result, _ = self._run_multicut(operation_id)
            if isinstance(result, SvSplitRequired):
                raise PreconditionError(
                    "Supervoxel split succeeded but source and sink remain "
                    "connected; place source and sink farther apart."
                )

        assert isinstance(result, Cut), f"unexpected multicut result: {result!r}"
        self.removed_edges = result.atomic_edges
        if not self.removed_edges.size:
            raise PostconditionError("Mincut could not find any edges to remove.")
        if repair is not None and repair.retry:
            return self._rebuilt(
                operation_id, timestamp, repair, removed=self.removed_edges
            )
        if twice.size:
            # The repair judges the object along the cut too.
            ends = self.cg.get_parents(
                np.unique(self.removed_edges), time_stamp=self.parent_ts
            )
            state_level2(self.cg, np.unique(ends))
            raise ListedTwice(twice)

        return edits.remove_edges(
            self.cg,
            operation_id=operation_id,
            atomic_edges=self.removed_edges,
            time_stamp=timestamp,
            parent_ts=self.parent_ts,
            check=gate.gate,
            ahead=gate.ahead,
        )

    def _run_multicut(self, operation_id):
        """Build the local subgraph and run multicut; returns the tagged result, and the
        level 2 nodes `local_graph` met that list one supervoxel twice.

        Factored so `_apply` can call it twice — once for initial detection
        and again after an SV split to get fresh atomic_edges against the
        post-split graph topology.
        """
        sink_and_source_ids = np.concatenate([self.source_ids, self.sink_ids]).astype(
            basetypes.NODE_ID
        )
        roots = self.cg.get_roots(
            sink_and_source_ids,
            assert_roots=True,
            time_stamp=self.parent_ts,
        )
        root_ids = set(
            assert_same_root(
                sink_and_source_ids,
                roots,
                source="MulticutOperation._run_multicut",
            ).tolist()
        )

        bbox = get_bbox(
            self.source_coords,
            self.sink_coords,
            self.cg.meta.split_bounding_offset,
        )
        edges, twice = local_graph(self.cg, root_ids.pop(), bbox, self.parent_ts)
        if len(edges) == 0:
            raise PreconditionError("No local edges found.")

        result = run_multicut(
            edges,
            self.source_ids,
            self.sink_ids,
            path_augment=self.path_augment,
            disallow_isolating_cut=self.disallow_isolating_cut,
            sv_split_supported=self.cg.meta.ocdbt_seg,
        )
        return result, twice

    def _create_log_record(
        self,
        *,
        operation_id: np.uint64,
        timestamp: datetime,
        operation_ts: datetime,
        new_root_ids: Sequence[np.uint64],
        status: int = 1,
        exception: str = "",
    ) -> Any:
        val_dict = {
            attributes.OperationLogs.UserID: self.user_id,
            attributes.OperationLogs.RootID: new_root_ids,
            attributes.OperationLogs.SourceCoordinate: self.source_coords,
            attributes.OperationLogs.SinkCoordinate: self.sink_coords,
            attributes.OperationLogs.SourceID: self.source_ids,
            attributes.OperationLogs.SinkID: self.sink_ids,
            attributes.OperationLogs.BoundingBoxOffset: self.bbox_offset,
            attributes.OperationLogs.RemovedEdge: self.removed_edges,
            attributes.OperationLogs.Status: status,
            attributes.OperationLogs.OperationException: exception,
            attributes.OperationLogs.OperationTimeStamp: operation_ts,
        }
        return self.cg.client.mutate_row(
            serializers.serialize_uint64(operation_id), val_dict, timestamp
        )

    def invert(self) -> "MergeOperation":
        return MergeOperation(
            self.cg,
            user_id=self.user_id,
            added_edges=self.removed_edges,
            source_coords=self.source_coords,
            sink_coords=self.sink_coords,
        )


class RedoOperation(GraphEditOperation):
    """
    RedoOperation: Used to apply a previous graph edit operation. In contrast to a
        "coincidental" redo (e.g. merging an edge added by a previous merge operation), a
        RedoOperation is linked to an earlier operation ID to enable its correct repetition.
        Acts as the reverse of UndoOperation.

    NOTE: Avoid instantiating a RedoOperation directly, if possible. The class method
          GraphEditOperation.redo_operation() is in general preferred as it will correctly
          unroll Undo/Redo chains.

    :param cg: The "ChunkedGraph" object
    :type cg: "ChunkedGraph"
    :param user_id: User ID that will be assigned to this operation
    :type user_id: str
    :param superseded_operation_id: Operation ID to be redone
    :type superseded_operation_id: np.uint64
    :param multicut_as_split: If true, don't recalculate MultiCutOperation, just
            use the resulting removed edges and generate SplitOperation instead (faster).
    :type multicut_as_split: bool
    """

    __slots__ = [
        "superseded_operation_id",
        "superseded_operation",
        "added_edges",
        "removed_edges",
        "operation_status",
    ]

    def __init__(
        self,
        cg: "ChunkedGraph",
        *,
        user_id: str,
        superseded_operation_id: np.uint64,
        multicut_as_split: bool,
    ) -> None:
        super().__init__(cg, user_id=user_id)
        log_record, _ = cg.client.read_log_entry(superseded_operation_id)
        log_record_type = GraphEditOperation.get_log_record_type(log_record)
        if log_record_type in (RedoOperation, UndoOperation):
            raise ValueError(
                (
                    f"RedoOperation received {log_record_type.__name__} as target operation, "
                    "which is not allowed. Use GraphEditOperation.redo_operation() instead."
                )
            )

        self.superseded_operation_id = superseded_operation_id
        self.operation_status = log_record[attributes.OperationLogs.Status]
        if self.operation_status != attributes.OperationLogs.StatusCodes.SUCCESS.value:
            return
        self.superseded_operation = GraphEditOperation.from_log_record(
            cg, log_record=log_record, multicut_as_split=multicut_as_split
        )
        if hasattr(self.superseded_operation, "added_edges"):
            self.added_edges = self.superseded_operation.added_edges
        if hasattr(self.superseded_operation, "removed_edges"):
            self.removed_edges = self.superseded_operation.removed_edges

    def _sides(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.superseded_operation._sides()

    def _is_made(self) -> bool:
        return self.superseded_operation._is_made()

    def _update_root_ids(self):
        if self.operation_status != attributes.OperationLogs.StatusCodes.SUCCESS.value:
            return types.empty_1d
        return self.superseded_operation._update_root_ids()

    def _apply(
        self, *, operation_id, timestamp, repair: Repair | None = None
    ) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        return self.superseded_operation._apply(
            operation_id=operation_id, timestamp=timestamp, repair=repair
        )

    def _create_log_record(
        self,
        *,
        operation_id: np.uint64,
        timestamp: datetime,
        operation_ts: datetime,
        new_root_ids: Sequence[np.uint64],
        status: int = 1,
        exception: str = "",
    ) -> Any:
        val_dict = {
            attributes.OperationLogs.UserID: self.user_id,
            attributes.OperationLogs.RedoOperationID: self.superseded_operation_id,
            attributes.OperationLogs.RootID: new_root_ids,
            attributes.OperationLogs.OperationTimeStamp: operation_ts,
            attributes.OperationLogs.Status: status,
            attributes.OperationLogs.OperationException: exception,
        }
        if hasattr(self, "added_edges"):
            val_dict[attributes.OperationLogs.AddedEdge] = self.added_edges
        if hasattr(self, "removed_edges"):
            val_dict[attributes.OperationLogs.RemovedEdge] = self.removed_edges
        return self.cg.client.mutate_row(
            serializers.serialize_uint64(operation_id), val_dict, timestamp
        )

    def invert(self) -> "GraphEditOperation":
        """
        Inverts a RedoOperation. Treated as Undoing the original operation
        """
        return UndoOperation(
            self.cg,
            user_id=self.user_id,
            superseded_operation_id=self.superseded_operation_id,
            multicut_as_split=True,
        )

    def execute(
        self, *, operation_id=None, parent_ts=None, override_ts=None
    ) -> "GraphEditOperation.Result":
        if self.operation_status != attributes.OperationLogs.StatusCodes.SUCCESS.value:
            # Don't redo failed operations
            return GraphEditOperation.Result(
                operation_id=operation_id,
                new_root_ids=types.empty_1d,
                new_lvl2_ids=types.empty_1d,
                old_root_ids=types.empty_1d,
            )
        self.superseded_operation.parent_ts = parent_ts
        return super().execute(
            operation_id=operation_id, parent_ts=parent_ts, override_ts=override_ts
        )


class UndoOperation(GraphEditOperation):
    """
    UndoOperation: Used to apply the inverse of a previous graph edit operation. In contrast
        to a "coincidental" undo (e.g. merging an edge previously removed by a split operation), an
        UndoOperation is linked to an earlier operation ID to enable its correct reversal.

    NOTE: Avoid instantiating an UndoOperation directly, if possible. The class method
          GraphEditOperation.undo_operation() is in general preferred as it will correctly
          unroll Undo/Redo chains.

    :param cg: The "ChunkedGraph" object
    :type cg: "ChunkedGraph"
    :param user_id: User ID that will be assigned to this operation
    :type user_id: str
    :param superseded_operation_id: Operation ID to be undone
    :type superseded_operation_id: np.uint64
    :param multicut_as_split: If true, don't recalculate MultiCutOperation, just
            use the resulting removed edges and generate SplitOperation instead (faster).
    :type multicut_as_split: bool
    """

    __slots__ = [
        "superseded_operation_id",
        "inverse_superseded_operation",
        "added_edges",
        "removed_edges",
        "operation_status",
    ]

    def __init__(
        self,
        cg: "ChunkedGraph",
        *,
        user_id: str,
        superseded_operation_id: np.uint64,
        multicut_as_split: bool,
    ) -> None:
        super().__init__(cg, user_id=user_id)
        log_record, _ = cg.client.read_log_entry(superseded_operation_id)
        log_record_type = GraphEditOperation.get_log_record_type(log_record)
        if log_record_type in (RedoOperation, UndoOperation):
            raise ValueError(
                (
                    f"UndoOperation received {log_record_type.__name__} as target operation, "
                    "which is not allowed. Use GraphEditOperation.undo_operation() instead."
                )
            )

        self.superseded_operation_id = superseded_operation_id
        self.operation_status = log_record[attributes.OperationLogs.Status]
        if self.operation_status != attributes.OperationLogs.StatusCodes.SUCCESS.value:
            return
        superseded_operation = GraphEditOperation.from_log_record(
            cg, log_record=log_record, multicut_as_split=multicut_as_split
        )
        if log_record_type is MergeOperation:
            # account for additional activated edges so merge can be properly undone
            from .misc import get_activated_edges

            activated_edges = get_activated_edges(cg, superseded_operation_id)
            if len(activated_edges) > 0:
                superseded_operation.added_edges = activated_edges
        self.inverse_superseded_operation = superseded_operation.invert()
        if hasattr(self.inverse_superseded_operation, "added_edges"):
            self.added_edges = self.inverse_superseded_operation.added_edges
        if hasattr(self.inverse_superseded_operation, "removed_edges"):
            self.removed_edges = self.inverse_superseded_operation.removed_edges

    def _sides(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.inverse_superseded_operation._sides()

    def _update_root_ids(self):
        if self.operation_status != attributes.OperationLogs.StatusCodes.SUCCESS.value:
            return types.empty_1d
        return self.inverse_superseded_operation._update_root_ids()

    def _apply(
        self, *, operation_id, timestamp, repair: Repair | None = None
    ) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
        if isinstance(self.inverse_superseded_operation, MergeOperation):
            if repair is not None and repair.retry:
                return self._rebuilt(
                    operation_id,
                    timestamp,
                    repair,
                    added=self.inverse_superseded_operation.added_edges,
                )
            return edits.add_edges(
                self.inverse_superseded_operation.cg,
                atomic_edges=self.inverse_superseded_operation.added_edges,
                operation_id=operation_id,
                time_stamp=timestamp,
                parent_ts=self.inverse_superseded_operation.parent_ts,
                allow_same_segment_merge=True,
                check=gate.gate,
                ahead=gate.ahead,
            )
        return self.inverse_superseded_operation._apply(
            operation_id=operation_id, timestamp=timestamp, repair=repair
        )

    def _create_log_record(
        self,
        *,
        operation_id: np.uint64,
        timestamp: datetime,
        operation_ts: datetime,
        new_root_ids: Sequence[np.uint64],
        status: int = 1,
        exception: str = "",
    ) -> Any:
        val_dict = {
            attributes.OperationLogs.UserID: self.user_id,
            attributes.OperationLogs.UndoOperationID: self.superseded_operation_id,
            attributes.OperationLogs.RootID: new_root_ids,
            attributes.OperationLogs.OperationTimeStamp: operation_ts,
            attributes.OperationLogs.Status: status,
            attributes.OperationLogs.OperationException: exception,
        }
        if hasattr(self, "added_edges"):
            val_dict[attributes.OperationLogs.AddedEdge] = self.added_edges
        if hasattr(self, "removed_edges"):
            val_dict[attributes.OperationLogs.RemovedEdge] = self.removed_edges
        return self.cg.client.mutate_row(
            serializers.serialize_uint64(operation_id), val_dict, timestamp
        )

    def invert(self) -> "GraphEditOperation":
        """
        Inverts an UndoOperation. Treated as Redoing the original operation
        """
        return RedoOperation(
            self.cg,
            user_id=self.user_id,
            superseded_operation_id=self.superseded_operation_id,
            multicut_as_split=True,
        )

    def execute(
        self, *, operation_id=None, parent_ts=None, override_ts=None
    ) -> "GraphEditOperation.Result":
        none = types.empty_1d
        nothing = GraphEditOperation.Result(operation_id, none, none, none)
        if self.operation_status != attributes.OperationLogs.StatusCodes.SUCCESS.value:
            # Don't undo failed operations
            return nothing
        inverse = self.inverse_superseded_operation
        inverse.parent_ts = parent_ts
        merges = isinstance(inverse, MergeOperation)
        edges = inverse.added_edges if merges else inverse.removed_edges
        exist, active = get_edges_status(inverse.cg, edges, parent_ts)
        if not np.all(exist):
            raise PreconditionError("All edges must exist.")
        if np.all(active == merges):
            # in case we are undoing a partial split (with only one resulting root id)
            roots = np.unique(self.cg.get_roots(edges.ravel(), time_stamp=parent_ts))
            if not unfinished.are_whole(self.cg, roots).all():
                raise LockingError("An edit has not finished writing these objects.")
            return nothing
        return super().execute(
            operation_id=operation_id, parent_ts=parent_ts, override_ts=override_ts
        )
