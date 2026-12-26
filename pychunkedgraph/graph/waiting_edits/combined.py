"""
Several merges made as one edit, a combined operation, and its undo.

Each merge makes active the edges it would were those before it made; then one tree is
built, judged and written. Whoever puts merges together first gives each an operation ID
and a log row.

- The combined operation's log row holds the merges it makes, in the order they count, and
  what came of them all: the new roots, the time, what failed.
- A merge's log row holds what was asked and by whom and, once it is made, that it is and
  in which combined operation. It holds no root.

So a merge's row tells the cause and the combined one's the effect, and each leads to the
other. The rows of the roots name the combined operation, which made or replaced them.
"""

# pylint: disable=protected-access

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import numpy as np

from ... import get_logger
from .. import attributes, basetypes, get_valid_timestamp, serializers, types
from ..edits import edits, unfinished
from ..edits.locks import RootLock
from ..operation import GraphEditOperation, MergeOperation, SplitOperation
from .activated import Activated, activated_in_order
from .log import LogRow

if TYPE_CHECKING:
    from ..chunkedgraph import ChunkedGraph

logger = get_logger(__name__)

_LOGS = attributes.OperationLogs


class CombinedMergeOperation(MergeOperation):
    """
    `merges`, by operation ID in the order they count in, as one edit. They link up by
    their objects, and none joins two that those before it joined already.
    """

    __slots__ = ["merges"]

    def __init__(
        self, cg: ChunkedGraph, merges: dict[np.uint64, MergeOperation]
    ) -> None:
        asked = list(merges.values())
        super().__init__(
            cg,
            user_id=asked[0].user_id,
            added_edges=np.concatenate([merge.added_edges for merge in asked]),
            source_coords=None,
            sink_coords=None,
        )
        self.merges = merges

    @property
    def ids(self) -> np.ndarray:
        """The operation IDs of its merges, in their order."""
        return np.array(list(self.merges), dtype=basetypes.OPERATION_ID)

    @classmethod
    def from_log(cls, cg: ChunkedGraph, log: LogRow) -> CombinedMergeOperation:
        """The one whose log row holds `log`, its merges as their own rows tell them."""
        ids = log[_LOGS.IndividualOperationIDs]
        rows = cg.client.read_log_entries(ids)
        return cls(cg, {one: cls.from_log_record(cg, rows[one]) for one in ids})

    @classmethod
    def before(
        cls, cg: ChunkedGraph, operation_id: np.uint64
    ) -> CombinedMergeOperation:
        """The combined operation `operation_id`, on the graph as of just before it."""
        columns = [_LOGS.IndividualOperationIDs, _LOGS.OperationTimeStamp]
        row = cg.client.read_node(operation_id, properties=columns)
        combined = cls.from_log(cg, {columns[0]: row[columns[0]][0].value})
        combined.parent_ts = unfinished.just_before(row[columns[1]])
        return combined

    def activated(self) -> dict[np.uint64, Activated]:
        """The edges each merge makes active, by its operation ID."""
        merges = list(self.merges.values())
        found = activated_in_order(self.cg, merges, self.parent_ts)
        return dict(zip(self.merges, found))

    def _to_activate(self, timestamp: datetime) -> tuple[np.ndarray, list[object]]:
        activated, rows = self.activated().values(), []
        fake_edges = [one.edges for one in activated if one.fake]
        if fake_edges:
            _, rows = edits.check_fake_edges(
                self.cg,
                atomic_edges=np.concatenate(fake_edges),
                inactive_edges=types.empty_2d,
                time_stamp=timestamp,
                parent_ts=self.parent_ts,
            )
        return np.concatenate([one.edges for one in activated]), rows

    @contextmanager
    def _failure_logged(self, lock: RootLock, timestamp: datetime) -> Generator[None]:
        """What fails within it before a row of a tree is written is told in its log row,
        whatever that is: the row of each merge tells what becomes of that merge alone.
        """
        try:
            yield
        except Exception as error:
            roots = lock.locked_root_ids
            held = unfinished.held_by(self.cg, roots, lock.operation_id)
            if self._finishing is None and not held.any():
                self._persist_failure(lock, timestamp, repr(error))
            raise

    def _apply_scoped(self, lock, timestamp, *, repair=None):
        with self._failure_logged(lock, timestamp):
            return super()._apply_scoped(lock, timestamp, repair=repair)

    def _write(self, lock, timestamp, *made):
        with self._failure_logged(lock, timestamp):
            return super()._write(lock, timestamp, *made)

    def _rerun(self, lock, timestamp, found, repair):
        """Raises the damage `found`, as each merge can still go alone, with a repair of
        its own. One whose process died is finished as any edit, its repair included."""
        if self._finishing is None:
            raise found
        return super()._rerun(lock, timestamp, found, repair)

    def _asked(self) -> LogRow:
        # Nobody's: the row of each merge names who asked it.
        return {_LOGS.IndividualOperationIDs: self.ids, _LOGS.UserID: ""}

    def _ending(self, operation_id: np.uint64, timestamp: datetime) -> list[object]:
        """The log row of each merge, whole again, which says that it is made here. Its
        cells are later than those it has, whichever server's clock these are of."""
        columns = [_LOGS.Status, _LOGS.OperationTimeStamp]
        rows = self.cg.client.read_nodes(node_ids=self.ids, properties=columns)
        ending = []
        for one, merge in self.merges.items():
            times = [cells[0].timestamp for cells in rows.get(one, {}).values()]
            times = [at + timedelta(milliseconds=1) for at in times]
            later = max([get_valid_timestamp(None), *times])
            made = merge._create_log_record(
                operation_id=one,
                timestamp=later,
                operation_ts=timestamp,
                new_root_ids=types.empty_1d,
                status=_LOGS.StatusCodes.SUCCESS.value,
            )
            key = serializers.serialize_uint64(one)
            named = {_LOGS.CombinedOperationID: operation_id}
            ending += [made, self.cg.client.mutate_row(key, named, later)]
        return ending

    def _log_done(self, result: GraphEditOperation.Result, elapsed: float) -> None:
        """One line: its table and ID, those of its merges, how many roots there were
        before, the root it made, and its time."""
        merges = ",".join(map(str, self.merges))
        new = ",".join(map(str, result.new_root_ids))
        named = f"{self.cg.graph_id} {result.operation_id} ({merges}) merge"
        logger.note(f"{named} {len(result.old_root_ids)} -> {new} {elapsed:.2f}s")

    def invert(self) -> SplitOperation:
        """The cut of all that its merges made active, for one read from its log row."""
        first = next(iter(self.merges.values()))
        activated = self.before(self.cg, first.combined_id).activated().values()
        cut = np.concatenate([one.edges for one in activated])
        return self._inverse(SplitOperation, removed_edges=cut)


class MergeOfCombined(MergeOperation):
    """The merge `asked`, made in the combined operation `combined_id`."""

    __slots__ = ["combined_id"]

    def __init__(
        self, cg: ChunkedGraph, asked: MergeOperation, combined_id: np.uint64
    ) -> None:
        super().__init__(
            cg,
            user_id=asked.user_id,
            added_edges=asked.added_edges,
            source_coords=asked.source_coords,
            sink_coords=asked.sink_coords,
            affinities=asked.affinities,
        )
        self.combined_id = combined_id

    @classmethod
    def from_log(cls, cg: ChunkedGraph, log: LogRow) -> MergeOfCombined:
        """The one whose log row holds `log`."""
        asked = cls.from_log_record(cg, {**log, _LOGS.CombinedOperationID: 0})
        return cls(cg, asked, log[_LOGS.CombinedOperationID])

    def invert(self) -> SplitOperation:
        """The cut of the edges it made active there. No other merge of that operation has
        its pair, as each joins two objects apart."""
        combined = CombinedMergeOperation.before(self.cg, self.combined_id)
        for one, activated in combined.activated().items():
            if np.array_equal(combined.merges[one].added_edges, self.added_edges):
                return self._inverse(SplitOperation, removed_edges=activated.edges)
        raise RuntimeError(f"operation {self.combined_id} lists no such merge")


GraphEditOperation.by_column.update(
    {
        _LOGS.IndividualOperationIDs: CombinedMergeOperation,
        _LOGS.CombinedOperationID: MergeOfCombined,
    }
)
