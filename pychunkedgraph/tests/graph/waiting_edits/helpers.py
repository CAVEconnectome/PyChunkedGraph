"""Merges asked of one graph: by servers of their own that meet, or together at once."""

import copy
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone

import numpy as np

from ...helpers import SV, build_graph
from ....graph import attributes, basetypes, types
from ....graph.edges import Edges
from ....graph.exceptions import LockingError
from ....graph.operation import GraphEditOperation, MergeOperation
from ....graph.segmenthistory import SegmentHistory
from ....graph.waiting_edits.combined import CombinedMergeOperation
from ....graph.waiting_edits.log import LogRow
from ....graph.waiting_edits.waiting import _Waiting
from ..edits import test_random_edits as random_edits

_LOGS, _LOCKS = attributes.OperationLogs, attributes.Concurrency
#: A lock's time that no test outlasts, and one that a test can.
LONG, SHORT = timedelta(minutes=3), timedelta(seconds=1)


class AskedTogether:
    """The merges of `pairs`, each by a person of its own, in the log, and the operation
    that is to make them all."""

    def __init__(self, cg, pairs) -> None:
        merges = {
            cg.id_client.create_operation_id(): MergeOperation(
                cg,
                user_id=f"user {number}",
                added_edges=pair,
                source_coords=None,
                sink_coords=None,
            )
            for number, pair in enumerate(pairs)
        }
        self.cg, self.ids, self.pairs = cg, list(merges), pairs
        self.combined_id = cg.id_client.create_operation_id()
        rows = [
            merge._create_log_record(
                operation_id=one,
                timestamp=None,
                operation_ts=None,
                new_root_ids=types.empty_1d,
            )
            for one, merge in merges.items()
        ]
        cg.client.write(rows)
        self.edit = CombinedMergeOperation(cg, merges)

    def make(self) -> GraphEditOperation.Result:
        return self.edit.execute(operation_id=self.combined_id)

    def logs(self) -> tuple[dict, list[dict]]:
        """The log row of the combined operation, and that of each merge."""
        rows = self.cg.client.read_log_entries([self.combined_id, *self.ids])
        return rows[self.combined_id], [rows[one] for one in self.ids]


def lease(cg, time_: timedelta) -> None:
    """A lock not renewed holds for `time_`, for every graph object over `cg`'s table."""
    cg.client._lock_expiry = time_
    cg.meta._graph_config = cg.meta.graph_config._replace(ROOT_LOCK_EXPIRY=time_)


class Objects:
    """Objects of one supervoxel each in rows of chunks, each touching the next."""

    def __init__(self, gen_graph, names: Sequence[str] = "abcdef") -> None:
        places = {name: SV(x=at % 8, y=at // 8) for at, name in enumerate(names)}
        self.cg, self.sv = build_graph(gen_graph, n_layers=5, supervoxels=places)
        lease(self.cg, LONG)
        self.ids = np.array(list(self.sv.values()), dtype=basetypes.NODE_ID)
        pairs = np.column_stack([self.ids[:-1], self.ids[1:]])
        self.cg.mock_edges = Edges(*np.concatenate([pairs, pairs[:, ::-1]]).T)
        self.sent = []

    def server(self):
        """A graph object of its own, as each request has."""
        cg = copy.copy(self.cg)
        cg.publish_finished = lambda user, made: self.sent.append((user, made))
        return cg

    def ends(self, pair: Sequence[str]) -> list[np.uint64]:
        return [self.sv[one] for one in pair]

    def waiting(self, pair: Sequence[str], user: str = "user") -> _Waiting:
        """The merge of two objects, one that waits, no look taken yet."""
        merge = MergeOperation(
            self.server(),
            user_id=user,
            added_edges=self.ends(pair),
            source_coords=None,
            sink_coords=None,
        )
        refused = LockingError("Could not acquire root lock")
        return _Waiting(merge, refused, alone=False)

    def root(self, name: str) -> np.uint64:
        return self.cg.get_root(self.sv[name])

    def log(self, operation_id) -> LogRow:
        return self.cg.client.read_log_entry(operation_id)[0]

    def parts(self) -> list[str]:
        """The names of the supervoxels in each object."""
        roots = self.cg.get_roots(self.ids)
        names = np.array(list(self.sv))
        return ["".join(names[roots == root]) for root in dict.fromkeys(roots.tolist())]

    def assert_sound(self, *finished: np.uint64) -> None:
        """None of its objects is held, no merge waits, and the claim on a log row is of
        whoever made that merge or gave it up, but on those another process `finished`.
        """
        roots = np.unique(self.cg.get_roots(self.ids))
        assert random_edits._breaches(self.cg, roots) == []
        columns = [_LOCKS.Lock, _LOCKS.IndefiniteLock]
        assert not self.cg.client.read_nodes(node_ids=roots, properties=columns)
        assert not self.waiters()
        claims = {one: by for one, by in self.claims().items() if one not in finished}
        made_in = {one: self.log(one).get(_LOGS.CombinedOperationID) for one in claims}
        assert claims == {one: by or one for one, by in made_in.items()}

    def waiters(self) -> set[np.uint64]:
        """The merges that wait: a lock not run out is on the log row, and no claim."""
        since = datetime.now(timezone.utc) - self.cg.meta.graph_config.ROOT_LOCK_EXPIRY
        locked = self.log_cells(_LOCKS.Lock, start_time=since)
        return set(locked).difference(self.claims())

    def claims(self) -> dict[np.uint64, np.uint64]:
        """Who has the claim on each log row that has one."""
        cells = self.log_cells(_LOCKS.IndefiniteLock)
        return {one: claim[0].value for one, claim in cells.items()}

    def log_cells(self, column, **asked) -> dict[np.uint64, list[object]]:
        """The cells of `column` in each log row that has any, whatever IDs these have."""
        ids = dict(start_id=np.uint64(0), end_id=np.uint64(2**56))
        return self.cg.client.read_nodes(**ids, properties=column, **asked)

    def combined(self) -> dict[np.uint64, list[int]]:
        """The merges each combined operation lists, by the operation."""
        cells = self.log_cells(_LOGS.IndividualOperationIDs)
        return {one: listed[0].value.tolist() for one, listed in cells.items()}

    def assert_history(self, *operations) -> None:
        """That of the object of `a` lists each of these once, and no other."""
        history = SegmentHistory(self.cg, self.root("a")).tabular_changelog()
        assert sorted(history["operation_id"]) == sorted(operations)
