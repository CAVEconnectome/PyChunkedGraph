"""
What the locks on two kinds of rows tell edits that wait: on a merge's own row of the
operation log, that it waits and who decides of it, `Waiters`; on an object's root, who
holds the object, which a combined operation takes before it runs, `Taken`.
"""

from __future__ import annotations

import threading
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from kvdbclient.id_arrays import setdiff1d, union1d

from .. import attributes, basetypes, serializers, types
from ..cache import forget
from ..edits import locks, unfinished
from ..exceptions import LockingError

if TYPE_CHECKING:
    from kvdbclient.rows import Cell

    from ..chunkedgraph import ChunkedGraph

_LOCK, _FOR_GOOD = attributes.Concurrency.Lock, attributes.Concurrency.IndefiniteLock
_COLUMNS = [
    attributes.Hierarchy.NewParent,
    _LOCK,
    _FOR_GOOD,
    attributes.OperationLogs.CombinedOperationID,
]


class Row(NamedTuple):
    """What tells how an object, by its root's row, or a merge that waits, by its log row,
    is doing: the newest cell of each of `_COLUMNS`, None for one the row lacks."""

    replaced: Cell | None = None
    lock: Cell | None = None
    lock_for_good: Cell | None = None
    combined: Cell | None = None

    @property
    def claimed_by(self) -> np.uint64 | None:
        """The operation whose lock for good is on the row, if any."""
        return None if self.lock_for_good is None else self.lock_for_good.value

    @property
    def made_in(self) -> np.uint64 | None:
        """The combined operation the merge is made in, which its log row names once that
        one writes; None for none."""
        return None if self.combined is None else self.combined.value

    def is_last_locked_by(self, operation_id: np.uint64) -> bool:
        """Whether the newest lock on the row, run out or not, is `operation_id`'s."""
        return self.lock is not None and self.lock.value == operation_id

    def leased_to(self, expiry: timedelta) -> np.uint64 | None:
        """The operation whose lock on the row is no older than `expiry`, if any."""
        if self.lock is None:
            return None
        lives = self.lock.timestamp > datetime.now(timezone.utc) - expiry
        return self.lock.value if lives else None

    def is_free(self, expiry: timedelta) -> bool:
        """Whether no operation holds the row, one by such a lock."""
        return self.lock_for_good is None and self.leased_to(expiry) is None


def rows_of(client, ids: Iterable[np.uint64]) -> list[Row]:
    """The rows of `ids`, roots or operations, in that order, as storage holds them now:
    the lock columns, which no request keeps, have the read pass what this one kept."""
    ids = np.array(list(ids), dtype=basetypes.NODE_ID)
    if not ids.size:
        return []
    found = client.read_nodes(node_ids=ids, properties=_COLUMNS)
    rows = (found.get(one, {}) for one in ids)
    return [
        Row(*(cells[one][0] if one in cells else None for one in _COLUMNS))
        for cells in rows
    ]


class Waiters:
    """
    The merges that wait on a graph, as their own log rows tell. The lock there, by the
    merge's operation ID, says that its process lives and waits. The lock for good, a
    claim, says who decides of it: one operation at a time has it, and that of whoever
    made the merge or gave it up stays there.
    """

    __slots__ = ["client", "expiry", "past"]

    def __init__(self, cg: ChunkedGraph) -> None:
        self.client = cg.client
        self.expiry = cg.meta.graph_config.ROOT_LOCK_EXPIRY
        #: The first ID past those of operations: a node's opens with its layer.
        self.past = cg.get_chunk_id(layer=1, x=0, y=0, z=0)

    def checked(self, merge: np.uint64) -> np.uint64:
        """`merge`, the ID of one that is to wait. One among those of nodes raises: `found`
        looks for none there."""
        if merge >= self.past:
            raise RuntimeError(f"Operation {merge} has an ID that is to be a node's.")
        return merge

    def add(self, merge: np.uint64) -> None:
        """Have `merge`, whose log row is written, wait for anyone to make."""
        self.client.lock_by_row_key(serializers.serialize_uint64(merge), merge)

    def renew(self, merge: np.uint64, row: Row) -> None:
        """Keep `merge`, whose `row` this is, waiting once its lock half ran out."""
        if row.leased_to(self.expiry / 2) is None:
            key = serializers.serialize_uint64(merge)
            self.client.renew_lock_by_row_key(key, merge)

    def found(self, reader: np.uint64) -> list[np.uint64]:
        """The merges but `reader` that wait for anyone to make, whatever their IDs are:
        storage gives, of the whole log, the rows locked so lately that the lock holds.
        """
        rows = self.client.read_nodes(
            start_id=np.uint64(0),
            end_id=self.past,
            properties=[_LOCK, _FOR_GOOD],
            start_time=datetime.now(timezone.utc) - self.expiry,
        )
        waits = [one for one, cells in rows.items() if _LOCK in cells]
        return [one for one in waits if _FOR_GOOD not in rows[one] and one != reader]

    def claim(self, merges: Iterable[np.uint64], by: np.uint64) -> list[np.uint64]:
        """Have `by` decide of those of `merges` that nobody does yet; returns them."""
        merges = list(merges)
        keys = map(serializers.serialize_uint64, merges)
        client = self.client
        locks.each(client, client.lock_by_row_key_indefinitely, keys, by)
        rows = zip(merges, rows_of(self.client, merges))
        return [one for one, row in rows if row.claimed_by == by]

    def release(self, merges: Iterable[np.uint64], by: np.uint64) -> None:
        """Have `merges`, those claimed by `by`, be anyone's to claim again."""
        keys = map(serializers.serialize_uint64, merges)
        client = self.client
        locks.each(client, client.unlock_indefinitely_locked_by_row_key, keys, by)

    def claim_own(self, merge: np.uint64) -> np.uint64 | None:
        """Who has the claim on `merge` once its own process asked for it: that one, by
        the ID of the merge, unless another does. None where that one just let it go."""
        key = serializers.serialize_uint64(merge)
        self.client.lock_by_row_key_indefinitely(key, merge)
        return rows_of(self.client, [merge])[0].claimed_by


class Taken(locks.RootLock):
    """The lock a combined operation runs under: its objects are taken before the run, in
    turn and each asked for once, and the run enters it holding them."""

    __slots__ = []

    def __init__(self, cg: ChunkedGraph, operation_id: np.uint64) -> None:
        super().__init__(cg, types.empty_1d, operation_id=operation_id)
        self.locked_root_ids = types.empty_1d

    @contextmanager
    def renewed(self) -> Generator[Taken]:
        """
        Within it the locks taken do not run out, however long that is, and it ends with
        none held: a thread renews them, which stands still or ends with the process. The
        write finds a renewal that was refused, as it locks for good only what is held.
        """
        client, expiry = self.cg.client, self.cg.meta.graph_config.ROOT_LOCK_EXPIRY
        ended = threading.Event()

        def renew() -> None:
            while not ended.wait(expiry.total_seconds() / 3):
                client.renew_locks(self.locked_root_ids, self.operation_id)

        thread = threading.Thread(target=renew, daemon=True)
        thread.start()
        try:
            yield self
        finally:
            ended.set()
            thread.join()
            self.let_go(self.locked_root_ids)

    def __enter__(self) -> Taken:
        """Each lock is asked for again: the edit's time is that of the oldest, and is to
        be later than any edit before it on any of the objects."""
        if not self.cg.client.renew_locks(self.locked_root_ids, self.operation_id):
            raise LockingError("An object taken along is no longer held.")
        self.lock_acquired = True
        # An object can have been read before it was seen whole and held.
        forget(self.cg)
        if self.meanwhile is not None:
            self.meanwhile()
        return self

    def __exit__(self, *raised) -> None:
        self.let_go(self.locked_root_ids)

    def hold_free(self, root_ids: np.ndarray) -> np.ndarray:
        """Hold those of `root_ids` that are live, free and over a whole tree, each as it
        is; returns them."""
        asked = root_ids[unfinished.are_whole(self.cg, root_ids)]
        self.locked_root_ids = union1d(self.locked_root_ids, asked)
        client = self.cg.client
        locks.each(client, client.lock_root, asked, self.operation_id)
        # Read once locked: not every storage refuses the lock on a replaced root.
        rows = rows_of(self.cg.client, asked)
        held = [
            row.is_last_locked_by(self.operation_id) and not row.replaced
            for row in rows
        ]
        held = np.array(held, dtype=bool)
        self.let_go(asked[~held])
        for root in asked[held]:
            self.future_root_ids_d.setdefault(root, types.empty_1d)
        return asked[held]

    def let_go(self, root_ids: np.ndarray) -> None:
        """Hold `root_ids`, some of those held, no longer."""
        client = self.cg.client
        locks.each(client, client.unlock_root, root_ids, self.operation_id)
        self.locked_root_ids = setdiff1d(self.locked_root_ids, root_ids)
