import hashlib
import time
from typing import Callable, Iterable, Sequence, Union
from collections import defaultdict

import numpy as np
from kvdbclient.base import LOCK_WORKERS, fan_out
from kvdbclient.id_arrays import union1d, unique

from pychunkedgraph import get_logger

from .. import attributes, exceptions, get_max_time, serializers
from ..cache import forget
from ..types import empty_1d
from ..lineage import lineage_graph
from .dry_run import is_dry_run
from .unfinished import are_whole, held_by

logger = get_logger(__name__)

#: How many times a root is asked for, its row or its lock, and the seconds between.
_ROOT_TRIES, _ROOT_WAIT_S = 7, 0.5


def each(
    call: Callable[..., object], asked: Iterable[object], operation_id: np.uint64
) -> None:
    """`call`, one that takes a lock or lets it go, in the name of `operation_id` for each
    of `asked`, roots or rows, several at once. One that raised is logged alone and can
    have gone through: what holds is for the rows to tell."""
    calls = [(one, operation_id) for one in asked]
    for outcome in fan_out(call, calls, LOCK_WORKERS):
        if outcome.error is not None:
            logger.warning(f"A lock was not reached: {outcome.error}")


def _replaced_by(cg, root_ids: np.ndarray) -> dict[np.uint64, np.ndarray]:
    """
    By each of `root_ids`, the roots that replaced it, those that replaced them, and so on
    to the newest. The roots they came from are not read: there is a generation of them
    for every edit an object has had, each found only once the next is read.
    """
    import networkx as nx

    # Every root is older than this, so the walk takes no step back from any.
    graph = lineage_graph(cg, root_ids, timestamp_past=get_max_time())
    found = defaultdict(lambda: empty_1d)
    for root in root_ids:
        later = np.array(list(nx.descendants(graph, root)), dtype=np.uint64)
        found[root] = unique(later)
    return found


class RootLock:
    """Attempts to lock the requested root IDs using a unique operation ID, asking for
    them `tries` times, `_ROOT_TRIES` unless given.
    The tree under a root it locks is whole, `are_whole`.
    :raises exceptions.LockingError: throws when one or more root ID locks could not be
        acquired.
    """

    __slots__ = [
        "cg",
        "root_ids",
        "locked_root_ids",
        "lock_acquired",
        "operation_id",
        "privileged_mode",
        "future_root_ids_d",
        "tries",
    ]
    # FIXME: `locked_root_ids` is only required and exposed because `cg.client.lock_roots`
    #        currently might lock different (more recent) root IDs than requested.

    def __init__(
        self,
        cg,
        root_ids: Union[np.uint64, Sequence[np.uint64]],
        *,
        operation_id: np.uint64 = None,
        privileged_mode: bool = False,
        tries: int | None = None,
    ) -> None:
        self.cg = cg
        self.tries = tries or _ROOT_TRIES
        self.root_ids = np.atleast_1d(root_ids)
        self.locked_root_ids = []
        self.lock_acquired = False
        self.operation_id = operation_id
        # `privileged_mode` if True, override locking.
        # This is intended to be used in extremely rare cases to fix errors
        # caused by failed writes. Must be used with `operation_id`,
        # meaning only existing failed operations can be run this way.
        self.privileged_mode = privileged_mode
        self.future_root_ids_d = defaultdict(lambda: empty_1d)

    def __enter__(self):
        if not self.operation_id:
            self.operation_id = self.cg.id_client.create_operation_id()

        if is_dry_run():
            return self

        if self.privileged_mode:
            return self

        self._await_whole()
        column = attributes.Hierarchy.NewParent
        if self.cg.client.read_nodes(node_ids=self.root_ids, properties=column):
            self._find_successors()

        self.lock_acquired, self.locked_root_ids = self.cg.client.lock_roots(
            root_ids=self.root_ids,
            operation_id=self.operation_id,
            future_root_ids_d=self.future_root_ids_d,
            max_tries=self.tries,
            # The client waits after its last try too.
            waittime_s=_ROOT_WAIT_S if self.tries > 1 else 0,
        )
        if not self.lock_acquired:
            raise exceptions.LockingError("Could not acquire root lock")
        # A root locked is live as locked, a successor locked in place of its replaced
        # root too, so the write's indefinite lock takes each as it is.
        for root in self.locked_root_ids:
            self.future_root_ids_d.setdefault(root, empty_1d)
        return self

    def _await_whole(self) -> None:
        """
        Wait for the trees under the roots to be whole. A root whose edit has not ended is
        waited for as one held is: that edit still writes the tree, or its process died.
        What was read before it ended is dropped.
        """
        for left in range(self.tries - 1, -1, -1):
            whole = are_whole(self.cg, self.root_ids)
            if whole.all():
                return
            forget(self.cg)
            if left:
                time.sleep(_ROOT_WAIT_S)
        unfinished = self.root_ids[~whole].tolist()
        raise exceptions.LockingError(f"An edit has not finished writing {unfinished}.")

    def _find_successors(self) -> None:
        """Find the roots that replaced these, to be locked in their place."""
        try:
            self.future_root_ids_d = _replaced_by(self.cg, self.root_ids)
            later = np.concatenate([empty_1d, *self.future_root_ids_d.values()])
            whole = are_whole(self.cg, unique(later)).all()
        except KeyError:
            # The walk reads the children cell of each root that replaced one of these.
            whole = False
        if not whole:
            raise exceptions.LockingError(
                "An edit has not finished writing the roots that replaced these."
            )

    def hold(self, root_ids: np.ndarray) -> None:
        """
        Hold `root_ids` too, roots found live under this lock, each as it is: all of them,
        or an error. A replay in `privileged_mode` locks none: it holds the roots its
        operation's write left locked for good when it died, and no other.
        """
        if self.privileged_mode:
            held = held_by(self.cg, root_ids, self.operation_id).all()
        else:
            held = are_whole(self.cg, root_ids).all()
            if held:
                held, _ = self.cg.client.lock_roots(
                    root_ids=root_ids,
                    operation_id=self.operation_id,
                    future_root_ids_d=self.future_root_ids_d,
                    max_tries=3,
                )
        if not held:
            raise exceptions.LockingError(
                f"Could not lock the trees to repair, {np.asarray(root_ids).tolist()}."
            )
        held = np.asarray(self.locked_root_ids, dtype=np.uint64)
        self.locked_root_ids = union1d(held, root_ids)

    def __exit__(self, exception_type, exception_value, traceback):
        if is_dry_run():
            return
        if self.lock_acquired:
            each(self.cg.client.unlock_root, self.locked_root_ids, self.operation_id)


class IndefiniteRootLock:
    """
    Attempts to lock the requested root IDs using a unique operation ID.
    Assumes the root IDs have already been locked temporally.
    Also renews temporal lock before creating locking indefinitely,
    fails to lock indefinitely if the temporal lock cannot be re-acquired,
    or if another operation took a root since, for however short.

    :raises exceptions.LockingError:
    when a root ID lock cannot be renewed
    or when it has already been locked indefinitely.
    """

    __slots__ = [
        "cg",
        "root_ids",
        "acquired",
        "operation_id",
        "privileged_mode",
        "future_root_ids_d",
    ]

    def __init__(
        self,
        cg,
        operation_id: np.uint64,
        root_ids: Union[np.uint64, Sequence[np.uint64]],
        privileged_mode: bool = False,
        future_root_ids_d=None,
    ) -> None:
        self.cg = cg
        self.operation_id = operation_id
        self.root_ids = np.atleast_1d(root_ids)
        self.acquired = False
        # `privileged_mode` if True, override locking.
        # This is intended to be used in extremely rare cases to fix errors
        # caused by failed writes.
        self.privileged_mode = privileged_mode
        self.future_root_ids_d = future_root_ids_d

    def __enter__(self):
        if is_dry_run():
            return self
        if self.privileged_mode:
            return self
        if not self.cg.client.renew_locks(self.root_ids, self.operation_id):
            raise exceptions.LockingError("Could not renew locks before writing.")

        if self.future_root_ids_d is None:
            self.future_root_ids_d = _replaced_by(self.cg, self.root_ids)

        self.acquired, self.root_ids, failed = self.cg.client.lock_roots_indefinitely(
            root_ids=self.root_ids,
            operation_id=self.operation_id,
            future_root_ids_d=self.future_root_ids_d,
            leased=True,
        )
        if not self.acquired:
            raise exceptions.LockingError(
                f"{failed} have been locked indefinitely, or by another since."
            )
        return self

    def __exit__(self, exception_type, exception_value, traceback):
        if is_dry_run():
            return
        if exception_type is not None:
            # Partial bigtable hierarchy writes may have landed before
            # the exception propagated. Keep the indefinite cells held
            # so subsequent ops on these roots refuse to acquire
            # until one of them, past `DEAD_AFTER`, finishes this one
            # (`GraphEditOperation.finish`), rather than letting a
            # silent corruption slip into further edits.
            return
        if self.acquired:
            unlock = self.cg.client.unlock_indefinitely_locked_root
            each(unlock, self.root_ids, self.operation_id)


def _scattered(packed: bytes) -> bytes:
    """
    The key of the lock row of what `packed` names: a 2-byte blake2b hash, then `packed`.
    Blocks or chunks that lie close, common when a team edits one region, scatter by it
    across bigtable tablets instead of piling up in one lexicographic range, which would
    hot-spot a single tablet under concurrent load. `packed`, whole in the key, keeps it
    unique where two share the hash.
    """
    return hashlib.blake2b(packed, digest_size=2).digest() + packed


def _downsample_block_lock_row_key(block_coord) -> bytes:
    """Row key for one pyramid_block's downsample lock cell, 26 bytes: its coordinates,
    `_scattered`, a big-endian uint64 per axis, which puts no cap on the block grid."""
    return _scattered(b"".join(int(c).to_bytes(8, "big") for c in block_coord))


def _l2_chunk_lock_row_key(chunk_id) -> bytes:
    """Row key for one L2 chunk's spatial lock cell, 10 bytes: its ID, `_scattered`, which
    holds its layer and its coordinates."""
    return _scattered(int(chunk_id).to_bytes(8, "big"))


class _RowLocks:
    """
    Locks on rows of their own, `cg.client`'s generic ones by row key, in the name of one
    operation: all of them or none. They share their columns with the root locks, and the
    row key tells them apart. Each is asked for in an order every worker keeps, which
    reduces contention between workers whose rows overlap.
    """

    __slots__ = ["cg", "operation_id", "acquired_keys"]

    # Retry budget for partial-acquire failures. Each attempt releases
    # anything it got in the previous pass, then re-acquires from scratch.
    _MAX_ACQUIRE_ATTEMPTS = 7
    _ACQUIRE_BACKOFF_BASE_SEC = 0.5

    def __init__(self, cg, operation_id: np.uint64) -> None:
        self.cg = cg
        self.operation_id = np.uint64(operation_id)
        self.acquired_keys: list = []

    def _calls(self) -> tuple[Callable[..., bool], Callable[..., bool]]:
        """The client's calls that take one lock and let it go."""
        return self.cg.client.lock_by_row_key, self.cg.client.unlock_by_row_key

    def _acquire(self, keys: Iterable[bytes]) -> bool:
        """Whether every one of `keys` could be locked; none is held where one was not."""
        lock, _ = self._calls()
        for key in keys:
            if not lock(key, self.operation_id):
                self._release_acquired()
                return False
            self.acquired_keys.append(key)
        return True

    def _acquire_in_time(self, keys: list[bytes], named: str) -> None:
        """`_acquire`, with backoff while another holds one; `named` says of what the
        `LockingError` that ends the attempts is."""
        for attempt in range(self._MAX_ACQUIRE_ATTEMPTS):
            if self._acquire(keys):
                return
            time.sleep(self._ACQUIRE_BACKOFF_BASE_SEC * (2**attempt))
        raise exceptions.LockingError(
            f"Could not acquire {named} after {self._MAX_ACQUIRE_ATTEMPTS} attempts"
        )

    def _release_acquired(self) -> None:
        _, unlock = self._calls()
        each(unlock, self.acquired_keys, self.operation_id)
        self.acquired_keys = []


class DownsampleBlockLock(_RowLocks):
    """Lock a set of pyramid_blocks for the lifetime of a downsample task.

    The downsample worker holds one across read → tinybrain → write for
    every block it touches; where it cannot, it raises so the pubsub message
    ends up un-acked and redelivered.
    """

    __slots__ = ["block_coords"]

    def __init__(
        self,
        cg,
        block_coords: Sequence,
        operation_id: np.uint64,
    ) -> None:
        super().__init__(cg, operation_id)
        # Sorted by the coord tuple, not the hashed row key, so the order is
        # stable and debuggable.
        self.block_coords = sorted(
            (int(bx), int(by), int(bz)) for bx, by, bz in block_coords
        )

    def __enter__(self):
        keys = [_downsample_block_lock_row_key(coord) for coord in self.block_coords]
        named = f"downsample block locks for coords {self.block_coords}"
        self._acquire_in_time(keys, named)
        return self

    def __exit__(self, exception_type, exception_value, traceback):
        self._release_acquired()


class _ChunkLocks(_RowLocks):
    """Locks on the rows of L2 chunks."""

    __slots__ = ["chunk_ids", "privileged_mode"]

    def __init__(
        self,
        cg,
        chunk_ids: Sequence[int],
        operation_id: np.uint64,
        *,
        privileged_mode: bool = False,
    ) -> None:
        super().__init__(cg, operation_id)
        self.chunk_ids = sorted(int(c) for c in chunk_ids)
        self.privileged_mode = privileged_mode

    @property
    def keys(self) -> list[bytes]:
        return [_l2_chunk_lock_row_key(chunk_id) for chunk_id in self.chunk_ids]


class L2ChunkLock(_ChunkLocks):
    """Lock a set of L2 chunks to serialize SV splits that touch them.

    Closes the cross-root spatial race: two SV splits on overlapping L2
    chunks but distinct roots acquire disjoint root-lock sets and would
    otherwise race on seg state. This lock is held across the
    `split_supervoxel` loop (seg write + SV-level hierarchy row write)
    so the pair commits atomically.
    """

    __slots__ = []

    def _calls(self):
        # `_with_indefinite`: the temporal acquire must also refuse if the
        # indefinite column is set. Closes the crash-recovery race — a worker
        # that died holding `IndefiniteL2ChunkLock` leaves the indefinite
        # cell set, and the next op must see it rather than silently racing
        # into partial state.
        client = self.cg.client
        return client.lock_by_row_key_with_indefinite, client.unlock_by_row_key

    def __enter__(self):
        # Replay path: the crashed op's `IndefiniteL2ChunkLock` cells are
        # still set on these chunks (that's what's blocking new ops), and
        # the acquire would refuse. Mirror `RootLock`/`IndefiniteRootLock`'s
        # privileged escape hatch — skip temporal acquire, the indefinite
        # cells are our de-facto lock and they'll be released by the inner
        # `IndefiniteL2ChunkLock(privileged_mode=True)` on exit.
        if not is_dry_run() and not self.privileged_mode:
            named = f"L2 chunk locks for chunks {self.chunk_ids}"
            self._acquire_in_time(self.keys, named)
        return self

    def __exit__(self, exception_type, exception_value, traceback):
        if is_dry_run():
            return
        self._release_acquired()


class IndefiniteL2ChunkLock(_ChunkLocks):
    """Upgrade held-temporal L2 chunk locks to indefinite.

    Structurally mirrors `IndefiniteRootLock`: acquired inside the
    temporal lock (`L2ChunkLock`) context after preconditions are
    established, and held across the write phase. Doesn't expire — the
    cell persists on bigtable until explicitly released, so a worker
    that dies with writes in flight leaves the chunks marked
    indefinitely-held.

    The temporal `L2ChunkLock` must already be held by the same
    `operation_id`; the acquire filter for temporal now rejects on
    indefinite cells, so future temporal acquires on these chunks
    refuse until this lock is released.

    Durable scope: `__enter__` writes `chunk_ids` to the op-log row's
    `OperationLogs.L2ChunkLockScope` column. This persists through a
    worker crash, giving a recovery the exact chunk set to clean up
    without a bigtable-wide lock-row scan.

    `privileged_mode=True` is a recovery's escape hatch:
    skips the acquire step (the cells already exist, held by this same
    op_id from the crashed attempt), pre-populates `acquired_keys` from
    `chunk_ids` so `__exit__` still value-matches-releases those cells,
    and does not re-write the op-log scope column.
    """

    __slots__ = []

    def _calls(self):
        client = self.cg.client
        unlock = client.unlock_indefinitely_locked_by_row_key
        return client.lock_by_row_key_indefinitely, unlock

    def __enter__(self):
        if is_dry_run():
            return self
        if self.privileged_mode:
            # Recovery path: crashed op's indefinite cells already exist
            # under this op_id. Populate acquired_keys so __exit__'s
            # value-matched release deletes them after the replay writes
            # succeed.
            self.acquired_keys = self.keys
            return self
        if not self._acquire(self.keys):
            # No retry — an indefinite cell belongs to a currently-
            # running or crashed op and won't clear on its own.
            raise exceptions.LockingError(
                f"Could not upgrade L2 chunks {self.chunk_ids} to indefinite locks "
                f"(another op holds one)"
            )
        # A worker crash after this point leaves both the per-chunk
        # indefinite cells AND this field set, so recovery can locate the
        # partial-write region without a bigtable scan.
        self._log_scope(self.chunk_ids)
        return self

    def __exit__(self, exception_type, exception_value, traceback):
        if is_dry_run():
            return
        if exception_type is not None:
            # Partial OCDBT seg / bigtable SV-hierarchy writes may have
            # landed before the exception propagated. Leave the
            # indefinite cells held and the op-log scope intact so
            # subsequent ops refuse at `L2ChunkLock` acquire rather than
            # leak orphan SV IDs into downstream reads.
            return
        self._release_acquired()
        self._clear_scope_on_op_log()

    def _log_scope(self, chunk_ids: Sequence[int]) -> None:
        """Have the op-log row name `chunk_ids` as the scope."""
        chunk_ids = np.array(chunk_ids, dtype=np.uint64)
        row_key = serializers.serialize_uint64(self.operation_id)
        entry = self.cg.client.mutate_row(
            row_key,
            {attributes.OperationLogs.L2ChunkLockScope: chunk_ids},
        )
        self.cg.client.write([entry])

    def _clear_scope_on_op_log(self):
        """Clear the scope record on normal exit — op completed or was
        cleanly rolled back, so no partial state needs recovery. Overwrites
        with an empty array; a subsequent `read_log_entries` returns an
        empty scope (recovery skips). Best-effort; failures here are
        logged but don't propagate.
        """
        try:
            self._log_scope([])
        except Exception as e:
            logger.warning(f"Failed to clear L2ChunkLockScope on op-log row: {e}")
