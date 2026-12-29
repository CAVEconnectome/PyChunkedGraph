"""
Edits whose write has not ended: another process still writes it, or died in it.

An edit locks every root it replaces for good before its first row, and lets go of them
once its last is in, the log row that says it succeeded. So those locks tell what the rows
alone do not: whether a tree is whole, and which edit left it half-written.
"""

from datetime import datetime, timedelta, timezone
from typing import Sequence

import numpy as np
from kvdbclient.id_arrays import isin, unique

from .. import attributes, exceptions, serializers
from ..types import empty_1d

#: How long ago an operation last locked or logged anything for its process to count as
#: dead: the server ends any request after 20 minutes, `harakiri` in `uwsgi.ini`.
DEAD_AFTER = timedelta(minutes=20)

_CHILD = attributes.Hierarchy.Child
_FORMER, _NEW = attributes.Hierarchy.FormerParent, attributes.Hierarchy.NewParent
_LOCK, _LOGS = attributes.Concurrency.IndefiniteLock, attributes.OperationLogs


def _read(cg, nodes: np.ndarray, properties) -> dict:
    """The rows of `nodes`, none asked for no node."""
    if len(nodes) == 0:
        return {}
    return cg.client.read_nodes(node_ids=nodes, properties=properties)


def _together(cells) -> np.ndarray:
    """The IDs that `cells` hold, each once."""
    return unique(np.concatenate([empty_1d, *(cell.value for cell in cells)]))


def just_before(times: Sequence) -> datetime:
    """Just before the edit whose log row holds `times`, its `OperationTimeStamp` cells,
    newest first: one finished after its process died logged a later time beside its own.
    """
    return times[-1].value - timedelta(milliseconds=1)


def have_rows(cg, roots: np.ndarray) -> np.ndarray:
    """Whether each of `roots` has its row."""
    return isin(roots, list(_read(cg, roots, _CHILD)))


def has_ended(cg, operation_id: np.uint64) -> bool:
    """Whether the operation's write is whole: its log row says so, and each root it made
    has a row, which can land after the log row's."""
    row = cg.client.read_node(operation_id, properties=[_LOGS.Status, _LOGS.RootID])
    if _LOGS.Status not in row or _LOGS.RootID not in row:
        return False
    succeeded = row[_LOGS.Status][0].value == _LOGS.StatusCodes.SUCCESS.value
    return succeeded and bool(have_rows(cg, row[_LOGS.RootID][0].value).all())


def _holders(cg, roots: np.ndarray) -> dict[np.uint64, np.uint64]:
    """By each of `roots` that is locked for good, the operation that holds it so."""
    return {root: cells[0].value for root, cells in _read(cg, roots, _LOCK).items()}


def are_whole(cg, roots: np.ndarray) -> np.ndarray:
    """
    Whether the tree under each of `roots` is all there: the root has its row, and the
    edit that made it has ended. One that has not holds every root it replaced locked for
    good, and its log row does not say it succeeded; the root's row says nothing alone, as
    an edit of an earlier version lands its rows in any order.
    """
    rows = _read(cg, roots, [_CHILD, _FORMER])
    replaced = {
        root: row[_FORMER][0].value for root, row in rows.items() if _FORMER in row
    }
    formers = _together(row[_FORMER][0] for row in rows.values() if _FORMER in row)
    holder = _holders(cg, formers)
    ended = {operation: has_ended(cg, operation) for operation in set(holder.values())}

    def is_whole(root) -> bool:
        makers = [holder.get(one) for one in replaced.get(root, ())]
        return None in makers or all(ended[maker] for maker in makers)

    whole = [root for root, row in rows.items() if _CHILD in row and is_whole(root)]
    return isin(roots, whole)


def are_open(
    cg, roots: np.ndarray, times: np.ndarray, time_stamp: datetime
) -> np.ndarray:
    """
    Whether each of `roots`, 0 for none, was being replaced at `time_stamp` by an edit that
    had not ended then, and that began no later than right after the time in step in
    `times`: so it wrote what is there since. It writes still, or its process died; or it
    was finished later, which gave the root those that replace it a time past `time_stamp`.
    """
    asked, began = unique(roots[roots != 0]), {}
    held = _holders(cg, asked)
    open_ = {one for one in set(held.values()) if not has_ended(cg, one)}
    holder = {root: one for root, one in held.items() if one in open_}
    for root, row in _read(cg, asked, [_NEW, _LOGS.OperationID]).items():
        if _NEW in row and row[_NEW][0].timestamp > time_stamp:
            holder.setdefault(root, row[_LOGS.OperationID][0].value)
    for operation in set(holder.values()):
        when = cg.client.read_node(operation, properties=_LOGS.OperationTimeStamp)
        if when:
            began[operation] = just_before(when)
    makers = [holder.get(root) for root in roots]
    since = [maker in began and began[maker] <= at for maker, at in zip(makers, times)]
    return np.array(since, dtype=bool)


def held_by(cg, roots: np.ndarray, operation_id: np.uint64) -> np.ndarray:
    """Whether `operation_id` holds each of `roots` locked for good."""
    holder = _holders(cg, roots).items()
    return isin(roots, [root for root, maker in holder if maker == operation_id])


def _dead_before() -> datetime:
    """An operation that last locked or logged anything before then is dead."""
    return datetime.now(timezone.utc) - DEAD_AFTER


def dead_holders(cg, roots: np.ndarray) -> list[np.uint64]:
    """The operations whose process died in its write, holding some of `roots` locked for
    good."""
    dead = _dead_before()
    cells = [cells[0] for cells in _read(cg, roots, _LOCK).values()]
    return sorted({cell.value for cell in cells if cell.timestamp < dead})


def began_split(cg, operation_id: np.uint64) -> bool:
    """Whether the operation ever began to write a supervoxel split, done or not."""
    cells = cg.client.read_node(operation_id, properties=_LOGS.L2ChunkLockScope)
    return any(len(cell.value) for cell in cells or ())


def claim(cg, operation_id: np.uint64, row: dict) -> bool:
    """
    Whether this process, and no other, may now finish the dead edit `operation_id`, whose
    log row holds the cells of `row`. The claim is a lock for good on that row, and stays:
    a try that failed or died is tried again by the next edit once it is as old.
    """
    if max(cells[0].timestamp for cells in row.values()) >= _dead_before():
        return False
    key = serializers.serialize_uint64(operation_id)
    if _LOCK in row:
        cg.client.unlock_indefinitely_locked_by_row_key(key, row[_LOCK][0].value)
    mine = cg.id_client.create_operation_id()
    return cg.client.lock_by_row_key_indefinitely(key, mine)


def told(operation_id: np.uint64) -> str:
    """What whoever edits an object that a dead edit left closed is told."""
    return f"Earlier edit {operation_id} is unfinished"


def landed_roots(cg, operation_id: np.uint64, old_roots: np.ndarray) -> np.ndarray:
    """
    The new roots with a row that the dead operation left, and any try at it: each that
    its log row or one of its `old_roots` names. Raises when another edit replaced one of
    these since, as an earlier version could.
    """
    rows = _read(cg, old_roots, [_NEW, _LOGS.OperationID])
    _refuse_changed(_replaced_by_others(rows, operation_id), operation_id)
    cells = [cell for row in rows.values() for cell in row.get(_NEW, ())]
    logged = cg.client.read_node(operation_id, properties=_LOGS.RootID)
    made = _together([*logged, *cells])
    return made[have_rows(cg, made)]


def hold_for(cg, operation_id: np.uint64, roots: np.ndarray) -> None:
    """
    Lock `roots` for good, each as it is, for the dead `operation_id`, or none: one that
    another edit writes on, or replaced, is that edit's. Each is looked at once locked,
    as not every storage refuses the lock on a root that was replaced.
    """
    locked = [r for r in roots if cg.client.lock_root_indefinitely(r, operation_id)]
    rows = _read(cg, roots, [_NEW, _LOGS.OperationID])
    held = held_by(cg, roots, operation_id)
    held &= ~isin(roots, _replaced_by_others(rows, operation_id))
    if not held.all():
        for root in locked:
            cg.client.unlock_indefinitely_locked_root(root, operation_id)
    _refuse_changed(roots[~held], operation_id)


def _replaced_by_others(rows: dict, operation_id: np.uint64) -> list[np.uint64]:
    """The roots of `rows` that an edit other than `operation_id` replaced."""
    return [
        root
        for root, row in rows.items()
        if _NEW in row and row[_LOGS.OperationID][0].value != operation_id
    ]


def _refuse_changed(roots, operation_id: np.uint64) -> None:
    """Raise when there are `roots`, those another edit took since `operation_id` died."""
    if len(roots):
        raise exceptions.LockingError(
            f"{[int(r) for r in roots]} changed since operation {operation_id} died."
        )
