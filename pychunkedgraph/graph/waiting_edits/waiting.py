"""
An edit that waits: from the refusal its first try met to its answer.

`execute` stands in the place of `GraphEditOperation.execute_past_dead` and starts where
that fails before the edit held its objects, so one that meets nobody runs nothing else of
this package. With `PCG_WAITING_EDITS_ENABLED` off no edit does, and each asks for its
locks a few times, as `RootLock` has it.

A merge that waits holds the lock on its own row of the operation log, by which any
process finds it, `locked.Waiters`. Whichever edit first sees its objects free goes next,
and a merge takes along each that waits and links up with its own. Two rules hold in
whatever order things happen:

- Whoever makes a merge holds its two objects, from before it decides to until the merge
  is written.
- Who decides of a merge that waits is told by a claim on its log row: a combined
  operation, which holds its objects by then, or its own process, as it goes alone or
  gives it up. That one decides after all once whoever has the claim can write no more.
  The claim of whoever decided stays, so nobody takes that merge along any more.

So a merge is made at most once, and nobody is told that theirs failed while it is made.
Neither rests on what operation IDs are like, on how many merges wait or how long an edit
takes, or on what the clock of a server says.
"""

# pylint: disable=protected-access

from __future__ import annotations

import random
import time
from collections.abc import Generator
from contextlib import contextmanager
from datetime import timedelta
from functools import partial

import numpy as np
from kvdbclient.id_arrays import setdiff1d, unique

from ... import switches
from .. import attributes, basetypes, types
from ..cache import forget, request_scope
from ..edits import locks, unfinished
from ..edits.dry_run import is_dry_run
from ..exceptions import LockingError
from ..operation import GraphEditOperation, MergeOperation
from .combined import CombinedMergeOperation
from .locked import Row, Taken, Waiters, rows_of

# Whether an edit waits for its turn: read once, as this module is imported.
WAITS = switches.on("PCG_WAITING_EDITS_ENABLED")

#: The seconds between two looks of an edit that waits, and the longest a person is kept
#: waiting for its turn.
LOOK_S, WAIT_S = 0.2, 10.0

_LOGS = attributes.OperationLogs
_CREATED, _FAILED = _LOGS.StatusCodes.CREATED.value, _LOGS.StatusCodes.EXCEPTION.value


def execute(edit: GraphEditOperation, alone: bool = False) -> GraphEditOperation.Result:
    """What `edit` makes, once its turn comes where another holds its objects. A merge not
    asked to go `alone` can be made with others, as one edit."""
    if not WAITS or is_dry_run():
        return edit.execute_past_dead()
    last: locks.RootLock | None = None

    def lock(root_ids: np.ndarray, **asked) -> locks.RootLock:
        nonlocal last
        last = locks.RootLock(edit.cg, root_ids, tries=1, **asked)
        return last

    edit.root_lock = lock
    try:
        return edit.execute_past_dead()
    except Exception as error:
        if edit._log_created is not None:
            raise
        # Its locks refused, or what it read of its objects half-written by another: once
        # they are whole and free, whatever its run raises is so.
        refused = error
    # Nothing is written under the operation ID of a lock that was refused.
    unused = last.operation_id if last and not last.lock_acquired else None
    return _Waiting(edit, refused, alone, unused).until_made()


def _goes_with_others(edit: GraphEditOperation) -> bool:
    """Whether `edit` can be made with others: a merge of two objects by one pair, on a
    graph object whose edits send a message, as one of these speaks for all."""
    return (
        isinstance(edit, MergeOperation)
        and len(edit.added_edges) == 1
        and not (edit.allow_same_segment_merge or edit.stitch_mode)
        and edit.cg.publish_finished is not None
    )


def _linked(
    own: list[int], pairs: dict[np.uint64, list[int]]
) -> dict[np.uint64, list[int]]:
    """Of merges of `pairs`, their two roots by operation ID, counted in that order after
    one of `own`: those that join two objects the ones before left apart, and that link up
    with `own` through one another."""
    groups: dict[int, set[int]] = {}

    def join(one: int, other: int) -> bool:
        mine, its = (groups.setdefault(root, {root}) for root in (one, other))
        if mine is its:
            return False
        mine |= its
        groups.update(dict.fromkeys(its, mine))
        return True

    join(*own)
    joining = {merge: pair for merge, pair in pairs.items() if join(*pair)}
    return {merge: pair for merge, pair in joining.items() if pair[0] in groups[own[0]]}


class _Waiting:
    """One edit that waits, `refused` what its first try raised, and `unused` the
    operation ID that one asked for its locks by."""

    def __init__(
        self,
        edit: GraphEditOperation,
        refused: Exception,
        alone: bool,
        unused: np.uint64 | None = None,
    ) -> None:
        self.edit, self.cg, self.refused = edit, edit.cg, refused
        #: An operation ID by which nothing is written, no merge claimed.
        self.unused = unused
        #: The roots over its supervoxels; none before a climb found every one.
        self.roots = types.empty_1d
        #: When its time began, which stands still while another makes it.
        self.since = time.monotonic()
        #: Whether an error is its answer: that of its own run, or of one it led, begun.
        self.told = False
        #: Whether it goes with no other, as a merge does that one took along in vain.
        self.alone = alone or not _goes_with_others(edit)
        #: The operation its log row is, for a merge another can make; None else.
        self.operation_id: np.uint64 | None = None
        self.waiters = Waiters(self.cg)
        if not self.alone:
            self.operation_id = self.waiters.checked(self._unused_id())
            self.unused = None
            try:
                self.cg.client.write([self._log_row(_CREATED)])
                self.waiters.add(self.operation_id)
            except Exception:
                # The lock can be there all the same, and the merge be taken along.
                if self._withdraw():
                    raise

    @property
    def expiry(self) -> timedelta:
        """How long a lock not renewed holds."""
        return self.waiters.expiry

    def _unused_id(self) -> np.uint64:
        """`unused`, asked for only when it has none."""
        if self.unused is None:
            self.unused = self.cg.id_client.create_operation_id()
        return self.unused

    def until_made(self) -> GraphEditOperation.Result:
        """Look at its objects until it is made, by its own process or another's. Raises
        what its run does, and a `LockingError` once its time is up."""
        with request_scope(self.cg):
            while time.monotonic() - self.since < WAIT_S or not self._withdraw():
                time.sleep(LOOK_S * random.uniform(0.75, 1.25))
                try:
                    made = self._look()
                except Exception:
                    # An error before its run is told only once no other makes it.
                    if self.told or self._withdraw():
                        raise
                    continue
                if made is not None:
                    return made
        refused = self.refused
        if not isinstance(refused, LockingError):
            refused = LockingError("Its objects were not whole in time.")
            refused.__cause__ = self.refused
        refused.operation_id = self.operation_id
        raise refused

    def _look(self) -> GraphEditOperation.Result | None:
        """What was made of it, by another or, its objects free, by itself; None when it
        is to look again."""
        for _ in range(2):
            own, seen = self._seen()
            if own.claimed_by is not None:
                made = self._made_with_others(own, seen)
                if made is not None:
                    return made
            elif not self.alone:
                self.waiters.renew(self.operation_id, own)
            if seen and not any(row.replaced for row in seen):
                break
            # Its supervoxels lie under other roots than those read, if any were.
            self._climb()
            if not self.roots.size:
                return None
        else:
            return None
        if not all(row.is_free(self.expiry) for row in seen):
            return None
        # One whose two objects are one by now is told so by its own run.
        goes_alone = self.alone or self.roots.size < 2
        waiting = [] if goes_alone else self.waiters.found(self.operation_id)
        return self._lead(waiting) if waiting else self._go_alone()

    def _seen(self) -> tuple[Row, list[Row]]:
        """Its log row, one of no cell for an edit that has none yet, and the rows of its
        roots, all by one read."""
        if self.operation_id is None:
            return Row(), rows_of(self.cg.client, self.roots)
        own, *seen = rows_of(self.cg.client, [self.operation_id, *self.roots])
        return own, seen

    def _climb(self) -> None:
        """Find the roots of the newest whole trees over its supervoxels: while another
        edit writes one, or once it died writing it, the root that one holds. One of no
        parent is not in the graph, whoever writes: that is what its first try met."""
        forget(self.cg)
        sides = np.concatenate(self.edit._sides())
        if not np.all(self.cg.get_parents(sides, fail_to_zero=True)):
            raise self.refused
        roots = unique(self.cg.get_whole_roots(sides))
        self.roots = roots if roots.all() else types.empty_1d

    def _made_with_others(
        self, own: Row, seen: list[Row]
    ) -> GraphEditOperation.Result | None:
        """
        What the combined operation that claimed it, by its `own` row, made of it, once
        that has ended. None while that one holds its objects, whose rows are `seen`, and
        when it left it: it is its own process's from then on. The message is that one's,
        so this names no level 2 node to mesh.
        """
        if own.made_in is not None:
            forget(self.cg)
            if unfinished.has_ended(self.cg, own.made_in):
                made = self.cg.client.read_node(own.made_in, properties=_LOGS.RootID)
                return GraphEditOperation.Result(
                    self.operation_id, made[0].value, types.empty_1d, self.roots
                )
        held = any(row.leased_to(self.expiry) == own.claimed_by for row in seen)
        if held or not self.alone:
            self.since = time.monotonic()
        self.alone = True
        return None

    def _go_alone(self) -> GraphEditOperation.Result | None:
        """Its own run, by its own operation ID where it has one. None when another got
        its objects first, or had made it by the time it held them, and when another took
        them as this run looked them up, which can have read half of what that one wrote.
        """
        self.edit.root_lock = self._own_lock
        try:
            return self.edit.execute(operation_id=self.operation_id)
        except Exception as error:
            self.told = self.edit._log_created is not None
            if self.told or not isinstance(error, LockingError) and self._still_free():
                raise
        return None

    def _still_free(self) -> bool:
        """Whether its objects are free and none is replaced since they were last seen so:
        then nobody wrote them in between."""
        _, seen = self._seen()
        return not any(row.replaced or not row.is_free(self.expiry) for row in seen)

    @contextmanager
    def _own_lock(self, root_ids: np.ndarray, **asked) -> Generator[locks.RootLock]:
        """The lock of its own run, refused when another had made it by then. Whoever
        claimed it and had not can write it no more, as this holds its objects."""
        lock = locks.RootLock(self.cg, root_ids, tries=1, **asked)
        if lock.operation_id is None:
            lock.operation_id = self._unused_id()
        with lock:
            held = rows_of(self.cg.client, lock.locked_root_ids)
            if any(row.replaced for row in held):
                raise LockingError("Another replaced its objects.")
            if self.operation_id is not None:
                if not self._decides():
                    raise LockingError("Another made it.")
                self.alone = True
            yield lock

    def _lead(self, waiting: list[np.uint64]) -> GraphEditOperation.Result | None:
        """Its merge made as one edit with those of `waiting` it can take along, or alone
        with none. None when another got its objects first, and when that edit failed.
        """
        with Taken(self.cg, self._unused_id()).renewed() as lock:
            if lock.hold_free(self.roots).size < self.roots.size:
                return None
            # Whoever reads a claim judges by its ID whether its maker can still write, so
            # one that can have claimed a merge leads no second time.
            self.unused = None
            merges = self._take_along(lock, waiting)
            if merges:
                return self._made_together(lock, merges)
        return self._go_alone()

    def _take_along(
        self, lock: Taken, waiting: list[np.uint64]
    ) -> dict[np.uint64, MergeOperation]:
        """
        The merges of `waiting` to make with this one, by operation ID, with `lock` on
        their objects and the claim on each and on this one its operation's. It leaves
        each it cannot hold or claim, or that links up through such a one alone, and all
        of them when another claimed this one before.
        """
        forget(self.cg)
        records = self.cg.client.read_log_entries(waiting)
        read = partial(MergeOperation.from_log_record, self.cg)
        merges = {one: read(records[one]) for one in waiting if one in records}
        svs = [merge.added_edges.ravel() for merge in merges.values()]
        svs = np.concatenate([types.empty_1d, *svs])
        roots = self.cg.get_roots(svs, fail_to_zero=True).reshape(-1, 2).tolist()
        own, itself = self.roots.tolist(), self.operation_id
        pairs = {one: pair for one, pair in zip(merges, roots) if all(pair)}
        pairs = _linked(own, pairs)

        others = {root for pair in pairs.values() for root in pair}.difference(own)
        held = lock.hold_free(np.array(sorted(others), dtype=basetypes.NODE_ID))
        out = others.difference(held.tolist())
        pairs = _linked(own, {m: p for m, p in pairs.items() if out.isdisjoint(p)})
        got = self.waiters.claim([itself, *pairs] if pairs else [], lock.operation_id)
        still = {one: pairs[one] for one in got if itself in got and one != itself}
        pairs = _linked(own, still)
        taken = [itself, *pairs] if pairs else []
        self.waiters.release(set(got).difference(taken), lock.operation_id)
        kept = [*own, *(root for pair in pairs.values() for root in pair)]
        kept = np.array(kept, dtype=basetypes.NODE_ID)
        lock.let_go(setdiff1d(lock.locked_root_ids, kept))
        return {one: merges[one] for one in pairs}

    def _made_together(
        self, lock: Taken, merges: dict[np.uint64, MergeOperation]
    ) -> GraphEditOperation.Result | None:
        """It and `merges` made as one edit under `lock`. None when that failed with no
        row of a tree written: each merge is then its own process's again.
        """
        combined = CombinedMergeOperation(
            self.cg, {self.operation_id: self.edit, **merges}
        )

        def held(*_, meanwhile, **__) -> Taken:
            lock.meanwhile = meanwhile
            return lock

        combined.root_lock = held
        roots = lock.locked_root_ids
        try:
            made = combined.execute(operation_id=lock.operation_id)
        except Exception:
            # No row of a tree goes in before every object is locked for good.
            held = unfinished.held_by(self.cg, roots, lock.operation_id)
            self.told = bool(held.any())
            if self.told:
                raise
            return None
        self.told = True
        self.cg.publish_finished(combined.user_id, made)
        return made._replace(
            operation_id=self.operation_id, new_lvl2_ids=types.empty_1d
        )

    def _withdraw(self) -> bool:
        """Have no other make it from here on, its log row marked failed. False where one
        makes it, or did; a `LockingError` tells of one whose process died in its write.
        """
        if self.operation_id is None:
            return True
        if not self._decides():
            return False
        self.cg.client.write([self._log_row(_FAILED, str(self.refused))])
        return True

    def _decides(self) -> bool:
        """
        Whether its own process has the claim on it, for good, in the place of whoever
        claimed it and can write it no more. That a claim is its own keeps others from the
        merge: its lock can still look held to a server whose clock is behind. False where
        another makes it, or did.
        """
        merge = self.operation_id
        while (by := self.waiters.claim_own(merge)) != merge:
            if by is not None:
                if not self._is_left_by(by):
                    return False
                self.waiters.release([merge], by)
        return True

    def _is_left_by(self, combined: np.uint64) -> bool:
        """Whether the `combined` operation that claimed it did not make it and can write
        it no more: it locks for good only what it was the last to lock."""
        forget(self.cg)
        roots = self.cg.get_whole_roots(np.concatenate(self.edit._sides()))
        rows = rows_of(self.cg.client, unique(roots[roots != 0]))
        if any(row.leased_to(self.expiry) == combined for row in rows):
            return False
        if any(row.claimed_by == combined for row in rows):
            raise LockingError(unfinished.told(combined))
        if rows and all(row.is_last_locked_by(combined) for row in rows):
            # Its locks ran out and no other took them since: it could go on yet, but the
            # objects are free, and this merge takes them at its next look.
            return False
        # Read last: whoever let go of the objects had named itself by then or never will.
        return rows_of(self.cg.client, [self.operation_id])[0].made_in is None

    def _log_row(self, status: int, exception: str = "") -> object:
        """Its log row, with no time of an edit: it has none before it is made."""
        return self.edit._create_log_record(
            operation_id=self.operation_id,
            timestamp=None,
            operation_ts=None,
            new_root_ids=types.empty_1d,
            status=status,
            exception=exception,
        )
