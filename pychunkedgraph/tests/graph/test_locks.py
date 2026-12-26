"""The locks an edit takes: on roots, on chunks and on downsample blocks."""

import re
import threading
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from time import sleep
from typing import NamedTuple
from unittest.mock import MagicMock

import networkx as nx
import numpy as np
import pytest

from ..helpers import (
    RowKeyLockRegistry,
    SV,
    build_graph,
    make_cg_with_row_key_lock_registry,
)
from .waiting_edits.helpers import SHORT, lease
from ...graph import attributes, exceptions
from ...graph.chunkedgraph import ChunkedGraph
from ...graph.edits import locks
from ...graph.edits.locks import (
    DownsampleBlockLock,
    IndefiniteL2ChunkLock,
    IndefiniteRootLock,
    L2ChunkLock,
    RootLock,
    _downsample_block_lock_row_key,
    _l2_chunk_lock_row_key,
)
from ...graph.edits.unfinished import DEAD_AFTER
from ...graph.lineage import get_future_root_ids


def test_no_request_outlives_the_time_after_which_its_edit_counts_as_dead():
    """Or another process would finish an edit that is still being written."""
    settings = Path(__file__).resolve().parents[3] / "uwsgi.ini"
    limit = re.search(r"^harakiri = (\d+)$", settings.read_text(), re.MULTILINE)
    assert timedelta(seconds=int(limit[1])) <= DEAD_AFTER


class Asked(NamedTuple):
    """One root, and two operations that ask for its lock."""

    cg: ChunkedGraph
    sv: dict[str, np.uint64]
    root: np.uint64
    one: np.uint64
    other: np.uint64

    def lock(
        self, operation: np.uint64, for_good: bool = False, **tries
    ) -> list[np.uint64]:
        """The roots the client locks for `operation`, by those that replaced the root;
        none when it is refused."""
        client, later = self.cg.client, get_future_root_ids(self.cg, self.root)
        ask = client.lock_roots_indefinitely if for_good else client.lock_roots
        locked, roots, *_ = ask(
            root_ids=[self.root],
            operation_id=operation,
            future_root_ids_d={self.root: later},
            **tries,
        )
        return list(roots) if locked else []


class TestGraphLocks:
    @pytest.fixture
    def asked(self, gen_graph) -> Asked:
        """
        No connection between 1, 2 and 3
        ┌─────┬─────┐
        │  A¹ │  B¹ │
        │  1  │  3  │
        │  2  │     │
        └─────┴─────┘
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a1": SV(seg=1), "a2": SV(seg=2), "b1": SV(x=1, seg=1)},
        )
        one, other = (cg.id_client.create_operation_id() for _ in range(2))
        return Asked(cg, sv, cg.get_root(sv["a1"]), one, other)

    @pytest.mark.timeout(30)
    def test_a_root_is_one_operation_s_until_it_lets_go(self, asked):
        assert asked.lock(asked.one) == [asked.root]
        assert not asked.lock(asked.other)
        assert asked.cg.client.unlock_root(asked.root, asked.one)
        assert asked.lock(asked.other)

    @pytest.mark.timeout(30)
    def test_a_lock_not_renewed_runs_out(self, asked):
        lease(asked.cg, SHORT)
        assert asked.lock(asked.one) and not asked.lock(asked.other)
        assert asked.cg.client.renew_locks([asked.root], asked.one)
        sleep(SHORT.total_seconds())
        assert asked.lock(asked.other, max_tries=10, waittime_s=0.5)

    @pytest.mark.timeout(30)
    def test_the_root_that_replaced_the_one_asked_is_locked(self, asked):
        pair = [asked.sv["a1"], asked.sv["a2"]]
        made = asked.cg.add_edges("Chuck Norris", pair, affinities=1.0)
        locked = asked.lock(asked.other, max_tries=10, waittime_s=0.5)
        assert locked == made.new_root_ids.tolist()

    @pytest.mark.timeout(30)
    @pytest.mark.parametrize("held_before", [False, True])
    def test_a_lock_for_good_holds_until_it_is_let_go(self, asked, held_before):
        """Also past the end of the lock that runs out, where its operation has both."""
        lease(asked.cg, SHORT)
        if held_before:
            assert asked.lock(asked.one)
        assert asked.lock(asked.one, for_good=True)
        if held_before:
            sleep(SHORT.total_seconds())
        assert not asked.lock(asked.other)
        client = asked.cg.client
        assert client.unlock_indefinitely_locked_root(asked.root, asked.one)
        assert asked.lock(asked.other)


_ROOT, _LATER, _OPERATION = (np.uint64(one) for one in (100, 101, 10))


def _root_lock(cg, **named) -> RootLock:
    return RootLock(cg, [_ROOT], **{"operation_id": _OPERATION, **named})


def _indefinite_root_lock(cg, **named) -> IndefiniteRootLock:
    later = {"future_root_ids_d": defaultdict(list)}
    return IndefiniteRootLock(cg, _OPERATION, [_ROOT], **{**later, **named})


class TestRootLocks:
    """What the two root locks ask of the client, which is a stand-in."""

    @pytest.fixture
    def cg(self) -> MagicMock:
        """One root with its row, which replaced none, which none replaced or holds. The
        client locks it and, as if it had been replaced, another."""
        cg = MagicMock()
        cg.id_client.create_operation_id.return_value = np.uint64(42)
        cg.client.lock_roots.return_value = True, [_ROOT, _LATER]
        cg.client.lock_roots_indefinitely.return_value = True, [_ROOT, _LATER], []
        cg.client.renew_locks.return_value = True
        whole = {_ROOT: {attributes.Hierarchy.Child: [MagicMock()]}}
        cg.client.read_nodes.side_effect = lambda node_ids, properties: (
            whole if isinstance(properties, list) else {}
        )
        return cg

    @pytest.fixture(params=["until it runs out", "for good"])
    def kind(self, request, cg):
        """How one is made, and the client's calls that take it and let it go."""
        client = cg.client
        if request.param == "for good":
            unlock = client.unlock_indefinitely_locked_root
            return _indefinite_root_lock, client.lock_roots_indefinitely, unlock
        return _root_lock, client.lock_roots, client.unlock_root

    def test_each_root_locked_is_let_go(self, cg, kind, monkeypatch):
        """Also after one that could not be, which is logged alone."""
        make, _, unlock = kind
        warned = []
        monkeypatch.setattr(locks.logger, "warning", warned.append)
        for raised in (None, RuntimeError("unlock failed")):
            unlock.reset_mock(side_effect=True)
            unlock.side_effect = raised
            with make(cg):
                unlock.assert_not_called()
            asked = sorted(call.args for call in unlock.call_args_list)
            assert asked == [(_ROOT, _OPERATION), (_LATER, _OPERATION)]
        assert len(warned) == 2 and all("unlock failed" in one for one in warned)

    def test_with_privileged_mode_none_is_asked_for(self, cg, kind):
        make, lock, unlock = kind
        with make(cg, privileged_mode=True):
            pass
        for call in (lock, unlock, cg.client.renew_locks):
            call.assert_not_called()

    def test_a_refused_lock_raises_and_lets_go_of_none(self, cg, kind):
        make, lock, unlock = kind
        lock.return_value = False, [], [_ROOT]
        if make is _root_lock:
            lock.return_value = False, []
        refused = "Could not acquire root lock|have been locked indefinitely"
        with pytest.raises(exceptions.LockingError, match=refused):
            with make(cg):
                raise AssertionError("it is held")
        one = make(cg)
        one.__exit__(None, None, None)
        unlock.assert_not_called()

    def test_a_root_lock_draws_its_operation_s_id_where_it_is_given_none(self, cg):
        with _root_lock(cg, operation_id=None) as lock:
            assert lock.operation_id == 42 and lock.lock_acquired
            assert lock.locked_root_ids == [_ROOT, _LATER]

    def test_no_lock_for_good_where_the_other_ran_out(self, cg):
        cg.client.renew_locks.return_value = False
        with pytest.raises(exceptions.LockingError, match="Could not renew locks"):
            with _indefinite_root_lock(cg):
                raise AssertionError("it is held")
        cg.client.lock_roots_indefinitely.assert_not_called()

    def test_a_lock_for_good_finds_the_successors_it_is_not_given(
        self, cg, monkeypatch
    ):
        later = nx.DiGraph([(_ROOT, np.uint64(200)), (_ROOT, np.uint64(300))])
        monkeypatch.setattr(locks, "lineage_graph", lambda *_, **__: later)
        with _indefinite_root_lock(cg, future_root_ids_d=None) as lock:
            assert lock.future_root_ids_d[_ROOT].tolist() == [200, 300]

    def test_a_write_that_fails_keeps_its_lock_for_good(self, cg):
        """Some of its rows may be in, so no edit goes on before one finishes it."""
        with pytest.raises(ValueError, match="boom"):
            with _indefinite_root_lock(cg):
                raise ValueError("boom")
        cg.client.unlock_indefinitely_locked_root.assert_not_called()


#: The row locks: their kind, the row's key, its length, and three of what each locks.
_ROW_LOCKS = {
    "chunks": (L2ChunkLock, _l2_chunk_lock_row_key, 10, [1, 2, 5]),
    "blocks": (
        DownsampleBlockLock,
        _downsample_block_lock_row_key,
        26,
        [(0, 0, 0), (1, 0, 0), (5, 5, 5)],
    ),
}


class TestRowLocks:
    """The chunk lock of a supervoxel split and the block lock of a downsample."""

    @pytest.fixture(params=list(_ROW_LOCKS))
    def kind(self, request, monkeypatch):
        kind, *rest = _ROW_LOCKS[request.param]
        monkeypatch.setattr(kind, "_ACQUIRE_BACKOFF_BASE_SEC", 0.01)
        return kind, *rest

    @pytest.fixture
    def registry(self) -> RowKeyLockRegistry:
        return RowKeyLockRegistry()

    @pytest.fixture
    def cg(self, registry):
        return make_cg_with_row_key_lock_registry(registry)

    def test_the_keys_of_rows_that_lie_close_scatter(self, kind):
        """One for each, the same each time, whose first bytes do not cluster."""
        _, key, length, (one, *_) = kind
        near = [at if one == 1 else (at, 0, 0) for at in range(256)]
        keys = [key(one) for one in near]
        assert keys == [key(one) for one in near] and len(set(keys)) == 256
        assert {len(one) for one in keys} == {length}
        assert len({one[0] for one in keys}) > 128

    def test_locks_that_share_no_row_are_held_at_once(self, kind, registry, cg):
        lock, key, _, (one, two, other) = kind
        with lock(cg, [two, one], np.uint64(42)):
            with lock(cg, [other], np.uint64(43)):
                held = {key(one): 42, key(two): 42, key(other): 43}
                assert registry._held == held
        assert registry._held == {}

    def test_one_that_shares_a_row_waits_until_it_is_let_go(self, kind, registry, cg):
        lock, _, _, (one, two, _) = kind
        entered, let_go = threading.Event(), threading.Event()

        def second() -> None:
            with lock(cg, [one, two], np.uint64(2)):
                assert let_go.is_set()
                entered.set()

        waiting = threading.Thread(target=second)
        with lock(cg, [two], np.uint64(1)):
            waiting.start()
            assert not entered.wait(0.05)
            let_go.set()
        waiting.join(timeout=5)
        assert entered.is_set() and registry._held == {}

    def test_all_are_held_or_none(self, kind, registry, cg, monkeypatch):
        lock, key, _, (one, two, _) = kind
        monkeypatch.setattr(lock, "_MAX_ACQUIRE_ATTEMPTS", 2)
        registry.lock_by_row_key(key(two), np.uint64(99))
        with pytest.raises(exceptions.LockingError, match="after 2 attempts"):
            with lock(cg, [one, two], np.uint64(1)):
                raise AssertionError("they are held")
        assert registry._held == {key(two): 99}


class TestIndefiniteL2ChunkLock:
    """The chunk locks of a supervoxel split's write: held for good and named in the
    operation's log row, until the write ends or a later run of a dead one ends it."""

    _DIED, _CHUNKS = np.uint64(42), [np.uint64(one) for one in (3, 1, 2)]

    @pytest.fixture
    def registry(self) -> RowKeyLockRegistry:
        return RowKeyLockRegistry()

    @pytest.fixture
    def cg(self, registry):
        return make_cg_with_row_key_lock_registry(registry)

    @staticmethod
    def _scopes(cg) -> list[list[int]]:
        """The chunks each write of the log row named."""
        rows = [call.args[1] for call in cg.client.mutate_row.call_args_list]
        column = attributes.OperationLogs.L2ChunkLockScope
        return [row[column].tolist() for row in rows if column in row]

    def _held(self) -> dict[bytes, np.uint64]:
        return {_l2_chunk_lock_row_key(one): self._DIED for one in self._CHUNKS}

    def test_it_is_held_and_logged_until_the_write_ends(self, registry, cg):
        with IndefiniteL2ChunkLock(cg, self._CHUNKS, self._DIED):
            assert registry._held_indefinite == self._held()
            assert self._scopes(cg) == [[1, 2, 3]]
        assert registry._held_indefinite == {}
        assert self._scopes(cg) == [[1, 2, 3], []]

    def test_a_write_that_fails_keeps_both(self, registry, cg):
        """Some of it may be in, so no split goes on there."""
        with pytest.raises(ValueError, match="boom"):
            with IndefiniteL2ChunkLock(cg, self._CHUNKS, self._DIED):
                raise ValueError("boom")
        assert registry._held_indefinite == self._held()
        assert self._scopes(cg) == [[1, 2, 3]]

    def test_one_that_shares_a_chunk_is_refused_with_none_held(self, registry, cg):
        chunk, *_ = self._CHUNKS
        with IndefiniteL2ChunkLock(cg, [chunk], self._DIED):
            with pytest.raises(exceptions.LockingError, match="another op holds one"):
                with IndefiniteL2ChunkLock(cg, self._CHUNKS, np.uint64(2)):
                    raise AssertionError("it is held")
            held = {_l2_chunk_lock_row_key(chunk): self._DIED}
            assert registry._held_indefinite == held

    def test_the_run_that_ends_a_dead_write_holds_what_that_left(
        self, registry, cg, monkeypatch
    ):
        """Those locks refuse every other operation the chunks; its own run enters both
        locks past them, asks for none, logs nothing more and lets go of them."""
        monkeypatch.setattr(L2ChunkLock, "_MAX_ACQUIRE_ATTEMPTS", 1)
        monkeypatch.setattr(L2ChunkLock, "_ACQUIRE_BACKOFF_BASE_SEC", 0)
        registry._held_indefinite = self._held()
        with pytest.raises(exceptions.LockingError, match="Could not acquire L2 chunk"):
            with L2ChunkLock(cg, self._CHUNKS, np.uint64(99)):
                raise AssertionError("they are held")
        again = dict(operation_id=self._DIED, privileged_mode=True)
        with L2ChunkLock(cg, self._CHUNKS, **again):
            assert registry._held == {}
            with IndefiniteL2ChunkLock(cg, self._CHUNKS, **again):
                assert registry._held_indefinite == self._held()
                assert self._scopes(cg) == []
            assert registry._held_indefinite == {} and self._scopes(cg) == [[]]
