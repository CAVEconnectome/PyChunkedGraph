"""Integration tests for RootLock using real graph operations through the BigTable emulator.

Tests lock acquisition, release, and behavior on operation failure.
"""

import copy
import threading
import time
from functools import partial
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pytest

from ..helpers import SV, StorageReads, build_graph, spy, while_written
from ...graph import attributes, exceptions, serializers, waiting_edits
from ...graph.cache import request_scope
from ...graph.edits import locks
from ...graph.edits.locks import RootLock
from ...graph.edits.unfinished import are_whole
from ...graph.lineage import get_previous_root_ids, lineage_graph
from .test_repair import _split
from .waiting_edits.helpers import SHORT, lease

#: An operation id no edit of these tests draws.
_ANOTHER_EDIT = np.uint64(999_999)


class TestRootLock:
    @pytest.fixture()
    def simple_graph(self, gen_graph):
        """Build a 2-chunk graph with a single edge, return (cg, root_id)."""
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a0": SV(), "b": SV(x=1)},
            edges=[("a0", "b", 0.5)],
        )
        root_id = cg.get_root(sv["a0"])
        return cg, sv, root_id

    @pytest.mark.timeout(30)
    def test_successful_lock_and_release(self, simple_graph):
        """Lock acquired successfully inside context, released after exit."""
        cg, sv, root_id = simple_graph

        with RootLock(cg, np.array([root_id])) as lock:
            assert lock.lock_acquired
            assert len(lock.locked_root_ids) > 0

        # After exiting the context, the lock should be released.
        # Verify by acquiring the same lock again — if it wasn't released, this would fail.
        with RootLock(cg, np.array([root_id])) as lock2:
            assert lock2.lock_acquired

    @pytest.mark.timeout(30)
    def test_lock_released_on_exception(self, simple_graph):
        """Lock should be released even when an exception occurs inside the context."""
        cg, sv, root_id = simple_graph

        with pytest.raises(exceptions.PreconditionError):
            with RootLock(cg, np.array([root_id])) as lock:
                assert lock.lock_acquired
                raise exceptions.PreconditionError("Simulated failure")

        # Lock should still be released — acquiring again should succeed
        with RootLock(cg, np.array([root_id])) as lock2:
            assert lock2.lock_acquired

    @pytest.mark.timeout(30)
    def test_operation_with_lock_succeeds(self, simple_graph):
        """A real graph operation (split) should succeed while holding the lock."""
        cg, sv, root_id = simple_graph

        # Use the high-level API which acquires locks internally
        result = cg.remove_edges(
            "test_user",
            source_ids=sv["a0"],
            sink_ids=sv["b"],
            mincut=False,
        )
        assert len(result.new_root_ids) == 2

        # After operation, locks should be released — verify we can re-acquire
        new_root = cg.get_root(sv["a0"])
        with RootLock(cg, np.array([new_root])) as lock:
            assert lock.lock_acquired

    @pytest.mark.timeout(30)
    @pytest.mark.parametrize("lets_go", [False, True])
    def test_a_write_does_not_begin_once_another_took_the_root(
        self, simple_graph, monkeypatch, lets_go
    ):
        """Its process stood still, before its lock for good, for longer than the first
        holds."""
        cg, _, root_id = simple_graph
        lease(cg, SHORT)
        kind, mine = type(cg.client), cg.id_client.create_operation_id()
        lock_for_good = kind.lock_roots_indefinitely

        def stands_still_first(self, **asked):
            time.sleep(SHORT.total_seconds() + 0.1)
            assert self.lock_root(root_id, _ANOTHER_EDIT)
            if lets_go:
                self.unlock_root(root_id, _ANOTHER_EDIT)
            return lock_for_good(self, **asked)

        monkeypatch.setattr(kind, "lock_roots_indefinitely", stands_still_first)
        with RootLock(cg, root_id, operation_id=mine) as lock:
            with pytest.raises(exceptions.LockingError, match="or by another since"):
                with locks.IndefiniteRootLock(lock):
                    raise AssertionError("the write began")
        assert cg.client.lock_root_indefinitely(root_id, _ANOTHER_EDIT)

    @pytest.mark.timeout(60)
    def test_an_edit_asks_three_times_for_each_object(self, simple_graph, monkeypatch):
        """To hold it, to hold it for good and to let it go, and leaves no lock on it."""
        cg, sv, _ = simple_graph
        kind, asked = type(cg.client), []
        calls = ("lock_root", "renew_lock", "lock_root_indefinitely", "release_root")
        for name in calls:
            noted = lambda _, root, *__, name=name, **___: asked.append((name, root))
            spy(monkeypatch, kind, name, noted)
        ends, columns = dict(source_ids=sv["a0"], sink_ids=sv["b"], mincut=False), [
            attributes.Concurrency.Lock,
            attributes.Concurrency.IndefiniteLock,
        ]
        split = None
        for edit in (
            lambda: cg.remove_edges("user", **ends),
            lambda: cg.undo_operation("user", split.operation_id),
        ):
            old = np.unique(cg.get_roots(list(sv.values()))).tolist()
            asked.clear()
            made = edit()
            split = split or made
            held = [
                (name, root) for name in calls if name != "renew_lock" for root in old
            ]
            assert sorted(asked) == sorted(held)
            assert not cg.client.read_nodes(node_ids=old, properties=columns)


class TestWhatALockReads:
    """The roots that replaced the asked ones are followed, those before them never."""

    @pytest.fixture()
    def edited(self, gen_graph):
        """Five supervoxels in a row and one alone: four merged one by one, the row then
        split in two, one part of it merged on. Returns the graph, its supervoxels and
        every root it ever had, the oldest first."""
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={
                name: SV(x=at % 2, seg=at) for at, name in enumerate("abcdef")
            },
        )
        everything = np.array(list(sv.values()), dtype=np.uint64)
        roots = [np.unique(cg.get_roots(everything))]
        for one, other in ("ab", "bc", "cd"):
            pair = [sv[one], sv[other]]
            roots.append(cg.add_edges("user", pair, affinities=[0.3]).new_root_ids)
        parts = dict(source_ids=sv["b"], sink_ids=sv["c"], mincut=False)
        roots.append(cg.remove_edges("user", **parts).new_root_ids)
        roots.append(
            cg.add_edges("user", [sv["d"], sv["e"]], affinities=[0.3]).new_root_ids
        )
        return cg, sv, np.concatenate(roots).astype(np.uint64)

    @pytest.mark.timeout(60)
    def test_no_root_before_the_last_edit_s_is_read(self, edited, monkeypatch):
        """A merge of an object with a history and one as old as the graph asks storage
        for the roots the last edit of each replaced, whose locks say whether it ended,
        and for none before them, however many edits lie between the two."""
        cg, sv, roots = edited
        asked = np.unique(cg.get_roots(np.array([sv["e"], sv["f"]], dtype=np.uint64)))
        assert asked.size == 2
        reads = StorageReads(monkeypatch, cg.client)
        with RootLock(cg, asked) as lock:
            assert sorted(lock.locked_root_ids) == asked.tolist()
        last = np.concatenate([*get_previous_root_ids(cg, asked).values()])
        read = reads.asked[None] & set(roots.tolist())
        assert read == set(asked.tolist()) | set(last.tolist()) != set(roots.tolist())

    @pytest.mark.timeout(60)
    def test_a_lock_in_an_edit_asks_storage_twice(self, edited, monkeypatch):
        """For its roots' rows, which say also that none was replaced, and for the locks
        on the roots before them."""
        cg, sv, _ = edited
        asked, seen = cg.get_roots(np.array([sv["e"], sv["f"]], dtype=np.uint64)), []
        last = np.concatenate([*get_previous_root_ids(cg, asked).values()])
        kind = type(cg.client)
        spy(monkeypatch, kind, "read_nodes", lambda _, **given: seen.append(given))
        with request_scope(cg), RootLock(cg, asked):
            read = [sorted(map(int, given["node_ids"])) for given in seen]
        assert read == [sorted(asked.tolist()), sorted(last.tolist())]

    @pytest.mark.timeout(60)
    def test_each_root_leads_to_every_one_after_it(self, edited):
        """As the whole lineage has them, split and merged, none for a live root."""
        cg, _, roots = edited
        whole = lineage_graph(cg, roots)
        after = locks._replaced_by(cg, roots)
        assert {int(root): sorted(after[root]) for root in roots} == {
            int(root): sorted(nx.descendants(whole, root)) for root in roots
        }
        live = set(roots[cg.is_latest_roots(roots)].tolist())
        assert {int(root) for root in roots if not after[root].size} == live
        assert 1 < len(live) < roots.size


class TestATreeHalfWritten:
    """A new root has a row once its whole tree has landed, and no edit locks one before,
    as many times as its lock asks."""

    @pytest.fixture(autouse=True)
    def _by_its_lock(self, monkeypatch):
        monkeypatch.setattr(waiting_edits.waiting, "WAITS", False)

    @pytest.fixture()
    def graph(self, gen_graph):
        """Two chunks with one edge between them, a supervoxel alone in the second, and a
        second graph object on them."""
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a": SV(), "b": SV(x=1), "c": SV(x=1, seg=1)},
            edges=[("a", "b", 0.5)],
        )
        return cg, copy.copy(cg), sv

    @pytest.mark.timeout(60)
    def test_an_edit_waits_for_the_root_an_edit_still_writes(self, graph, monkeypatch):
        """It climbs to the new root, waits as for a root held, drops what it read, and
        goes on once the root's row is there."""
        cg, reader, sv = graph
        waits, seen, ended = [], [], threading.Event()

        def merge():
            seen.append(reader.get_root(sv["b"]))
            reader.add_edges("other", [sv["b"], sv["c"]], affinities=[0.3])

        def waited(seconds):
            waits.append(seconds)
            ended.wait(20)

        monkeypatch.setattr(locks, "time", SimpleNamespace(sleep=waited))
        other = threading.Thread(target=merge)

        def begin():
            other.start()
            while not waits and other.is_alive():
                time.sleep(0.01)

        while_written(monkeypatch, cg.client, begin)
        made = _split(cg, sv["a"], sv["b"])
        ended.set()
        other.join(30)
        assert seen[0] in made.new_root_ids and waits == [0.5]
        root = cg.get_root(sv["b"])
        assert root == cg.get_root(sv["c"]) != cg.get_root(sv["a"])
        assert root not in made.new_root_ids

    @pytest.mark.timeout(60)
    def test_an_edit_goes_by_no_row_read_before_its_object_was_whole(
        self, graph, monkeypatch
    ):
        """A person's look-up reads the object while the merge before it lands, all its
        rows but that of `c`. The merge ends, and the split leaves what it joined."""
        cg, reader, sv = graph
        named = np.array(list(sv.values()), dtype=np.uint64)
        late = serializers.serialize_uint64(sv["c"])

        def but_c(rows):
            last = [row for row in rows if row.row_key == late]
            return [row for row in rows if row.row_key != late], last

        with request_scope(reader):
            look = partial(reader.get_whole_roots, named)
            while_written(monkeypatch, cg.client, look, some=but_c)
            cg.add_edges("other", [sv["b"], sv["c"]], affinities=[0.3])
            _split(reader, sv["a"], sv["b"])
        assert cg.get_root(sv["b"]) == cg.get_root(sv["c"]) != cg.get_root(sv["a"])

    @pytest.mark.timeout(60)
    def test_no_edit_locks_a_root_whose_write_died(self, graph, monkeypatch):
        cg, reader, sv = graph

        def die():
            raise RuntimeError("the process is gone")

        while_written(monkeypatch, cg.client, die)
        with pytest.raises(RuntimeError, match="gone"):
            _split(cg, sv["a"], sv["b"])
        waits = []
        monkeypatch.setattr(locks, "time", SimpleNamespace(sleep=waits.append))
        root = reader.get_root(sv["b"])
        assert not reader.is_latest_roots(np.array([root], dtype=np.uint64)).any()
        with pytest.raises(exceptions.LockingError, match="not finished writing"):
            reader.add_edges("other", [sv["b"], sv["c"]], affinities=[0.3])
        assert len(waits) == 6 and reader.get_root(sv["b"]) == root

    @pytest.mark.timeout(60)
    def test_no_edit_locks_in_a_root_s_place_one_still_written(
        self, graph, monkeypatch
    ):
        """The old root says which replaced it a moment before their own rows are there."""
        cg, reader, sv = graph
        former, refused = cg.get_root(sv["a"]), []

        def lock():
            with pytest.raises(exceptions.LockingError, match="that replaced these"):
                with RootLock(reader, np.array([former])):
                    pass
            refused.append(former)

        while_written(monkeypatch, cg.client, lock, landed=[former])
        made = _split(cg, sv["a"], sv["b"])
        assert refused == [former]
        for root in made.new_root_ids:
            assert cg.client.lock_root(root, _ANOTHER_EDIT)

    @pytest.mark.timeout(60)
    def test_no_lock_holds_beside_its_own_a_tree_still_written(
        self, graph, monkeypatch
    ):
        """As the repair of an edit on one object asks for the root of another."""
        cg, reader, sv = graph
        beside = []

        def hold():
            beside.append(reader.get_root(sv["b"]))
            with RootLock(reader, np.array([reader.get_root(sv["c"])])) as lock:
                with pytest.raises(exceptions.LockingError, match="not lock the trees"):
                    lock.hold(np.array(beside))

        while_written(monkeypatch, cg.client, hold)
        made = _split(cg, sv["a"], sv["b"])
        assert beside[0] in made.new_root_ids
        with RootLock(reader, np.array([reader.get_root(sv["c"])])) as lock:
            lock.hold(np.array(beside))

    @pytest.mark.timeout(60)
    def test_a_tree_whose_edit_logged_nothing_is_not_whole(self, graph):
        """The root it replaced is locked for good by an operation with no log row."""
        cg, _, sv = graph
        former = serializers.serialize_uint64(cg.get_root(sv["a"]))
        made = _split(cg, sv["a"], sv["b"]).new_root_ids
        assert are_whole(cg, made).all()
        lock = {attributes.Concurrency.IndefiniteLock: _ANOTHER_EDIT}
        cg.client.write([cg.client.mutate_row(former, lock)])
        assert not are_whole(cg, made).any()

    @pytest.mark.timeout(60)
    def test_a_last_write_that_fails_reads_as_one_not_ended(self, graph, monkeypatch):
        """Some of its rows are in storage, the log row's among them, and no new root's:
        the operation reads as unfinished, as it is, and its object stays closed."""
        cg, _, sv = graph
        former, number = cg.get_root(sv["a"]), np.uint64(1)
        monkeypatch.setattr(cg.id_client, "create_operation_id", lambda: number)

        def fail():
            raise ConnectionError("the storage server is gone")

        while_written(monkeypatch, cg.client, fail, landed=[number])
        with pytest.raises(ConnectionError):
            _split(cg, sv["a"], sv["b"])
        log, _ = cg.client.read_log_entry(number)
        started = attributes.OperationLogs.StatusCodes.WRITE_STARTED
        assert log[attributes.OperationLogs.Status] == started.value
        assert not cg.client.lock_root(former, _ANOTHER_EDIT)
