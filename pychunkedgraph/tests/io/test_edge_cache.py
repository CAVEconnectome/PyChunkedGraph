"""Tests for pychunkedgraph.io.edge_cache, the edge files kept on the pod's disk."""

import fcntl
import logging
import os
import tempfile
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from pychunkedgraph.io import edge_cache
from pychunkedgraph.io import store as io_store
from pychunkedgraph.io.edge_cache import EdgeFileCache
from pychunkedgraph.io.edges import ChunkEdgesMemo, get_chunk_edges

# `edges_dir` is the fixture the tests below are handed.
from .test_io_edges import (  # noqa: F401 pylint: disable=unused-import
    chunk,
    edges_dir,
    rows,
    same,
)

FOLDER = "gs://bucket/edges"
#: The root's stamp of its last trim; a put trims once it is over 60 s old.
STAMP = ".trimmed"


def kept(root) -> dict[bytes, Path]:
    """The cache's files in the subfolders of `root`, at any depth, by their bytes."""
    root = Path(root)
    return {
        path.read_bytes(): path
        for path in root.rglob("*")
        if path.is_file() and path.parent != root
    }


def last_trimmed(root, seconds_ago: float) -> None:
    """Stamp the root's last trim, by any process, `seconds_ago`."""
    stamp = Path(root) / STAMP
    stamp.touch()
    then = time.time() - seconds_ago
    os.utime(stamp, (then, then))


def folder_file(folder: str, name: str) -> bytes:
    """A file's bytes in a `file://` folder."""
    return (Path(folder.removeprefix("file://")) / name).read_bytes()


@pytest.fixture
def cache_dir(tmp_path_factory, monkeypatch) -> Path:
    """An empty folder the edge file cache uses from here on, at its default cap."""
    root = tmp_path_factory.mktemp("cache")
    monkeypatch.setenv(edge_cache.DIR_ENV, str(root))
    monkeypatch.delenv(edge_cache.GB_ENV, raising=False)
    return root


@pytest.fixture
def asked(monkeypatch) -> list[str]:
    """Each file the io package asks of a kept store from here on."""
    names, kept_store = [], io_store.kept_store

    class Counting:
        def __init__(self, inner):
            self._inner = inner

        def read(self, key):
            names.append(key)
            return self._inner.read(key)

    monkeypatch.setattr(
        io_store, "kept_store", lambda folder: Counting(kept_store(folder))
    )
    return names


def _fork(work) -> int:
    """Fork a child that runs `work` and exits with what it answers, 4 if it raises."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        code = 4
        try:
            code = work()
        finally:
            os._exit(code)  # pylint: disable=protected-access
    return pid


class TestAHit:
    def test_a_hit_decodes_as_the_fetch_did_and_asks_the_store_nothing(
        self, edges_dir, cache_dir, asked
    ):
        chunks = [chunk(0), chunk(1), chunk(2)]
        fetched = ChunkEdgesMemo(edges_dir).get(chunks)
        assert len(asked) == 3 and len(kept(cache_dir)) == 3
        hit = ChunkEdgesMemo(edges_dir).get(chunks)
        assert len(asked) == 3
        assert same(hit, fetched)

    def test_a_file_a_trim_takes_before_it_is_read_is_the_folder_s(
        self, edges_dir, cache_dir, asked, monkeypatch
    ):
        """Seen on the disk as the memo asked for it, and gone as its task opened it."""
        fetched = ChunkEdgesMemo(edges_dir).get([chunk(0)])
        assert len(kept(cache_dir)) == 1 and len(asked) == 1
        monkeypatch.setattr(EdgeFileCache, "get", lambda self, folder, name: None)
        assert same(ChunkEdgesMemo(edges_dir).get([chunk(0)]), fetched)
        assert len(asked) == 2

    def test_a_memo_reads_a_kept_file_and_get_chunk_edges_the_folder_s(
        self, edges_dir, cache_dir
    ):
        planted = folder_file(edges_dir, "edges_1_0_0.proto.zst")
        edge_cache.from_environment().put(edges_dir, "edges_0_0_0.proto.zst", planted)
        chunk_1 = rows(get_chunk_edges(edges_dir, [chunk(1)]))
        assert rows(ChunkEdgesMemo(edges_dir).get([chunk(0)])) == chunk_1
        assert rows(get_chunk_edges(edges_dir, [chunk(0)])) != chunk_1

    def test_one_name_in_two_folders_is_two_files(self, tmp_path):
        """Two graphs' chunks have the same file names: neither is handed the other's."""
        cache = EdgeFileCache(str(tmp_path), 10**9)
        for folder in ("gs://one/edges", "gs://two/edges"):
            cache.put(folder, "edges_0_0_0.proto.zst", folder.encode())
        for folder in ("gs://one/edges", "gs://two/edges/"):
            held = cache.get(folder, "edges_0_0_0.proto.zst")
            assert held == folder.rstrip("/").encode()
        assert cache.get("gs://three/edges", "edges_0_0_0.proto.zst") is None

    def test_a_file_trimmed_as_it_is_read_is_still_answered(
        self, tmp_path, monkeypatch
    ):
        cache = EdgeFileCache(str(tmp_path), 10**9)
        cache.put(FOLDER, "f", b"edges")

        def trimmed(path):
            os.remove(path)
            raise FileNotFoundError(path)

        monkeypatch.setattr(edge_cache.os, "utime", trimmed)
        assert cache.get(FOLDER, "f") == b"edges"
        monkeypatch.undo()
        cache.put(FOLDER, "g", b"more")
        assert cache.get(FOLDER, "g") == b"more"


class TestTrim:
    def test_a_trim_leaves_at_most_90_percent_the_least_used_gone_first(self, tmp_path):
        size = 1000
        cache = EdgeFileCache(str(tmp_path), 3 * size)
        blobs = [bytes([i]) * size for i in range(5)]
        for i, age in enumerate((50, 40, 30)):
            cache.put(FOLDER, f"f{i}", blobs[i])
            then = time.time() - age
            os.utime(kept(tmp_path)[blobs[i]], (then, then))
        assert cache.get(FOLDER, "f0") == blobs[0]
        last_trimmed(tmp_path, 61)
        cache.put(FOLDER, "f3", blobs[3])
        held = kept(tmp_path)
        assert set(held) == {blobs[0], blobs[3]}
        assert sum(map(len, held)) <= 0.9 * cache.cap_bytes
        # The trim just stamped the root, so this put trims nothing.
        cache.put(FOLDER, "f4", blobs[4])
        assert set(kept(tmp_path)) == {blobs[0], blobs[3], blobs[4]}

    def test_a_new_cache_s_first_put_trims_a_folder_another_filled_past_the_cap(
        self, tmp_path
    ):
        size = 1000
        filling = EdgeFileCache(str(tmp_path), 3 * size)
        for i in range(7):
            filling.put(FOLDER, f"f{i}", bytes([i]) * size)
        assert sum(map(len, kept(tmp_path))) > filling.cap_bytes
        last_trimmed(tmp_path, 61)
        fresh = EdgeFileCache(str(tmp_path), 3 * size)
        fresh.put(FOLDER, "f7", bytes([7]) * size)
        assert sum(map(len, kept(tmp_path))) <= 0.9 * fresh.cap_bytes

    def test_a_trim_removes_put_temporaries_older_than_an_hour(self, tmp_path):
        dead = tmp_path / f"{edge_cache.PUT_PREFIX}dead"
        live = tmp_path / f"{edge_cache.PUT_PREFIX}live"
        for path in (dead, live):
            path.write_bytes(b"part")
        then = time.time() - 3601
        os.utime(dead, (then, then))
        last_trimmed(tmp_path, 61)
        EdgeFileCache(str(tmp_path), 10**9).put(FOLDER, "f", b"edges")
        assert not dead.exists() and live.exists()

    def test_a_trim_another_process_runs_or_just_ran_is_left_to_it(self, tmp_path):
        size = 1000
        cache = EdgeFileCache(str(tmp_path), 2 * size)
        for i in range(4):
            cache.put(FOLDER, f"f{i}", bytes([i]) * size)
        last_trimmed(tmp_path, 61)
        with open(tmp_path / edge_cache.LOCK_NAME, "ab") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            cache.put(FOLDER, "f4", bytes([4]) * size)
        assert len(kept(tmp_path)) == 5
        last_trimmed(tmp_path, 0)
        cache._trim()
        assert len(kept(tmp_path)) == 5

    def test_a_trim_passes_over_a_file_gone_since_it_was_listed(
        self, tmp_path, monkeypatch
    ):
        cache = EdgeFileCache(str(tmp_path), 1000)
        for i in range(3):
            cache.put(FOLDER, f"f{i}", bytes([i]) * 1000)
        listed = edge_cache._entries

        def gone(*args):
            raise FileNotFoundError("trimmed by another")

        def with_one_gone(folder):
            lost = SimpleNamespace(
                name=f"{edge_cache.PUT_PREFIX}lost",
                path=os.path.join(folder, "lost"),
                is_dir=lambda: False,
                is_file=gone,
                stat=gone,
            )
            return [*listed(folder), lost]

        monkeypatch.setattr(edge_cache, "_entries", with_one_gone)
        last_trimmed(tmp_path, 61)
        cache._trim()
        assert not kept(tmp_path)
        edge_cache._remove(str(tmp_path / "lost"))


class TestLayout:
    def test_the_root_holds_at_most_256_subfolders_each_file_one_deep(self, tmp_path):
        cache = EdgeFileCache(str(tmp_path), 10**9)
        for i in range(1000):
            cache.put(FOLDER, f"f{i}", b"%d" % i)
        files = kept(tmp_path)
        assert len(files) == 1000
        assert {path.parent.parent for path in files.values()} == {tmp_path}
        assert len([path for path in tmp_path.rglob("*") if path.is_dir()]) <= 256


class TestFreeSpace:
    @pytest.mark.parametrize("free, added", [(0.24, False), (0.25, True)])
    def test_no_file_is_added_under_25_percent_free(
        self, tmp_path, monkeypatch, free, added
    ):
        disk = SimpleNamespace(f_blocks=10_000, f_bavail=int(10_000 * free))
        monkeypatch.setattr(edge_cache.os, "statvfs", lambda path: disk)
        cache = EdgeFileCache(str(tmp_path), 10**6)
        cache.put(FOLDER, "f", b"edges")
        assert (cache.get(FOLDER, "f") == b"edges") is added
        assert len(kept(tmp_path)) == int(added)


class TestOff:
    def test_an_unwritable_root_turns_the_cache_off_and_the_read_still_answers(
        self, edges_dir, cache_dir
    ):
        # The package's logging may not propagate, so the cache's logger is heard here.
        logged = logging.Handler(logging.WARNING)
        logged.records = []
        logged.emit = logged.records.append
        logger = logging.getLogger(edge_cache.__name__)
        logger.addHandler(logged)
        # A link to a folder not there yet: nobody can write under it, nor the superuser a
        # container's tests run as, whom no mode of a folder holds back.
        later = cache_dir.with_name(f"{cache_dir.name}-later")
        cache_dir.rmdir()
        cache_dir.symlink_to(later)
        try:
            got = ChunkEdgesMemo(edges_dir).get([chunk(0)])
            later.mkdir()
            ChunkEdgesMemo(edges_dir).get([chunk(1)])
        finally:
            logger.removeHandler(logged)
        assert rows(got) == rows(get_chunk_edges(edges_dir, [chunk(0)]))
        assert not list(cache_dir.iterdir())
        assert ["is off" in record.getMessage() for record in logged.records] == [True]

    def test_a_file_that_cannot_be_read_turns_the_cache_off(self, tmp_path):
        cache = EdgeFileCache(str(tmp_path), 10**9)
        cache.put(FOLDER, "f", b"edges")
        (path,) = kept(tmp_path).values()
        path.unlink()
        path.mkdir()
        assert cache.holds(FOLDER, "f")
        assert cache.get(FOLDER, "f") is None
        assert not cache.holds(FOLDER, "f")
        cache.put(FOLDER, "g", b"more")
        assert cache.get(FOLDER, "g") is None

    def test_a_use_that_cannot_be_noted_turns_the_cache_off_after_the_answer(
        self, tmp_path, monkeypatch
    ):
        cache = EdgeFileCache(str(tmp_path), 10**9)
        cache.put(FOLDER, "f", b"edges")

        def refused(path):
            raise PermissionError(path)

        monkeypatch.setattr(edge_cache.os, "utime", refused)
        assert cache.get(FOLDER, "f") == b"edges"
        assert cache.get(FOLDER, "f") is None

    def test_a_put_that_fails_leaves_no_temporary(self, tmp_path, monkeypatch):
        cache = EdgeFileCache(str(tmp_path), 10**9)

        def full(*args):
            raise OSError("no space left")

        monkeypatch.setattr(edge_cache.os, "replace", full)
        cache.put(FOLDER, "f", b"edges")
        assert not list(tmp_path.glob(edge_cache.PUT_PREFIX + "*"))
        assert not cache.holds(FOLDER, "f")


class TestTwoProcesses:
    def test_two_processes_putting_one_file_leave_one_whole_file(self, tmp_path):
        cache = EdgeFileCache(str(tmp_path), 10**9)
        blobs = [bytes([1]) * 2**18, bytes([2]) * 2**18]

        def putting(blob: bytes) -> int:
            for _ in range(100):
                cache.put(FOLDER, "f", blob)
            return 0

        pids = [_fork(lambda blob=blob: putting(blob)) for blob in blobs]
        statuses, reads = {}, set()
        while len(statuses) < len(pids):
            reads.add(cache.get(FOLDER, "f"))
            for pid in set(pids) - set(statuses):
                done, status = os.waitpid(pid, os.WNOHANG)
                if done:
                    statuses[pid] = status
        assert all(os.WIFEXITED(s) and not os.WEXITSTATUS(s) for s in statuses.values())
        assert reads <= {None, *blobs}
        assert list(kept(tmp_path)) in ([blobs[0]], [blobs[1]])
        assert not list(tmp_path.glob(edge_cache.PUT_PREFIX + "*"))


class TestEnvironment:
    def test_a_cap_of_0_writes_nothing(self, edges_dir, cache_dir, monkeypatch):
        monkeypatch.setenv(edge_cache.GB_ENV, "0")
        assert edge_cache.from_environment() is None
        got = ChunkEdgesMemo(edges_dir).get([chunk(0)])
        assert rows(got) == rows(get_chunk_edges(edges_dir, [chunk(0)]))
        assert not list(cache_dir.iterdir())

    def test_a_cap_that_is_no_number_turns_the_cache_off(self, monkeypatch):
        monkeypatch.setenv(edge_cache.GB_ENV, "two")
        assert edge_cache.from_environment() is None

    def test_a_deployment_s_folder_and_cap_win_over_the_default(
        self, edges_dir, tmp_path_factory, monkeypatch
    ):
        deployed = tmp_path_factory.mktemp("deployed")
        monkeypatch.setenv(edge_cache.DIR_ENV, str(deployed))
        monkeypatch.setenv(edge_cache.GB_ENV, "0.5")
        cache = edge_cache.from_environment()
        assert (cache.root, cache.cap_bytes) == (str(deployed), 500_000_000)
        ChunkEdgesMemo(edges_dir).get([chunk(0)])
        assert list(kept(deployed)) == [folder_file(edges_dir, "edges_0_0_0.proto.zst")]

    def test_unset_the_cache_holds_2_gb_in_the_temporary_directory(self, monkeypatch):
        monkeypatch.delenv(edge_cache.DIR_ENV, raising=False)
        monkeypatch.delenv(edge_cache.GB_ENV, raising=False)
        cache = edge_cache.from_environment()
        root = os.path.join(tempfile.gettempdir(), "pcg-edge-files")
        assert (cache.root, cache.cap_bytes) == (root, 2 * 10**9)


class TestGetChunkEdges:
    def test_get_chunk_edges_leaves_the_cache_empty(self, edges_dir, cache_dir):
        got = get_chunk_edges(edges_dir, [chunk(0), chunk(1)])
        assert not list(cache_dir.iterdir())
        assert rows(got) == rows(ChunkEdgesMemo(edges_dir).get([chunk(0), chunk(1)]))
