"""Tests for pychunkedgraph.io.edges using file:// protocol"""

import gc
import os
import subprocess
import sys
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import zstandard as zstd
from kvdbclient import lanes
from kvdbclient import overlap

from pychunkedgraph.io import bucket
from pychunkedgraph.io import edge_cache
from pychunkedgraph.io import edges as edges_io
from pychunkedgraph.io import store as io_store
from pychunkedgraph.io.protobuf.chunkEdges_pb2 import ChunkEdgesMsg
from pychunkedgraph.io.edges import (
    ChunkEdgesMemo,
    serialize,
    deserialize,
    get_chunk_edges,
    put_chunk_edges,
    _parse_edges,
)
from pychunkedgraph.graph.cache import edit_scope, request_scope
from pychunkedgraph.graph.chunkedgraph import ChunkedGraph
from pychunkedgraph.graph.edges import Edges, EDGE_TYPES
from pychunkedgraph.graph.edges.utils import concatenate_chunk_edges
from pychunkedgraph.graph import basetypes

from ..helpers import spy


class TestSerializeDeserialize:
    def test_roundtrip(self):
        ids1 = np.array([1, 2, 3], dtype=basetypes.NODE_ID)
        ids2 = np.array([4, 5, 6], dtype=basetypes.NODE_ID)
        affs = np.array([0.5, 0.6, 0.7], dtype=basetypes.EDGE_AFFINITY)
        areas = np.array([10, 20, 30], dtype=basetypes.EDGE_AREA)
        edges = Edges(ids1, ids2, affinities=affs, areas=areas)

        proto = serialize(edges)
        result = deserialize(proto)
        np.testing.assert_array_equal(result.node_ids1, ids1)
        np.testing.assert_array_equal(result.node_ids2, ids2)
        np.testing.assert_array_almost_equal(result.affinities, affs)
        np.testing.assert_array_almost_equal(result.areas, areas)

    def test_empty_edges(self):
        edges = Edges([], [])
        proto = serialize(edges)
        result = deserialize(proto)
        assert len(result) == 0


def _columns(edges: Edges) -> list[tuple]:
    """Each column's type, shape and bytes."""
    held = (edges.node_ids1, edges.node_ids2, edges.affinities, edges.areas)
    return [(one.dtype, one.shape, one.tobytes()) for one in held]


def _by_library(message: bytes) -> dict[str, list[tuple]]:
    """Each type's columns as the protobuf library reads them from a chunk's message."""
    parsed = ChunkEdgesMsg()
    parsed.ParseFromString(message)
    return {
        edge_type: _columns(deserialize(getattr(parsed, field)))
        for field, edge_type in EDGE_TYPES._asdict().items()
    }


def _message(rng, sizes: tuple[int, int, int], weighed=True) -> ChunkEdgesMsg:
    """A chunk's message of random edges, `sizes` of them by type."""
    message = ChunkEdgesMsg()
    for field, size in zip(EDGE_TYPES._fields, sizes):
        ids = rng.integers(1, 2**64, (2, size), dtype=basetypes.NODE_ID)
        weights = rng.random((2, size)) if weighed else (None, None)
        edges = Edges(*ids, affinities=weights[0], areas=weights[1])
        getattr(message, field).CopyFrom(serialize(edges))
        if not weighed:
            getattr(message, field).ClearField("affinities")
            getattr(message, field).ClearField("areas")
    return message


class TestParseEdges:
    def test_empty_list(self):
        result = _parse_edges([])
        assert result == []

    @pytest.mark.parametrize("weighed", [True, False])
    def test_a_file_reads_as_the_library_reads_it_and_without_it(
        self, monkeypatch, weighed
    ):
        """Each column's type, shape and bytes, for files with every, some and no list,
        and a list with no weights, at every offset a column can start at."""
        rng = np.random.default_rng(0)
        sizes = [(0, 0, 0), (3, 0, 0), (0, 0, 5), (1, 1, 1), (20_000, 300, 7)]
        sizes += [tuple(rng.integers(0, 40, 3).tolist()) for _ in range(40)]
        messages = [_message(rng, one, weighed).SerializeToString() for one in sizes]
        expected = [_by_library(message) for message in messages]
        monkeypatch.setattr(edges_io, "ChunkEdgesMsg", None)
        parsed = _parse_edges([zstd.ZstdCompressor().compress(m) for m in messages])
        assert [
            {edge_type: _columns(edges) for edge_type, edges in one.items()}
            for one in parsed
        ] == expected

    @pytest.mark.parametrize(
        "odd",
        [
            lambda one, other: one + other,
            lambda one, other: one + b"\x48\x05",
            lambda one, other: one + b"\x4a\x02ab",
            lambda one, other: b"\x0a\x04\x08\x01\x10\x02" + one,
            lambda one, other: one[:-3],
            lambda one, other: one + b"\x0a",
            lambda one, other: b"\x0a\x05\x0a\x03abc",
            lambda one, other: b"\x0a\x0a\x0a\x08" + bytes(8),
        ],
        ids=[
            "a list given twice",
            "an unknown number",
            "unknown bytes",
            "a number in place of a column",
            "a message cut short",
            "a tag and no length",
            "a column of part of a number",
            "columns of two lengths",
        ],
    )
    def test_a_message_no_file_is_written_with_is_the_library_s_to_read(self, odd):
        """Its answer, or the error it or the edges' own constructor raises."""
        rng = np.random.default_rng(1)
        messages = (_message(rng, (4, 3, 2)), _message(rng, (1, 0, 6)))
        message = odd(*(one.SerializeToString() for one in messages))

        def told(read):
            try:
                return read()
            except Exception as error:  # pylint: disable=broad-exception-caught
                return type(error), str(error)

        def ours():
            [parsed] = _parse_edges([zstd.ZstdCompressor().compress(message)])
            return {edge_type: _columns(edges) for edge_type, edges in parsed.items()}

        assert told(ours) == told(lambda: _by_library(message))

    def test_no_array_laid_over_a_file_leaves_the_module(self, edges_dir):
        """A read of one file or of several gives arrays aligned, writable and its own."""
        for wanted in ([chunk(0)], [chunk(0), chunk(1), chunk(2)]):
            for edges in get_chunk_edges(edges_dir, wanted).values():
                held = (edges.node_ids1, edges.node_ids2, edges.affinities, edges.areas)
                for one in held:
                    assert one.flags.owndata and one.flags.aligned
                    assert one.flags.writeable


class TestPutGetChunkEdges:
    def test_roundtrip_via_filesystem(self, tmp_path):
        edges_dir = f"file://{tmp_path}"
        chunk_coord = np.array([0, 0, 0])

        edges_d = {
            EDGE_TYPES.in_chunk: Edges(
                [1, 2],
                [3, 4],
                affinities=[0.5, 0.6],
                areas=[10, 20],
            ),
            EDGE_TYPES.between_chunk: Edges(
                [5],
                [6],
                affinities=[0.7],
                areas=[30],
            ),
            EDGE_TYPES.cross_chunk: Edges([], []),
        }

        put_chunk_edges(edges_dir, chunk_coord, edges_d, compression_level=3)
        result = get_chunk_edges(edges_dir, [chunk_coord])

        assert EDGE_TYPES.in_chunk in result
        assert EDGE_TYPES.between_chunk in result
        assert EDGE_TYPES.cross_chunk in result
        assert len(result[EDGE_TYPES.in_chunk]) == 2
        assert len(result[EDGE_TYPES.between_chunk]) == 1

    def test_missing_file_returns_empty(self, tmp_path):
        edges_dir = f"file://{tmp_path}"
        result = get_chunk_edges(edges_dir, [np.array([99, 99, 99])])
        for edge_type in EDGE_TYPES:
            assert len(result[edge_type]) == 0

    def test_a_written_file_is_the_zstd_compressed_message_at_its_chunk_s_name(
        self, tmp_path
    ):
        edges_d = {
            EDGE_TYPES.in_chunk: Edges(
                [1, 2], [3, 4], affinities=[0.5, 0.25], areas=[9, 2]
            ),
            EDGE_TYPES.between_chunk: Edges([5], [6], affinities=[0.75], areas=[3]),
            EDGE_TYPES.cross_chunk: Edges([7], [8], affinities=[1.0], areas=[4]),
        }
        put_chunk_edges(f"file://{tmp_path}", np.array([5, 6, 7]), edges_d, 3)
        content = (tmp_path / "edges_5_6_7.proto.zst").read_bytes()
        message = ChunkEdgesMsg()
        message.ParseFromString(zstd.ZstdDecompressor().decompress(content))
        written = {
            EDGE_TYPES.in_chunk: deserialize(message.in_chunk),
            EDGE_TYPES.between_chunk: deserialize(message.between_chunk),
            EDGE_TYPES.cross_chunk: deserialize(message.cross_chunk),
        }
        assert rows(written) == rows(edges_d)

    def test_a_file_placed_in_the_folder_reads_as_the_one_written(self, tmp_path):
        written, placed = tmp_path / "written", tmp_path / "placed"
        edges_d = {t: Edges([1], [2], affinities=[0.5], areas=[7]) for t in EDGE_TYPES}
        put_chunk_edges(f"file://{written}", chunk(0), edges_d, 3)
        placed.mkdir()
        name = edges_io._chunk_file(chunk(0))
        (placed / name).write_bytes((written / name).read_bytes())
        got = get_chunk_edges(f"file://{placed}", [chunk(0)])
        assert rows(got) == rows(edges_d)


def chunk(x: int) -> np.ndarray:
    return np.array([x, 0, 0])


def pairs(edges_by_type: dict[str, Edges]) -> dict[str, list[tuple[int, int]]]:
    """Each type's supervoxel pairs, sorted: what a read holds, whatever its order."""
    return {
        edge_type: sorted(map(tuple, edges_by_type[edge_type].get_pairs().tolist()))
        for edge_type in EDGE_TYPES
    }


@pytest.fixture
def edges_dir(tmp_path) -> str:
    """A folder with the files of chunks 0, 1 and 2, one edge each; chunk 3 has none."""
    folder = f"file://{tmp_path}"
    for x in range(3):
        one = Edges([10 * x + 1], [10 * x + 2], affinities=[0.5], areas=[7])
        none = Edges([], [])
        edges_d = {EDGE_TYPES.in_chunk: one}
        edges_d[EDGE_TYPES.between_chunk] = edges_d[EDGE_TYPES.cross_chunk] = none
        put_chunk_edges(folder, chunk(x), edges_d, compression_level=3)
    return folder


def rows(edges_by_type: dict[str, Edges]) -> dict[str, list[tuple]]:
    """Each type's edges as sorted (id1, id2, affinity, area) rows: every array a read holds."""
    return {
        edge_type: sorted(
            zip(
                edges_by_type[edge_type].node_ids1.tolist(),
                edges_by_type[edge_type].node_ids2.tolist(),
                edges_by_type[edge_type].affinities.tolist(),
                edges_by_type[edge_type].areas.tolist(),
            )
        )
        for edge_type in EDGE_TYPES
    }


@pytest.fixture
def fetched(monkeypatch) -> list[int]:
    """Each chunk whose file was asked of the folder, once a time it was."""
    asked, kept_store = [], edges_io.store.kept_store

    def noted(folder):
        store = kept_store(folder)

        def read(name):
            asked.append(int(name.split("_")[1]))
            return store.read(name)

        return SimpleNamespace(read=read, write=store.write)

    monkeypatch.setattr(edges_io.store, "kept_store", noted)
    # What one test's files put on the disk would answer another's.
    monkeypatch.setenv("PCG_EDGE_CACHE_GB", "0")
    return asked


class _Stores:
    """tensorstore's `KvStore.open` as the io module sees it: each folder a store is
    opened for, an open an entry, and folders served from another, a `gs://` one from a
    `file://` one, or by a store whose every read fails."""

    def __init__(self):
        self.opened, self.served, self.failing = [], {}, set()
        self._open = io_store.ts.KvStore.open

    def open(self, url):
        self.opened.append(url)
        if url in self.failing:
            return _Done(_FailingStore())
        return self._open(self.served.get(url, url))


class _Done:
    """A future already holding its value."""

    def __init__(self, value):
        self._value = value

    def result(self):
        return self._value


class _FailingStore:
    """A store whose every read fails, as a store's read fails past its retries."""

    def read(self, key):
        return self

    def result(self):
        raise ValueError("UNAVAILABLE: the store could not be read")


@pytest.fixture
def stores(monkeypatch) -> _Stores:
    """The stores the io package opens from here on, through tensorstore's own API, none
    kept from before; no file of a bucket comes by a lane in their place."""
    monkeypatch.setattr(bucket, "ask", lambda *_: None)
    seen = _Stores()
    kvstore = SimpleNamespace(open=seen.open)
    monkeypatch.setattr(io_store, "ts", SimpleNamespace(KvStore=kvstore))
    monkeypatch.setattr(io_store, "_kept_stores", {})
    return seen


class TestChunkEdgesMemo:
    def test_a_chunk_is_fetched_once_and_only_new_chunks_are_asked(
        self, edges_dir, fetched
    ):
        memo = ChunkEdgesMemo(edges_dir)
        memo.get([chunk(0), chunk(1)])
        memo.get([chunk(1), chunk(0)])
        memo.get([chunk(1), chunk(2)])
        assert fetched == [0, 1, 2]

    @pytest.mark.parametrize("types", [EDGE_TYPES, (EDGE_TYPES.cross_chunk,)])
    def test_the_edges_of_some_supervoxels_are_the_join_s_that_start_in_them(
        self, several, types
    ):
        """In the join's order, every column with them, held whole for a later read."""
        folder, chunks, _ = several
        whole, memo = get_chunk_edges(folder, chunks), ChunkEdgesMemo(folder)
        firsts = np.concatenate([edges.node_ids1 for edges in whole.values()])
        for of in (np.unique(firsts[::7]), np.unique(firsts), firsts[:0]):
            for some in (
                memo.get(chunks, types, of),
                get_chunk_edges(folder, chunks, types, of),
            ):
                assert list(some) == list(types)
                for edge_type, edges in some.items():
                    kept = whole[edge_type][np.isin(whole[edge_type].node_ids1, of)]
                    for name in ARRAYS:
                        one, other = getattr(edges, name), getattr(kept, name)
                        assert one.dtype == other.dtype and np.array_equal(one, other)
        assert same(memo.get(chunks), whole)

    def test_a_chunk_with_no_file_is_asked_once(self, edges_dir, fetched):
        memo = ChunkEdgesMemo(edges_dir)
        for _ in range(2):
            assert pairs(memo.get([chunk(3)])) == {t: [] for t in EDGE_TYPES}
        assert fetched == [3]

    @pytest.mark.parametrize("asked", [[0], [0, 1, 2], [2, 3], [3]])
    def test_it_answers_as_the_plain_read_does(self, edges_dir, asked):
        memo = ChunkEdgesMemo(edges_dir)
        chunks = [chunk(x) for x in asked]
        memo.get([chunk(0)])
        assert pairs(memo.get(chunks)) == pairs(get_chunk_edges(edges_dir, chunks))

    def test_a_read_of_some_types_gives_those_alone_and_keeps_the_file_whole(
        self, tmp_path, fetched
    ):
        """The memo answers every type after it with no second fetch."""
        folder, chunks = f"file://{tmp_path}", [chunk(0), chunk(1)]
        for x in range(2):
            edges_d = {
                edge_type: Edges([10 * x + k], [10 * x + k + 3])
                for k, edge_type in enumerate(EDGE_TYPES)
            }
            put_chunk_edges(folder, chunk(x), edges_d, compression_level=3)
        asked = (EDGE_TYPES.between_chunk, EDGE_TYPES.cross_chunk)
        memo, whole = ChunkEdgesMemo(folder), get_chunk_edges(folder, chunks)
        expected = {t: whole[t].get_pairs().tolist() for t in asked}
        assert expected[EDGE_TYPES.cross_chunk] == [[2, 5], [12, 15]]
        for some in (memo.get(chunks, asked), get_chunk_edges(folder, chunks, asked)):
            assert {t: e.get_pairs().tolist() for t, e in some.items()} == expected
        assert rows(memo.get(chunks)) == rows(whole)
        assert fetched == [0, 1] * 3


class _Asked(lanes.Answer):
    """A file on its way over a lane, there once it is waited for: its content, None for
    no such file, or an error's status."""

    def __init__(self, content, status=200):
        self._told = (404, b"") if content is None else (status, memoryview(content))
        self.waited = 0

    def done(self):
        return self.waited > 0

    def wait(self):
        self.waited += 1

    def result(self):
        assert self.waited, "asked of before it was waited for"
        return self._told


@pytest.fixture
def over_lane(several, monkeypatch) -> list[list[str]]:
    """The files of `several` come over a lane from here on, and any other is told to be
    none: the names asked at once, each time."""
    folder, asked = several[0].removeprefix("file://"), []

    def ask(edges_dir, names):
        assert edges_dir == several[0]
        asked.append(list(names))
        files = [Path(folder, name) for name in names]
        return [_Asked(one.read_bytes() if one.exists() else None) for one in files]

    monkeypatch.setattr(bucket, "ask", ask)
    return asked


def _names(*xs: int) -> list[str]:
    return [edges_io._chunk_file(chunk(x)) for x in xs]


class TestOverALane:
    def test_it_answers_as_the_plain_read_does(self, several, stores, over_lane):
        """Its files all asked at once, each once, and none of them of the store."""
        folder, chunks, contents = several
        memo = ChunkEdgesMemo(folder)
        memo.ahead(chunks[:2])
        got = memo.get([*chunks, chunk(9)])
        assert same(got, concatenate_chunk_edges(_parse_edges(contents)))
        assert same(memo.get(chunks), got)
        assert over_lane == [_names(0, 1), _names(2, 3, 9), []]
        assert not stores.opened

    def test_files_are_decoded_side_by_side_once_they_are_there(
        self, several, over_lane, decoded, monkeypatch
    ):
        """Each once, and none by the thread that waits for them."""
        folder, chunks, _ = several
        together, parse = threading.Barrier(3), edges_io._parse_edges

        def with_others(compressed):
            together.wait(timeout=20)
            return parse(compressed)

        monkeypatch.setattr(edges_io.os, "cpu_count", lambda: 3)
        memo = ChunkEdgesMemo(folder)
        on_their_way = memo.ahead(chunks)
        assert not any(one.done() for one in on_their_way) and not decoded
        memo.get(chunks[:1])
        assert [one.waited for one in on_their_way] == [1, 0, 0, 0]
        monkeypatch.setattr(edges_io, "_parse_edges", with_others)
        memo.get(chunks)
        assert [one.waited for one in on_their_way] == [1] * 4
        assert [count for count, _ in decoded] == [1] * 4
        assert threading.get_ident() not in {thread for _, thread in decoded}

    def test_one_the_lane_does_not_bring_is_read_of_the_store(
        self, several, monkeypatch, stores
    ):
        folder, chunks, contents = several

        def ask(_folder, names):
            answers = {_names(1)[0]: _Asked(b"an error's text", status=500)}
            return [answers.get(name) or _Asked(None) for name in names]

        monkeypatch.setattr(bucket, "ask", ask)
        got = ChunkEdgesMemo(folder).get(chunks)
        assert same(got, concatenate_chunk_edges(_parse_edges(contents[1:2])))
        assert stores.opened == [folder + "/"]

    def test_the_disk_is_asked_first_and_gets_what_it_lacks(
        self, several, over_lane, monkeypatch, tmp_path_factory
    ):
        folder, chunks, contents = several
        where = str(tmp_path_factory.mktemp("cache"))
        cache = edge_cache.EdgeFileCache(where, 2**30)
        monkeypatch.setattr(edge_cache, "from_environment", lambda: cache)
        ChunkEdgesMemo(folder).get(chunks[:2])
        assert cache.get(folder, _names(1)[0]) == contents[1]
        got = ChunkEdgesMemo(folder).get(chunks)
        assert same(got, concatenate_chunk_edges(_parse_edges(contents)))
        assert over_lane == [_names(0, 1), _names(2, 3)]

    def test_who_waits_for_a_file_keeps_what_runs_beside_it_from_nothing(
        self, several, over_lane
    ):
        """It is waited for once nobody can go on, whoever asked for it first; both read
        it, and it is decoded once."""
        folder, chunks, contents = several
        memo, turns = ChunkEdgesMemo(folder), []

        def read(name, *asked):
            got = memo.get([chunks[x] for x in asked])
            turns.append(name)
            return got

        with overlap.beside(lambda: read("beside", 0, 1)) as beside:
            one, _ = memo.ahead(chunks[:2])
            for turn in ("first", "second"):
                overlap.sent()
                turns.append(turn)
            assert turns == ["first", "second"] and not one.waited
            mine = read("me", 1, 2)
            its = beside.result()
        assert over_lane == [_names(0, 1), [], _names(2)]
        parsed = _parse_edges(contents)
        assert same(mine, concatenate_chunk_edges(parsed[1:3]))
        assert same(its, concatenate_chunk_edges(parsed[:2]))


class TestKeptStoreFetch:
    @pytest.mark.parametrize("asked", [[0], [0, 1, 2], [2, 3], [3]])
    def test_a_memo_fetch_on_a_file_folder_answers_as_get_chunk_edges(
        self, edges_dir, stores, asked
    ):
        chunks = [chunk(x) for x in asked]
        got = ChunkEdgesMemo(edges_dir).get(chunks)
        assert stores.opened == [edges_dir + "/"]
        assert rows(got) == rows(get_chunk_edges(edges_dir, chunks))

    def test_a_memo_fetch_on_a_gs_folder_reads_its_kept_store(
        self, edges_dir, stores, request
    ):
        folder = f"gs://edges-{request.node.name}/edges"
        stores.served[folder + "/"] = edges_dir + "/"
        got = ChunkEdgesMemo(folder).get([chunk(0), chunk(3)])
        assert stores.opened == [folder + "/"]
        assert rows(got) == rows(get_chunk_edges(edges_dir, [chunk(0), chunk(3)]))

    def test_a_missing_or_empty_file_leaves_its_chunk_out(self, edges_dir, tmp_path):
        (tmp_path / "edges_4_0_0.proto.zst").write_bytes(b"")
        got = ChunkEdgesMemo(edges_dir).get([chunk(3), chunk(4), chunk(0)])
        assert pairs(got) == pairs(get_chunk_edges(edges_dir, [chunk(0)]))

    def test_no_chunk_asked_opens_no_folder(self, stores):
        found = get_chunk_edges("gs://bucket/never-opened", [])
        assert all(len(edges) == 0 for edges in found.values())
        assert not stores.opened

    def test_a_read_that_fails_raises(self, stores, request):
        folder = f"gs://failing-{request.node.name}/edges"
        stores.failing.add(folder + "/")
        with pytest.raises(ValueError, match="UNAVAILABLE"):
            ChunkEdgesMemo(folder).get([chunk(0)])

    def test_a_folder_s_store_is_opened_once_across_fetches(self, edges_dir, stores):
        ChunkEdgesMemo(edges_dir).get([chunk(0)])
        ChunkEdgesMemo(edges_dir).get([chunk(1)])
        assert stores.opened == [edges_dir + "/"]

    def test_get_chunk_edges_with_no_memo_reads_the_folder_s_kept_store(
        self, edges_dir, stores
    ):
        got = get_chunk_edges(edges_dir, [chunk(0), chunk(3)])
        get_chunk_edges(edges_dir, [chunk(1)])
        assert stores.opened == [edges_dir + "/"]
        assert pairs(got)[EDGE_TYPES.in_chunk] == [(1, 2)]

    def test_a_folder_of_any_scheme_is_written_and_read_through_one_kept_store(
        self, request, stores
    ):
        folder = f"memory://edges-{request.node.name}"
        one = Edges([1], [2], affinities=[0.5], areas=[7])
        none = Edges([], [])
        edges_d = {EDGE_TYPES.in_chunk: one}
        edges_d[EDGE_TYPES.between_chunk] = edges_d[EDGE_TYPES.cross_chunk] = none
        put_chunk_edges(folder, chunk(0), edges_d, compression_level=3)
        got = ChunkEdgesMemo(folder).get([chunk(0), chunk(3)])
        again = get_chunk_edges(folder, [chunk(0)])
        assert stores.opened == [folder + "/"]
        assert pairs(got)[EDGE_TYPES.in_chunk] == [(1, 2)]
        assert rows(again) == rows(got)


# Imports io's modules with `cloudfiles` hidden, once what io imports from outside the
# package is loaded, and prints where io was found.
IMPORT_WITHOUT_CLOUDFILES = """
import importlib, sys
import pychunkedgraph.graph, pychunkedgraph.graph.edges.utils
modules = ("store", "bucket", "edge_cache", "edges", "components")
for name in modules:
    sys.modules.pop(f"pychunkedgraph.io.{name}", None)
for name in [n for n in sys.modules if n.startswith("cloudfiles.")] + ["cloudfiles"]:
    sys.modules[name] = None
for name in modules:
    imported = importlib.import_module(f"pychunkedgraph.io.{name}")
print(imported.__file__)
"""


class TestNoCloudFiles:
    def test_io_imports_with_cloudfiles_hidden(self):
        root = Path(edges_io.__file__).resolve().parents[2]
        path = os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))
        done = subprocess.run(
            [sys.executable, "-c", IMPORT_WITHOUT_CLOUDFILES],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": path},
            cwd=root,
            timeout=300,
            check=False,
        )
        assert done.returncode == 0, done.stderr
        assert Path(done.stdout.strip()).resolve().parents[2] == root


class _Graph:
    """Stands in for a graph: an edges folder, and chunk ids that are x coordinates."""

    read_chunk_edges = ChunkedGraph.read_chunk_edges

    def __init__(self, folder: str):
        self.meta = SimpleNamespace(data_source=SimpleNamespace(EDGES=folder))
        # A plain client: an edit scope puts its read cache in front of it.
        self.client = SimpleNamespace()

    def get_chunk_coordinates_multiple(self, chunk_ids):
        return [chunk(int(x)) for x in chunk_ids]


class TestOneFetchARequest:
    def test_inside_an_edit_a_file_is_fetched_once(self, edges_dir, fetched):
        graph = _Graph(edges_dir)
        with edit_scope(graph):
            first = graph.read_chunk_edges([0, 1])
            again = graph.read_chunk_edges([1])
            graph.read_chunk_edges([1, 2])
        assert fetched == [0, 1, 2]
        assert pairs(first)[EDGE_TYPES.in_chunk] == [(1, 2), (11, 12)]
        assert pairs(again)[EDGE_TYPES.in_chunk] == [(11, 12)]

    def test_outside_an_edit_each_read_fetches(self, edges_dir, fetched):
        graph = _Graph(edges_dir)
        graph.read_chunk_edges([1])
        graph.read_chunk_edges([1])
        assert fetched == [1, 1]

    def test_nothing_is_kept_past_the_request(self, edges_dir, fetched):
        graph = _Graph(edges_dir)
        for scope in (edit_scope, request_scope):
            with scope(graph):
                graph.read_chunk_edges([1])
        assert fetched == [1, 1]

    def test_the_edits_of_a_request_and_what_reads_between_them_fetch_once(
        self, edges_dir, fetched
    ):
        """A repair's judging, no edit open, and each run after the first."""
        graph = _Graph(edges_dir)
        with request_scope(graph):
            with edit_scope(graph):
                first = graph.read_chunk_edges([0, 1])
            between = graph.read_chunk_edges([0, 1])
            with edit_scope(graph):
                last = graph.read_chunk_edges([0, 1])
        assert fetched == [0, 1]
        assert rows(first) == rows(between) == rows(last)


ARRAYS = ("node_ids1", "node_ids2", "affinities", "areas")


def same(one: dict[str, Edges], other: dict[str, Edges], types=EDGE_TYPES) -> bool:
    """Whether two reads hold the same arrays, in the same order and of the same dtype."""
    return all(
        getattr(one[t], name).dtype == getattr(other[t], name).dtype
        and np.array_equal(getattr(one[t], name), getattr(other[t], name))
        for t in types
        for name in ARRAYS
    )


@pytest.fixture
def several(tmp_path) -> tuple[str, list[np.ndarray], list[bytes]]:
    """A folder of four chunk files, each with edges of every type, their ids,
    affinities and areas drawn apart; its chunks and their files' bytes, in order."""
    folder = f"file://{tmp_path}"
    rng = np.random.default_rng(46)
    chunks = [chunk(x) for x in range(4)]
    for x, xyz in enumerate(chunks):
        edges_d = {}
        for t, edge_type in enumerate(EDGE_TYPES):
            n = 40 * (x + 1) + t
            ids = rng.integers(1, 2**40, size=2 * n, dtype=np.uint64)
            edges_d[edge_type] = Edges(
                ids[:n],
                ids[n:],
                affinities=rng.random(n, dtype=np.float32),
                areas=rng.integers(1, 1000, size=n),
            )
        put_chunk_edges(folder, xyz, edges_d, compression_level=3)
    contents = [(tmp_path / edges_io._chunk_file(xyz)).read_bytes() for xyz in chunks]
    return folder, chunks, contents


@pytest.fixture
def decoded(monkeypatch) -> list[tuple[int, int]]:
    """Each `_parse_edges` call from here on: how many files it was given, and the
    thread it ran on."""
    calls = []
    spy(
        monkeypatch,
        edges_io,
        "_parse_edges",
        lambda compressed: calls.append((len(compressed), threading.get_ident())),
    )
    return calls


@pytest.fixture
def held_back(monkeypatch) -> threading.Event:
    """No file is decoded until this is set."""
    ready, parse = threading.Event(), edges_io._parse_edges

    def waiting(compressed):
        assert ready.wait(timeout=20)
        return parse(compressed)

    monkeypatch.setattr(edges_io, "_parse_edges", waiting)
    return ready


@pytest.fixture
def pools(monkeypatch) -> list[ThreadPoolExecutor]:
    """The thread pools the io module makes from here on, in order."""
    made, make = [], edges_io.ThreadPoolExecutor

    def recorded(*args, **kwargs):
        made.append(make(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(edges_io, "ThreadPoolExecutor", recorded)
    return made


class TestAWideRead:
    """Of more chunks than are held decoded, for the edges of some supervoxels."""

    @pytest.fixture(autouse=True)
    def of(self, several, monkeypatch) -> np.ndarray:
        """A read of three chunks is a wide one; it asks for the edges of these."""
        monkeypatch.setattr(edges_io, "HELD", 2)
        whole = concatenate_chunk_edges(_parse_edges(several[2]))
        firsts = np.concatenate([edges.node_ids1 for edges in whole.values()])
        return np.unique(firsts)[::3]

    @pytest.mark.parametrize("types", [EDGE_TYPES, (EDGE_TYPES.cross_chunk,)])
    def test_it_answers_as_one_that_holds_every_file(self, several, of, types):
        """In the order asked, a missing and an empty file among them."""
        folder, chunks, contents = several
        Path(folder.removeprefix("file://"), _names(5)[0]).write_bytes(b"")
        asked = [chunks[2], chunk(9), chunks[0], chunk(5), chunks[3], chunks[1]]
        parsed = _parse_edges([contents[x] for x in (2, 0, 3, 1)])
        for some, any_ in ((of, True), (of[:0], False)):
            expected = concatenate_chunk_edges(parsed, types, some)
            assert any_ == any(len(edges) for edges in expected.values())
            for read in (ChunkEdgesMemo(folder).get, partial(get_chunk_edges, folder)):
                got = read(asked, types, some)
                assert list(got) == list(types) and same(got, expected, types)

    @pytest.mark.parametrize("disk", [None, "kept", "trimmed"])
    def test_no_file_is_fetched_twice_or_held_decoded(
        self, several, of, fetched, monkeypatch, tmp_path_factory, disk
    ):
        """Whatever the request read before or reads after, and whatever the disk lets go
        of meanwhile; one there is not is asked for once too."""
        folder, chunks, contents = several
        where = tmp_path_factory.mktemp("cache")
        cache = edge_cache.EdgeFileCache(str(where), 2**30) if disk else None
        monkeypatch.setattr(edge_cache, "from_environment", lambda: cache)
        memo, parsed = ChunkEdgesMemo(folder), _parse_edges(contents)
        assert same(memo.get(chunks[:1]), concatenate_chunk_edges(parsed[:1]))
        for _ in range(2):
            got = memo.get([*chunks, chunk(9)], of=of)
            assert same(got, concatenate_chunk_edges(parsed, of=of))
            held = [memo._files[x, 0, 0].content.result() for x in (1, 2, 3, 9)]
            assert held == [*contents[1:], b""]
            for file in where.rglob("*") if disk == "trimmed" else ():
                file.unlink() if file.is_file() else None
        assert same(memo.get(chunks[2:]), concatenate_chunk_edges(parsed[2:]))
        assert rows(memo.get([chunk(9)])) == {t: [] for t in EDGE_TYPES}
        assert fetched == [0, 1, 2, 3, 9]

    def test_the_disk_is_asked_first_and_gets_what_it_lacks(
        self, several, of, fetched, monkeypatch, tmp_path_factory
    ):
        folder, chunks, contents = several
        where = str(tmp_path_factory.mktemp("cache"))
        cache = edge_cache.EdgeFileCache(where, 2**30)
        monkeypatch.setattr(edge_cache, "from_environment", lambda: cache)
        ChunkEdgesMemo(folder).get(chunks[1:2])
        for _ in range(2):
            got = ChunkEdgesMemo(folder).get(chunks, of=of)
            assert same(got, concatenate_chunk_edges(_parse_edges(contents), of=of))
        assert fetched == [1, 0, 2, 3]
        assert [cache.get(folder, name) for name in _names(0, 1, 2, 3)] == contents

    def test_a_file_on_its_way_over_a_lane_is_waited_for(
        self, several, of, stores, over_lane
    ):
        """And serves a read after it."""
        folder, chunks, contents = several
        memo, parsed = ChunkEdgesMemo(folder), _parse_edges(contents)
        on_their_way = memo.ahead(chunks[:2])
        assert same(memo.get(chunks, of=of), concatenate_chunk_edges(parsed, of=of))
        assert [one.waited for one in on_their_way] == [1, 1]
        assert same(memo.get(chunks[:2]), concatenate_chunk_edges(parsed[:2]))
        assert over_lane == [_names(0, 1), _names(2, 3), []]

    def test_a_file_a_lane_does_not_bring_is_asked_of_the_store_once(
        self, several, of, fetched, monkeypatch
    ):
        """Whatever the request reads after."""
        folder, chunks, contents = several
        lost = lambda _, names: [_Asked(b"", status=503) for _ in names]
        monkeypatch.setattr(bucket, "ask", lost)
        memo, parsed = ChunkEdgesMemo(folder), _parse_edges(contents)
        for _ in range(2):
            got = memo.get(chunks, of=of)
            assert same(got, concatenate_chunk_edges(parsed, of=of))
        assert same(memo.get(chunks[:2]), concatenate_chunk_edges(parsed[:2]))
        assert sorted(fetched) == [0, 1, 2, 3]

    def test_its_files_are_asked_ahead_and_none_is_decoded_for_that(
        self, several, of, fetched, decoded
    ):
        folder, chunks, _ = several
        memo = ChunkEdgesMemo(folder)
        for task in memo.ahead(chunks):
            task.result(timeout=20)
        assert fetched == [0, 1, 2, 3] and not decoded
        memo.get(chunks, of=of)
        assert [count for count, _ in decoded] == [1] * 4
        assert threading.get_ident() not in {thread for _, thread in decoded}

    def test_its_tasks_may_be_begun_in_any_order(
        self, several, of, pools, held_back, monkeypatch
    ):
        """By one thread, the newest first: none waits for another of its own pool."""
        folder, chunks, contents = several
        monkeypatch.setattr(edges_io.os, "cpu_count", lambda: 1)
        memo = ChunkEdgesMemo(folder)
        for pool in pools:
            pool._work_queue = queue.LifoQueue()
        memo.ahead(chunks[:2])
        with ThreadPoolExecutor(1) as asker:
            wide = asker.submit(memo.get, chunks, of=of)
            time.sleep(0.1)
            held_back.set()
            try:
                got = wide.result(timeout=20)
            finally:
                for pool in pools:
                    pool.shutdown(wait=False, cancel_futures=True)
        assert same(got, concatenate_chunk_edges(_parse_edges(contents), of=of))

    def test_each_file_is_decoded_by_itself_with_no_request_too(
        self, several, of, decoded
    ):
        """So the edges of a file that nobody asked for are let go of before the next."""
        folder, chunks, _ = several
        get_chunk_edges(folder, chunks, of=of)
        assert [count for count, _ in decoded] == [1] * 4
        assert threading.get_ident() not in {thread for _, thread in decoded}

    def test_what_it_took_serves_the_reads_after_it(self, several, of, decoded):
        """Of the same supervoxels or fewer, of a type alone, narrow or wide; a supervoxel
        no edge of a file starts at, as a piece an edit made, is no reason to decode."""
        folder, chunks, contents = several
        memo, parsed = ChunkEdgesMemo(folder), _parse_edges(contents)
        memo.get(chunks, of=of)
        done, some = len(decoded), (EDGE_TYPES.in_chunk,)
        more = np.r_[np.uint64(0), of, of[-1:] + np.uint64(1) << np.uint64(20)]
        for chosen, ids, types in (
            ([0, 1, 2, 3], of, EDGE_TYPES),
            ([2, 1], of[::2], some),
            ([3, 0, 1], more, EDGE_TYPES),
        ):
            got = memo.get([chunks[x] for x in chosen], types, ids)
            asked = [parsed[x] for x in chosen]
            assert same(got, concatenate_chunk_edges(asked, types, ids), types)
        assert len(decoded) == done

    def test_only_a_file_that_was_not_asked_for_an_end_is_decoded_again(
        self, several, of, decoded
    ):
        """Each file's first ends in a range of their own, as a graph's are."""
        folder, chunks, _ = several
        whole = {}
        for x, xyz in enumerate(chunks):
            ends = np.arange(100 * x + 10, 100 * x + 20, dtype=np.uint64)
            whole[x] = {t: Edges(ends, ends + np.uint64(50)) for t in EDGE_TYPES}
            put_chunk_edges(folder, xyz, whole[x], compression_level=3)
        memo, ids = ChunkEdgesMemo(folder), np.array([10, 12, 115, 213, 319], np.uint64)
        some = (EDGE_TYPES.in_chunk, EDGE_TYPES.between_chunk)
        for of, types, again in (
            (ids, some, 4),
            (np.sort(np.r_[ids, np.uint64([5, 25, 199, 999])]), some, 0),
            (np.sort(np.r_[ids, np.uint64([116])]), some, 1),
            (ids, EDGE_TYPES, 4),
        ):
            before = len(decoded)
            got = memo.get(chunks, types, of)
            assert {t: got[t].node_ids1.tolist() for t in types} == {
                t: [i for i in of.tolist() if 10 <= i % 100 < 20] for t in types
            }
            assert len(decoded) - before == again

    def test_reads_one_after_another_answer_as_each_alone(self, several, of):
        """Asked by one array a caller writes each read's supervoxels into, too."""
        folder, chunks, contents = several
        rng, parsed = np.random.default_rng(363), _parse_edges(contents)
        firsts = [edges.node_ids1 for file in parsed for edges in file.values()]
        firsts = np.unique(np.concatenate([*firsts, np.arange(9, dtype=np.uint64)]))
        for size in [1, 5, 60, firsts.size - 5] * 5:
            memo, asked_by = ChunkEdgesMemo(folder), np.zeros(size, dtype=np.uint64)
            for _ in range(6):
                chosen = rng.permutation(4)[: rng.integers(1, 5)]
                types = [t for t in EDGE_TYPES if rng.random() < 0.7] or [*EDGE_TYPES]
                ids = np.sort(rng.choice(firsts, size, replace=False))
                asked_by[:] = ids
                got = memo.get([chunks[x] for x in chosen], types, asked_by)
                asked = [parsed[x] for x in chosen]
                assert same(got, concatenate_chunk_edges(asked, types, ids), types)

    @pytest.mark.parametrize("beside", ["a turn", "a thread"])
    def test_who_reads_beside_it_asks_for_none_of_its_files(
        self, several, of, fetched, held_back, beside
    ):
        """In a turn of the same thread or on another, before one of them is decoded."""
        folder, chunks, contents = several
        memo = ChunkEdgesMemo(folder)
        memo.ahead(chunks)

        def narrow():
            overlap.sent()
            asked = memo.ahead(chunks[1:3])
            held_back.set()
            overlap.until(asked)
            return memo.get(chunks[1:3])

        if beside == "a turn":
            with overlap.beside(narrow) as other:
                wide, its = memo.get(chunks, of=of), other.result()
        else:
            with ThreadPoolExecutor(1) as pool:
                other = pool.submit(narrow)
                wide, its = memo.get(chunks, of=of), other.result(timeout=20)
        parsed = _parse_edges(contents)
        assert same(wide, concatenate_chunk_edges(parsed, of=of))
        assert same(its, concatenate_chunk_edges(parsed[1:3]))
        assert fetched == [0, 1, 2, 3]

    def test_one_that_fails_raises(self, several, of, stores):
        folder, chunks, _ = several
        stores.failing.add(folder + "/")
        for read in (ChunkEdgesMemo(folder).get, partial(get_chunk_edges, folder)):
            with pytest.raises(ValueError, match="UNAVAILABLE"):
                read(chunks, of=of)


class TestSideBySideDecode:
    def test_a_several_file_memo_read_holds_parse_edges_of_all_files(
        self, several, decoded
    ):
        folder, chunks, contents = several
        expected = _parse_edges(contents)
        memo = ChunkEdgesMemo(folder)
        got = memo.get(chunks)
        held = [task.result() for task in memo.ahead(chunks)]
        assert all(same(one, other) for one, other in zip(held, expected))
        assert same(got, concatenate_chunk_edges(expected))
        assert rows(got) == rows(get_chunk_edges(folder, chunks))
        assert sorted(n for n, _ in decoded) == [1, 1, 1, 1, len(chunks)]
        side_by_side = [ident for n, ident in decoded if n == 1]
        assert threading.get_ident() not in side_by_side

    def test_files_are_joined_in_file_order_whichever_decode_ends_first(
        self, several, monkeypatch
    ):
        folder, chunks, contents = several
        expected = _parse_edges(contents)
        first = contents[0]
        spy(
            monkeypatch,
            edges_io,
            "_parse_edges",
            lambda compressed: time.sleep(0.3) if compressed[0] == first else None,
        )
        memo = ChunkEdgesMemo(folder)
        got = memo.get(chunks)
        held = [task.result() for task in memo.ahead(chunks)]
        assert all(same(one, other) for one, other in zip(held, expected))
        assert same(got, concatenate_chunk_edges(expected))

    def test_a_file_asked_ahead_is_read_while_its_caller_goes_on(
        self, several, held_back, fetched
    ):
        """`ahead` waiting for what it asks, or `get` reading a file again."""
        folder, chunks, contents = several
        memo = ChunkEdgesMemo(folder)
        memo.ahead(chunks)
        assert fetched == [0, 1, 2, 3], "every file is asked at once"
        assert not any(task.done() for task in memo.ahead(chunks[:2]))
        held_back.set()
        assert same(memo.get(chunks), concatenate_chunk_edges(_parse_edges(contents)))
        assert fetched == [0, 1, 2, 3]

    def test_what_runs_beside_the_caller_goes_on_while_a_file_is_waited_for(
        self, several, held_back
    ):
        folder, chunks, _ = several
        turns = []

        def beside():
            turns.append("begun")
            overlap.sent()
            turns.append("went on")
            held_back.set()

        with overlap.beside(beside):
            ChunkEdgesMemo(folder).get(chunks)
            assert turns == ["begun", "went on"]

    def test_a_file_not_begun_when_the_memo_is_dropped_is_never_read(
        self, several, held_back, monkeypatch, decoded
    ):
        folder, chunks, _ = several
        monkeypatch.setattr(edges_io.os, "cpu_count", lambda: 1)
        memo = ChunkEdgesMemo(folder)
        tasks = memo.ahead(chunks)
        del memo
        gc.collect()
        held_back.set()
        tasks[0].result(timeout=10)
        assert [task.cancelled() for task in tasks] == [False, True, True, True]
        assert len(decoded) == 1

    def test_one_pool_serves_every_fetch_of_a_memo(self, several, pools):
        folder, chunks, _ = several
        memo = ChunkEdgesMemo(folder)
        memo.get(chunks[:2])
        memo.get(chunks[2:])
        assert [len(pool._threads) > 0 for pool in pools] == [True, False]

    def test_the_pools_are_shut_when_the_memo_is_dropped(
        self, several, pools, monkeypatch
    ):
        folder, chunks, _ = several
        monkeypatch.setattr(edges_io, "HELD", 3)
        memo = ChunkEdgesMemo(folder)
        memo.get(chunks, of=np.arange(9, dtype=np.uint64))
        threads = [thread for pool in pools for thread in pool._threads]
        del memo
        gc.collect()
        for thread in threads:
            thread.join(timeout=10)
        assert [pool._shutdown for pool in pools] == [True, True]
        assert threads and not any(thread.is_alive() for thread in threads)

    def test_an_edit_s_pool_is_shut_at_the_edit_s_end(self, several, pools):
        folder, _, _ = several
        graph = _Graph(folder)
        with edit_scope(graph):
            graph.read_chunk_edges([0, 1])
            graph.read_chunk_edges([2, 3])
            assert [pool._shutdown for pool in pools] == [False, False]
        assert [pool._shutdown for pool in pools] == [True, True]

    def test_get_chunk_edges_with_no_memo_decodes_every_file_in_one_call(
        self, several, decoded, pools
    ):
        folder, chunks, contents = several
        got = get_chunk_edges(folder, chunks)
        assert decoded == [(len(chunks), threading.get_ident())]
        assert pools == []
        assert rows(got) == rows(concatenate_chunk_edges(_parse_edges(contents)))
