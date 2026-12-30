# pylint: disable=invalid-name, missing-docstring
"""
Functions for reading and writing edges from cloud storage.
"""

import os
import threading
import weakref
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Callable
from typing import Dict
from typing import Iterable
from typing import List
from typing import NamedTuple
from typing import Optional
from typing import Tuple

import numpy as np
import zstandard as zstd
from kvdbclient import lanes
from kvdbclient import overlap
from kvdbclient.id_arrays import isin

from . import bucket
from . import edge_cache
from . import store
from .protobuf.chunkEdges_pb2 import EdgesMsg
from .protobuf.chunkEdges_pb2 import ChunkEdgesMsg
from ..graph.edges import Edges
from ..graph.edges import EDGE_TYPES
from ..graph import basetypes
from ..graph.edges.utils import concatenate_chunk_edges
from ..graph.edges.utils import starting_in

#: The most chunks whose files are held decoded, some 3 MB each. A read of more for the
#: edges of some supervoxels is a wide one, as of points far apart: of its files an object
#: has under a hundredth, so they are held as they came, compressed to a fourth, and each
#: is decoded, cut to the edges asked for and let go of.
HELD = 32


def serialize(edges: Edges) -> EdgesMsg:
    edges_proto = EdgesMsg()
    edges_proto.node_ids1 = edges.node_ids1.astype(basetypes.NODE_ID).tobytes()
    edges_proto.node_ids2 = edges.node_ids2.astype(basetypes.NODE_ID).tobytes()
    edges_proto.affinities = edges.affinities.astype(basetypes.EDGE_AFFINITY).tobytes()
    edges_proto.areas = edges.areas.astype(basetypes.EDGE_AREA).tobytes()
    return edges_proto


#: Each edge type by its field's number in a chunk's message.
_TYPES = {
    ChunkEdgesMsg.DESCRIPTOR.fields_by_name[field].number: edge_type
    for field, edge_type in EDGE_TYPES._asdict().items()
}
#: The numbers of an edge type's columns in its message, as `Edges.over` takes them, and
#: how each one's values are stored.
_COLUMNS = {
    EdgesMsg.DESCRIPTOR.fields_by_name[field].number: np.dtype(dtype)
    for field, dtype in (
        ("node_ids1", basetypes.NODE_ID),
        ("node_ids2", basetypes.NODE_ID),
        ("affinities", basetypes.EDGE_AFFINITY),
        ("areas", basetypes.EDGE_AREA),
    )
}


def _varint(message: memoryview, at: int) -> Tuple[int, int]:
    """The protobuf integer at `at`, and where the byte after it is."""
    value = shift = 0
    while True:
        byte = message[at]
        at += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, at
        shift += 7


def _fields(message: memoryview, known) -> Dict[int, memoryview]:
    """
    Each field of an encoded message by its number, laid over the message's own bytes.
    Raises ValueError unless every field is one of `known`, holds bytes, comes once and
    ends inside the message, as `put_chunk_edges` writes them.
    """
    found, at = {}, 0
    while at < len(message):
        tag, at = _varint(message, at)
        size, at = _varint(message, at)
        number, kind = tag >> 3, tag & 7
        if kind != 2 or number not in known or number in found:
            raise ValueError("a field no edge file is written with")
        if at + size > len(message):
            raise ValueError("a field ends past its message")
        found[number] = message[at : at + size]
        at += size
    return found


def _laid(content) -> Dict[str, Edges]:
    """
    A chunk's edges by type, each column laid over the decompressed message `content`,
    none copied: the library copies every column twice, those no caller asks for too.
    Raises ValueError or IndexError for a message `put_chunk_edges` would not write.
    """
    types = _fields(memoryview(content), _TYPES)
    edges = {}
    for number, edge_type in _TYPES.items():
        columns = _fields(types.get(number, memoryview(b"")), _COLUMNS)
        edges[edge_type] = Edges.over(
            *(
                np.frombuffer(columns.get(at, b""), dtype)
                for at, dtype in _COLUMNS.items()
            )
        )
    return edges


def deserialize(edges_message: EdgesMsg) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sv_ids1 = np.frombuffer(edges_message.node_ids1, basetypes.NODE_ID)
    sv_ids2 = np.frombuffer(edges_message.node_ids2, basetypes.NODE_ID)
    affinities = np.frombuffer(edges_message.affinities, basetypes.EDGE_AFFINITY)
    areas = np.frombuffer(edges_message.areas, basetypes.EDGE_AREA)
    return Edges(sv_ids1, sv_ids2, affinities=affinities, areas=areas)


def _parse_edges(compressed: List[bytes]) -> List[Dict]:
    result = []
    if len(compressed) == 0:
        return result
    zdc = zstd.ZstdDecompressor()
    try:
        n_threads = int(os.environ.get("ZSTD_THREADS", 1))
    except ValueError:
        n_threads = 1

    decompressed = []
    try:
        decompressed = zdc.multi_decompress_to_buffer(compressed, threads=n_threads)
    except ValueError:
        for content in compressed:
            decompressed.append(zdc.decompressobj().decompress(content))

    for content in decompressed:
        try:
            result.append(_laid(content))
            continue
        except (ValueError, IndexError):
            pass  # The library reads any other message, or tells what is wrong with it.
        chunk_edges = ChunkEdgesMsg()
        chunk_edges.ParseFromString(memoryview(content))
        edges_dict = {}
        edges_dict[EDGE_TYPES.in_chunk] = deserialize(chunk_edges.in_chunk)
        edges_dict[EDGE_TYPES.between_chunk] = deserialize(chunk_edges.between_chunk)
        edges_dict[EDGE_TYPES.cross_chunk] = deserialize(chunk_edges.cross_chunk)
        result.append(edges_dict)
    return result


def _chunk_file(chunk_coordinates) -> str:
    """A chunk's edge file name, from its coordinates: edges_x_y_z.serialization.compression."""
    chunk_str = "_".join(str(coord) for coord in chunk_coordinates)
    return f"edges_{chunk_str}.proto.zst"


# A decode of compressed edge files: each file's edges by type, in the files' order.
Parse = Callable[[List[bytes]], List[Dict[str, Edges]]]


def _chunk_files(chunks_coordinates: List[np.ndarray]) -> Dict[str, Tuple[int, ...]]:
    """Each chunk's file name, to the chunk's coordinates."""
    return {
        _chunk_file(chunk_coords): tuple(int(c) for c in chunk_coords)
        for chunk_coords in chunks_coordinates
    }


def _decode_chunk_files(
    chunks: Dict[str, Tuple[int, ...]],
    contents: Dict[str, bytes],
    parse: Optional[Parse] = None,
) -> Dict[Tuple[int, ...], Dict[str, Edges]]:
    """Each chunk's edges by type, from its file's bytes by `parse`, `_parse_edges` unless
    given; a file with none is left out."""
    found = [(chunks[name], content) for name, content in contents.items() if content]
    parsed = (parse or _parse_edges)([content for _, content in found])
    return {chunk: edges for (chunk, _), edges in zip(found, parsed)}


def read_chunk_files(
    edges_dir: str,
    chunks_coordinates: List[np.ndarray],
    parse: Optional[Parse] = None,
) -> Dict[Tuple[int, ...], Dict[str, Edges]]:
    """Each chunk's edges by type, decoded all at once by `parse`, `_parse_edges` unless
    given.

    Every file is asked at once of the folder's kept store. A missing or empty file leaves
    its chunk out; a read that fails raises, after the store's own retries.
    """
    chunks = _chunk_files(chunks_coordinates)
    if not chunks:
        return {}
    folder_store = store.kept_store(edges_dir)
    reads = {name: folder_store.read(name) for name in chunks}
    contents = {name: read.result().value for name, read in reads.items()}
    return _decode_chunk_files(chunks, contents, parse)


def _parse_file(content: bytes) -> Dict[str, Edges]:
    """One file's edges by type, decoded as `_parse_edges` decodes it."""
    return _parse_edges([content])[0]


def get_chunk_edges(
    edges_dir: str,
    chunks_coordinates: List[np.ndarray],
    edge_types: Iterable[str] = EDGE_TYPES,
    of: Optional[np.ndarray] = None,
) -> Dict[str, Edges]:
    """The chunks' edges of `edge_types` joined by type, with `of`, supervoxels sorted,
    those alone whose first end is one of them; their files read through the folder's
    kept store; ingest's and repair's read, which never uses the edge file cache."""
    if of is not None and len(chunks_coordinates) > HELD:
        kept, edge_types = store.kept_store(edges_dir), tuple(edge_types)
        reads = [(name, kept.read(name)) for name in _chunk_files(chunks_coordinates)]

        def part(name: str, read) -> Optional[Dict[str, Edges]]:
            return _cut(_read_file(edges_dir, name, None, read), edge_types, of)

        with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
            return _joined(pool, [partial(part, *one) for one in reads], edge_types)
    found = read_chunk_files(edges_dir, chunks_coordinates)
    return concatenate_chunk_edges(list(found.values()), edge_types, of)


def _cut(
    edges: Optional[Dict[str, Edges]], edge_types: Iterable[str], of: np.ndarray
) -> Optional[Dict[str, Edges]]:
    """A file's edges of `edge_types` that start in `of`; None for no file."""
    return edges and {kind: starting_in(edges[kind], of) for kind in edge_types}


class _Taken(NamedTuple):
    """
    What a read took of a file: its edges of some types that start at one of `ids`, the
    supervoxels it asked for between `low` and `high`, the lowest and the highest that an
    edge of these types starts at in the file.
    """

    low: int
    high: int
    ids: np.ndarray
    edges: Dict[str, Edges]

    @classmethod
    def of_file(cls, edges: Dict[str, Edges], edge_types, of: np.ndarray) -> "_Taken":
        firsts = [edges[kind].node_ids1 for kind in edge_types]
        firsts = [ids for ids in firsts if ids.size] or [np.array([0], of.dtype)]
        low, high = min(ids.min() for ids in firsts), max(ids.max() for ids in firsts)
        # A copy, as the caller may write other supervoxels into its array.
        asked = _within(of, low, high).copy()
        return cls(low, high, asked, _cut(edges, edge_types, of))

    def holds(self, edge_types: Iterable[str], of: np.ndarray) -> bool:
        """Whether every edge of the file of `edge_types` that starts in `of` is here."""
        ids = _within(of, self.low, self.high)
        return self.edges.keys() >= set(edge_types) and isin(ids, self.ids).all()


def _within(of: np.ndarray, low: int, high: int) -> np.ndarray:
    """Those of `of`, sorted, from `low` to `high`."""
    return of[np.searchsorted(of, low) : np.searchsorted(of, high, side="right")]


class _Compressed:
    """A file of a wide read as a memo holds it: `content`, the task that brings it, and
    what the last read that had it decoded took of it."""

    def __init__(self, content: Future):
        self.content = content
        self._taken: Optional[_Taken] = None

    def edges(self) -> Optional[Dict[str, Edges]]:
        """Its edges by type, decoded anew each time; None for a missing or empty file."""
        content = self.content.result()
        return _parse_file(content) if content else None

    def cut(self, edge_types, of: np.ndarray) -> Optional[Dict[str, Edges]]:
        """`_cut` of its edges, for which it is decoded where what was taken of it does
        not hold them."""
        taken = self._taken
        if taken is None or not taken.holds(edge_types, of):
            edges = self.edges()
            if edges is None:
                return None
            taken = self._taken = _Taken.of_file(edges, edge_types, of)
        return _cut(taken.edges, edge_types, of)


def _joined(
    pool: ThreadPoolExecutor,
    parts: List[Callable[[], Optional[Dict[str, Edges]]]],
    edge_types: Iterable[str],
) -> Dict[str, Edges]:
    """What each of `parts` gives of a file, called by a task of `pool`, joined by type in
    their order."""
    tasks = [pool.submit(part) for part in parts]
    overlap.until([_last_of(tasks)])
    found = [task.result() for task in tasks]
    return concatenate_chunk_edges([edges for edges in found if edges], edge_types)


def _last_of(tasks: List[Future]) -> Future:
    """What ends with the last of `tasks`: who waits for each of hundreds looks at all the
    others again whenever one ends."""
    last, lock, left = Future(), threading.Lock(), len(tasks) + 1

    def ended(_) -> None:
        nonlocal left
        with lock:
            left -= 1
            if left:
                return
        last.set_result(None)

    for task in tasks:
        task.add_done_callback(ended)
    ended(None)
    return last


class ChunkEdgesMemo:
    """One edges folder's chunk files, each read and decoded once while this is held.

    Edge files are written by ingest alone, so a file read once stays what its chunk
    holds. Every answer is a new join, so no caller receives the arrays kept here.

    A file is asked first of the edge file cache on the pod's disk, as the environment
    sets it when the memo is made; the rest all at once by `ahead`, which returns, and
    `get` waits for those it asks.

    A file is one task of a thread pool the memo holds, from its bytes to its edges. One
    of a bucket comes over the calling thread's lane, `bucket`, and is a task once it is
    there. The pool starts a thread only when every one it has is busy, never more than
    the CPUs. It is shut when the memo is dropped, at its request's end, and a file not
    begun by then is never read. No pool is kept past a memo: ingest reads through
    `get_chunk_edges`, and a forked worker cannot use its parent's threads.

    A file first asked for by a wide read, of more than `HELD` chunks, is held compressed
    with what was taken of it. A pool of its own brings such files: a task that decodes
    waits for one that brings, never for another of its own pool, which it could keep from
    its turn.
    """

    def __init__(self, edges_dir: str):
        self._edges_dir = edges_dir
        self._cache = edge_cache.from_environment()
        # chunk coordinates -> its edges by type, None for no file, worked out by the
        # pool, or its file: on its way over a lane, or held compressed.
        self._files: Dict[Tuple[int, ...], "Future | lanes.Answer | _Compressed"] = {}
        self._lock = threading.Lock()
        cpus = os.cpu_count() or 1
        self._pool = ThreadPoolExecutor(cpus, thread_name_prefix="edge-files")
        self._bringers = ThreadPoolExecutor(cpus, thread_name_prefix="edge-files-come")
        for pool in (self._pool, self._bringers):
            weakref.finalize(self, pool.shutdown, wait=False, cancel_futures=True)

    def ahead(self, chunks_coordinates: List[np.ndarray]) -> overlap.Awaited:
        """What each chunk's file is waited for by, one not asked before asked now."""
        chunks = _chunk_files(chunks_coordinates)
        folder, cache = self._edges_dir, self._cache
        with self._lock:
            new = [name for name, chunk in chunks.items() if chunk not in self._files]
            lacking = [n for n in new if cache is None or not cache.holds(folder, n)]
            # What the disk lacks is asked for here, so all are out at once.
            asked = bucket.ask(folder, lacking)
            if asked is None:
                asked = [store.kept_store(folder).read(name) for name in lacking]
            asked = dict(zip(lacking, asked))
            for name in new:
                one = asked.get(name)
                if not isinstance(one, lanes.Answer):
                    one = self._task(name, one, decoded=len(chunks) <= HELD)
                self._files[chunks[name]] = one
            held = [self._files[chunk] for chunk in chunks.values()]
        return [x.content if isinstance(x, _Compressed) else x for x in held]

    def _task(self, name: str, asked, decoded: bool = True) -> "Future | _Compressed":
        """The pool's, from a file to its edges, or the bringers', no further than its
        content; `asked` as `_file` takes it."""
        what = self._edges_dir, name, self._cache, asked
        if decoded:
            return self._pool.submit(_read_file, *what)
        return _Compressed(self._bringers.submit(_file, *what))

    def _held(
        self, chunks_coordinates: List[np.ndarray], whole: bool
    ) -> "List[Future | _Compressed]":
        """What is held of each chunk's file, one that came over a lane given to a pool
        now; with `whole` the pool's task to its edges, one held compressed decoded."""
        chunks = _chunk_files(chunks_coordinates)
        with self._lock:
            for name, chunk in chunks.items():
                one = self._files[chunk]
                if isinstance(one, lanes.Answer):
                    decoded = whole or len(chunks) <= HELD
                    self._files[chunk] = self._task(name, one, decoded)
                elif whole and isinstance(one, _Compressed):
                    self._files[chunk] = self._pool.submit(one.edges)
            return [self._files[chunk] for chunk in chunks.values()]

    def get(
        self,
        chunks_coordinates: List[np.ndarray],
        edge_types: Iterable[str] = EDGE_TYPES,
        of: Optional[np.ndarray] = None,
    ) -> Dict[str, Edges]:
        """The chunks' edges of `edge_types` joined by type, with `of`, supervoxels
        sorted, those alone whose first end is one of them; what `overlap` runs beside
        the caller goes on while a file is waited for."""
        coming, edge_types = self.ahead(chunks_coordinates), tuple(edge_types)
        # What comes over a lane is taken in by this thread alone.
        overlap.until([one for one in coming if isinstance(one, lanes.Answer)])
        held = self._held(chunks_coordinates, whole=of is None)
        # The pool's tasks are waited for here, so none of them waits for another.
        overlap.until([one for one in held if isinstance(one, Future)])
        if any(isinstance(one, _Compressed) for one in held):

            def part(one) -> Optional[Dict[str, Edges]]:
                if isinstance(one, _Compressed):
                    return one.cut(edge_types, of)
                return _cut(one.result(), edge_types, of)

            return _joined(self._pool, [partial(part, one) for one in held], edge_types)
        found = [task.result() for task in held]
        found = [edges for edges in found if edges is not None]
        return concatenate_chunk_edges(found, edge_types, of)


def _read_file(
    edges_dir: str, name: str, cache: Optional[edge_cache.EdgeFileCache], asked
) -> Optional[Dict[str, Edges]]:
    """One file's edges by type, None for a missing or empty one; `asked` as `_file`
    takes it."""
    content = _file(edges_dir, name, cache, asked)
    return _parse_file(content) if content else None


def _file(
    edges_dir: str, name: str, cache: Optional[edge_cache.EdgeFileCache], asked
) -> "Optional[bytes | memoryview]":
    """
    One file's content, none for a missing one: of `cache` when `asked` is None, else by
    `asked`, its read already sent, over a lane or to the store, and put in `cache` then.
    A file `cache` lets go before it is read is asked of the store.
    """
    content = cache.get(edges_dir, name) if asked is None else None
    if content is None:
        content = _content(edges_dir, name, asked)
        if cache is not None and content:
            cache.put(edges_dir, name, content)
    return content


def _content(edges_dir: str, name: str, asked) -> "Optional[bytes | memoryview]":
    """What `asked`, the read of a file, brings; one that it does not bring over a lane, or
    that was not asked for, is read of the store."""
    if isinstance(asked, lanes.Answer):
        try:
            return bucket.content(asked)
        except bucket.Unread:
            asked = None
    asked = store.kept_store(edges_dir).read(name) if asked is None else asked
    return asked.result().value


def put_chunk_edges(
    edges_dir: str, chunk_coordinates: np.ndarray, edges_d, compression_level: int
) -> None:
    """Write the chunk's edges, zstd-compressed, through the folder's kept store."""
    chunk_edges = ChunkEdgesMsg()
    chunk_edges.in_chunk.CopyFrom(serialize(edges_d[EDGE_TYPES.in_chunk]))
    chunk_edges.between_chunk.CopyFrom(serialize(edges_d[EDGE_TYPES.between_chunk]))
    chunk_edges.cross_chunk.CopyFrom(serialize(edges_d[EDGE_TYPES.cross_chunk]))

    cctx = zstd.ZstdCompressor(level=compression_level)
    content = cctx.compress(chunk_edges.SerializeToString())
    store.kept_store(edges_dir).write(_chunk_file(chunk_coordinates), content).result()
