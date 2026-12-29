# pylint: disable=invalid-name, missing-docstring
"""
Functions for reading and writing edges from cloud storage.
"""

import os
import threading
import weakref
from concurrent.futures import Future
from concurrent.futures import ThreadPoolExecutor
from typing import Callable
from typing import Dict
from typing import Iterable
from typing import List
from typing import Optional
from typing import Tuple

import numpy as np
import zstandard as zstd
from kvdbclient import lanes
from kvdbclient import overlap

from . import bucket
from . import edge_cache
from . import store
from .protobuf.chunkEdges_pb2 import EdgesMsg
from .protobuf.chunkEdges_pb2 import ChunkEdgesMsg
from ..graph.edges import Edges
from ..graph.edges import EDGE_TYPES
from ..graph import basetypes
from ..graph.edges.utils import concatenate_chunk_edges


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
    found = read_chunk_files(edges_dir, chunks_coordinates)
    return concatenate_chunk_edges(list(found.values()), edge_types, of)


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
    """

    def __init__(self, edges_dir: str):
        self._edges_dir = edges_dir
        self._cache = edge_cache.from_environment()
        # chunk coordinates -> its edges by type, None for no file, worked out by the
        # pool, or its file on its way over a lane.
        self._files: Dict[Tuple[int, ...], "Future | lanes.Answer"] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(
            max_workers=os.cpu_count() or 1, thread_name_prefix="edge-files"
        )
        weakref.finalize(self, self._pool.shutdown, wait=False, cancel_futures=True)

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
                over_lane = isinstance(one, lanes.Answer)
                self._files[chunks[name]] = one if over_lane else self._task(name, one)
            return [self._files[chunk] for chunk in chunks.values()]

    def _task(self, name: str, asked) -> Future:
        """The pool's, from a file to its edges; `asked` as `_read_file` takes it."""
        return self._pool.submit(_read_file, self._edges_dir, name, self._cache, asked)

    def _tasks(self, chunks_coordinates: List[np.ndarray]) -> List[Future]:
        """The pool's task of each chunk's file, one that came over a lane begun now."""
        chunks = _chunk_files(chunks_coordinates)
        with self._lock:
            for name, chunk in chunks.items():
                if isinstance(self._files[chunk], lanes.Answer):
                    self._files[chunk] = self._task(name, self._files[chunk])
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
        overlap.until(self.ahead(chunks_coordinates))
        tasks = self._tasks(chunks_coordinates)
        overlap.until(tasks)
        held = [task.result() for task in tasks]
        held = [edges for edges in held if edges is not None]
        return concatenate_chunk_edges(held, edge_types, of)


def _read_file(
    edges_dir: str, name: str, cache: Optional[edge_cache.EdgeFileCache], asked
) -> Optional[Dict[str, Edges]]:
    """
    One file's edges by type, None for a missing or empty one: of `cache` when `asked` is
    None, else by `asked`, its read already sent, over a lane or to the store, and put in
    `cache` then. A file `cache` lets go before it is read is asked of the store.
    """
    content = cache.get(edges_dir, name) if asked is None else None
    if content is None:
        content = _content(edges_dir, name, asked)
        if cache is not None and content:
            cache.put(edges_dir, name, content)
    return _parse_file(content) if content else None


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
