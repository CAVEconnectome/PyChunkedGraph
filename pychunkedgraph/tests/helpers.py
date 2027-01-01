import inspect
import os
import sys
import threading
import warnings
from collections import defaultdict, namedtuple
from contextlib import contextmanager
from datetime import datetime, timedelta, UTC
from functools import partial, reduce, wraps
from types import ModuleType, SimpleNamespace
from typing import Callable, NamedTuple
from unittest.mock import MagicMock

import numpy as np

from ..graph.edges import Edges
from ..graph.edges import EDGE_TYPES
from ..graph.edits.sv_split import edits as sv_edits
from ..graph.edits.sv_split.state import SplitResult
from ..graph import attributes, basetypes, cache, get_valid_timestamp, serializers
from ..graph.segmenthistory import in_time_order
from ..ingest.create.atomic_layer import add_atomic_chunk
from ..ingest.create.parent_layer import add_parent_chunk


def forked(work: Callable[[], int]) -> int:
    """The ID of a forked child that runs `work` and exits with what it answers, or 4 when
    it raises."""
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


def fake_timestamp():
    """A timestamp safely in the past, for edits/lineage tests needing an old parent_ts."""
    return datetime.now(UTC) - timedelta(days=10)


class CloudVolumeBounds(object):
    def __init__(self, bounds=[[0, 0, 0], [0, 0, 0]]):
        self._bounds = np.array(bounds)

    @property
    def bounds(self):
        return self._bounds

    def __repr__(self):
        return self.bounds

    def to_list(self):
        return list(np.array(self.bounds).flatten())


class CloudVolumeMock(object):
    def __init__(self):
        self.resolution = np.array([1, 1, 1], dtype=int)
        self.bounds = CloudVolumeBounds()


class _Ready:
    """A read already done: its result is the array it holds."""

    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def read(self) -> "_Ready":
        return self

    def result(self) -> np.ndarray:
        return self._array


class TensorStoreMock:
    """Stand-in for a tensorstore neuroglancer_precomputed handle.

    ``handle[slices].read().result()`` returns a slice of the backing ``seg``
    array, or a constant ``fill`` block shaped to the slice when ``seg`` is None.
    """

    def __init__(self, seg=None, fill=0, dtype=np.uint64):
        self._seg = seg
        self._fill = fill
        self._dtype = dtype

    def __getitem__(self, key):
        if self._seg is not None:
            return _Ready(self._seg[key])
        shape = tuple(s.stop - s.start for s in key)
        return _Ready(np.full(shape, self._fill, dtype=self._dtype))


def mock_ws_info(resolution=(1, 1, 1), voxel_offset=(0, 0, 0), size=(0, 0, 0)):
    """A single-scale watershed ``info`` dict for ``meta._ws_info_d``."""
    return {
        "scales": [
            {
                "resolution": list(resolution),
                "voxel_offset": list(voxel_offset),
                "size": list(size),
            }
        ]
    }


def create_chunk(cg, vertices=None, edges=None, timestamp=None):
    """
    Helper function to add vertices and edges to the chunkedgraph - no safety checks!
    """
    edges = edges if edges else []
    vertices = vertices if vertices else []
    vertices = np.unique(np.array(vertices, dtype=np.uint64))
    edges = [(np.uint64(v1), np.uint64(v2), np.float32(aff)) for v1, v2, aff in edges]
    isolated_ids = [
        x
        for x in vertices
        if (x not in [edges[i][0] for i in range(len(edges))])
        and (x not in [edges[i][1] for i in range(len(edges))])
    ]

    chunk_edges_active = {}
    for edge_type in EDGE_TYPES:
        chunk_edges_active[edge_type] = Edges([], [])

    for e in edges:
        if cg.get_chunk_id(e[0]) == cg.get_chunk_id(e[1]):
            sv1s = np.array([e[0]], dtype=basetypes.NODE_ID)
            sv2s = np.array([e[1]], dtype=basetypes.NODE_ID)
            affs = np.array([e[2]], dtype=basetypes.EDGE_AFFINITY)
            chunk_edges_active[EDGE_TYPES.in_chunk] += Edges(
                sv1s, sv2s, affinities=affs
            )

    chunk_id = None
    if len(chunk_edges_active[EDGE_TYPES.in_chunk]):
        chunk_id = cg.get_chunk_id(chunk_edges_active[EDGE_TYPES.in_chunk].node_ids1[0])
    elif len(vertices):
        chunk_id = cg.get_chunk_id(vertices[0])

    for e in edges:
        if not cg.get_chunk_id(e[0]) == cg.get_chunk_id(e[1]):
            # Ensure proper order
            if chunk_id is not None:
                if not chunk_id == cg.get_chunk_id(e[0]):
                    e = [e[1], e[0], e[2]]
            sv1s = np.array([e[0]], dtype=basetypes.NODE_ID)
            sv2s = np.array([e[1]], dtype=basetypes.NODE_ID)
            affs = np.array([e[2]], dtype=basetypes.EDGE_AFFINITY)
            if np.isinf(e[2]):
                chunk_edges_active[EDGE_TYPES.cross_chunk] += Edges(
                    sv1s, sv2s, affinities=affs
                )
            else:
                chunk_edges_active[EDGE_TYPES.between_chunk] += Edges(
                    sv1s, sv2s, affinities=affs
                )

    all_edges = reduce(lambda x, y: x + y, chunk_edges_active.values())
    cg.mock_edges += all_edges

    isolated_ids = np.array(isolated_ids, dtype=np.uint64)
    add_atomic_chunk(
        cg,
        cg.get_chunk_coordinates(chunk_id),
        chunk_edges_active,
        isolated=isolated_ids,
        time_stamp=timestamp,
    )


def to_label(cg, l, x, y, z, segment_id):
    return cg.get_node_id(np.uint64(segment_id), layer=l, x=x, y=y, z=z)


def get_layer_chunk_bounds(
    n_layers: int, atomic_chunk_bounds: np.ndarray = np.array([])
) -> dict:
    if atomic_chunk_bounds.size == 0:
        limit = 2 ** (n_layers - 2)
        atomic_chunk_bounds = np.array([limit, limit, limit])
    layer_bounds_d = {}
    for layer in range(2, n_layers):
        layer_bounds = atomic_chunk_bounds / (2 ** (layer - 2))
        layer_bounds_d[layer] = np.ceil(layer_bounds).astype(int)
    return layer_bounds_d


SV = namedtuple("SV", ["x", "y", "z", "seg"], defaults=(0, 0, 0, 0))
BuiltGraph = namedtuple("BuiltGraph", ["cg", "sv"])


def label(cg, sv, layer=1):
    """Node id for supervoxel coordinate ``sv`` at ``layer`` (layer 1 = the supervoxel)."""
    return to_label(cg, layer, sv.x, sv.y, sv.z, sv.seg)


class _Column(NamedTuple):
    """A column whose cells are written as the bytes storage gave for them."""

    family_id: str
    key: bytes

    @staticmethod
    def serialize(value: bytes) -> bytes:
        return value


class _Built(NamedTuple):
    """A graph as `build_graph` first built it: what was patched then, what its edge files
    would hold, what the build put in its settings, and each row it wrote, the cells of one
    time together."""

    patched: list[tuple[str, str, object]]
    edges: Edges
    settings: dict
    rows: list[tuple[bytes, datetime, dict]]


#: What this process has built, by backend, all that was asked of `build_graph` and what a
#: test had patched of the code that builds.
_BUILT: dict[tuple, _Built] = {}
#: How the names of the modules a build runs begin; `test_helpers.py` holds it to a build.
BUILD_CODE = (
    "kvdbclient",
    "pychunkedgraph.graph.cache",
    "pychunkedgraph.graph.chunk",
    "pychunkedgraph.graph.edges.",
    "pychunkedgraph.graph.meta",
    "pychunkedgraph.graph.new_ids",
    "pychunkedgraph.graph.ocdbt.meta",
    "pychunkedgraph.graph.utils",
    "pychunkedgraph.ingest",
)


#: By each of those modules and of their classes, its names as when first seen.
_FIRST: dict[str, dict[str, object]] = {}
#: The names Python itself adds to a class or a module as it is used.
_BY_ITSELF = {"__slotnames__", "__warningregistry__"}


def _patched() -> list[tuple[str, str, object]]:
    """
    The names of those modules and of their classes that stand for another object than
    when first seen, as while a test patches them: where each is, its name, the object. A
    name that is new is one, as where a class only inherits what is patched, but for a
    module imported since; and so is one that is gone.
    """
    modules = [
        (name, sys.modules[name])
        for name in sorted(sys.modules)
        if name.startswith(BUILD_CODE)
    ]
    classes = [
        (f"{where}.{name}", one)
        for where, module in modules
        for name, one in vars(module).items()
        if isinstance(one, type) and one.__module__ == where
    ]
    found = []
    for where, owner in (*modules, *classes):
        names = {n: one for n, one in vars(owner).items() if n not in _BY_ITSELF}
        first = _FIRST.setdefault(where, names)
        for name in first.keys() | names.keys():
            one = names.get(name)
            imported = name not in first and isinstance(one, ModuleType)
            if first.get(name) is not one and not imported:
                found.append((where, name, one))
    return sorted(found, key=lambda one: one[:2])


_patched()


def _written(cg, before) -> list[tuple[bytes, datetime, dict]]:
    """The rows of `cg`'s table but those of `before`, as `mutate_row` takes them."""
    rows = []
    for key, row in cg.client.read_all_rows().rows.items():
        if key in before:
            continue
        by_time = defaultdict(dict)
        for family, columns in row.cells.items():
            for qualifier, cells in columns.items():
                for cell in cells:
                    at = cell.timestamp
                    if isinstance(at, int):  # Microseconds, as Bigtable's client says.
                        at = datetime.fromtimestamp(0, UTC) + timedelta(microseconds=at)
                    by_time[at][_Column(family, qualifier)] = cell.value
        rows += [(key, at, cells) for at, cells in by_time.items()]
    return rows


def build_graph(
    gen_graph,
    n_layers,
    supervoxels,
    edges=(),
    *,
    timestamp=None,
    atomic_chunk_bounds=None,
):
    """Build a test graph from named supervoxels and edges; parents derived, at one ts.

    supervoxels maps a name to its (x, y, z, seg) atomic coordinate; edges are
    (name, name, affinity). Returns BuiltGraph(cg, sv); sv maps each name to its node id.
    The volume ends at the last chunk with a supervoxel, unless atomic_chunk_bounds says
    otherwise: the build reads every chunk along a parent's faces, empty ones too.
    A graph asked again of the same code is not built again: its table gets the rows the
    build wrote.
    """
    bounds = atomic_chunk_bounds
    if bounds is None:
        bounds = np.max([coord[:3] for coord in supervoxels.values()], axis=0) + 1
    cg = gen_graph(n_layers=n_layers, atomic_chunk_bounds=bounds)
    sv = {name: to_label(cg, 1, *coord) for name, coord in supervoxels.items()}
    config, patched = repr(cg.meta.graph_config._replace(ID=None)), _patched()
    asked = (type(cg.client), config, n_layers, tuple(bounds), timestamp)
    asked += (repr(list(supervoxels.items())), repr(list(edges)))
    asked += tuple((where, name, id(one)) for where, name, one in patched)
    if asked in _BUILT:
        built = _BUILT[asked]
        cg.mock_edges += built.edges
        cg.meta.custom_data.update(built.settings)
        cg.update_meta(cg.meta, overwrite=True)
        cg.client.write(
            [cg.client.mutate_row(key, cells, at) for key, at, cells in built.rows]
        )
        return BuiltGraph(cg, sv)
    before = set(cg.client.read_all_rows().rows)
    ts = fake_timestamp() if timestamp is None else timestamp
    chunk = {name: tuple(coord[:3]) for name, coord in supervoxels.items()}
    members = {}
    for name in supervoxels:
        members.setdefault(chunk[name], []).append(sv[name])
    for coord, labels in members.items():
        chunk_edges = [
            (sv[a], sv[b], aff) for a, b, aff in edges if coord in (chunk[a], chunk[b])
        ]
        create_chunk(cg, vertices=labels, edges=chunk_edges, timestamp=ts)
    fanout = cg.meta.graph_config.FANOUT
    for layer in range(3, n_layers + 1):
        pcoords = {tuple(np.array(c) // fanout ** (layer - 2)) for c in members}
        for pcoord in sorted(pcoords):
            add_parent_chunk(cg, layer, list(pcoord), time_stamp=ts, n_processes=1)
    edges_, settings = Edges([], []) + cg.mock_edges, dict(cg.meta.custom_data)
    # Kept with the graph, no object patched in can leave its ID to another.
    _BUILT[asked] = _Built(patched, edges_, settings, _written(cg, before))
    return BuiltGraph(cg, sv)


def _stored(cg) -> dict[tuple, list]:
    """Every stored cell, by row, family and column. Of counters and locks, whose family
    keeps one version, the newest alone: the store drops the others when it likes."""
    one_kept = attributes.Concurrency.Counter.family_id
    return {
        (key, family, column): cells[:1] if family == one_kept else cells
        for key, row in cg.client.read_all_rows().rows.items()
        for family, columns in row.cells.items()
        for column, cells in columns.items()
    }


@contextmanager
def assert_graph_unchanged(cg):
    """Assert the (rejected) edit run inside the block leaves every stored row untouched."""
    before = _stored(cg)
    yield
    assert _stored(cg) == before


class RowKeyLockRegistry:
    """Thread-safe in-memory stand-in for kvdbclient's row-key lock API.

    Matches `cg.client`'s `lock_by_row_key*` and `unlock_by_row_key*`,
    the indefinite-column variants included, so row-key-based lock
    primitives (DownsampleBlockLock, L2ChunkLock, IndefiniteL2ChunkLock,
    …) can be exercised without a bigtable emulator.

    Two separate maps, one per column. The "with_indefinite" temporal
    acquire refuses if either map holds the row, mirroring the filter
    union that `lock_by_row_key_with_indefinite` uses on bigtable.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._held = {}
        self._held_indefinite = {}

    def lock_by_row_key(self, row_key, operation_id):
        with self._lock:
            if row_key in self._held:
                return False
            self._held[row_key] = operation_id
            return True

    def lock_by_row_key_with_indefinite(self, row_key, operation_id):
        with self._lock:
            if row_key in self._held or row_key in self._held_indefinite:
                return False
            self._held[row_key] = operation_id
            return True

    def lock_by_row_key_indefinitely(self, row_key, operation_id):
        with self._lock:
            if row_key in self._held_indefinite:
                return False
            self._held_indefinite[row_key] = operation_id
            return True

    def unlock_by_row_key(self, row_key, operation_id):
        with self._lock:
            if self._held.get(row_key) == operation_id:
                del self._held[row_key]
                return True
            return False

    def unlock_indefinitely_locked_by_row_key(self, row_key, operation_id):
        with self._lock:
            if self._held_indefinite.get(row_key) == operation_id:
                del self._held_indefinite[row_key]
                return True
            return False


def make_cg_with_row_key_lock_registry(registry: RowKeyLockRegistry):
    """Attach a `RowKeyLockRegistry` to a `MagicMock` cg.client."""
    cg = MagicMock()
    cg.client.lock_by_row_key = registry.lock_by_row_key
    cg.client.lock_by_row_key_with_indefinite = registry.lock_by_row_key_with_indefinite
    cg.client.lock_by_row_key_indefinitely = registry.lock_by_row_key_indefinitely
    cg.client.unlock_by_row_key = registry.unlock_by_row_key
    cg.client.unlock_indefinitely_locked_by_row_key = (
        registry.unlock_indefinitely_locked_by_row_key
    )
    return cg


class Cell(NamedTuple):
    """A storage cell's stand-in: its value and its time stamp."""

    value: object
    timestamp: object = None


def store_graph(watershed, mesh_dir):
    """A stand-in graph whose diagnostics store sits beside `mesh_dir`, or under
    `watershed` when `mesh_dir` is None."""
    custom = {} if mesh_dir is None else {"mesh": {"dir": mesh_dir}}
    return SimpleNamespace(
        graph_id="g1",
        meta=SimpleNamespace(
            custom_data=custom, data_source=SimpleNamespace(WATERSHED=watershed)
        ),
    )


class NoMetaGraph:
    """A graph whose meta cannot be read, so its diagnostics store cannot be found."""

    graph_id = "g1"

    @property
    def meta(self):
        raise RuntimeError("no meta")


def edges(*rows) -> np.ndarray:
    """An N x 2 array of node pairs, one pair a row."""
    return np.array(rows, dtype=basetypes.NODE_ID).reshape(-1, 2)


def above(cg, supervoxel: int) -> int:
    """The parent of a supervoxel's level 2 node."""
    return cg.get_parent(cg.get_parent(supervoxel))


def partners(cg, node: int, layer: int) -> list[int]:
    """`node`'s cx partners at `layer`, empty when its cross edges hold no such layer."""
    cells = cg.get_cross_chunk_edges([node])[node]
    return cells.get(layer, edges())[:, 1].tolist()


def write_cell(cg, node: int, column, value, time_stamp=None) -> None:
    """Store `value` in `node`'s `column` at `time_stamp`, the current time when None, as
    a table holds damage: no edit wrote it."""
    row = cg.client.mutate_row(
        serializers.serialize_uint64(node),
        {column: value},
        time_stamp=get_valid_timestamp(time_stamp),
    )
    cg.client.write([row])


def as_upgraded(cg, supervoxels) -> None:
    """Leave the level 2 nodes over `supervoxels` their cross edges from the end of the
    ingest on alone, as the upgrade of a version 2 graph does: after the nodes were made.
    """
    end = cg.get_earliest_timestamp()
    for node in np.unique(cg.get_parents(supervoxels)):
        (made,) = cg.get_node_timestamps([node], return_numpy=False)
        assert made < end
        for layer, held in cg.get_cross_chunk_edges([node])[node].items():
            column = attributes.Connectivity.CrossChunkEdge[layer]
            write_cell(cg, node, column, edges(), made)
            write_cell(cg, node, column, held, end)


def leaves_of(cg, node: int) -> tuple[int, ...]:
    """The supervoxels under a node, in order."""
    leaves = cg.get_subgraph([np.uint64(node)], leaves_only=True)
    return tuple(np.sort(leaves).tolist())


#: A node told by its layer and the supervoxels under it.
Shape = tuple[int, tuple[int, ...]]


def tree_shapes(
    cg, ids: np.ndarray
) -> dict[Shape, tuple[list[Shape], dict[int, list[tuple[Shape, Shape]]]]]:
    """The trees over the supervoxels `ids`, each node told by its shape: its children,
    and its cross edges by layer. IDs aside, two graphs of one segmentation in which the
    same was done hold the same."""
    shape = {int(one): (1, (int(one),)) for one in ids}

    def shape_of(node) -> Shape:
        node = int(node)
        if node not in shape:
            layer = int(cg.get_chunk_layer(np.uint64(node)))
            shape[node] = layer, leaves_of(cg, node)
        return shape[node]

    found, level = {}, np.unique(cg.get_roots(ids))
    while level.size:
        cells = cg.get_cross_chunk_edges(level)
        for node, children in cg.get_children(level).items():
            by_layer = {
                int(layer): sorted((shape_of(one), shape_of(far)) for one, far in rows)
                for layer, rows in cells[node].items()
                if len(rows)
            }
            found[shape_of(node)] = sorted(map(shape_of, children)), by_layer
        level = np.unique(cg.get_children(level, flatten=True))
        level = level[cg.get_chunk_layers(level) > 1]
    return found


def written_cells(cg) -> cache.Rows:
    """Every cell the edit open on `cg` writes, by node and time stamp, then by column:
    `written_rows`, and `written_parents` by child."""
    cells = {key: dict(row) for key, row in cache.written_rows(cg).items()}
    for one in cache.written_parents(cg):
        for child in one.children.tolist():
            row = cells.setdefault((child, one.time_stamp), {})
            row[attributes.Hierarchy.Parent] = one.parent
    return cells


def last_operation(cg) -> np.uint64:
    """The operation made last, as the times in the log tell."""
    return in_time_order(cg.client.read_log_entries())[-1]


def spy(monkeypatch, owner, name, record) -> None:
    """Replace `owner.name` so each call is handed to `record` first, with the same
    arguments, then runs as before."""
    original = getattr(owner, name)

    def spied(*args, **kwargs):
        record(*args, **kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, spied)


def split_no_supervoxel(monkeypatch) -> None:
    """Have the split of a supervoxel that a cut asks for change nothing."""

    def unsplit(_cg, *, source_ids, sink_ids, **_):
        return SplitResult([], source_ids, sink_ids, [], [])

    monkeypatch.setattr(sv_edits, "plan_sv_splits", lambda *_, **__: ([], []))
    monkeypatch.setattr(sv_edits, "split_supervoxels", unsplit)


def while_written(monkeypatch, client, act, landed=(), some=None) -> None:
    """
    Run `act` once, while the next edit writes: between its two writes or, given nodes
    `landed`, in the second, once the rows of these alone are in storage. With `some`,
    which parts the rows of the first in two, it runs once the ones have landed.
    """
    kind, done = type(client), []
    keys = {serializers.serialize_uint64(np.uint64(node)) for node in landed}
    write = kind.write

    def landing(self, rows, slow_retry=True, **named):
        # The first of the two alone is not sent again after a while.
        first = not slow_retry
        send = partial(write, self, slow_retry=slow_retry, **named)
        due = "acted" not in done
        due &= "first" in done and not first if keys else first
        if first:
            done.append("first")
        if not due:
            send(rows)
            return
        done.append("acted")
        rows = self._each_row(rows)
        now = [row for row in rows if not keys or row.row_key in keys]
        left = [row for row in rows if keys and row.row_key not in keys]
        if some is not None:
            now, left = some(rows)
        send(now)
        act()
        if left:
            send(left)

    monkeypatch.setattr(kind, "write", landing)


class StorageReads:
    """The node ids storage is asked for, under the phase the test sets, seen at the
    client class's `read_nodes` and `read_node`: past any read cache over the client."""

    def __init__(self, monkeypatch, client) -> None:
        #: The phase the reads asked from now on belong to.
        self.phase = None
        self.asked: dict[object, set[int]] = defaultdict(set)
        owner = type(client)
        for name, rows in (("read_nodes", "node_ids"), ("read_node", "node_id")):
            monkeypatch.setattr(owner, name, self._counted(getattr(owner, name), rows))

    def _counted(self, read: Callable, rows: str) -> Callable:
        """`read` noting the ids each call asks for; its signature stays, as a read cache
        binds a call's arguments by it."""
        signature = inspect.signature(read)

        @wraps(read)
        def counted(*args, **kwargs):
            asked = signature.bind(*args, **kwargs).arguments.get(rows)
            if asked is not None:
                ids = np.atleast_1d(np.asarray(asked, dtype=basetypes.NODE_ID))
                self.asked[self.phase].update(ids.tolist())
            return read(*args, **kwargs)

        return counted


class SegmentationVolume:
    """A segmentation store over an in-memory volume, in chunks of `chunk`, as the
    readers see a tensorstore: sliced by box, channel last, each box read recorded."""

    def __init__(self, seg: np.ndarray, chunk) -> None:
        self.seg = seg
        self.chunk_layout = SimpleNamespace(
            read_chunk=SimpleNamespace(shape=(*chunk, 1))
        )
        self.domain = SimpleNamespace(
            inclusive_min=(0, 0, 0, 0), exclusive_max=(*seg.shape, 1)
        )
        self.boxes: list[tuple[tuple[int, int], ...]] = []

    def __getitem__(self, key) -> _Ready:
        self.boxes.append(tuple((part.start, part.stop) for part in key))
        return _Ready(self.seg[key][..., np.newaxis])

    def set_voxel(self, x: int, y: int, z: int, sv_id) -> None:
        self.seg[x, y, z] = np.uint64(sv_id)


def segmentation_meta(volume: SegmentationVolume, resolution=(1, 1, 1)):
    """A graph's meta reading `volume` as its watershed."""
    return SimpleNamespace(
        ocdbt_seg=False,
        ws_ts_scale=lambda mip=0: volume,
        resolution=np.array(resolution),
    )


def parent_of(parent: np.uint64, members) -> Callable:
    """A `get_roots` giving `parent` for each of `members` and 0 for any other id."""

    def get_roots(node_ids, time_stamp=None, stop_layer=None, fail_to_zero=False):
        return np.array(
            [parent if int(n) in members else 0 for n in node_ids], dtype=np.uint64
        )

    return get_roots
