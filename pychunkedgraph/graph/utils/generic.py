"""
generic helper functions
TODO categorize properly

A public helper here is named in `__all__`, and callers import it from `graph.utils`,
never from `.generic`.
"""

from __future__ import annotations

import bisect
from typing import Dict
from typing import Iterable
from typing import NamedTuple
from typing import Optional
from typing import Union
from typing import Sequence
from typing import Tuple
from collections import defaultdict
from itertools import islice

import fastremap
import numpy as np

from ..chunks import utils as chunk_utils
from ..exceptions import PreconditionError

try:
    from itertools import batched
except ImportError:  # pragma: no cover, Python < 3.12

    def batched(iterable, n):
        it = iter(iterable)
        while batch := tuple(islice(it, n)):
            yield batch


__all__ = [
    "assert_same_root",
    "chunked",
    "compute_bitmasks",
    "compute_indices_pandas",
    "filter_failed_node_ids",
    "find_sorted",
    "get_bounding_box",
    "get_local_segmentation",
    "segmentation_blocks",
    "SegmentationBlock",
    "get_parents_at_timestamp",
    "log_n",
    "mask_nodes_by_bounding_box",
    "newest",
    "parents_by_time",
    "unique",
]

#: The size from which `unique` hands its ids to fastremap: below it numpy's is faster.
UNIQUE_FASTREMAP_FROM = 512


def assert_same_root(
    sv_ids: np.ndarray, roots: np.ndarray, *, source: str
) -> np.ndarray:
    """Raise PreconditionError if `roots` spans more than one root.

    Required root = the most common root. Offenders are the supervoxels
    whose root differs from it. `source` tags the call site so the same
    error wording fired from different places is greppable.
    """
    root_ids, root_counts = np.unique(roots, return_counts=True)
    if len(root_ids) > 1:
        required_root = int(root_ids[np.argmax(root_counts)])
        offenders_by_root: dict = {}
        for sv, r in zip(sv_ids.tolist(), roots.tolist()):
            if int(r) != required_root:
                offenders_by_root.setdefault(int(r), []).append(int(sv))
        raise PreconditionError(
            f"[{source}] Supervoxels must belong to the same object "
            f"(required root {required_root}). "
            f"offenders by root: {offenders_by_root}"
        )
    return root_ids


def compute_indices_pandas(data) -> pd.Series:
    """Computes indices of all unique entries
    Make sure to remap your array to a dense range starting at zero
    https://stackoverflow.com/questions/33281957/faster-alternative-to-numpy-where
    :param data: np.ndarray
    :return: pandas dataframe
    """
    import pandas as pd

    d = data.ravel()
    f = lambda x: np.unravel_index(x.index, data.shape)
    return pd.Series(d).groupby(d).apply(f)


def log_n(arr, n):
    """Computes log to base n
    :param arr: array or float
    :param n: int
        base
    :return: return log_n(arr)
    """
    if n == 2:
        return np.log2(arr)
    elif n == 10:
        return np.log10(arr)
    else:
        return np.log(arr) / np.log(n)


def compute_bitmasks(n_layers: int, s_bits_atomic_layer: int = 8) -> Dict[int, int]:
    """Computes the bitmasks for each layer. A bitmasks encodes how many bits
    are used to store the chunk id in each dimension. The smallest number of
    bits needed to encode this information is chosen. The layer id is always
    encoded with 8 bits as this information is required a priori.
    Currently, encoding of layer 1 is fixed to 8 bits.
    :param n_layers: int
    :param fan_out: int
    :param s_bits_atomic_layer: int
    :return: dict
        layer -> bits for layer id
    """
    bitmask_dict = {}
    for i_layer in range(n_layers, 1, -1):
        layer_exp = n_layers - i_layer
        n_bits_for_layers = max(1, layer_exp)
        if i_layer == 2:
            if s_bits_atomic_layer < n_bits_for_layers:
                err = f"{s_bits_atomic_layer} bits is not enough for encoding."
                raise ValueError(err)
            n_bits_for_layers = np.max([s_bits_atomic_layer, n_bits_for_layers])

        n_bits_for_layers = int(n_bits_for_layers)
        bitmask_dict[i_layer] = n_bits_for_layers
    bitmask_dict[1] = bitmask_dict[2]
    return bitmask_dict


def get_bounding_box(
    source_coords: Sequence[Sequence[int]],
    sink_coords: Sequence[Sequence[int]],
    bb_offset: Tuple[int, int, int] = (120, 120, 12),
):
    if source_coords is None or sink_coords is None:
        return
    bb_offset = np.array(list(bb_offset))
    source_coords = np.array(source_coords)
    sink_coords = np.array(sink_coords)

    coords = np.concatenate([source_coords, sink_coords])
    bounding_box = [np.min(coords, axis=0), np.max(coords, axis=0)]
    bounding_box[0] -= bb_offset
    bounding_box[1] += bb_offset
    return bounding_box


def filter_failed_node_ids(row_ids, segment_ids, max_children_ids):
    """filters node ids that were created by failed/in-complete jobs"""
    sorting = np.argsort(segment_ids)[::-1]
    row_ids = row_ids[sorting]
    max_child_ids = np.array(max_children_ids)[sorting]

    counter = defaultdict(int)
    max_child_ids_occ_so_far = np.zeros(len(max_child_ids), dtype=int)
    for i_row in range(len(max_child_ids)):
        max_child_ids_occ_so_far[i_row] = counter[max_child_ids[i_row]]
        counter[max_child_ids[i_row]] += 1
    return row_ids[max_child_ids_occ_so_far == 0]


def mask_nodes_by_bounding_box(
    meta,
    nodes: Union[Iterable[np.uint64], np.uint64],
    bounding_box: Optional[Sequence[Sequence[int]]] = None,
) -> Iterable[bool]:
    if bounding_box is None:
        return np.ones(len(nodes), bool)
    else:
        chunk_coordinates = chunk_utils.get_chunk_coordinates_each(meta, nodes)
        layers = chunk_utils.get_chunk_layers(meta, nodes)
        adapt_layers = layers - 2
        adapt_layers[adapt_layers < 0] = 0
        fanout = meta.graph_config.FANOUT
        bounding_box_layer = bounding_box[None] / (fanout**adapt_layers)[:, None, None]
        bound_check = np.array(
            [
                np.all(chunk_coordinates < bounding_box_layer[:, 1], axis=1),
                np.all(chunk_coordinates + 1 > bounding_box_layer[:, 0], axis=1),
            ]
        ).T

        return np.all(bound_check, axis=1)


def find_sorted(sorted_ids: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """The index of each of `ids` in `sorted_ids`, sorted with no id twice; -1 for none."""
    if sorted_ids.size == 0:
        return np.full(len(ids), -1, dtype=np.int64)
    at = np.searchsorted(sorted_ids, ids)
    at[at == sorted_ids.size] = 0
    return np.where(sorted_ids[at] == ids, at, -1)


def unique(
    ids,
    return_index: bool = False,
    return_inverse: bool = False,
    return_counts: bool = False,
):
    """
    `numpy.unique` of `ids` over the flattened array, its answers and their dtypes: by
    fastremap's from `UNIQUE_FASTREMAP_FROM` integer ids up, where it is the faster, by
    numpy's below. A call with `axis` keeps `numpy.unique`.
    """
    ids = np.asarray(ids)
    flags = {
        "return_index": return_index,
        "return_inverse": return_inverse,
        "return_counts": return_counts,
    }
    if ids.size < UNIQUE_FASTREMAP_FROM or ids.dtype.kind not in "iu":
        return np.unique(ids, **flags)
    answer = fastremap.unique(ids, **flags)
    if not isinstance(answer, tuple):
        return answer
    # fastremap gives its indices and counts unsigned; numpy gives them as `intp`.
    return (answer[0], *(part.astype(np.intp, copy=False) for part in answer[1:]))


def newest(cells: list[object] | None, default):
    """The value of the first of `cells`, the newest; `default` for no cell."""
    return cells[0].value if cells else default


def parents_by_time(cg, nodes) -> dict[int, dict]:
    """
    Each parent each of `nodes` has had, as storage holds them: a `{time stamp: parent}`
    map a node, newest first, the map `get_parents_at_timestamp` takes.
    """
    parents = cg.get_parents(nodes, current=False)
    return {
        node: {ts: parent for parent, ts in history}
        for node, history in zip(nodes, parents)
    }


def get_parents_at_timestamp(nodes, parents_ts_map, time_stamp, unique: bool = False):
    """
    Search for the first parent with ts <= `time_stamp`.
    `parents_ts_map[node]` is a map of ts:parent with sorted timestamps (desc).
    """
    skipped_nodes = []
    parents = set() if unique else []
    for node in nodes:
        try:
            ts_parent_map = parents_ts_map[node]
            ts_list = list(ts_parent_map.keys())
            asc_ts_list = ts_list[::-1]
            idx = bisect.bisect_right(asc_ts_list, time_stamp)
            ts = asc_ts_list[idx - 1]
            parent = ts_parent_map[ts]
            parents.add(parent) if unique else parents.append(parent)
        except KeyError:
            skipped_nodes.append(node)
    return list(parents), skipped_nodes


def _segmentation_store(meta, mip: int = 0):
    """The segmentation store at `mip`: OCDBT when the graph has it, else the watershed."""
    if meta.ocdbt_seg:
        # mip > 0 reads from a coarser scale; saves bandwidth and is what
        # meshing wants when it operates at a non-base MIP.
        return meta.ws_ocdbt if mip == 0 else meta.ws_ocdbt_scales[mip]
    return meta.ws_ts_scale(mip)


def get_local_segmentation(meta, bbox_start, bbox_end, mip: int = 0) -> np.ndarray:
    """Read a segmentation region from OCDBT (or the watershed via tensorstore).

    `bbox_start` and `bbox_end` must already be in the requested MIP level's
    coordinate space — this function does not rescale them. Meshing computes
    chunk bounds at the target MIP and passes them through directly; SV split
    and coordinate lookup always use base resolution (mip=0).
    """
    xL, yL, zL = bbox_start
    xH, yH, zH = bbox_end
    return _segmentation_store(meta, mip)[xL:xH, yL:yH, zL:zH].read().result()


class SegmentationBlock(NamedTuple):
    """One read of `segmentation_blocks`: the indices of the points it serves, the block
    read from `start`, channel last, and the reach in voxels each point was widened by.
    """

    points: np.ndarray
    start: np.ndarray
    block: np.ndarray
    reach: np.ndarray


def segmentation_blocks(
    meta, coordinates, radius_vx=0, mip: int = 0
) -> list[SegmentationBlock]:
    """The segmentation around each of `coordinates`, widened by `radius_vx` voxels.

    Points whose widened boxes share a chunk of the store, directly or through a chain of
    such points, form a group read once, as the box around their boxes clipped to the
    volume, so far apart groups never read the chunks between them; every read is
    issued before any is awaited.
    """
    coordinates = np.asarray(coordinates, dtype=np.int64).reshape(-1, 3)
    store = _segmentation_store(meta, mip)
    chunk = np.asarray(store.chunk_layout.read_chunk.shape[:3], dtype=np.int64)
    low = np.asarray(store.domain.inclusive_min[:3], dtype=np.int64)
    high = np.asarray(store.domain.exclusive_max[:3], dtype=np.int64)
    reach = np.broadcast_to(np.asarray(radius_vx, dtype=np.int64), (3,))
    starts = np.maximum(coordinates - reach, low)
    ends = np.minimum(coordinates + reach + 1, high)
    reads = []
    for points in _touching(starts // chunk, (ends - 1) // chunk):
        start, end = starts[points].min(axis=0), ends[points].max(axis=0)
        box = store[start[0] : end[0], start[1] : end[1], start[2] : end[2]]
        reads.append((points, start, box.read()))
    return [
        SegmentationBlock(points, start, np.asarray(pending.result()), reach)
        for points, start, pending in reads
    ]


def _touching(first: np.ndarray, last: np.ndarray) -> list[np.ndarray]:
    """Indices of boxes, each the chunk range `first` to `last`, grouped so boxes sharing
    a chunk, directly or through others, are one group."""
    group = list(range(len(first)))

    def top(i: int) -> int:
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for i in range(len(first)):
        for j in range(i + 1, len(first)):
            if np.all(first[i] <= last[j]) and np.all(first[j] <= last[i]):
                group[top(i)] = top(j)
    tops = np.array([top(i) for i in range(len(first))], dtype=np.int64)
    return [np.flatnonzero(tops == each) for each in np.unique(tops)]


def chunked(l: Sequence, n: int):
    """Yield successive n-sized chunks from l."""
    if n < 1:
        n = len(l)
    yield from batched(l, n)
