"""Low-level segmentation reads and parent-constrained nearest-SV search.

See ``README.md`` for the overall contract. These primitives are
segmentation-agnostic: they go through ``get_local_segmentation`` which
dispatches to OCDBT or CloudVolume transparently.
"""

from typing import Optional
from typing import Sequence
from typing import Callable
from datetime import datetime

import numpy as np
from kvdbclient.id_arrays import isin, unique
import fastremap

from ..meta import ChunkedGraphMeta
from ..utils import SegmentationBlock, segmentation_blocks


def lookup_svs_from_seg(meta: ChunkedGraphMeta, coordinates) -> np.ndarray:
    """Read SV IDs at the given voxel coordinates.

    One read per group of coords sharing a chunk, the reads issued together, so no read
    spans the chunks between far coords; returns the literal SV at each coord (0 for
    background).
    """
    coordinates = np.asarray(coordinates, dtype=int)
    svs = np.zeros(len(coordinates), dtype=np.uint64)
    for read in segmentation_blocks(meta, coordinates):
        local = coordinates[read.points] - read.start
        svs[read.points] = read.block[local[:, 0], local[:, 1], local[:, 2], 0]
    return svs


def search_reach(meta: ChunkedGraphMeta, max_dist_nm: float) -> np.ndarray:
    """The voxels a search of `max_dist_nm` reaches along each axis."""
    return np.ceil(max_dist_nm / np.asarray(meta.resolution)).astype(np.int32)


def get_atomic_id_from_coord(
    meta: ChunkedGraphMeta,
    get_root: Callable,
    x: int,
    y: int,
    z: int,
    parent_id: np.uint64,
    n_tries: int = 5,
    time_stamp: Optional[datetime] = None,
) -> np.uint64:
    """Determines atomic id given a coordinate."""
    x = int(x / 2**meta.data_source.CV_MIP)
    y = int(y / 2**meta.data_source.CV_MIP)
    z = int(z)
    xyz = np.array([x, y, z])

    checked = []
    atomic_id = None
    root_id = get_root(parent_id, time_stamp=time_stamp)

    for i_try in range(n_tries):
        r = (i_try - 1) ** 2
        lo = np.maximum(xyz - r, 0)
        hi = xyz + r + 1
        atomic_id_block = (
            meta.ws_ts[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]].read().result()
        )
        atomic_ids, atomic_id_count = unique(atomic_id_block, return_counts=True)

        sorted_atomic_ids = atomic_ids[np.argsort(atomic_id_count)]
        sorted_atomic_ids = sorted_atomic_ids[~isin(sorted_atomic_ids, checked)]

        for candidate_atomic_id in sorted_atomic_ids:
            if candidate_atomic_id != 0:
                ass_root_id = get_root(candidate_atomic_id, time_stamp=time_stamp)
                if ass_root_id == root_id:
                    atomic_id = candidate_atomic_id
                    break
                else:
                    checked.append(candidate_atomic_id)
        if atomic_id is not None:
            break
    return atomic_id


def get_atomic_ids_from_coords(
    meta: ChunkedGraphMeta,
    coordinates: Sequence[Sequence[int]],
    parent_id: np.uint64,
    parent_id_layer: int,
    parent_ts: datetime,
    get_roots: Callable,
    max_dist_nm: int = 150,
    blocks: Optional[Sequence[SegmentationBlock]] = None,
) -> Sequence[np.uint64]:
    """Parent-constrained nearest-SV search over multiple coords.

    Reads the seg around the coords by groups of nearby coords, masks the voxels of each
    coord's own box to their roots via ``get_roots``, then picks for each coord the
    nm-closest voxel whose root matches ``parent_id``, from its group's block, which
    holds every voxel within ``max_dist_nm`` of it. Returns ``None`` if any coord has no
    such voxel within ``max_dist_nm``. ``blocks``, read by ``segmentation_blocks`` at a
    radius at least ``max_dist_nm``, stand in for the read.

    :param coordinates: n x 3 np.ndarray of locations in voxel space
    :param parent_id: parent id common to all coordinates at any layer
    :param max_dist_nm: max distance explored
    """
    if parent_id_layer == 1:
        return np.array([parent_id] * len(coordinates), dtype=np.uint64)

    coordinates = np.asarray(coordinates)
    resolution = np.array(meta.resolution)
    coordinates_nm = coordinates * resolution
    max_dist_vx = search_reach(meta, max_dist_nm)
    if blocks is None:
        blocks = segmentation_blocks(meta, coordinates, max_dist_vx)
    elif any(np.any(read.reach < max_dist_vx) for read in blocks):
        raise ValueError(
            f"blocks read at a reach under the search's {max_dist_vx.tolist()} voxels"
        )
    # Each coord's own box, the voxels within `max_dist_nm` of it.
    lower = np.floor((coordinates_nm - max_dist_nm) / resolution).astype(np.int64)
    upper = np.ceil((coordinates_nm + max_dist_nm) / resolution).astype(np.int64)
    local_sv_ids = []
    for read in blocks:
        for point in read.points:
            lb = np.maximum(lower[point] - read.start, 0)
            ub = upper[point] - read.start
            seg = read.block[lb[0] : ub[0], lb[1] : ub[1], lb[2] : ub[2], 0]
            local_sv_ids.append(fastremap.unique(seg))
    local_sv_ids = unique(np.concatenate(local_sv_ids).astype(np.uint64))
    local_parent_ids = get_roots(
        local_sv_ids,
        time_stamp=parent_ts,
        stop_layer=parent_id_layer,
        fail_to_zero=True,
    )
    parents = dict(zip(local_sv_ids, local_parent_ids))

    matched_sv_ids = np.zeros(len(coordinates), dtype=np.uint64)
    for read in blocks:
        seg = read.block[..., 0]
        parent_seg = fastremap.remap(seg, parents, preserve_missing_labels=True)
        parent_id_locs_vx = np.array(np.where(parent_seg == parent_id)).T
        if len(parent_id_locs_vx) == 0:
            return None
        parent_id_locs_nm = (parent_id_locs_vx + read.start) * resolution
        dist_mat = np.sqrt(
            np.sum(
                (parent_id_locs_nm[:, None] - coordinates_nm[read.points]) ** 2, axis=-1
            )
        )
        match_ids = np.argmin(dist_mat, axis=0)
        if np.any(dist_mat[match_ids, np.arange(len(read.points))] > max_dist_nm):
            return None
        for point, loc in zip(read.points, parent_id_locs_vx[match_ids]):
            matched_sv_ids[point] = seg[tuple(loc)]
    return list(matched_sv_ids)
