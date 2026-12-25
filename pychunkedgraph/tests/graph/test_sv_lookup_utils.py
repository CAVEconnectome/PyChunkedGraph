"""Tests for pychunkedgraph.graph.sv_lookup.utils"""

from types import SimpleNamespace

import numpy as np
import pytest

from pychunkedgraph.graph.sv_lookup import utils as sv_lookup_utils

from ..helpers import SegmentationVolume, parent_of, segmentation_meta


class TestReadsAroundPoints:
    def test_points_read_by_their_chunk_answer_as_one_spanning_read(self):
        """i.1, i.2: a lookup answering other than the spanning read, reading a chunk no
        point lies in, or reading the points of one chunk twice."""
        seg = np.random.default_rng(0).integers(1, 1000, (16, 16, 16), dtype=np.uint64)
        volume = SegmentationVolume(seg, chunk=(4, 4, 4))
        points = np.array([[0, 0, 0], [3, 2, 1], [9, 9, 9], [13, 2, 14]])
        svs = sv_lookup_utils.lookup_svs_from_seg(segmentation_meta(volume), points)
        np.testing.assert_array_equal(
            svs, seg[points[:, 0], points[:, 1], points[:, 2]]
        )
        assert len(volume.boxes) == 3
        for box in volume.boxes:
            assert [lo // 4 for lo, _ in box] == [(hi - 1) // 4 for _, hi in box]

    def test_far_points_search_their_own_blocks(self):
        """i.3: a search answering other than each point's nearest voxel of the parent,
        or reading the chunks between far points."""
        seg = np.zeros((40, 8, 8), dtype=np.uint64)
        seg[2, 2, 2], seg[37, 5, 5], seg[20, 4, 4] = 5, 6, 5
        volume = SegmentationVolume(seg, chunk=(8, 8, 8))
        parent = np.uint64(100)
        got = sv_lookup_utils.get_atomic_ids_from_coords(
            segmentation_meta(volume),
            np.array([[1, 2, 2], [36, 5, 5]]),
            parent,
            2,
            None,
            parent_of(parent, {5, 6}),
            max_dist_nm=2,
        )
        assert [int(sv) for sv in got] == [5, 6]
        assert len(volume.boxes) == 2
        assert all(not (lo < 24 and hi > 16) for (lo, hi), _, _ in volume.boxes)

    @pytest.mark.parametrize(
        "points, reads",
        [
            ([[7, 1, 1], [8, 1, 1]], 1),
            ([[1, 1, 1], [5, 1, 1], [9, 1, 1]], 1),
            ([[1, 1, 1], [13, 1, 1]], 2),
        ],
        ids=["adjacent chunks", "a chain of three", "far apart"],
    )
    def test_points_whose_widened_boxes_share_a_chunk_read_together(
        self, points, reads
    ):
        """i.2: points whose boxes at a radius share a chunk, directly or through a chain,
        reading apart, or far points reading together."""
        volume = SegmentationVolume(np.zeros((16, 4, 4), dtype=np.uint64), (4, 4, 4))
        from pychunkedgraph.graph.utils import segmentation_blocks

        groups = segmentation_blocks(segmentation_meta(volume), points, radius_vx=2)
        assert len(groups) == len(volume.boxes) == reads
        assert sorted(i for read in groups for i in read.points) == list(
            range(len(points))
        )

    def test_a_search_handed_blocks_of_a_smaller_reach_raises(self):
        """i.6: a search answering from blocks read at a reach under its radius."""
        from pychunkedgraph.graph.utils import segmentation_blocks

        volume = SegmentationVolume(np.zeros((8, 8, 8), dtype=np.uint64), (8, 8, 8))
        meta, point = segmentation_meta(volume), np.array([[4, 4, 4]])
        parent = np.uint64(100)
        blocks = segmentation_blocks(meta, point, radius_vx=1)
        with pytest.raises(ValueError, match="reach"):
            sv_lookup_utils.get_atomic_ids_from_coords(
                meta, point, parent, 2, None, parent_of(parent, set()), 4, blocks=blocks
            )

    def test_the_split_profiler_counts_each_read_once_whichever_module_reads(self):
        """i.7: the split profiler failing on the lookup's reads, missing them, or
        counting a read twice."""
        from pychunkedgraph.graph.edits.sv_split import profile
        from pychunkedgraph.graph.utils import get_local_segmentation

        seg = np.ones((16, 16, 16), dtype=np.uint64)
        volume = SegmentationVolume(seg, chunk=(4, 4, 4))
        cg = SimpleNamespace(
            client=SimpleNamespace(
                read_nodes=lambda *args, **kwargs: {},
                read_log_entries=lambda *args, **kwargs: {},
            )
        )
        meta = segmentation_meta(volume)
        with profile.count_io(cg) as counters:
            sv_lookup_utils.lookup_svs_from_seg(meta, np.array([[0, 0, 0], [9, 9, 9]]))
            get_local_segmentation(meta, (0, 0, 0), (2, 2, 2))
        assert counters["ocdbt_reads"] == len(volume.boxes) == 3
        assert counters["ocdbt_bytes"] == (1 + 1 + 8) * 8

    def test_a_point_by_the_volume_s_edge_reads_no_voxel_outside_it(self):
        """i.5: a search reading past the volume's edge."""
        seg = np.zeros((8, 8, 8), dtype=np.uint64)
        seg[0, 1, 1] = 5
        volume = SegmentationVolume(seg, chunk=(8, 8, 8))
        parent = np.uint64(100)
        got = sv_lookup_utils.get_atomic_ids_from_coords(
            segmentation_meta(volume),
            np.array([[1, 1, 1]]),
            parent,
            2,
            None,
            parent_of(parent, {5}),
            max_dist_nm=3,
        )
        assert [int(sv) for sv in got] == [5]
        assert all(0 <= lo and hi <= 8 for box in volume.boxes for lo, hi in box)


@pytest.mark.parametrize(
    "mip, point, tries, found",
    [
        (0, (4, 4, 4), 1, 42),
        (2, (16, 16, 4), 1, 42),
        (0, (7, 4, 4), 1, None),
        (0, (7, 4, 4), 4, 42),
    ],
    ids=["on it", "in finer x and y", "out of the first reach", "in a later one"],
)
def test_a_supervoxel_of_the_object_is_looked_for_ever_farther(
    mip, point, tries, found
):
    """Past those of other objects, of which one is met first."""
    seg = np.zeros((12, 12, 12), dtype=np.uint64)
    seg[4, 4, 3:5], seg[5, 4, 4] = 42, 10
    meta = SimpleNamespace(
        ws_ts=SegmentationVolume(seg, chunk=(12, 12, 12)),
        data_source=SimpleNamespace(CV_MIP=mip),
    )
    get_root = lambda node, time_stamp: 100 if node in (42, 100) else 7
    got = sv_lookup_utils.get_atomic_id_from_coord(meta, get_root, *point, 100, tries)
    assert got == found


def test_a_supervoxel_is_its_own_at_any_point():
    """No voxel is read for it."""
    points = np.array([[10, 20, 30], [40, 50, 60]])
    got = sv_lookup_utils.get_atomic_ids_from_coords(None, points, 42, 1, None, None)
    assert got.tolist() == [42, 42]


@pytest.mark.parametrize(
    "voxels, points, found",
    [
        ({(22, 22, 5): 10, (23, 22, 5): 20}, [[22, 22, 5], [23, 22, 5]], [10, 20]),
        ({(24, 22, 5): 10, (22, 22, 6): 20}, [[22, 22, 5]], [10]),
        ({}, [[22, 22, 5]], None),
        ({(5, 5, 5): 10}, [[22, 22, 5]], None),
    ],
    ids=["on them", "nearest in nm", "none near", "in a corner past the distance"],
)
def test_each_point_gets_the_nearest_supervoxel_of_the_object(voxels, points, found):
    """Of the box round a point, which reaches 150 nm along each axis, no voxel farther."""
    seg = np.full((48, 48, 12), 7, dtype=np.uint64)
    for at, sv in voxels.items():
        seg[at] = sv
    meta = segmentation_meta(SegmentationVolume(seg, seg.shape), (8, 8, 40))
    get_roots = parent_of(np.uint64(100), {10, 20})
    got = sv_lookup_utils.get_atomic_ids_from_coords(
        meta, np.array(points), np.uint64(100), 2, None, get_roots
    )
    assert (got and [int(sv) for sv in got]) == found
