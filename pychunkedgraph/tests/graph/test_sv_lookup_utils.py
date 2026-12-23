"""Tests for pychunkedgraph.graph.sv_lookup.utils"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from pychunkedgraph.graph.sv_lookup import utils as sv_lookup_utils

from ..helpers import SegmentationVolume, parent_of, segmentation_meta


def _ws_ts(arr):
    """A ws_ts handle mock whose ``[slice].read().result()`` returns ``arr``, in one
    chunk of a volume wide enough that no read is clipped."""
    handle = MagicMock()
    sliced = MagicMock()
    sliced.read.return_value.result.return_value = arr
    handle.__getitem__ = MagicMock(return_value=sliced)
    handle.chunk_layout.read_chunk.shape = (1024, 1024, 1024, 1)
    handle.domain.inclusive_min = (-(10**6),) * 3 + (0,)
    handle.domain.exclusive_max = (10**6,) * 3 + (1,)
    return handle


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


class TestGetAtomicIdFromCoord:
    def test_exact_hit(self):
        """When the voxel at (x, y, z) contains an atomic ID whose root matches, return it."""
        meta = MagicMock()
        meta.data_source.CV_MIP = 0
        meta.ws_ts = _ws_ts(np.array([[[42]]]))

        root_id = np.uint64(100)

        def fake_get_root(node_id, time_stamp=None):
            if node_id == 42:
                return root_id
            return root_id

        result = sv_lookup_utils.get_atomic_id_from_coord(
            meta, fake_get_root, 0, 0, 0, np.uint64(42), n_tries=1
        )
        assert result == np.uint64(42)

    def test_returns_none_when_no_match(self):
        """When no candidate atomic ID shares the same root, return None."""
        meta = MagicMock()
        meta.data_source.CV_MIP = 0
        meta.ws_ts = _ws_ts(np.array([[[0]]]))

        root_id = np.uint64(100)

        def fake_get_root(node_id, time_stamp=None):
            return root_id

        result = sv_lookup_utils.get_atomic_id_from_coord(
            meta, fake_get_root, 5, 5, 5, np.uint64(999), n_tries=1
        )
        assert result is None

    def test_mip_scaling(self):
        """Coordinates should be scaled by CV_MIP for x and y but not z."""
        meta = MagicMock()
        meta.data_source.CV_MIP = 2

        call_args = []

        def capture_getitem(self_mock, key):
            call_args.append(key)
            sliced = MagicMock()
            sliced.read.return_value.result.return_value = np.array([[[7]]])
            return sliced

        meta.ws_ts.__getitem__ = capture_getitem

        root_id = np.uint64(200)

        def fake_get_root(node_id, time_stamp=None):
            return root_id

        result = sv_lookup_utils.get_atomic_id_from_coord(
            meta, fake_get_root, 8, 12, 3, np.uint64(7), n_tries=1
        )
        assert result == np.uint64(7)
        assert len(call_args) >= 1

    def test_retry_expands_search(self):
        """With multiple tries, the search area should expand to find a matching ID."""
        meta = MagicMock()
        meta.data_source.CV_MIP = 0

        target_root = np.uint64(500)
        wrong_root = np.uint64(999)
        call_count = [0]

        def expanding_getitem(self_mock, key):
            call_count[0] += 1
            arr = (
                np.array([[[10]]])
                if call_count[0] == 1
                else np.array([[[10, 42]], [[10, 42]]])
            )
            sliced = MagicMock()
            sliced.read.return_value.result.return_value = arr
            return sliced

        meta.ws_ts.__getitem__ = expanding_getitem

        def fake_get_root(node_id, time_stamp=None):
            if node_id == 42:
                return target_root
            return wrong_root

        result = sv_lookup_utils.get_atomic_id_from_coord(
            meta, fake_get_root, 5, 5, 5, np.uint64(42), n_tries=3
        )
        assert result == np.uint64(42)
        assert call_count[0] >= 2


class TestGetAtomicIdsFromCoords:
    def test_layer1_returns_parent_id(self):
        """When parent_id is already layer 1, return parent_id for all coordinates."""
        meta = MagicMock()
        meta.data_source.CV_MIP = 0
        meta.resolution = np.array([1, 1, 1])
        meta.ocdbt_seg = False

        parent_id = np.uint64(42)
        coordinates = np.array([[10, 20, 30], [40, 50, 60]])

        def fake_get_roots(
            node_ids, time_stamp=None, stop_layer=None, fail_to_zero=False
        ):
            return np.array([parent_id] * len(node_ids), dtype=np.uint64)

        result = sv_lookup_utils.get_atomic_ids_from_coords(
            meta,
            coordinates=coordinates,
            parent_id=parent_id,
            parent_id_layer=1,
            parent_ts=None,
            get_roots=fake_get_roots,
        )

        np.testing.assert_array_equal(result, [parent_id, parent_id])

    def test_higher_layer_with_mock_cv(self):
        """Test with a mocked CloudVolume that returns a known segmentation block."""
        meta = MagicMock()
        meta.data_source.CV_MIP = 0
        meta.resolution = np.array([8, 8, 40])
        meta.ocdbt_seg = False

        parent_id = np.uint64(100)
        sv1 = np.uint64(10)
        sv2 = np.uint64(20)

        coordinates = np.array([[5, 5, 5], [6, 5, 5]])
        max_dist_nm = 150
        max_dist_vx = np.ceil(max_dist_nm / np.array([8, 8, 40])).astype(np.int32)

        bbox_min = np.min(coordinates, axis=0) - max_dist_vx
        bbox_max = np.max(coordinates, axis=0) + max_dist_vx + 1
        shape = bbox_max - bbox_min

        seg_block = np.zeros(tuple(shape), dtype=np.uint64)
        rel1 = coordinates[0] - bbox_min
        seg_block[rel1[0], rel1[1], rel1[2]] = sv1
        rel2 = coordinates[1] - bbox_min
        seg_block[rel2[0], rel2[1], rel2[2]] = sv2

        meta.ws_ts_scale.return_value = _ws_ts(seg_block[..., np.newaxis])

        def fake_get_roots(
            node_ids, time_stamp=None, stop_layer=None, fail_to_zero=False
        ):
            result = []
            for nid in node_ids:
                if nid == sv1 or nid == sv2:
                    result.append(parent_id)
                else:
                    result.append(np.uint64(0))
            return np.array(result, dtype=np.uint64)

        result = sv_lookup_utils.get_atomic_ids_from_coords(
            meta,
            coordinates=coordinates,
            parent_id=parent_id,
            parent_id_layer=2,
            parent_ts=None,
            get_roots=fake_get_roots,
        )

        assert result is not None
        assert len(result) == 2
        assert np.uint64(result[0]) == sv1
        assert np.uint64(result[1]) == sv2

    def test_a_point_no_voxel_of_the_parent_is_near_gives_none(self):
        """A block around a point that holds other nodes' supervoxels alone."""
        meta = MagicMock()
        meta.data_source.CV_MIP = 0
        meta.resolution = np.array([8, 8, 40])
        meta.ocdbt_seg = False
        meta.ws_ts_scale.return_value = _ws_ts(np.full((40, 40, 9, 1), 7, np.uint64))
        found = sv_lookup_utils.get_atomic_ids_from_coords(
            meta,
            coordinates=np.array([[19, 19, 4]]),
            parent_id=np.uint64(100),
            parent_id_layer=2,
            parent_ts=None,
            get_roots=lambda ids, **named: np.zeros(len(ids), dtype=np.uint64),
        )
        assert found is None

    def test_a_voxel_of_the_parent_in_a_corner_past_the_distance_gives_none(self):
        """The box round a point reaches the distance along each axis, so its corners lie
        past it."""
        meta = MagicMock()
        meta.data_source.CV_MIP = 0
        meta.resolution = np.array([8, 8, 40])
        meta.ocdbt_seg = False
        seg = np.full((40, 40, 9, 1), 7, np.uint64)
        seg[2, 2, 4] = 8
        meta.ws_ts_scale.return_value = _ws_ts(seg)
        found = sv_lookup_utils.get_atomic_ids_from_coords(
            meta,
            coordinates=np.array([[19, 19, 4]]),
            parent_id=np.uint64(100),
            parent_id_layer=2,
            parent_ts=None,
            get_roots=lambda ids, **named: np.where(np.asarray(ids) == 8, 100, 0),
        )
        assert found is None
