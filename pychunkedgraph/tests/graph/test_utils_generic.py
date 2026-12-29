"""Tests for pychunkedgraph.graph.utils.generic"""

import datetime
import inspect
from types import SimpleNamespace

import numpy as np
import pytest

from pychunkedgraph.graph import utils
from pychunkedgraph.graph.utils import (
    chunked,
    compute_indices_pandas,
    log_n,
    compute_bitmasks,
    get_bounding_box,
    get_local_segmentation,
    filter_failed_node_ids,
    mask_nodes_by_bounding_box,
    get_parents_at_timestamp,
    newest,
)
from pychunkedgraph.graph.utils import generic
from pychunkedgraph.tests.helpers import SegmentationVolume


class TestReadThroughUtils:
    def test_every_public_helper_is_read_through_utils(self):
        """A helper `generic` defines and leaves out of `__all__` fails here."""
        own = {
            name
            for name, obj in vars(generic).items()
            if not name.startswith("_")
            and (inspect.isfunction(obj) or inspect.isclass(obj))
            and obj.__module__ == generic.__name__
        }
        assert own <= set(generic.__all__)
        for name in generic.__all__:
            assert getattr(utils, name) is getattr(generic, name)


class TestNewest:
    def test_empty(self):
        assert newest(None, 7) == 7
        assert newest([], 7) == 7

    def test_newest_first(self):
        cells = [
            SimpleNamespace(value=3, timestamp=datetime.datetime(2023, 6, 1)),
            SimpleNamespace(value=1, timestamp=datetime.datetime(2023, 1, 1)),
        ]
        assert newest(cells, 0) == 3


class TestLogN:
    def test_base2(self):
        assert log_n(8, 2) == pytest.approx(3.0)

    def test_base10(self):
        assert log_n(1000, 10) == pytest.approx(3.0)

    def test_other_base(self):
        assert log_n(27, 3) == pytest.approx(3.0)

    def test_array_input(self):
        result = log_n(np.array([4, 8, 16]), 2)
        np.testing.assert_array_almost_equal(result, [2.0, 3.0, 4.0])


class TestComputeBitmasks:
    def test_basic(self):
        bm = compute_bitmasks(4)
        assert 1 in bm
        assert 2 in bm
        assert 3 in bm
        assert 4 in bm

    def test_layer_1_equals_layer_2(self):
        bm = compute_bitmasks(5)
        assert bm[1] == bm[2]

    def test_insufficient_bits_raises(self):
        with pytest.raises(ValueError, match="not enough"):
            compute_bitmasks(4, s_bits_atomic_layer=0)


class TestGetBoundingBox:
    def test_normal(self):
        source = np.array([[10, 20, 30]])
        sink = np.array([[50, 60, 70]])
        bbox = get_bounding_box(source, sink, bb_offset=(5, 5, 5))
        np.testing.assert_array_equal(bbox[0], [5, 15, 25])
        np.testing.assert_array_equal(bbox[1], [55, 65, 75])

    def test_none_coords(self):
        assert get_bounding_box(None, [[1, 2, 3]]) is None
        assert get_bounding_box([[1, 2, 3]], None) is None


class TestFilterFailedNodeIds:
    def test_basic(self):
        row_ids = np.array([10, 20, 30, 40], dtype=np.uint64)
        segment_ids = np.array([4, 3, 2, 1], dtype=np.uint64)
        max_children_ids = np.array([100, 100, 200, 200])
        result = filter_failed_node_ids(row_ids, segment_ids, max_children_ids)
        # Only the first occurrence of each max_children_id (by descending segment_id) survives
        assert len(result) == 2


class TestMaskNodesByBoundingBox:
    def test_none_bbox(self):
        nodes = np.array([1, 2, 3], dtype=np.uint64)
        result = mask_nodes_by_bounding_box(None, nodes, bounding_box=None)
        assert np.all(result)

    @pytest.mark.parametrize("seed", range(4))
    def test_a_node_is_in_the_box_when_its_chunk_meets_it(self, gen_graph, seed):
        """Nodes of every layer at once, each against its own chunk's corners."""
        cg, rng = gen_graph(n_layers=6), np.random.default_rng(seed)
        layers = rng.integers(2, 7, size=80).tolist()
        cells = [rng.integers(0, 2 ** (6 - layer), 3).tolist() for layer in layers]
        nodes = [
            cg.get_node_id(np.uint64(at + 1), layer=layer, x=x, y=y, z=z)
            for at, (layer, (x, y, z)) in enumerate(zip(layers, cells))
        ]
        low = rng.integers(0, 14, 3)
        box = np.array([low, low + rng.integers(1, 4, 3)])
        expected = [
            all(
                cell * 2 ** (layer - 2) < box[1][at]
                and (cell + 1) * 2 ** (layer - 2) > box[0][at]
                for at, cell in enumerate(corner)
            )
            for layer, corner in zip(layers, cells)
        ]
        found = mask_nodes_by_bounding_box(
            cg.meta, np.array(nodes, dtype=np.uint64), box
        )
        assert found.tolist() == expected and 0 < sum(expected) < 80
        assert (
            mask_nodes_by_bounding_box(cg.meta, np.array([], dtype=np.uint64), box).size
            == 0
        )


class TestGetParentsAtTimestamp:
    def test_normal_lookup(self):
        ts1 = datetime.datetime(2023, 1, 1)
        ts2 = datetime.datetime(2023, 6, 1)
        ts_map = {
            10: {ts2: 100, ts1: 50},
        }
        parents, skipped = get_parents_at_timestamp([10], ts_map, ts2)
        assert 100 in parents
        assert len(skipped) == 0

    def test_missing_key(self):
        parents, skipped = get_parents_at_timestamp([99], {}, datetime.datetime.now())
        assert len(parents) == 0
        assert 99 in skipped

    def test_unique(self):
        ts = datetime.datetime(2023, 6, 1)
        ts_map = {
            10: {ts: 100},
            20: {ts: 100},
        }
        parents, _ = get_parents_at_timestamp([10, 20], ts_map, ts, unique=True)
        assert len(parents) == 1


@pytest.mark.parametrize("ocdbt", [True, False])
def test_a_box_is_read_from_the_store_the_graph_s_segmentation_is_in(ocdbt):
    volume = SegmentationVolume(
        np.arange(64, dtype=np.uint64).reshape(4, 4, 4), [4] * 3
    )
    other = SegmentationVolume(np.zeros((4, 4, 4), dtype=np.uint64), [4] * 3)
    stores = (volume, other) if ocdbt else (other, volume)
    meta = SimpleNamespace(
        ocdbt_seg=ocdbt,
        ws_ocdbt=stores[0],
        ws_ocdbt_scales=[stores[0]],
        ws_ts_scale=lambda mip: stores[1],
    )
    read = get_local_segmentation(meta, [1, 0, 2], [3, 4, 4])
    assert np.array_equal(read[..., 0], volume.seg[1:3, 0:4, 2:4])
    assert volume.boxes == [((1, 3), (0, 4), (2, 4))] and not other.boxes


class TestComputeIndicesPandas:
    def test_basic(self):
        data = np.array([1, 2, 1, 2, 3])
        result = compute_indices_pandas(data)
        assert 1 in result.index
        assert 2 in result.index
        assert 3 in result.index


def test_chunked_with_no_size_gives_the_whole():
    assert list(chunked([1, 2, 3], 0)) == [(1, 2, 3)]
    assert list(chunked([1, 2, 3], 2)) == [(1, 2), (3,)]
