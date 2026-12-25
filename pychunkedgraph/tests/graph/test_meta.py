"""Tests for pychunkedgraph.graph.meta"""

import json
import pickle
from unittest.mock import MagicMock, call

import numpy as np
import pytest

from pychunkedgraph.graph import meta as meta_module
from pychunkedgraph.graph.meta import ChunkedGraphMeta, GraphConfig, DataSource
from pychunkedgraph.tests.helpers import mock_ws_info

_WS = "gs://bucket/ws"


def _meta(version=4, custom_data=None, size=(256, 256, 256)) -> ChunkedGraphMeta:
    """The meta of a graph over a watershed of `size` voxels, in chunks of 64."""
    config = GraphConfig(ID="g", CHUNK_SIZE=[64, 64, 64], FANOUT=2, SPATIAL_BITS=10)
    source = DataSource(WATERSHED=_WS, DATA_VERSION=version, CV_MIP=1)
    meta = ChunkedGraphMeta(config, source, custom_data)
    meta._ws_info_d = mock_ws_info(size=size, resolution=(8, 8, 40))
    return meta


@pytest.fixture(autouse=True)
def _alone(monkeypatch):
    """No bucket is asked for a segmentation's settings, and no Redis for what it kept."""

    def gone():
        raise ConnectionError("no Redis")

    monkeypatch.setattr(meta_module, "read_populate_meta", lambda ws: None)
    monkeypatch.setattr(meta_module, "get_redis_connection", gone)


class TestLayersAndChunks:
    def test_all_are_worked_out_from_the_volume_once(self):
        """Four chunks along an axis take two layers of parents over level 2."""
        meta = _meta(size=(256, 128, 70))
        assert meta.layer_count == 4
        bounds = {layer: at.tolist() for layer, at in meta.layer_chunk_bounds.items()}
        assert bounds == {2: [4, 2, 2], 3: [2, 1, 1]}
        assert meta.layer_chunk_counts == [16, 2, 1]
        assert meta.bitmasks == {1: 10, 2: 10, 3: 1, 4: 1}
        meta._ws_info_d = None
        for one in ("layer_count", "layer_chunk_bounds", "bitmasks"):
            assert getattr(meta, one) is getattr(meta, one)

    def test_they_can_be_set(self):
        """A layer count with its bitmasks; bounds of None are worked out again."""
        meta = _meta()
        meta.layer_count = 6
        assert meta.layer_count == 6 and set(meta.bitmasks) == set(range(1, 7))
        assert list(meta.cross_edge_layers) == [2, 3, 4, 5]
        meta.layer_chunk_bounds = bounds = {2: np.array([10, 10, 10])}
        assert meta.layer_chunk_bounds is bounds
        meta.layer_chunk_bounds = None
        assert meta.layer_chunk_bounds[2].tolist() == [4, 4, 4]

    def test_the_volume(self):
        meta = _meta()
        assert meta.resolution.tolist() == [8, 8, 40]
        assert meta.voxel_counts.tolist() == [256, 256, 256]
        assert not meta.is_out_of_bounds(np.array([0, 0, 0]))
        assert meta.is_out_of_bounds(np.array([-1, 0, 0]))


@pytest.mark.parametrize(
    "version, affinities, dtype",
    [
        (2, ["aff"], np.float32),
        (3, ["aff_x", "aff_y", "aff_z"], np.float64),
        (4, ["aff_x", "aff_y", "aff_z"], np.float32),
    ],
)
def test_the_edge_dtype_of_each_data_version(version, affinities, dtype):
    held = _meta(version).edge_dtype
    areas = [name.replace("aff", "area") for name in affinities]
    pairs = zip(affinities, areas)
    assert [name for name, _ in held] == ["sv1", "sv2", *(n for p in pairs for n in p)]
    assert {of for name, of in held if name.startswith("aff")} == {dtype}


@pytest.mark.parametrize("version", [None, 1, 999])
def test_a_data_version_nobody_knows_raises(version):
    with pytest.raises(Exception):
        _meta(version).edge_dtype


class TestCustomData:
    def test_what_is_not_set_has_a_default(self):
        meta = _meta()
        assert meta.READ_ONLY is False and meta.ocdbt_seg is False
        assert meta.split_bounding_offset == (240, 240, 24)
        with pytest.raises(AssertionError, match="ocdbt"):
            meta.ws_ocdbt

    def test_what_is_set_is_read(self):
        offset = (100, 100, 10)
        custom = {"READ_ONLY": True, "split_bounding_offset": offset}
        meta = _meta(custom_data=custom)
        assert meta.READ_ONLY is True and meta.split_bounding_offset == offset

    def test_a_graph_of_no_segmentation_has_the_settings_its_meta_holds(self):
        """Those its segmentation would add are the defaults."""
        custom = {"seg": {"ocdbt": True, "sv_split_threshold": 3}}
        meta = ChunkedGraphMeta(GraphConfig(ID="g"), DataSource(), custom)
        assert meta.ocdbt_seg is True and meta.sv_split_threshold == 3

    def test_a_graph_given_none_has_its_own(self):
        _meta().custom_data["split_bounding_offset"] = (1, 1, 1)
        assert _meta().custom_data == {}


def test_a_meta_is_pickled_with_all_it_was_given():
    meta = _meta(custom_data={"mesh": {"dir": "gs://bucket/mesh"}})
    copied = pickle.loads(pickle.dumps(meta))
    for one in ("graph_config", "data_source", "custom_data"):
        assert getattr(copied, one) == getattr(meta, one)
    assert meta.__getnewargs__() == (meta.graph_config, meta.data_source)


class TestDatasetInfo:
    @pytest.fixture
    def meta(self) -> ChunkedGraphMeta:
        return _meta(custom_data={"mesh": {"dir": "graphene_meshes"}})

    def test_it_is_the_watershed_s_with_the_graph_s_own(self, meta):
        info = meta.dataset_info
        assert info["scales"] == meta._ws_info["scales"] and info["data_dir"] == _WS
        assert info["chunks_start_at_voxel_offset"] is True
        assert info["mesh"] == "graphene_meshes"
        assert info["graph"] == {
            **info["graph"],
            "chunk_size": [64, 64, 64],
            "n_bits_for_layer_id": 8,
            "cv_mip": 1,
            "n_layers": 4,
        }
        assert "spatial_bit_masks" in info["graph"]
        meta._custom_data = {}
        assert "mesh" not in meta.dataset_info

    def test_the_text_of_a_meta_holds_each_part(self, meta):
        parts = "GRAPH_CONFIG DATA_SOURCE CUSTOM_DATA BITMASKS VOXEL_BOUNDS"
        parts += " VOXEL_COUNTS LAYER_CHUNK_BOUNDS LAYER_CHUNK_COUNTS DATASET_INFO"
        assert all(part in str(meta) for part in parts.split())


class TestTheWatershedsVolume:
    """`ws_cv`: opened once, its info kept in Redis where that answers."""

    @pytest.fixture
    def opened(self, monkeypatch) -> MagicMock:
        """CloudVolume, whose every volume has this info."""
        volume = MagicMock()
        volume.return_value.info = {"scales": []}
        monkeypatch.setattr("cloudvolume.CloudVolume", volume)
        return volume

    @pytest.mark.parametrize("redis", ["holds it", "holds none", "is gone"])
    def test_its_info_is_read_from_the_bucket_unless_redis_holds_it(
        self, monkeypatch, opened, redis
    ):
        connection, info = MagicMock(), {"scales": []}
        connection.get.return_value = json.dumps(info) if redis == "holds it" else None
        if redis != "is gone":
            answer = lambda: connection
            monkeypatch.setattr(meta_module, "get_redis_connection", answer)
        meta = _meta()
        assert meta.ws_cv is meta.cv is opened.return_value
        with_info = call(_WS, info=info, progress=False)
        read = [] if redis == "holds it" else [call(_WS, progress=False)]
        assert opened.call_args_list == [*read, with_info]
        kept = [call(f"ws_cv_info_cached:{_WS}", json.dumps(info))]
        assert connection.set.call_args_list == (kept if redis == "holds none" else [])


def test_the_ocdbt_scales_are_opened_once(monkeypatch):
    scales, resolutions = [MagicMock(), MagicMock()], [[4, 4, 40], [8, 8, 40]]
    opened = MagicMock(return_value=([MagicMock()], scales, resolutions))
    monkeypatch.setattr(meta_module, "get_seg_source_and_destination_ocdbt", opened)
    monkeypatch.setattr(meta_module, "ensure_fork_synced", lambda *_: None)
    monkeypatch.setattr(meta_module, "fork_exists", lambda *_: True)
    meta = _meta(custom_data={"seg": {"ocdbt": True}})
    assert meta.ocdbt_seg is True
    assert meta.ws_ocdbt is scales[0] and meta.ws_ocdbt_scales == scales
    assert meta.ws_ocdbt_resolutions == resolutions
    opened.assert_called_once()
    assert opened.call_args.args[:2] == (_WS, "g")
