"""Tests for pychunkedgraph.graph.meta"""

import json
import pickle
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from kvdbclient.base import OPERATION_COUNT_BITS

from pychunkedgraph.graph import chunkedgraph
from pychunkedgraph.graph import meta as meta_module
from pychunkedgraph.graph.meta import ChunkedGraphMeta, GraphConfig, DataSource
from pychunkedgraph.meshing.mesh_meta import MeshMeta
from pychunkedgraph.meshing.mesh_meta import core as mesh_meta_core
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
    """No bucket is asked for a segmentation's settings."""
    monkeypatch.setattr(meta_module, "read_populate_meta", lambda ws: None)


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
        assert meta.sharded_operation_ids is False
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

    @pytest.mark.parametrize(
        "custom, enabled",
        [
            ({"ocdbt_config": {"enabled": False}}, False),
            ({"seg": {"ocdbt": False}}, False),
            ({}, True),
        ],
    )
    def test_a_stored_flag_beats_the_populate_marker(
        self, monkeypatch, custom, enabled
    ):
        """A table that stores none takes the marker's."""
        marker = {"enabled": True}
        monkeypatch.setattr(meta_module, "read_populate_meta", lambda ws: marker)
        assert _meta(custom_data=custom).ocdbt_seg is enabled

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


def test_the_watershed_s_volume_is_opened_once(monkeypatch):
    opened = MagicMock()
    monkeypatch.setattr("cloudvolume.CloudVolume", opened)
    meta = _meta()
    assert meta.ws_cv is meta.cv is opened.return_value
    opened.assert_called_once_with(_WS, progress=False)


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


# =====================================================================
# repoint_watershed
# =====================================================================
OLD, NEW = "gs://old/seg", "gs://new/seg"


@pytest.fixture
def infos(monkeypatch):
    """Watershed infos by path, served in place of the bucket: ``ts.KvStore.open`` reads
    an info, and ``ts.open`` answers the path it was opened at."""
    by_path = {OLD: {"at": OLD}, NEW: {"at": NEW}}

    def done(value):
        return SimpleNamespace(result=lambda: value)

    def kvstore(path):
        info = SimpleNamespace(value=json.dumps(by_path[path]))
        return done(SimpleNamespace(read=lambda _key: done(info)))

    stub = SimpleNamespace(
        KvStore=SimpleNamespace(open=kvstore), open=lambda spec: done(spec["kvstore"])
    )
    monkeypatch.setattr(meta_module, "ts", stub)
    return by_path


def _at_old(custom_data) -> ChunkedGraphMeta:
    return ChunkedGraphMeta(GraphConfig(ID="g"), DataSource(WATERSHED=OLD), custom_data)


def test_repoint_reads_the_new_watershed(infos):
    meta = _at_old({})
    assert meta.ws_info == {"at": OLD}
    assert meta.repoint_watershed(NEW) is meta
    assert meta.data_source.WATERSHED == NEW
    assert meta.ws_info == {"at": NEW}


def test_repoint_reopens_what_the_old_watershed_fed(infos, monkeypatch):
    """A volume or store opened at the old watershed does not outlive the repoint."""
    monkeypatch.setattr("cloudvolume.CloudVolume", lambda path, progress: path)
    meta = _at_old({})
    assert (meta.ws_cv, meta.ws_ts) == (OLD, OLD)
    meta.repoint_watershed(NEW)
    assert (meta.ws_cv, meta.ws_ts) == (NEW, NEW)


def test_repoint_keeps_meshes_where_they_resolved(infos):
    mm = MeshMeta(_at_old({"mesh": {"dir": "graphene_meshes"}}).repoint_watershed(NEW))
    assert mm.initial_path == f"{OLD}/graphene_meshes/initial"
    assert mm.dynamic_path == f"{OLD}/graphene_meshes/dynamic"


def test_repoint_keeps_the_old_watershed_grid_keys(infos):
    infos[OLD] = {
        "mesh_metadata": {"uniform_draco_grid_size": 7.0, "max_meshed_layer": 9}
    }
    infos[NEW] = {"mesh_metadata": {"max_meshed_layer": 3}}
    meta = _at_old({"mesh": {"dir": "graphene_meshes", "max_meshed_layer": 5}})
    client = MeshMeta(meta.repoint_watershed(NEW)).client_metadata
    assert client["uniform_draco_grid_size"] == 7.0
    assert client["max_meshed_layer"] == 5


def test_a_table_repointed_away_and_back_publishes_its_dynamic_dir_by_name(infos):
    meta = _at_old(
        {"mesh": {"dir": "graphene_meshes", "dynamic_mesh_dir": "dynamic_g"}}
    )
    meta.repoint_watershed(NEW).repoint_watershed(OLD)
    assert MeshMeta(meta).client_metadata["unsharded_mesh_dir"] == "dynamic_g"


def test_a_moved_table_publishes_its_dynamic_dir_url(infos):
    meta = _at_old({"mesh": {"dir": "graphene_meshes"}}).repoint_watershed(NEW)
    published = MeshMeta(meta).client_metadata["unsharded_mesh_dir"]
    assert published == f"{OLD}/graphene_meshes/dynamic"


@pytest.mark.parametrize("custom_data", [{"READ_ONLY": True}, {"mesh": {"mip": 2}}])
def test_repoint_of_a_table_without_meshes_keeps_its_custom_data(infos, custom_data):
    meta = _at_old(dict(custom_data)).repoint_watershed(NEW)
    assert meta.custom_data == custom_data


def test_repoint_reopens_the_segmentation_store_at_the_new_watershed(monkeypatch):
    """OCDBT settings and handles read after a repoint come from the new watershed."""
    populate = {OLD: {"populate_layer": 3}, NEW: {"populate_layer": 5}}
    monkeypatch.setattr(meta_module, "read_populate_meta", populate.get)
    monkeypatch.setattr(meta_module, "fork_exists", lambda ws, graph_id: True)
    monkeypatch.setattr(meta_module, "ensure_fork_synced", lambda ws, graph_id: False)
    monkeypatch.setattr(
        meta_module,
        "get_seg_source_and_destination_ocdbt",
        lambda ws, graph_id, config: ([], [ws], [config.populate_layer]),
    )
    meta = _at_old({"ocdbt_config": {"enabled": True}})
    assert meta.ws_ocdbt_scales == [OLD]
    meta.repoint_watershed(NEW)
    assert meta.ocdbt_config.populate_layer == 5
    assert (meta.ws_ocdbt_scales, meta.ws_ocdbt_resolutions) == ([NEW], [5])


# =====================================================================
# for_copied_graph
# =====================================================================
def test_a_copy_keeps_its_sources_initial_meshes(infos):
    meta = _at_old({"mesh": {"dir": "graphene_meshes"}}).for_copied_graph("c")
    assert meta.graph_config.ID == "c"
    assert MeshMeta(meta).initial_path == f"{OLD}/graphene_meshes/initial"


def test_a_copy_reads_its_sources_dynamic_dir_and_writes_its_own(infos, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 1234.5)
    meta = _at_old({"mesh": {"dir": "graphene_meshes"}}).for_copied_graph("c")
    mm = MeshMeta(meta)
    assert mm.dynamic_path == f"{OLD}/graphene_meshes/dynamic_c"
    assert [(one.path, one.until) for one in mm.inherited] == [
        (f"{OLD}/graphene_meshes/dynamic", 1234)
    ]


def test_a_copy_stores_its_own_dir_absolute(infos):
    meta = _at_old({"mesh": {"dir": "graphene_meshes"}}).for_copied_graph("c")
    own = f"{OLD}/graphene_meshes/dynamic_c"
    assert meta.custom_data["mesh"]["dynamic_mesh_dir"] == own


def test_a_copy_of_a_copy_reads_both_sources_oldest_first(infos):
    root = f"{OLD}/graphene_meshes"
    meta = _at_old({"mesh": {"dir": "graphene_meshes"}})
    mm = MeshMeta(meta.for_copied_graph("c").for_copied_graph("d"))
    assert [one.path for one in mm.inherited] == [
        f"{root}/dynamic",
        f"{root}/dynamic_c",
    ]
    assert mm.dynamic_path == f"{root}/dynamic_d"


@pytest.mark.parametrize("custom_data", [{"other": 1}, {"mesh": {"mip": 2}}])
def test_a_copy_of_a_table_without_meshes_keeps_its_custom_data(infos, custom_data):
    meta = _at_old(dict(custom_data)).for_copied_graph("c")
    assert meta.custom_data == custom_data


@pytest.mark.parametrize("prefix", ["", "old_"])
def test_a_copied_table_saves_its_rewritten_meta_on_first_open(
    infos, gen_graph, monkeypatch, prefix
):
    """Later opens read the meta the first one saved, the time of that open included."""
    copy = gen_graph(n_layers=4)
    source_meta = ChunkedGraphMeta(
        copy.meta.graph_config._replace(ID="source", ID_PREFIX=prefix),
        DataSource(WATERSHED=OLD),
        {"mesh": {"dir": "graphene_meshes"}},
    )
    copy.update_meta(source_meta, overwrite=True)
    monkeypatch.setattr(
        chunkedgraph, "get_client_class", lambda _type: lambda *_, **__: copy.client
    )

    def open_at(second):
        clock = SimpleNamespace(time=lambda: second)
        monkeypatch.setattr(mesh_meta_core, "time", clock)
        return chunkedgraph.ChunkedGraph(graph_id="test").meta

    first, later = open_at(1000), open_at(2000)
    assert later.graph_config.ID == "test"
    assert later.custom_data["mesh"] == first.custom_data["mesh"]


@pytest.mark.timeout(30)
@pytest.mark.parametrize("asks", [False, True], ids=["one row", "many rows"])
def test_a_table_s_operations_are_counted_as_its_settings_say(
    gen_graph, monkeypatch, asks
):
    """By a graph object given the settings, and by one that opens the table by name."""
    graph = gen_graph(n_layers=4)
    custom_data = {"sharded_operation_ids": True} if asks else {}
    meta = ChunkedGraphMeta(
        graph.meta.graph_config, graph.meta.data_source, custom_data
    )
    graph.update_meta(meta, overwrite=True)
    monkeypatch.setattr(
        chunkedgraph, "get_client_class", lambda _type: lambda *_, **__: graph.client
    )
    for named in ({"meta": meta}, {"graph_id": "test"}):
        # The client comes as a table of the other kind would leave it.
        graph.client.sharded_operation_ids = not asks
        ids = chunkedgraph.ChunkedGraph(**named).id_client
        made = [int(ids.create_operation_id()) for _ in range(3)]
        assert {one >> OPERATION_COUNT_BITS > 0 for one in made} == {asks}
        assert asks or made == sorted(made)
