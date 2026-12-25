"""Tests for pychunkedgraph.ingest.utils"""

from itertools import product
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from pytest import approx

from pychunkedgraph.ingest.utils import (
    bootstrap,
    chunk_id_str,
    get_chunks_not_done,
    job_type_guard,
    move_up,
    postprocess_edge_data,
    randomize_grid_points,
)


class TestBootstrap:
    def test_from_config(self):
        from google.auth import credentials

        config = {
            "data_source": {
                "EDGES": "gs://test/edges",
                "COMPONENTS": "gs://test/components",
                "WATERSHED": "gs://test/ws",
            },
            "graph_config": {
                "CHUNK_SIZE": [64, 64, 64],
                "FANOUT": 2,
                "SPATIAL_BITS": 10,
            },
            "backend_client": {
                "TYPE": "bigtable",
                "CONFIG": {
                    "ADMIN": True,
                    "READ_ONLY": False,
                    "PROJECT": "test-project",
                    "INSTANCE": "test-instance",
                    "CREDENTIALS": credentials.AnonymousCredentials(),
                },
            },
            "ingest_config": {},
        }
        meta, ingest_config, client_info, ocdbt_config_dict = bootstrap(
            "test_graph", config=config
        )
        assert meta.graph_config.ID == "test_graph"
        assert meta.graph_config.FANOUT == 2
        assert ingest_config.USE_RAW_EDGES is False
        assert isinstance(ocdbt_config_dict, dict)


def _manager(version: int):
    """An ingest manager's stand-in, of a dataset of `version`."""
    source = SimpleNamespace(DATA_VERSION=version)
    meta = SimpleNamespace(data_source=source, resolution=np.array([4, 4, 40]))
    return SimpleNamespace(cg_meta=meta)


class TestPostprocessEdgeData:
    def test_version_2_is_left_as_it_is(self):
        edges = {"test": {"sv1": [1], "sv2": [2], "aff": [0.5], "area": [10]}}
        assert postprocess_edge_data(_manager(2), edges) is edges

    @pytest.mark.parametrize("version", [3, 4])
    def test_the_axes_of_later_ones_are_summed_by_resolution(self, version):
        """A file with nothing in it stays so."""
        axes = {
            **dict(aff_x=0.1, aff_y=0.2, aff_z=0.3, area_x=10, area_y=20, area_z=30),
            **dict(sv1=1, sv2=2),
        }
        held = {name: np.array([value]) for name, value in axes.items()}
        edges = {"whole": held, "none": None, "empty": {}}
        found = postprocess_edge_data(_manager(version), edges)
        whole = {name: value.tolist() for name, value in found.pop("whole").items()}
        area = [10 * 4 + 20 * 4 + 30 * 40]
        assert whole == {"sv1": [1], "sv2": [2], "area": area, "aff": [approx(13.2)]}
        assert found == {"none": {}, "empty": {}}

    def test_a_version_nobody_knows_raises(self):
        with pytest.raises(ValueError, match="Unknown data_version"):
            postprocess_edge_data(_manager(5), {"test": {"sv1": [1], "sv2": [2]}})


def test_random_grid_points_are_each_point_once():
    points = [tuple(map(int, point)) for point in randomize_grid_points(3, 2, 2)]
    assert sorted(points) == list(product(range(3), range(2), range(2)))


@pytest.mark.parametrize("coords", [[1, 2, 3], (1, 2, 3), np.array([1, 2, 3])])
def test_a_chunk_s_name_is_its_layer_and_its_coordinates(coords):
    assert chunk_id_str(3, coords) == "3_1_2_3"


@pytest.mark.parametrize("lines, code", [((), "\033[1A"), ((3,), "\033[3A")])
def test_moving_up_writes_the_escape_code(capsys, lines, code):
    move_up(*lines)
    assert capsys.readouterr().out == code


class TestGetChunksNotDone:
    """The chunks, or the splits of each, that Redis does not hold as done."""

    _COORDS = [[0, 0, 0], [1, 0, 0]]
    _SPLITS = [([0, 0, 0], 0), ([0, 0, 0], 1), ([1, 0, 0], 0), ([1, 0, 0], 1)]

    @pytest.mark.parametrize(
        "splits, every, names",
        [
            (0, _COORDS, ["0_0_0", "1_0_0"]),
            (2, _SPLITS, ["0_0_0_0", "0_0_0_1", "1_0_0_0", "1_0_0_1"]),
        ],
    )
    def test_those_left(self, splits, every, names):
        """All of them where Redis does not answer."""
        imanager = MagicMock()
        asked = imanager.redis.smismember
        ask = lambda: get_chunks_not_done(imanager, 3, self._COORDS, splits=splits)
        for done in ([1] * len(every), [1, 0] * (len(every) // 2)):
            asked.return_value = done
            assert ask() == [one for one, held in zip(every, done) if not held]
        asked.assert_called_with("3c", names)
        asked.side_effect = Exception("Redis down")
        assert ask() == every


@pytest.mark.parametrize(
    "current, runs", [(b"ingest", True), (None, True), (b"upgrade", False)]
)
def test_a_command_runs_unless_a_job_of_another_type_does(monkeypatch, current, runs):
    redis = MagicMock()
    redis.get.return_value = current
    monkeypatch.setattr(
        "pychunkedgraph.ingest.utils.get_redis_connection", lambda: redis
    )
    command = job_type_guard("ingest")(lambda: "ran")
    if runs:
        assert command() == "ran"
    else:
        with pytest.raises(SystemExit) as stopped:
            command()
        assert stopped.value.code == 1
