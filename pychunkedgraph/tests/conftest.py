import os
from contextlib import ExitStack
from datetime import timedelta
from functools import partial

import numpy as np
import pytest
from kvdbclient import overlap

from kvdbclient_testing import BackendHarness
from kvdbclient_testing import backends as _backend_harnesses

from ..graph.chunkedgraph import ChunkedGraph
from ..graph.edges import Edges
from ..ingest.utils import bootstrap
from .helpers import (
    CloudVolumeMock,
    TensorStoreMock,
    get_layer_chunk_bounds,
    mock_ws_info,
)

# Skip the old monolithic test file if it still exists (e.g., during branch transitions)
collect_ignore = ["test_uncategorized.py"]

#: Names the backends a run tests: `all`, or backend names joined by commas.
BACKENDS_ENV = "PCG_TEST_BACKENDS"
#: The one backend a run tests when the variable is unset: production's.
DEFAULT_BACKEND = "bigtable"


def selected_harnesses(
    harnesses: dict[str, BackendHarness], wanted: str | None
) -> dict[str, BackendHarness]:
    """The harnesses a run tests, by name, for the selection `wanted`: none or empty is
    the default backend, `all` every one. A name no backend has is a usage error."""
    wanted = wanted or DEFAULT_BACKEND
    if wanted == "all":
        return dict(harnesses)
    names = [name.strip() for name in wanted.split(",")]
    unknown = sorted(set(names) - set(harnesses))
    if unknown:
        raise pytest.UsageError(
            f"{BACKENDS_ENV} names no backend {unknown}; known: {sorted(harnesses)}"
        )
    return {name: harnesses[name] for name in names}


def running_instance(name: str, instances: dict[str, object]) -> object:
    """The local instance of the selected backend `name`. A selected backend with none
    fails its test, never skips it, so a green run always ran what it selected."""
    if name not in instances:
        pytest.fail(
            f"backend {name!r} is selected and has no local instance here;"
            f" {BACKENDS_ENV} can name another"
        )
    return instances[name]


# Backends are discovered from KVDbClient; a new one there is tested with no change here,
# by every run that sets `PCG_TEST_BACKENDS=all`.
_HARNESSES = selected_harnesses(
    {h.name: h for h in _backend_harnesses()}, os.environ.get(BACKENDS_ENV)
)


def pytest_report_header() -> str:
    """Name the backends under test at the top of every run's output."""
    return f"backends under test: {', '.join(_HARNESSES)} ({BACKENDS_ENV})"


@pytest.fixture(scope="session", autouse=True)
def _edge_file_cache(tmp_path_factory):
    """Point the edge file cache, on by default, at a folder of the run's own, so no
    test reads or fills the machine's."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PCG_EDGE_CACHE_DIR", str(tmp_path_factory.mktemp("edge-files")))
        yield


@pytest.fixture(autouse=True)
def _nothing_left_begun():
    """No test leaves a function begun beside an edit waiting: the next read of its thread
    would go on with it."""
    yield
    left = list(overlap.begun())
    for one in left:
        one.close()
    assert left == []


@pytest.fixture(scope="session", autouse=True)
def _backend_servers():
    """Start the local instance of each selected backend that has one, once a session."""
    with ExitStack() as stack:
        handles = {}
        for name, harness in _HARNESSES.items():
            if harness.available():
                handles[name] = stack.enter_context(harness.server())
        yield handles


@pytest.fixture(scope="function", params=list(_HARNESSES))
def gen_graph(request, _backend_servers):
    name = request.param
    harness = _HARNESSES[name]
    handle = running_instance(name, _backend_servers)

    def _cgraph(request, n_layers=10, atomic_chunk_bounds: np.ndarray = np.array([])):
        config = {
            "data_source": {
                "EDGES": "gs://chunked-graph/minnie65_0/edges",
                "COMPONENTS": "gs://chunked-graph/minnie65_0/components",
                "WATERSHED": "gs://microns-seunglab/minnie65/ws_minnie65_0",
            },
            "graph_config": {
                "CHUNK_SIZE": [512, 512, 64],
                "FANOUT": 2,
                "SPATIAL_BITS": 10,
                "ID_PREFIX": "",
                "ROOT_LOCK_EXPIRY": timedelta(seconds=1),
            },
            "backend_client": harness.backend_client(handle),
            "ingest_config": {},
        }

        meta, _, client_info, _ = bootstrap("test", config=config)
        graph = ChunkedGraph(graph_id="test", meta=meta, client_info=client_info)
        graph.mock_edges = Edges([], [])
        graph.meta._ws_cv = CloudVolumeMock()
        graph.meta._ws_info_d = mock_ws_info()
        graph.meta.ws_ts_scale = lambda mip=0: TensorStoreMock()
        graph.meta.layer_count = n_layers
        graph.meta.layer_chunk_bounds = get_layer_chunk_bounds(
            n_layers, atomic_chunk_bounds=atomic_chunk_bounds
        )

        graph.create()

        def fin():
            harness.delete_table(graph)

        request.addfinalizer(fin)
        return graph

    return partial(_cgraph, request)


@pytest.fixture(scope="session")
def sv_data():
    test_data_dir = "pychunkedgraph/tests/data"
    edges_file = f"{test_data_dir}/sv_edges.npy"
    sv_edges = np.load(edges_file)

    source_file = f"{test_data_dir}/sv_sources.npy"
    sv_sources = np.load(source_file)

    sinks_file = f"{test_data_dir}/sv_sinks.npy"
    sv_sinks = np.load(sinks_file)

    affinity_file = f"{test_data_dir}/sv_affinity.npy"
    sv_affinity = np.load(affinity_file)

    area_file = f"{test_data_dir}/sv_area.npy"
    sv_area = np.load(area_file)
    yield (sv_edges, sv_sources, sv_sinks, sv_affinity, sv_area)
