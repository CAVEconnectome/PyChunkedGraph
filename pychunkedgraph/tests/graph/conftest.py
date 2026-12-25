"""The small graphs many tests of the graph start from, and what they switch off."""

import shutil
import tempfile
from math import inf
from typing import NamedTuple

import pytest
import tensorstore as ts

from ..helpers import SV, BuiltGraph, build_graph
from ...graph import ocdbt as ocdbt_mod
from ...graph.chunkedgraph import ChunkedGraph
from ...graph.edits import err_dump
from ...graph.operation import GraphEditOperation


@pytest.fixture
def no_dumps(monkeypatch) -> None:
    """No error dump an edit makes is written anywhere."""
    monkeypatch.setattr(err_dump, "dump_err_artifact", lambda cg, op_id, payload: None)


@pytest.fixture
def first_run_only(monkeypatch) -> None:
    """No edit runs again, so the damage its strict first run meets fails it."""
    monkeypatch.setattr(GraphEditOperation, "_repeatable", lambda self: False)


@pytest.fixture
def unrepaired(no_dumps, first_run_only) -> None:
    """Nothing stored is damaged, so an edit that would be repaired has failed. No failure
    is dumped anywhere."""


@pytest.fixture
def connected_pair(gen_graph) -> BuiltGraph:
    """Two supervoxels joined by an edge across neighboring chunks (3 layers).

    ┌─────┬─────┐
    │  A¹ │  B¹ │
    │  a━━┿━━b  │
    └─────┴─────┘
    """
    return build_graph(
        gen_graph,
        n_layers=3,
        supervoxels={"a": SV(), "b": SV(x=1)},
        edges=[("a", "b", 0.5)],
    )


@pytest.fixture
def two_apart(gen_graph) -> BuiltGraph:
    """Two supervoxels of one chunk, each an object of its own; its two layers make a
    level 2 node a root."""
    return build_graph(gen_graph, n_layers=2, supervoxels={"a0": SV(), "a1": SV(seg=1)})


class Merged(NamedTuple):
    """`two_apart` once its objects are merged: `old`, their roots, became `root`."""

    cg: ChunkedGraph
    sv: dict
    old: list[int]
    root: int
    operation_id: int


@pytest.fixture
def merged(two_apart) -> Merged:
    cg, sv = two_apart
    old = [int(cg.get_root(one)) for one in sv.values()]
    pair = [sv["a0"], sv["a1"]]
    made = cg.add_edges(
        "TestUser",
        pair,
        affinities=[0.3],
        source_coords=[0, 0, 0],
        sink_coords=[1, 1, 1],
    )
    return Merged(cg, sv, old, int(made.new_root_ids[0]), int(made.operation_id))


@pytest.fixture
def two_chunks(gen_graph) -> BuiltGraph:
    """One object over two chunks (4 layers).

    ┌─────┬─────┐
    │  A¹ │  B¹ │
    │ a0━━┿━━b  │
    │ ┃   │     │
    │ a1  │     │
    └─────┴─────┘
    """
    return build_graph(
        gen_graph,
        n_layers=4,
        supervoxels={"a0": SV(), "a1": SV(seg=1), "b": SV(x=1)},
        edges=[("a0", "a1", 0.5), ("a0", "b", inf)],
    )


@pytest.fixture
def chain(gen_graph) -> BuiltGraph:
    """One object of a supervoxel in each of four chunks in a row (4 layers): a━b━c━d."""
    return build_graph(
        gen_graph,
        n_layers=4,
        supervoxels={name: SV(x=at) for at, name in enumerate("abcd")},
        edges=[("a", "b", inf), ("b", "c", inf), ("c", "d", inf)],
    )


SCALE_META_BASE = {
    "encoding": "compressed_segmentation",
    "compressed_segmentation_block_size": [8, 8, 8],
    "chunk_size": [32, 32, 32],
}
MULTISCALE_META = {"type": "segmentation", "data_type": "uint64", "num_channels": 1}


@pytest.fixture
def local_ocdbt():
    """Shared OCDBT test environment.

    Creates a local 3-scale precomputed base OCDBT (factors 2,2,1 per
    level) and exposes helpers for fork-based tests. Every OCDBT test
    that needs real storage uses this fixture — no duplicated tmpdir
    scaffolding.

    Yields:
        tmpdir: on-disk workspace (cleaned up on teardown).
        ws: `file://{tmpdir}` URL — what `build_cg_ocdbt_spec` expects.
        base: base OCDBT kvstore URL.
        scales: 3 precomputed handles on the base (multi-scale tests).
        resolutions: per-scale [x,y,z] resolution arrays.
        make_fork(graph_id, *, scale_index=0, pinned_at=None): opens a
            precomputed handle through a fork of the base. Creates the
            fork on first call per `graph_id` and reuses it thereafter;
            repeated calls with the same id never re-copy the manifest
            (which would clobber fork writes).
    """
    tmpdir = tempfile.mkdtemp()
    ws = f"file://{tmpdir}"
    base = f"{ws}/ocdbt/base"

    def _mk_scale(size, resolution, *, include_mm):
        # Match OcdbtConfig defaults so forks (which always use them) don't
        # trip the "Configuration mismatch on max_inline_value_bytes" check.
        spec = {
            "driver": "neuroglancer_precomputed",
            "kvstore": {
                "driver": "ocdbt",
                "base": base,
                "config": ocdbt_mod.OcdbtConfig().ts_config(),
            },
            "scale_metadata": {
                "size": size,
                "resolution": resolution,
                **SCALE_META_BASE,
            },
        }
        if include_mm:
            spec["multiscale_metadata"] = MULTISCALE_META
        return ts.open(spec, create=True).result()

    scales = [
        _mk_scale([64, 64, 32], [4, 4, 40], include_mm=True),
        _mk_scale([32, 32, 32], [8, 8, 40], include_mm=False),
        _mk_scale([16, 16, 32], [16, 16, 40], include_mm=False),
    ]
    resolutions = [[4, 4, 40], [8, 8, 40], [16, 16, 40]]

    _created_forks = set()

    def make_fork(graph_id, *, scale_index=0, pinned_at=None):
        if graph_id not in _created_forks:
            ocdbt_mod.fork_base_manifest(ws, graph_id)
            _created_forks.add(graph_id)
        spec = ocdbt_mod.build_cg_ocdbt_spec(
            ws, graph_id, ocdbt_mod.OcdbtConfig(), pinned_at=pinned_at
        )
        return ts.open(
            {
                "driver": "neuroglancer_precomputed",
                "kvstore": spec,
                "scale_index": scale_index,
            }
        ).result()

    yield {
        "tmpdir": tmpdir,
        "ws": ws,
        "base": base,
        "scales": scales,
        "resolutions": resolutions,
        "make_fork": make_fork,
    }
    shutil.rmtree(tmpdir)
