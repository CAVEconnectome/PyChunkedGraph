"""A graph `build_graph` is asked for again is the one it built, and is not built again."""

import sys
import threading
from datetime import datetime, UTC
from functools import partial

import numpy as np
import pytest

from ..graph import attributes
from ..ingest.create import parent_layer
from . import helpers

#: Two parts, one over a chunk's border and one alone, with an edge no merge has made.
SUPERVOXELS = {
    "a": (0, 0, 0, 1),
    "b": (1, 0, 0, 1),
    "c": (1, 0, 0, 2),
    "d": (3, 1, 0, 1),
}
EDGES = [("a", "b", np.inf), ("a", "c", 0.4)]


def _cells(cg) -> dict[tuple, list]:
    """Every stored cell with its time, but those of the settings and the version, which
    come with the table before a graph is built in it."""
    of_table = attributes.TableMeta.key, attributes.TableVersion.key
    return {
        where: cells
        for where, cells in helpers._stored(cg).items()
        if where[0] not in of_table
    }


@pytest.fixture
def nothing_built(monkeypatch):
    """This process has built no graph yet."""
    monkeypatch.setattr(helpers, "_BUILT", {})


@pytest.mark.parametrize("timestamp", [None, datetime(2020, 1, 1, tzinfo=UTC)])
def test_a_graph_asked_again_holds_every_cell_of_the_one_built(
    gen_graph, nothing_built, monkeypatch, timestamp
):
    built = helpers.build_graph(gen_graph, 4, SUPERVOXELS, EDGES, timestamp=timestamp)
    for step in ("add_atomic_chunk", "add_parent_chunk"):
        monkeypatch.setattr(helpers, step, None)
    copied = helpers.build_graph(
        partial(gen_graph, graph_id="again"), 4, SUPERVOXELS, EDGES, timestamp=timestamp
    )
    assert _cells(copied.cg) == _cells(built.cg) != {}
    assert copied.sv == built.sv
    assert copied.cg.meta.custom_data == built.cg.meta.custom_data
    assert np.array_equal(
        copied.cg.mock_edges.get_pairs(), built.cg.mock_edges.get_pairs()
    )


@pytest.mark.parametrize(
    "other",
    [
        dict(n_layers=5),
        dict(supervoxels=SUPERVOXELS | {"e": (3, 1, 0, 2)}),
        dict(edges=EDGES[:1]),
        dict(edges=[EDGES[0], ("a", "c", 0.5)]),
        dict(timestamp=datetime(2020, 1, 1, tzinfo=UTC)),
        dict(atomic_chunk_bounds=np.array([4, 4, 4])),
    ],
    ids=lambda other: next(iter(other)),
)
def test_a_graph_asked_otherwise_is_built(gen_graph, nothing_built, other):
    asked = dict(n_layers=4, supervoxels=SUPERVOXELS, edges=EDGES)
    helpers.build_graph(gen_graph, **asked)
    helpers.build_graph(partial(gen_graph, graph_id="other"), **asked | other)
    assert len(helpers._BUILT) == 2


@pytest.mark.parametrize("inherited", [False, True])
def test_a_graph_asked_while_its_build_is_patched_is_built_by_the_patch(
    gen_graph, nothing_built, monkeypatch, inherited
):
    """And no test that patched nothing is given that one. Also where the patch is of a
    method the client's class only inherits."""

    def build(name: str):
        graph = partial(gen_graph, graph_id=name)
        return helpers.build_graph(graph, 4, SUPERVOXELS, EDGES).cg

    client, run = type(build("plain").client), []
    of = (client, "write") if inherited else (parent_layer, "_write")
    with monkeypatch.context() as patch:
        helpers.spy(patch, *of, lambda *_, **__: run.append(1))
        build("patched")
    assert run and len(helpers._BUILT) == 2
    build("plain again")
    assert len(helpers._BUILT) == 2


def test_a_patch_of_any_module_a_build_runs_is_seen(gen_graph, nothing_built):
    ran = set()

    def called(frame, event: str, _) -> None:
        if event == "call":
            ran.add(frame.f_globals.get("__name__", ""))

    threading.setprofile(called)
    sys.setprofile(called)
    try:
        helpers.build_graph(gen_graph, 4, SUPERVOXELS, EDGES)
    finally:
        sys.setprofile(None)
        threading.setprofile(None)
    ours = {name for name in ran if name.startswith("pychunkedgraph.")}
    ours = {name for name in ours if ".tests" not in name}
    assert "pychunkedgraph.ingest.create.parent_layer" in ours
    assert not [name for name in ours if not name.startswith(helpers.BUILD_CODE)]
