"""The Flask edit handlers: one read cache over a request, from the supervoxel lookup's
root check through the edit."""

import copy
import json

import numpy as np
import pytest
from flask import Flask, g
from kvdbclient import read_scope

from ...app import app_utils
from ...app.segmentation import common
from ...graph import ChunkedGraph, exceptions
from ...graph.edits import locks
from ...graph.operation import MergeOperation
from ...graph.sv_lookup import main as sv_lookup
from ..helpers import SV, StorageReads, build_graph, spy


@pytest.fixture
def app() -> Flask:
    """A bare app for the handlers, its default user the test's."""
    app = Flask(__name__)
    app.user_id = "test_user"
    return app


def _two_objects(gen_graph) -> tuple[ChunkedGraph, np.ndarray]:
    """Two objects of one supervoxel each, a chunk apart along x; their supervoxels."""
    cg, sv = build_graph(gen_graph, n_layers=4, supervoxels={"a": SV(), "b": SV(x=1)})
    return cg, np.array([sv["a"], sv["b"]], dtype=np.uint64)


def _handled(monkeypatch, cg: ChunkedGraph, svs: np.ndarray) -> list[ChunkedGraph]:
    """The graph copies the handlers take, each kept, with the clicks landing on `svs`
    and nothing published."""
    copies = []

    def edit_cg(table_id: str) -> ChunkedGraph:
        copies.append(copy.copy(cg))
        return copies[-1]

    monkeypatch.setattr(app_utils, "get_edit_cg", edit_cg)
    monkeypatch.setattr(sv_lookup, "lookup_svs_from_seg", lambda meta, coords: svs)
    monkeypatch.setattr(common, "publish_edit", lambda *args, **kwargs: None)
    return copies


def _merge(app: Flask, cg: ChunkedGraph, svs: np.ndarray) -> None:
    """A merge request clicking each object at its root, as a 3D view does."""
    nodes = [[int(root), 0, 0, 0] for root in cg.get_roots(svs)]
    with app.test_request_context(data=json.dumps(nodes)):
        g.auth_user = {"id": "test_user"}
        common.handle_merge("test")


@pytest.mark.timeout(60)
def test_a_merge_s_edit_reads_no_row_its_lookup_read(app, gen_graph, monkeypatch):
    """
    i.1, i.2: a merge's edit asking storage again for a row the lookup's root check
    read, or reading through a cache of its own under the request's.
    """
    cg, svs = _two_objects(gen_graph)
    copies = _handled(monkeypatch, cg, svs)
    reads, clients = StorageReads(monkeypatch, cg.client), {}

    def entering(phase):
        def record(first, *args, **kwargs):
            reads.phase = phase
            clients[phase] = getattr(first, "cg", first).client

        return record

    spy(monkeypatch, app_utils, "handle_supervoxel_id_lookup", entering("lookup"))
    for phase, owner, name in (
        ("update", MergeOperation, "_update_root_ids"),
        ("lock", locks.RootLock, "__enter__"),
        ("apply", MergeOperation, "_apply"),
        ("write", MergeOperation, "_write"),
    ):
        spy(monkeypatch, owner, name, entering(phase))
    _merge(app, cg, svs)
    assert reads.asked["lookup"]
    assert not reads.asked["update"]
    assert not reads.asked["apply"] & reads.asked["lookup"]
    assert isinstance(clients["lookup"], read_scope.CachedClient)
    assert all(client is clients["lookup"] for client in clients.values())
    assert copies[0].client is cg.client
    assert cg.get_root(svs[0]) == cg.get_root(svs[1])


@pytest.mark.timeout(60)
def test_a_merge_whose_lock_fails_leaves_the_copy_s_own_client(
    app, gen_graph, monkeypatch
):
    """i.5: a request whose root lock is refused leaving its read cache on the graph."""
    cg, svs = _two_objects(gen_graph)
    copies = _handled(monkeypatch, cg, svs)

    def refused(lock):
        raise exceptions.LockingError("Could not acquire root lock")

    monkeypatch.setattr(locks.RootLock, "__enter__", refused)
    with pytest.raises(exceptions.InternalServerError):
        _merge(app, cg, svs)
    assert copies[0].client is cg.client
