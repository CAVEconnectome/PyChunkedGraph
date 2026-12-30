"""What the mesh worker does with the message an edit sends."""

import pickle
from importlib import util
from pathlib import Path
from types import ModuleType, SimpleNamespace

import messagingclient
import pytest

_MESH = {"dir": "mesh", "max_layer": 6, "mip": 1, "max_error": 40}


@pytest.fixture
def worker(monkeypatch, tmp_path) -> ModuleType:
    """The worker, which begins to listen to its queue as it is imported, with a graph
    whose segmentation lies in `tmp_path`. `jobs` are the remeshes it was to make, and
    `swept` what it had the collector do; neither is done."""
    path = Path(__file__).parents[3] / "workers" / "mesh_worker.py"
    spec = util.spec_from_file_location("mesh_worker", path)
    worker = util.module_from_spec(spec)
    deaf = SimpleNamespace(consume=lambda *_: None)
    monkeypatch.setattr(messagingclient, "MessagingClient", lambda: deaf)
    monkeypatch.setenv("PYCHUNKEDGRAPH_REMESH_QUEUE", "remesh")
    spec.loader.exec_module(worker)
    source = SimpleNamespace(WATERSHED=tmp_path.as_uri())
    meta = SimpleNamespace(custom_data={"mesh": dict(_MESH)}, data_source=source)
    worker.cg = SimpleNamespace(graph_id="graph", meta=meta)
    monkeypatch.setattr(worker, "ChunkedGraph", lambda graph_id: worker.cg)
    worker.jobs, worker.swept = [], []
    noted = lambda _, nodes, **how: worker.jobs.append((nodes.tolist(), how))
    monkeypatch.setattr(worker, "remeshing", noted)
    worker.gc = SimpleNamespace(
        collect=lambda: worker.swept.append("collected"),
        freeze=lambda: worker.swept.append("frozen"),
        get_freeze_count=lambda: worker.swept.count("frozen"),
    )
    return worker


def _send(worker: ModuleType, *nodes: int, remesh: str = "true") -> None:
    data = pickle.dumps({"operation_id": 7, "new_lvl2_ids": nodes})
    attributes = {"table_id": "graph", "remesh": remesh}
    worker.callback(SimpleNamespace(data=data, attributes=attributes))


@pytest.fixture
def info(tmp_path) -> Path:
    """The `info` of the graph's mesh dir, which says that it has meshes."""
    (tmp_path / "mesh").mkdir()
    (tmp_path / "mesh" / "info").write_text("{}")
    return tmp_path / "mesh" / "info"


def test_a_message_is_remeshed_as_its_graph_s_mesh_settings_say(worker, info):
    _send(worker, 5, 6)
    ((nodes, how),) = worker.jobs
    path = info.parent.as_uri() + "/dynamic"
    assert nodes == [5, 6] and how == {
        "stop_layer": 6,
        "mip": 1,
        "max_err": 40,
        "cv_unsharded_mesh_path": path,
    }


def test_a_dir_seen_to_have_meshes_is_not_asked_again(worker, info):
    """And one that had none is: they can be made while the worker runs."""
    held = info.read_text()
    info.unlink()
    _send(worker, 5)
    assert not worker.jobs
    info.write_text(held)
    _send(worker, 5)
    info.unlink()
    _send(worker, 6)
    assert [nodes for nodes, _ in worker.jobs] == [[5], [6]]


def test_what_the_first_message_leaves_is_not_gone_through_after_each(worker, info):
    for node in (5, 6, 7):
        _send(worker, node)
    assert worker.swept == ["collected", "frozen", "collected", "collected"]


@pytest.mark.parametrize("why", ["not asked for", "no mesh settings"])
def test_a_message_that_asks_for_no_meshes_makes_none(worker, info, why):
    if why == "no mesh settings":
        worker.cg.meta.custom_data.clear()
    _send(worker, 5, remesh="false" if why == "not asked for" else "true")
    assert not worker.jobs
