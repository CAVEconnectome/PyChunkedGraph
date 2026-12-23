"""Tests for pychunkedgraph.profiler.store, the diagnostics store."""

import pytest

from pychunkedgraph.profiler import store

from ..helpers import NoMetaGraph, store_graph


@pytest.mark.parametrize(
    "watershed, mesh_dir, parent",
    [
        ("gs://b/ws", "graphene_meshes", "gs://b/ws"),
        ("gs://b/ws/", None, "gs://b/ws"),
        ("gs://b/ws", "meshes/v2", "gs://b/ws/meshes"),
        ("gs://ro/ws", "gs://rw/m/graphene_meshes", "gs://rw/m"),
        (None, "gs://rw/m/graphene_meshes/", "gs://rw/m"),
    ],
)
def test_the_store_is_a_sibling_of_the_mesh_dir(watershed, mesh_dir, parent):
    cg = store_graph(watershed, mesh_dir)
    assert store.store_dir(cg, "errors") == f"{parent}/graphene_diagnostics/g1/errors"


def test_a_bare_mesh_dir_with_no_watershed_has_no_store():
    cg = store_graph(None, "graphene_meshes")
    assert store.store_dir(cg, "errors") is None
    assert store.put_json(cg, "errors", "1.json", {"a": 1}) is None
    assert store.get_json(cg, "errors", "1.json") is None
    assert store.get_jsons(cg, "errors") == {}


def test_an_object_written_is_read_back(tmp_path):
    cg = store_graph(f"file://{tmp_path}/ws", "graphene_meshes")
    url = store.put_json(cg, "timing", "2026-01-01/7.json", {"total_s": 1.5})
    base = f"file://{tmp_path}/ws/graphene_diagnostics/g1/timing"
    assert url == f"{base}/2026-01-01/7.json"
    assert store.get_json(cg, "timing", "2026-01-01/7.json") == {"total_s": 1.5}
    assert store.get_json(cg, "timing", "2026-01-01/8.json") is None


def test_every_object_under_a_prefix_is_read_back_by_its_name(tmp_path):
    cg = store_graph(f"file://{tmp_path}/ws", "graphene_meshes")
    names = ["2026-01-01/7.json", "2026-01-01/8.json", "2026-01-02/9.json"]
    for name in names:
        store.put_json(cg, "timing", name, {"name": name})
    day = store.get_jsons(cg, "timing", "2026-01-01/")
    assert day == {name: {"name": name} for name in names[:2]}
    assert sorted(store.get_jsons(cg, "timing")) == names
    assert store.get_jsons(cg, "errors") == {}


def test_a_graph_whose_meta_cannot_be_read_has_no_store():
    assert store.store_dir(NoMetaGraph(), "errors") is None


def test_a_store_that_is_down_fails_no_operation(monkeypatch):
    def down(*_args, **_kwargs):
        raise OSError("store down")

    monkeypatch.setattr("cloudfiles.CloudFiles", down)
    cg = store_graph("gs://b/ws", "graphene_meshes")
    assert store.put_json(cg, "errors", "1.json", {}) is None
    assert store.get_json(cg, "errors", "1.json") is None
    assert store.get_jsons(cg, "errors") == {}
