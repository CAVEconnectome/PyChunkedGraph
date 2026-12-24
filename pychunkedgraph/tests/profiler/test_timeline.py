"""Tests for pychunkedgraph.profiler.timeline: the request scope and its record."""

import gzip
import itertools
import json
import os
import threading
import tracemalloc
from datetime import datetime, timezone

import numpy as np
import pytest
from flask import Flask, current_app

from pychunkedgraph.app.segmentation.v1 import routes as v1_routes
from pychunkedgraph.graph import types
from pychunkedgraph.graph.edits import locks
from pychunkedgraph.profiler import main, spans, timeline
from pychunkedgraph.profiler.store import put_json

from ..helpers import SV, build_graph, store_graph


def _stored(tmp_path):
    """The stored timeline files, once the writer thread has written all it was handed."""
    timeline._pending.join()
    root = tmp_path / "ws" / "graphene_diagnostics" / "g1" / "timing"
    return sorted(root.rglob("*.json.gz"))


def _record(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def _graph(tmp_path):
    """A stand-in graph whose diagnostics store is a local folder."""
    return store_graph(f"file://{tmp_path}/ws", None)


def _timeline(endpoint="handle_merge", status=200, **fields):
    """A record of two blocks and one tally, `fields` replacing any of its own."""
    record = timeline.Timeline(
        started=datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        graph_id="g1",
        endpoint=endpoint,
        status=status,
        operation_id=7,
        user_id="1",
        pid=11,
        pcg_version="1.2.3",
        blocks=(
            timeline.Block("request.work", 0.25, 2, 0.3, 0, 0),
            timeline.Block("request", 1.0, 1, 1.0, 100, 200),
        ),
        tallies=(main.Tally("bt_read_nodes", 4, 0.5),),
        tallies_complete=True,
    )
    return record._replace(**fields)


def _table_rows(printed):
    """The data rows of the first table a report printed."""
    lines = printed.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("---")) + 1
    return list(itertools.takewhile(str.strip, lines[first:]))


@pytest.fixture
def app(tmp_path, monkeypatch):
    """A small app: one edit view, one edit view that raises, and one other view; every
    edit's timeline is kept."""
    monkeypatch.setattr(main, "TIMELINES", True)
    monkeypatch.setattr(timeline, "SLOW_S", 0.0)
    monkeypatch.setattr(spans, "install", lambda: 0)
    graph = _graph(tmp_path)
    app = Flask(__name__)

    @app.route("/merge/<table_id>")
    def handle_merge(table_id):
        current_app.table_id = table_id
        current_app.operation_id = 7
        with main.get_profiler().profile("work"):
            return "ok"

    @app.route("/split/<table_id>")
    def handle_split(table_id):
        current_app.table_id = table_id
        main.active_scope().operation_id = 9
        raise RuntimeError("boom")

    @app.route("/roots")
    def handle_roots():
        return "ok"

    assert timeline.init_app(app, {"g1": graph}.get) is True
    return app


def test_an_edit_leaves_one_timeline_written_off_the_requests_thread(
    app, tmp_path, monkeypatch
):
    writers = []
    dump = timeline._dump
    monkeypatch.setattr(
        timeline,
        "_dump",
        lambda *args: writers.append(threading.get_ident()) or dump(*args),
    )
    response = app.test_client().get("/merge/g1")
    assert response.status_code == 200

    (path,) = _stored(tmp_path)
    assert writers and threading.get_ident() not in writers
    record = _record(path)
    assert path.name == "7.json.gz" and path.parent.name == record["started"][:10]
    assert record["endpoint"] == "handle_merge" and record["status"] == 200
    assert record["operation_id"] == 7 and record["graph_id"] == "g1"
    assert [block["path"] for block in record["blocks"]] == ["request.work", "request"]
    root = record["blocks"][-1]
    assert record["total_s"] == root["elapsed_s"] > 0
    assert root["rss_peak_bytes"] >= root["rss_start_bytes"] > 0
    assert record["tallies"] == [] and record["tallies_complete"] is True
    assert main.active_scope() is None


def test_every_edit_view_is_a_view_the_routes_define():
    for name in timeline.EDIT_VIEWS:
        assert callable(getattr(v1_routes, name, None)), name


def test_a_request_that_is_no_edit_opens_no_scope(app, tmp_path):
    response = app.test_client().get("/roots")
    response.close()
    assert response.status_code == 200 and _stored(tmp_path) == []


def test_an_options_request_to_an_edit_view_opens_no_scope(app, monkeypatch):
    opened = []
    monkeypatch.setattr(main, "open_scope", opened.append)
    assert app.test_client().options("/merge/g1").status_code == 200
    assert opened == []


@pytest.mark.parametrize("propagate", [False, True])
def test_a_raising_edit_closes_its_scope_and_is_stored_under_its_operation(
    app, tmp_path, propagate
):
    app.config["PROPAGATE_EXCEPTIONS"] = propagate
    client = app.test_client()
    if propagate:
        with pytest.raises(RuntimeError):
            client.get("/split/g1")
    else:
        client.get("/split/g1").close()

    (path,) = _stored(tmp_path)
    record = _record(path)
    assert path.name == "9.json.gz"
    assert record["status"] == 500 and record["operation_id"] == 9
    assert main.active_scope() is None


def test_an_edit_under_the_threshold_leaves_no_timeline(app, tmp_path, monkeypatch):
    monkeypatch.setattr(timeline, "SLOW_S", 3600.0)
    response = app.test_client().get("/merge/g1")
    response.close()
    assert response.status_code == 200 and _stored(tmp_path) == []
    assert main.active_scope() is None


def test_a_failed_edit_over_the_threshold_leaves_its_timeline_with_its_status(
    app, tmp_path, monkeypatch
):
    # Any time at all passes zero, so the raising edit is the slow one.
    monkeypatch.setattr(timeline, "SLOW_S", 0.0)
    app.test_client().get("/split/g1").close()
    (path,) = _stored(tmp_path)
    record = _record(path)
    assert record["status"] == 500 and record["total_s"] > timeline.SLOW_S


@pytest.mark.timeout(60)
def test_an_edit_refused_its_root_lock_leaves_no_timeline(
    gen_graph, tmp_path, monkeypatch
):
    """Whoever holds the root lets go, and the same edit, let through, leaves one."""
    cg, sv = build_graph(
        gen_graph,
        n_layers=2,
        atomic_chunk_bounds=np.array([1, 1, 1]),
        supervoxels={"a0": SV(), "a1": SV(seg=1)},
    )
    monkeypatch.setattr(main, "TIMELINES", True)
    monkeypatch.setattr(timeline, "SLOW_S", 0.0)
    monkeypatch.setattr(locks, "_ROOT_TRIES", 1)
    monkeypatch.setattr(locks, "_ROOT_WAIT_S", 0.0)
    app = Flask(__name__)

    @app.route("/merge")
    def handle_merge():
        current_app.table_id = "g1"
        cg.add_edges("anyone", [sv["a1"], sv["a0"]], affinities=[0.3])
        return "ok"

    root, other = cg.get_root(sv["a0"]), cg.id_client.create_operation_id()
    assert cg.client.lock_roots([root], other, {root: types.empty_1d})[0]
    try:
        assert timeline.init_app(app, {"g1": _graph(tmp_path)}.get)
        assert app.test_client().get("/merge").status_code == 500
        assert _stored(tmp_path) == []
        assert cg.client.unlock_root(root, other)
        assert app.test_client().get("/merge").status_code == 200
    finally:
        spans.uninstall()
    (path,) = _stored(tmp_path)
    assert _record(path)["status"] == 200


@pytest.mark.parametrize(
    "stages, out", [(["lock"], True), (["lock", "apply"], False), (["get_cg"], False)]
)
def test_an_edit_is_locked_out_when_it_fails_before_its_work(stages, out):
    blocks = [timeline.Block(f"request.{one}", 1.0, 1, 1.0, 0, 0) for one in stages]
    assert _timeline(status=500, blocks=tuple(blocks)).locked_out is out
    assert not _timeline(status=200, blocks=tuple(blocks)).locked_out


@pytest.mark.parametrize("route", ["/merge/g1", "/split/g1"])
def test_an_edit_queues_one_timeline_whichever_hook_closes_it(app, monkeypatch, route):
    queued = []
    monkeypatch.setattr(timeline, "_queue", lambda record, _: queued.append(record))
    app.test_client().get(route).close()
    assert len(queued) == 1


def test_an_edit_on_a_table_with_no_open_graph_is_dropped_quietly(app, tmp_path):
    response = app.test_client().get("/merge/other")
    response.close()
    assert response.status_code == 200 and _stored(tmp_path) == []


def test_a_failing_hook_never_fails_its_request(app, monkeypatch):
    monkeypatch.setattr(main, "ScopeProfiler", lambda: 1 / 0)
    response = app.test_client().get("/merge/g1")
    assert response.status_code == 200
    assert main.active_scope() is None


def test_a_write_that_raises_reaches_no_response_and_leaves_the_writer_running(
    app, tmp_path, monkeypatch
):
    def store_down(*_):
        raise RuntimeError("store down")

    dump = timeline._dump
    monkeypatch.setattr(timeline, "_dump", store_down)
    assert app.test_client().get("/merge/g1").status_code == 200
    assert _stored(tmp_path) == []

    monkeypatch.setattr(timeline, "_dump", dump)
    assert app.test_client().get("/merge/g1").status_code == 200
    assert len(_stored(tmp_path)) == 1


def test_with_the_switch_off_nothing_is_installed(monkeypatch):
    monkeypatch.setattr(main, "TIMELINES", False)
    monkeypatch.setattr(spans, "install", lambda: pytest.fail("installed"))
    app = Flask(__name__)
    assert timeline.init_app(app, {}.get) is False
    assert not app.before_request_funcs and not app.after_request_funcs
    assert not app.teardown_request_funcs


def test_a_span_table_that_fails_to_install_leaves_the_app_untimed(monkeypatch):
    def broken():
        raise KeyError("a renamed target")

    monkeypatch.setattr(main, "TIMELINES", True)
    monkeypatch.setattr(spans, "install", broken)
    app = Flask(__name__)
    assert timeline.init_app(app, {}.get) is False
    assert not app.before_request_funcs and not app.after_request_funcs


def test_a_block_on_the_process_profiler_joins_the_open_scope_untraced():
    # A module that bound the process profiler at import holds this object for good.
    held = main.get_profiler()
    before = list(held.blocks)
    profiler = main.ScopeProfiler()
    scope = main.open_scope(profiler)
    try:
        with held.profile("point_cloud", with_memory=True, with_rss=True):
            assert not tracemalloc.is_tracing()
    finally:
        assert main.close_scope(scope) is True
    assert [block.path for block in profiler.blocks] == ["point_cloud"]
    assert held.blocks == before


def test_overlapping_scopes_report_their_tallies_incomplete():
    first = main.open_scope(main.ScopeProfiler())
    second = main.open_scope(main.ScopeProfiler())
    assert main.close_scope(second) is False
    assert main.close_scope(first) is False
    assert main.active_scope() is None


def test_a_scope_traces_no_allocation_and_only_its_root_starts_a_thread():
    profiler = main.ScopeProfiler()
    # Threads an earlier test left may end meanwhile; only threads started here count.
    before = set(threading.enumerate())
    with profiler.profile(timeline.ROOT_BLOCK, with_rss=True):
        started = set(threading.enumerate()) - before
        assert len(started) == 1
        with profiler.profile("stage", sampled_rss=True):
            assert set(threading.enumerate()) - before == started
            assert not tracemalloc.is_tracing()
    assert not (set(threading.enumerate()) - before)
    stage, root = profiler.blocks
    assert stage.rss_start_bytes > 0
    assert root.rss_peak_bytes >= root.rss_start_bytes > 0


def test_a_stored_timeline_reads_back_as_the_record_written(app, tmp_path):
    app.test_client().get("/merge/g1").close()
    (path,) = _stored(tmp_path)
    (read,) = timeline.stored(_graph(tmp_path), path.parent.name)
    assert read.payload() == _record(path)
    assert (read.operation_id, read.pid) == (7, os.getpid())
    assert read.name == f"{path.parent.name}/7.json"


def test_a_payload_of_another_version_is_refused():
    payload = _timeline().payload()
    payload["version"] = timeline.VERSION + 1
    with pytest.raises(ValueError):
        timeline.Timeline.of(**payload)


def test_a_timeline_reports_its_blocks_and_each_tally_as_a_root_of_its_own():
    work, root, tally = _timeline().metrics()
    assert (work.path, work.elapsed_s, work.call_count) == ("request.work", 0.25, 2)
    assert (root.rss_start_bytes, root.rss_peak_bytes) == (100, 200)
    assert root.wall_end_s == 1.0
    assert tally.path == "thread:bt_read_nodes"
    assert (tally.elapsed_s, tally.call_count) == (0.5, 4)
    assert {block.pid for block in (work, root, tally)} == {11}


def test_a_span_name_holding_a_dot_still_gets_its_row(capsys):
    record = _timeline(
        blocks=(
            timeline.Block("request.work.bt.read_nodes", 0.1, 1, 0.2, 0, 0),
            timeline.Block("request.work", 0.25, 2, 0.3, 0, 0),
            timeline.Block("request", 1.0, 1, 1.0, 100, 200),
        ),
        tallies=(main.Tally("bt.read_node", 1, 0.5),),
    )
    assert [block.path for block in record.metrics()] == [
        "request.work.bt_read_nodes",
        "request.work",
        "request",
        "thread:bt_read_node",
    ]
    timeline.report([record])
    assert len(_table_rows(capsys.readouterr().out)) == 4


def test_a_record_this_code_cannot_read_is_left_out_of_its_day(tmp_path, monkeypatch):
    warned = []
    monkeypatch.setattr(timeline.logger, "warning", warned.append)
    store = _graph(tmp_path)
    good = _timeline()
    other = {**_timeline(operation_id=8).payload(), "version": timeline.VERSION + 1}
    put_json(store, timeline.KIND, good.name, good.payload())
    put_json(store, timeline.KIND, "2026-01-02/8.json", other)

    assert timeline.stored(store, "2026-01-02") == [good]
    (warning,) = warned
    assert warning.startswith("1 of 2 timelines of 2026-01-02 left out")
    assert "2026-01-02/8.json: timeline version 2, not 1" in warning


def test_the_report_gives_each_endpoint_and_status_its_own_table(capsys):
    timeline.report(
        [
            _timeline(),
            _timeline(operation_id=8),
            _timeline("handle_split", 500, tallies_complete=False),
        ]
    )
    merges, splits = capsys.readouterr().out.split("handle_split 500")
    assert "handle_merge 200: n=2, pcg 1.2.3, thread calls missed in 0" in merges
    assert splits.startswith(": n=1, pcg 1.2.3, thread calls missed in 1")
    assert len(_table_rows(merges)) == len(_table_rows(splits)) == 3


@pytest.mark.timeout(60)
def test_the_report_prints_a_row_for_every_span_of_a_real_edit(
    gen_graph, tmp_path, capsys
):
    cg, sv = build_graph(
        gen_graph,
        n_layers=2,
        atomic_chunk_bounds=np.array([1, 1, 1]),
        supervoxels={"a0": SV(), "a1": SV(seg=1)},
    )
    profiler = main.ScopeProfiler()
    scope = main.open_scope(profiler)
    try:
        spans.install()
        spans.wrap_client(type(cg.client))
        with profiler.profile(timeline.ROOT_BLOCK):
            cg.add_edges("Jane Doe", [sv["a1"], sv["a0"]], affinities=[0.3])
    finally:
        spans.uninstall()
        main.close_scope(scope)
    written = _timeline(
        blocks=tuple(timeline.Block.of(block) for block in profiler.blocks),
        tallies=profiler.tallies,
    )
    store = _graph(tmp_path)
    put_json(store, timeline.KIND, written.name, written.payload())

    timeline.report(timeline.stored(store, "2026-01-02"))

    rows = _table_rows(capsys.readouterr().out)
    assert len(rows) == len(written.blocks) + len(written.tallies)
    assert sum("bt_" in row for row in rows) >= 2
