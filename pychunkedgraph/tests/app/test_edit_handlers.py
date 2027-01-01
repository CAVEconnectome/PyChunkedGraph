"""The Flask edit handlers: one read cache over a request, from the supervoxel lookup's
root check through the edit; and what they do with an object whose last edit's process died
in its write, as the handlers of a click do. And those that answer by an object's level 2
nodes and their links."""

import copy
import io
import itertools
import json
import logging
import pickle
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Callable

import numpy as np
import pytest
from flask import Flask, g
from kvdbclient import read_scope
from kvdbclient.base import OPERATION_IDS_END

from ... import get_logger
from ...app import app_utils, configure_app
from ...app import common as app_common
from ...app.segmentation import common
from ...graph import ChunkedGraph, attributes, exceptions, waiting_edits
from ...graph.edits import cutting, locks, unfinished
from ...graph.operation import GraphEditOperation, MergeOperation
from ...graph.segmenthistory import SegmentHistory, get_all_log_entries
from ...graph.sv_lookup import main as sv_lookup
from ...meshing import mesh_analysis
from ..graph.waiting_edits.helpers import AskedTogether
from ..helpers import SV, SegmentationVolume, StorageReads, as_upgraded, build_graph
from ..helpers import edges, last_operation, spy, while_written, write_cell


@pytest.fixture
def app() -> Flask:
    """A bare app for the handlers, its default user the test's."""
    app = Flask(__name__)
    app.user_id = "test_user"
    return app


@pytest.fixture(autouse=True)
def _own_messaging():
    """What a test sends its messages by is not kept for the next one."""
    yield
    common._messaging.cache_clear()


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


@pytest.mark.timeout(60)
def test_an_edit_s_log_is_answered_as_json_takes_it(app, gen_graph, monkeypatch):
    """Its columns by name, an array as a list and the status as a number."""
    cg, svs = _two_objects(gen_graph)
    made = cg.add_edges("first", svs, affinities=[0.3])
    monkeypatch.setattr(app_utils, "get_cg", lambda table_id: cg)
    asked = {"operation_ids": json.dumps([int(made.operation_id)])}
    with app.test_request_context(query_string=asked):
        g.auth_user = {"id": "anyone"}
        ((operation_id, log),) = common.operation_details("test").items()
    assert operation_id == made.operation_id and log["user"] == "first"
    assert log["operation_status"] == 0
    assert log["roots"] == made.new_root_ids.tolist()
    assert log["added_edges"] == [svs.tolist()]


@pytest.mark.timeout(30)
def test_the_messages_of_a_process_go_by_one_client(monkeypatch):
    """One made for each would sign in and connect anew before its message goes. One that
    cannot be made is tried again by the next edit."""
    clients, sent = [], []

    class _Client:
        def __init__(self) -> None:
            clients.append(self)
            if len(clients) == 1:
                raise ConnectionError("no way out")

        def publish(self, exchange, payload, attributes):
            sent.append(pickle.loads(payload)["operation_id"])

    monkeypatch.setattr(common, "MessagingClient", _Client)
    none = np.array([], dtype=np.uint64)
    results = [GraphEditOperation.Result(at, none, none, none) for at in range(3)]
    with pytest.raises(ConnectionError, match="no way out"):
        common.publish_edit("test", "user", results[0])
    for result in results[1:]:
        common.publish_edit("test", "user", result)
    assert len(clients) == 2 and sent == [1, 2]


@pytest.mark.timeout(60)
def test_merges_that_wait_are_answered_each_and_meshed_together(
    app, gen_graph, monkeypatch
):
    """Each request gets its own operation and the one root, and one message goes out, for
    the operation that made them. One that asks for no meshes sends a message of its own.
    """
    places = {name: SV(x=at) for at, name in enumerate("abcde")}
    cg, sv = build_graph(gen_graph, n_layers=5, supervoxels=places)
    svs, sent = np.array(list(sv.values()), dtype=np.uint64), []

    class _Client:
        def publish(self, exchange, payload, attributes):
            sent.append((pickle.loads(payload), attributes))

    # A click at x lands on the supervoxel of that number.
    looked_up = lambda meta, coords: svs[np.asarray(coords)[:, 0].astype(int)]
    monkeypatch.setattr(sv_lookup, "lookup_svs_from_seg", looked_up)
    monkeypatch.setattr(app_utils, "get_edit_cg", lambda table_id: copy.copy(cg))
    monkeypatch.setattr(common, "MessagingClient", _Client)
    monkeypatch.setattr(waiting_edits.waiting, "LOOK_S", 0.01)
    waiting, look = waiting_edits.waiting._Waiting, waiting_edits.waiting._Waiting._look

    def led_by_the_first(self):
        """The second merge's own process looks once the first has taken it along."""
        own, _ = self._seen()
        followed = self.edit.user_id != "user 1" or own.claimed_by is not None
        return look(self) if followed else None

    monkeypatch.setattr(waiting, "_look", led_by_the_first)

    def merge(one: int, query: dict[str, str]):
        nodes = [[int(cg.get_root(svs[at])), at, 0, 0] for at in (one, one + 1)]
        with app.test_request_context(data=json.dumps(nodes), query_string=query):
            g.auth_user = {"id": f"user {one}"}
            return common.handle_merge("test")

    def waits() -> int:
        log = dict(start_id=np.uint64(0), end_id=OPERATION_IDS_END)
        return len(cg.client.read_nodes(**log, properties=attributes.Concurrency.Lock))

    old, another = cg.get_roots(svs), np.uint64(10**9)
    for root in old:
        assert cg.client.lock_root_indefinitely(root, another)
    with ThreadPoolExecutor() as requests:
        both = [requests.submit(merge, one, {}) for one in (0, 1)]
        apart = requests.submit(merge, 3, {"remesh": "false"})
        while waits() < 2:
            time.sleep(0.01)
        for root in old:
            cg.client.unlock_indefinitely_locked_root(root, another)
        (first, second), apart = [one.result() for one in both], apart.result()
    root, _, _, other, _ = cg.get_roots(svs)
    logs = cg.client.read_log_entries([first.operation_id, second.operation_id])
    (combined,) = {
        log[attributes.OperationLogs.CombinedOperationID] for log in logs.values()
    }
    assert first.operation_id != second.operation_id
    for made in (first, second):
        assert made.new_root_ids.tolist() == [root] and not made.new_lvl2_ids.size
    assert apart.new_root_ids.tolist() == [other]
    told = {payload["operation_id"]: (payload, asked) for payload, asked in sent}
    assert len(sent) == 2 and set(told) == {int(combined), int(apart.operation_id)}
    payload, asked = told[int(combined)]
    assert asked["remesh"] == "true" and asked["user_id"] == "user 0"
    assert payload["new_root_ids"] == [root] and payload["new_lvl2_ids"]
    assert sorted(payload["old_root_ids"]) == sorted(old[:3].tolist())
    assert told[int(apart.operation_id)][1]["remesh"] == "false"


@pytest.mark.timeout(60)
def test_merges_made_as_one_edit_are_told_one_by_one(app, gen_graph, monkeypatch):
    """By their details, each with the root that came of them all; in the log of late,
    beside the operation they were made in, which has no line there; and for a rollback,
    each as its own person's, that operation being nobody's."""
    places = {name: SV(x=at) for at, name in enumerate("abc")}
    cg, sv = build_graph(gen_graph, n_layers=4, supervoxels=places)
    asked = AskedTogether(cg, [[sv["a"], sv["b"]], [sv["b"], sv["c"]]])
    (root,) = asked.make().new_root_ids
    monkeypatch.setattr(app_utils, "get_cg", lambda table_id: cg)
    combined, ids = int(asked.combined_id), list(map(int, asked.ids))
    details = {"operation_ids": json.dumps([combined, *ids])}
    with app.test_request_context(query_string=details):
        g.auth_user = {"id": "anyone"}
        told = common.operation_details("test")
    assert told[combined]["individual_operation_ids"] == ids
    assert told[combined]["roots"] == [root] and told[combined]["user"] == ""
    for number, one in enumerate(ids):
        assert told[one]["combined_operation_id"] == combined
        assert told[one]["roots"] == [root] and told[one]["user"] == f"user {number}"
    with app.test_request_context():
        g.auth_user = {"id": "anyone"}
        late = common.tabular_change_log_recent("test")
    late = late.set_index("operation_id").loc[ids]
    assert late["is_merge"].all()
    assert late["combined_operation_id"].tolist() == [combined] * 2
    assert late["user_id"].tolist() == ["user 0", "user 1"]
    until = time.time() + 60
    for number, one in enumerate(ids):
        whose = {"user_id": f"user {number}", "end_time": until}
        with app.test_request_context(query_string=whose):
            g.auth_user = {"id": "anyone"}
            assert common.all_user_operations("test")["operation_id"] == [one]


@pytest.mark.timeout(60)
@pytest.mark.parametrize("step", [1, -1], ids=["rising", "falling"])
def test_the_logs_go_by_time_whatever_the_ids(app, gen_graph, monkeypatch, step):
    """Of a table, of a person and of an object: each edit in its turn. One undone is not
    told of its person, one redone is, and one undone again is not."""
    cg, svs = _two_objects(gen_graph)
    ids = map(np.uint64, itertools.count(10**6, step))
    monkeypatch.setattr(cg.id_client, "create_operation_id", ids.__next__)
    monkeypatch.setattr(app_utils, "get_cg", lambda table_id: cg)
    merge = cg.add_edges("person", svs, affinities=[0.3]).operation_id
    made, stands = [merge], []
    for again in (cg.undo_operation, cg.redo_operation, cg.undo_operation):
        made.append(again("person", merge).operation_id)
        whose = {"user_id": "person", "end_time": time.time() + 60}
        with app.test_request_context(query_string=whose):
            g.auth_user = {"id": "anyone"}
            stands.append(common.all_user_operations("test")["operation_id"])
            every = common.all_user_operations("test", include_undone=True)
            late = common.tabular_change_log_recent("test")
        assert every["operation_id"] == late["operation_id"].tolist() == made
        assert late["timestamp"].is_monotonic_increasing
    assert stands == [[], [merge], []]
    history = SegmentHistory(cg, cg.get_root(svs[0]))
    assert history.past_operation_ids().tolist() == made
    assert history.tabular_changelog()["operation_id"].tolist() == made
    assert [entry.log_type for entry in get_all_log_entries(cg)] == [
        *("merge", "split", "merge", "split")
    ]


@pytest.fixture
def server(monkeypatch) -> tuple[Flask, io.StringIO]:
    """An app that logs as the server's does, its routes calling the handlers, and what it
    prints."""
    loggers = [logging.getLogger(n) for n in ("pychunkedgraph", "pychunkedgraph.app")]
    for one in (*loggers, logging.getLogger()):
        monkeypatch.setattr(one, "handlers", [])
    for one in loggers:
        monkeypatch.setattr(one, "propagate", one.propagate)
        monkeypatch.setattr(one, "level", one.level)
    server, printed = Flask("pychunkedgraph.app"), io.StringIO()
    configure_app(server)
    server.logger.setLevel(logging.INFO)
    for handler in (*loggers[0].handlers, *loggers[1].handlers):
        handler.setStream(printed)
    server.before_request(app_common.before_request)
    server.before_request(lambda: setattr(g, "auth_user", {"id": 7}))
    server.register_error_handler(
        exceptions.ChunkedGraphAPIError, app_common.api_exception
    )
    server.register_error_handler(Exception, app_common.unhandled_exception)
    for kind in ("merge", "split", "split_preview"):
        handler = getattr(common, f"handle_{kind}")
        answer = lambda table_id, handler=handler: str(handler(table_id))
        server.add_url_rule(f"/table/<table_id>/{kind}", kind, answer, methods=["POST"])
    return server, printed


def _refused(line: str) -> str:
    """What a refused request's line says, but for the time it ends with."""
    told, _, took = line.partition("] ")[2].rpartition(" ")
    assert re.fullmatch(r"\d+\.\d\ds", took)
    return told


def _asked(server, query: str, nodes: list[list[int]]) -> tuple[int, str, str]:
    """A merge request's status and message, and the one line the server prints of it."""
    app, printed = server
    printed.seek(0)
    printed.truncate()
    answer = app.test_client().post(f"/table/test/merge{query}", json=nodes)
    (line,) = printed.getvalue().splitlines()
    return answer.status_code, answer.get_json()["message"], line


@pytest.mark.timeout(60)
def test_an_edit_is_one_line_of_the_log(server, gen_graph, monkeypatch):
    """Its table, ID and type, its objects' roots before and after it, and its time."""
    cg, svs = _two_objects(gen_graph)
    _handled(monkeypatch, cg, svs)
    app, printed = server

    def merge() -> None:
        nodes = [[int(root), 0, 0, 0] for root in cg.get_roots(svs)]
        answer = app.test_client().post("/table/test/merge", json=nodes)
        assert answer.status_code == 200

    ends = {"source_ids": svs[0], "sink_ids": svs[1]}
    edits = {
        "merge": merge,
        "split": lambda: cg.remove_edges("anyone", mincut=False, **ends),
        "undo": lambda: cg.undo_operation("anyone", made["split"]),
        "redo": lambda: cg.redo_operation("anyone", made["split"]),
    }
    made = {}
    for kind, edit in edits.items():
        before = set(map(str, cg.get_roots(svs)))
        printed.seek(0)
        printed.truncate()
        edit()
        made[kind] = last_operation(cg)
        (line,) = printed.getvalue().splitlines()
        *named, old, _, new, took = line.partition("] ")[2].split()
        assert named == [cg.graph_id, str(made[kind]), kind]
        assert set(old.split(",")) == before
        assert set(new.split(",")) == set(map(str, cg.get_roots(svs)))
        assert re.fullmatch(r"\d+\.\d\ds", took)


@pytest.mark.timeout(60)
def test_a_failed_request_is_one_line_of_the_log(server, gen_graph, monkeypatch):
    """
    Refused for what it asks, or for a lock another holds: its table, what was asked, why in
    one sentence, who asked, and the ID of its log row where it has one; no points and no
    trace. Any other failure: one JSON record, with its trace. The answers tell all of it.
    """
    cg, svs = _two_objects(gen_graph)
    _handled(monkeypatch, cg, svs)
    apart = [[int(root), 0, 0, 0] for root in cg.get_roots(svs)]
    status, told, line = _asked(server, "?chebyshev_distance=0", apart)
    assert status == 400 and told.startswith("[400]: Chebyshev distance")
    why = "Chebyshev distance between merge points exceeded allowed maximum (3 chunks)"
    assert _refused(line) == f"test merge: {why} | user 7"

    status, _, line = _asked(server, "", [])
    record = json.loads(line)
    assert status == record["response_code"] == 500 and record["severity"] == "ERROR"
    assert record["traceback"][0].startswith("Traceback (most recent call last)")

    def refused(lock):
        raise exceptions.LockingError("Could not acquire root lock")

    with monkeypatch.context() as patch:
        patch.setattr(locks.RootLock, "__enter__", refused)
        status, told, line = _asked(server, "", apart)
    assert status == 500 and told == "[500]: Could not acquire root lock"
    named = f"test {last_operation(cg)} merge"
    assert _refused(line) == f"{named}: Could not acquire root lock | user 7"

    (root,) = cg.add_edges("anyone", svs, affinities=[0.3]).new_root_ids
    status, told, line = _asked(server, "", [[int(root), 0, 0, 0]] * 2)
    assert status == 400 and f"sv_id->root: {{{svs[0]}: {root}, " in told
    why, asked = "Supervoxels must belong to different objects", last_operation(cg)
    assert _refused(line) == f"test {asked} merge: {why} | user 7"
    log = cg.client.read_log_entries([asked])[asked]
    logs = attributes.OperationLogs
    assert log[logs.AddedEdge].tolist() == [svs.tolist()]
    assert np.shape(log[logs.SourceCoordinate]) == np.shape(log[logs.SinkCoordinate])


@pytest.mark.parametrize(
    "message, said",
    [
        ("One\n  thing", "One thing"),
        ("[A._b] At [1.5, 2]. Then more. ", "At [1.5, 2]"),
        ("word " * 60, " ".join(["word"] * 23) + " ..."),
        (ValueError("raised."), "raised"),
    ],
)
def test_a_refusal_is_told_by_one_sentence(server, message, said):
    app, printed = server

    def refuse(table_id):
        raise exceptions.BadRequest(message)

    app.add_url_rule("/table/<table_id>/node/1/root", "root", refuse)
    app.add_url_rule("/versions", "versions", lambda: refuse(None))
    asked_of = {"/table/t/node/1/root": "t node/1/root", "/versions": "/versions"}
    for path, asked in asked_of.items():
        printed.seek(0)
        printed.truncate()
        answer = app.test_client().get(path)
        assert answer.get_json()["message"] == f"[400]: {message}"
        (line,) = printed.getvalue().splitlines()
        assert _refused(line) == f"{asked}: {said} | user 7"


@pytest.mark.timeout(60)
@pytest.mark.parametrize("route", ["split", "split_preview"])
@pytest.mark.parametrize(
    "affinity, said",
    [
        (np.inf, "Nothing to cut in this region."),
        (0.5, "The points are not connected in this region, nothing to cut."),
    ],
)
def test_a_split_whose_points_give_no_cut_is_one_line_of_the_log(
    server, gen_graph, monkeypatch, route, affinity, said
):
    """As one refused for a lock is, its answer the same but for the trace."""
    app, printed = server
    where = {"a": SV(), "b": SV(x=1)}
    cg, sv = build_graph(
        gen_graph, n_layers=4, supervoxels=where, edges=[("a", "b", affinity)]
    )
    _handled(monkeypatch, cg, np.array([sv["a"], sv["b"]], dtype=np.uint64))
    monkeypatch.setattr(app_utils, "get_cg", lambda table_id: cg)
    if "points" in said:
        empty = ([], False) if route == "split_preview" else []
        cut = cutting.LocalMincutGraph
        monkeypatch.setattr(cut, "compute_mincut", lambda self: empty)
        said = "Nothing to cut in this region." if route == "split_preview" else said
    root, size = int(cg.get_root(sv["a"])), cg.meta.graph_config.CHUNK_SIZE
    ends = [[root, 0, 0, 0]], [[root, 2 * size[0], 0, 0]]
    asked = json.dumps(dict(zip(("sources", "sinks"), ends)))
    printed.seek(0)
    printed.truncate()
    answer = app.test_client().post(f"/table/test/{route}", data=asked)
    assert answer.status_code == 500, answer.get_json()
    assert "traceback" not in answer.get_json()
    assert answer.get_json()["message"].startswith(f"[500]: {said}")
    (line,) = printed.getvalue().splitlines()
    named = (
        "test split_preview"
        if "preview" in route
        else f"test {last_operation(cg)} split"
    )
    assert _refused(line).startswith(f"{named}: {said.partition('.')[0]}")
    assert _refused(line).endswith(" | user 7") and asked not in line


@pytest.mark.timeout(60)
def test_a_split_sent_twice_is_told_that_it_is_made(server, gen_graph, monkeypatch):
    """Clicked in 3D, the second copy names the object that the first one split."""
    app, printed = server
    where = {"a": SV(), "b": SV(seg=1), "c": SV(seg=2), "d": SV(seg=3)}
    edges = [("a", "b", 0.9), ("b", "c", 0.1), ("c", "d", 0.9)]
    cg, sv = build_graph(gen_graph, n_layers=4, supervoxels=where, edges=edges)
    monkeypatch.setattr(app_utils, "get_cg", lambda table_id: cg)
    monkeypatch.setattr(app_utils, "get_edit_cg", lambda table_id: copy.copy(cg))
    monkeypatch.setattr(common, "publish_edit", lambda *_, **__: None)
    ends = np.array([sv["a"], sv["d"]], dtype=np.uint64)
    source, sink = _clicks(monkeypatch, app, cg, ends)
    asked = json.dumps({"sources": [source], "sinks": [sink]})
    post = lambda route: app.test_client().post(f"/table/test/{route}", data=asked)
    assert source[0] == sink[0] and post("split").status_code == 200
    roots = cg.get_roots(ends).tolist()
    assert len({source[0], *roots}) == 3
    said = "The two groups of points are already on separate objects"
    for route in ("split", "split_preview"):
        printed.seek(0)
        printed.truncate()
        assert post(route).get_json()["message"] == f"[400]: {said}."
        (line,) = printed.getvalue().splitlines()
        assert _refused(line) == f"test {route}: {said} | user 7"
    assert cg.get_roots(ends).tolist() == roots


def test_a_record_is_printed_once(server):
    """The app logger's own as JSON, one of a logger under it or beside it as text."""
    app, printed = server
    app.logger.error("own")
    get_logger("pychunkedgraph.app.segmentation.common").error("under")
    get_logger("pychunkedgraph.graph.operation").error("beside")
    own, under, beside = printed.getvalue().splitlines()
    assert json.loads(own)["message"] == "own"
    assert under.endswith("] under") and beside.endswith("] beside")


@pytest.mark.timeout(60)
def test_the_log_alone_says_what_failed_in_finishing_a_dead_edit(
    server, dead, monkeypatch
):
    """Whoever asks for the next edit is told that an earlier one is unfinished, not that
    another one is at work."""
    app, printed = server
    cg, svs, died = dead
    monkeypatch.setattr(common, "MessagingClient", lambda: 1 / 0)
    monkeypatch.setattr(waiting_edits.waiting, "WAIT_S", 0)
    monkeypatch.setattr(unfinished, "DEAD_AFTER", timedelta(0))
    nodes = _clicks(monkeypatch, app, cg, svs)
    printed.truncate(0)
    answer = app.test_client().post("/table/test/merge", json=nodes)
    assert answer.status_code == 500
    told = f"Earlier edit {died} is unfinished"
    assert answer.get_json()["message"] == f"[500]: {told}"
    assert "ZeroDivisionError" not in answer.text
    logged = printed.getvalue()
    assert re.search(rf"test {last_operation(cg)} merge: {told} \| ", logged)
    assert logged.count(told) == 1
    assert logged.count("ZeroDivisionError: division by zero") == 1


class _Gone(BaseException):
    """The process is gone, so no code of its edit runs on."""


@pytest.fixture
def dead(gen_graph, monkeypatch) -> tuple[ChunkedGraph, np.ndarray, int]:
    """Two objects a merge was to join, its process gone once every row but its root's was
    in: the graph the app has open, their supervoxels and the operation."""
    cg, svs = _two_objects(gen_graph)

    def die():
        raise _Gone

    with monkeypatch.context() as patch:
        while_written(patch, cg.client, die)
        with pytest.raises(_Gone):
            cg.add_edges("first", svs, affinities=[0.3])
    monkeypatch.setattr(app_utils, "get_cg", lambda table_id: cg)
    return cg, svs, int(last_operation(cg))


def _click(app: Flask, cg: ChunkedGraph, svs: np.ndarray, **asked) -> list[int]:
    """The root the server gives each of `svs`, asked one at a time and all at once."""
    with app.test_request_context(query_string=asked):
        each = [int(common.handle_root("test", sv)) for sv in svs]
    data = json.dumps({"node_ids": svs.tolist()})
    with app.test_request_context(data=data, query_string=asked):
        assert common.handle_roots("test").tolist() == each
    return each


def _clicks(monkeypatch, app: Flask, cg: ChunkedGraph, svs: np.ndarray) -> list[list]:
    """The nodes of a merge request: a click on each of the two `svs`, at the root its
    object shows, over a segmentation that holds them."""
    volume = SegmentationVolume(np.repeat(svs, 256).reshape(8, 8, 8), (8, 8, 8))
    monkeypatch.setattr(cg.meta, "ws_ts_scale", lambda mip=0: volume)
    at = ([1, 1, 1], [6, 1, 1])
    return [[root, *point] for root, point in zip(_click(app, cg, svs), at)]


@pytest.mark.timeout(60)
def test_a_click_on_a_half_written_object_gets_its_last_whole_root(app, dead):
    """
    The object as it was before the edit, whose tree is there to show; a layer below the
    root is climbed to as ever, and so is a supervoxel no tree holds.
    """
    cg, svs, _ = dead
    old = _click(app, cg, svs)
    assert len(set(old)) == 2
    for root, sv in zip(old, svs):
        assert cg.get_subgraph([np.uint64(root)], leaves_only=True).tolist() == [sv]
    assert not set(old) & {int(cg.get_root(sv)) for sv in svs}
    with app.test_request_context(query_string={"stop_layer": 2}):
        assert common.handle_root("test", svs[0]) == cg.get_parent(svs[0])
    unknown = np.uint64(svs[0] + 7)
    with app.test_request_context():
        with pytest.raises(exceptions.ChunkedGraphError, match="Cannot find root id"):
            common.handle_root("test", unknown)
    asked = json.dumps({"node_ids": [int(unknown), int(svs[0])]})
    with app.test_request_context(data=asked):
        assert common.handle_roots("test").tolist() == [0, old[0]]
    with app.test_request_context(data=asked, query_string={"assert_roots": 1}):
        with pytest.raises(AssertionError, match="roots not found"):
            common.handle_roots("test")


@pytest.mark.timeout(60)
def test_a_merge_of_half_written_objects_goes_through(app, dead, monkeypatch):
    """Asked again by clicks on the objects as they show: the answer is the dead edit's
    new root, and the one message sent is its own."""
    cg, svs, died = dead
    sent = []

    class _Client:
        def publish(self, exchange, payload, attributes):
            sent.append((pickle.loads(payload), attributes))

    monkeypatch.setattr(common, "MessagingClient", _Client)
    monkeypatch.setattr(waiting_edits.waiting, "WAIT_S", 0)
    nodes = _clicks(monkeypatch, app, cg, svs)

    def merge():
        with app.test_request_context(data=json.dumps(nodes)):
            g.auth_user = {"id": "second"}
            return common.handle_merge("test")

    with pytest.raises(exceptions.InternalServerError):
        merge()
    assert not sent
    monkeypatch.setattr(unfinished, "DEAD_AFTER", timedelta(0))
    made = merge()
    root = cg.get_root(svs[0])
    assert made.operation_id == died and made.new_root_ids.tolist() == [root]
    assert _click(app, cg, svs) == [root, root]
    ((payload, told),) = sent
    assert payload["operation_id"] == died and payload["new_root_ids"] == [root]
    assert payload["new_lvl2_ids"] and told["remesh"] == "true"
    assert told["table_id"] == "test" and told["user_id"] == "first"


@pytest.fixture
def path_of(app, monkeypatch) -> Callable:
    """The answer to find path between two supervoxels clicked on an object."""

    def answer(cg, root, svs, precise=False) -> dict[str, object]:
        monkeypatch.setattr(app_utils, "get_cg", lambda table_id: cg)
        lookup = lambda cg, coords, node_ids: svs
        monkeypatch.setattr(app_utils, "handle_supervoxel_id_lookup", lookup)
        with app.test_request_context(data=json.dumps([[int(root), 0, 0, 0]] * 2)):
            g.auth_user = {"id": "anyone"}
            return common.handle_find_path("test", precise)

    return answer


@pytest.mark.timeout(60)
@pytest.mark.parametrize("names", ["abcd", "bc"])
def test_a_path_goes_across_a_merge(path_of, gen_graph, monkeypatch, names):
    """
    Between two nodes the merge left as they were, and between the two it made: by the
    centers of the nodes' chunks, or by the points of their meshes. And on the merged
    object as it was, once it is cut again.
    """
    row = {name: SV(x=at) for at, name in enumerate("abcd")}
    apart = [("a", "b", np.inf), ("c", "d", np.inf)]
    cg, sv = build_graph(gen_graph, n_layers=4, supervoxels=row, edges=apart)
    pair = [sv["b"], sv["c"]]
    root = cg.add_edges("user", pair, affinities=[0.3]).new_root_ids[0]
    svs = np.array([sv[name] for name in names], dtype=np.uint64)
    line, ends = cg.get_parents(svs).tolist(), svs[[0, -1]]
    size = np.array(cg.meta.graph_config.CHUNK_SIZE)
    centers = [((np.array(row[n][:3]) + 0.5) * size).tolist() for n in names]

    def of_meshes(cg, l2_ids, flatten):
        assert flatten and l2_ids.tolist() == line
        return "points", [line[1]]

    monkeypatch.setattr(mesh_analysis, "compute_mesh_centroids_of_l2_ids", of_meshes)
    for latest in (True, False):
        assert cg.is_latest_roots(np.array([root])).tolist() == [latest]
        told = path_of(cg, root, ends)
        assert told["l2_path"].tolist() == line and told["failed_l2_ids"] == []
        assert [point.tolist() for point in told["centroids_list"]] == centers
        told = path_of(cg, root, ends, precise=True)
        assert told["l2_path"].tolist() == line
        assert (told["centroids_list"], told["failed_l2_ids"]) == ("points", [line[1]])
        if latest:
            cg.remove_edges("user", source_ids=pair[0], sink_ids=pair[1], mincut=False)


@pytest.mark.timeout(60)
def test_a_path_is_found_on_a_graph_upgraded_from_version_2(path_of, gen_graph):
    """Its nodes hold their edges only from after its roots were made."""
    where = {"a": SV(), "b": SV(x=1)}
    cg, sv = build_graph(gen_graph, 4, where, edges=[("a", "b", np.inf)])
    svs = np.array(list(sv.values()), dtype=np.uint64)
    as_upgraded(cg, svs)
    told = path_of(cg, cg.get_root(svs[0]), svs)
    assert told["l2_path"].tolist() == cg.get_parents(svs).tolist()


@pytest.mark.timeout(60)
@pytest.mark.parametrize("joined", [False, True])
def test_no_path_is_told_and_not_drawn(path_of, gen_graph, joined):
    """Between two objects, and in one that an older fault left with no edge to go by."""
    cg, svs = _two_objects(gen_graph)
    said = "The two points are not on one object."
    if joined:
        cg.add_edges("user", svs, affinities=[0.3])
        time_of_root = cg.get_node_timestamps(cg.get_roots(svs[:1]), return_numpy=False)
        for node in cg.get_parents(svs):
            column = attributes.Connectivity.CrossChunkEdge[2]
            write_cell(cg, node, column, edges(), time_of_root[0])
        said = "No path between the two points was found."
    with pytest.raises(exceptions.BadRequest, match=re.escape(said)):
        path_of(cg, cg.get_root(svs[0]), svs)


@pytest.mark.timeout(60)
def test_the_level_2_graph_has_the_links_a_merge_made(app, gen_graph, monkeypatch):
    cg, svs = _two_objects(gen_graph)
    root = cg.add_edges("user", svs, affinities=[0.3]).new_root_ids[0]
    monkeypatch.setattr(app_utils, "get_cg", lambda table_id: cg)
    with app.test_request_context():
        g.auth_user = {"id": "anyone"}
        told = common.handle_get_layer2_graph("test", str(root))
    assert told["edge_graph"].tolist() == [sorted(cg.get_parents(svs).tolist())]
