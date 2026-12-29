"""
An edit whose process dies in its write: what is read of its objects from then on, and the
next edit, which finishes it.
"""

import copy
import re
import sys
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from functools import partial
from itertools import count

import numpy as np
import pytest

from ...helpers import SV, build_graph, last_operation, spy, tree_shapes
from ...helpers import while_written, write_cell
from ....graph import attributes, basetypes, chunkedgraph, operation, serializers
from ....graph import waiting_edits
from ....graph.cache import request_scope
from ....graph.chunkedgraph import ChunkedGraph
from ....graph.edges import Edges
from ....graph.edits import locks, unfinished
from ....graph.edits.repair import gate, proof
from ....graph.edits.sv_split.edits import _fetch_subgraph_for_edges
from ....graph.exceptions import LockingError
from ....graph.operation import GraphEditOperation
from ....graph.segmenthistory import SegmentHistory
from ....profiler import get_profiler
from ..waiting_edits.helpers import Objects
from . import test_random_edits, test_random_repairs
from .test_random_edits import _breaches, _show_stored

_LOGS, _LOCK = attributes.OperationLogs, attributes.Concurrency.IndefiniteLock
_SUCCESS = _LOGS.StatusCodes.SUCCESS.value

#: The tests a sweep over every number of rows is made of, each of every so manieth
#: number, from its own first on: workers can share them.
SHARES = range(4)


class Gone(BaseException):
    """The process is gone: as no code of its edit runs on, no `except Exception` sees it."""


@pytest.fixture(autouse=True)
def _at_once(monkeypatch, no_dumps):
    """A process counts as dead at once, no lock is waited for, and nothing is dumped."""
    monkeypatch.setattr(unfinished, "DEAD_AFTER", timedelta(0))
    monkeypatch.setattr(waiting_edits.waiting, "WAIT_S", 0)


@contextmanager
def _process(monkeypatch, client, landing, mixed=False):
    """
    Within it, an edit's process dies as its write has landed the rows that
    `landing(rows, last)` keeps of each of its two writes, the `last` its roots' and its
    log row's; None keeps them all, and lets it go on. With `mixed` they are one write,
    and the row that says it succeeded comes after: an earlier version's.
    """
    kind, seen, held = type(client), [], []
    write = kind.write

    def landed(self, rows, slow_retry=True, **named):
        # The first of the two alone is not sent again after a while; the last is next.
        # Those of `RowsAlike` one by one, as each lands by itself.
        rows, last, kept = self._each_row(rows), slow_retry, None
        if seen == (["first"] if last else []):
            seen.append("last" if last else "first")
            if mixed and not last:
                held.extend(rows)
                return
            log = held[0].row_key if held else None
            kept = landing([*held, *(row for row in rows if row.row_key != log)], last)
            rows = [*held, *rows]
        rows = rows if kept is None else kept
        write(self, rows, slow_retry=slow_retry, **named)
        if kept is not None:
            raise Gone

    with monkeypatch.context() as patch:
        patch.setattr(kind, "write", landed)
        yield


def _run(monkeypatch, client, landing, ask, mixed=False):
    """What the edit `ask` makes gives; None when its process died, as `landing` says."""
    try:
        with _process(monkeypatch, client, landing, mixed):
            return ask()
    except Gone:
        return None


def _after(landed: int, rng):
    """The landing of so many rows of a write, drawn from those in flight together."""
    left = [landed]

    def landing(rows, last):
        if left[0] > len(rows) or (left[0] == len(rows) and not last):
            left[0] -= len(rows)
            return None
        return [rows[at] for at in rng.permutation(len(rows))[: left[0]]]

    return landing


def _new_roots(cg, operation_id) -> np.ndarray:
    """Every new root a try of the operation logged."""
    cells = cg.client.read_node(operation_id, properties=_LOGS.RootID)
    return np.unique(np.concatenate([cell.value for cell in cells]))


def _status(cg, operation_id) -> int:
    return cg.client.read_log_entry(operation_id)[0][_LOGS.Status]


class _Graph:
    """One object over four chunks along x, in a five layer graph, an edge of its files
    joining each supervoxel to the next, and the messages of the edits finished on it.
    """

    def __init__(self, gen_graph) -> None:
        places = {"a0": SV(), "a": SV(x=1), "a1": SV(x=1, seg=1)}
        places |= {"b": SV(x=2), "b1": SV(x=2, seg=1), "b0": SV(x=3)}
        edges = [("a0", "a", 0.5), ("a", "a1", 0.5), ("a", "b", 0.5)]
        edges += [("b", "b1", 0.5), ("b", "b0", 0.5)]
        self.cg, self.sv = build_graph(
            gen_graph, n_layers=5, supervoxels=places, edges=edges
        )
        self.svs = np.array(list(self.sv.values()), dtype=basetypes.NODE_ID)
        self.at = {name: [[x * 512, 0, 0]] for name, (x, *_) in places.items()}
        self.files, self.sent, self.logged = self.cg.mock_edges, [], []
        self.cg.meta.custom_data["split_bounding_offset"] = (10**6, 10**6, 10**6)
        self.cg.publish_finished = self.publish

    def publish(self, user_id, result) -> None:
        """Keep the message; the edit's trees are all in, and none of them open yet."""
        assert unfinished.have_rows(self.cg, result.new_root_ids).all()
        assert not unfinished.are_whole(self.cg, result.new_root_ids).any()
        self.sent.append((user_id, result))

    def merge(self, one="a", other="b"):
        ends = [self.sv[one], self.sv[other]]
        made = self.cg.add_edges("merger", ends, affinities=[0.3])
        _show_stored(self.cg, self.files, self.svs)
        return made

    def split(self, one="a", other="b"):
        ends = {"source_ids": self.sv[one], "sink_ids": self.sv[other]}
        return self.cg.remove_edges("splitter", mincut=False, **ends)

    def cut(self):
        """A multicut between two points."""
        ends = {"source_ids": [self.sv["a"]], "sink_ids": [self.sv["b"]]}
        points = {"source_coords": self.at["a"], "sink_coords": self.at["b"]}
        return self.cg.remove_edges("splitter", **ends, **points)

    def roots(self) -> dict[int, int]:
        """The root of the last whole tree over each supervoxel."""
        roots = self.cg.get_whole_roots(self.svs)
        return dict(zip(self.svs.tolist(), roots.tolist()))

    def joined(self) -> bool:
        roots = self.roots()
        return roots[int(self.sv["a"])] == roots[int(self.sv["b"])]

    def landed(self, operation_id) -> set[int]:
        """The new roots of the operation that have a row."""
        new = _new_roots(self.cg, operation_id)
        return set(new[unfinished.have_rows(self.cg, new)].tolist())

    def assert_refused(self, ask, dead, failed=None) -> None:
        """The edit `ask` makes is told that `dead` is not finished, and what `failed` in
        a try at it stands in the log alone."""
        with pytest.raises(LockingError, match=f"^Earlier edit {dead} is unfinished$"):
            ask()
        assert len(self.logged) == (failed is not None)
        for (said, error), why in zip(self.logged, [failed]):
            assert str(dead) in said and re.search(why, repr(error))
        self.logged.clear()

    def assert_whole(self, among) -> None:
        """Each supervoxel leads to a root of `among` with a row, over a tree holding it."""
        for one, root in self.roots().items():
            assert root in among
            leaves = self.cg.get_subgraph([np.uint64(root)], leaves_only=True)
            assert one in np.unique(leaves)

    def assert_finished(self, operation_id, old) -> None:
        """Its trees are sound, one row says it succeeded, nothing of it is locked, and
        no root it replaced, or that a try at it landed, reads as the latest."""
        roots = np.unique(self.cg.get_roots(self.svs, assert_roots=True))
        assert set(roots.tolist()) == set(self.roots().values())
        assert _breaches(self.cg, roots) == []
        assert _status(self.cg, operation_id) == _SUCCESS
        gone = np.array(sorted(old | self.landed(operation_id)), dtype=np.uint64)
        assert not self.cg.client.read_nodes(node_ids=gone, properties=_LOCK)
        gone = np.setdiff1d(gone, roots)
        assert not self.cg.is_latest_roots(gone).any()

    def assert_in_history(self, operation_id, old) -> None:
        """The history of an object it made lists it once, with what it replaced: `old`,
        or what a try at it landed."""
        made = self.cg.client.read_log_entry(operation_id)[0][_LOGS.RootID]
        history = SegmentHistory(self.cg, made[0]).tabular_changelog()
        listed = history[history["operation_id"] == operation_id]
        replaced = old | self.landed(operation_id)
        assert len(listed) == 1 and set(*listed["before_root_ids"]) <= replaced


@pytest.fixture
def graph(gen_graph, monkeypatch) -> _Graph:
    graph = _Graph(gen_graph)
    monkeypatch.setattr(
        operation.logger,
        "exception",
        lambda said: graph.logged.append((said, sys.exc_info()[1])),
    )
    return graph


def _kinds(graph: _Graph) -> dict:
    """By kind of edit: what makes it possible again, and the edit."""
    made = {}

    def merged():
        if not graph.joined():
            made["of"] = graph.merge().operation_id

    def parted():
        if graph.joined():
            made["of"] = graph.split().operation_id

    def merged_anew():
        parted()
        # An undo looks at a merge's objects as of 100 ms before it.
        time.sleep(0.1)
        merged()

    def parted_anew():
        merged()
        parted()

    def undo():
        return graph.cg.undo_operation("undoer", made["of"])

    def merge_undone():
        merged_anew()
        undo()

    return {
        "merge": (parted, graph.merge),
        "split": (merged, graph.split),
        "multicut": (merged, graph.cut),
        "undo of a merge": (merged_anew, undo),
        "undo of a split": (parted_anew, undo),
        "redo of a merge": (
            merge_undone,
            lambda: graph.cg.redo_operation("redoer", made["of"]),
        ),
    }


@pytest.mark.timeout(600)
@pytest.mark.parametrize("first", SHARES)
@pytest.mark.parametrize(
    "kind, mixed",
    [
        ("merge", False),
        ("merge", True),
        ("split", False),
        ("split", True),
        ("multicut", False),
        ("undo of a merge", False),
        ("undo of a split", False),
        ("redo of a merge", False),
    ],
)
def test_the_next_edit_finishes_one_that_died_after_any_number_of_rows(
    graph, monkeypatch, kind, mixed, first
):
    """
    Until then every supervoxel leads to the object as it was before the edit. Asked
    again, the edit finds it done: one message, of the edit that died, and none of its
    own. Also where an edit of an earlier version died, whose rows land in any order.
    """
    cg, rng, finished = graph.cg, np.random.default_rng([5, first]), 0
    ready, ask = _kinds(graph)[kind]
    for rows in count(first, len(SHARES)):
        ready()
        old, was_joined = set(graph.roots().values()), graph.joined()
        if _run(monkeypatch, cg.client, _after(rows, rng), ask, mixed) is not None:
            break
        died = last_operation(cg)
        if unfinished.has_ended(cg, died):
            graph.assert_whole(graph.landed(died))
            assert graph.joined() != was_joined and not mixed
            continue
        graph.assert_whole(old)
        graph.sent.clear()
        made = ask()
        assert graph.joined() != was_joined
        ((user, sent),) = graph.sent
        assert sent.operation_id == died and sent.new_lvl2_ids.size
        assert user == cg.client.read_log_entry(died)[0][_LOGS.UserID]
        now = set(graph.roots().values())
        assert set(sent.new_root_ids.tolist()) == now
        assert not made.new_lvl2_ids.size
        if "undo" not in kind:
            # An undo that finds nothing left to undo gives an empty result, as ever.
            assert made.operation_id == died
            assert set(made.new_root_ids.tolist()) == now
        graph.assert_finished(died, old)
        graph.assert_in_history(died, old)
        finished += 1
    assert finished > 2


@pytest.mark.timeout(600)
@pytest.mark.parametrize("first", SHARES)
@pytest.mark.parametrize("kind", ["merge", "split"])
def test_the_next_edit_finishes_one_whose_try_died_after_any_number_of_rows(
    graph, monkeypatch, kind, first
):
    """The try left every supervoxel leading to the object as it was, and what the next
    edit writes lies above the rows of the dead one and of the try."""
    cg, rng, finished = graph.cg, np.random.default_rng([6, first]), 0
    ready, ask = _kinds(graph)[kind]
    for rows in count(first, len(SHARES)):
        ready()
        old, died_at = set(graph.roots().values()), _after(rng.integers(12), rng)
        assert _run(monkeypatch, cg.client, died_at, ask) is None
        died = last_operation(cg)
        if _run(monkeypatch, cg.client, _after(rows, rng), ask) is not None:
            break
        if unfinished.has_ended(cg, died):
            graph.assert_whole(graph.landed(died))
            continue
        graph.assert_whole(old)
        graph.sent.clear()
        made = ask()
        ((_, sent),) = graph.sent
        assert sent.operation_id == made.operation_id == died
        assert set(sent.new_root_ids.tolist()) == set(graph.roots().values())
        graph.assert_finished(died, old)
        graph.assert_in_history(died, old)
        finished += 1
    assert finished > 2


def _of_layers(*layers: int):
    """The landing of a write's rows of these layers alone, a supervoxel's 1, a log's 0."""

    def layer(row) -> int:
        key = row.row_key
        return int(serializers.deserialize_uint64(key)) >> 56 if len(key) == 20 else 0

    return lambda rows, last: [row for row in rows if layer(row) in layers]


@pytest.mark.timeout(180)
def test_two_edits_that_died_side_by_side_are_each_finished(gen_graph, monkeypatch):
    """
    `a1` and `b1` touch. A merge of the object of `b1` dies with its new parents half in,
    then a split of `a1` from `a2`. The next edit of the one finishes the first; the next
    of the other finishes the second as of just before it, when `b1` still climbed to no
    root, though it does now:

        x=0     x=1     x=2     x=3     x=4
        a2 ──── a1 ┈┈┈┈ b1 ──── b2 ┈┈┈┈ c
    """
    places = {"a2": SV(), "a1": SV(x=1), "b1": SV(x=2), "b2": SV(x=3), "c": SV(x=4)}
    joined = [("a1", "a2", 0.5), ("b1", "b2", 0.5)]
    cg, sv = build_graph(gen_graph, n_layers=5, supervoxels=places, edges=joined)
    touching = [[sv["a1"], sv["b1"]], [sv["b2"], sv["c"]]]
    touching = np.array(touching, dtype=basetypes.NODE_ID)
    cg.mock_edges += Edges(*np.concatenate([touching, touching[:, ::-1]]).T)
    cg.publish_finished = lambda *_: None
    merge = partial(cg.add_edges, "merger", affinities=[0.3])
    split = partial(cg.remove_edges, "splitter", mincut=False)
    dying = partial(merge, [sv["b2"], sv["c"]])
    assert _run(monkeypatch, cg.client, _of_layers(1, 2), dying) is None
    dying = partial(split, source_ids=sv["a1"], sink_ids=sv["a2"])
    assert _run(monkeypatch, cg.client, _of_layers(0, 1), dying) is None
    split(source_ids=sv["b1"], sink_ids=sv["b2"])
    merge([sv["a1"], sv["b1"]])
    roots = {name: cg.get_root(one) for name, one in sv.items()}
    assert roots["a1"] == roots["b1"] and roots["b2"] == roots["c"]
    assert len({roots["a2"], roots["a1"], roots["b2"]}) == 3


@pytest.mark.timeout(180)
def test_a_finished_merge_is_undone_as_any(graph, monkeypatch):
    """By the edges it made active, found as of before it began."""
    ready, ask = _kinds(graph)["merge"]
    ready()
    time.sleep(0.1)
    landing = _after(9, np.random.default_rng(1))
    assert _run(monkeypatch, graph.cg.client, landing, ask) is None
    died = ask().operation_id
    assert graph.joined()
    graph.cg.undo_operation("undoer", died)
    assert not graph.joined()


@pytest.mark.timeout(180)
@pytest.mark.parametrize("edited", [False, True])
def test_a_half_whose_root_landed_alone_stays_closed(graph, monkeypatch, edited):
    """
    A split that died once the row of one of its two new roots was in: an edit on that
    half finishes it first, as one on the other does. An earlier version took such a half
    for whole, and the split run again would undo what it `edited` there.
    """
    cg, old = graph.cg, set(graph.roots().values())

    def one_root(rows, last):
        if not last:
            return None
        ids = [int(serializers.deserialize_uint64(row.row_key)) for row in rows]
        layers = [cg.get_chunk_layer(np.uint64(one)) for one in ids]
        new = next(i for i, at in zip(ids, layers) if at == 5 and i not in old)
        return [row for one, row in zip(ids, rows) if one == new]

    assert _run(monkeypatch, cg.client, one_root, graph.split) is None
    died = last_operation(cg)
    (landed,) = graph.landed(died)
    graph.assert_whole(old)
    half, other = "ab" if cg.get_root(graph.sv["a"]) == landed else "ba"
    if edited:
        with monkeypatch.context() as patch:
            patch.setattr(locks, "are_whole", unfinished.have_rows)
            graph.split(half, f"{half}1")
        before = cg.get_roots(graph.svs)
        for _ in range(2):
            why = f"{landed}.* changed since"
            graph.assert_refused(lambda: graph.split(other, f"{other}1"), died, why)
        assert np.array_equal(cg.get_roots(graph.svs), before) and not graph.sent
        assert not cg.client.read_node(np.uint64(landed), properties=_LOCK)
        return
    graph.split(half, f"{half}1")
    roots = graph.roots()
    assert landed not in roots.values() and len(set(roots.values())) == 3
    assert len(graph.sent) == 1
    graph.assert_finished(died, old)


@pytest.mark.timeout(180)
def test_one_process_finishes_a_dead_edit(graph, monkeypatch):
    """An edit that meets it meanwhile is refused, and so is another try at it."""
    cg, rng = graph.cg, np.random.default_rng(1)
    graph.split()
    assert _run(monkeypatch, cg.client, _after(6, rng), graph.merge) is None
    died, beside = last_operation(cg), copy.copy(cg)
    ends = np.array([graph.sv["a"], graph.sv["a1"]], dtype=np.uint64)

    def cut():
        beside.remove_edges("other", source_ids=ends[0], sink_ids=ends[1], mincut=False)

    def publish(user_id, result):
        graph.publish(user_id, result)
        monkeypatch.setattr(unfinished, "DEAD_AFTER", timedelta(minutes=20))
        with pytest.raises(LockingError, match="not finished writing"):
            cut()
        assert GraphEditOperation.finish(beside, died, graph.publish) is None

    cg.publish_finished = publish
    made = graph.merge()
    assert made.operation_id == died and len(graph.sent) == 1
    assert graph.joined()
    graph.assert_finished(died, set())


@pytest.mark.timeout(180)
@pytest.mark.parametrize("why", ["it may live", "no gate", "nobody to tell"])
def test_a_dead_edit_is_left_as_it_is(graph, monkeypatch, why):
    """While its process may live, where no edit is judged or repaired, and for an edit
    that has nobody to tell what was made of it."""
    cg, rng = graph.cg, np.random.default_rng(1)
    graph.split()
    assert _run(monkeypatch, cg.client, _after(0, rng), graph.merge) is None
    died, roots = last_operation(cg), graph.roots()
    if why == "it may live":
        monkeypatch.setattr(unfinished, "DEAD_AFTER", timedelta(minutes=20))
    if why == "no gate":
        monkeypatch.setattr(gate, "GATED", False)
    if why == "nobody to tell":
        cg.publish_finished = None
    with pytest.raises(LockingError, match="Could not acquire root lock"):
        graph.merge()
    if why == "it may live":
        assert GraphEditOperation.finish(cg, died, graph.publish) is None
    assert graph.roots() == roots and not graph.sent and not graph.logged
    assert not cg.client.read_node(died, properties=_LOCK)


@pytest.mark.timeout(180)
def test_a_dead_edit_that_split_supervoxels_is_not_run_again(graph, monkeypatch):
    """A second run would split them again; whoever meets it is told it is unfinished."""
    cg, rng = graph.cg, np.random.default_rng(1)
    graph.split()
    assert _run(monkeypatch, cg.client, _after(0, rng), graph.merge) is None
    died, roots = last_operation(cg), graph.roots()
    chunk = cg.get_chunk_id(cg.get_parent(graph.sv["a"]))
    with locks.IndefiniteL2ChunkLock(cg, [chunk], died):
        # Longer than a cell's time tells apart, as the writes of any split are.
        time.sleep(0.002)
    graph.assert_refused(graph.merge, died)
    assert graph.roots() == roots and not graph.sent
    assert not cg.client.read_node(died, properties=_LOCK)


@pytest.mark.timeout(180)
@pytest.mark.parametrize("sent", [False, True])
def test_no_root_opens_before_the_last_log_row(graph, monkeypatch, sent):
    """Every other row is in when the message is due: where it fails, or the process dies
    once it is `sent`, the objects stay closed, and the next try sends its own."""
    cg, rng, old = graph.cg, np.random.default_rng(1), set(graph.roots().values())
    assert _run(monkeypatch, cg.client, _after(9, rng), graph.split) is None
    died = last_operation(cg)

    def ends(user_id, result):
        if sent:
            graph.publish(user_id, result)
            raise Gone
        raise ConnectionError("no exchange")

    cg.publish_finished = ends
    if sent:
        with pytest.raises(Gone):
            graph.split()
    else:
        graph.assert_refused(graph.split, died, "no exchange")
    graph.assert_whole(old)
    with monkeypatch.context() as patch:
        # The locks of the dead edit are old, its last try is not.
        patch.setattr(unfinished, "claim", lambda cg, operation_id, row: False)
        graph.assert_refused(lambda: graph.split("a", "a1"), died)
    cg.publish_finished = graph.publish
    graph.split("a", "a1")
    assert len(graph.sent) == 1 + sent and not graph.joined()
    graph.assert_finished(died, old)


@pytest.mark.timeout(180)
def test_an_edit_that_died_taking_its_locks_is_dropped(graph, monkeypatch):
    """One of its two objects is locked, the other can have changed since: nothing of it
    is written, and both are open."""
    graph.split()
    cg, kind = graph.cg, type(graph.cg.client)

    def one_lock(self, root_ids, operation_id, **named):
        assert self.lock_root_indefinitely(root_ids[0], operation_id)
        raise Gone

    with monkeypatch.context() as patch:
        patch.setattr(kind, "lock_roots_indefinitely", one_lock)
        with pytest.raises(Gone):
            graph.merge()
    died = last_operation(cg)
    for half in ("a", "b"):
        graph.split(half, f"{half}1")
    assert not graph.sent and not graph.joined()
    assert _status(cg, died) == _LOGS.StatusCodes.CREATED.value
    assert _breaches(cg, np.unique(list(graph.roots().values()))) == []


@pytest.mark.timeout(180)
def test_a_root_an_edit_that_ended_left_locked_is_released(graph):
    """One its repair held beside its own objects, its process gone among the unlocks: the
    next edit on it lets it go, with nothing to finish."""
    made, cg = graph.split(), graph.cg
    beside = cg.get_root(graph.sv["a"])
    assert cg.client.lock_root_indefinitely(beside, made.operation_id)
    roots = graph.roots()
    again = GraphEditOperation.finish(cg, made.operation_id, graph.publish)
    assert set(again.new_root_ids.tolist()) == set(made.new_root_ids.tolist())
    assert graph.roots() == roots
    graph.split("a", "a1")
    assert not graph.sent
    assert not cg.client.read_node(made.operation_id, properties=_LOCK)


@pytest.mark.timeout(180)
def test_an_edit_that_goes_through_looks_for_no_dead_one(graph, monkeypatch):
    def looked(self):
        raise AssertionError("an edit that was not refused looked for a dead one")

    monkeypatch.setattr(GraphEditOperation, "_finish_dead", looked)
    for ready, ask in _kinds(graph).values():
        ready()
        ask()


def _each_dying_once(monkeypatch, module, mixed) -> list[np.uint64]:
    """Have each edit of the random graphs of `module` asked twice: the process of the
    first dies in its write, `mixed` or not, after a random number of rows. Returns those
    that died."""
    grown, died = module._random_graph, []

    def dying(gen_graph, rng):
        cg, objects = grown(gen_graph, rng)
        cg.publish_finished = lambda user_id, result: None

        def once(edit):
            def asked(*args, **named):
                landing = _after(rng.integers(30), rng)
                ask = partial(edit, *args, **named)
                made = _run(monkeypatch, cg.client, landing, ask, mixed)
                if made is not None:
                    return made
                operation_id = last_operation(cg)
                died.append(operation_id)
                if unfinished.has_ended(cg, operation_id):
                    new = _new_roots(cg, operation_id)
                    return GraphEditOperation.Result(operation_id, new, new, new)
                return edit(*args, **named)

            return asked

        cg.add_edges, cg.remove_edges = once(cg.add_edges), once(cg.remove_edges)
        return cg, objects

    monkeypatch.setattr(module, "_random_graph", dying)
    return died


@pytest.mark.timeout(600)
@pytest.mark.parametrize("seed, mixed", [(0, False), (1, True), (2, False), (3, True)])
def test_random_edits_that_each_die_once_make_the_objects_asked(
    gen_graph, monkeypatch, seed, mixed
):
    died = _each_dying_once(monkeypatch, test_random_edits, mixed)
    test_random_edits.test_random_edits_make_the_objects_asked_in_sound_trees(
        gen_graph, None, {}, seed
    )
    assert len(died) > 8


@pytest.mark.timeout(600)
@pytest.mark.parametrize("seed, mixed", [(2, False), (15, True), (23, False)])
def test_random_repairs_that_each_die_once_do_what_was_asked(
    gen_graph, no_dumps, monkeypatch, seed, mixed
):
    """Of edits that meet damage and write its repair with their own."""
    died = _each_dying_once(monkeypatch, test_random_repairs, mixed)
    test_random_repairs.test_random_edits_of_damaged_objects_do_what_was_asked(
        gen_graph, no_dumps, monkeypatch, seed
    )
    assert died


#: What the edits beside `c`-`d` do, one after another, to objects that touch `c`.
_BESIDE = ("merge", "undo", "merge", "split")


def _beside(row, first=lambda ask: ask()) -> list[dict]:
    """The trees over `a` and `b` after each of `_BESIDE`, the first made by `first`."""
    cg, seen, ids = row.server(), [], np.array(row.ends("ab"), dtype=np.uint64)
    one, other = row.ends("ab")
    for kind in _BESIDE:
        ask = {
            "merge": lambda: cg.add_edges("beside", [one, other], affinities=[0.3]),
            "undo": lambda: cg.undo_operation("beside", last_operation(cg)),
            "split": lambda: cg.remove_edges(
                "beside", source_ids=one, sink_ids=other, mincut=False
            ),
        }[kind]
        made = ask() if seen else first(ask)
        assert _breaches(cg, np.unique(made.new_root_ids)) == []
        seen.append(tree_shapes(cg, ids))
    return seen


@pytest.fixture
def every_edge_asked(monkeypatch) -> None:
    """The gate asks after every supervoxel edge of a node, as where the first ones it
    asks prove nothing: so an edit climbs into each object its own touches."""
    none = lambda self, nodes, *_: np.zeros(len(nodes), dtype=bool)
    monkeypatch.setattr(proof.Evidence, "met", none)


@pytest.fixture
def rows_of(gen_graph):
    """Eight objects in a row, each touching the next, in a graph of the name given; with
    `whole`, `c` and `d` are one."""

    def made(name: str, whole: bool = False) -> Objects:
        row = Objects(partial(gen_graph, graph_id=name), "abcdefgh")
        if whole:
            row.server().add_edges("user", row.ends("cd"), affinities=[0.3])
        return row

    return made


def _other_edit(row, whole: bool):
    """The edit of `c` and `d`: a split where they are `whole`, else a merge."""
    cg, (one, other) = row.server(), row.ends("cd")
    if whole:
        ends = dict(source_ids=one, sink_ids=other, mincut=False)
        return lambda: cg.remove_edges("other", **ends)
    return lambda: cg.add_edges("other", [one, other], affinities=[0.3])


@pytest.mark.timeout(300)
@pytest.mark.parametrize("whole", [False, True])
def test_edits_beside_a_dead_one_make_what_they_make_beside_a_whole_object(
    rows_of, monkeypatch, every_edge_asked, whole
):
    """However many rows of its write the dead one landed, and with nobody to finish it.
    The edge files join `b` to `c`, and no edit did."""
    expected = _beside(rows_of("whole", whole))
    for rows in count():
        row = rows_of(f"cut-{rows}", whole)
        landing = _after(rows, np.random.default_rng(rows))
        if _run(monkeypatch, row.cg.client, landing, _other_edit(row, whole)):
            break
        assert _beside(row) == expected and not row.sent, rows
    assert rows > 8


@pytest.mark.timeout(180)
def test_a_supervoxel_split_beside_a_dead_edit_tells_its_own_object_s_partners(
    rows_of, monkeypatch
):
    """However many rows the dead edit landed: `b`'s partners are `a`, of its object, and
    `c`, of the one that edit was writing."""
    for rows in count():
        row = rows_of(f"cut-{rows}")
        row.cg.add_edges("user", row.ends("ab"), affinities=[0.3])
        landing = _after(rows, np.random.default_rng(rows))
        made = _run(monkeypatch, row.cg.client, landing, _other_edit(row, False))
        cg, own, box = row.server(), row.root("b"), np.array([[0] * 3, [4096] * 3])
        found = _fetch_subgraph_for_edges(cg, own, box, None, get_profiler())
        roots = found[4]
        assert row.sv["c"] in roots, rows
        assert {one for one in roots if roots[one] == own} == set(row.ends("ab")), rows
        if made:
            break
    assert rows > 8


def _standing_still(monkeypatch, client, ask, some) -> Callable[[], None]:
    """Begin the edit `ask` makes, which stands still in its first write, once the rows
    that `some` parts from the others have landed; returns what lets it go on, and is back
    once it is made."""
    landed, go_on, made = threading.Event(), threading.Event(), []

    def paused():
        landed.set()
        assert go_on.wait(60)

    with monkeypatch.context() as patch:
        while_written(patch, client, paused, some=some)
        writer = threading.Thread(target=lambda: made.append(ask()))
        writer.start()
        assert landed.wait(60)

    def end():
        go_on.set()
        writer.join(60)
        assert len(made) == 1

    return end


@pytest.mark.timeout(300)
@pytest.mark.parametrize("ends", [False, True])
def test_edits_beside_one_that_writes_make_what_they_make_beside_a_whole_object(
    rows_of, monkeypatch, every_edge_asked, ends
):
    """
    With any part of its rows landed; and where it `ends` once the edit beside it met what
    it had yet to write, before that one asks who writes there. Both are made.
    """
    expected, met = _beside(rows_of("whole")), []
    for rows in range(1, 9):
        row, rng = rows_of(f"part-{rows}"), np.random.default_rng(rows)

        def some(its):
            order = rng.permutation(len(its))
            return [its[at] for at in order[:rows]], [its[at] for at in order[rows:]]

        other = _other_edit(row, False)
        end = _standing_still(monkeypatch, row.cg.client, other, some)

        def first(ask):
            with monkeypatch.context() as patch:
                if ends:
                    asked = lambda *_: (met.append(rows), end())
                    spy(patch, ChunkedGraph, "_last_whole", asked)
                return ask()

        try:
            assert _beside(row, first) == expected, rows
        finally:
            end()
        assert row.parts() == ["a", "b", "cd", *"efgh"]
        assert _breaches(row.cg, np.unique(row.cg.get_roots(row.ids))) == []
    assert bool(met) is ends


@pytest.mark.timeout(120)
def test_a_climb_that_breaks_at_one_write_after_another_ends_in_the_last_whole_tree(
    rows_of, monkeypatch
):
    """The first ends before the climb asks who writes there, and the next begins: by a
    clock ahead of storage's, as the reader's here, its rows are met too."""
    row = rows_of("two writes")
    cg, client = row.server(), row.cg.client
    own = serializers.serialize_uint64(row.sv["c"])
    halves = (True, False)
    some = lambda rows: [[r for r in rows if (r.row_key == own) is c] for c in halves]
    begun = [_standing_still(monkeypatch, client, _other_edit(row, False), some)]
    between = []

    def the_next_begins(*_):
        if len(begun) == 1:
            begun[0]()
            between.extend(row.cg.get_roots(row.ends("bc")).tolist())
            ask = lambda: row.server().add_edges("next", row.ends("ch"))
            begun.append(_standing_still(monkeypatch, client, ask, some))

    spy(monkeypatch, ChunkedGraph, "_last_whole", the_next_begins)
    ahead = datetime.now(timezone.utc) + timedelta(minutes=1)
    with request_scope(cg):
        roots = cg.get_roots_beside_writes(row.ends("bc"), time_stamp=ahead)
    begun[1]()
    assert roots.tolist() == between and len(set(between)) == 2
    assert row.parts() == ["a", "b", "cdh", *"efg"]


@pytest.mark.timeout(120)
def test_a_climb_that_breaks_twice_at_one_place_is_made_once_more(rows_of, monkeypatch):
    """Nobody is said to write there, and no write ended since the last look: that climb
    raises of damage, and is right where the rows it lacked have landed meanwhile."""
    row = rows_of("late rows")
    cg, own = row.server(), serializers.serialize_uint64(row.sv["c"])
    halves = (True, False)
    some = lambda rows: [[r for r in rows if (r.row_key == own) is c] for c in halves]
    edit = _other_edit(row, False)
    end = _standing_still(monkeypatch, row.cg.client, edit, some)
    looks, to_zero = [], []
    nobody = lambda _, roots, *__: np.zeros(len(roots), dtype=bool)
    monkeypatch.setattr(chunkedgraph, "are_open", nobody)

    def forgets(*_):
        looks.append(len(looks))
        if len(looks) == 2:
            end()

    def climbs(asker, *_, fail_to_zero=False, **__):
        if asker is cg:
            to_zero.append(fail_to_zero)

    spy(monkeypatch, chunkedgraph, "forget", forgets)
    spy(monkeypatch, ChunkedGraph, "get_roots", climbs)
    ahead = datetime.now(timezone.utc) + timedelta(minutes=1)
    with request_scope(cg):
        roots = cg.get_roots_beside_writes(row.ends("bc"), time_stamp=ahead)
    # The last alone is asked to raise.
    *before, last = to_zero
    assert looks == [0, 1] and all(before) and not last
    assert roots.tolist() == row.cg.get_roots(row.ends("bc")).tolist()
    assert row.parts() == ["a", "b", "cd", *"efgh"]


@pytest.mark.timeout(60)
def test_a_lock_whose_edit_has_logged_no_time_tells_of_no_write(rows_of):
    """It gives what it writes that time, and logs it first."""
    row, now = rows_of("a lock alone"), datetime.now(timezone.utc)
    cg, root = row.cg, np.array([row.cg.get_root(row.sv["c"])])
    write_cell(cg, root[0], _LOCK, np.uint64(99))
    assert not unfinished.has_ended(cg, np.uint64(99))
    assert unfinished.are_open(cg, root, np.array([now]), now).tolist() == [False]


@pytest.mark.timeout(120)
@pytest.mark.parametrize("where", ["own", "beside", "beside a dead one, and older"])
def test_a_parent_with_no_row_that_no_open_edit_explains_fails_the_edit(
    rows_of, monkeypatch, every_edge_asked, where
):
    """In the edit's own object or in one that touches it, where the edit asks after that,
    also where an edit that died in its write holds that one, but began later than the
    parent was written."""
    row = rows_of("damaged")
    cg, column = row.server(), attributes.Hierarchy.Parent
    cg.add_edges("user", row.ends("ab"), affinities=[0.3])
    lost, when = row.sv["a" if where == "own" else "c"], None
    if "dead" in where:
        landing = _after(0, np.random.default_rng(1))
        assert _run(monkeypatch, cg.client, landing, _other_edit(row, False)) is None
        (log,) = cg.client.read_log_entries([last_operation(cg)]).values()
        when = log["timestamp"] - timedelta(seconds=1)
    gone = cg.id_client.create_node_id(cg.get_parent_chunk_id(lost))
    write_cell(cg, lost, column, gone, when)
    before = cg.get_whole_roots(row.ids)
    with pytest.raises(Exception):
        cg.add_edges("user", row.ends("bh"), affinities=[0.3])
    log, _ = cg.client.read_log_entry(last_operation(cg))
    assert "KeyError" in log[_LOGS.OperationException]
    assert np.array_equal(cg.get_whole_roots(row.ids), before)


@pytest.mark.timeout(120)
def test_an_edit_beside_a_broken_object_it_need_not_ask_of_is_made(rows_of):
    """The edge from `b` to `c`, whose parent has no row, proves no cross edge of `b`."""
    row = rows_of("damaged beside")
    cg = row.server()
    gone = cg.id_client.create_node_id(cg.get_parent_chunk_id(row.sv["c"]))
    write_cell(cg, row.sv["c"], attributes.Hierarchy.Parent, gone)
    cg.add_edges("user", row.ends("ab"), affinities=[0.3])
    assert row.root("a") == row.root("b") != 0
    assert cg.get_parent(row.sv["c"]) == gone
