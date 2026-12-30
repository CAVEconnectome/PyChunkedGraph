"""
Edits that meet a busy object: each waits for its turn, merges that wait go as one edit,
each request gets an answer of its own, and an edit that meets nobody knows nothing of it.
"""

import copy
import threading
import time
from collections import Counter
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from functools import partial, wraps
from itertools import count

import numpy as np
import pytest
from kvdbclient.base import OPERATION_IDS_END

from ...helpers import SV, build_graph, spy, while_written, write_cell
from ....graph import attributes, basetypes, operation, serializers, types
from ....graph import waiting_edits
from ....graph.cache import request_scope
from ....graph.edits import locks, unfinished
from ....graph.edits.repair.exceptions import DamagedHierarchy
from ....graph.exceptions import LockingError, PreconditionError
from ....graph.operation import GraphEditOperation, MergeOperation
from ....graph.segmenthistory import SegmentHistory
from ....graph.waiting_edits.combined import CombinedMergeOperation
from ....graph.waiting_edits.locked import Taken, Waiters
from ....graph.waiting_edits.waiting import _Waiting
from ..edits import test_dead_edits as dead_edits
from ..edits import test_random_edits as random_edits
from .helpers import SHORT, Objects, lease

_LOGS, _LOCKS = attributes.OperationLogs, attributes.Concurrency
_CODES = _LOGS.StatusCodes
#: An operation no edit of these tests is.
_ANOTHER = np.uint64(2**55)


@pytest.fixture(autouse=True)
def _soon(monkeypatch, no_dumps):
    """An edit that waits looks every few milliseconds, and nothing is dumped."""
    monkeypatch.setattr(waiting_edits.waiting, "LOOK_S", 0.01)


def look(one: _Waiting) -> GraphEditOperation.Result | None:
    """One look of an edit that waits, in its request's own scope."""
    with request_scope(one.cg):
        return one._look()


@contextmanager
def held(row: Objects, *names: str):
    """Another edit holds these objects."""
    roots = [row.root(name) for name in names]
    for root in roots:
        assert row.cg.client.lock_root_indefinitely(root, _ANOTHER)
    try:
        yield
    finally:
        for root in roots:
            row.cg.client.unlock_indefinitely_locked_root(root, _ANOTHER)


class _Request(threading.Thread):
    """One request's edit, on a server of its own."""

    def __init__(self, ask) -> None:
        super().__init__(daemon=True)
        self.ask, self.made, self.raised = ask, None, None
        self.start()

    def run(self) -> None:
        try:
            self.made = self.ask()
        except Exception as error:
            self.raised = error

    def answer(self) -> GraphEditOperation.Result:
        self.join(60)
        assert not self.is_alive()
        if self.raised is not None:
            raise self.raised
        return self.made


def _until_waiting(row: Objects, number: int) -> None:
    """Return once so many merges wait."""
    for _ in range(3000):
        if len(row.waiters()) == number:
            return
        time.sleep(0.01)
    raise AssertionError(f"no {number} merges wait")


@pytest.mark.timeout(120)
@pytest.mark.parametrize("kind", ["merge", "split", "undo", "redo", "a script's merge"])
def test_an_edit_waits_until_its_object_is_let_go(row, kind):
    """It is refused nothing, its new roots its own."""
    cg, a, b = row.server(), row.sv["a"], row.sv["b"]
    ends = dict(source_ids=a, sink_ids=b, mincut=False)
    if kind == "a script's merge":
        cg.publish_finished = None
    if kind != "merge" and "script" not in kind:
        made = cg.add_edges("user", [a, b], affinities=[0.3])
    if kind == "redo":
        time.sleep(0.1)
        cg.undo_operation("user", made.operation_id)
    ask = {
        "split": lambda: cg.remove_edges("user", **ends),
        "undo": lambda: cg.undo_operation("user", made.operation_id),
        "redo": lambda: cg.redo_operation("user", made.operation_id),
    }.get(kind, lambda: cg.add_edges("user", [a, b], affinities=[0.3]))
    joined = "ab" in row.parts()
    with held(row, "a"):
        request = _Request(ask)
        time.sleep(0.3)
        assert request.is_alive() and joined is ("ab" in row.parts())
    result = request.answer()
    assert joined is not ("ab" in row.parts())
    assert set(result.new_root_ids.tolist()) == {int(row.root("a")), int(row.root("b"))}
    assert row.log(result.operation_id)[_LOGS.Status] == _CODES.SUCCESS.value
    assert result.new_lvl2_ids.size and not row.sent
    row.assert_sound()


@pytest.mark.timeout(120)
def test_an_edit_follows_an_object_other_edits_replace(row):
    """The object it waits for is another by the time it is let go."""
    cg = row.server()
    with held(row, "c"):
        request = _Request(lambda: row.server().add_edges("w", row.ends("bc")))
        _until_waiting(row, 1)
        for pair in ("ab", "de"):
            cg.add_edges("user", row.ends(pair))
    assert request.answer().new_root_ids.tolist() == [row.root("a")]
    assert row.parts() == ["abc", "de", "f"]
    row.assert_sound()


@pytest.mark.timeout(120)
def test_a_look_ends_when_its_object_is_replaced_as_often_as_it_climbs(
    row, monkeypatch
):
    """The next one follows it."""
    late, others, climb = row.waiting("ab"), iter(["bc", "cd"]), _Waiting._climb

    def then_replaced(self):
        climb(self)
        row.server().add_edges("another", row.ends(next(others)))

    with monkeypatch.context() as patch:
        patch.setattr(_Waiting, "_climb", then_replaced)
        assert look(late) is None and not list(others)
    assert row.parts() == ["a", "bcd", "e", "f"]
    assert look(late).new_root_ids.tolist() == [row.root("d")]
    assert row.parts()[0] == "abcd"
    row.assert_sound()


@pytest.mark.timeout(120)
@pytest.mark.parametrize("kind", ["merge", "split"])
def test_an_edit_that_gets_no_turn_gives_up(row, monkeypatch, kind):
    """With what it was refused, its object as it was. A merge's log row says it failed,
    and no other takes it along any more; a split leaves none."""
    monkeypatch.setattr(waiting_edits.waiting, "WAIT_S", 0.3)
    cg, a, b = row.server(), row.sv["a"], row.sv["b"]
    if kind == "split":
        cg.add_edges("user", [a, b])
    before, parts = set(cg.client.read_log_entries()), row.parts()
    ask = {
        "merge": lambda: cg.add_edges("late", [a, b]),
        "split": lambda: cg.remove_edges(
            "late", source_ids=a, sink_ids=b, mincut=False
        ),
    }[kind]
    with held(row, "a"):
        with pytest.raises(LockingError, match="^Could not acquire root lock$") as told:
            ask()
    logged = cg.client.read_log_entries().items()
    logged = {one: log for one, log in logged if one not in before}
    assert len(logged) == (kind == "merge") and row.parts() == parts
    assert [told.value.operation_id] == (list(logged) or [None])
    for log in logged.values():
        assert log[_LOGS.Status] == _CODES.EXCEPTION.value
        assert log[_LOGS.UserID] == "late" and _LOGS.CombinedOperationID not in log
        assert "Could not acquire root lock" in log[_LOGS.OperationException]
        assert _LOGS.OperationTimeStamp not in log
    assert look(row.waiting("bc")).new_root_ids.tolist() == [row.root("c")]
    assert "a" in row.parts() or kind == "split"
    row.assert_sound()


@pytest.mark.timeout(60)
def test_a_merge_of_one_object_is_refused_while_another_edits_it(row):
    """At once and with its row in the log, as where nobody does; one that adds an edge
    within an object waits for its turn."""
    root = row.cg.add_edges("user", row.ends("ab")).new_root_ids[0]
    cg, before = row.server(), set(row.cg.client.read_log_entries())
    words, began = "must belong to different objects", time.monotonic()
    with held(row, "a"):
        for asked in (cg, copy.copy(row.cg)):
            with pytest.raises(PreconditionError, match=words) as refused:
                asked.add_edges("late", row.ends("ba"), source_coords=[[1, 2, 3]])
            log = row.log(refused.value.operation_id)
            assert log[_LOGS.UserID] == "late"
            assert log[_LOGS.Status] == _CODES.CREATED.value
            assert log[_LOGS.AddedEdge].tolist() == [row.ends("ba")]
            assert log[_LOGS.SourceCoordinate].tolist() == [[1, 2, 3]]
            assert f"{row.sv['a']}: {root}" in str(refused.value)
        assert time.monotonic() - began < waiting_edits.waiting.WAIT_S / 2
        inside = dict(allow_same_segment_merge=True)
        request = _Request(lambda: cg.add_edges("late", row.ends("ab"), **inside))
        time.sleep(1)
        assert request.is_alive()
    assert request.answer().new_root_ids.size == 1
    assert len(set(row.cg.client.read_log_entries()) - before) == 3
    row.assert_sound()


@pytest.mark.timeout(120)
@pytest.mark.parametrize("told", ["made", "refused"])
def test_the_history_is_whole_when_the_first_to_ask_is_the_last_to_be_told(row, told):
    """Its number is the lowest and its time the latest of the graph's first edits, which
    are told in the order they were made."""
    first, made = row.waiting("ab"), []
    for pair in ("cd", "bc"):
        made.append(row.cg.add_edges("user", row.ends(pair)).operation_id)
        time.sleep(0.6)
    if told == "made":
        made.append(look(first).operation_id)
    else:
        assert first._withdraw()
    history = SegmentHistory(row.cg, row.root("b")).tabular_changelog()
    assert history["operation_id"].tolist() == made


@pytest.mark.timeout(120)
def test_merges_that_wait_go_as_one_edit(row, monkeypatch):
    """Each request is told its own number and the one new root, one message is sent for
    all and one line logged; the two whose objects are one by then are told so."""
    lines = []
    for module in (operation, waiting_edits.combined):
        monkeypatch.setattr(module.logger, "note", lines.append)
    asked = ["ab", "bc", "cd", "de", "ae", "ca"]
    with held(row, *"abcde"):
        requests = []
        for number, pair in enumerate(asked, 1):
            ask = lambda cg=row.server(), pair=pair: cg.add_edges(pair, row.ends(pair))
            requests.append(_Request(ask))
            _until_waiting(row, number)
        old = {int(row.root(one)) for one in "abcde"}
    answers, refused = {}, []
    for pair, request in zip(asked, requests):
        try:
            answers[pair] = request.answer()
        except PreconditionError as error:
            refused.append(str(error))
    root = row.root("a")
    assert row.parts() == ["abcde", "f"] and len(answers) == 4 and len(refused) == 2
    assert all("must belong to different objects" in said for said in refused)
    row.assert_sound()
    row.assert_history(*(one.operation_id for one in answers.values()))
    assert all(one.new_root_ids.size == 1 for one in answers.values())
    logs = {pair: row.log(one.operation_id) for pair, one in answers.items()}
    for pair, log in logs.items():
        assert log[_LOGS.UserID] == pair and log[_LOGS.Status] == _CODES.SUCCESS.value

    # A look taken as the locks are let go one by one can find fewer objects free.
    if len(lines) == 1:
        assert {one.new_root_ids[0] for one in answers.values()} == {root}
        assert not any(one.new_lvl2_ids.size for one in answers.values())
        ((user, made),) = row.sent
        assert made.new_lvl2_ids.size and set(made.old_root_ids.tolist()) == old
        combined = {log[_LOGS.CombinedOperationID] for log in logs.values()}
        assert combined == {made.operation_id}
        ids = row.log(made.operation_id)[_LOGS.IndividualOperationIDs].tolist()
        assert sorted(ids) == sorted(one.operation_id for one in answers.values())
        leading = next(pair for pair in answers if answers[pair].operation_id == ids[0])
        assert user == leading
        assert lines[0].split()[2] == f"({','.join(map(str, ids))})"


@pytest.mark.timeout(120)
def test_a_merge_takes_along_what_links_up_with_it_and_can_be_held(row):
    """Not one of objects apart from its own, nor one another edit holds an object of, nor
    one that links up through such a one alone; each is then made at its own turn."""
    waiting = {pair: row.waiting(pair) for pair in ("ab", "bc", "cd", "ef")}
    with held(row, "c"):
        # None can go with it: it is made as itself, and its own message is its to send.
        made = look(waiting["ab"])
        assert made.operation_id == waiting["ab"].operation_id
        assert made.new_lvl2_ids.size and row.parts()[0] == "ab" and not row.sent
        assert _LOGS.CombinedOperationID not in row.log(made.operation_id)
        assert look(waiting["bc"]) is None and look(waiting["cd"]) is None
    assert look(waiting["bc"]) is not None and row.parts() == ["abcd", "e", "f"]
    assert look(waiting["cd"]).new_root_ids.tolist() == [row.root("a")]
    assert look(waiting["ef"]).new_root_ids.tolist() == [row.root("e")]
    assert len(row.sent) == 1
    row.assert_sound()


@pytest.mark.timeout(120)
def test_sets_of_merges_with_no_object_in_common_go_at_once(row, monkeypatch):
    """Each set as one edit of its own: that of the second begins and ends while that of
    the first runs, and neither holds or lists a merge of the other."""
    first = [row.waiting(pair) for pair in ("ab", "bc")]
    second = [row.waiting(pair) for pair in ("de", "ef")]
    write = CombinedMergeOperation._write

    def meanwhile(self, *args):
        monkeypatch.setattr(CombinedMergeOperation, "_write", write)
        assert look(second[0]).new_root_ids.tolist() == [row.root("d")]
        assert row.parts() == ["a", "b", "c", "def"]
        return write(self, *args)

    monkeypatch.setattr(CombinedMergeOperation, "_write", meanwhile)
    assert look(first[0]).new_root_ids.tolist() == [row.root("a")]
    assert row.parts() == ["abc", "def"] and len(row.sent) == 2
    sets = [sorted(one.operation_id for one in its) for its in (first, second)]
    assert sorted(map(sorted, row.combined().values())) == sorted(sets)
    for its, name in ((first, "a"), (second, "d")):
        assert look(its[1]).new_root_ids.tolist() == [row.root(name)]
    row.assert_sound()


@pytest.mark.timeout(120)
@pytest.mark.parametrize("asked", ["before either goes", "as both run"])
def test_a_merge_between_two_sets_joins_them(row, monkeypatch, asked):
    """Asked before, it makes them one set, which goes as one edit; asked as both run, it
    waits for both, and joins what they made."""
    sets = [[row.waiting(pair) for pair in its] for its in (("ab", "bc"), ("de", "ef"))]
    first, second = sets
    write, running, between = CombinedMergeOperation._write, [], []

    def as_both_run(self, *args):
        running.append(self)
        if len(running) == 1:
            assert look(second[0]) is not None
        elif asked == "as both run":
            between.append(row.waiting("cd"))
            assert look(between[0]) is None
        return write(self, *args)

    if asked == "before either goes":
        between.append(row.waiting("cd"))
        listed = [[one.operation_id for one in (*first, *second, *between)]]
    else:
        monkeypatch.setattr(CombinedMergeOperation, "_write", as_both_run)
        listed = [[one.operation_id for one in its] for its in sets]
    assert look(first[0]) is not None and len(row.sent) == len(listed)
    assert row.parts() == (["abcdef"] if len(listed) == 1 else ["abc", "def"])
    for its, name in zip(sets, "ad"):
        assert look(its[1]).new_root_ids.tolist() == [row.root(name)]
    made = look(between[0])
    assert made.new_root_ids.tolist() == [row.root("a")] and row.parts() == ["abcdef"]
    assert sorted(map(sorted, row.combined().values())) == sorted(map(sorted, listed))
    row.assert_sound()
    row.assert_history(*(one.operation_id for one in (*first, *second, *between)))


@pytest.mark.timeout(120)
def test_two_merges_of_a_set_that_start_at_once_each_go_alone(row, monkeypatch):
    """Each holds an object of the one between them, so neither takes that one along: it
    waits for both, and joins what they made."""
    first, between, last = (row.waiting(pair) for pair in ("ab", "bc", "cd"))
    steps, hold = threading.Barrier(3, timeout=60), Taken.hold_free

    def in_step(self, root_ids):
        got = hold(self, root_ids)
        steps.wait()
        return got

    with monkeypatch.context() as patch:
        patch.setattr(Taken, "hold_free", in_step)
        leaders = [_Request(lambda one=one: look(one)) for one in (first, last)]
        # Each holds its own two objects by here, and asks for the others' next.
        steps.wait()
        assert look(between) is None
        steps.wait()
        made = [one.answer().new_root_ids.tolist() for one in leaders]
    assert made == [[row.root("a")], [row.root("c")]]
    assert row.parts() == ["ab", "cd", "e", "f"]
    assert look(between).new_root_ids.tolist() == [row.root("a")]
    assert row.parts()[0] == "abcd" and not row.combined() and not row.sent
    row.assert_sound()


def _ids(scheme: str) -> Callable[[], np.uint64]:
    """A maker of operation IDs that rise with no time: at random, or each below the one
    before."""
    end = int(OPERATION_IDS_END)
    if scheme == "backwards":
        return map(np.uint64, count(end - 1, -7)).__next__
    rng, given = np.random.default_rng(3), set()

    def one() -> np.uint64:
        while (new := int(rng.integers(1, end))) in given:
            pass
        given.add(new)
        return np.uint64(new)

    return one


@pytest.mark.timeout(120)
@pytest.mark.parametrize("scheme", ["random", "backwards"])
def test_merges_find_each_other_whatever_their_ids(row, monkeypatch, scheme):
    monkeypatch.setattr(row.cg.id_client, "create_operation_id", _ids(scheme))
    waiting = {pair: row.waiting(pair, pair) for pair in ("de", "ab", "cd", "bc")}
    made = {pair: look(one) for pair, one in waiting.items()}
    assert row.parts() == ["abcde", "f"] and len(row.sent) == 1
    ((combined, listed),) = row.combined().items()
    assert sorted(listed) == sorted(one.operation_id for one in waiting.values())
    for pair, one in waiting.items():
        assert made[pair].operation_id == one.operation_id
        assert made[pair].new_root_ids.tolist() == [row.root("a")]
        log = row.log(one.operation_id)
        assert log[_LOGS.UserID] == pair and log[_LOGS.CombinedOperationID] == combined
    row.assert_sound()


@pytest.mark.timeout(120)
def test_a_merge_that_others_could_not_find_does_not_wait(row, monkeypatch):
    """One whose ID lies among those of nodes, where nobody looks for who waits."""
    past = row.cg.get_chunk_id(layer=1, x=0, y=0, z=0)
    ids = iter([past, past - np.uint64(1)])
    monkeypatch.setattr(row.cg.id_client, "create_operation_id", ids.__next__)
    with pytest.raises(RuntimeError, match=f"^Operation {past} has an ID that is"):
        row.waiting("ab")
    assert not row.cg.client.read_node(past, properties=_LOGS.Status)
    row.waiting("bc")
    assert row.waiters() == {past - np.uint64(1)}


@pytest.mark.timeout(300)
def test_however_many_wait_on_objects_that_link_up_go_as_one_edit(gen_graph):
    names = [f"{at}" for at in range(61)]
    row = Objects(gen_graph, names)
    waiting = [row.waiting(("0", name)) for name in names[1:]]
    assert look(waiting[30]).new_root_ids.tolist() == [row.root("0")]
    assert row.parts() == ["".join(names)] and len(row.sent) == 1
    ((_, listed),) = row.combined().items()
    assert len(listed) == 60 and all(look(one) for one in waiting[:30] + waiting[31:])
    row.assert_sound()


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "asked", [dict(alone=True), dict(allow_same_segment_merge=True), dict(publish=None)]
)
def test_a_merge_that_is_to_go_alone_is_never_taken_along(row, asked):
    """Nor does it take any: it leaves no row that says it waits."""
    other, cg = row.waiting("ab"), row.server()
    if "publish" in asked:
        cg.publish_finished = None
    named = {key: value for key, value in asked.items() if key != "publish"}
    with held(row, "c"):
        request = _Request(lambda: cg.add_edges("alone", row.ends("bc"), **named))
        time.sleep(0.2)
        _until_waiting(row, 1)
        assert look(other).new_root_ids.tolist() == [row.root("a")]
        assert row.parts()[0] == "ab" and request.is_alive()
    made = request.answer()
    assert made.new_lvl2_ids.size and row.parts()[0] == "abc"
    assert _LOGS.CombinedOperationID not in row.log(made.operation_id)


# The orders two servers' steps can come in: a merge is made once, by one of them, and its
# person is told what became of it.


@pytest.mark.timeout(120)
@pytest.mark.parametrize("step", ["_lead", "_go_alone"])
def test_a_merge_another_makes_as_it_takes_its_turn_is_made_once(
    row, monkeypatch, step
):
    """It saw its objects free; by its lock the other had made it and let go."""
    late, leader = row.waiting("ab"), row.waiting("bc")
    found = Waiters.found

    def seen(self, reader):
        """With `_go_alone` the late one finds nobody else that waits."""
        others = found(self, reader)
        return [] if step == "_go_alone" and reader == late.operation_id else others

    monkeypatch.setattr(Waiters, "found", seen)
    take = getattr(late, step)
    monkeypatch.setattr(
        late, step, lambda *rest: look(leader) and take(*rest), raising=False
    )
    assert look(late) is None and row.parts()[0] == "abc"
    monkeypatch.undo()
    made = look(late)
    assert made.operation_id == late.operation_id and not made.new_lvl2_ids.size
    assert made.new_root_ids.tolist() == [row.root("a")]
    log, ((_, sent),) = row.log(late.operation_id), row.sent
    assert log[_LOGS.CombinedOperationID] == sent.operation_id
    assert log[_LOGS.Status] == _CODES.SUCCESS.value
    row.assert_sound()
    row.assert_history(late.operation_id, leader.operation_id)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("kind", ["merge", "split"])
def test_an_edit_whose_object_is_replaced_as_it_locks_it_looks_again(
    row, monkeypatch, kind
):
    """By a storage that gives the lock on a replaced root all the same: the edit would
    build on a tree that lives no more."""
    if kind == "merge":
        late = row.waiting("bc")
    else:
        row.cg.add_edges("user", row.ends("ab"))
        ends = dict(removed_edges=[row.ends("ab")])
        split = operation.SplitOperation(row.server(), user_id="user", **ends)
        late = _Waiting(split, LockingError("Could not acquire root lock"), alone=True)
    enter = locks.RootLock.__enter__

    def replaced_meanwhile(self):
        with monkeypatch.context() as patch:
            patch.setattr(locks.RootLock, "__enter__", enter)
            row.cg.add_edges(
                "other", row.ends("cd") if kind == "merge" else row.ends("bc")
            )
        self.locked_root_ids, self.lock_acquired = self.root_ids, True
        return self

    with monkeypatch.context() as patch:
        patch.setattr(locks.RootLock, "__enter__", replaced_meanwhile)
        assert look(late) is None
    assert row.parts()[:2] == (["a", "b"] if kind == "merge" else ["abc", "d"])
    assert look(late).new_root_ids.size == (1 if kind == "merge" else 2)
    row.assert_sound()


def _supervoxels_first(row: Objects) -> Callable[[list], tuple[list, list]]:
    """Parts the rows of a write in two: with those of the supervoxels in alone, these
    lead to nodes that have no row."""
    keys = {serializers.serialize_uint64(one) for one in row.ids}

    def parted(rows):
        low = [one for one in rows if one.row_key in keys]
        return low, [one for one in rows if one.row_key not in keys]

    return parted


@pytest.mark.timeout(120)
@pytest.mark.parametrize("by_then", ["half in", "ended"])
@pytest.mark.parametrize("kind", ["merge", "split"])
def test_an_edit_whose_object_is_half_written_as_it_looks_it_up_looks_again(
    row, monkeypatch, kind, by_then
):
    """
    Another edit takes the object once a look saw it free, and the run climbs from a
    supervoxel to a node whose own row is not in yet. By the time it asks who holds its
    object that write is still half in, or has ended.
    """
    if kind == "merge":
        late, others = row.waiting("bc"), row.ends("cd")
    else:
        row.cg.add_edges("user", row.ends("ab"))
        ends = dict(removed_edges=[row.ends("ab")])
        split = operation.SplitOperation(row.server(), user_id="user", **ends)
        late = _Waiting(split, LockingError("Could not acquire root lock"), alone=True)
        others = row.ends("bc")
    with held(row, "b"):
        # From here on it knows its roots, and climbs no more before its run does.
        assert look(late) is None
    execute, came = GraphEditOperation.execute, []

    def amid_another_s_write(act):
        with monkeypatch.context() as patch:
            while_written(patch, row.cg.client, act, some=_supervoxels_first(row))
            row.cg.add_edges("other", others)

    def runs():
        came.append(_Waiting._go_alone(late))

    def reads(**named):
        with pytest.raises(KeyError) as raised:
            execute(late.edit, **named)
        came.append(raised.value)

    def go():
        amid_another_s_write(runs)
        return came[0]

    def read_half(edit, **named):
        if edit is not late.edit:
            return execute(edit, **named)
        amid_another_s_write(partial(reads, **named))
        raise came[0]

    with monkeypatch.context() as patch:
        if by_then == "half in":
            patch.setattr(late, "_go_alone", go, raising=False)
        else:
            patch.setattr(GraphEditOperation, "execute", read_half)
        assert look(late) is None and len(came) == 1
    assert look(late).new_root_ids.size == (1 if kind == "merge" else 2)
    row.assert_sound()


@pytest.mark.timeout(120)
def test_an_edit_waits_for_one_that_died_before_its_roots_had_rows(row, monkeypatch):
    """The supervoxels lead to the ID of a root with no row, on which nobody's lock can
    be seen. Amid the write of whoever finishes that edit they lead to half a tree."""
    dead = partial(row.cg.add_edges, "dead", row.ends("ab"))
    no_root = lambda rows, last: [] if last else None
    assert dead_edits._run(monkeypatch, row.cg.client, no_root, dead) is None
    late, looks = row.waiting("bc"), []
    assert look(late) is None
    with monkeypatch.context() as patch:
        patch.setattr(unfinished, "DEAD_AFTER", timedelta(0))
        act, half = lambda: looks.append(look(late)), _supervoxels_first(row)
        while_written(patch, row.cg.client, act, some=half)
        finished = row.server().add_edges("next", row.ends("ab"))
    assert looks == [None] and row.parts()[0] == "ab"
    assert look(late).new_root_ids.tolist() == [row.root("a")]
    row.assert_sound(finished.operation_id)


@pytest.mark.timeout(120)
def test_an_edit_no_look_can_mend_is_refused_at_once(row, monkeypatch):
    """Nobody writes its object, so what its run raises as it looks it up is so."""
    late = row.waiting("ab")
    unread = _raising(KeyError("no parent"))
    monkeypatch.setattr(MergeOperation, "_update_root_ids", unread)
    with pytest.raises(KeyError, match="no parent"):
        look(late)


@pytest.mark.timeout(120)
def test_a_merge_given_up_as_another_takes_it_along_is_not_made(row, monkeypatch):
    """The other had read that it waits; the claim it then makes on it is none."""
    late, leader = row.waiting("ab"), row.waiting("bc")
    claim, given_up = Waiters.claim, []

    def given_up_first(self, merges, by):
        merges = list(merges)
        if late.operation_id in merges:
            given_up.append(late._withdraw())
        return claim(self, merges, by)

    monkeypatch.setattr(Waiters, "claim", given_up_first)
    made = look(leader)
    assert given_up == [True] and made.operation_id == leader.operation_id
    assert made.new_lvl2_ids.size and row.parts() == ["a", "bc", "d", "e", "f"]
    log = row.log(late.operation_id)
    assert log[_LOGS.Status] == _CODES.EXCEPTION.value
    assert _LOGS.CombinedOperationID not in log
    row.assert_sound()


@pytest.mark.timeout(120)
@pytest.mark.parametrize("at", ["_to_activate", "_ending", "between its writes"])
def test_a_merge_is_not_given_up_while_another_makes_it(row, monkeypatch, at):
    """Neither as that one runs nor as it writes, its own time over or not."""
    late, leader = row.waiting("ab"), row.waiting("bc")
    late.since -= 1000
    given_up = []

    def meanwhile(*_):
        given_up.append(late._withdraw())
        assert look(late) is None and time.monotonic() - late.since < 5

    if at == "between its writes":
        while_written(monkeypatch, row.cg.client, meanwhile)
    else:
        spy(monkeypatch, CombinedMergeOperation, at, meanwhile)
    assert look(leader).new_root_ids.tolist() == [row.root("a")]
    assert given_up == [False] and not late._withdraw()
    assert look(late).new_root_ids.tolist() == [row.root("a")]
    row.assert_sound()


@pytest.mark.timeout(60)
def test_what_was_read_before_a_lock_took_its_objects_is_read_again(
    gen_graph, monkeypatch
):
    """An object can have been read while the edit before it still wrote it: a combined
    edit asks storage again for all it reads once it holds the objects."""
    cg, sv = build_graph(
        gen_graph,
        n_layers=3,
        supervoxels={"a": SV(), "b": SV(x=1)},
        edges=[("a", "b", 0.5)],
    )
    svs, seen = np.array(list(sv.values()), dtype=np.uint64), []
    spy(monkeypatch, type(cg.client), "read_nodes", lambda *_, **__: seen.append(1))
    with request_scope(cg):
        taken = Taken(cg, cg.id_client.create_operation_id())
        assert taken.hold_free(np.unique(cg.get_roots(svs))).size == 1
        cg.get_parents(svs)
        seen.clear()
        cg.get_parents(svs)
        assert not seen
        with taken:
            seen.clear()
            cg.get_parents(svs)
        assert seen


@contextmanager
def _unrenewed(self):
    """`Taken.renewed` where the whole process stands still, the thread too."""
    try:
        yield self
    finally:
        self.let_go(self.locked_root_ids)


@pytest.mark.timeout(120)
def test_a_merge_whose_maker_stands_still_past_its_leases_goes_alone(row, monkeypatch):
    """It holds its objects then, and its maker, whose write needs them all, makes none;
    that one's own merge goes alone at its next look."""
    lease(row.cg, SHORT)
    monkeypatch.setattr(Taken, "renewed", _unrenewed)
    late, leader = row.waiting("ab"), row.waiting("bc")
    write, made = CombinedMergeOperation._write, []

    def stalled(self, lock, *args):
        time.sleep(SHORT.total_seconds() + 0.1)
        made.append(look(late))
        return write(self, lock, *args)

    monkeypatch.setattr(CombinedMergeOperation, "_write", stalled)
    assert look(leader) is None and row.parts()[:2] == ["ab", "c"]
    assert made[0].operation_id == late.operation_id and made[0].new_lvl2_ids.size
    (combined,) = row.combined()
    log = row.log(combined)
    assert log[_LOGS.Status] == _CODES.EXCEPTION.value
    assert "or by another since" in log[_LOGS.OperationException]
    assert look(leader).operation_id == leader.operation_id
    assert row.parts() == ["abc", "d", "e", "f"] and not row.sent
    for one in (late, leader):
        log = row.log(one.operation_id)
        assert log[_LOGS.Status] == _CODES.SUCCESS.value
        assert _LOGS.CombinedOperationID not in log
    row.assert_sound()
    row.assert_history(late.operation_id, leader.operation_id)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("meanwhile", ["made", "failed", "given up"])
def test_a_maker_that_stands_still_before_its_last_locks_makes_nothing_of_it(
    row, monkeypatch, meanwhile
):
    """Whatever became of a merge it took along, whose person was told so: its objects
    are free and as they were, or replaced, when the maker goes on."""
    lease(row.cg, SHORT)
    monkeypatch.setattr(Taken, "renewed", _unrenewed)
    late, leader = row.waiting("ab"), row.waiting("bc")
    kind, told = type(row.cg.client), []
    lock = kind.lock_roots_indefinitely

    def its_own_way() -> None:
        if meanwhile == "made":
            told.append(look(late).new_root_ids.size)
        elif meanwhile == "failed":
            with monkeypatch.context() as patch:
                patch.setattr(MergeOperation, "_apply", _raising(ValueError("no")))
                with pytest.raises(Exception, match="no"):
                    look(late)
            told.append(late.told)
        else:
            root = row.root("a")
            assert row.cg.client.lock_root(root, _ANOTHER)
            told.append(late._withdraw())
            row.cg.client.unlock_root(root, _ANOTHER)

    def stalled(self, *args, **named):
        monkeypatch.setattr(kind, "lock_roots_indefinitely", lock)
        time.sleep(SHORT.total_seconds() + 0.1)
        its_own_way()
        return lock(self, *args, **named)

    monkeypatch.setattr(kind, "lock_roots_indefinitely", stalled)
    assert look(leader) is None and told == [True]
    assert row.parts()[:2] == (["ab", "c"] if meanwhile == "made" else ["a", "b"])
    assert look(leader).operation_id == leader.operation_id and not row.sent
    assert row.parts()[0] == ("abc" if meanwhile == "made" else "a")
    failed = row.log(late.operation_id)[_LOGS.Status] == _CODES.EXCEPTION.value
    assert failed is (meanwhile != "made")
    row.assert_sound()


@pytest.mark.timeout(120)
def test_a_combined_operation_holds_its_objects_however_long_it_runs(row, monkeypatch):
    """Its merges wait on, one asked since then too, their own time standing still."""
    held_for = timedelta(seconds=2)
    lease(row.cg, held_for)
    late, leader, new = row.waiting("ab"), row.waiting("bc"), []
    write, looks = CombinedMergeOperation._write, []

    def slow(self, lock, *args):
        new.append(row.waiting("cd"))
        until = time.monotonic() + 2.5 * held_for.total_seconds()
        while time.monotonic() < until:
            looks.append((look(late), look(new[0]), late._withdraw()))
            time.sleep(0.05)
        return write(self, lock, *args)

    monkeypatch.setattr(CombinedMergeOperation, "_write", slow)
    assert look(leader).new_root_ids.tolist() == [row.root("a")]
    assert len(looks) > 10 and set(looks) == {(None, None, False)}
    assert row.parts()[0] == "abc" and time.monotonic() - late.since < 2
    assert look(late).operation_id == late.operation_id
    assert look(new[0]).new_root_ids.tolist() == [row.root("d")]
    row.assert_sound()


def _dies_leading(row: Objects, monkeypatch, leader: _Waiting) -> np.uint64:
    """The operation by which `leader` takes along what it can, its process gone before
    the write: its claims stay, and its locks until they run out."""
    with monkeypatch.context() as patch:
        patch.setattr(Taken, "renewed", _unrenewed)
        patch.setattr(CombinedMergeOperation, "_apply", _raising(dead_edits.Gone()))
        patch.setattr(type(row.cg.client), "unlock_root", lambda *_: None)
        with pytest.raises(dead_edits.Gone):
            look(leader)
    (combined,) = row.combined()
    return combined


@pytest.mark.timeout(120)
def test_merges_of_a_maker_that_dies_before_its_write_each_go_alone(row, monkeypatch):
    """Once its locks ran out; its claim on them is no more than a name by then."""
    lease(row.cg, SHORT)
    late, leader = row.waiting("ab"), row.waiting("bc")
    combined, own = _dies_leading(row, monkeypatch, leader), leader.operation_id
    assert look(late) is None and not late._withdraw()
    assert row.claims() == {late.operation_id: combined, own: combined}
    time.sleep(SHORT.total_seconds() + 0.1)
    made = look(late)
    assert made.operation_id == late.operation_id and made.new_lvl2_ids.size
    assert row.parts()[:2] == ["ab", "c"] and not row.sent
    # The leader's own row is left, as its process is gone: whoever reads passes it over.
    assert look(row.waiting("cd")) is not None and not row.waiters()
    claims = row.claims()
    assert claims.pop(own) == combined and all(one == by for one, by in claims.items())


@pytest.mark.timeout(120)
@pytest.mark.parametrize("became", ["given up", "made and cut again"])
def test_a_merge_decided_of_is_never_taken_along_whatever_a_clock_says(
    row, monkeypatch, became
):
    """The one that had claimed it, dead or not, takes back a claim that is no longer its;
    then a server a day behind, to which the lock it waited by still holds, leads."""
    lease(row.cg, SHORT)
    late, client = row.waiting("ab"), row.cg.client
    combined = _dies_leading(row, monkeypatch, row.waiting("bc"))
    time.sleep(SHORT.total_seconds() + 0.1)
    if became == "given up":
        assert client.lock_root(row.root("a"), _ANOTHER)
        assert late._withdraw()
        client.unlock_root(row.root("a"), _ANOTHER)
    else:
        assert look(late).operation_id == late.operation_id
        ends = dict(source_ids=row.sv["a"], sink_ids=row.sv["b"], mincut=False)
        row.cg.remove_edges("other", **ends)
    late.waiters.release([late.operation_id], combined)
    row.cg.add_edges("other", row.ends("bc"))
    behind = row.waiting("cd")
    behind.waiters.expiry = timedelta(days=1)
    assert look(behind).new_root_ids.tolist() == [row.root("d")]
    assert row.parts() == ["a", "bcd", "e", "f"] and not row.sent
    assert row.claims()[late.operation_id] == late.operation_id


@pytest.mark.timeout(120)
def test_a_merge_whose_claim_is_let_go_as_it_is_given_up_is_its_own(row, monkeypatch):
    """Whoever had claimed it lets go between the two calls that ask for the claim."""
    late, read = row.waiting("ab"), waiting_edits.locked.rows_of
    assert late.waiters.claim([late.operation_id], _ANOTHER) == [late.operation_id]

    def let_go_first(client, ids):
        monkeypatch.setattr(waiting_edits.locked, "rows_of", read)
        late.waiters.release([late.operation_id], _ANOTHER)
        return read(client, ids)

    monkeypatch.setattr(waiting_edits.locked, "rows_of", let_go_first)
    assert late._withdraw() and row.claims() == {late.operation_id: late.operation_id}


@pytest.mark.timeout(120)
def test_a_merge_that_waited_and_died_in_its_write_is_finished_by_the_next(
    row, monkeypatch
):
    """Whoever finishes it claims its log row in the place of its own process."""
    landing = dead_edits._after(4, np.random.default_rng(1))
    late = row.waiting("ab", "late")
    own, ask = late.operation_id, lambda: look(late)
    assert dead_edits._run(monkeypatch, row.cg.client, landing, ask) is None
    assert row.log(own)[_LOGS.Status] != _CODES.SUCCESS.value
    assert row.claims() == {own: own}
    monkeypatch.setattr(unfinished, "DEAD_AFTER", timedelta(0))
    row.server().add_edges("next", row.ends("bc"))
    assert row.parts() == ["abc", "d", "e", "f"]
    ((user, made),) = row.sent
    assert (user, made.operation_id) == ("late", own) and row.claims()[own] != own
    assert row.log(own)[_LOGS.Status] == _CODES.SUCCESS.value
    row.assert_sound(own)


@pytest.mark.timeout(120)
def test_a_merge_whose_process_stops_looking_is_made_by_nobody(row):
    """But by its own, back after all."""
    held_for = timedelta(seconds=2)
    lease(row.cg, held_for)
    late, kept = row.waiting("ab"), row.waiting("de")
    for _ in range(10):
        time.sleep(held_for.total_seconds() / 8)
        with held(row, "d"):
            assert look(kept) is None
    assert look(row.waiting("bc")).new_lvl2_ids.size and row.parts()[:2] == ["a", "bc"]
    assert look(row.waiting("ef")) is not None and row.parts()[-1] == "def"
    assert look(kept).operation_id == kept.operation_id and len(row.sent) == 1
    made = look(late)
    assert made.operation_id == late.operation_id and made.new_lvl2_ids.size
    assert row.parts() == ["abc", "def"]
    row.assert_sound()


def _raising(error: BaseException) -> Callable[..., object]:
    """What raises `error` whatever it is asked."""

    def ask(*_, **__):
        raise error

    return ask


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "found", [RuntimeError("no such edges"), DamagedHierarchy("damaged", [])]
)
def test_merges_that_fail_as_one_edit_each_go_alone(row, monkeypatch, found):
    """Nothing of the one edit is left but its log row, which lists them and says why:
    each merge's row is its own alone, and so is its undo; the time of each starts anew.
    """
    late, leader = row.waiting("ab", "late"), row.waiting("bc", "leader")
    late.since -= 1000

    def failing(*args):
        raise found

    with monkeypatch.context() as patch:
        patch.setattr(waiting_edits.combined, "activated_in_order", failing)
        assert look(leader) is None and row.parts()[:3] == ["a", "b", "c"]
    ((combined, listed),) = row.combined().items()
    assert listed == [leader.operation_id, late.operation_id]
    log = row.log(combined)
    assert log[_LOGS.Status] == _CODES.EXCEPTION.value
    assert str(found) in log[_LOGS.OperationException]
    with held(row, "a"):
        assert look(late) is None and time.monotonic() - late.since < 5
    for one in (leader, late):
        time.sleep(0.1)
        made = look(one)
        assert made.operation_id == one.operation_id
        assert made.new_lvl2_ids.size and not row.sent
        log = row.log(one.operation_id)
        assert log[_LOGS.Status] == _CODES.SUCCESS.value
        assert _LOGS.CombinedOperationID not in log
        assert log[_LOGS.RootID].tolist() == made.new_root_ids.tolist()
    assert row.parts()[0] == "abc"
    row.assert_sound()
    row.assert_history(late.operation_id, leader.operation_id)
    for one, left in ((leader, ["ab", "c"]), (late, ["a", "b", "c"])):
        row.cg.undo_operation("user", one.operation_id)
        assert row.parts()[: len(left)] == left


@pytest.mark.timeout(120)
def test_merges_whose_write_dies_are_told_so_and_finished_by_the_next(row, monkeypatch):
    lease(row.cg, SHORT)
    late, leader = row.waiting("ab", "late"), row.waiting("bc", "leader")
    landing, ask = dead_edits._after(6, np.random.default_rng(1)), lambda: look(leader)
    assert dead_edits._run(monkeypatch, row.cg.client, landing, ask) is None
    (combined,) = row.combined()
    monkeypatch.setattr(waiting_edits.waiting, "WAIT_S", 0.0)
    with pytest.raises(LockingError, match=f"^Earlier edit {combined} is unfinished$"):
        late.until_made()
    # Another's edit there gets no turn: the dead one may live.
    with pytest.raises(LockingError):
        row.server().add_edges("next", row.ends("cd"))
    monkeypatch.setattr(unfinished, "DEAD_AFTER", timedelta(0))
    row.server().add_edges("next", row.ends("cd"))
    assert row.parts() == ["abcd", "e", "f"]
    ((user, made),) = row.sent
    assert (user, made.operation_id) == ("leader", combined)
    for one in (late, leader):
        log = row.log(one.operation_id)
        assert log[_LOGS.Status] == _CODES.SUCCESS.value
        assert log[_LOGS.CombinedOperationID] == combined
    row.assert_sound(combined)


@pytest.mark.timeout(120)
def test_an_error_while_it_waits_is_told_only_when_no_other_makes_it(row, monkeypatch):
    """Else its own process looks again: the merge was made."""

    def unread():
        raise ConnectionError("no storage")

    late = row.waiting("ab")
    monkeypatch.setattr(late, "_look", unread, raising=False)
    with pytest.raises(ConnectionError):
        late.until_made()
    look(row.waiting("bc"))
    assert row.parts()[:2] == ["a", "bc"]

    late, leader, looks = row.waiting("ab"), row.waiting("cd"), []

    def once():
        if not looks:
            looks.append(look(leader))
            unread()
        return _Waiting._look(late)

    monkeypatch.setattr(late, "_look", once, raising=False)
    assert late.until_made().new_root_ids.tolist() == [row.root("a")]
    assert row.parts() == ["abcd", "e", "f"] and looks[0] is not None


@pytest.mark.timeout(120)
def test_a_message_that_cannot_be_sent_is_an_error_to_who_led_alone(row):
    """The merges are made, and whoever was taken along is told so."""
    late, leader = row.waiting("ab"), row.waiting("bc")

    def unsent(user, made):
        raise ConnectionError("no broker")

    leader.cg.publish_finished = unsent
    with pytest.raises(ConnectionError, match="no broker"):
        leader.until_made()
    assert late.until_made().new_root_ids.tolist() == [row.root("a")]
    assert row.parts()[0] == "abc"
    row.assert_sound()


@pytest.mark.timeout(120)
def test_merges_write_later_than_any_edit_before_them(row, monkeypatch):
    """One on an object another merge brings in, that ends once the first merge holds its
    own two: its cells lie under those of the one edit."""
    row.cg.add_edges("user", row.ends("cd"))
    first, second = row.waiting("ab"), row.waiting("bc")
    take, between = first._take_along, []

    def cut_meanwhile(*args):
        ends = dict(source_ids=row.sv["c"], sink_ids=row.sv["d"], mincut=False)
        between.append(row.cg.remove_edges("other", **ends).operation_id)
        return take(*args)

    monkeypatch.setattr(first, "_take_along", cut_meanwhile, raising=False)
    look(first)
    assert row.parts() == ["abc", "d", "e", "f"]
    combined = row.log(second.operation_id)[_LOGS.CombinedOperationID]
    cut, made = (row.log(one)[_LOGS.OperationTimeStamp] for one in (*between, combined))
    assert cut < made and look(second).new_root_ids.tolist() == [row.root("a")]
    row.assert_sound()


@pytest.mark.timeout(120)
def test_a_log_row_written_by_a_fast_clock_reads_as_made_all_the_same(row):
    """The merge's own server is an hour ahead of the one that makes it."""
    late, leader = row.waiting("ab"), row.waiting("bc")
    ahead = datetime.now(timezone.utc) + timedelta(hours=1)
    write_cell(
        row.cg, late.operation_id, _LOGS.Status, _CODES.CREATED.value, time_stamp=ahead
    )
    assert look(leader).new_root_ids.size == 1
    log = row.log(late.operation_id)
    assert log[_LOGS.Status] == _CODES.SUCCESS.value
    assert row.combined() == {
        log[_LOGS.CombinedOperationID]: [leader.operation_id, late.operation_id]
    }
    assert look(late).new_root_ids.tolist() == [row.root("a")]
    row.assert_sound()


@pytest.mark.timeout(300)
@pytest.mark.parametrize("seed, any_ids", [(2, False), (5, True)])
def test_random_merges_asked_at_once_make_one_sound_object(
    gen_graph, monkeypatch, seed, any_ids
):
    """Each request is answered, and every object is joined whatever went together."""
    monkeypatch.setattr(waiting_edits.waiting, "WAIT_S", 120)
    rng = np.random.default_rng(seed)
    cg, objects = random_edits._random_graph(gen_graph, rng)
    if any_ids:
        monkeypatch.setattr(cg.id_client, "create_operation_id", _ids("random"))
    ids = np.array(sorted(set.union(*objects)), dtype=basetypes.NODE_ID)
    pairs = [
        [random_edits._one_of(rng, objects[at]) for at in (one, one + 1)]
        for one in range(len(objects) - 1)
        for _ in range(3)
    ]
    cg.publish_finished = lambda user, made: None
    asked = [
        _Request(lambda pair=pair, own=copy.copy(cg): own.add_edges("user", pair))
        for pair in pairs
    ]
    answers = Counter()
    for request in asked:
        try:
            answers[bool(request.answer().new_root_ids.size)] += 1
        except PreconditionError as error:
            assert "must belong to different objects" in str(error)
    (root,) = np.unique(cg.get_roots(ids))
    assert answers == {True: len(objects) - 1}
    log = dict(start_id=np.uint64(0), end_id=np.uint64(2**55))
    columns = [_LOCKS.Lock, _LOCKS.IndefiniteLock, _LOGS.CombinedOperationID]
    for one, cells in cg.client.read_nodes(**log, properties=columns).items():
        made_in = cells.get(_LOGS.CombinedOperationID)
        decided = made_in[0].value if made_in else one
        assert cells[_LOCKS.IndefiniteLock][0].value == decided
    assert random_edits._breaches(cg, np.array([root])) == []
    assert len(SegmentHistory(cg, root).tabular_changelog()) == len(objects) - 1


@pytest.mark.timeout(120)
def test_with_the_wait_off_an_edit_asks_a_few_times_and_leaves_no_row(row, monkeypatch):
    monkeypatch.setattr(waiting_edits.waiting, "WAITS", False)
    monkeypatch.setattr(locks, "_ROOT_WAIT_S", 0)
    tries = []
    kind = type(row.cg.client)
    spy(
        monkeypatch,
        kind,
        "lock_roots",
        lambda *_, **asked: tries.append(asked["max_tries"]),
    )
    with held(row, "a"):
        with pytest.raises(LockingError, match="^Could not acquire root lock$"):
            row.server().add_edges("user", row.ends("ab"))
    assert tries == [7] and not row.log_cells(_LOGS.Status)


@pytest.fixture
def ids(row, monkeypatch) -> list[np.uint64]:
    """Every operation ID asked for from now."""
    asked, create = [], row.cg.id_client.create_operation_id
    kind = type(row.cg.id_client)
    monkeypatch.setattr(
        kind, "create_operation_id", lambda _: asked.append(create()) or asked[-1]
    )
    return asked


@pytest.mark.timeout(120)
@pytest.mark.parametrize("kind", ["merge", "split"])
def test_an_edit_that_waits_goes_by_the_id_its_first_try_asked_for(row, ids, kind):
    a, b = row.ends("ab")
    if kind == "split":
        row.cg.add_edges("user", [a, b])
    ids.clear()
    with held(row, *("ab" if kind == "merge" else "a")):
        asks = {
            "merge": lambda: row.server().add_edges("user", [a, b]),
            "split": lambda: row.server().remove_edges(
                "user", source_ids=a, sink_ids=b
            ),
        }
        request = _Request(asks[kind])
        time.sleep(1)
        assert len(ids) == 1
    assert ids == [request.answer().operation_id]


@pytest.mark.timeout(120)
def test_a_lead_that_did_not_get_its_objects_leads_again_by_the_same_id(
    row, monkeypatch, ids
):
    """And by no ID that can have claimed a merge."""
    leader, _ = row.waiting("ab"), row.waiting("bc")
    ids.clear()
    with monkeypatch.context() as patch:
        patch.setattr(Taken, "hold_free", lambda *_: types.empty_1d)
        assert look(leader) is None and look(leader) is None
    look(leader)
    ((_, made),) = row.sent
    assert ids == [made.operation_id] and row.parts()[0] == "abc"

    failing, _ = row.waiting("de"), row.waiting("ef")
    ids.clear()
    monkeypatch.setattr(failing, "_made_together", lambda *_: None)
    assert look(failing) is None and failing._unused_id() == ids[1] != ids[0]


@pytest.mark.timeout(120)
def test_an_edit_that_meets_nobody_asks_storage_what_it_does_with_the_wait_off(
    row, monkeypatch
):
    """The same calls for as many rows, one after another, whichever kind of edit."""
    kind, calls = type(row.cg.client), []

    def counted(call):
        # A read cache binds the arguments of a read by its signature.
        @wraps(call)
        def count(client, *args, **named):
            asked = [*args, *named.values()]
            if call.__name__ == "write":
                asked[0] = client._each_row(asked[0])
            calls.append(
                (call.__name__, [np.size(one) for one in asked if np.ndim(one)])
            )
            return call(client, *args, **named)

        return count

    reads = (
        "read_nodes",
        "read_node",
        "write",
        "create_node_ids",
        "create_operation_id",
    )
    held_ = ("lock_roots", "lock_roots_indefinitely", "renew_locks", "release_root")
    for name in (*reads, *held_, "lock_by_row_key", "get_consolidated_lock_timestamp"):
        monkeypatch.setattr(kind, name, counted(getattr(kind, name)))
    a, b = row.sv["a"], row.sv["b"]
    ends = dict(source_ids=a, sink_ids=b, mincut=False)
    rounds = []
    # The first leaves objects that edits made, as every later round finds them.
    for waits in (False, False, True):
        monkeypatch.setattr(waiting_edits.waiting, "WAITS", waits)
        rounds.append({})
        made = []
        steps = {
            "merge": lambda: made.append(row.server().add_edges("user", [a, b])),
            "undo": lambda: row.server().undo_operation("user", made[0].operation_id),
            "redo": lambda: row.server().redo_operation("user", made[0].operation_id),
            "split": lambda: row.server().remove_edges("user", **ends),
        }
        for step, ask in steps.items():
            time.sleep(0.1)
            calls.clear()
            ask()
            rounds[-1][step] = list(calls)
    _, without, with_ = rounds
    for step, asked in with_.items():
        assert len(asked) > 10 and asked == without[step], step


@pytest.mark.timeout(120)
@pytest.mark.parametrize("read", [AssertionError, PreconditionError])
def test_an_edit_that_climbs_a_tree_half_written_waits_for_its_end(
    row, monkeypatch, read
):
    """Its supervoxels then lie under no root, or under two for one object: neither is so
    once the other edit's write is in."""
    cg, (a, b, c) = row.server(), row.ends("abc")
    row.cg.add_edges("user", [a, b])
    update, torn = operation.SplitOperation._update_root_ids, [read("half-written")]

    def half_written(self):
        if torn:
            raise torn.pop()
        return update(self)

    monkeypatch.setattr(operation.SplitOperation, "_update_root_ids", half_written)
    made = cg.remove_edges("splitter", source_ids=a, sink_ids=b, mincut=False)
    assert made.new_root_ids.size == 2 and row.parts()[:2] == ["a", "b"]
    # What is wrong with an edit all the same is told, once its turn has come.
    with pytest.raises(PreconditionError, match="same object"):
        cg.remove_edges("splitter", source_ids=a, sink_ids=c, mincut=False)


@pytest.mark.timeout(60)
def test_a_supervoxel_the_graph_lacks_is_told_at_once(row):
    unknown, began = row.sv["a"] + np.uint64(7), time.monotonic()
    with pytest.raises(KeyError):
        row.server().add_edges("user", [unknown, row.sv["b"]])
    assert time.monotonic() - began < waiting_edits.waiting.WAIT_S / 2
    assert row.parts() == list("abcdef")
