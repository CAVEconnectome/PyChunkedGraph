"""
Merges made as one edit, a combined operation: each activates what it would made after
those before it, the tree is sound, and the log tells from each merge what came of it and
from the combined operation what caused it. Each keeps its place in the object's history
and its undo, and the next edit finishes one whose process died in its write.
"""

import time
from itertools import count

import numpy as np
import pytest

from ...helpers import SV, build_graph, spy
from ....graph import attributes, basetypes, serializers, waiting_edits
from ....graph.edits import edits, unfinished
from ....graph.edits.repair import gate
from ....graph.edits.repair.exceptions import DamagedHierarchy
from ....graph.misc import get_proofread_root_ids
from ....graph.operation import GraphEditOperation
from ....graph.segmenthistory import SegmentHistory, get_all_log_entries
from ..edits import test_dead_edits as dead_edits
from ..edits import test_random_edits as random_edits
from ..edits.test_dead_edits import _at_once  # noqa: F401
from ..edits.test_random_edits import last_stated  # noqa: F401
from .helpers import SHORT, AskedTogether, lease

_LOGS = attributes.OperationLogs
_CODES = _LOGS.StatusCodes


def _joining(rng, objects: list[set[int]]) -> list[list[int]]:
    """Pairs in a random order that join every object, each two that those before it left
    apart."""
    order, one_of = rng.permutation(len(objects)).tolist(), random_edits._one_of
    pairs = [
        [one_of(rng, objects[one]), one_of(rng, objects[order[rng.integers(at)]])]
        for at, one in enumerate(order[1:], 1)
    ]
    return [pairs[at] for at in rng.permutation(len(pairs))]


def _random(gen_graph, seed: int):
    """A random graph, its supervoxels, its objects, and pairs that join them all."""
    rng = np.random.default_rng(seed)
    cg, objects = random_edits._random_graph(gen_graph, rng)
    ids = np.array(sorted(set.union(*objects)), dtype=basetypes.NODE_ID)
    return cg, ids, objects, _joining(rng, objects)


def _parts(cg, ids: np.ndarray) -> list[list[int]]:
    """The supervoxels `ids` by the object they are in."""
    roots = cg.get_roots(ids)
    return sorted(ids[roots == root].tolist() for root in np.unique(roots))


def _as_set(pairs) -> set[frozenset[int]]:
    """Pairs of supervoxels, whichever end is first."""
    return set(map(frozenset, np.asarray(pairs).reshape(-1, 2).tolist()))


@pytest.mark.timeout(300)
@pytest.mark.parametrize("seed", [2, 3, 6, 11])
def test_each_activates_what_it_does_made_after_those_before_it(
    gen_graph, unrepaired, monkeypatch, seed
):
    """Told at once, and by the same merges really made one by one."""
    cg, ids, objects, pairs = _random(gen_graph, seed)
    told = [
        _as_set(one.edges) for one in AskedTogether(cg, pairs).edit.activated().values()
    ]
    files, made = cg.mock_edges, []
    spy(
        monkeypatch,
        edits,
        "add_edges",
        lambda _, **asked: made.append(_as_set(asked["atomic_edges"])),
    )
    for pair in pairs:
        cg.add_edges("user", pair, affinities=[0.3])
        random_edits._show_stored(cg, files, ids)
    assert told == made and len(made) == len(objects) - 1


@pytest.mark.timeout(300)
@pytest.mark.parametrize("seed", [2, 3, 6, 11])
def test_they_make_one_object_in_a_sound_tree_and_the_log_tells_how(
    gen_graph, unrepaired, last_stated, monkeypatch, seed  # noqa: F811
):
    """What was asked in the row of each merge, what came of it in the combined one's."""
    lines = []
    monkeypatch.setattr(waiting_edits.combined.logger, "note", lines.append)
    cg, ids, _, pairs = _random(gen_graph, seed)
    old = np.unique(cg.get_roots(ids))
    asked = AskedTogether(cg, pairs)
    made = asked.make()
    (root,) = made.new_root_ids
    assert made.operation_id == asked.combined_id
    assert _parts(cg, ids) == [ids.tolist()] and cg.get_root(ids[0]) == root
    assert random_edits._breaches(cg, made.new_root_ids) == []
    assert random_edits._cx_edges(cg, last_stated) == last_stated

    combined, each = asked.logs()
    assert combined[_LOGS.IndividualOperationIDs].tolist() == asked.ids
    assert combined[_LOGS.Status] == _CODES.SUCCESS.value
    assert combined[_LOGS.RootID].tolist() == [root] and combined[_LOGS.UserID] == ""
    assert _LOGS.Duration in combined and _LOGS.AddedEdge not in combined
    for number, log in enumerate(each):
        assert log[_LOGS.CombinedOperationID] == asked.combined_id
        assert log[_LOGS.Status] == _CODES.SUCCESS.value
        assert log[_LOGS.UserID] == f"user {number}" and log[_LOGS.RootID].size == 0
        assert _as_set(log[_LOGS.AddedEdge]) == _as_set([pairs[number]])
        assert log["timestamp"] == combined["timestamp"]
    rows = cg.client.read_nodes(node_ids=[*old, root], properties=_LOGS.OperationID)
    assert {cells[0].value for cells in rows.values()} == {asked.combined_id}
    (line,) = lines
    table, named, merges, kind, before, arrow, after, took = line.split()
    assert (table, named) == (cg.graph_id, str(asked.combined_id))
    assert merges == f"({','.join(map(str, asked.ids))})" and took.endswith("s")
    assert (kind, before, arrow, after) == ("merge", str(old.size), "->", str(root))


@pytest.mark.timeout(300)
@pytest.mark.parametrize("seed", [2, 6])
def test_each_is_in_the_history_with_its_person_and_the_two_objects_it_joined(
    gen_graph, unrepaired, seed
):
    """As when made one by one, but for the root that came of them all; an edit after them
    and one before keep their places."""
    cg, ids, objects, pairs = _random(gen_graph, seed)
    files, (first, *rest) = cg.mock_edges, pairs
    before = cg.add_edges("before", first, affinities=[0.3]).operation_id
    random_edits._show_stored(cg, files, ids)
    joined = [np.unique(cg.get_roots(np.array(pair))).tolist() for pair in rest]
    old = np.unique(cg.get_roots(ids))
    asked = AskedTogether(cg, rest)
    (root,) = asked.make().new_root_ids
    random_edits._show_stored(cg, files, ids)

    history = SegmentHistory(cg, root)
    table = history.tabular_changelog().set_index("operation_id")
    assert table.index.tolist() == [before, *asked.ids]
    assert table["user_id"].tolist() == [
        "before",
        *(f"user {n}" for n in range(len(rest))),
    ]
    assert table["combined_operation_id"].tolist() == [
        0,
        *[asked.combined_id] * len(rest),
    ]
    assert table["is_merge"].all() and table["in_neuron"].all()
    for one, its in zip(asked.ids, joined):
        assert sorted(table["before_root_ids"][one]) == its
        assert table["after_root_ids"][one] == [root]
    told = history.change_log_summary()
    assert (told["n_mergers"], told["n_splits"]) == (len(pairs), 0)
    past = np.concatenate(table["before_root_ids"].tolist())
    assert told["past_ids"].tolist() == list(dict.fromkeys(past.tolist()))
    assert set(old.tolist()) < set(told["past_ids"].tolist())
    assert [log.user_id for log in get_all_log_entries(cg)].count("") == 0
    old_roots, new_roots = get_proofread_root_ids(cg)
    assert new_roots.tolist()[-1] == root and set(old.tolist()) <= set(
        old_roots.tolist()
    )


@pytest.mark.timeout(300)
@pytest.mark.parametrize("seed", [2, 6])
def test_undoing_each_parts_what_it_does_when_all_are_made_one_by_one(
    gen_graph, unrepaired, seed
):
    cg, ids, _, pairs = _random(gen_graph, seed)
    apart, files = _parts(cg, ids), cg.mock_edges
    order = np.random.default_rng(seed).permutation(len(pairs))

    def undone(operations) -> list[list[list[int]]]:
        """The objects after each undo of all `operations`, in the one order."""
        left = []
        random_edits._show_stored(cg, files, ids)
        for at in order:
            # An undo looks at a merge's objects as of 100 ms before it.
            cg.undo_operation("user", operations[at])
            random_edits._show_stored(cg, files, ids)
            left.append(_parts(cg, ids))
            assert random_edits._breaches(cg, np.unique(cg.get_roots(ids))) == []
        return left

    asked = AskedTogether(cg, pairs)
    asked.make()
    together = undone(asked.ids)
    assert together[-1] == apart
    each = []
    for pair in pairs:
        time.sleep(0.1)
        each.append(cg.add_edges("user", pair, affinities=[0.3]).operation_id)
        random_edits._show_stored(cg, files, ids)
    assert undone(each) == together


@pytest.mark.timeout(300)
def test_the_whole_is_undone_and_redone_by_its_own_operation_id(gen_graph, unrepaired):
    cg, ids, _, pairs = _random(gen_graph, 3)
    apart, files = _parts(cg, ids), cg.mock_edges
    asked = AskedTogether(cg, pairs)
    asked.make()
    for step, left in (
        (cg.undo_operation, apart),
        (cg.redo_operation, [ids.tolist()]),
        (cg.undo_operation, apart),
    ):
        random_edits._show_stored(cg, files, ids)
        done = step("user", asked.combined_id)
        assert _parts(cg, ids) == left
        assert random_edits._breaches(cg, done.new_root_ids) == []
    # A merge of it is redone as any merge is.
    random_edits._show_stored(cg, files, ids)
    cg.redo_operation("user", asked.ids[0])
    assert len(np.unique(cg.get_roots(np.array(pairs[0])))) == 1


@pytest.fixture
def one_chunk(gen_graph):
    """Three objects of one supervoxel each in one chunk, none touching another."""
    return build_graph(
        gen_graph,
        n_layers=3,
        supervoxels={name: SV(seg=at) for at, name in enumerate("abc")},
    )


@pytest.mark.timeout(60)
def test_two_fake_edges_of_one_chunk_are_both_kept(one_chunk, unrepaired):
    """Each is of a merge of its own, and undone with that one alone."""
    cg, sv = one_chunk
    ids = np.array(list(sv.values()), dtype=basetypes.NODE_ID)
    pairs = [[sv["a"], sv["b"]], [sv["b"], sv["c"]]]
    asked = AskedTogether(cg, pairs)
    assert [one.fake for one in asked.edit.activated().values()] == [True, True]
    asked.make()
    chunk = cg.get_chunk_ids_from_node_ids(cg.get_parents(ids[:1]))
    stored = cg.client.read_nodes(
        node_ids=chunk, properties=attributes.Connectivity.FakeEdges, fake_edges=True
    )
    (cells,) = stored.values()
    assert _as_set(cells[0].value) == _as_set(pairs)
    cg.undo_operation("user", asked.ids[0])
    assert _parts(cg, ids) == sorted([[sv["a"]], sorted([sv["b"], sv["c"]])])


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    "found",
    [
        DamagedHierarchy("found by the gate", []),
        AssertionError("must be 2 components"),
        ValueError("no such edge"),
    ],
)
def test_one_that_fails_changes_nothing_and_its_log_row_says_why(
    one_chunk, monkeypatch, found
):
    """No root is marked, no lock is left and no retry runs, whatever failed; damage is
    not dumped, as each merge can still go alone."""
    cg, sv = one_chunk
    asked = AskedTogether(cg, [[sv["a"], sv["b"]], [sv["b"], sv["c"]]])
    dumped, own = [], serializers.serialize_uint64(asked.combined_id)

    def stored() -> dict[bytes, object]:
        """Every row but the operation's own, and the operations' counter, whose older
        versions the store drops when it likes."""
        rows = cg.client.read_all_rows()
        rows.consume_all()
        left_out = (own, _LOGS.key)
        return {key: row for key, row in rows.rows.items() if key not in left_out}

    def failing(*args, **named):
        raise found

    before = stored()

    monkeypatch.setattr(gate, "gate", failing)
    monkeypatch.setattr(GraphEditOperation, "_dump", lambda *args: dumped.append(args))
    with pytest.raises(Exception, match=str(found)):
        asked.make()
    assert stored() == before
    assert bool(dumped) is not isinstance(found, DamagedHierarchy)
    combined, _ = asked.logs()
    assert combined[_LOGS.Status] == _CODES.EXCEPTION.value
    assert str(found) in combined[_LOGS.OperationException]


@pytest.mark.timeout(600)
@pytest.mark.parametrize("tried", [False, True])
def test_the_next_edit_finishes_one_whose_write_died_after_any_number_of_rows(
    row, monkeypatch, tried
):
    """All its merges, whichever the next edit meets, also when a try at that died too."""

    def assert_told(asked) -> None:
        """The log says of each merge that it was made, where, and for whom."""
        combined, each = asked.logs()
        assert combined[_LOGS.Status] == _CODES.SUCCESS.value
        for number, log in enumerate(each):
            assert log[_LOGS.Status] == _CODES.SUCCESS.value
            assert log[_LOGS.CombinedOperationID] == asked.combined_id
            assert log[_LOGS.UserID] == f"user {number}"

    lease(row.cg, SHORT)
    cg, rng, finished = row.server(), np.random.default_rng(3), 0
    run, after = dead_edits._run, dead_edits._after
    lock, last = attributes.Concurrency.IndefiniteLock, row.ends("ef")
    for rows in count():
        for one, other in map(row.ends, ("ab", "bc", "cd", "de", "ef")):
            if cg.get_root(one) == cg.get_root(other):
                cg.remove_edges("user", source_ids=one, sink_ids=other, mincut=False)
        old = cg.get_roots(row.ids)
        assert np.unique(old).size == 6
        asked = AskedTogether(cg, [*map(row.ends, ("cd", "ab", "de", "bc"))])
        if run(monkeypatch, cg.client, after(rows, rng), asked.make) is not None:
            break
        if unfinished.has_ended(cg, asked.combined_id):
            assert_told(asked)
            continue
        assert np.array_equal(cg.get_whole_roots(row.ids), old)
        row.sent.clear()
        ask = lambda: cg.add_edges("next", last, affinities=[0.3])
        again = after(rng.integers(12), rng)
        if not tried or run(monkeypatch, cg.client, again, ask) is None:
            ask()
        (root,) = np.unique(cg.get_roots(row.ids))
        assert unfinished.are_whole(cg, np.array([root])).all()
        assert random_edits._breaches(cg, np.array([root])) == []
        assert_told(asked)
        if not tried:
            ((user, made),) = row.sent
            assert (user, made.operation_id) == ("user 0", asked.combined_id)
            assert set(made.old_root_ids.tolist()) == set(old[:5].tolist())
        table = SegmentHistory(cg, root).tabular_changelog().set_index("operation_id")
        assert table.index.is_unique and set(asked.ids) < set(table.index)
        for one, pair in zip(asked.ids, asked.pairs):
            its = old[np.isin(row.ids, pair)]
            assert sorted(table["before_root_ids"][one]) == sorted(its.tolist())
        assert not cg.client.read_nodes(node_ids=old, properties=lock)
        finished += 1
        if finished % 5 == 0:
            # An undo reads the graph as of its first try, not of the one that ended it.
            cg.undo_operation("user", asked.ids[1])
            parts = [set(part) for part in _parts(cg, row.ids)]
            assert parts == [{row.sv["a"]}, set(row.ids[1:].tolist())]
    assert finished > 12


@pytest.mark.timeout(60)
def test_what_reads_the_log_is_given_each_merge_s_roots(one_chunk):
    """And of the operations made in a time each merge, but no combined operation."""
    cg, sv = one_chunk
    pairs = [[sv["a"], sv["b"]], [sv["b"], sv["c"]]]
    asked = AskedTogether(cg, pairs)
    (root,) = asked.make().new_root_ids
    random_edits._show_stored(cg, cg.mock_edges, np.array(list(sv.values())))
    alone = cg.undo_operation("user", asked.ids[0])
    rows = cg.client.read_log_entries()
    assert set(waiting_edits.log.individual(rows)) == {*asked.ids, alone.operation_id}
    told = waiting_edits.log.with_roots(cg, rows)
    assert set(told) == set(rows)
    for one in asked.ids:
        assert told[one][_LOGS.RootID].tolist() == [root]
        assert rows[one][_LOGS.RootID].size == 0
    assert told[alone.operation_id] is rows[alone.operation_id]
