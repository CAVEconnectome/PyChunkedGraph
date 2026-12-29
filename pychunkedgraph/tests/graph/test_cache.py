"""Tests for pychunkedgraph.graph.cache: each states the defect it alone would catch."""

import copy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from math import inf
from multiprocessing.pool import ThreadPool
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import settings
from hypothesis import strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    invariant,
    precondition,
    rule,
    run_state_machine_as_test,
)

from pychunkedgraph.graph import attributes, basetypes, cache, serializers
from pychunkedgraph.graph import get_valid_timestamp
from pychunkedgraph.graph.operation import GraphEditOperation
from pychunkedgraph.graph.cache import (
    added_pairs,
    correct_children,
    correct_parent,
    edit_scope,
    id_maker,
    new_nodes,
    newest_cells,
    pending_rows,
    request_scope,
    set_children,
    set_cross_edges,
    state_added,
    swap_ids,
    take,
)
from pychunkedgraph.graph.edits import locks
from kvdbclient import overlap, read_scope
from kvdbclient.base import RowsAlike, SharedCell, SimpleClient
from kvdbclient.rows import WholeRow

from ..helpers import SV, Cell, StorageReads, build_graph, edges, written_cells

PARENT = attributes.Hierarchy.Parent
CHILD = attributes.Hierarchy.Child
LOCK = attributes.Concurrency.Lock


CROSS_EDGES = attributes.Connectivity.CrossChunkEdge

T0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
T1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
T2 = datetime(2026, 1, 2, tzinfo=timezone.utc)


def ids(*values) -> np.ndarray:
    return np.array(values, dtype=basetypes.NODE_ID)


class Row(NamedTuple):
    node: int
    cells: dict
    time_stamp: object


class _Client:
    """A storage client over rows held here, each written at `T0`. `asked` holds the nodes
    of every read that reached it."""

    read_newest = SimpleClient.read_newest
    newest_cells = staticmethod(SimpleClient.newest_cells)

    def __init__(self, rows: dict[int, dict[object, object]] | None = None):
        self.rows, self.asked = rows or {}, []

    def mutate_row(self, row_key, val_dict, time_stamp=None) -> Row:
        return Row(int(serializers.deserialize_uint64(row_key)), val_dict, time_stamp)

    def read_nodes(self, node_ids, **_) -> dict[int, WholeRow]:
        self.asked.append([int(node) for node in node_ids])
        return {
            node: WholeRow(
                {
                    column: [Cell(column.serialize(value), T0)]
                    for column, value in self.rows[node].items()
                }
            )
            for node in self.asked[-1]
            if node in self.rows
        }


class _Graph:
    """A graph object over rows standing for storage, with a view of values by node over
    `newest_cells` for each column. `asked` holds the nodes of every read that reached
    storage."""

    def __init__(self, parents=None, children=None, cross_edges=None):
        rows = {}
        for node, parent in (parents or {}).items():
            rows.setdefault(node, {})[PARENT] = np.uint64(parent)
        for node, listed in (children or {}).items():
            rows.setdefault(node, {})[CHILD] = listed
        for node, by_layer in (cross_edges or {}).items():
            cells = {CROSS_EDGES[layer]: held for layer, held in by_layer.items()}
            rows.setdefault(node, {}).update(cells)
        self.client = _Client(rows)
        self.asked = self.client.asked
        self.meta = SimpleNamespace(cross_edge_layers=range(2, 6))

    def parents(self, node_ids, **kwargs):
        cells = newest_cells(self, node_ids, (PARENT,), **kwargs)
        return dict(zip(np.asarray(node_ids)[cells.row].tolist(), cells.values))

    def children(self, node_ids, **kwargs):
        cells = newest_cells(self, node_ids, (CHILD,), **kwargs)
        return dict(zip(np.asarray(node_ids)[cells.row].tolist(), cells.each()))

    def cross_edges(self, node_ids, **kwargs):
        cells = newest_cells(self, node_ids, (CROSS_EDGES,), **kwargs)
        held = {}
        for at, layer, value in zip(cells.row, cells.column.tolist(), cells.each()):
            held.setdefault(int(node_ids[at]), {})[layer] = value.reshape(-1, 2)
        return held


def rows_by_key(cg) -> dict[tuple[int, object], dict[object, object]]:
    """The pending rows by (node, time stamp), which no two of them share."""
    rows = []
    for row in pending_rows(cg):
        alike = isinstance(row, RowsAlike)
        rows += row.rows(cg.client.mutate_row) if alike else [row]
    keyed = {(row.node, row.time_stamp): row.cells for row in rows}
    assert len(keyed) == len(rows)
    return keyed


class TestScope:
    def test_state_is_gone_on_an_error(self):
        """A failed edit's facts answering the next reads on the same object."""
        cg = _Graph(parents={5: 50})
        with pytest.raises(ValueError):
            with edit_scope(cg):
                set_children(cg, 60, ids(5), time_stamp=T1)
                raise ValueError("apply failed")
        assert cg.parents([5]) == {5: 50}
        assert new_nodes(cg).size == 0

    def test_second_scope_on_one_object_is_refused(self):
        """A second edit opened on an object wiping or sharing the first's facts."""
        cg = _Graph()
        with edit_scope(cg):
            set_children(cg, 60, ids(5), time_stamp=T1)
            with pytest.raises(RuntimeError, match="already"):
                with edit_scope(cg):
                    pass
            assert cg.parents([5]) == {5: 60}

    def test_a_scope_handed_no_maker_makes_no_new_ids(self):
        """A scope handed no maker refuses `take` and `id_maker`, so it makes no new IDs."""
        cg = _Graph()
        with edit_scope(cg):
            with pytest.raises(RuntimeError, match="makes no new IDs"):
                take(cg, 2 << 56, 1)
            with pytest.raises(RuntimeError, match="makes no new IDs"):
                id_maker(cg)

    @pytest.mark.parametrize(
        "state",
        [
            lambda cg: set_children(cg, 60, ids(5), time_stamp=T1),
            lambda cg: set_cross_edges(cg, 60, {}, time_stamp=T1),
            pending_rows,
        ],
    )
    def test_no_fact_outside_a_scope(self, state):
        """A fact stated with no edit open being dropped without a word."""
        with pytest.raises(RuntimeError, match="no edit is open"):
            state(_Graph())

    def test_added_pairs_outside_a_scope_are_none(self):
        """Pairs stated with no edit open refused, or kept for the next edit to read."""
        cg = _Graph()
        assert added_pairs(cg).shape == (0, 2)
        state_added(cg, edges((1, 2)))
        assert added_pairs(cg).shape == (0, 2)
        with edit_scope(cg):
            assert added_pairs(cg).shape == (0, 2)

    def test_added_pairs_accumulate_and_end_with_the_scope(self):
        """A statement hiding an earlier one, or pairs outliving their edit."""
        cg = _Graph()
        with edit_scope(cg):
            state_added(cg, edges((1, 2)))
            state_added(cg, edges((3, 4), (5, 6)))
            assert added_pairs(cg).tolist() == [[1, 2], [3, 4], [5, 6]]
            assert added_pairs(cg).dtype == basetypes.NODE_ID
        assert added_pairs(cg).shape == (0, 2)


class TestRead:
    def test_outside_a_scope_every_node_is_storage_s(self):
        """A node storage holds nothing of answered, or one it holds missed."""
        cg = _Graph(parents={5: 50})
        assert cg.parents(ids(5, 6)) == {5: 50}
        assert cg.asked == [[5, 6]]

    def test_a_request_the_edit_answers_none_of_is_storage_s_whole(self):
        """An open edit that knows none of the nodes asked leaving one out."""
        cg = _Graph(parents={5: 50})
        with edit_scope(cg):
            set_children(cg, 60, ids(7), time_stamp=T1)
            assert cg.parents(ids(5, 6)) == {5: 50}
        assert cg.asked == [[5, 6]]

    @pytest.mark.parametrize("stated", [False, True])
    def test_what_the_edit_states_is_told_though_storage_is_asked_nothing(self, stated):
        """No layer at or above the lowest asked: storage has none, the edit may."""
        cg = _Graph(cross_edges={8: {2: edges((8, 9))}})
        with edit_scope(cg):
            if stated:
                set_cross_edges(cg, 8, {2: edges((8, 60))}, time_stamp=T1)
            found = cg.cross_edges(ids(8), lowest=6)
        told = {8: {2: [[8, 60]]}} if stated else {}
        assert {
            n: {k: v.tolist() for k, v in d.items()} for n, d in found.items()
        } == told
        assert cg.asked == []

    def test_several_columns_are_laid_by_node_each_from_its_own_source(self):
        """A node's column answered by the edit and by storage, or by neither; a cell out
        of its node's place; a node asked twice answered once; a layer below the lowest
        asked read, or one the edit stated left out."""
        stored = {3: edges((7, 1)), 4: edges((7, 2), (7, 3))}
        cg = _Graph(
            parents={7: 70, 5: 50, 8: 80},
            children={7: ids(1, 2), 50: ids(5, 6)},
            cross_edges={7: stored, 8: {2: edges((8, 9)), 5: edges((8, 1))}},
        )
        columns = (PARENT, CHILD, CROSS_EDGES)
        with edit_scope(cg):
            set_children(cg, 60, ids(5), time_stamp=T1)
            set_cross_edges(cg, 8, {2: edges((8, 60))}, time_stamp=T1)
            correct_children(cg, 50, ids(6))
            asked = ids(8, 60, 7, 50, 5, 7, 99)
            cells = newest_cells(cg, asked, columns, lowest=4)
            alone = newest_cells(cg, asked, columns, lowest=4, stored=True)
        found = [
            (int(asked[at]), number, value.tolist())
            for at, number, value in zip(cells.row, cells.column.tolist(), cells.each())
        ]
        seven = [(7, 1, [1, 2]), (7, 0, [70]), (7, 4, [7, 2, 7, 3])]
        assert found[:3] == [(8, 2, [8, 60]), (8, 0, [80]), (60, 1, [5])]
        assert sorted(found[3:6]) == sorted(found[8:]) == sorted(seven)
        assert found[6:8] == [(50, 1, [6]), (5, 0, [60])]
        assert np.all(np.diff(cells.row) >= 0)
        assert not cells.values.flags.writeable
        eight = [at for at in np.flatnonzero(asked[alone.row] == 8)]
        assert sorted(alone.column[eight].tolist()) == [0, 5]
        assert [sorted(nodes) for nodes in cg.asked] == [[5, 7, 8, 50, 99], [60]]

    def test_the_edit_s_cells_alone_are_laid_by_node_as_any(self):
        """Every node's cell of one column before the next column's, storage giving none."""
        cg = _Graph()
        with edit_scope(cg):
            set_children(cg, 60, ids(5), time_stamp=T1)
            set_children(cg, 61, ids(6), time_stamp=T1)
            set_children(cg, 70, ids(60, 61), time_stamp=T1)
            cells = newest_cells(cg, ids(60, 61), (PARENT, CHILD))
        assert cells.row.tolist() == [0, 0, 1, 1]
        assert cells.column.tolist() == [0, 1, 0, 1]
        assert [value.tolist() for value in cells.each()] == [[70], [5], [70], [6]]
        assert cg.asked == []

    def test_stated_nodes_from_the_edit_and_one_storage_read_for_the_rest(self):
        """A stated node read from storage, or the rest read in more than one call."""
        cg = _Graph(parents={5: 50, 6: 51, 7: 52})
        with edit_scope(cg):
            set_children(cg, 60, ids(5), time_stamp=T1)
            assert cg.parents(ids(5, 6, 7)) == {5: 60, 6: 51, 7: 52}
        assert cg.asked == [[6, 7]]

    def test_stated_answer_ignores_the_read_time(self):
        """An unwritten fact hidden from a read made at an earlier time stamp."""
        cg = _Graph(parents={5: 50})
        with edit_scope(cg):
            set_children(cg, 60, ids(5), time_stamp=T2)
            assert cg.parents(ids(5), time_stamp=T1) == {5: 60}

    def test_stored_read_never_returns_an_unwritten_fact(self):
        """`stored=True` answering from the edit: the state before it began is lost."""
        cg = _Graph(parents={5: 50})
        with edit_scope(cg):
            set_children(cg, 60, ids(5), time_stamp=T1)
            assert cg.parents(ids(5), stored=True) == {5: 50}
            assert cg.children(ids(60), stored=True) == {}

    def test_a_stored_read_answers_a_correction_and_no_statement(self):
        """A stored read blind to a repair's correction or answering a statement, a
        plain read answering a correction over a statement of the cell, or a row
        carrying a correction."""
        cg = _Graph(parents={5: 50, 6: 51}, children={50: ids(5, 7), 51: ids(6)})
        with edit_scope(cg):
            correct_parent(cg, 5, 51)
            correct_children(cg, 50, ids(7))
            set_children(cg, 60, ids(5), time_stamp=T1)
            assert cg.parents(ids(5, 6), stored=True) == {5: 51, 6: 51}
            assert cg.parents(ids(5, 6)) == {5: 60, 6: 51}
            assert cg.children(ids(50), stored=True)[50].tolist() == [7]
            assert cg.children(ids(50))[50].tolist() == [7]
            assert cg.children(ids(60), stored=True) == {}
            assert {node for node, _ in rows_by_key(cg)} == {5, 60}

    def test_a_read_of_an_earlier_time_answers_storage_and_no_correction(self):
        """A node an earlier edit replaced, read at its own time to see what lay under
        it, answered with what a repair says of now: a cx edge holding it is lost."""
        cg = _Graph(parents={5: 50}, children={50: ids(5, 7)})
        with edit_scope(cg):
            correct_parent(cg, 5, 51, T1)
            correct_children(cg, 50, ids(7), T1)
            for stored in (False, True):
                early, late = {"time_stamp": T0}, {"time_stamp": T1}
                assert cg.parents(ids(5), stored=stored, **early) == {5: 50}
                assert cg.parents(ids(5), stored=stored, **late) == {5: 51}
                assert cg.parents(ids(5), stored=stored) == {5: 51}
                assert cg.children(ids(50), **early)[50].tolist() == [5, 7]
                assert cg.children(ids(50), **late)[50].tolist() == [7]

    def test_created_node_is_never_asked_of_storage(self):
        """A round trip for a node storage cannot hold: its parent, its cross edges."""
        cg = _Graph()
        with edit_scope(cg):
            set_children(cg, 60, ids(5), time_stamp=T1)
            assert cg.parents(ids(60)) == {}
            assert cg.cross_edges(ids(60)) == {}
        assert cg.asked == []

    def test_values_from_the_edit_cannot_be_changed_in_place(self):
        """A consumer changing a returned array or row and so the edit's fact."""
        cg = _Graph()
        with edit_scope(cg):
            set_children(cg, 60, ids(5, 6), time_stamp=T1)
            set_cross_edges(cg, 60, {3: edges((60, 70))}, time_stamp=T1)
            with pytest.raises(ValueError):
                cg.children(ids(60))[60][0] = 9
            with pytest.raises(ValueError):
                cg.cross_edges(ids(60))[60][3][0, 1] = 9
            assert cg.cross_edges(ids(60))[60][3].tolist() == [[60, 70]]

    def test_a_stated_array_is_the_edit_s_own(self):
        """A caller's array frozen under it, or its later change reaching the edit."""
        cg = _Graph()
        children = ids(5, 6)
        with edit_scope(cg):
            set_children(cg, 60, children, time_stamp=T1)
            children[0] = 9
            assert cg.children(ids(60))[60].tolist() == [5, 6]


class TestWrite:
    def test_children_and_parents_are_one_statement(self):
        """A node's children and its children's parents disagreeing, read or written."""
        cg = _Graph()
        with edit_scope(cg):
            set_children(cg, 60, ids(5, 6), time_stamp=T1)
            assert cg.children(ids(60))[60].tolist() == [5, 6]
            assert cg.parents(ids(5, 6)) == {5: 60, 6: 60}
            rows = rows_by_key(cg)
        assert set(rows) == {(60, T1), (5, T1), (6, T1)}
        assert rows[(60, T1)][CHILD].tolist() == [5, 6]
        assert rows[(5, T1)] == {PARENT: 60} and rows[(6, T1)] == {PARENT: 60}

    def test_cell_stated_three_times_is_one_row_with_its_last_value(self):
        """One batch carrying a cell twice, whose order storage does not promise."""
        cg = _Graph(cross_edges={7: {3: edges((7, 1))}})
        with edit_scope(cg):
            for partner in (10, 20, 30):
                set_cross_edges(cg, 7, {3: edges((7, partner))}, time_stamp=T1)
            rows = pending_rows(cg)
            assert cg.cross_edges(ids(7))[7][3].tolist() == [[7, 30]]
        assert len(rows) == 1
        assert rows[0].node == 7 and rows[0].time_stamp == T1
        assert list(rows[0].cells) == [CROSS_EDGES[3]]
        assert rows[0].cells[CROSS_EDGES[3]].tolist() == [[7, 30]]

    def test_child_restated_under_a_new_parent_is_written_the_last(self):
        """Two parent cells for one child at one time stamp, or the earlier one lost that
        is of another."""
        cg = _Graph()
        with edit_scope(cg):
            set_children(cg, 59, ids(5, 6), time_stamp=T2)
            set_children(cg, 60, ids(5, 6), time_stamp=T1)
            set_children(cg, 61, ids(5), time_stamp=T1)
            assert cg.parents(ids(5, 6)) == {5: 61, 6: 60}
            rows = rows_by_key(cg)
        parents = {key: row[PARENT] for key, row in rows.items() if PARENT in row}
        assert parents == {(5, T1): 61, (6, T1): 60, (5, T2): 59, (6, T2): 59}

    def test_children_that_hold_a_parent_alone_are_rows_alike(self):
        """A mutation built for each supervoxel of a node of thousands; or two for one
        node, its parent apart from what else the edit writes of it at that time."""
        cg = _Graph()
        with edit_scope(cg):
            set_children(cg, 60, ids(5, 6, 7), time_stamp=T1)
            set_children(cg, 70, ids(60, 8), time_stamp=T1)
            set_cross_edges(cg, 6, {3: edges((6, 9))}, time_stamp=T1)
            set_cross_edges(cg, 7, {3: edges((7, 9))}, time_stamp=T2)
            rows = pending_rows(cg)
        alike = [row for row in rows if isinstance(row, RowsAlike)]
        assert [
            (row.node_ids.tolist(), row.cells, row.time_stamp) for row in alike
        ] == [([5, 7], {PARENT: 60}, T1), ([8], {PARENT: 70}, T1)]
        others = [row for row in rows if not isinstance(row, RowsAlike)]
        assert {(row.node, row.time_stamp): PARENT in row.cells for row in others} == {
            (60, T1): True,
            (70, T1): False,
            (6, T1): True,
            (7, T2): False,
        }

    def test_an_id_that_must_not_be_written_is_met_wherever_it_stands(self):
        """One among the children, or the parent, of rows alike going out unseen."""
        cg, met = _Graph(), []
        with edit_scope(cg):
            set_children(cg, 60, ids(5, 6), time_stamp=T1)
            set_children(cg, 70, ids(60), time_stamp=T1)
            pending_rows(cg, met.append)
        assert set(met[0].tolist()) == {5, 6, 60, 70}

    def test_cross_edges_replace_the_node_s_whole(self):
        """A layer the last statement dropped still answered, or still written."""
        cg = _Graph()
        with edit_scope(cg):
            set_children(cg, 60, ids(5), time_stamp=T1)
            both = {3: edges((60, 70)), 4: edges((60, 80))}
            set_cross_edges(cg, 60, both, time_stamp=T1)
            set_cross_edges(cg, 60, {4: edges((60, 81))}, time_stamp=T1)
            assert list(cg.cross_edges(ids(60))[60]) == [4]
            row = rows_by_key(cg)[(60, T1)]
        assert set(row) == {CHILD, CROSS_EDGES[4]}
        assert row[CROSS_EDGES[4]].tolist() == [[60, 81]]

    def test_layers_limit_the_cells_written_not_the_answer(self):
        """An existing node's unchanged layers rewritten, or missing from a read."""
        cg = _Graph()
        whole = {2: edges((7, 1)), 3: edges((7, 60)), 4: edges((7, 61))}
        with edit_scope(cg):
            set_cross_edges(cg, 7, whole, time_stamp=T1, layers=[3, 4])
            assert set(cg.cross_edges(ids(7))[7]) == {2, 3, 4}
            rows = rows_by_key(cg)
        assert cg.asked == []
        assert set(rows) == {(7, T1)}
        assert set(rows[(7, T1)]) == {CROSS_EDGES[3], CROSS_EDGES[4]}

    def test_layers_written_add_up_over_statements(self):
        """A layer changed by an earlier statement lost when a later one lists fewer."""
        cg = _Graph()
        with edit_scope(cg):
            first = {3: edges((7, 60)), 4: edges((7, 61))}
            set_cross_edges(cg, 7, first, time_stamp=T1, layers=[3, 4])
            second = {3: edges((7, 60)), 4: edges((7, 62))}
            set_cross_edges(cg, 7, second, time_stamp=T1, layers=[4])
            row = rows_by_key(cg)[(7, T1)]
        assert row[CROSS_EDGES[3]].tolist() == [[7, 60]]
        assert row[CROSS_EDGES[4]].tolist() == [[7, 62]]

    def test_created_node_carries_its_final_cross_edges_at_its_own_time(self):
        """A created node's row left with edges a later statement, made at another
        time stamp, replaced; or that statement's own cells not written."""
        cg = _Graph()
        with edit_scope(cg):
            set_children(cg, 60, ids(5), time_stamp=T1)
            set_cross_edges(cg, 60, {3: edges((60, 70))}, time_stamp=T1)
            set_cross_edges(cg, 60, {3: edges((60, 71))}, time_stamp=None)
            rows = rows_by_key(cg)
        assert rows[(60, T1)][CROSS_EDGES[3]].tolist() == [[60, 71]]
        assert rows[(60, None)] == {CROSS_EDGES[3]: rows[(60, T1)][CROSS_EDGES[3]]}

    def test_created_node_restated_by_layers_still_carries_them_all(self):
        """A created node's row cut down to the layers a partner update listed."""
        cg = _Graph()
        with edit_scope(cg):
            set_children(cg, 60, ids(5), time_stamp=T1)
            whole = {3: edges((60, 70)), 4: edges((60, 80))}
            set_cross_edges(cg, 60, whole, time_stamp=T1, layers=[4])
            row = rows_by_key(cg)[(60, T1)]
        assert set(row) == {CHILD, CROSS_EDGES[3], CROSS_EDGES[4]}

    def test_storage_s_value_never_replaces_the_edit_s_write(self):
        """A stored layer answered over the edit's own write of it, which still lands."""
        cg = _Graph()
        with edit_scope(cg):
            set_cross_edges(cg, 7, {3: edges((7, 60))}, time_stamp=T1)
            later = {3: edges((7, 1)), 4: edges((7, 61))}
            set_cross_edges(cg, 7, later, time_stamp=T1, layers=[4])
            answer = cg.cross_edges(ids(7))[7]
            row = rows_by_key(cg)[(7, T1)]
        assert answer[3].tolist() == row[CROSS_EDGES[3]].tolist() == [[7, 60]]
        assert row[CROSS_EDGES[4]].tolist() == [[7, 61]]

    def test_a_write_at_another_time_keeps_its_value(self):
        """A created node's write at another time stamp given its final value."""
        cg = _Graph()
        with edit_scope(cg):
            set_children(cg, 60, ids(5), time_stamp=T1)
            set_cross_edges(cg, 60, {3: edges((60, 70))}, time_stamp=T2)
            set_cross_edges(cg, 60, {3: edges((60, 71))}, time_stamp=T1)
            rows = rows_by_key(cg)
        assert set(rows[(60, T2)]) == {CROSS_EDGES[3]}
        assert rows[(60, T2)][CROSS_EDGES[3]].tolist() == [[60, 70]]
        assert rows[(60, T1)][CROSS_EDGES[3]].tolist() == [[60, 71]]

    def test_a_dropped_layer_of_a_stored_node_keeps_its_earlier_write(self):
        """A layer the last whole statement left out still answered, or the edit's
        earlier write of it lost."""
        cg = _Graph()
        with edit_scope(cg):
            both = {3: edges((7, 60)), 4: edges((7, 61))}
            set_cross_edges(cg, 7, both, time_stamp=T1)
            set_cross_edges(cg, 7, {4: edges((7, 62))}, time_stamp=T1)
            assert list(cg.cross_edges(ids(7))[7]) == [4]
            row = rows_by_key(cg)[(7, T1)]
        assert row[CROSS_EDGES[3]].tolist() == [[7, 60]]
        assert row[CROSS_EDGES[4]].tolist() == [[7, 62]]

    def test_stored_fact_is_read_back_and_never_written(self):
        """Rows the caller already persists written again, or their node passed
        off as one the edit created."""
        cg = _Graph(parents={5: 50})
        with edit_scope(cg):
            set_children(cg, 50, ids(5, 6), time_stamp=T1, stored=True)
            assert cg.children(ids(50))[50].tolist() == [5, 6]
            assert cg.parents(ids(6)) == {6: 50}
            assert pending_rows(cg) == []
            assert new_nodes(cg).size == 0
            # 50 is in storage: what the edit did not state of it is storage's.
            cg.cross_edges(ids(50))
        assert len(cg.asked) == 1

    def test_new_nodes_are_the_created_ones_in_order(self):
        """The stale-edge finder handed a node the edit only gave cross edges, or
        none of the edit's own."""
        cg = _Graph()
        assert new_nodes(cg).tolist() == []
        with edit_scope(cg):
            set_children(cg, 61, ids(5), time_stamp=T1)
            set_children(cg, 60, ids(6), time_stamp=T1)
            set_cross_edges(cg, 7, {3: edges((7, 60))}, time_stamp=T1)
            assert new_nodes(cg).tolist() == [61, 60]
            assert new_nodes(cg).dtype == basetypes.NODE_ID

    def test_building_rows_leaves_the_edit_as_it_was(self):
        """Building the rows changing what readers answer or what a second call
        builds."""
        cg = _Graph()
        with edit_scope(cg):
            set_children(cg, 60, ids(5), time_stamp=T1)
            set_cross_edges(cg, 60, {3: edges((60, 70))}, time_stamp=T1)
            first = rows_by_key(cg)
            assert rows_by_key(cg).keys() == first.keys()
            assert cg.parents(ids(5)) == {5: 60}


class TestOnGraph:
    """The module under the readers of a graph in storage."""

    def _build(self, gen_graph):
        cg, sv = build_graph(
            gen_graph,
            n_layers=4,
            supervoxels={"a0": SV(), "a1": SV(seg=1), "b": SV(x=1)},
            edges=[("a0", "a1", 0.5), ("a0", "b", inf)],
        )
        a0, b = np.uint64(sv["a0"]), np.uint64(sv["b"])
        l2_a, l2_b = cg.get_parents(ids(a0, b))
        new_id = cg.get_node_id(np.uint64(4242), chunk_id=cg.get_chunk_id(l2_a))
        return cg, a0, b, l2_a, l2_b, new_id

    def test_public_readers_answer_the_edit_then_storage(self, gen_graph):
        """A public reader passing the edit by, or keeping its fact past the scope."""
        cg, a0, b, l2_a, l2_b, new_id = self._build(gen_graph)
        with edit_scope(cg):
            set_children(cg, new_id, ids(a0), time_stamp=T1)
            assert cg.get_parent(a0) == new_id
            assert cg.get_parents(ids(a0, b)).tolist() == [new_id, l2_b]
            assert cg.get_children(new_id).tolist() == [a0]
            assert cg.get_children([new_id, l2_b])[new_id].tolist() == [a0]
            assert cg.get_cross_chunk_edges([new_id]) == {new_id: {}}
            assert cg.get_parent(new_id) is None
        assert cg.get_parent(a0) == l2_a
        assert cg.get_children(new_id).size == 0

    def test_stored_and_history_reads_are_storage_s(self, gen_graph):
        """An unwritten parent returned as stored state, or as a node's history."""
        cg, a0, _, l2_a, _, new_id = self._build(gen_graph)
        with edit_scope(cg):
            set_children(cg, new_id, ids(a0), time_stamp=T1)
            assert cg.get_parent(a0, stored=True) == l2_a
            assert cg.get_parents(ids(a0), stored=True).tolist() == [l2_a]
            assert cg.get_root(a0, stored=True) == cg.get_root(l2_a, stored=True)
            assert cg.get_roots(ids(a0), stored=True)[0] != new_id
            assert cg.get_children(new_id, stored=True).size == 0
            assert [p for p, _ in cg.get_parent(a0, latest=False)] == [l2_a]
            history = cg.get_parents(ids(a0), current=False)
            assert [p for p, _ in history[0]] == [l2_a]

    def test_cross_edges_keep_the_layer_filter_for_stated_nodes(self, gen_graph):
        """A stated node answered with cross edges below its own layer."""
        cg, a0, _, _, _, new_id = self._build(gen_graph)
        partner = cg.get_node_id(np.uint64(4243), chunk_id=cg.get_chunk_id(new_id))
        stated = {1: edges((new_id, partner)), 2: edges((new_id, partner))}
        with edit_scope(cg):
            set_children(cg, new_id, ids(a0), time_stamp=T1)
            set_cross_edges(cg, new_id, stated, time_stamp=T1)
            assert list(cg.get_cross_chunk_edges([new_id])[new_id]) == [2]

    def test_without_an_edit_each_reader_sends_its_own_request(self, gen_graph):
        """A reader sending a second request, or none, with no edit open."""
        cg, a0, _, l2_a, _, _ = self._build(gen_graph)
        client = cg.client
        with patch.object(client, "read_nodes", wraps=client.read_nodes) as read_nodes:
            assert cg.get_parent(a0) == l2_a
            assert a0 in cg.get_children(l2_a)
            assert cg.get_parents(ids(a0)).tolist() == [l2_a]
            assert a0 in cg.get_children([l2_a])[l2_a]
            cg.get_cross_chunk_edges([l2_a])
            assert read_nodes.call_count == 5

    def test_pool_threads_read_children_as_one_thread_does(self, gen_graph):
        """A thread handed the graph reading storage's answer, or none, for a node
        the edit stated on another thread."""
        cg, a0, _, l2_a, l2_b, new_id = self._build(gen_graph)
        requests = [[new_id, l2_a], [l2_b], [new_id], [l2_a, l2_b, new_id]] * 8

        def read(request):
            children_d = cg.get_children(request)
            return {int(node): children_d[node].tolist() for node in request}

        with edit_scope(cg):
            set_children(cg, new_id, ids(a0), time_stamp=T1)
            alone = [read(request) for request in requests]
            with ThreadPool(8) as pool:
                pooled = pool.map(read, requests)
                bare = pool.map(cg.get_children, [new_id] * 16)
        assert pooled == alone
        assert alone[2] == {int(new_id): [int(a0)]}
        assert all(children.tolist() == [a0] for children in bare)

    def test_the_edit_s_read_cache_lives_one_edit_scope_a_raise_included(
        self, gen_graph
    ):
        """i.5: a read inside a scope not repeating its first answer once storage
        changes behind the client, or the cache or its stand-in outliving the scope, a
        raise out of the scope included."""
        cg, a0, _, l2_a, _, _ = self._build(gen_graph)
        # The client's own write, past the stand-in: the edit's cache hears nothing.
        client = cg.client

        def behind(parent):
            row = client.mutate_row(
                serializers.serialize_uint64(a0),
                {PARENT: np.uint64(parent)},
                time_stamp=get_valid_timestamp(None),
            )
            client.write([row])

        with edit_scope(cg):
            assert cg.client is not client
            assert cg.get_parent(a0) == l2_a
            behind(7)
            assert cg.get_parent(a0) == l2_a
        assert cg.client is client
        assert cg.get_parent(a0) == 7
        with pytest.raises(ValueError, match="failed"):
            with edit_scope(cg):
                assert cg.get_parent(a0) == 7
                behind(8)
                assert cg.get_parent(a0) == 7
                raise ValueError("the edit failed")
        assert cg.client is client
        assert cg.get_parent(a0) == 8

    def test_an_edit_scope_inside_a_request_scope_reads_through_its_cache(
        self, gen_graph, monkeypatch
    ):
        """i.1: an edit scope under a request scope asking storage again for a row the
        request scope read, making a cache of its own, or closing the request's."""
        cg, a0, _, l2_a, _, _ = self._build(gen_graph)
        client = cg.client
        reads = StorageReads(monkeypatch, client)
        with request_scope(cg):
            outer = cg.client
            assert isinstance(outer, read_scope.CachedClient)
            reads.phase = "request"
            assert cg.get_parent(a0) == l2_a
            reads.phase = "edit"
            with edit_scope(cg):
                assert cg.client is outer
                assert cg.get_parent(a0) == l2_a
            assert cg.client is outer
            assert cg.get_parent(a0) == l2_a
        assert cg.client is client
        assert int(a0) in reads.asked["request"]
        assert not reads.asked["edit"]

    def test_a_lock_read_inside_a_request_scope_goes_to_storage(self, gen_graph):
        """i.3: a root's lock cell read inside a request scope answered from a read made
        before the lock was written."""
        cg, a0, _, _, _, _ = self._build(gen_graph)
        root = cg.get_root(a0)
        with request_scope(cg):
            assert not cg.client.read_node(root, properties=LOCK)
            with locks.RootLock(cg, root) as lock:
                held = cg.client.read_node(root, properties=LOCK)
                stamp = cg.client.get_consolidated_lock_timestamp(
                    ids(root), ids(lock.operation_id)
                )
        assert [cell.value for cell in held] == [lock.operation_id]
        assert stamp is not None

    def test_two_copies_sharing_a_client_keep_their_own_caches(self, gen_graph):
        """i.7: a second graph object over one client refused its edit scope, or a write
        through one's cache changing the answer the other's cache kept."""
        cg, a0, _, l2_a, _, _ = self._build(gen_graph)
        first, second = copy.copy(cg), copy.copy(cg)
        with edit_scope(first), edit_scope(second):
            assert first.get_parent(a0) == second.get_parent(a0) == l2_a
            row = first.client.mutate_row(
                serializers.serialize_uint64(a0),
                {PARENT: np.uint64(7)},
                time_stamp=get_valid_timestamp(None),
            )
            first.client.write([row])
            assert first.get_parent(a0) == 7
            assert second.get_parent(a0) == l2_a
        assert first.client is second.client is cg.client
        assert cg.get_parent(a0) == 7

    def test_four_pool_threads_read_the_edit_s_facts_and_storage(self, gen_graph):
        """i.6: a pool thread inside a scope missing a fact the edit stated, or
        storage's answer for a node the edit stated nothing of."""
        cg, a0, b, l2_a, l2_b, new_id = self._build(gen_graph)

        def read(_):
            parents = cg.get_parents(ids(a0, b)).tolist()
            children = cg.get_children([new_id, l2_a, l2_b])
            return parents, {
                int(node): kids.tolist() for node, kids in children.items()
            }

        with edit_scope(cg):
            set_children(cg, new_id, ids(a0), time_stamp=T1)
            alone = read(None)
            with ThreadPoolExecutor(max_workers=4) as pool:
                pooled = list(pool.map(read, range(16)))
        assert alone[0] == [new_id, l2_b]
        assert alone[1][int(new_id)] == [a0] and a0 in alone[1][int(l2_a)]
        assert pooled == [alone] * 16

    def test_reads_through_both_layers_answer_the_edit_then_storage(self, gen_graph):
        """t.3: an edit's reads through its facts and the edit's read cache, against
        storage overlaid by the model: a stated cell always wins, and a `stored` read
        gets storage and the corrections."""
        cg, a0, b, l2_a, _, new_id = self._build(gen_graph)
        old = []
        for node in (a0, b):
            while node is not None and node not in old:
                old.append(node)
                node = cg.get_parent(node)
        old = [int(node) for node in old]
        old += [int(sv) for sv in cg.get_children(l2_a) if int(sv) not in old]
        parents = {node: int(cg.get_parent(node) or 0) for node in old}
        children = {node: tuple(cg.get_children(node).tolist()) for node in old}
        parents = {node: parent for node, parent in parents.items() if parent}
        children = {node: kids for node, kids in children.items() if kids}
        made = cg.get_node_id(np.uint64(4243), chunk_id=cg.get_chunk_id(l2_a))
        news = [int(new_id), int(made)]
        supervoxels = [node for node in old if node not in children]
        asked = st.lists(
            st.sampled_from(old + news), min_size=1, max_size=4, unique=True
        )

        class BothLayers(RuleBasedStateMachine):
            def __init__(self):
                super().__init__()
                self.model = _Model(parents, children)
                self.scope = edit_scope(cg)
                self.scope.__enter__()

            def teardown(self):
                self.scope.__exit__(None, None, None)

            @rule(
                node=st.sampled_from(news),
                kids=st.lists(st.sampled_from(supervoxels), min_size=1, unique=True),
            )
            def state(self, node, kids):
                set_children(cg, node, ids(*kids), time_stamp=T1)
                self.model.state(node, kids, stored=False)

            @rule(column=_COLUMNS, node=st.sampled_from(old), value=_values(old))
            def correct(self, column, node, value):
                _correct_both(cg, self.model, column, node, value)

            @rule(column=_COLUMNS, nodes=asked, stored=st.booleans())
            def read(self, column, nodes, stored):
                self.compare(column, nodes, stored)

            @invariant()
            def every_node_reads_as_the_model(self):
                for column in (PARENT, CHILD):
                    for stored in (False, True):
                        self.compare(column, old + news, stored)

            def compare(self, column, nodes, stored):
                """One read of `nodes` through both layers, against the model's."""
                want = [self.model.answer(column, node, stored) for node in nodes]
                if column is PARENT:
                    got = cg.get_parents(ids(*nodes), stored=stored, fail_to_zero=True)
                    assert got.tolist() == [parent or 0 for parent in want]
                    return
                got = cg.get_children(ids(*nodes), stored=stored)
                assert [got[node].tolist() for node in ids(*nodes)] == [
                    list(kids or ()) for kids in want
                ]

            @rule(
                column=_COLUMNS, node=st.sampled_from(old + news), stored=st.booleans()
            )
            def read_one(self, column, node, stored):
                want = self.model.answer(column, node, stored)
                if column is PARENT:
                    assert cg.get_parent(np.uint64(node), stored=stored) == want
                    return
                got = cg.get_children(np.uint64(node), stored=stored)
                assert got.tolist() == list(want or ())

        run_state_machine_as_test(
            BothLayers,
            settings=settings(
                max_examples=30,
                stateful_step_count=20,
                deadline=None,
                database=None,
                derandomize=True,
            ),
        )

    def test_cross_chunk_merge_writes_no_cell_twice(self, gen_graph):
        """A new node written as its neighbour's partner and again as itself: one
        batch holding a cell twice, with whichever value storage applies last."""
        cg, sv = build_graph(
            gen_graph, n_layers=4, supervoxels={"a": SV(), "b": SV(x=1)}
        )
        client, stated, batch = type(cg.client), {}, []
        mutate_row, write = client.mutate_row, GraphEditOperation._write

        def state(self, row_key, columns, time_stamp=None):
            # Each backend's record is its own; the cells it was made of are not.
            record = mutate_row(self, row_key, columns, time_stamp)
            stated[id(record)] = [
                (row_key, column.family_id, column.key, time_stamp)
                for column in columns
            ]
            return record

        def capture(operation, lock, timestamp, roots, l2ids, affected_records, old):
            batch.extend(affected_records)
            return write(
                operation, lock, timestamp, roots, l2ids, affected_records, old
            )

        with (
            patch.object(client, "mutate_row", state),
            patch.object(GraphEditOperation, "_write", capture),
        ):
            result = cg.add_edges("Jane Doe", [sv["a"], sv["b"]], affinities=0.3)
        assert len(result.new_root_ids) == 1
        for record in batch:
            if isinstance(record, SharedCell):
                row_key, column, _, time_stamp = record
                cell = (row_key, column.family_id, column.key, time_stamp)
                stated[id(record)] = [cell]
            elif isinstance(record, RowsAlike):
                stated[id(record)] = [
                    (key, column.family_id, column.key, record.time_stamp)
                    for key in serializers.serialize_uint64_batch(record.node_ids)
                    for column in record.cells
                ]
        cells = [cell for record in batch for cell in stated[id(record)]]
        assert len(cells) > len(batch) > 0
        assert len(cells) == len(set(cells))


class TestSwap:
    """The real IDs an edit's placeholders become, put in its stated cells."""

    def test_the_swap_reaches_every_stated_key_and_value(self):
        """
        A placeholder left as a row's node, a parent, a child, a cross edge or a
        created node, or a stated array left writable after the swap.
        """
        cg = _Graph(cross_edges={7: {3: edges((7, 8))}})
        real = {61: np.uint64(161), 70: np.uint64(170)}
        with edit_scope(cg):
            set_children(cg, 61, ids(5, 6), time_stamp=T1)
            set_children(cg, 70, ids(61), time_stamp=T1)
            set_cross_edges(cg, 61, {3: edges((61, 7))}, time_stamp=T1)
            # Layer 4 is storage's, stated beside the layer 3 write.
            both = {3: edges((7, 61)), 4: edges((7, 61))}
            set_cross_edges(cg, 7, both, time_stamp=T1, layers=[3])
            roots, children = swap_ids(cg, real, [ids(70), ids(61, 5)])
            assert roots.tolist() == [170] and children.tolist() == [161, 5]
            assert new_nodes(cg).tolist() == [161, 170]
            assert cg.parents(ids(5, 6, 161)) == {5: 161, 6: 161, 161: 170}
            assert cg.children(ids(170))[170].tolist() == [161]
            assert cg.cross_edges(ids(7))[7][4].tolist() == [[7, 161]]
            assert not cg.children(ids(170))[170].flags.writeable
            rows = rows_by_key(cg)
            assert {node for node, _ in rows} == {5, 6, 7, 161, 170}
            assert rows[(7, T1)][CROSS_EDGES[3]].tolist() == [[7, 161]]
            assert rows[(161, T1)][CROSS_EDGES[3]].tolist() == [[161, 7]]


_COLUMNS = st.sampled_from([PARENT, CHILD])


def _values(nodes):
    """A correction's value among `nodes`; a parent's is the first of them."""
    return st.lists(st.sampled_from(nodes), min_size=1, max_size=3, unique=True)


def _correct_both(cg, model, column, node, value) -> None:
    """Correct `node`'s cell of `column` in the edit open on `cg`, and in `model`."""
    if column is PARENT:
        correct_parent(cg, node, np.uint64(value[0]))
        model.corrected[PARENT][node] = value[0]
    else:
        correct_children(cg, node, ids(*value))
        model.corrected[CHILD][node] = tuple(value)


class _Model:
    """What an open edit's readers answer, by this module's rules, over dicts of storage:
    a stated cell's last write, else the value it was told storage holds, then a
    correction, then storage; a `stored` read answers a correction, then storage."""

    def __init__(self, parents, children):
        #: Each cell written, by its node, its time stamp and its column.
        self.cells = {}
        self.storage = {PARENT: parents, CHILD: children}
        self.written = {PARENT: {}, CHILD: {}}
        self.seeds = {PARENT: {}, CHILD: {}}
        self.corrected = {PARENT: {}, CHILD: {}}
        self.created = set()

    def state(self, node, children, stored, time_stamp=T1) -> None:
        cells = [(PARENT, child, node) for child in children]
        cells.append((CHILD, node, tuple(children)))
        for column, key, value in cells:
            if not stored:
                self.written[column][key] = value
                self.cells[key, time_stamp, column] = value
            elif key not in self.written[column]:
                self.seeds[column][key] = value
        if not stored:
            self.created.add(node)

    def swap(self, real) -> None:
        def swapped(value):
            if isinstance(value, tuple):
                return tuple(real.get(one, one) for one in value)
            return real.get(value, value)

        for column in (PARENT, CHILD):
            for cells in (self.written[column], self.seeds[column]):
                moved = {
                    real.get(key, key): swapped(value) for key, value in cells.items()
                }
                cells.clear()
                cells.update(moved)
        self.created = {real.get(node, node) for node in self.created}
        self.cells = {
            (real.get(node, node), *of): swapped(value)
            for (node, *of), value in self.cells.items()
        }

    def answer(self, column, node, stored):
        """The value a read answers for `node`'s cell of `column`; None for no row."""
        layers = [self.corrected[column]]
        if not stored:
            layers = [self.written[column], self.seeds[column], *layers]
        for layer in layers:
            if node in layer:
                return layer[node]
        if not stored and node in self.created:
            return None
        return self.storage[column].get(node)


#: t.2's storage: supervoxels 1 to 6 under nodes 11 to 13, and those under 21.
_STORED_PARENTS = {1: 11, 2: 11, 3: 12, 4: 12, 5: 13, 6: 13, 11: 21, 12: 21, 13: 21}
_STORED_CHILDREN = {11: (1, 2), 12: (3, 4), 13: (5, 6), 21: (11, 12, 13)}
_OLD = tuple(sorted({*_STORED_PARENTS, *_STORED_CHILDREN}))
#: The placeholders t.2's edit states, and the real IDs its swap gives them.
_REAL = {61: 161, 62: 162, 63: 163}


class _EditAgainstAModel(RuleBasedStateMachine):
    """t.2: each read of an open edit, plain or `stored`, equals the model's answer."""

    def __init__(self):
        super().__init__()
        children = {node: ids(*kids) for node, kids in _STORED_CHILDREN.items()}
        self.cg = _Graph(parents=dict(_STORED_PARENTS), children=children)
        self.model = _Model(_STORED_PARENTS, _STORED_CHILDREN)
        self.scope = edit_scope(self.cg)
        self.scope.__enter__()
        self.swapped = False

    def teardown(self):
        self.scope.__exit__(None, None, None)

    @rule(
        node=st.sampled_from((11, 12, *_REAL)),
        kids=st.lists(st.sampled_from((*range(1, 7), 61, 62)), min_size=1, max_size=3),
        stored=st.booleans(),
        time_stamp=st.sampled_from((T1, T1, T2)),
    )
    def state(self, node, kids, stored, time_stamp):
        # A node among its own children would state its parent cell twice in one fact.
        kids = list(dict.fromkeys(kid for kid in kids if kid != node)) or [1]
        set_children(self.cg, node, ids(*kids), time_stamp=time_stamp, stored=stored)
        self.model.state(node, kids, stored, time_stamp)

    @rule(column=_COLUMNS, node=st.sampled_from(_OLD), value=_values(_OLD))
    def correct(self, column, node, value):
        _correct_both(self.cg, self.model, column, node, value)

    @invariant()
    def rows(self):
        """Each cell written is in one row of its node and time stamp, with the last value
        stated for it."""
        for held in (rows_by_key(self.cg), written_cells(self.cg)):
            cells = {
                (int(node), time_stamp, column): (
                    tuple(value.tolist()) if column is CHILD else int(value)
                )
                for (node, time_stamp), row in held.items()
                for column, value in row.items()
            }
            assert cells == self.model.cells

    @precondition(lambda self: not self.swapped)
    @rule()
    def swap(self):
        swap_ids(self.cg, {node: np.uint64(real) for node, real in _REAL.items()})
        self.model.swap(_REAL)
        self.swapped = True

    @rule(
        column=_COLUMNS,
        nodes=st.lists(
            st.sampled_from((*_OLD, *_REAL, *_REAL.values())),
            min_size=1,
            max_size=4,
            unique=True,
        ),
        stored=st.booleans(),
    )
    def read(self, column, nodes, stored):
        reader = self.cg.parents if column is PARENT else self.cg.children
        got = reader(ids(*nodes), stored=stored)
        got = {int(node): np.asarray(value).tolist() for node, value in got.items()}
        want = {node: self.model.answer(column, node, stored) for node in nodes}
        assert got == {
            node: list(value) if isinstance(value, tuple) else value
            for node, value in want.items()
            if value is not None
        }


def test_an_edit_s_reads_equal_storage_overlaid_by_its_facts():
    """t.2: stated cells, plain and `stored` reads, corrections and the placeholder swap,
    each read equal to storage's dicts overlaid by what the edit stated or corrected."""
    run_state_machine_as_test(
        _EditAgainstAModel,
        settings=settings(
            max_examples=150,
            stateful_step_count=30,
            deadline=None,
            database=None,
            derandomize=True,
        ),
    )


@pytest.mark.parametrize(
    "drop",
    [
        lambda graph: cache.forget(graph),
        lambda graph: cache.forget(graph, [1]),
        lambda graph: graph.client.write([]),
        lambda graph: graph.client.delete_rows(),
    ],
    ids=["forget", "forget one", "write", "any other change"],
)
def test_what_a_request_worked_out_goes_with_its_rows_and_ends_with_it(drop):
    """A row written, or dropped, can hold another value when it is read again. A read
    drops none."""

    class Written(_Client):
        write = delete_rows = lambda self, *_: None

    graph = _Graph(parents={1: 2})
    graph.client = Written(graph.client.rows)
    with request_scope(graph):
        cache.worked_out(graph)["asked"] = "answer"
        with edit_scope(graph):
            assert graph.parents([1]) == {1: 2}
            assert cache.worked_out(graph) == {"asked": "answer"}
        drop(graph)
        assert cache.worked_out(graph) == {}
        cache.worked_out(graph)["asked"] = "answer"
    assert cache.worked_out(graph) == {}


class TestReadAhead:
    """What `read_ahead` began is given once, and only while no row was forgotten."""

    @staticmethod
    def _begun(graph) -> list[str]:
        """A read of a row begun ahead, which gives way once, as one sent to storage does;
        what is told of its end."""
        ended = []

        def read():
            try:
                overlap.sent()
                return graph.parents([1])
            finally:
                ended.append("ended")

        cache.read_ahead(graph, read)
        return ended

    @staticmethod
    def _graph(takes_turns: bool = True) -> _Graph:
        graph = _Graph(parents={1: 2})
        graph.client.takes_turns = takes_turns
        return graph

    def test_it_is_given_once(self):
        graph = self._graph()
        with request_scope(graph):
            ended = self._begun(graph)
            assert not ended
            assert cache.taken_ahead(graph) == {1: 2} and ended
            assert cache.taken_ahead(graph) is None

    @pytest.mark.parametrize("rows", [None, [7]], ids=["every row", "one"])
    def test_it_goes_with_any_row_forgotten(self, rows):
        graph = self._graph()
        with request_scope(graph):
            ended = self._begun(graph)
            cache.forget(graph, rows)
            assert ended and cache.taken_ahead(graph) is None
        assert not graph.asked

    def test_it_ends_with_the_request(self):
        graph = self._graph()
        with request_scope(graph):
            ended = self._begun(graph)
        assert ended and not graph.asked
        assert cache.taken_ahead(graph) is None

    def test_a_client_that_waits_for_each_call_begins_none(self):
        graph = self._graph(takes_turns=False)
        with request_scope(graph):
            assert not self._begun(graph)
            assert cache.taken_ahead(graph) is None
        assert not graph.asked


def test_forgetting_with_no_request_open_does_nothing():
    """Nothing is kept outside a request, so there is nothing to drop."""
    client = SimpleNamespace()
    graph = SimpleNamespace(client=client)
    assert cache.forget(graph) is None and cache.forget(graph, [1]) is None
    assert graph.client is client and not vars(client)
