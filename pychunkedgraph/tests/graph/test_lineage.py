"""Tests for pychunkedgraph.graph.lineage: which roots came of a root, and of which it came."""

from datetime import datetime, timedelta, UTC
from typing import NamedTuple

import pytest

from pychunkedgraph.graph import attributes
from pychunkedgraph.graph.chunkedgraph import ChunkedGraph
from pychunkedgraph.graph.lineage import (
    get_latest_root_id,
    get_future_root_ids,
    get_past_root_ids,
    get_root_id_history,
    lineage_graph,
    get_previous_root_ids,
    _get_node_properties,
)

from ..helpers import SV, build_graph

#: Before every edit of these tests, and after.
_BEFORE = datetime.now(UTC) - timedelta(days=20)
_AFTER = datetime.now(UTC) + timedelta(days=365)


class Twice(NamedTuple):
    """Three objects merged one after another: `old`, their roots, the first two of which
    became `middle`, and that with the third `last`."""

    cg: ChunkedGraph
    old: list[int]
    middle: int
    last: int


@pytest.fixture
def twice(gen_graph) -> Twice:
    cg, (first, *others) = _three(gen_graph)
    old = [int(cg.get_root(one)) for one in (first, *others)]
    made = [
        int(cg.add_edges("user", [first, one], affinities=[0.3]).new_root_ids[0])
        for one in others
    ]
    return Twice(cg, old, *made)


def _three(gen_graph):
    """Three supervoxels of one chunk, none joined."""
    names = {f"a{at}": SV(seg=at) for at in range(3)}
    cg, sv = build_graph(gen_graph, n_layers=2, supervoxels=names)
    return cg, list(sv.values())


def test_the_latest_roots(twice):
    for root in (*twice.old, twice.middle, twice.last):
        assert get_latest_root_id(twice.cg, root).tolist() == [twice.last]


def test_the_roots_that_came_of_one(twice):
    cg, old, middle, last = twice
    assert get_future_root_ids(cg, old[0]).tolist() == sorted([middle, last])
    assert get_future_root_ids(cg, old[2]).tolist() == [last]
    assert get_future_root_ids(cg, last).size == 0
    assert get_future_root_ids(cg, old[0], time_stamp=_BEFORE).size == 0


def test_the_roots_one_came_of(twice):
    cg, old, middle, last = twice
    assert get_past_root_ids(cg, last).tolist() == sorted([*old, middle])
    assert get_past_root_ids(cg, middle).tolist() == sorted(old[:2])
    assert get_past_root_ids(cg, old[0]).size == 0
    assert get_past_root_ids(cg, last, time_stamp=_AFTER).size == 0


def test_the_history_is_both_with_the_root_between(twice):
    """Neither the past of a root in its future, nor the other way round."""
    cg, old, middle, last = twice
    past, future = sorted(old[:2]), [last]
    for times, found in (
        ({}, [*past, middle, *future]),
        ({"time_stamp_past": _AFTER}, [middle, *future]),
        ({"time_stamp_future": _BEFORE}, [*past, middle]),
        ({"time_stamp_past": _AFTER, "time_stamp_future": _BEFORE}, [middle]),
    ):
        assert get_root_id_history(cg, middle, **times).tolist() == found


def test_the_lineage_graph_leads_from_each_root_to_those_that_replaced_it(twice):
    cg, old, middle, last = twice
    first = {(old[0], middle), (old[1], middle), (middle, last)}
    assert set(lineage_graph(cg, middle).edges) == first
    assert set(lineage_graph(cg, [last]).edges) == {*first, (old[2], last)}
    alone = lineage_graph(cg, [last], timestamp_past=_AFTER, timestamp_future=_AFTER)
    assert list(alone.nodes) == [last] and not alone.edges


def test_the_roots_just_before_one(twice):
    cg, old, middle, last = twice
    found = get_previous_root_ids(cg, [middle, last])
    assert {root: sorted(ids.tolist()) for root, ids in found.items()} == {
        middle: sorted(old[:2]),
        last: sorted([middle, old[2]]),
    }


def test_a_node_s_properties_name_the_operation_that_replaced_it(merged):
    """And the time of its children; a node nothing replaced names none."""
    for root, named in ((merged.old[0], merged.operation_id), (merged.root, None)):
        entry = merged.cg.client.read_node(root)
        told = _get_node_properties(entry)
        made = entry[attributes.Hierarchy.Child][0].timestamp
        assert told["timestamp"] == made.timestamp()
        assert told.get("operation_id") == named
