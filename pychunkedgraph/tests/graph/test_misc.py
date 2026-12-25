"""Tests for pychunkedgraph.graph.misc"""

from datetime import timedelta

import pytest

from pychunkedgraph.graph.misc import (
    get_latest_roots,
    get_delta_roots,
    get_proofread_root_ids,
    get_agglomerations,
    get_activated_edges,
)

from ..helpers import SV, build_graph, edges, fake_timestamp
from ...graph import attributes
from ...graph.edges import Edges


def _made_at(merged):
    """The time of the merge."""
    column = attributes.OperationLogs.OperationTimeStamp
    row = merged.cg.client.read_node(merged.operation_id, properties=column)
    return row[0].value


def test_the_latest_roots_are_those_no_edit_replaced_by_then(merged):
    before = _made_at(merged) - timedelta(milliseconds=1)
    assert sorted(get_latest_roots(merged.cg, before)) == sorted(merged.old)
    assert get_latest_roots(merged.cg).tolist() == [merged.root]
    assert get_latest_roots(merged.cg, fake_timestamp() - timedelta(1)).size == 0


@pytest.mark.parametrize(
    "since, any_edit", [(timedelta(0), True), (timedelta(1), False)]
)
def test_what_edits_since_a_time_made_and_replaced(merged, since, any_edit):
    since += _made_at(merged)
    made, old = ([merged.root], sorted(merged.old)) if any_edit else ([], [])
    new, expired = get_delta_roots(merged.cg, since)
    assert (new.tolist(), sorted(expired)) == (made, old)
    replaced, new = get_proofread_root_ids(merged.cg, start_time=since)
    assert (new.tolist(), sorted(replaced)) == (made, old)


def test_each_edge_goes_with_the_level_2_node_of_its_first_end():
    """1, 2 and 3 lie under the node 100, 4 and 5 under 200, 6 alone under 300."""
    children = {100: [1, 2, 3], 200: [4, 5], 300: [6]}
    kinds = [[(1, 2), (2, 3), (4, 5)], [(3, 4), (4, 3)], [(5, 9)]]
    within, between, across = (Edges(*edges(*kind).T) for kind in kinds)
    parents = {sv: node for node, svs in children.items() for sv in svs}
    found = get_agglomerations(children, within, between, across, parents)
    pairs = {
        node: [
            list(map(tuple, kind.get_pairs().tolist()))
            for kind in (one.in_edges, one.out_edges, one.cross_edges)
        ]
        for node, one in found.items()
    }
    assert pairs == {
        100: [[(1, 2), (2, 3)], [(3, 4)], []],
        200: [[(4, 5)], [(4, 3)], [(5, 9)]],
        300: [[], [], []],
    }
    assert {node: one.supervoxels for node, one in found.items()} == children
    assert [one.node_id for one in found.values()] == list(children)


class TestGetActivatedEdges:
    def test_two_objects_no_edge_joins_have_none(self, merged):
        """What joined them is a fake edge, which its own merge stored."""
        found = get_activated_edges(merged.cg, merged.operation_id)
        assert found.tolist() == []

    @pytest.mark.timeout(30)
    def test_an_edge_a_later_merge_stored_is_none_of_the_merge_s(self, gen_graph):
        """The undo of the merge would cut the later merge's edge with it."""
        cg, sv = build_graph(
            gen_graph,
            n_layers=4,
            supervoxels={
                "a": SV(),
                "a1": SV(seg=1),
                "b": SV(x=1),
                "b1": SV(x=1, seg=1),
            },
            edges=[("a", "a1", 0.5), ("b", "b1", 0.5)],
        )
        merge = cg.add_edges("user", [sv["a"], sv["b"]], affinities=[0.3])
        cg.remove_edges("user", source_ids=sv["a"], sink_ids=sv["b"], mincut=False)
        cg.add_edges("user", [sv["a1"], sv["b1"]], affinities=[0.3])
        assert get_activated_edges(cg, merge.operation_id).tolist() == []
