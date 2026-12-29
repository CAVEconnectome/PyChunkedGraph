"""Tests for pychunkedgraph.graph.utils.flatgraph"""

from itertools import combinations

import numpy as np
import pytest

from pychunkedgraph.graph.utils.flatgraph import (
    build_gt_graph,
    components,
    compute_filtered_paths,
    connected_components,
    remap_ids_from_graph,
    neighboring_edges,
    harmonic_mean_paths,
    remove_overlapping_edges,
    check_connectedness,
    adjust_affinities,
    flatten_edge_list,
)


def _graph(*pairs):
    """An undirected graph of `pairs` of vertices numbered from 0."""
    return build_gt_graph(np.array(pairs, dtype=np.uint64), is_directed=False)[0]


def _edges(graph, *pairs) -> list:
    return [graph.edge(*pair) for pair in pairs]


@pytest.mark.parametrize(
    "asked, directed, stored",
    [
        ({}, True, [[0, 1], [1, 2]]),
        ({"is_directed": False}, False, [[0, 1], [1, 2]]),
        ({"make_directed": True}, True, [[0, 1], [1, 2], [1, 0], [2, 1]]),
    ],
)
def test_a_graph_is_built_over_the_ids_numbered_in_their_order(asked, directed, stored):
    """An edge's weight goes with it, and with its reverse where one is added."""
    pairs = np.array([[100, 200], [200, 300]], dtype=np.uint64)
    graph, capacity, edges, ids = build_gt_graph(pairs, weights=[0.5, 0.9], **asked)
    assert graph.is_directed() == directed and graph.num_vertices() == 3
    assert ids.tolist() == [100, 200, 300] and edges.tolist() == stored
    assert graph.get_edges().tolist() == stored
    weights = [capacity[graph.edge(*pair)] for pair in stored]
    assert weights == [0.5, 0.9] * (len(stored) // 2)
    assert build_gt_graph(pairs, **asked)[1] is None
    assert remap_ids_from_graph([0, 2], ids).tolist() == [100, 300]


class TestAboveFastremapsLine:
    """`build_gt_graph` and `connected_components` over 512 ids and more, as numpy's
    `unique` gave them."""

    def test_answers_as_numpy(self):
        from pychunkedgraph.graph.utils._graph_tool import topology

        rng = np.random.default_rng(512)
        ids = rng.choice(2**40, size=900, replace=False).astype(np.uint64)
        pairs = ids[rng.integers(0, ids.size, size=(1500, 2))] + np.uint64(2**58)
        graph, _, g_edges, unique_ids = build_gt_graph(pairs, is_directed=False)
        expected_ids, expected_edges = np.unique(pairs, return_inverse=True)
        assert unique_ids.dtype == expected_ids.dtype and unique_ids.size > 512
        assert unique_ids.tolist() == expected_ids.tolist()
        assert g_edges.tolist() == expected_edges.reshape(-1, 2).tolist()
        labels = topology.label_components(graph)[0].a
        order = np.argsort(labels)
        _, starts = np.unique(labels[order], return_index=True)
        expected = np.split(order, starts[1:])
        ccs = connected_components(graph)
        assert len(ccs) == len(expected) > 1
        assert [cc.tolist() for cc in ccs] == [cc.tolist() for cc in expected]


@pytest.mark.parametrize(
    "pairs, groups",
    [
        ([(0, 1), (2, 3)], [[0, 1], [2, 3]]),
        ([(0, 1), (1, 2)], [[0, 1, 2]]),
    ],
)
def test_the_vertices_edges_join_are_one_component(pairs, groups):
    """So are the ids pairs join, one asked for that no pair holds alone in its own."""
    found = connected_components(_graph(*pairs))
    assert sorted(sorted(one.tolist()) for one in found) == groups
    found = components(np.array(pairs) + 100, [101, 7])
    named = [[at + 100 for at in group] for group in groups]
    assert sorted(sorted(one.tolist()) for one in found) == [[7], *named]


class TestNeighboringEdges:
    def test_basic(self):
        """Build graph 0-1-2 (undirected), neighboring_edges(graph, 1) returns neighbors of vertex 1."""
        edges = np.array([[0, 1], [1, 2]], dtype=np.uint64)
        graph, cap, g_edges, unique_ids = build_gt_graph(edges, is_directed=False)
        add_v, add_e, weights = neighboring_edges(graph, 1)
        # Should return one list of vertices and one list of edges
        assert len(add_v) == 1
        assert len(add_e) == 1
        # Vertex 1 has two neighbors (0 and 2) in undirected graph
        neighbor_ids = sorted([int(v) for v in add_v[0]])
        assert len(neighbor_ids) == 2
        assert 0 in neighbor_ids
        assert 2 in neighbor_ids
        # Should return edges corresponding to those neighbors
        assert len(add_e[0]) == 2
        # Weights is always [1]
        assert weights == [1]

    def test_isolated_vertex(self):
        """A vertex with no out-neighbors returns empty lists."""
        # Build a directed graph: 0->1. Vertex 1 has no out-neighbors.
        edges = np.array([[0, 1]], dtype=np.uint64)
        graph, cap, g_edges, unique_ids = build_gt_graph(edges, is_directed=True)
        add_v, add_e, weights = neighboring_edges(graph, 1)
        assert len(add_v) == 1
        assert len(add_v[0]) == 0
        assert len(add_e) == 1
        assert len(add_e[0]) == 0


@pytest.mark.parametrize("seed", range(4))
def test_the_paths_among_points_are_those_a_search_for_each_two_finds(seed):
    """Whichever of equally long ones, over several edges between two vertices, and none
    where the vertices left out part two points."""
    from pychunkedgraph.graph.utils._graph_tool import GraphView, topology

    rng, parted = np.random.default_rng(seed), 0
    for _ in range(50):
        count = int(rng.integers(12, 40))
        line = np.column_stack([np.arange(count - 1), np.arange(1, count)])
        pairs = np.concatenate([line, rng.integers(0, count, size=(count // 2, 2))])
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]
        weights = rng.choice([0.1, 0.2, 0.5], size=len(pairs))
        graph, capacity, *_ = build_gt_graph(pairs, weights, make_directed=True)
        points, left_out = np.split(rng.permutation(count)[:8], [5])
        kept = graph.new_vertex_property("bool", vals=~np.isin(range(count), left_out))
        view, length = GraphView(graph, vfilt=kept), capacity.copy()
        length.a = 1 / (length.a + np.finfo(np.float64).eps)
        each = [
            topology.shortest_path(view, *map(view.vertex, pair), weights=length)
            for pair in combinations(points, 2)
        ]
        if not all(edges for _, edges in each):
            with pytest.raises(AssertionError):
                compute_filtered_paths(graph, capacity, points, left_out)
            parted += 1
            continue
        vertices, edges, lengths = compute_filtered_paths(
            graph, capacity, points, left_out
        )
        assert vertices == [list(map(int, one)) for one, _ in each]
        ends = [[(int(e.source()), int(e.target())) for e in one] for _, one in each]
        assert edges == [_edges(graph, *one) for one in ends]
        assert lengths == [np.sum([length[e] for e in one]) for _, one in each]
    assert 0 < parted < 50


def test_no_path_is_told_beside_an_affinity_that_is_no_number():
    """Though none would go over its edge."""
    pairs = np.array([[0, 1], [1, 2], [1, 3]], dtype=np.uint64)
    graph, capacity, *_ = build_gt_graph(pairs, [0.5, 0.5, np.nan], make_directed=True)
    with pytest.raises(ValueError, match="not a number"):
        compute_filtered_paths(graph, capacity, [0, 2], [])


@pytest.mark.parametrize("values, mean", [([4, 16], 8.0), ([9], 9.0)])
def test_the_mean_over_paths_is_the_geometric_one(values, mean):
    assert harmonic_mean_paths(values) == mean


@pytest.mark.parametrize(
    "one, other, kept, overlap",
    [
        ([0, 1], [2, 3], [[(0, 1)], [(2, 3)]], False),
        ([0, 1, 2], [2, 3], [[(0, 1)], []], True),
        ([0, 1, 2], [1, 2, 3], [[], []], True),
    ],
)
def test_edges_at_a_vertex_the_paths_of_both_teams_pass_are_dropped(
    one, other, kept, overlap
):
    graph = _graph((0, 1), (1, 2), (2, 3))
    asked = []
    for path in (one, other):
        vertices = [graph.vertex(at) for at in path]
        asked += [[vertices], [_edges(graph, *zip(path, path[1:]))]]
    *found, checked = remove_overlapping_edges(*asked)
    assert found == [[_edges(graph, *pairs)] for pairs in kept] and checked is overlap


@pytest.mark.parametrize(
    "pairs, connected", [([(0, 1), (1, 2), (2, 3)], True), ([(0, 1), (2, 3)], False)]
)
def test_a_teams_vertices_are_connected_when_its_edges_join_them_all(pairs, connected):
    graph = _graph(*pairs)
    vertices = [[graph.vertex(at) for at in range(4)]]
    found = check_connectedness(vertices, [_edges(graph, *pairs)], expected_number=1)
    assert found is connected


def test_the_affinity_of_a_path_is_set_both_ways_in_a_copy():
    pairs = np.array([[0, 1], [1, 2]], dtype=np.uint64)
    graph, before, *_ = build_gt_graph(pairs, weights=[0.5, 0.8], make_directed=True)
    after = adjust_affinities(graph, before, [_edges(graph, (0, 1))], value=999.0)
    ends = [(0, 1), (1, 0), (1, 2), (2, 1)]
    told = [[held[graph.edge(*pair)] for pair in ends] for held in (before, after)]
    assert told == [[0.5, 0.5, 0.8, 0.8], [999.0, 999.0, 0.8, 0.8]]


def test_the_edges_of_paths_are_told_by_their_vertices():
    graph = _graph((0, 1), (1, 2), (2, 3))
    paths = [_edges(graph, (0, 1), (1, 2)), _edges(graph, (2, 3))]
    assert flatten_edge_list(paths).tolist() == [0, 1, 2, 3]
