# pylint: disable=invalid-name, missing-docstring, c-extension-no-member

from functools import cache
from itertools import chain

import fastremap
import numpy as np
from kvdbclient.id_arrays import intersect1d, isin, unique


def build_gt_graph(
    edges, weights=None, is_directed=True, make_directed=False, hashed=False
):
    """Builds a graph_tool graph
    :param edges: n x 2 numpy array
    :param weights: numpy array of length n
    :param is_directed: bool
    :param make_directed: bool
    :param hashed: bool
    :return: graph, capacities
    """
    from ._graph_tool import Graph

    edges = np.array(edges, np.uint64)
    if weights is not None:
        assert len(weights) == len(edges)
        weights = np.array(weights)

    unique_ids, edges = unique(edges, return_inverse=True)
    edges = edges.reshape(-1, 2)

    edges = np.array(edges)

    if make_directed:
        is_directed = True
        edges = np.concatenate([edges, edges[:, [1, 0]]])

        if weights is not None:
            weights = np.concatenate([weights, weights])

    weighted_graph = Graph(directed=is_directed)
    weighted_graph.add_edge_list(edge_list=edges, hashed=hashed)

    if weights is not None:
        cap = weighted_graph.new_edge_property("float", vals=weights)
    else:
        cap = None
    return weighted_graph, cap, edges, unique_ids


def remap_ids_from_graph(graph_ids, unique_ids):
    return unique_ids[graph_ids]


def connected_components(graph):
    """Computes connected components of graph_tool graph
    :param graph: graph_tool.Graph
    :return: np.array of len == number of nodes
    """
    from ._graph_tool import Graph, topology

    assert isinstance(graph, Graph)

    cc_labels = topology.label_components(graph)[0].a

    if len(cc_labels) == 0:
        return []

    idx_sort = np.argsort(cc_labels)
    _, idx_start = unique(cc_labels[idx_sort], return_index=True)

    return np.split(idx_sort, idx_start[1:])


def components(pairs, ids) -> list[np.ndarray]:
    """The groups `pairs`, N x 2, join, each of `ids` in one, alone in its own when no
    pair holds it."""
    pairs = np.asarray(pairs, dtype=np.uint64).reshape(-1, 2)
    ids = np.asarray(ids, dtype=np.uint64)
    edges = np.concatenate([pairs, np.column_stack([ids, ids])])
    graph, _, _, graph_ids = build_gt_graph(edges, make_directed=True)
    return [graph_ids[one] for one in connected_components(graph)]


def neighboring_edges(graph, vertex_id):
    """
    Returns vertex and edge lists of a seed vertex,
    in the same format as compute_filtered_paths.
    """
    add_v = []
    add_e = []
    v0 = graph.vertex(vertex_id)
    neibs = v0.out_neighbors()
    for v in neibs:
        add_v.append(v)
        add_e.append(graph.edge(v, v0))
    return [add_v], [add_e], [1]


def intersect_nodes(paths_v_s, paths_v_y):
    inds_s = unique([int(v) for v in chain.from_iterable(paths_v_s)])
    inds_y = unique([int(v) for v in chain.from_iterable(paths_v_y)])
    return intersect1d(inds_s, inds_y)


def harmonic_mean_paths(x):
    return np.power(np.prod(x), 1 / len(x))


def compute_filtered_paths(
    graph,
    capacity,
    team_vertex_ids,
    intersect_vertices,
):
    """
    The shortest path between each two of `team_vertex_ids`, in the order of the pairs,
    that meets none of `intersect_vertices`: its vertices, its edges and its length, an
    edge's being one over its affinity. One search from a vertex finds its paths to all
    that follow it. Raises an `AssertionError` where two of them are not connected.
    """
    from ._graph_tool import GraphView, topology

    kept = np.full(graph.num_vertices(), True)
    kept[intersect_vertices] = False
    view = GraphView(graph, vfilt=graph.new_vertex_property("bool", vals=kept))
    length = capacity.copy()
    length.a = 1 / (length.a + np.finfo(np.float64).eps)

    @cache
    def step(one, other):
        """The edge from `one` to `other`, and the least length of those between them."""
        edges = view.get_in_edges(other, [length])
        return graph.edge(one, other), edges[edges[:, 0] == one, 2].min()

    paths_v, paths_e, lengths = [], [], []
    # Raises for one that is among `intersect_vertices`.
    team = [int(view.vertex(one)) for one in team_vertex_ids]
    if len(team) > 1 and np.isnan(length.a).any():
        raise ValueError("An affinity is not a number.")
    for at, source in enumerate(team[:-1], 1):
        _, before = topology.shortest_distance(
            view, source=source, target=team[at:], weights=length, pred_map=True
        )
        for target in team[at:]:
            path = _path_to(target, before.a)
            assert len(path) > 1, "Two points are not connected."
            steps = [step(*pair) for pair in zip(path, path[1:])]
            paths_v.append(path)
            paths_e.append([edge for edge, _ in steps])
            lengths.append(np.sum([long for _, long in steps]))
    return paths_v, paths_e, lengths


def _path_to(target: int, before: np.ndarray) -> list[int]:
    """The vertices to `target` from where its search began, by the one `before` each: a
    vertex the search began at, or never came to, is before itself."""
    path = [target]
    while before[path[-1]] != path[-1]:
        path.append(int(before[path[-1]]))
    return path[::-1]


def remove_overlapping_edges(paths_v_s, paths_e_s, paths_v_y, paths_e_y):
    """Remove vertices that are in the paths from both teams"""
    iverts = intersect_nodes(paths_v_s, paths_v_y)
    if len(iverts) == 0:
        return paths_e_s, paths_e_y, False
    else:
        path_e_s_out = [
            [
                e
                for e in chain.from_iterable(paths_e_s)
                if not np.any(isin([int(e.source()), int(e.target())], iverts))
            ]
        ]
        path_e_y_out = [
            [
                e
                for e in chain.from_iterable(paths_e_y)
                if not np.any(isin([int(e.source()), int(e.target())], iverts))
            ]
        ]
        return path_e_s_out, path_e_y_out, True


def check_connectedness(vertices, edges, expected_number=1):
    """Returns True if the augmenting edges still form a single connected component"""
    from ._graph_tool import Graph, topology

    paths_inds = unique([int(v) for v in chain.from_iterable(vertices)])
    edge_list_inds = np.array(
        [[int(e.source()), int(e.target())] for e in chain.from_iterable(edges)]
    )

    rmap = {v: ii for ii, v in enumerate(paths_inds)}
    edge_list_remap = fastremap.remap(edge_list_inds, rmap)

    g2 = Graph(directed=False)
    g2.add_vertex(n=len(paths_inds))
    if len(edge_list_remap) > 0:
        g2.add_edge_list(np.atleast_2d(edge_list_remap))

    _, count = topology.label_components(g2)
    return len(count) == expected_number


def reverse_edge(graph, edge):
    """Returns the complementary edge"""
    return graph.edge(edge.target(), edge.source())


def adjust_affinities(graph, capacity, paths_e, value=np.finfo(np.float32).max):
    """Set affinity of a subset of paths to a particular value (typically the largest double)."""
    capacity = capacity.copy()

    e_array = np.array(
        [(int(e.source()), int(e.target())) for e in chain.from_iterable(paths_e)]
    )
    if len(e_array) > 0:
        e_array = np.sort(e_array, axis=1)
        e_array = unique(e_array, axis=0)
        e_list = [graph.edge(e[0], e[1]) for e in e_array]
    else:
        e_list = []

    for edge in e_list:
        capacity[edge] = value
        # Capacity is a symmetric directed network
        capacity[reverse_edge(graph, edge)] = value
    return capacity


def flatten_edge_list(paths_e):
    return unique(
        [
            (int(e.source()), int(e.target()))
            for e in chain.from_iterable(x for x in paths_e)
        ]
    )
