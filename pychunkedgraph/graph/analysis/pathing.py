import datetime
import typing

import graph_tool
import numpy as np
from kvdbclient.id_arrays import find_sorted, isin, unique

from pychunkedgraph.graph import attributes, basetypes, types
from pychunkedgraph.graph.utils import flatgraph

from ..cache import newest_cells
from ..edges.stale import get_stale_nodes, lay_under
from ..edges.utils import active_pairs, edge_file_pairs
from ..exceptions import ListedTwice
from ..subgraph import get_subgraph_nodes


def get_first_shared_parent(
    cg, first_node_id: np.uint64, second_node_id: np.uint64, time_stamp=None
):
    """
    Get the common parent of first_node_id and second_node_id with the lowest layer.
    Returns None if the two nodes belong to different root ids.
    :param first_node_id: np.uint64
    :param second_node_id: np.uint64
    :return: np.uint64 or None
    """
    first_node_parent_ids = set()
    second_node_parent_ids = set()
    cur_first_node_parent = first_node_id
    cur_second_node_parent = second_node_id
    while cur_first_node_parent is not None or cur_second_node_parent is not None:
        if cur_first_node_parent is not None:
            first_node_parent_ids.add(cur_first_node_parent)
        if cur_second_node_parent is not None:
            second_node_parent_ids.add(cur_second_node_parent)
        if cur_first_node_parent in second_node_parent_ids:
            return cur_first_node_parent
        if cur_second_node_parent in first_node_parent_ids:
            return cur_second_node_parent
        if cur_first_node_parent is not None:
            cur_first_node_parent = cg.get_parent(
                cur_first_node_parent, time_stamp=time_stamp
            )
        if cur_second_node_parent is not None:
            cur_second_node_parent = cg.get_parent(
                cur_second_node_parent, time_stamp=time_stamp
            )
    return None


def get_children_at_layer(
    cg,
    agglomeration_id: np.uint64,
    layer: int,
    allow_lower_layers: bool = False,
):
    """
    Get the children of agglomeration_id that have layer = layer.
    :param agglomeration_id: np.uint64
    :param layer: int
    :return: [np.uint64]
    """
    nodes_to_query = [agglomeration_id]
    children_at_layer = []
    while True:
        children = cg.get_children(nodes_to_query, flatten=True)
        children_layers = cg.get_chunk_layers(children)
        if allow_lower_layers:
            stop_layer_mask = children_layers <= layer
        else:
            stop_layer_mask = children_layers == layer
        continue_layer_mask = children_layers > layer
        found_children_at_layer = children[stop_layer_mask]
        children_at_layer.append(found_children_at_layer)
        nodes_to_query = children[continue_layer_mask]
        if not np.any(nodes_to_query):
            break
    return np.concatenate(children_at_layer)


def get_lvl2_edge_list(
    cg,
    node_id: np.uint64,
    bbox: typing.Optional[typing.Sequence[typing.Sequence[int]]] = None,
    time_stamp: typing.Optional[datetime.datetime] = None,
):
    """get an edge list of lvl2 ids for a particular node

    :param cg: ChunkedGraph object
    :param node_id: np.uint64 that you want the edge list for
    :param bbox: Optional[Sequence[Sequence[int]]] a bounding box to limit the search
    :param time_stamp: a time at which the node was in use, by default that of its making
    """

    if bbox is None:
        # maybe temporary, this was the old implementation
        lvl2_ids = get_children_at_layer(cg, node_id, 2)
    else:
        lvl2_ids = get_subgraph_nodes(
            cg,
            node_id,
            bbox=bbox,
            bbox_is_coordinate=True,
            return_layers=[2],
            return_flattened=True,
        )

    # protect in case there are no lvl2 ids
    if len(lvl2_ids) == 0:
        return types.empty_2d.copy()
    if time_stamp is None:
        (time_stamp,) = cg.get_node_timestamps(
            [node_id], return_numpy=False, normalize=True
        )
    below = cg.get_chunk_layer(np.uint64(node_id))
    return _edges_between(cg, lvl2_ids, below, time_stamp)


def _edges_between(
    cg, nodes: np.ndarray, below: int, time_stamp: datetime.datetime
) -> np.ndarray:
    """
    The pairs that a cx edge joins, each once, of `nodes`: level 2 nodes under one node of
    layer `below`, in use at `time_stamp`. Their supervoxel edges would not tell: a node
    made by an edit stores none.

    A cell can hold a partner by another ID, of a node since replaced or of one above
    level 2. That can stand for several of them, and the cells at the far ends need not
    tell which, as they can do the same: the edge files do.
    """
    columns = (attributes.Connectivity.CrossChunkEdge,)
    cells = newest_cells(cg, nodes, columns, time_stamp=time_stamp)
    edges = cells.values.reshape(-1, 2)
    # One of `below` or a higher layer leads out of that node's chunk.
    edges = edges[np.repeat(cells.column, cells.size // 2) < below]
    known = isin(edges[:, 1], nodes)
    links, edges = edges[known], edges[~known]
    level2 = cg.get_chunk_layers(edges[:, 1]) == 2
    replaced = get_stale_nodes(cg, edges[level2, 1], time_stamp)
    other = edges[~level2 | isin(edges[:, 1], replaced)]
    found = _looked_up(cg, other, time_stamp)
    links = np.concatenate([links, found[isin(found[:, 1], nodes)]])
    return unique(np.sort(links, axis=1), axis=0)


def _looked_up(cg, edges: np.ndarray, time_stamp: datetime.datetime) -> np.ndarray:
    """
    `edges`, from level 2 nodes to any node, live or replaced, as edges to the level 2
    nodes in use at `time_stamp` that the other stands for: those at the far ends of the
    active supervoxel edges that lay under it. One read of the edge files for all.
    """
    if len(edges) == 0:
        return types.empty_2d
    nodes = unique(edges[:, 0])
    try:
        pairs_d = edge_file_pairs(cg, nodes, time_stamp)
    except ListedTwice as damage:
        # Nodes that list one supervoxel, as only a damaged object has: each is asked for
        # by itself, as one read would give the supervoxel's edges to one of them alone.
        pairs_d = {}
        for part in (nodes[~isin(nodes, damage.nodes)], *damage.nodes[:, None]):
            pairs_d.update(edge_file_pairs(cg, part, time_stamp))
    of_each = [pairs_d[node] for node in edges[:, 0]]
    pairs = np.concatenate(of_each)
    edges = np.repeat(edges, [len(one) for one in of_each], axis=0)
    under = lay_under(cg, pairs[:, 1], edges[:, 1])
    pairs, edges = pairs[under], edges[under]
    active = active_pairs(cg, pairs, time_stamp)
    far = cg.get_parents(pairs[active, 1], time_stamp=time_stamp)
    return np.column_stack([edges[active, 0], far])


def find_l2_shortest_path(
    cg, source_l2_id: np.uint64, target_l2_id: np.uint64, time_stamp=None
):
    """
    Find a path of level 2 ids that connect two level 2 node ids through cross chunk edges.
    Return a list of level 2 ids representing this path, empty if there is none.
    Return None if the two level 2 ids do not belong to the same object.
    :param cg: ChunkedGraph object
    :param source_l2_id: np.uint64
    :param target_l2_id: np.uint64
    :return: [np.uint64] or None
    """
    if source_l2_id == target_l2_id:
        return np.array([source_l2_id], dtype=basetypes.NODE_ID)

    # Get the cross-chunk edges that we need to build the graph
    shared_parent_id = get_first_shared_parent(
        cg, source_l2_id, target_l2_id, time_stamp
    )
    if shared_parent_id is None:
        return None

    edge_array = get_lvl2_edge_list(cg, shared_parent_id, time_stamp=time_stamp)
    # Create a graph-tool graph of the mapped cross-chunk-edges
    weighted_graph, _, _, graph_indexed_l2_ids = flatgraph.build_gt_graph(
        edge_array, is_directed=False
    )

    # Find the shortest path from the source_l2_id to the target_l2_id
    ends = np.array([source_l2_id, target_l2_id], dtype=basetypes.NODE_ID)
    source_graph_id, target_graph_id = find_sorted(graph_indexed_l2_ids, ends)
    if source_graph_id < 0 or target_graph_id < 0:
        return types.empty_1d.copy()
    source_vertex = weighted_graph.vertex(source_graph_id)
    target_vertex = weighted_graph.vertex(target_graph_id)
    vertex_list, _ = graph_tool.topology.shortest_path(
        weighted_graph, source=source_vertex, target=target_vertex
    )

    # Remap the graph-tool ids to lvl2 ids and return the path
    vertex_indices = [weighted_graph.vertex_index[vertex] for vertex in vertex_list]
    l2_traversal_path = graph_indexed_l2_ids[vertex_indices]
    return l2_traversal_path


def compute_rough_coordinate_path(cg, l2_ids):
    """
    Given a list of l2_ids, return a list of rough coordinates representing
    the path the l2_ids form.
    :param cg: ChunkedGraph object
    :param l2_ids: Sequence[np.uint64]
    :return: [np.ndarray]
    """
    coordinate_path = []
    for l2_id in l2_ids:
        chunk_center = cg.get_chunk_coordinates(l2_id) + np.array([0.5, 0.5, 0.5])
        coordinate = (
            chunk_center * np.array(cg.meta.graph_config.CHUNK_SIZE)
            + cg.meta.voxel_bounds[:, 0]
        )
        coordinate = coordinate * cg.meta.resolution
        coordinate = coordinate.astype(np.float32)
        coordinate_path.append(coordinate)
    return coordinate_path
