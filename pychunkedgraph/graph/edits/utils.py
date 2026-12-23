"""
Helpers the edit's steps share: flipping old and new ids, the old hierarchy, the edges an
edit touches, batched descendants, and which nodes' cx edges a resolution changed.
"""

import datetime
from collections import defaultdict
from typing import Dict, Iterable, Tuple

import numpy as np

from .. import basetypes
from .. import types
from ..chunks.hierarchy import get_chunk_coords_over
from ..chunks.utils import get_chunk_ids_from_coords
from ..edges.utils import unmatched_sources
from ..utils import unique


def flip_ids(id_map, node_ids):
    """
    returns old or new ids according to the map
    """
    ids = [np.asarray(list(id_map[id_]), dtype=basetypes.NODE_ID) for id_ in node_ids]
    ids.append(types.empty_1d)  # concatenate needs at least one array
    return np.concatenate(ids).astype(basetypes.NODE_ID)


def _init_old_hierarchy(cg, nodes: np.ndarray, parent_ts: datetime.datetime = None):
    """
    Old hierarchy of each of `nodes`, from itself to its root: `{layer: node}`, held
    under the node and under each of its parents. An edit's are level 2 nodes.
    """
    layers = cg.get_chunk_layers(nodes).tolist()
    old_hierarchy_d = {id_: {layer: id_} for id_, layer in zip(nodes, layers)}
    node_layer_parent_map = cg.get_all_parents_dict_multiple(
        nodes, time_stamp=parent_ts
    )
    for id_ in nodes:
        layer_parent_d = node_layer_parent_map[id_]
        old_hierarchy_d[id_].update(layer_parent_d)
        for parent in layer_parent_d.values():
            old_hierarchy_d[parent] = old_hierarchy_d[id_]
    return old_hierarchy_d


def _analyze_affected_edges(
    cg, atomic_edges: Iterable[np.ndarray], parent_ts: datetime.datetime = None
) -> Tuple[Iterable, Dict]:
    """
    Returns l2 edges within chunk and self edges for nodes in cross chunk edges.

    Also returns new cross edges dicts for nodes crossing chunk boundary.
    """
    supervoxels = unique(atomic_edges)
    # The edge files of the pairs' own chunks: the level 2 step or its proof reads each.
    cg.read_chunk_edges_ahead(np.unique(cg.get_chunk_ids_from_node_ids(supervoxels)))
    parents = cg.get_parents(supervoxels, time_stamp=parent_ts)
    sv_parent_d = dict(zip(supervoxels.tolist(), parents))
    edge_layers = cg.get_cross_chunk_edges_layer(atomic_edges)
    parent_edges = [
        [sv_parent_d[edge_[0]], sv_parent_d[edge_[1]]]
        for edge_ in atomic_edges[edge_layers == 1]
    ]

    cross_edges_d = defaultdict(lambda: defaultdict(list))
    for layer in range(2, cg.meta.layer_count):
        layer_edges = atomic_edges[edge_layers == layer]
        if not layer_edges.size:
            continue
        for edge in layer_edges:
            parent0 = sv_parent_d[edge[0]]
            parent1 = sv_parent_d[edge[1]]
            cross_edges_d[parent0][layer].append([parent0, parent1])
            cross_edges_d[parent1][layer].append([parent1, parent0])
            parent_edges.extend([[parent0, parent0], [parent1, parent1]])
    # Convert inner Python lists to typed numpy arrays to avoid
    # dtype promotion issues when concatenated with uint64 arrays.
    for node_id in cross_edges_d:
        for layer in cross_edges_d[node_id]:
            cross_edges_d[node_id][layer] = np.array(
                cross_edges_d[node_id][layer], dtype=basetypes.NODE_ID
            ).reshape(-1, 2)
    return parent_edges, cross_edges_d


def _reaching(cg, nodes: np.ndarray, sought: np.ndarray) -> np.ndarray:
    """
    Whether one of `sought` can be under each of `nodes`: a node's chunk holds the chunk
    of every node under it.
    """
    layers, coords = cg.get_chunk_layers_and_coordinates(sought)
    over = [types.empty_1d]
    for layer in np.unique(cg.get_chunk_layers(nodes)):
        low = layers < layer
        held = get_chunk_coords_over(cg.meta, coords[low], layers[low], layer)
        over.append(get_chunk_ids_from_coords(cg.meta, layer, held))
    return np.isin(cg.get_chunk_ids_from_node_ids(nodes), np.concatenate(over))


def _get_descendants_batch(
    cg, node_ids: list[int], sought: np.ndarray
) -> dict[int, np.ndarray]:
    """
    The descendants of each of `node_ids` that are among `sought`, by the children each
    node lists, one read a level, a node read only where one of `sought` can be under it:
    `{node_id: descendants}`. A node several list is followed for the last of them alone.
    """
    found = {node: [types.empty_1d] for node in node_ids}
    # The nodes to follow, and beside each the place of the asked node it is under.
    nodes, under = np.array(node_ids, dtype=basetypes.NODE_ID), np.arange(len(node_ids))
    while nodes.size:
        reaching = _reaching(cg, nodes, sought)
        nodes, under = nodes[reaching], under[reaching]
        children_d = cg.get_children(nodes) if nodes.size else {}
        lists = [children_d[node] for node in nodes]
        children = np.concatenate([types.empty_1d, *lists]).astype(basetypes.NODE_ID)
        under = np.repeat(under, [len(one) for one in lists])
        held = np.isin(children, sought)
        for place in np.unique(under[held]):
            found[node_ids[place]].append(children[held & (under == place)])
        upper = cg.get_chunk_layers(children) > 2
        # Each node once, where it is listed first, under the last asked node over it.
        last = dict(zip(children[upper].tolist(), under[upper].tolist()))
        nodes = np.fromiter(last, dtype=basetypes.NODE_ID, count=len(last))
        under = np.fromiter(last.values(), dtype=int, count=len(last))
    return {node: np.concatenate(parts) for node, parts in found.items()}


def _changed_sources(
    before: Dict[int, np.ndarray], after: Dict[int, np.ndarray]
) -> np.ndarray:
    """
    The nodes whose edges differ between two `{layer: edges}`, whatever the order of
    each: the sources of the edges only one of the two holds at a layer.
    """
    changed = [types.empty_1d]
    for layer in set(before) | set(after):
        one = before.get(layer, types.empty_2d)
        other = after.get(layer, types.empty_2d)
        changed.append(unmatched_sources(one, other))
    return np.unique(np.concatenate(changed))
