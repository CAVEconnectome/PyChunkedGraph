# pylint: disable=invalid-name, missing-docstring, c-extension-no-member

"""
helper functions for edge stuff
"""

import datetime
from typing import Dict
from typing import Tuple
from typing import Iterable
from typing import Iterator
from typing import Optional
from collections import defaultdict

import fastremap
import numpy as np
from kvdbclient import id_arrays
from kvdbclient.id_arrays import find_sorted, isin, union1d, unique

from . import Edges
from . import EDGE_TYPES
from pychunkedgraph.graph import basetypes
from pychunkedgraph.graph import types
from ..chunks import utils as chunk_utils
from ..exceptions import ListedTwice
from ..meta import ChunkedGraphMeta

#: The types of an edge file whose edges join supervoxels of two chunks.
_CROSSING = (EDGE_TYPES.between_chunk, EDGE_TYPES.cross_chunk)


def concatenate_edges(parts: list[Edges]) -> Edges:
    """The edges of `parts` laid end to end in their order, by `Edges.concatenate`."""
    return Edges.concatenate(parts)


def starting_in(edges: Edges, of: np.ndarray) -> Edges:
    """The edges whose first end is one of `of`, supervoxels sorted, in their order."""
    firsts = edges.node_ids1
    if firsts.size == 0 or of.size == 0:
        return edges[np.zeros(firsts.size, dtype=bool)]
    # One file's first ends lie close, so few of `of`, which can be a large object's every
    # supervoxel, are looked among.
    low = np.searchsorted(of, firsts.min())
    high = np.searchsorted(of, firsts.max(), side="right")
    return edges[isin(firsts, of[low:high])]


def concatenate_chunk_edges(
    chunk_edge_dicts: Iterable,
    edge_types: Iterable[str] = EDGE_TYPES,
    of: Optional[np.ndarray] = None,
) -> Dict[str, Edges]:
    """combine edge_dicts of multiple chunks into one edge_dict of `edge_types`; with
    `of`, by `starting_in`, before anything is joined"""
    joined = {}
    for edge_type in edge_types:
        parts = [edge_d[edge_type] for edge_d in chunk_edge_dicts]
        if of is not None:
            parts = [starting_in(part, of) for part in parts]
        joined[edge_type] = concatenate_edges(parts)
    return joined


def concatenate_cross_edge_dicts(
    edges_ds: Iterable[Dict], unique: bool = False
) -> Dict:
    """Combines cross chunk edge dicts of form {layer id : edge list}."""
    result_d = defaultdict(list)
    for edges_d in edges_ds:
        for layer, edges in edges_d.items():
            result_d[layer].append(edges)

    for layer, edge_lists in result_d.items():
        edge_lists = [np.asarray(e, dtype=basetypes.NODE_ID) for e in edge_lists]
        edges = np.concatenate(edge_lists)
        if unique:
            edges = id_arrays.unique(edges, axis=0)
        result_d[layer] = edges
    return result_d


def merge_cross_edge_dicts(x_edges_d1: Dict, x_edges_d2: Dict) -> Dict:
    """
    Combines two cross chunk dictionaries of form
    {node_id: {layer id : edge list}}.
    """
    node_ids = unique(
        np.array(
            list(x_edges_d1.keys()) + list(x_edges_d2.keys()), dtype=basetypes.NODE_ID
        )
    )
    result_d = {}
    for node_id in node_ids:
        cross_edge_ds = [x_edges_d1.get(node_id, {}), x_edges_d2.get(node_id, {})]
        result_d[node_id] = concatenate_cross_edge_dicts(cross_edge_ds)
    return result_d


def categorize_edges(
    meta: ChunkedGraphMeta,
    edges: Edges,
    sv_parent_d: Dict,
) -> Tuple[Edges, Edges, Edges]:
    """
    `edges` in three groups, by the level 2 node `sv_parent_d` gives a supervoxel:
    `in_edges`
        between two supervoxels of one node
    `out_edges`
        from a supervoxel of a node to one of its chunk that is not that node's
    `cross_edges`
        from a supervoxel of a node to one of another chunk
    """

    node_ids1 = fastremap.remap(
        edges.node_ids1, sv_parent_d, preserve_missing_labels=True
    )
    node_ids2 = fastremap.remap(
        edges.node_ids2, sv_parent_d, preserve_missing_labels=True
    )

    layer_mask1 = chunk_utils.get_chunk_layers(meta, node_ids1) > 1
    nodes_mask = node_ids1 == node_ids2

    in_edges = edges[nodes_mask]
    all_out_ = edges[layer_mask1 & ~nodes_mask]

    cx_layers = get_cross_chunk_edges_layer(meta, all_out_.get_pairs())

    cx_mask = cx_layers > 1
    out_edges = all_out_[~cx_mask]
    cross_edges = all_out_[cx_mask]
    return (in_edges, out_edges, cross_edges)


def get_cross_chunk_edges_layer(meta: ChunkedGraphMeta, cross_edges: Iterable):
    """Computes the layer in which an atomic cross chunk edge becomes relevant.
    I.e. if a cross chunk edge links two nodes in layer 4 this function
    returns 3.
    :param cross_edges: n x 2 array
        edges between atomic (level 1) node ids
    :return: array of length n
    """
    if len(cross_edges) == 0:
        return np.array([], dtype=int)
    cross_chunk_edge_layers = np.ones(len(cross_edges), dtype=int)
    coords0 = chunk_utils.get_chunk_coordinates_multiple(meta, cross_edges[:, 0])
    coords1 = chunk_utils.get_chunk_coordinates_multiple(meta, cross_edges[:, 1])

    for _ in range(2, meta.layer_count):
        edge_diff = np.sum(np.abs(coords0 - coords1), axis=1)
        cross_chunk_edge_layers[edge_diff > 0] += 1
        coords0 = coords0 // meta.graph_config.FANOUT
        coords1 = coords1 // meta.graph_config.FANOUT
    return cross_chunk_edge_layers


def active_pairs(
    cg,
    pairs: np.ndarray,
    time_stamp: datetime.datetime | None,
    *,
    stored: bool = False,
) -> np.ndarray:
    """
    A mask over `pairs`, supervoxel pairs, in their order: those active at `time_stamp`,
    their two ends sharing the node one layer above their cx edge layer, by one
    `get_roots` of every end, each to its own pair's layer. `stored=True` reads storage
    as an open repair corrected it, leaving out what an open edit stated.
    """
    if len(pairs) == 0:
        return np.zeros(0, dtype=bool)
    layers = cg.get_cross_chunk_edges_layer(pairs)
    # One end can be in another object, which another edit writes at the moment.
    tops = cg.get_roots_beside_writes(
        np.asarray(pairs).ravel(),
        stop_layer=np.repeat(layers + 1, 2),
        time_stamp=time_stamp,
        stored=stored,
    ).reshape(-1, 2)
    return tops[:, 0] == tops[:, 1]


def flat(
    lists: Iterable[np.ndarray], owners: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    The ids of `lists` laid end to end, and beside each the one of `owners`, in step
    with `lists`, whose list holds it.
    """
    lists = [np.asarray(one, dtype=basetypes.NODE_ID) for one in lists]
    ids = np.concatenate([types.empty_1d, *lists])
    return ids, np.repeat(owners, [len(one) for one in lists])


def listing_index(lists: dict[int, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Each id the arrays of `lists` hold, sorted, and the node whose array holds it."""
    nodes = np.array(list(lists), dtype=basetypes.NODE_ID)
    ids, holders = flat(lists.values(), nodes)
    order = np.argsort(ids, kind="stable")
    return ids[order], holders[order]


def listed_by(index: Tuple[np.ndarray, np.ndarray], ids: np.ndarray) -> np.ndarray:
    """The node `index`, a `listing_index`, gives each of `ids`, 0 for one it holds in no
    node's array."""
    listed, holders = index
    if listed.size == 0:
        return np.zeros(np.shape(ids), dtype=basetypes.NODE_ID)
    at = find_sorted(listed, ids)
    return np.where(at >= 0, holders[at], 0).astype(basetypes.NODE_ID)


def sharing(index: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """The nodes of `index`, a `listing_index`, whose arrays hold an id another's does."""
    ids, holders = index
    again = (ids[1:] == ids[:-1]) & (holders[1:] != holders[:-1])
    return union1d(holders[1:][again], holders[:-1][again])


def sole_listers(lists: dict[int, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """`listing_index` of `lists`, the children of level 2 nodes. Raises `ListedTwice` when
    two of them list one supervoxel."""
    index = listing_index(lists)
    svs = index[0]
    if (svs[1:] == svs[:-1]).any():
        raise ListedTwice(sharing(index))
    return index


def edge_file_pairs(
    cg,
    nodes: np.ndarray,
    time_stamp: datetime.datetime | None,
    added: np.ndarray = types.empty_2d,
) -> dict[int, np.ndarray]:
    """
    The supervoxel cross edges of each of `nodes`, level 2 nodes, from its chunk's edges,
    active or not, at every layer, N x 2: the bucket's edge files, all but their in-chunk
    edges, and the edges edits stored in the table, by `get_edges_from_edits` at
    `time_stamp`, one read for all of them. Then each
    pair of `added` whose first end is among the node's supervoxels, as the read gives
    them; with `added` empty, the read alone. Raises `ListedTwice` when two of `nodes` list
    one supervoxel. Slow, since it reads the bucket: a caller passes every node it needs
    in one call.
    """
    chunks = unique(cg.get_chunk_ids_from_node_ids(nodes))
    cg.read_chunk_edges_ahead(chunks)
    lists = cg.get_children(nodes)
    index = sole_listers(lists)
    svs = index[0]
    parts = cg.chunk_edge_parts(chunks, _CROSSING, of=svs, time_stamp=time_stamp)
    parts = [edges.get_pairs() for edges in parts]
    pairs = _node_pairs(np.concatenate([types.empty_2d, *parts]))
    pairs = pairs[get_cross_chunk_edges_layer(cg.meta, pairs) > 1]
    pairs = cg.without_replaced_svs(Edges(pairs[:, 0], pairs[:, 1]), svs).get_pairs()
    pairs = np.concatenate([pairs, _node_pairs(added)])
    holders = listed_by(index, pairs[:, 0])
    # Stable, so each node's pairs keep their order; an added pair no node lists is first.
    order = np.argsort(holders, kind="stable")
    pairs, holders = pairs[order], holders[order]
    held = np.array(list(lists), dtype=basetypes.NODE_ID)
    first, end = (np.searchsorted(holders, held, side) for side in ("left", "right"))
    return {node: pairs[a:b] for node, a, b in zip(lists, first, end)}


def get_edges_status(cg, edges: Iterable, time_stamp: Optional[float] = None):
    """
    Whether each of `edges`, supervoxel pairs, is among its roots' edges, either way
    round, in the edges' order; and whether it is active, by `active_pairs`, grouped by cx
    edge layer as the per-layer loop gave it: the lowest layer first, each layer's edges
    in their order.
    """
    coords0 = chunk_utils.get_chunk_coordinates_multiple(cg.meta, edges[:, 0])
    coords1 = chunk_utils.get_chunk_coordinates_multiple(cg.meta, edges[:, 1])

    coords = np.concatenate([np.array(coords0), np.array(coords1)])
    bbox = [np.min(coords, axis=0), np.max(coords, axis=0)]
    bbox[1] += 1

    root_ids = set(
        cg.get_roots(edges.ravel(), assert_roots=True, time_stamp=time_stamp)
    )
    sg_edges = cg.get_subgraph(
        root_ids,
        bbox=bbox,
        bbox_is_coordinate=False,
        edges_only=True,
        time_stamp=time_stamp,
    )
    existence_status = in2d_either_way(edges, sg_edges)
    layers = cg.get_cross_chunk_edges_layer(edges)
    active = active_pairs(cg, edges, time_stamp)
    active_status = active[np.argsort(layers, kind="stable")]
    return existence_status, active_status


def filter_inactive_cross_edges(
    cg,
    all_chunk_edges: Edges,
    index: Tuple[np.ndarray, np.ndarray],
    time_stamp: Optional[float] = None,
) -> Tuple[Edges, np.ndarray]:
    """
    The active edges of `all_chunk_edges` at `time_stamp`, grouped by cx edge layer as
    the per-layer loop gave them: the lowest layer first, each layer's in their order.
    And the pairs of the cross edges left out. An edge within a chunk that leaves its
    first end's level 2 node, by `index`, their `listing_index`, is none of that node's
    whatever it is, so it is left out and not asked about.
    """
    pairs = all_chunk_edges.get_pairs()
    layers = cg.get_cross_chunk_edges_layer(pairs)
    one, other = (listed_by(index, side) for side in pairs.T)
    asked = (layers > 1) | (one == other)
    active = np.zeros(len(pairs), dtype=bool)
    active[asked] = active_pairs(cg, pairs[asked], time_stamp)
    kept = [all_chunk_edges[active & (layers == layer)] for layer in unique(layers)]
    return concatenate_edges(kept), pairs[~active & (layers > 1)]


def _node_pairs(rows: np.ndarray) -> np.ndarray:
    """`rows` as an N x 2 NODE_ID array."""
    return np.asarray(rows, dtype=basetypes.NODE_ID).reshape(-1, 2)


def _pairs_as_numbers(
    one: np.ndarray, other: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    `one` and `other`, N x 2 NODE_ID arrays, as one number a row each, in order, equal
    exactly where their rows are equal: from the ranks of a row's two ids among all ids.
    """
    ids, ranks = unique(np.concatenate([one, other]).ravel(), return_inverse=True)
    # Numbers compare far faster than pairs, which numpy compares field by field.
    numbers = ranks[0::2] * len(ids) + ranks[1::2]
    return numbers[: len(one)], numbers[len(one) :]


def in2d(arr1: np.ndarray, arr2: np.ndarray) -> np.ndarray:
    """Whether each row of `arr1`, an N x 2 NODE_ID array, is a row of `arr2`."""
    one, other = _pairs_as_numbers(_node_pairs(arr1), _node_pairs(arr2))
    return isin(one, other)


def unmatched_sources(one: np.ndarray, other: np.ndarray) -> np.ndarray:
    """
    The first ids of the rows of `one` and of `other`, N x 2 node ids each, that only one
    of the two holds: those of `one` first, then those of `other`, each in order.
    """
    one, other = _node_pairs(one), _node_pairs(other)
    of_one, of_other = _pairs_as_numbers(one, other)
    return np.concatenate(
        [one[~isin(of_one, of_other), 0], other[~isin(of_other, of_one), 0]]
    )


def both_ways(pairs: np.ndarray) -> np.ndarray:
    """`pairs`, N x 2, followed by each of them reversed."""
    return np.concatenate([pairs, pairs[:, ::-1]])


def in2d_either_way(pairs: np.ndarray, removed: np.ndarray) -> np.ndarray:
    """Whether each row of `pairs` is a row of `removed`, either way round; N x 2 each."""
    return in2d(pairs, both_ways(removed))


def cx_rows(node: int, partners: np.ndarray) -> np.ndarray:
    """The cx edge rows of `node` to each of `partners`: [[node, partner]]."""
    sources = np.full(partners.size, node, dtype=basetypes.NODE_ID)
    return np.column_stack((sources, partners))


def cx_cells(
    cx_edges_d: Dict[int, Dict[int, np.ndarray]],
) -> Iterator[Tuple[int, int, np.ndarray]]:
    """The cells of `cx_edges_d`, cx edges by node and layer, as `cx_columns` takes them.
    The cell form: `ChunkedGraph.get_cross_chunk_edges`."""
    for node, held in cx_edges_d.items():
        for layer, edges in held.items():
            yield node, layer, edges[:, 1]


def cx_columns(
    cells: Iterable[Tuple[int, int, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    `cells`, cx edge cells each given as its node, its layer and the cx partners it
    holds, as three columns in step, a row for each partner: the cell's node, its layer
    and the partner, in the order given.
    """
    nodes = [np.empty(0, dtype=basetypes.NODE_ID)]
    layers = [np.empty(0, dtype=np.int64)]
    partners = [np.empty(0, dtype=basetypes.NODE_ID)]
    for node, layer, held in cells:
        nodes.append(np.full(len(held), node, dtype=basetypes.NODE_ID))
        layers.append(np.full(len(held), layer, dtype=np.int64))
        partners.append(held)
    return (
        np.concatenate(nodes).astype(basetypes.NODE_ID),
        np.concatenate(layers),
        np.concatenate(partners).astype(basetypes.NODE_ID),
    )
