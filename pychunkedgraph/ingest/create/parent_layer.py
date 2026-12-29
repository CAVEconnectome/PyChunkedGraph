# pylint: disable=invalid-name, missing-docstring, import-outside-toplevel, c-extension-no-member

"""
Functions for creating parents in level 3 and above
"""

import math
import datetime
import multiprocessing as mp
from collections import Counter
from typing import NamedTuple
from typing import Optional
from typing import Sequence

import fastremap
import numpy as np

from pychunkedgraph import get_logger

from ...graph import types, attributes, basetypes, serializers, get_valid_timestamp
from ...graph.utils import chunked
from ...graph.utils import flatgraph
from ...graph.chunkedgraph import ChunkedGraph
from ...graph.edges.utils import concatenate_cross_edge_dicts
from ...graph.new_ids import draw
from ...graph.utils import filter_failed_node_ids
from ...graph.chunks.hierarchy import get_children_chunk_coords
from .cross_edges import get_children_chunk_cross_edges
from .cross_edges import get_chunk_nodes_cross_edge_layer

logger = get_logger(__name__)


def add_parent_chunk(
    cg: ChunkedGraph,
    layer_id: int,
    coords: Sequence[int],
    children_coords: Sequence[Sequence[int]] = np.array([]),
    *,
    time_stamp: Optional[datetime.datetime] = None,
    n_processes: int = 1,
) -> None:
    """``n_processes`` bounds every worker pool below; it is the pod's CPU
    allocation (PCG_N_PROCESSES), never the node's core count."""
    if not children_coords.size:
        children_coords = get_children_chunk_coords(cg.meta, layer_id, coords)
    children_ids = _read_children_chunks(cg, layer_id, children_coords, n_processes)
    cx_edges = get_children_chunk_cross_edges(
        cg, layer_id, coords, n_processes=n_processes
    )

    node_layers = cg.get_chunk_layers(children_ids)
    edge_layers = cg.get_chunk_layers(np.unique(cx_edges))
    assert np.all(node_layers < layer_id), "invalid node layers"
    assert np.all(edge_layers < layer_id), "invalid edge layers"

    cx_edges = list(cx_edges)
    cx_edges.extend(np.vstack([children_ids, children_ids]).T)  # add self-edges
    graph, _, _, graph_ids = flatgraph.build_gt_graph(cx_edges, make_directed=True)
    raw_ccs = flatgraph.connected_components(graph)  # connected components with indices
    connected_components = [graph_ids[cc] for cc in raw_ccs]

    logger.note(
        f"L{layer_id} chunk {tuple(map(int, coords))}: nodes={len(connected_components):,} "
        f"cx_edges={len(cx_edges):,}"
    )

    ts = get_valid_timestamp(time_stamp)
    _write_connected_components(
        cg, layer_id, coords, connected_components, ts, n_processes
    )

    # Stamp the post-ingest boundary meshing reads to split initial from edited roots.
    # ts is the explicit cell timestamp shared by every root just written; +500ms (the
    # same guard get_earliest_timestamp puts below the first op) lifts the boundary
    # strictly above them.
    if layer_id == cg.meta.layer_count:
        boundary = ts + datetime.timedelta(milliseconds=500)
        cg.meta.custom_data["earliest_ts"] = boundary.isoformat()
        cg.update_meta(cg.meta, overwrite=True)


def _read_children_chunks(
    cg: ChunkedGraph, layer_id, children_coords, n_processes: int = 1
):
    if n_processes <= 1:
        children_ids = [types.empty_1d]
        for child_coord in children_coords:
            children_ids.append(_read_chunk([], cg, layer_id - 1, child_coord))
        return np.concatenate(children_ids).astype(basetypes.NODE_ID)

    with mp.Manager() as manager:
        children_ids_shared = manager.list()
        multi_args = []
        for child_coord in children_coords:
            multi_args.append(
                (
                    children_ids_shared,
                    cg.get_serialized_info(),
                    layer_id - 1,
                    child_coord,
                )
            )
        with mp.Pool(processes=min(len(multi_args), n_processes)) as pool:
            pool.map(_read_chunk_helper, multi_args)
        return np.concatenate(children_ids_shared).astype(basetypes.NODE_ID)


def _read_chunk_helper(args):
    children_ids_shared, cg_info, layer_id, chunk_coord = args
    # Re-raise as a bare RuntimeError: the original may hold an unpicklable client
    # handle, which the pool would surface as MaybeEncodingError, losing the cause.
    try:
        cg = ChunkedGraph(**cg_info)
        _read_chunk(children_ids_shared, cg, layer_id, chunk_coord)
    except Exception as exc:
        raise RuntimeError(
            f"_read_chunk failed at layer {layer_id} chunk "
            f"{tuple(map(int, chunk_coord))}: {exc!r}"
        ) from None


def _read_chunk(children_ids_shared, cg: ChunkedGraph, layer_id: int, chunk_coord):
    x, y, z = chunk_coord
    range_read = cg.range_read_chunk(
        cg.get_chunk_id(layer=layer_id, x=x, y=y, z=z),
        properties=attributes.Hierarchy.Child,
    )
    row_ids = []
    max_children_ids = []
    for row_id, row_data in range_read.items():
        row_ids.append(row_id)
        max_children_ids.append(np.max(row_data[0].value))
    row_ids = np.array(row_ids, dtype=basetypes.NODE_ID)
    segment_ids = np.array([cg.get_segment_id(r_id) for r_id in row_ids])

    row_ids = filter_failed_node_ids(row_ids, segment_ids, max_children_ids)
    children_ids_shared.append(row_ids)
    return row_ids


#: More rows of new nodes than so many are not held, but written.
ROWS_HELD = 100_000


class _NewNode(NamedTuple):
    """A node a chunk's build makes: its ID, its layer and its children."""

    node_id: np.uint64
    layer: int
    children: np.ndarray


def _new_nodes(cg, layer_id, pcoords, components, node_layer_d) -> list[_NewNode]:
    """
    The node over each of `components`: at the layer of the chunk or, over a lone child,
    at the layer of its lowest cross edge from there up, the root's where it has none.
    """
    layers = [
        (
            node_layer_d.get(children[0], cg.meta.layer_count)
            if len(children) == 1
            else layer_id
        )
        for children in components
    ]
    x, y, z = pcoords
    chunks = cg.get_parent_chunk_id_dict(cg.get_chunk_id(layer=layer_id, x=x, y=y, z=z))
    sizes = Counter(layers)
    drawn = draw(cg, {chunks[layer]: size for layer, size in sizes.items()})
    ids = {layer: iter(drawn[chunks[layer]]) for layer in sizes}
    return [
        _NewNode(next(ids[layer]), layer, children)
        for layer, children in zip(layers, components)
    ]


def _write_connected_components(
    cg, layer, pcoords, components, time_stamp, n_processes: int = 1
):
    if len(components) == 0:
        return

    node_layer_d = {}
    if layer < cg.meta.layer_count:
        node_layer_d = get_chunk_nodes_cross_edge_layer(cg, layer, pcoords, n_processes)

    # Here and not in the tasks: each would ask the counters of every layer above too.
    nodes = _new_nodes(cg, layer, pcoords, components, node_layer_d)
    if n_processes <= 1:
        _write(cg, layer, nodes, time_stamp)
        return

    task_size = int(math.ceil(len(nodes) / n_processes / 10))
    cg_info = cg.get_serialized_info()
    multi_args = [
        (cg_info, layer, pcoords, task, time_stamp)
        for task in chunked(nodes, task_size)
    ]
    with mp.Pool(processes=min(len(multi_args), n_processes)) as pool:
        pool.map(_write_components_helper, multi_args)


def _write_components_helper(args):
    cg_info, layer, pcoords, nodes, time_stamp = args
    # See _read_chunk_helper: keep the failure picklable.
    try:
        cg = ChunkedGraph(**cg_info)
        _write(cg, layer, nodes, time_stamp)
    except Exception as exc:
        raise RuntimeError(
            f"_write failed at layer {layer} chunk {tuple(map(int, pcoords))}: {exc!r}"
        ) from None


def _children_rows(
    cg: ChunkedGraph, parent_id, children: Sequence, cx_edges_d: dict, time_stamp
):
    """
    Update children rows to point to the parent_id, collect cached children
    cross chunk edges to lift and update parent cross chunk edges.
    Returns list of mutations to children and list of children cross edges.
    """
    rows = []
    children_cx_edges = []
    children_layers = cg.get_chunk_layers(children)
    for child, node_layer in zip(children, children_layers):
        node_layer = cg.get_chunk_layer(child)
        row_id = serializers.serialize_uint64(child)
        val_dict = {attributes.Hierarchy.Parent: parent_id}
        node_cx_edges_d = cx_edges_d.get(child, {})
        if not node_cx_edges_d:
            rows.append(cg.client.mutate_row(row_id, val_dict, time_stamp))
            continue
        for layer in range(node_layer, cg.meta.layer_count):
            if not layer in node_cx_edges_d:
                continue
            layer_edges = node_cx_edges_d[layer]
            nodes = np.unique(layer_edges)
            parents = cg.get_roots(nodes, stop_layer=node_layer, ceil=False)
            edge_parents_d = dict(zip(nodes, parents))
            layer_edges = fastremap.remap(
                layer_edges, edge_parents_d, preserve_missing_labels=True
            )
            layer_edges = np.unique(layer_edges, axis=0)
            col = attributes.Connectivity.CrossChunkEdge[layer]
            val_dict[col] = layer_edges
            node_cx_edges_d[layer] = layer_edges
        children_cx_edges.append(node_cx_edges_d)
        rows.append(cg.client.mutate_row(row_id, val_dict, time_stamp))
    return rows, children_cx_edges


def _write(cg: ChunkedGraph, layer_id, nodes: Sequence[_NewNode], ts):
    rows = []
    for parent, parent_layer, children in nodes:
        if layer_id == 3:
            # when layer 3 is being processed, children chunks are at layer 2
            # layer 2 chunks at this time will only have atomic cross edges
            cx_edges_d = cg.get_atomic_cross_edges(children)
        else:
            cx_edges_d = cg.get_cross_chunk_edges(children, stored=True)
        _rows, cx_edges = _children_rows(cg, parent, children, cx_edges_d, ts)
        rows.extend(_rows)
        row_id = serializers.serialize_uint64(parent)
        val_dict = {attributes.Hierarchy.Child: children}
        parent_cx_edges_d = concatenate_cross_edge_dicts(cx_edges, unique=True)
        for layer in range(parent_layer, cg.meta.layer_count):
            if not layer in parent_cx_edges_d:
                continue
            col = attributes.Connectivity.CrossChunkEdge[layer]
            val_dict[col] = parent_cx_edges_d[layer]
        rows.append(cg.client.mutate_row(row_id, val_dict, ts))
        if len(rows) > ROWS_HELD:
            cg.client.write(rows)
            rows = []
    cg.client.write(rows)
