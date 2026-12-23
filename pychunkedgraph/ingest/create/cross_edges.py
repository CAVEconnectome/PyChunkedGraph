# pylint: disable=invalid-name, missing-docstring

import math
import multiprocessing as mp
from collections import defaultdict
from typing import Sequence

import numpy as np
from ...graph import attributes, basetypes
from ...graph.types import empty_2d
from ...graph.chunkedgraph import ChunkedGraph
from ...graph.utils.generic import filter_failed_node_ids
from ...graph.chunks.atomic import get_touching_atomic_chunks
from ...graph.chunks.atomic import get_bounding_atomic_chunks
from ...utils.general import chunked


def get_children_chunk_cross_edges(
    cg: ChunkedGraph, layer, chunk_coord, *, n_processes: int = 1
) -> np.ndarray:
    """
    Cross edges that connect children chunks.
    The edges are between node IDs in the given layer.
    """
    atomic_chunks = get_touching_atomic_chunks(cg.meta, layer, chunk_coord)
    if len(atomic_chunks) == 0:
        return []

    if n_processes <= 1:
        return _get_children_chunk_cross_edges(cg, atomic_chunks, layer - 1)

    with mp.Manager() as manager:
        edge_ids_shared = manager.list()
        edge_ids_shared.append(empty_2d)

        task_size = int(math.ceil(len(atomic_chunks) / n_processes / 10))
        chunked_l2chunk_list = chunked(atomic_chunks, task_size)
        multi_args = []
        for atomic_chunks in chunked_l2chunk_list:
            multi_args.append(
                (edge_ids_shared, cg.get_serialized_info(), atomic_chunks, layer - 1)
            )

        with mp.Pool(processes=min(len(multi_args), n_processes)) as pool:
            pool.map(_get_children_chunk_cross_edges_helper, multi_args)

        cross_edges = np.concatenate(edge_ids_shared)
        if cross_edges.size:
            return np.unique(cross_edges, axis=0)
        return cross_edges


def _get_children_chunk_cross_edges_helper(args) -> None:
    edge_ids_shared, cg_info, atomic_chunks, layer = args
    # Re-raise as a bare RuntimeError: the original may hold an unpicklable client
    # handle, which the pool would surface as MaybeEncodingError, losing the cause.
    try:
        cg = ChunkedGraph(**cg_info)
        edge_ids_shared.append(
            _get_children_chunk_cross_edges(cg, atomic_chunks, layer)
        )
    except Exception as exc:
        raise RuntimeError(
            f"_get_children_chunk_cross_edges failed at layer {layer}: {exc!r}"
        ) from None


def _get_children_chunk_cross_edges(
    cg: ChunkedGraph, atomic_chunks, layer
) -> np.ndarray:
    """
    Non parallelized version
    Cross edges that connect children chunks.
    The edges are between node IDs in the given layer (not atomic).
    """
    cross_edges = [empty_2d]
    for layer2_chunk in atomic_chunks:
        edges = _read_atomic_chunk_cross_edges(cg, layer2_chunk, layer)
        cross_edges.append(edges)

    cross_edges = np.concatenate(cross_edges)
    if not cross_edges.size:
        return empty_2d

    cross_edges[:, 0] = cg.get_roots(cross_edges[:, 0], stop_layer=layer, ceil=False)
    cross_edges[:, 1] = cg.get_roots(cross_edges[:, 1], stop_layer=layer, ceil=False)
    result = np.unique(cross_edges, axis=0) if cross_edges.size else empty_2d
    return result


def _read_atomic_chunk_cross_edges(
    cg: ChunkedGraph, chunk_coord: Sequence[int], cross_edge_layer: int
) -> np.ndarray:
    """
    Returns cross edges between l2 nodes in current chunk and
    l1 supervoxels from neighbor chunks.
    """
    cross_edge_col = attributes.Connectivity.AtomicCrossChunkEdge[cross_edge_layer]
    range_read, l2ids = _read_atomic_chunk(cg, chunk_coord, [cross_edge_layer])

    parent_neighboring_chunk_supervoxels_d = defaultdict(list)
    for l2id in l2ids:
        if not cross_edge_col in range_read[l2id]:
            continue
        edges = range_read[l2id][cross_edge_col][0].value
        parent_neighboring_chunk_supervoxels_d[l2id] = edges[:, 1]

    cross_edges = [empty_2d]
    for l2id, nebor_svs in parent_neighboring_chunk_supervoxels_d.items():
        chunk_parent_ids = np.array([l2id] * len(nebor_svs), dtype=basetypes.NODE_ID)
        cross_edges.append(np.vstack([chunk_parent_ids, nebor_svs]).T)
    cross_edges = np.concatenate(cross_edges)
    return cross_edges


def get_chunk_nodes_cross_edge_layer(
    cg: ChunkedGraph, layer: int, chunk_coord: Sequence[int], n_processes: int = 1
) -> dict[int, int]:
    """
    gets nodes in a chunk that are part of cross chunk edges
    return_type dict {node_id: layer}
    the lowest layer (>= current layer) at which a node_id is part of a cross edge
    """
    atomic_chunks = get_bounding_atomic_chunks(cg.meta, layer, chunk_coord)
    if len(atomic_chunks) == 0:
        return {}

    if n_processes <= 1:
        return _find_min_layer([_task_layers(cg, atomic_chunks, layer)])

    cg_info = cg.get_serialized_info()
    task_size = int(math.ceil(len(atomic_chunks) / n_processes / 10))
    multi_args = [
        (cg_info, chunks, layer) for chunks in chunked(atomic_chunks, task_size)
    ]
    with mp.Pool(processes=min(len(multi_args), n_processes)) as pool:
        task_layers = pool.map(_get_chunk_nodes_cross_edge_layer_helper, multi_args)
    return _find_min_layer(task_layers)


def _task_layers(
    cg: ChunkedGraph, atomic_chunks, layer: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    One task's node ids and their layers, as one pair.
    Position pairs the two arrays, so they never travel apart.
    """
    node_layer_d = _get_chunk_nodes_cross_edge_layer(cg, atomic_chunks, layer)
    return (
        np.fromiter(node_layer_d.keys(), dtype=basetypes.NODE_ID),
        np.fromiter(node_layer_d.values(), dtype=np.uint8),
    )


def _get_chunk_nodes_cross_edge_layer_helper(args) -> tuple[np.ndarray, np.ndarray]:
    """A pool task: `_task_layers` on a graph opened in the task's own process."""
    cg_info, atomic_chunks, layer = args
    # See _get_children_chunk_cross_edges_helper: keep the failure picklable.
    try:
        return _task_layers(ChunkedGraph(**cg_info), atomic_chunks, layer)
    except Exception as exc:
        raise RuntimeError(
            f"_get_chunk_nodes_cross_edge_layer failed at layer {layer}: {exc!r}"
        ) from None


def _get_chunk_nodes_cross_edge_layer(cg: ChunkedGraph, atomic_chunks, layer):
    """
    Non parallelized version
    gets nodes in a chunk that are part of cross chunk edges
    return_type dict {node_id: layer}
    the lowest layer (>= current layer) at which a node_id is part of a cross edge
    """
    atomic_node_layer_d = {}
    for atomic_chunk in atomic_chunks:
        chunk_node_layer_d = _read_atomic_chunk_cross_edge_nodes(
            cg, atomic_chunk, layer
        )
        atomic_node_layer_d.update(chunk_node_layer_d)

    l2ids = np.fromiter(atomic_node_layer_d.keys(), dtype=basetypes.NODE_ID)
    parents = cg.get_roots(l2ids, stop_layer=layer - 1, ceil=False)
    layers = np.fromiter(atomic_node_layer_d.values(), dtype=int)

    node_layer_d = defaultdict(lambda: cg.meta.layer_count)
    for i, parent in enumerate(parents):
        node_layer_d[parent] = min(node_layer_d[parent], layers[i])
    return node_layer_d


def _read_atomic_chunk_cross_edge_nodes(cg: ChunkedGraph, chunk_coord, layer):
    """
    the lowest layer at which an l2 node is part of a cross edge
    """
    node_layer_d = {}
    relevant_layers = range(layer, cg.meta.layer_count)
    range_read, l2ids = _read_atomic_chunk(cg, chunk_coord, relevant_layers)
    for l2id in l2ids:
        for layer in relevant_layers:
            if attributes.Connectivity.AtomicCrossChunkEdge[layer] in range_read[l2id]:
                node_layer_d[l2id] = layer
                break
    return node_layer_d


def _find_min_layer(
    task_layers: Sequence[tuple[np.ndarray, np.ndarray]],
) -> dict[int, int]:
    """
    The lowest layer of each node over every task's `(node_ids, layers)` pair.
    A node on several tasks' chunks has a layer from each, and its minimum is the answer.
    Keys are plain ints, which a numpy id finds: the dict is pickled to every write task.
    """
    if len(task_layers) == 0:
        return {}
    node_ids = np.concatenate([ids for ids, _ in task_layers])
    layers = np.concatenate([task for _, task in task_layers])
    unique_ids, inverse = np.unique(node_ids, return_inverse=True)
    min_layers = np.full(len(unique_ids), np.iinfo(layers.dtype).max, layers.dtype)
    np.minimum.at(min_layers, inverse, layers)
    return dict(zip(unique_ids.tolist(), min_layers.tolist()))


def _read_atomic_chunk(cg: ChunkedGraph, chunk_coord, layers):
    """
    read entire atomic chunk; all nodes and their relevant cross edges
    filter out invalid nodes generated by failed tasks
    """
    x, y, z = chunk_coord
    child_col = attributes.Hierarchy.Child
    range_read = cg.range_read_chunk(
        cg.get_chunk_id(layer=2, x=x, y=y, z=z),
        properties=[child_col]
        + [attributes.Connectivity.AtomicCrossChunkEdge[l] for l in layers],
    )

    row_ids = []
    max_children_ids = []
    for row_id, row_data in range_read.items():
        row_ids.append(row_id)
        max_children_ids.append(np.max(row_data[child_col][0].value))

    row_ids = np.array(row_ids, dtype=basetypes.NODE_ID)
    segment_ids = np.array([cg.get_segment_id(r_id) for r_id in row_ids])
    l2ids = filter_failed_node_ids(row_ids, segment_ids, max_children_ids)
    return range_read, l2ids
