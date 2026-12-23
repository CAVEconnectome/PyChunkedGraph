"""
Utils functions for node and segment IDs.
"""

import numpy as np

from pychunkedgraph.graph import basetypes
from ..meta import ChunkedGraphMeta
from ..chunks import utils as chunk_utils


def get_segment_id_limit(
    meta: ChunkedGraphMeta, node_or_chunk_id: basetypes.CHUNK_ID
) -> basetypes.SEGMENT_ID:
    """Get maximum possible Segment ID for given Node ID or Chunk ID."""
    layer = chunk_utils.get_chunk_layer(meta, node_or_chunk_id)
    chunk_offset = 64 - meta.graph_config.LAYER_ID_BITS - 3 * meta.bitmasks[layer]
    return np.uint64(2**chunk_offset - 1)


def get_segment_id(
    meta: ChunkedGraphMeta, node_id: basetypes.NODE_ID
) -> basetypes.SEGMENT_ID:
    """Extract Segment ID from Node ID."""
    return node_id & get_segment_id_limit(meta, node_id)


def get_node_id(
    meta: ChunkedGraphMeta,
    segment_id: basetypes.SEGMENT_ID,
    chunk_id: basetypes.CHUNK_ID = None,
    layer: int = None,
    x: int = None,
    y: int = None,
    z: int = None,
) -> basetypes.NODE_ID:
    """
    (1) Build Node ID from Segment ID and Chunk ID
    (2) Build Node ID from Segment ID, Layer, X, Y and Z components
    """
    if chunk_id is not None:
        return chunk_id | segment_id
    else:
        return chunk_utils.get_chunk_id(meta, layer=layer, x=x, y=y, z=z) | segment_id


def chunk_id_range(
    meta: ChunkedGraphMeta, chunk_id: basetypes.CHUNK_ID
) -> tuple[basetypes.NODE_ID, basetypes.NODE_ID]:
    """The first and the last node id chunk `chunk_id` can hold: its segment ids 0 and
    `get_segment_id_limit`."""
    first = get_node_id(meta, np.uint64(0), chunk_id=chunk_id)
    return first, chunk_id | get_segment_id_limit(meta, chunk_id)
