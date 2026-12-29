"""
New node IDs from the counters of the chunks they lie in, for whoever makes nodes: an edit
once it is built, `edits/ids.py`, and the ingest for a chunk's nodes before their rows.
Every writer of a chunk shares its counter, so each asks it once, for all it needs.
"""

import numpy as np
from kvdbclient.base import all_of

#: The most counter calls made side by side.
SIDE_BY_SIDE = 32


def draw(cg, sizes: dict[int, int]) -> dict[int, np.ndarray]:
    """
    The next `sizes[chunk]` IDs of each chunk, ascending: one call of its counter, the
    root chunk's one of its shards', the calls side by side.
    """

    def drawn(chunk: int) -> np.ndarray:
        root = cg.get_chunk_layer(np.uint64(chunk)) == cg.meta.layer_count
        return cg.id_client.create_node_ids(
            np.uint64(chunk), size=sizes[chunk], root_chunk=bool(root)
        )

    calls, turns = [(chunk,) for chunk in sizes], cg.id_client.takes_turns
    return dict(zip(sizes, all_of(drawn, calls, SIDE_BY_SIDE, turns)))
