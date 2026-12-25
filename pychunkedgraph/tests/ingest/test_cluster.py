"""Tests for pychunkedgraph.ingest.cluster"""

import contextlib
from unittest.mock import MagicMock

import numpy as np
import pytest

from pychunkedgraph.ingest.cluster import _check_edges_direction, _post_task_completion
from pychunkedgraph.graph.edges import Edges, EDGE_TYPES
from pychunkedgraph.graph import basetypes


class TestCheckEdgesDirection:
    """Each edge out of a chunk starts in it, whatever its kind."""

    @pytest.mark.parametrize("kind", [EDGE_TYPES.between_chunk, EDGE_TYPES.cross_chunk])
    @pytest.mark.parametrize(
        "firsts, passes",
        [([], True), (["in"], True), (["out"], False), (["in", "out"], False)],
    )
    def test_the_first_end_is_in_the_chunk(self, gen_graph, kind, firsts, passes):
        cg = gen_graph(n_layers=4)
        ends = {
            name: cg.get_node_id(np.uint64(1), layer=1, x=x, y=0, z=0)
            for name, x in (("in", 0), ("out", 1))
        }
        other = {"in": "out", "out": "in"}
        edges = Edges(
            np.array([ends[one] for one in firsts], dtype=basetypes.NODE_ID),
            np.array([ends[other[one]] for one in firsts], dtype=basetypes.NODE_ID),
        )
        chunk_edges = {**dict.fromkeys(EDGE_TYPES, Edges([], [])), kind: edges}
        refused = pytest.raises(AssertionError, match="must belong to same chunk")
        with contextlib.nullcontext() if passes else refused:
            _check_edges_direction(chunk_edges, cg, [0, 0, 0])


@pytest.mark.parametrize("split, member", [(None, "1_2_3"), (0, "1_2_3_0")])
def test_a_chunk_done_is_noted_by_its_layer_and_split(split, member):
    imanager = MagicMock()
    _post_task_completion(imanager, layer=2, coords=np.array([1, 2, 3]), split=split)
    imanager.redis.sadd.assert_called_once_with("2c", member)
