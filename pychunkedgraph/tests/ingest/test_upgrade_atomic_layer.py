"""The upgrade of a version 2 graph's level 2 nodes."""

import numpy as np
import pytest

from ...graph import attributes, serializers
from ...ingest.upgrade import atomic_layer
from ..helpers import SV, build_graph, spy, write_cell


@pytest.mark.timeout(60)
def test_a_node_s_stored_supervoxel_edges_give_its_cross_edges(gen_graph, monkeypatch):
    """The cells the upgrade writes a level 2 node are those ingest gives it today."""
    cg, sv = build_graph(
        gen_graph,
        n_layers=3,
        supervoxels={"a": SV(), "b": SV(x=1)},
        edges=[("a", "b", 0.5)],
    )
    node = cg.get_parent(sv["a"])
    stamps = cg.get_node_timestamps([node], return_numpy=False, normalize=True)
    column = attributes.Connectivity.AtomicCrossChunkEdge[2]
    write_cell(cg, node, column, np.array([[sv["a"], sv["b"]]]), stamps[0])
    held, made = cg.get_cross_chunk_edges([node])[node], []
    assert held[2][:, 1].tolist() == [cg.get_parent(sv["b"])]
    spy(
        monkeypatch,
        type(cg.client),
        "mutate_row",
        lambda client, key, cells, time_stamp=None: made.append((key, cells)),
    )
    children = {node: cg.get_children(node)}
    atomic_layer.update_nodes(cg, np.array([node]), stamps, children)
    column = attributes.Connectivity.CrossChunkEdge[2]
    written = [cells[column] for _, cells in made if column in cells]
    assert {key for key, _ in made} == {serializers.serialize_uint64(node)}
    assert written and all(np.array_equal(one, held[2]) for one in written)
