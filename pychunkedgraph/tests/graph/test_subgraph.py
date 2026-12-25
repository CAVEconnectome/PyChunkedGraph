"""Tests for pychunkedgraph.graph.subgraph"""

from math import inf

import numpy as np

from pychunkedgraph.graph.subgraph import get_subgraph_nodes

from ..helpers import SV, build_graph


class TestGetSubgraphNodes:
    def test_one_node_and_several(self, two_chunks):
        """By layer for one node; several, by node first; keys as text when to be JSON."""
        cg, sv = two_chunks
        root = cg.get_root(sv["a0"])
        level2 = sorted({cg.get_parent(one) for one in sv.values()})
        found = get_subgraph_nodes(cg, root)
        assert list(found) == [2] and sorted(found[2]) == level2
        flat = get_subgraph_nodes(cg, root, return_flattened=True)
        assert sorted(flat) == level2
        assert sorted(get_subgraph_nodes(cg, [root])[root][2]) == level2
        named = get_subgraph_nodes(cg, [root], serializable=True)
        assert list(named) == [str(root)] and sorted(named[str(root)][2]) == level2
        assert sorted(get_subgraph_nodes(cg, root, serializable=True)[2]) == level2

    def test_a_box_keeps_of_each_object_the_nodes_whose_chunks_meet_it(self, gen_graph):
        """Several objects asked at once, no two of them with as many children a node."""
        spans = (range(0, 7), range(2, 4), range(1, 8), range(5, 8))
        places = {
            (one, x): SV(x=x, seg=one) for one, xs in enumerate(spans) for x in xs
        }
        edges = [((o, x), (o, x + 1), inf) for o, x in places if (o, x + 1) in places]
        cg, sv = build_graph(gen_graph, n_layers=5, supervoxels=places, edges=edges)
        roots = [cg.get_root(sv[one, xs[0]]) for one, xs in enumerate(spans)]
        box = [[2, 0, 0], [4, 1, 1]]
        found = get_subgraph_nodes(cg, roots, bbox=box, return_layers=[1, 2, 3])
        for one, (root, xs) in enumerate(zip(roots, spans)):
            held = [sv[one, x] for x in xs if 2 <= x < 4]
            assert found[root][1].tolist() == held
            level2 = cg.get_parents(held) if held else np.array([])
            assert found[root][2].tolist() == level2.tolist()
            layer3 = cg.get_chunk_coordinates_multiple(found[root][3])
            assert layer3[:, 0].tolist() == ([1] if held else [])
