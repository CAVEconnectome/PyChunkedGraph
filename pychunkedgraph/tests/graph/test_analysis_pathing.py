"""Tests for pychunkedgraph.graph.analysis.pathing"""

import numpy as np
import pytest

from pychunkedgraph.graph.analysis.pathing import (
    get_first_shared_parent,
    get_children_at_layer,
    get_lvl2_edge_list,
    find_l2_shortest_path,
    compute_rough_coordinate_path,
)

from ..helpers import SV, build_graph


@pytest.fixture
def apart(gen_graph):
    """Two objects of one supervoxel each, in neighboring chunks (4 layers)."""
    return build_graph(gen_graph, n_layers=4, supervoxels={"a": SV(), "b": SV(x=1)})


def _line(cg, sv) -> list[int]:
    """The level 2 node over each supervoxel, in order."""
    return [int(cg.get_parent(one)) for one in sv.values()]


def test_the_first_shared_parent(two_chunks):
    """The lowest node over both, whichever is named first; also for two in one chunk."""
    cg, sv = two_chunks
    assert get_first_shared_parent(cg, sv["a0"], sv["a1"]) == cg.get_parent(sv["a0"])
    layer3 = cg.get_root(sv["b"], stop_layer=3)
    assert get_first_shared_parent(cg, sv["a0"], sv["b"]) == layer3
    assert get_first_shared_parent(cg, sv["b"], sv["a0"]) == layer3


def test_the_children_at_a_layer(chain):
    """With `allow_lower_layers` one whose child skips that layer has that child."""
    cg, sv = chain
    root, level2 = cg.get_root(sv["a"]), _line(cg, sv)
    upper = np.unique(cg.get_roots(list(sv.values()), stop_layer=3))
    assert sorted(get_children_at_layer(cg, root, 3)) == upper.tolist()
    assert sorted(get_children_at_layer(cg, root, 2)) == sorted(level2)
    under = get_children_at_layer(cg, level2[0], 2, allow_lower_layers=True)
    assert under.tolist() == [sv["a"]]


def test_two_objects_share_no_parent_no_edge_and_no_path(apart):
    cg, sv = apart
    assert get_first_shared_parent(cg, sv["a"], sv["b"]) is None
    assert get_lvl2_edge_list(cg, cg.get_root(sv["a"])).shape == (0, 2)
    assert find_l2_shortest_path(cg, *_line(cg, sv)) is None


def test_a_child_below_the_layer_is_given_only_when_allowed(apart):
    cg, sv = apart
    root, level2 = cg.get_root(sv["a"]), cg.get_parent(sv["a"])
    assert get_children_at_layer(cg, root, 3).size == 0
    lower = get_children_at_layer(cg, root, 3, allow_lower_layers=True)
    assert lower.tolist() == [level2]


def test_the_edges_between_level_2_nodes(chain):
    """Of the whole object, and of a box the ones between two nodes in it alone."""
    cg, sv = chain
    a, b, c, d = _line(cg, sv)
    pairs = {frozenset(pair) for pair in ((a, b), (b, c), (c, d))}
    root = cg.get_root(sv["a"])
    found = get_lvl2_edge_list(cg, root)
    assert {frozenset(pair) for pair in found.tolist()} == pairs and len(found) == 3
    size = np.array(cg.meta.graph_config.CHUNK_SIZE)
    box = np.array([[0, 0, 0], [2, 1, 1]]) * size
    found = get_lvl2_edge_list(cg, root, bbox=box)
    assert [set(pair) for pair in found.tolist()] == [{a, b}]
    beyond = get_lvl2_edge_list(cg, root, bbox=box + 9 * size)
    assert beyond.shape == (0, 2)


def test_the_shortest_path(chain):
    cg, sv = chain
    line = _line(cg, sv)
    assert find_l2_shortest_path(cg, line[0], line[-1]).tolist() == line
    assert find_l2_shortest_path(cg, line[1], line[0]).tolist() == line[1::-1]


def test_a_path_s_rough_coordinates_are_its_chunks_centers(chain):
    cg, sv = chain
    size = np.array(cg.meta.graph_config.CHUNK_SIZE)
    found = compute_rough_coordinate_path(cg, _line(cg, sv))
    for at, point in enumerate(found):
        assert point.dtype == np.float32
        assert point.tolist() == ((np.array([at, 0, 0]) + 0.5) * size).tolist()
