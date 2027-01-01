"""Tests for pychunkedgraph.graph.analysis.pathing"""

from datetime import datetime, timezone

import numpy as np
import pytest

from pychunkedgraph.graph import attributes
from pychunkedgraph.graph.analysis import pathing
from pychunkedgraph.graph.analysis.pathing import (
    get_first_shared_parent,
    get_children_at_layer,
    get_lvl2_edge_list,
    find_l2_shortest_path,
    compute_rough_coordinate_path,
)

from ..helpers import SV, StorageReads, as_upgraded, build_graph, edges, spy, write_cell

_CROSS_EDGES = attributes.Connectivity.CrossChunkEdge
_LINKS = [("a", "b", np.inf), ("b", "c", np.inf), ("c", "d", np.inf)]


@pytest.fixture
def apart(gen_graph):
    """Two objects of one supervoxel each, in neighboring chunks (4 layers)."""
    return build_graph(gen_graph, n_layers=4, supervoxels={"a": SV(), "b": SV(x=1)})


@pytest.fixture
def beside(gen_graph):
    """`chain`, and beside each of its inner two supervoxels another of their chunk, an
    object of its own."""
    where = {name: SV(x=at) for at, name in enumerate("abcd")}
    where |= {"b1": SV(x=1, seg=1), "c1": SV(x=2, seg=1)}
    return build_graph(gen_graph, n_layers=4, supervoxels=where, edges=_LINKS)


def _line(cg, sv, names=None) -> list[int]:
    """The level 2 node over each supervoxel, or over those of `names` alone, in order."""
    return [int(cg.get_parent(sv[name])) for name in names or sv]


def _merge(cg, one, other) -> None:
    cg.add_edges("user", [one, other], affinities=[0.3])


def _links(cg, root, time_stamp=None) -> set[frozenset]:
    """The pairs of level 2 nodes linked under `root`, each told once."""
    found = get_lvl2_edge_list(cg, root, time_stamp=time_stamp).tolist()
    pairs = {frozenset(pair) for pair in found}
    assert len(pairs) == len(found)
    return pairs


def _asked_for(monkeypatch) -> list[tuple[list[int], datetime]]:
    """The nodes the edge files are asked for from now on, a read each, and as of when."""
    asked = []
    note = lambda cg, nodes, time: asked.append((nodes.tolist(), time))
    spy(monkeypatch, pathing, "edge_file_pairs", note)
    return asked


def _in_a_row(line: list[int]) -> set[frozenset]:
    return {frozenset(pair) for pair in zip(line, line[1:])}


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


@pytest.mark.timeout(60)
def test_a_merge_across_a_chunk_border_is_a_link(apart):
    """The merge made the nodes at both its ends, and neither stores a supervoxel edge."""
    cg, sv = apart
    _merge(cg, sv["a"], sv["b"])
    line = _line(cg, sv)
    assert _links(cg, cg.get_root(sv["a"])) == _in_a_row(line)
    assert find_l2_shortest_path(cg, *line).tolist() == line


@pytest.mark.timeout(60)
def test_a_link_stays_when_edits_make_its_two_nodes_anew(beside, monkeypatch):
    """One after the other. The root of before keeps the links it had, in a box too: its
    nodes' cells tell them all, and no edge file is asked for."""
    cg, sv = beside
    first, before = cg.get_root(sv["a"]), _line(cg, sv, "abcd")
    _merge(cg, sv["b"], sv["b1"])
    _merge(cg, sv["c"], sv["c1"])
    line = _line(cg, sv, "abcd")
    assert [one in before for one in line] == [True, False, False, True]
    assert _links(cg, cg.get_root(sv["a"])) == _in_a_row(line)
    assert find_l2_shortest_path(cg, line[0], line[-1]).tolist() == line
    asked = _asked_for(monkeypatch)
    assert _links(cg, first) == _in_a_row(before)
    box = np.array([[0, 0, 0], [2, 1, 1]]) * cg.meta.graph_config.CHUNK_SIZE
    assert get_lvl2_edge_list(cg, first, bbox=box).tolist() == [sorted(before[:2])]
    assert asked == []


@pytest.mark.timeout(60)
def test_a_partner_held_by_an_old_id_is_looked_up(beside):
    """
    Two linked nodes, each holding the other by the ID an edit has replaced: linked, as of
    the time asked for, also once a later edit cut them apart.
    """
    cg, sv = beside
    _, old_b, old_c, _ = _line(cg, sv, "abcd")
    _merge(cg, sv["b"], sv["b1"])
    _merge(cg, sv["c"], sv["c1"])
    root, line = cg.get_root(sv["a"]), _line(cg, sv, "abcd")
    _, b, c, _ = line
    write_cell(cg, b, _CROSS_EDGES[3], edges([b, old_c]))
    write_cell(cg, c, _CROSS_EDGES[3], edges([c, old_b]))
    then = datetime.now(timezone.utc)
    assert _links(cg, root, then) == _in_a_row(line)
    cg.remove_edges("user", source_ids=sv["b"], sink_ids=sv["c"], mincut=False)
    assert cg.get_root(sv["b"]) != cg.get_root(sv["c"])
    assert _links(cg, root, then) == _in_a_row(line)


@pytest.mark.timeout(60)
@pytest.mark.parametrize("told", [True, False])
@pytest.mark.parametrize("at", [1, 2])
def test_a_partner_held_by_the_node_above_it(chain, monkeypatch, at, told):
    """
    A cell that holds its partner by the ID of the node over it, as an edit there leaves
    it, whether the partner's own cell tells the link or not. The edge files are asked for
    that cell's node alone. In a box that parts the two it is no link.
    """
    cg, sv = chain
    line = _line(cg, sv)
    node, partner = line[at], line[3 - at]
    write_cell(cg, node, _CROSS_EDGES[3], edges([node, cg.get_parent(partner)]))
    if not told:
        write_cell(cg, partner, _CROSS_EDGES[3], edges())
    root, now = cg.get_root(sv["a"]), datetime.now(timezone.utc)
    asked = _asked_for(monkeypatch)
    assert _links(cg, root, now) == _in_a_row(line)
    assert asked == [([node], now)]
    asked.clear()
    for x in (0, 2):
        box = np.array([[x, 0, 0], [x + 2, 1, 1]]) * cg.meta.graph_config.CHUNK_SIZE
        half = get_lvl2_edge_list(cg, root, bbox=box, time_stamp=now)
        assert half.tolist() == [sorted(line[x : x + 2])]
    assert asked == [([node], now)]


@pytest.mark.timeout(60)
def test_two_partners_that_hold_each_other_by_the_nodes_above_them(gen_graph):
    """
    Each has another link into the node the other's ID is of, told by the cell at that
    one's far end. The link between the two is told by neither's cell, nor by any other.
    """
    where = {"a": SV(), "b": SV(x=1), "b1": SV(x=1, seg=1)}
    where |= {"c": SV(x=2), "c1": SV(x=2, seg=1), "d": SV(x=3)}
    joined = [("a", "b"), ("a", "b1"), ("b", "c"), ("b", "c1"), ("b1", "c")]
    joined += [("c", "d"), ("c1", "d")]
    cg, sv = build_graph(gen_graph, 4, where, edges=[(*one, np.inf) for one in joined])
    node = dict(zip(where, _line(cg, sv)))
    linked = {frozenset((node[one], node[other])) for one, other in joined}
    b, c = node["b"], node["c"]
    write_cell(cg, b, _CROSS_EDGES[3], edges([b, cg.get_parent(c)]))
    write_cell(cg, c, _CROSS_EDGES[3], edges([c, cg.get_parent(b)]))
    now = datetime.now(timezone.utc)
    assert _links(cg, cg.get_root(sv["a"]), now) == linked


@pytest.mark.timeout(60)
def test_an_old_id_stands_for_every_part_of_its_node(gen_graph):
    """
    A cell holds the ID of a node that a cut has parted, both parts of which it touches:
    the one part's cell tells its link, the other's does not.
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels={"a": SV(), "b": SV(x=1), "b1": SV(x=1, seg=1)},
        edges=[("a", "b", np.inf), ("a", "b1", np.inf), ("b", "b1", 0.5)],
    )
    old = cg.get_parent(sv["b"])
    cg.remove_edges("user", atomic_edges=[[sv["b"], sv["b1"]]], mincut=False)
    a, b, b1 = _line(cg, sv)
    write_cell(cg, a, _CROSS_EDGES[2], edges([a, old]))
    write_cell(cg, b1, _CROSS_EDGES[2], edges())
    found = _links(cg, cg.get_root(sv["a"]), datetime.now(timezone.utc))
    assert found == {frozenset((a, b)), frozenset((a, b1))}


@pytest.mark.timeout(60)
def test_a_contact_that_no_cell_holds_is_no_link(gen_graph):
    """
    A node touches two of the next chunk, which are one object with it, and its cell holds
    but one, by its ID of before an edit: so a merge leaves it, that joins two objects at
    one of the places where they touch.
    """
    where = {"a": SV(), "b": SV(x=1), "c": SV(x=2), "c1": SV(x=2, seg=1), "d": SV(x=3)}
    joined = [("a", "b"), ("b", "c"), ("b", "c1"), ("c", "d"), ("c1", "d")]
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels=where | {"c2": SV(x=2, seg=2)},
        edges=[(*pair, np.inf) for pair in joined],
    )
    old = cg.get_parent(sv["c"])
    _merge(cg, sv["c"], sv["c2"])
    root, node = cg.get_root(sv["a"]), dict(zip(where, _line(cg, sv, where)))
    linked = {frozenset((node[one], node[other])) for one, other in joined}
    assert _links(cg, root) == linked
    write_cell(cg, node["b"], _CROSS_EDGES[3], edges([node["b"], old]))
    for name in ("c", "c1"):
        write_cell(cg, node[name], _CROSS_EDGES[3], edges())
    linked.remove(frozenset((node["b"], node["c1"])))
    assert _links(cg, root, datetime.now(timezone.utc)) == linked


@pytest.mark.timeout(60)
def test_a_pair_that_was_cut_is_no_link(gen_graph):
    """
    An old ID stands for both parts of a node that a cut parted, and the edge files hold
    an edge to each. The part cut from the node is in the object still, by another way.
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels={"a": SV(), "b": SV(x=1), "b1": SV(x=1, seg=1), "c": SV(x=2)},
        edges=[("a", "b", np.inf), ("a", "b1", 0.5), ("b", "b1", 0.5)]
        + [("b", "c", np.inf), ("b1", "c", np.inf)],
    )
    old = cg.get_parent(sv["b"])
    cut = [[sv["b"], sv["b1"]], [sv["a"], sv["b1"]]]
    cg.remove_edges("user", atomic_edges=cut, mincut=False)
    a, b, b1, c = _line(cg, sv)
    root = cg.get_root(sv["a"])
    linked = {frozenset(pair) for pair in ((a, b), (b, c), (b1, c))}
    assert cg.get_root(sv["b1"]) == root and _links(cg, root) == linked
    write_cell(cg, a, _CROSS_EDGES[2], edges([a, old]))
    write_cell(cg, b, _CROSS_EDGES[2], edges())
    assert _links(cg, root, datetime.now(timezone.utc)) == linked


@pytest.mark.timeout(60)
def test_a_partner_outside_the_asked_node_is_not_looked_up(chain, monkeypatch):
    """A link that leaves the two points' lowest common parent is on no path between
    them, whatever its cell holds."""
    cg, sv = chain
    *_, c, d = _line(cg, sv)
    gone = cg.get_parent(sv["a"])
    write_cell(cg, c, _CROSS_EDGES[3], edges([c, gone]))
    reads, now = StorageReads(monkeypatch, cg.client), datetime.now(timezone.utc)
    assert find_l2_shortest_path(cg, c, d, time_stamp=now).tolist() == [c, d]
    assert int(gone) not in reads.asked[None]


@pytest.mark.timeout(60)
def test_a_graph_upgraded_from_version_2_has_its_links(chain):
    """Its nodes hold their edges from the end of the ingest on, after its roots were
    made; a root is asked for as of then."""
    cg, sv = chain
    as_upgraded(cg, list(sv.values()))
    assert _links(cg, cg.get_root(sv["a"])) == _in_a_row(_line(cg, sv))


@pytest.mark.timeout(60)
@pytest.mark.parametrize("count", [2, 3])
def test_an_object_with_a_supervoxel_listed_twice_keeps_its_links(gen_graph, count):
    """
    Level 2 nodes of a chunk hold their partner by the ID of before a cut, which the edge
    files alone settle, and one lists a supervoxel of another: the files cannot be asked
    for these two in one read.
    """
    where = {f"a{seg}": SV(seg=seg) for seg in range(count)}
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels=where | {"b": SV(x=1), "b1": SV(x=1, seg=1)},
        edges=[(name, "b", np.inf) for name in where],
    )
    _merge(cg, sv["b"], sv["b1"])
    old = cg.get_parent(sv["b"])
    cg.remove_edges("user", source_ids=sv["b"], sink_ids=sv["b1"], mincut=False)
    *nodes, b, _ = _line(cg, sv)
    for node in nodes:
        write_cell(cg, node, _CROSS_EDGES[2], edges([node, old]))
    write_cell(cg, b, _CROSS_EDGES[2], edges())
    listed = np.array([sv["a0"], sv["a1"]], dtype=np.uint64)
    write_cell(cg, nodes[0], attributes.Hierarchy.Child, listed)
    found = _links(cg, cg.get_root(sv["b"]), datetime.now(timezone.utc))
    assert found == {frozenset((node, b)) for node in nodes}


def test_two_points_in_one_node_have_that_node_for_a_path(two_chunks):
    cg, sv = two_chunks
    node = cg.get_parent(sv["a0"])
    assert find_l2_shortest_path(cg, node, cg.get_parent(sv["a1"])).tolist() == [node]


@pytest.mark.parametrize("lost", ["bc", "abcd"])
def test_a_path_no_edge_makes_is_empty(chain, lost):
    """An object an older fault left in parts: one link gone, or every one, so that not
    even the ends have any. As of the object's making it is whole."""
    cg, sv = chain
    line = _line(cg, sv)
    layers = (3,) if lost == "bc" else (2, 3)
    for node in (cg.get_parent(sv[name]) for name in lost):
        for layer in layers:
            write_cell(cg, node, _CROSS_EDGES[layer], edges())
    now = datetime.now(timezone.utc)
    path = find_l2_shortest_path(cg, line[0], line[-1], time_stamp=now)
    assert path is not None and len(path) == 0
    assert _links(cg, cg.get_root(sv["a"])) == _in_a_row(line)
