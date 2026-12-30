"""Integration tests for stale edge detection and resolution.

Tests get_stale_nodes() and get_new_nodes() from stale.py using real graph
operations through the BigTable emulator.
"""

import fastremap
import numpy as np
import pytest

import datetime
from functools import partial
from itertools import count

from cachetools import LRUCache

from ..helpers import SV, above, build_graph, edges, partners, spy, write_cell
from ...graph import attributes, get_valid_timestamp, serializers
from ...graph.edges import Edges
from ...graph.edits import edits
from ...graph.cache import edit_scope
from ...graph.edges import stale
from ...graph.edges.stale import Staleness, get_latest_edges_wrapper
from ...graph.edges.stale import get_stale_nodes, get_new_nodes
from ...graph.edits.repair import proof
from ...graph.edits.repair.exceptions import DamagedHierarchy
from ...graph.edits.repair.proof import unresolved_damage
from ...graph.operation import GraphEditOperation
from ...ingest.upgrade import parent_layer as upgrade_parent_layer
from .edits import test_dead_edits as dead_edits


class TestStaleEdges:
    @pytest.mark.timeout(30)
    def test_stale_nodes_detected_after_split(self, gen_graph):
        """
        After a split, the old L2 parent IDs become stale.
        get_stale_nodes should identify them.

        ┌─────┬─────┐
        │  A¹ │  B¹ │
        │  1━━┿━━2  │
        │     │     │
        └─────┴─────┘
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a0": SV(), "b": SV(x=1)},
            edges=[("a0", "b", 0.5)],
        )

        # Get old parents before edit
        old_root = cg.get_root(sv["a0"])

        # Split
        cg.remove_edges(
            "test_user",
            source_ids=sv["a0"],
            sink_ids=sv["b"],
            mincut=False,
        )

        # The old root should now be stale
        stale = get_stale_nodes(cg, [old_root])
        assert old_root in stale

    @pytest.mark.timeout(30)
    def test_no_stale_nodes_for_current_ids(self, gen_graph):
        """
        Current (post-edit) node IDs should not be flagged as stale.

        ┌─────┬─────┐
        │  A¹ │  B¹ │
        │  1━━┿━━2  │
        │     │     │
        └─────┴─────┘
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a0": SV(), "b": SV(x=1)},
            edges=[("a0", "b", 0.5)],
        )

        # Split
        cg.remove_edges(
            "test_user",
            source_ids=sv["a0"],
            sink_ids=sv["b"],
            mincut=False,
        )

        # Current roots should not be stale
        new_root_1 = cg.get_root(sv["a0"])
        new_root_2 = cg.get_root(sv["b"])
        stale = get_stale_nodes(cg, [new_root_1, new_root_2])
        assert new_root_1 not in stale
        assert new_root_2 not in stale

    @pytest.mark.timeout(30)
    def test_get_new_nodes_resolves_to_correct_layer(self, gen_graph):
        """
        get_new_nodes should follow the parent chain from a supervoxel
        to the correct layer and return the current node at that layer.

        ┌─────┬─────┐
        │  A¹ │  B¹ │
        │  1━━┿━━2  │
        │     │     │
        └─────┴─────┘
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a0": SV(), "b": SV(x=1)},
            edges=[("a0", "b", 0.5)],
        )

        # Get L2 parent of SV 1 before edit
        sv1 = sv["a0"]
        old_l2_parent = cg.get_parent(sv1)

        # Split
        cg.remove_edges(
            "test_user",
            source_ids=sv["a0"],
            sink_ids=sv["b"],
            mincut=False,
        )

        # get_new_nodes should resolve SV to its current L2 parent
        new_l2 = get_new_nodes(cg, np.array([sv1], dtype=np.uint64), layer=2)
        current_l2_parent = cg.get_parent(sv1)
        assert new_l2[0] == current_l2_parent

    @pytest.mark.timeout(30)
    def test_no_stale_nodes_in_unaffected_region(self, gen_graph):
        """
        Nodes not involved in an edit should not be flagged as stale.

        ┌─────┬─────┬─────┐
        │  A¹ │  B¹ │  C¹ │
        │  1━━┿━━2  │  3  │
        │     │     │     │
        └─────┴─────┴─────┘
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=4,
            supervoxels={"a0": SV(), "b": SV(x=1), "c": SV(x=2)},
            edges=[("a0", "b", 0.5)],
        )

        # Get the isolated node's root before edit
        isolated_root = cg.get_root(sv["c"])

        # Split nodes 1 and 2
        cg.remove_edges(
            "test_user",
            source_ids=sv["a0"],
            sink_ids=sv["b"],
            mincut=False,
        )

        # The isolated root should not be stale — it was unaffected
        stale = get_stale_nodes(cg, [isolated_root])
        assert isolated_root not in stale

    @pytest.mark.timeout(30)
    def test_get_new_nodes_returns_self_for_non_stale(self, gen_graph):
        """
        For freshly created nodes with no edits, get_new_nodes should return
        the nodes themselves (identity mapping).

        ┌─────┐
        │  A¹ │
        │  1  │
        │     │
        └─────┘
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=4,
            supervoxels={"a0": SV()},
        )

        sv0 = sv["a0"]
        l2_parent = cg.get_parent(sv0)

        # get_new_nodes at layer 2 should return the same L2 parent
        result = get_new_nodes(cg, np.array([sv0], dtype=np.uint64), layer=2)
        assert result[0] == l2_parent

    @pytest.mark.timeout(30)
    def test_get_stale_nodes_empty_for_fresh_graph(self, gen_graph):
        """
        In a freshly built graph with no edits, no nodes should be stale.

        ┌─────┬─────┐
        │  A¹ │  B¹ │
        │  1━━┿━━2  │
        │     │     │
        └─────┴─────┘
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a0": SV(), "b": SV(x=1)},
            edges=[("a0", "b", 0.5)],
        )

        root = cg.get_root(sv["a0"])
        l2_0 = cg.get_parent(sv["a0"])
        l2_1 = cg.get_parent(sv["b"])

        # No edits have been performed, so all nodes should be non-stale
        stale = get_stale_nodes(cg, [root, l2_0, l2_1])
        assert len(stale) == 0

    @pytest.mark.timeout(30)
    def test_get_new_nodes_multiple_svs(self, gen_graph):
        """
        get_new_nodes with multiple supervoxels should return an array
        of the same length, each mapped to its current L2 parent.

        ┌─────┬─────┐
        │  A¹ │  B¹ │
        │  1━━┿━━2  │
        │     │     │
        └─────┴─────┘
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a0": SV(), "b": SV(x=1)},
            edges=[("a0", "b", 0.5)],
        )

        sv1 = sv["a0"]
        sv2 = sv["b"]
        svs = np.array([sv1, sv2], dtype=np.uint64)

        result = get_new_nodes(cg, svs, layer=2)
        assert result.shape == (2,)
        # Each SV should map to its L2 parent
        assert result[0] == cg.get_parent(sv1)
        assert result[1] == cg.get_parent(sv2)

    @pytest.mark.timeout(30)
    def test_get_new_nodes_with_duplicate_svs(self, gen_graph):
        """
        get_new_nodes should handle duplicate SVs correctly,
        returning the same result for duplicate inputs.

        ┌─────┐
        │  A¹ │
        │  1  │
        │     │
        └─────┘
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a0": SV()},
        )

        sv0 = sv["a0"]
        svs = np.array([sv0, sv0, sv0], dtype=np.uint64)

        result = get_new_nodes(cg, svs, layer=2)
        assert result.shape == (3,)
        # All should map to the same L2 parent
        expected = cg.get_parent(sv0)
        assert np.all(result == expected)

    @pytest.mark.timeout(30)
    def test_get_stale_nodes_with_l2_ids_after_merge(self, gen_graph):
        """
        After a merge, the old L2 IDs should become stale.

        ┌─────┐
        │  A¹ │
        │ 1 2 │  (isolated, then merged)
        │     │
        └─────┘
        """
        atomic_chunk_bounds = np.array([1, 1, 1])
        cg, sv = build_graph(
            gen_graph,
            n_layers=2,
            atomic_chunk_bounds=atomic_chunk_bounds,
            supervoxels={"a0": SV(), "a1": SV(seg=1)},
        )

        sv0 = sv["a0"]
        sv1 = sv["a1"]

        # Get L2 parents before merge (each SV has its own L2 parent)
        old_l2_0 = cg.get_parent(sv0)
        old_l2_1 = cg.get_parent(sv1)

        # Merge
        cg.add_edges(
            "test_user",
            [sv0, sv1],
            affinities=[0.3],
        )

        # Old L2 parents should now be stale
        stale = get_stale_nodes(cg, [old_l2_0, old_l2_1])
        assert old_l2_0 in stale or old_l2_1 in stale

    @pytest.mark.timeout(30)
    def test_get_stale_nodes_returns_numpy_array(self, gen_graph):
        """
        get_stale_nodes should always return a numpy ndarray, even when
        no nodes are stale.

        ┌─────┐
        │  A¹ │
        │  1  │
        │     │
        └─────┘
        """
        atomic_chunk_bounds = np.array([1, 1, 1])
        cg, sv = build_graph(
            gen_graph,
            n_layers=2,
            atomic_chunk_bounds=atomic_chunk_bounds,
            supervoxels={"a0": SV()},
        )

        sv0 = sv["a0"]

        root = cg.get_root(sv0)
        stale = get_stale_nodes(cg, [root])
        assert isinstance(stale, np.ndarray)

    @pytest.mark.timeout(30)
    def test_get_new_nodes_at_root_layer(self, gen_graph):
        """
        get_new_nodes called with layer=root_layer should return the root node.

        ┌─────┐
        │  A¹ │
        │  1  │
        │     │
        └─────┘
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=4,
            supervoxels={"a0": SV()},
        )

        sv0 = sv["a0"]

        root = cg.get_root(sv0)
        root_layer = cg.get_chunk_layer(root)

        result = get_new_nodes(cg, np.array([sv0], dtype=np.uint64), layer=root_layer)
        assert result.shape == (1,)
        assert result[0] == root


def _names(*nodes) -> np.ndarray:
    """The cx partners a cell holds."""
    return np.array(nodes, dtype=np.uint64)


def _row_of_chunks(gen_graph, **more):
    """
    One object over four level 2 chunks in a row along x, in a five layer graph:

        x=1      x=2    x=3          x=4
        c━d ┅┅┅┅ a1 ━━━ a ┅┅┅┅┅┅┅┅ b1━bz
                        e ┅┅┅┅┅┅┅┅┅┅┅┅┘

    `a`-`b1` and `e`-`bz` cross at layer 4, `d`-`a1` at layer 3, `a1`-`a` at layer 2.
    At layer 4 the cross edges of the level 3 node over `a1` and `a` hold the level 2
    node of `b1` and `bz`: that side has no node between level 2 and layer 4. `more` are
    supervoxels by name, each an object of its own.
    """
    return build_graph(
        gen_graph,
        n_layers=5,
        supervoxels={
            "c": SV(x=1),
            "d": SV(x=1, seg=1),
            "a1": SV(x=2),
            "a": SV(x=3),
            "e": SV(x=3, seg=1),
            "b1": SV(x=4),
            "bz": SV(x=4, seg=1),
            **more,
        },
        edges=[
            ("c", "d", 0.5),
            ("d", "a1", 0.5),
            ("a1", "a", 0.5),
            ("a", "b1", 0.5),
            ("e", "bz", 0.5),
            ("b1", "bz", 0.5),
        ],
    )


def _write_names(cg, node, layer: int, partners: list[int]) -> None:
    """Store `node`'s cross edges at `layer` as holding exactly `partners`."""
    pairs = np.array([[node, name] for name in partners], dtype=np.uint64)
    write_cell(cg, node, attributes.Connectivity.CrossChunkEdge[layer], pairs)


def _groups_at_layer_4(cg, edited: int, *held: int) -> list[set[int]]:
    """The groups an edit of level 2 node `edited` forms at layer 4, its layer 4 node's
    cross edges holding `held` and no other node."""
    level2 = np.array([edited], dtype=np.uint64)
    above_a = cg.get_parent(cg.get_parent(level2[0]))
    with edit_scope(cg):
        build = edits.CreateParentNodes(
            cg,
            new_l2_ids=[],
            operation_id=np.uint64(7),
            time_stamp=datetime.datetime.now(datetime.timezone.utc),
            old_hierarchy_d=edits._init_old_hierarchy(cg, level2),
        )
        groups = build._get_connected_components(
            np.array([above_a], dtype=np.uint64),
            4,
            edges(*[[above_a, one] for one in held]),
        )
    return [set(one.tolist()) for one in groups]


def _no_chunk_read(*args, **kwargs):
    raise AssertionError("the stored supervoxel edges answer, no chunk's edges")


def _far_cut(gen_graph):
    """The graph after `b1` and `bz` are cut apart: `bz` leaves with `e`."""
    cg, sv = _row_of_chunks(gen_graph)
    far = cg.get_parent(sv["b1"])
    above_a = above(cg, sv["a"])
    assert cg.get_chunk_layer(above_a) == 3
    assert partners(cg, above_a, 4) == [far]
    cg.remove_edges("user", source_ids=sv["b1"], sink_ids=sv["bz"], mincut=False)
    assert cg.get_root(sv["bz"]) == cg.get_root(sv["e"]) != cg.get_root(sv["a"])
    return cg, sv, far, above_a


def _hold_alone(cg, supervoxel: int, far: int) -> None:
    """Have the level 2 node of `supervoxel` hold `far` at layer 4, and no other there."""
    node = cg.get_parent(supervoxel)
    column = attributes.Connectivity.CrossChunkEdge[4]
    write_cell(cg, node, column, edges([node, far]))


def _joined_a_layer_at_a_time(cg, far: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """`stale._joined` of live nodes as its loop gave it: a climb to each layer in turn."""
    under = np.zeros(len(far), dtype=np.uint64)
    layers = cg.get_chunk_layers(nodes)
    for layer in np.unique(layers):
        free = np.flatnonzero(under == 0)
        line = get_new_nodes(cg, far[free], layer)
        held = np.isin(line, nodes[layers == layer])
        under[free[held]] = line[held]
    return under


class TestOneClimb:
    @pytest.mark.timeout(60)
    def test_the_joined_nodes_are_those_a_climb_a_layer_found(self, gen_graph):
        """
        Over nodes of layers 2 to 5, a level 2 node's parent skipping layer 3 among
        them, the one climb finds for each supervoxel the node the climbs a layer at a
        time found: the lowest of its ancestors among them.
        """
        cg, sv = _row_of_chunks(gen_graph)
        svs = np.array(list(sv.values()), dtype=np.uint64)
        layer3 = cg.get_roots(svs[[0, 2]], stop_layer=3)
        layer4 = cg.get_roots(svs[[5]], stop_layer=4)
        nodes = np.concatenate(
            [cg.get_parents(svs[[1, 5]]), layer3, layer4, [cg.get_root(sv["e"])]]
        ).astype(np.uint64)
        assert set(cg.get_chunk_layers(nodes).tolist()) == {2, 3, 4, 5}
        under = stale._joined(cg, svs, nodes)
        assert under.tolist() == _joined_a_layer_at_a_time(cg, svs, nodes).tolist()
        assert np.all(under != 0)
        assert under[[1, 5]].tolist() == cg.get_parents(svs[[1, 5]]).tolist()

    @pytest.mark.timeout(60)
    def test_the_chain_test_gives_a_far_end_every_held_node_of_its_chain(
        self, gen_graph
    ):
        """
        Held: `a`'s level 2 node and its parent, one chain. `a` lies under both, `a1`
        under the parent alone, `e` under neither. Far ends that are nodes: `a1`'s level 2
        node is on the parent's chain below it, the layer 4 node over both is on both
        chains above them, and `e`'s level 2 node is on neither.
        """
        cg, sv = _row_of_chunks(gen_graph)
        near_a = cg.get_parent(sv["a"])
        above_a = cg.get_parent(near_a)
        held = np.array([near_a, above_a], dtype=np.uint64)
        svs = np.array([sv["a"], sv["a1"], sv["e"]], dtype=np.uint64)
        on = stale.on_chain(cg, svs, held)
        assert on.tolist() == [[True, True], [False, True], [False, False]]
        far = [cg.get_parent(sv["a1"]), cg.get_parent(above_a), cg.get_parent(sv["e"])]
        on = stale.on_chain(cg, np.array(far, dtype=np.uint64), held)
        assert on.tolist() == [[False, True], [True, True], [False, False]]
        assert stale.on_chain(cg, svs[:0], held).shape == (0, 2)

    @pytest.mark.timeout(60)
    def test_each_lift_is_the_one_its_own_layer_gave(self, gen_graph):
        """Parts lifted to a layer each, in one climb, as one `get_new_nodes` each."""
        cg, sv = _row_of_chunks(gen_graph)
        svs = np.array(list(sv.values()), dtype=np.uint64)
        parts = [svs[:3], svs[3:], svs[:0], svs[::-1]]
        layers = [3, 4, 2, 5]
        lifted = stale._each_lifted(cg, parts, layers, None)
        assert [lift.tolist() for lift in lifted] == [
            get_new_nodes(cg, part, layer).tolist()
            for part, layer in zip(parts, layers)
        ]
        assert stale._each_lifted(cg, [], [], None) == []


class TestStaleNamesReplaced:
    """A stale partner is replaced from the cells below it, and a level 2 one from the
    node's supervoxel edges; never by a search of the nodes nearby."""

    @pytest.mark.timeout(60)
    def test_the_node_between_keeps_the_replaced_name(self, gen_graph):
        """The edit rewrites the far side's direct partners alone."""
        cg, sv, far, above_a = _far_cut(gen_graph)
        assert partners(cg, above_a, 4) == [far]
        assert far in get_stale_nodes(cg, [far])
        assert partners(cg, cg.get_parent(sv["a"]), 4) == [cg.get_parent(sv["b1"])]

    @pytest.mark.timeout(60)
    def test_a_split_node_resolves_to_the_half_holding_the_edge(self, gen_graph):
        """Both halves have a live edge at that layer; one of them is with `e`."""
        cg, sv, far, above_a = _far_cut(gen_graph)
        latest, nodes = get_latest_edges_wrapper(
            cg, {4: edges([above_a, far])}, unresolved=unresolved_damage(cg, None)
        )
        half = cg.get_parent(sv["b1"])
        assert latest[4].tolist() == [[above_a, half]]
        assert cg.get_parent(sv["bz"]) not in nodes

    @pytest.mark.timeout(60)
    def test_a_later_edit_groups_no_node_of_the_other_object(self, gen_graph):
        """The rebuild that reads the stale partner keeps the two objects apart."""
        cg, sv, far, above_a = _far_cut(gen_graph)
        other_root = cg.get_root(sv["bz"])
        cg.remove_edges("user", source_ids=sv["c"], sink_ids=sv["d"], mincut=False)
        root = cg.get_root(sv["a"])
        leaves = cg.get_children(cg.get_l2children([root]), flatten=True)
        assert set(leaves.tolist()) == {sv[k] for k in ("d", "a1", "a", "b1")}
        assert cg.get_root(sv["bz"]) == other_root
        assert partners(cg, above_a, 4) == [cg.get_parent(sv["b1"])]

    @pytest.mark.timeout(60)
    def test_an_edit_that_met_a_stale_name_is_marked_in_its_log(self, gen_graph):
        """The log row of an edit that read a replaced partner holds the mark, alone."""
        cg, sv, _, _ = _far_cut(gen_graph)
        met = cg.remove_edges(
            "user", source_ids=sv["c"], sink_ids=sv["d"], mincut=False
        )
        marked = cg.client.read_log_entries(
            having=attributes.OperationLogs.StaleCrossEdges
        )
        assert [int(operation) for operation in marked] == [int(met.operation_id)]

    @pytest.mark.timeout(60)
    def test_the_upgrade_reads_a_level_2_name_from_the_stored_supervoxel_edges(
        self, gen_graph, monkeypatch
    ):
        """A version 2 graph stores them with every level 2 node: no chunk is read."""
        cg, sv, far, _ = _far_cut(gen_graph)
        monkeypatch.setattr(cg, "chunk_edge_parts", _no_chunk_read)
        near_a, near_e = cg.get_parent(sv["a"]), cg.get_parent(sv["e"])
        latest, _ = get_latest_edges_wrapper(
            cg,
            {4: edges([near_a, far], [near_e, far])},
            atomic_cross_edges_stored=True,
            unresolved=unresolved_damage(cg, None, warn=True),
        )
        expected = [
            [near_a, cg.get_parent(sv["b1"])],
            [near_e, cg.get_parent(sv["bz"])],
        ]
        assert sorted(latest[4].tolist()) == sorted(expected)

    @pytest.mark.timeout(60)
    def test_the_upgrade_reads_them_for_a_level_2_node_reached_from_above(
        self, gen_graph, monkeypatch
    ):
        """The cross edges of the node between hold the replaced node, and so do its
        level 2 child's."""
        cg, sv, far, above_a = _far_cut(gen_graph)
        near_a = cg.get_parent(sv["a"])
        stale_cell = cg.client.mutate_row(
            serializers.serialize_uint64(near_a),
            {attributes.Connectivity.CrossChunkEdge[4]: edges([near_a, far])},
            time_stamp=get_valid_timestamp(None),
        )
        cg.client.write([stale_cell])
        monkeypatch.setattr(cg, "chunk_edge_parts", _no_chunk_read)
        latest, _ = get_latest_edges_wrapper(
            cg,
            {4: edges([above_a, far])},
            atomic_cross_edges_stored=True,
            unresolved=unresolved_damage(cg, None, warn=True),
        )
        assert latest[4].tolist() == [[above_a, cg.get_parent(sv["b1"])]]

    @pytest.mark.timeout(60)
    def test_the_upgrade_states_a_node_from_the_stored_supervoxel_edges(
        self, gen_graph, monkeypatch
    ):
        """Its level 2 child's cross edges hold the replaced node: the upgrade reads no
        chunk."""
        cg, sv, far, above_a = _far_cut(gen_graph)
        near_a = cg.get_parent(sv["a"])
        now = get_valid_timestamp(None)
        monkeypatch.setattr(cg, "chunk_edge_parts", _no_chunk_read)
        monkeypatch.setattr(
            upgrade_parent_layer,
            "CX_EDGES",
            {above_a: {now: {4: edges([near_a, far])}}},
        )
        rows = upgrade_parent_layer.update_cross_edges(cg, 3, above_a, now)
        cg.client.write(rows)
        assert partners(cg, above_a, 4) == [cg.get_parent(sv["b1"])]

    @pytest.mark.timeout(60)
    def test_an_edit_reads_no_supervoxel_edges_stored_with_a_level_2_node(
        self, gen_graph, monkeypatch
    ):
        """A version 3 graph expires them: the chunk's edges answer."""
        cg, sv, far, _ = _far_cut(gen_graph)

        def expired(*args, **kwargs):
            raise AssertionError("a version 3 graph keeps none")

        monkeypatch.setattr(cg, "get_atomic_cross_edges", expired)
        near_a, near_e = cg.get_parent(sv["a"]), cg.get_parent(sv["e"])
        latest, _ = get_latest_edges_wrapper(
            cg,
            {4: edges([near_a, far], [near_e, far])},
            unresolved=unresolved_damage(cg, None),
        )
        expected = [
            [near_a, cg.get_parent(sv["b1"])],
            [near_e, cg.get_parent(sv["bz"])],
        ]
        assert sorted(latest[4].tolist()) == sorted(expected)

    @pytest.mark.timeout(60)
    def test_an_edge_between_two_objects_gives_no_name_and_is_left_apart(
        self, gen_graph
    ):
        """
        Its ends share no node one layer above the edge's layer, nor a root. No edit cut
        it: one makes the node at each end anew, and `a`'s holds the one once over `bz`.
        """
        cg, sv, far, _ = _far_cut(gen_graph)
        _hold_alone(cg, sv["a"], far)
        pairs = edges([sv["a"], sv["bz"]])
        partners = np.array([far], dtype=np.uint64)
        found, lost, apart = stale._far_parents(cg, pairs, partners, None)
        assert found.far.size == 0 and lost.tolist() == [far]
        assert apart.tolist() == [cg.get_parent(sv["bz"])]

    @pytest.mark.timeout(180)
    def test_it_is_left_apart_too_whatever_a_dead_edit_landed_on_its_other_object(
        self, gen_graph, no_dumps, monkeypatch
    ):
        """That object is live until the edit has ended, though its next root has no row,
        though the climb from `bz` breaks; and so is `bz`'s own after it."""
        for rows in count():
            cg, sv, far, _ = _far_cut(partial(gen_graph, graph_id=f"cut-{rows}"))
            _hold_alone(cg, sv["a"], far)
            ends = dict(source_ids=sv["e"], sink_ids=sv["bz"], mincut=False)
            landing = dead_edits._after(rows, np.random.default_rng(rows))
            ask = lambda: cg.remove_edges("user", **ends)
            gone = dead_edits._run(monkeypatch, cg.client, landing, ask) is None
            pairs, partners = edges([sv["a"], sv["bz"]]), np.array(
                [far], dtype=np.uint64
            )
            found, *_, apart = stale._far_parents(cg, pairs, partners, None)
            assert found.far.size == 0, rows
            assert apart.tolist() == [cg.get_parent(sv["bz"])], rows
            if not gone:
                break
        assert rows > 5

    @pytest.mark.timeout(60)
    def test_a_merge_beside_a_cut_takes_no_pair_that_was_cut_for_an_edge(
        self, gen_graph, monkeypatch
    ):
        """
            x=2   x=3          x=4       x=5
            f     a ┅┅┅┅┅┅┅┅┅┅ b, b1 ━━━ d
                  e ┅┅┅┅┅┅┅┅┅┅┅┅┅┅┅┅┅┅┅┅┅┘

        `a` is cut from `b`, and merged with `e` of its own chunk. `e`'s node still holds
        the node there was over `b` and `d`, by its edge to `d`. The pair `a`-`b` lay
        under that one too, but it is `a`'s node, made anew by the cut, that would hold it.
        """
        at = {"f": SV(x=2), "a": SV(x=3), "e": SV(x=3, seg=1), "d": SV(x=5)}
        at |= {"b": SV(x=4), "b1": SV(x=4, seg=1)}
        pairs = [("a", "e"), ("a", "b"), ("b", "d"), ("e", "d")]
        cg, sv = build_graph(gen_graph, 5, at, [(*pair, 0.5) for pair in pairs])
        cut = partial(cg.remove_edges, "user", mincut=False)
        cut(source_ids=sv["a"], sink_ids=sv["e"])
        # A node anew over `b` and `d` is written into `e`'s cell, with none over `e`'s
        # own there; once `f` gives it one, the next is written into that one's alone.
        cg.add_edges("user", [sv["b"], sv["b1"]], affinities=[0.3])
        over = above(cg, sv["b"])
        cg.add_edges("user", [sv["e"], sv["f"]], affinities=[0.3])
        cut(source_ids=sv["a"], sink_ids=sv["b"])
        assert partners(cg, cg.get_parent(sv["e"]), 4) == [over]
        assert partners(cg, cg.get_parent(sv["a"]), 4) == []
        assert over != above(cg, sv["b"])
        monkeypatch.setattr(GraphEditOperation, "_repeatable", lambda _: False)
        cg.add_edges("user", [sv["a"], sv["e"]], affinities=[0.3])
        merged = cg.get_parent(sv["a"])
        assert merged == cg.get_parent(sv["e"])
        across = {cg.get_parent(sv["b"]), cg.get_parent(sv["d"])}
        assert set(partners(cg, merged, 4)) == across
        assert np.unique(cg.get_roots(list(sv.values()))).size == 1

    @pytest.mark.timeout(60)
    def test_two_stale_partners_of_one_chain_are_one_partner_paired_once(
        self, gen_graph
    ):
        """
        After `a1` and `a` are cut apart, `a`'s old level 2 node and its old parent are
        both stale, one chain. The edge from `b1` to `a` lies under each, so neither is
        lost, and `a`'s new level 2 node takes their place.
        """
        cg, sv = _row_of_chunks(gen_graph)
        near_a = cg.get_parent(sv["a"])
        above_a = cg.get_parent(near_a)
        cg.remove_edges("user", source_ids=sv["a1"], sink_ids=sv["a"], mincut=False)
        assert set(get_stale_nodes(cg, [near_a, above_a])) == {near_a, above_a}
        pairs = edges([sv["b1"], sv["a"]])
        stale_partners = np.array([near_a, above_a], dtype=np.uint64)
        found, *none = stale._far_parents(cg, pairs, stale_partners, None)
        assert found.far.tolist() == [cg.get_parent(sv["a"])]
        assert found.under.all() and not any(one.size for one in none)

    @pytest.mark.timeout(60)
    def test_a_fresh_piece_holding_a_node_of_the_holder_s_chain_settles(
        self, gen_graph
    ):
        """
        After the cut, `b1`'s new level 2 node, one of the fresh pieces of the old level
        2 node of `b1` and `bz`, holds the parent of `a`'s level 2 node, alone or beside
        it: either is a node of the holder's chain, so the piece is the successor.
        """
        cg, sv, far, above_a = _far_cut(gen_graph)
        near_a = cg.get_parent(sv["a"])
        pieces = [cg.get_parent(sv["b1"]), cg.get_parent(sv["bz"])]
        fresh = np.array(pieces, dtype=np.uint64)
        stale_partners = np.array([far], dtype=np.uint64)
        column = attributes.Connectivity.CrossChunkEdge[4]
        for held in ([above_a], [near_a, above_a]):
            write_cell(cg, pieces[0], column, edges(*[[pieces[0], h] for h in held]))
            settled = stale._settled_successors(
                cg, near_a, 4, stale_partners, None, fresh
            )
            assert settled[far].tolist() == [pieces[0]]

    @pytest.mark.timeout(60)
    def test_a_level_2_name_with_no_edge_fails_an_edit_and_not_the_upgrade(
        self, gen_graph, monkeypatch
    ):
        """An edit fails on a partner no supervoxel edge stands behind; the upgrade,
        which reads the pairs stored with the node, lets the partner go."""
        cg, sv, far, _ = _far_cut(gen_graph)
        node = cg.get_parent(sv["a"])
        pairs = edges([sv["a"], sv["bz"]])
        held, wanted = {node: {4: np.array([far], dtype=np.uint64)}}, {node: {4}}
        partners = np.array([far], dtype=np.uint64)
        monkeypatch.setattr(
            stale, "edge_file_pairs", lambda cg, nodes, _: {node: pairs}
        )
        with pytest.raises(AssertionError, match="Edge not found"):
            stale._level2_replacements(
                cg, held, wanted, partners, None, unresolved=unresolved_damage(cg, None)
            )
        monkeypatch.setattr(
            cg, "get_atomic_cross_edges", lambda nodes: {node: {4: pairs}}
        )
        upgraded = stale._level2_replacements(
            cg,
            held,
            wanted,
            partners,
            None,
            atomic_cross_edges_stored=True,
            unresolved=unresolved_damage(cg, None, warn=True),
        )
        assert upgraded[(node, 4)].size == 0

    @pytest.mark.timeout(60)
    def test_the_upgrade_caches_change_no_answer(self, gen_graph):
        cg, sv, far, above_a = _far_cut(gen_graph)
        near_e = cg.get_parent(sv["e"])
        cx_edges = {4: edges([above_a, far], [near_e, far])}
        now = datetime.datetime.now(datetime.timezone.utc)
        plain, _ = get_latest_edges_wrapper(
            cg, cx_edges, parent_ts=now, unresolved=unresolved_damage(cg, now)
        )
        stale.PARENTS_CACHE, stale.CHILDREN_CACHE = LRUCache(1024), LRUCache(1024)
        try:
            cached, _ = get_latest_edges_wrapper(
                cg, cx_edges, parent_ts=now, unresolved=unresolved_damage(cg, now)
            )
            assert len(stale.CHILDREN_CACHE) > 0
        finally:
            stale.PARENTS_CACHE = stale.CHILDREN_CACHE = None
        assert sorted(cached[4].tolist()) == sorted(plain[4].tolist())

    @pytest.mark.timeout(60)
    def test_the_upgrade_keeps_each_parent_with_its_node(self, gen_graph):
        """One pass over all the nodes, one of them twice and one its cache let go."""
        cg, sv = _row_of_chunks(gen_graph)
        names = ("c", "a", "bz", "a1", "a")
        nodes = np.array([sv[name] for name in names], dtype=np.uint64)
        plain = stale._parents(cg, nodes, None)
        assert len(set(plain.tolist())) == 4
        stale.PARENTS_CACHE = LRUCache(3)
        try:
            now = datetime.datetime.now(datetime.timezone.utc)
            cached = stale._parents(cg, nodes, now)
        finally:
            stale.PARENTS_CACHE = None
        assert cached.tolist() == plain.tolist()

    @pytest.mark.timeout(60)
    def test_a_name_is_judged_once(self, gen_graph, monkeypatch):
        cg, sv, far, above_a = _far_cut(gen_graph)
        judged = Staleness(cg)
        assert judged.among([far, above_a]).tolist() == [far]
        asked = []
        judge = stale.get_stale_nodes

        def counted(cg_, nodes, parent_ts=None):
            asked.extend(np.asarray(nodes).tolist())
            return judge(cg_, nodes, parent_ts=parent_ts)

        monkeypatch.setattr(stale, "get_stale_nodes", counted)
        assert judged.among([far, above_a]).tolist() == [far]
        assert asked == []

    @pytest.mark.timeout(60)
    def test_a_node_the_edit_replaces_is_stale_once_built_to_its_layer(self, gen_graph):
        cg, sv, _, above_a = _far_cut(gen_graph)
        judged = Staleness(cg, replaced=[above_a])
        assert judged.among([above_a]).size == 0
        judged.built(3)
        assert judged.among([above_a]).tolist() == [above_a]

    @pytest.mark.timeout(60)
    def test_a_lift_takes_one_layer_for_each_node(self, gen_graph):
        cg, sv = _row_of_chunks(gen_graph)
        near_a = cg.get_parent(sv["a"])
        lifted = get_new_nodes(cg, [sv["a"], sv["a"]], np.array([2, 3]))
        assert lifted.tolist() == [near_a, cg.get_parent(near_a)]

    @pytest.mark.timeout(60)
    def test_nodes_of_every_layer_are_judged_in_one_climb(self, gen_graph, monkeypatch):
        """A level a read, whatever the number of layers the nodes sit at."""
        cg, sv, far, above_a = _far_cut(gen_graph)
        nodes = [far, cg.get_parent(sv["a"]), above_a, cg.get_parent(above_a)]
        layers = cg.get_chunk_layers(np.array(nodes, dtype=np.uint64))
        assert layers.tolist() == [2, 2, 3, 4]
        reads = []
        read_parents = cg.get_parents

        def counted(*args, **kwargs):
            reads.append(args)
            return read_parents(*args, **kwargs)

        monkeypatch.setattr(cg, "get_parents", counted)
        assert get_stale_nodes(cg, nodes).tolist() == [far]
        assert len(reads) <= cg.meta.layer_count - 1

    @pytest.mark.timeout(60)
    def test_one_read_of_a_chunks_edges_serves_every_node_in_it(
        self, gen_graph, monkeypatch
    ):
        cg, sv, far, _ = _far_cut(gen_graph)
        reads = []
        spy(
            monkeypatch,
            cg,
            "chunk_edge_parts",
            lambda *args, **options: reads.append(args),
        )
        near_a, near_e = cg.get_parent(sv["a"]), cg.get_parent(sv["e"])
        get_latest_edges_wrapper(
            cg,
            {4: edges([near_a, far], [near_e, far])},
            unresolved=unresolved_damage(cg, None),
        )
        assert len(reads) == 1

    @pytest.mark.timeout(60)
    def test_the_nodes_a_build_lifts_a_name_to_are_judged_with_the_name(
        self, gen_graph, monkeypatch
    ):
        """The cross edges built hold the far side's level 3 node, which no cell held
        before the build: that node is judged in the first walk, and in no later one."""
        cg, sv = build_graph(
            gen_graph,
            n_layers=6,
            supervoxels={
                "n1": SV(x=7),
                "n2": SV(x=6),
                "n3": SV(x=6, seg=1),
                "f1": SV(x=8),
                "f2": SV(x=9),
                "f3": SV(x=10),
            },
            edges=[
                ("n1", "n2", 0.5),
                ("n2", "n3", 0.5),
                ("n1", "f1", 0.5),
                ("f1", "f2", 0.5),
                ("f2", "f3", 0.5),
            ],
        )
        lifted_to = above(cg, sv["f1"])
        assert cg.get_chunk_layer(lifted_to) == 3
        assert cg.get_root(sv["n1"]) == cg.get_root(sv["f1"])
        walks = []
        first_leaves = cg.get_single_leaf_multiple

        def recorded(nodes):
            walks.append(np.asarray(nodes).tolist())
            return first_leaves(nodes)

        monkeypatch.setattr(cg, "get_single_leaf_multiple", recorded)
        cg.remove_edges("user", source_ids=sv["n2"], sink_ids=sv["n3"], mincut=False)
        new_level_3 = above(cg, sv["n1"])
        assert partners(cg, new_level_3, 5) == [lifted_to]
        assert lifted_to in walks[0]
        assert all(lifted_to not in later for later in walks[1:])


class TestGroupingAndWriteBack:
    """What the rebuild does with the partner ids the stale step hands it."""

    @pytest.mark.timeout(60)
    def test_a_name_no_child_records_fails_the_edit(self, gen_graph):
        """With no edge below it at that layer, the partner can be neither replaced nor
        proved gone."""
        cg, sv = _row_of_chunks(gen_graph)
        far = cg.get_parent(sv["b1"])
        above_c = above(cg, sv["c"])
        assert cg.get_chunk_layer(above_c) == 3
        cg.remove_edges("user", source_ids=sv["b1"], sink_ids=sv["bz"], mincut=False)
        with pytest.raises(AssertionError, match="Edge not found"):
            get_latest_edges_wrapper(
                cg, {4: edges([above_c, far])}, unresolved=unresolved_damage(cg, None)
            )

    def _two_cuts(self, gen_graph):
        """`b1`-`bz` and `c`-`d` cut: the node over `a` and the two replaced level 2 nodes."""
        cg, sv, far, above_a = _far_cut(gen_graph)
        gone = cg.get_parent(sv["c"])
        cg.remove_edges("user", source_ids=sv["c"], sink_ids=sv["d"], mincut=False)
        assert above(cg, sv["a"]) == above_a
        return cg, sv, far, gone, above_a

    @pytest.mark.timeout(60)
    def test_a_name_nothing_took_the_place_of_fails_the_edit(self, gen_graph):
        """A stale partner stood for an edge: the node's cross edges hold a node over one
        of the partner's supervoxels now, or the edit fails."""
        cg, sv, far, gone, above_a = self._two_cuts(gen_graph)
        with pytest.raises(AssertionError, match=f"Edge not found.*{gone}"):
            get_latest_edges_wrapper(
                cg,
                {4: edges([above_a, far], [above_a, gone])},
                unresolved=unresolved_damage(cg, None),
            )

    @pytest.mark.timeout(60)
    def test_every_node_whose_partner_nothing_replaces_is_told_at_once(self, gen_graph):
        """An edit meets all of them in one run, and a repair needs no round for each."""
        cg, sv, _, gone, above_a = self._two_cuts(gen_graph)
        told, above_e = [], above(cg, sv["e"])
        get_latest_edges_wrapper(
            cg,
            {4: edges([above_a, gone], [above_e, gone])},
            unresolved=told.append,
        )
        [unreplaced] = told
        assert {(int(one.node), *one.lost.tolist()) for one in unreplaced} == {
            (above_a, gone),
            (above_e, gone),
        }
        with pytest.raises(DamagedHierarchy) as raised:
            unresolved_damage(cg, None)(unreplaced)
        assert [found.nodes[0] for found in raised.value.findings] == [
            one.node for one in unreplaced
        ]

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize("first", ["b1", "bz"])
    def test_a_name_any_of_its_supervoxels_stands_for_is_not_lost(
        self, gen_graph, monkeypatch, first
    ):
        """The half holding the edge need not hold the partner's first supervoxel."""
        cg, sv, far, _, above_a = self._two_cuts(gen_graph)
        half = np.array([cg.get_parent(sv["b1"])], dtype=np.uint64)
        monkeypatch.setattr(
            cg,
            "get_single_leaf_multiple",
            lambda nodes: np.array([sv[first]] * len(nodes), dtype=np.uint64),
        )
        key = (above_a, 4)
        was_stale = {key: np.array([far], dtype=np.uint64)}
        assert not stale._lost_names(cg, was_stale, {key: half}, None)

    @pytest.mark.timeout(60)
    def test_a_name_inside_a_current_node_of_the_stale_one_is_found(self, gen_graph):
        """A current node higher than a partner is read further: the partner can lie
        in it."""
        cg, sv = _row_of_chunks(gen_graph)
        old_root, above_c = cg.get_root(sv["c"]), above(cg, sv["c"])
        cg.remove_edges("user", source_ids=sv["b1"], sink_ids=sv["bz"], mincut=False)
        assert old_root in get_stale_nodes(cg, [old_root])
        assert above_c not in get_stale_nodes(cg, [above_c])
        for name in (above_c, cg.get_parent(sv["c"]), cg.get_root(sv["e"])):
            partners = np.array([name], dtype=np.uint64)
            assert not stale._holds_none(cg, old_root, partners, None)
        assert stale._holds_none(cg, old_root, np.array([], dtype=np.uint64), None)

    @pytest.mark.timeout(60)
    def test_the_upgrade_says_a_name_is_lost_and_goes_on(self, gen_graph, monkeypatch):
        """The upgrade warns of a partner nothing took the place of, and lets it go."""
        cg, sv, far, gone, above_a = self._two_cuts(gen_graph)
        said = []
        monkeypatch.setattr(proof.logger, "warning", said.append)
        latest, _ = get_latest_edges_wrapper(
            cg,
            {4: edges([above_a, far], [above_a, gone])},
            atomic_cross_edges_stored=True,
            unresolved=unresolved_damage(cg, None, warn=True),
        )
        assert latest[4].tolist() == [[above_a, cg.get_parent(sv["b1"])]]
        assert len(said) == 1 and f"Edge not found: {above_a}" in said[0]
        assert str(gone) in said[0] and str(far) not in said[0]

    @pytest.mark.timeout(60)
    def test_a_partner_another_parent_keeps_fails_the_edit(self, gen_graph):
        """Its parent is not among those the edit replaces, so the hierarchy is
        inconsistent before the edit: grouping it would give it a second parent."""
        cg, sv = _row_of_chunks(gen_graph)
        cg.remove_edges("user", source_ids=sv["b1"], sink_ids=sv["bz"], mincut=False)
        level2 = np.array([cg.get_parent(sv["a"])], dtype=np.uint64)
        build = edits.CreateParentNodes(
            cg,
            new_l2_ids=[],
            operation_id=np.uint64(7),
            time_stamp=datetime.datetime.now(datetime.timezone.utc),
            old_hierarchy_d=edits._init_old_hierarchy(cg, level2),
        )
        above_a = cg.get_parent(level2[0])
        sibling = above(cg, sv["c"])
        of_other_object = above(cg, sv["e"])
        nodes = np.array([above_a], dtype=np.uint64)
        free = np.array([sibling], dtype=np.uint64)
        assert build._replaced_partners(free, nodes, 3).size == 0
        partners = np.array([sibling, of_other_object], dtype=np.uint64)
        with pytest.raises(AssertionError, match="inconsistent hierarchy"):
            build._replaced_partners(partners, nodes, 3)

    @pytest.mark.timeout(60)
    def test_a_sibling_another_node_holds_fails_the_edit(self, gen_graph):
        """A replaced node lists it, yet its own parent in storage is another node: the
        hierarchy is inconsistent before the edit."""
        cg, sv = _row_of_chunks(gen_graph)
        cg.remove_edges("user", source_ids=sv["b1"], sink_ids=sv["bz"], mincut=False)
        level2 = np.array([cg.get_parent(sv["a"])], dtype=np.uint64)
        above_a = cg.get_parent(level2[0])
        sibling = above(cg, sv["c"])
        of_other_object = above(cg, sv["e"])
        successor = above_a + np.uint64(7)

        def nodes_to_group():
            build = edits.CreateParentNodes(
                cg,
                new_l2_ids=[],
                operation_id=np.uint64(7),
                time_stamp=datetime.datetime.now(datetime.timezone.utc),
                old_hierarchy_d=edits._init_old_hierarchy(cg, level2),
                new_old_id_d={successor: {above_a}},
                old_new_id_d={above_a: {successor}},
            )
            return build._get_layer_node_ids(np.array([successor]), 3).tolist()

        assert nodes_to_group() == sorted([sibling, successor])
        taken = cg.client.mutate_row(
            serializers.serialize_uint64(sibling),
            {attributes.Hierarchy.Parent: of_other_object},
            time_stamp=get_valid_timestamp(None),
        )
        cg.client.write([taken])
        with pytest.raises(AssertionError, match="inconsistent hierarchy"):
            nodes_to_group()

    def test_a_node_joining_from_outside_brings_the_nodes_it_names(self, gen_graph):
        """`a`'s layer 4 node holds `b`'s as a cross-edge partner and `b`'s holds `e`'s:
        all three are one group, though no node of the node set holds `e`'s."""
        cg, sv = _row_of_chunks(gen_graph)
        above_a = cg.get_parent(above(cg, sv["a"]))
        above_b = above(cg, sv["b1"])
        above_e = above(cg, sv["e"])
        groups = _groups_at_layer_4(cg, cg.get_parent(sv["a"]), above_b)
        assert {above_a, above_b, above_e} in groups

    def test_a_joining_node_s_lower_name_is_lifted_to_the_layer(self, gen_graph):
        """The joining node's cross edges hold `e`'s level 2 node: its layer 4 node is
        the one grouped, and its own parent keeping it fails no edit."""
        cg, sv = _row_of_chunks(gen_graph)
        above_a = cg.get_parent(above(cg, sv["a"]))
        above_b = above(cg, sv["b1"])
        above_e = above(cg, sv["e"])
        _write_names(cg, above_b, 4, [above_a, cg.get_parent(sv["e"])])
        groups = _groups_at_layer_4(cg, cg.get_parent(sv["a"]), above_b)
        assert {above_a, above_b, above_e} in groups

    def test_a_member_s_lower_held_node_is_lifted_before_it_is_compared(
        self, gen_graph
    ):
        """The layer 4 node's own cross edges hold `b`'s level 2 node and the layer 4
        node over it, one chain: the lower one is lifted to the layer before any
        comparison, so its parent keeping it fails no edit, and they group once."""
        cg, sv = _row_of_chunks(gen_graph)
        above_a = cg.get_parent(above(cg, sv["a"]))
        near_b, above_b = cg.get_parent(sv["b1"]), above(cg, sv["b1"])
        above_e = above(cg, sv["e"])
        for held in ([near_b], [near_b, above_b]):
            groups = _groups_at_layer_4(cg, cg.get_parent(sv["a"]), *held)
            assert {above_a, above_b, above_e} in groups

    def test_a_joining_node_naming_a_node_another_parent_keeps_fails_the_edit(
        self, gen_graph
    ):
        """After the split `e`'s side is another object: a joining node whose cross edges
        hold its layer 4 node makes the hierarchy inconsistent before the edit."""
        cg, sv = _row_of_chunks(gen_graph)
        cg.remove_edges("user", source_ids=sv["b1"], sink_ids=sv["bz"], mincut=False)
        above_a = cg.get_parent(above(cg, sv["a"]))
        above_b = above(cg, sv["b1"])
        of_other_object = above(cg, sv["e"])
        _write_names(cg, above_b, 4, [above_a, of_other_object])
        with pytest.raises(AssertionError, match="inconsistent hierarchy"):
            _groups_at_layer_4(cg, cg.get_parent(sv["a"]), above_b)

    def test_each_node_a_joining_node_brings_is_asked_for_its_own_edges(
        self, gen_graph, monkeypatch
    ):
        """A chain of three nodes, each held by the cross edges of the one before alone:
        the last is grouped only if the second's edges are read after it joined."""
        cg, sv = _row_of_chunks(gen_graph)
        level2 = np.array([cg.get_parent(sv["a"])], dtype=np.uint64)
        build = edits.CreateParentNodes(
            cg,
            new_l2_ids=[],
            operation_id=np.uint64(7),
            time_stamp=datetime.datetime.now(datetime.timezone.utc),
            old_hierarchy_d=edits._init_old_hierarchy(cg, level2),
        )
        first, second, third, fourth = (np.uint64(n) for n in (11, 12, 13, 14))
        chain = {12: edges([second, third]), 13: edges([third, fourth])}
        asked = []

        def joining_edges(nodes, layer):
            asked.append(nodes.tolist())
            return chain.get(int(nodes[0]), edges())

        monkeypatch.setattr(build, "_joining_edges", joining_edges)
        monkeypatch.setattr(build, "_kept_by_another_parent", lambda nodes: nodes[:0])
        groups = build._get_connected_components(
            np.array([first]), 4, edges([first, second])
        )
        assert asked == [[12], [13], [14]]
        assert [sorted(one.tolist()) for one in groups] == [[11, 12, 13, 14]]

    def test_a_joining_node_s_cell_goes_through_the_stale_step(
        self, gen_graph, monkeypatch
    ):
        """Its edges are the ones the stale step returns, as the node set's are: a stale
        partner in its cell is replaced before any node is grouped."""
        cg, sv = _row_of_chunks(gen_graph)
        level2 = np.array([cg.get_parent(sv["a"])], dtype=np.uint64)
        above_b = above(cg, sv["b1"])
        above_e = above(cg, sv["e"])
        build = edits.CreateParentNodes(
            cg,
            new_l2_ids=[],
            operation_id=np.uint64(7),
            time_stamp=datetime.datetime.now(datetime.timezone.utc),
            old_hierarchy_d=edits._init_old_hierarchy(cg, level2),
        )
        asked = []

        def latest(nodes):
            asked.append(nodes.tolist())
            return {4: edges([above_b, above_e])}, np.array([above_b, above_e])

        monkeypatch.setattr(build, "_latest_cross_edges", latest)
        joined = build._joining_edges(np.array([above_b], dtype=np.uint64), 4)
        assert asked == [[above_b]]
        assert joined.tolist() == [[above_b, above_e]]

    def test_the_nodes_whose_cross_edges_changed_are_found_whatever_the_order(self):
        before = {3: edges([1, 2], [1, 3], [5, 6]), 4: edges([7, 8])}
        reordered = {3: edges([5, 6], [1, 3], [1, 2]), 4: edges([7, 8])}
        assert edits._changed_sources(before, reordered).size == 0
        replaced = {3: edges([1, 2], [1, 9], [5, 6]), 4: edges([7, 8])}
        assert edits._changed_sources(before, replaced).tolist() == [1]
        emptied = {3: before[3]}
        assert edits._changed_sources(before, emptied).tolist() == [7]
        assert edits._changed_sources(emptied, before).tolist() == [7]


def _rows_renamed_one_by_one(edges, own_old_ids, partner, new_id, descendants):
    """A partner's cell rewritten row by row, with numpy's and fastremap's own calls."""
    edges = fastremap.remap(edges, own_old_ids, preserve_missing_labels=True)
    if descendants is not None:
        flip_edge = np.array([partner, new_id], dtype=np.uint64)
        edges = np.concatenate([edges, [flip_edge]]).astype(np.uint64)
        edges[np.isin(edges[:, 1], descendants), 1] = new_id
    return np.unique(edges, axis=0)


class TestNeighbourRewrite:
    """What an edit writes into the cells of its new nodes' partners."""

    def _replaced(self, cg, *nodes) -> Staleness:
        """An edit's record that has replaced the level 2 `nodes` and built past them."""
        judged = Staleness(cg, None, replaced=nodes)
        judged.built(2)
        return judged

    @pytest.mark.timeout(60)
    def test_a_partner_keeps_a_name_the_new_node_does_not_replace(self, gen_graph):
        """Only the IDs the new node replaces give way to it: another replaced ID's
        successor may hold no such edge."""
        cg, sv = _row_of_chunks(gen_graph)
        new_id = above(cg, sv["a"])
        partner, own, other = cg.get_parent(sv["b1"]), 111, 222
        updated = edits._update_neighbor_cx_edges_single(
            cg,
            new_id,
            {own: new_id},
            {partner: 4},
            {partner: {4: edges([partner, own], [partner, other])}},
            {new_id: np.array([], dtype=np.uint64)},
        )
        expected = sorted([[partner, new_id], [partner, other]])
        assert updated[partner][4].tolist() == expected

    @pytest.mark.timeout(60)
    def test_a_partner_names_the_new_node_in_place_of_its_descendants(self, gen_graph):
        """At the layer the new node's cross edges hold a partner, the partner's hold the
        node back, once, in place of each descendant its cell held; another layer's cell
        keeps them."""
        cg, sv = _row_of_chunks(gen_graph)
        new_id = above(cg, sv["a"])
        partner, under, other = cg.get_parent(sv["b1"]), 333, 222
        cells = {
            3: edges([partner, under]),
            4: edges([partner, under], [partner, other]),
        }
        updated = edits._update_neighbor_cx_edges_single(
            cg,
            new_id,
            {},
            {partner: 4},
            {partner: cells},
            {new_id: np.array([444, under, under], dtype=np.uint64)},
        )
        expected = sorted([[partner, new_id], [partner, other]])
        assert updated[partner][4].tolist() == expected
        assert updated[partner][3].tolist() == [[partner, under]]
        assert updated[partner][4].dtype == np.uint64

    @pytest.mark.timeout(60)
    def test_a_partner_with_no_cell_at_the_layer_is_given_one(self, gen_graph):
        """The new node alone, at the one layer its cross edges hold the partner: held by
        one side alone, the edge would not count when the partner's parent is chosen."""
        cg, sv = _row_of_chunks(gen_graph)
        new_id, partner = above(cg, sv["a"]), cg.get_parent(sv["b1"])
        for cells in ({}, {3: edges([partner, 222])}):
            updated = edits._update_neighbor_cx_edges_single(
                cg,
                new_id,
                {},
                {partner: 4},
                {partner: cells},
                {new_id: np.array([], dtype=np.uint64)},
            )
            assert updated[partner].keys() == {4, *cells}
            assert updated[partner][4].tolist() == [[partner, new_id]]
            assert updated[partner][4].dtype == np.uint64

    def test_the_name_wise_rewrite_equals_the_row_wise_one(self):
        """Renaming a cell's partners alone gives the rows a row by row rename gives: for
        small ids and ids past the signed range, with plain and with numpy dict keys."""
        rng = np.random.default_rng(11)
        for case in range(300):
            base = np.uint64((case % 2) * 2**63)

            def drawn(most: int) -> np.ndarray:
                few = rng.integers(1, 40, rng.integers(0, most))
                return few.astype(np.uint64) + base

            partner, new_id = base + np.uint64(900), base + np.uint64(901)
            partners = np.append(drawn(12), base + np.uint64(1))
            sources = np.full(partners.size, partner, dtype=np.uint64)
            edges = np.column_stack((sources, partners))
            old = drawn(4)
            own_old_ids = {
                one: new_id for one in (old if case % 4 < 2 else old.tolist())
            }
            below = np.unique(drawn(6))
            for descendants in (None, below):
                want = _rows_renamed_one_by_one(
                    edges, own_old_ids, partner, new_id, descendants
                )
                got = edits._renamed_names(partners, own_old_ids, new_id, descendants)
                assert got.dtype == np.uint64
                rows = np.column_stack(
                    (np.full(got.size, partner, dtype=np.uint64), got)
                )
                assert rows.tolist() == want.tolist()

    @pytest.mark.timeout(60)
    def test_a_replaced_name_no_new_node_took_is_read_from_the_cells_below(
        self, gen_graph
    ):
        """The cross edges hold the half of the replaced node that holds the edge, not
        its lineage."""
        cg, sv, far, above_a = _far_cut(gen_graph)
        cells = {(above_a, 4): _names(far)}
        now = edits._resolve_old_names(cg, cells, None, self._replaced(cg, far))
        assert now[(above_a, 4)].tolist() == [cg.get_parent(sv["b1"])]

    @pytest.mark.timeout(60)
    def test_a_replaced_name_with_no_edge_behind_it_fails_the_edit(self, gen_graph):
        cg, sv, far, gone, above_a = TestGroupingAndWriteBack()._two_cuts(gen_graph)
        cells = {(above_a, 4): _names(far, gone)}
        with pytest.raises(AssertionError, match=f"Edge not found.*{gone}"):
            edits._resolve_old_names(cg, cells, None, self._replaced(cg, far, gone))

    @pytest.mark.timeout(60)
    def test_an_older_name_with_no_edge_behind_it_stays_in_its_cell(self, gen_graph):
        """An earlier edit replaced it, or left the false edge it stands for: this one
        does not fail on it, and puts right what it replaced itself."""
        cg, sv, far, gone, above_a = TestGroupingAndWriteBack()._two_cuts(gen_graph)
        cells = {(above_a, 4): _names(far, gone)}
        now = edits._resolve_old_names(cg, cells, None, self._replaced(cg, far))
        assert now[(above_a, 4)].tolist() == sorted([cg.get_parent(sv["b1"]), gone])

    @pytest.mark.timeout(60)
    def test_an_older_name_is_resolved_with_the_one_that_took_its_place(
        self, gen_graph
    ):
        """
        A cell holds a node and the one a merge made of it, and a cut of `b1` from `bz`
        replaces the second: taken for current, the first would hide what stands for `b1`.
        """
        cg, sv, older, newer, of_a = self._older_and_newer(gen_graph)
        cg.remove_edges("user", source_ids=sv["b1"], sink_ids=sv["bz"], mincut=False)
        cells = {(of_a, 4): _names(older, newer)}
        now = edits._resolve_old_names(cg, cells, None, self._replaced(cg, newer))
        assert now[(of_a, 4)].tolist() == [cg.get_parent(sv["b1"])]

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize("below", [False, True], ids=["it alone", "its child too"])
    def test_an_older_name_with_no_edge_behind_it_keeps_to_its_own_cell(
        self, gen_graph, below
    ):
        """
        The node over `a` holds one, of an object that touches none of its own: the cell
        of `a` beside it has its older name resolved all the same. With no node at the
        layer between, `a`'s own cell holds that name by the same ID, and neither fails.
        """
        apart = dict(g=SV(x=4, seg=3), h=SV(x=4, seg=4))
        cg, sv, older, newer, of_a = self._older_and_newer(gen_graph, **apart)
        cg.add_edges("user", [sv["g"], sv["h"]], affinities=[0.3])
        gone = cg.get_parent(sv["g"])
        for one, other in (("g", "h"), ("b1", "bz")):
            cg.remove_edges(
                "user", source_ids=sv[one], sink_ids=sv[other], mincut=False
            )
        over_a, now_b1 = above(cg, sv["a"]), cg.get_parent(sv["b1"])
        cells = {(over_a, 4): _names(gone, newer)}
        if below:
            column = attributes.Connectivity.CrossChunkEdge[4]
            write_cell(cg, of_a, column, edges([of_a, newer], [of_a, gone]))
        else:
            cells[(of_a, 4)] = _names(older, newer)
        now = edits._resolve_old_names(cg, cells, None, self._replaced(cg, newer))
        assert now.pop((over_a, 4)).tolist() == sorted([now_b1, gone])
        assert [names.tolist() for names in now.values()] == [[now_b1]] * (not below)

    def _older_and_newer(self, gen_graph, **more):
        """
        After a merge of `n`, alone in the chunk of `b1`, onto it: the graph, the level 2
        node of `b1` before the merge and after it, and that of `a`, which the merge keeps
        and whose cell at layer 4 holds both. `more` are supervoxels by name, each an
        object of its own.
        """
        cg, sv = _row_of_chunks(gen_graph, n=SV(x=4, seg=2), **more)
        of_a, older = cg.get_parents([sv["a"], sv["b1"]])
        cg.add_edges("user", [sv["b1"], sv["n"]], affinities=[0.3])
        newer = cg.get_parent(sv["b1"])
        assert newer != older and cg.get_parent(sv["a"]) == of_a
        assert partners(cg, of_a, 4) == [newer]
        column = attributes.Connectivity.CrossChunkEdge[4]
        write_cell(cg, of_a, column, edges([of_a, older], [of_a, newer]))
        return cg, sv, older, newer, of_a

    @pytest.mark.timeout(120)
    def test_an_old_name_a_kept_child_holds_is_put_right(self, gen_graph):
        """
        A neurite `a`-`m`-`x`-`y`-`e`-`b` crosses a high border of chunks at `x`-`y`, and
        `c`-`d`-`f` runs beside it and touches it at `a` and at `b`. The neurite was merged
        of pieces, the one of the border first. The cut of the two replaces the nodes over
        `y`, `e` and `b`, and those over `m` and `x`, whose own nodes it keeps: a kept one
        that held one of the first by its ID would hold an edge its parent does not.
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=7,
            supervoxels={
                "a": SV(x=6, y=1, z=1),
                "m": SV(x=6, y=1),
                "x": SV(x=7, y=1),
                "y": SV(x=8, y=1),
                "e": SV(x=9, y=1),
                "b": SV(x=10, y=1),
                "c": SV(x=7, y=2, z=1),
                "d": SV(x=8, y=2, z=1),
                "f": SV(x=9, y=2, z=1),
            },
            edges=[(*pair, 0.5) for pair in ("ye", "eb", "cd", "df", "bf")],
        )
        merged = [[sv[one], sv[other]] for one, other in ("xy", "mx", "am")]
        touching = np.array([*merged, [sv["a"], sv["c"]]], dtype=np.uint64).T
        cg.mock_edges += Edges(*touching) + Edges(*touching[::-1])
        for pair in merged:
            cg.add_edges("user", pair, affinities=[0.3])
        assert np.unique(cg.get_roots(list(sv.values()))).size == 1
        cut = [[sv["a"], sv["c"]], [sv["b"], sv["f"]]]
        cg.remove_edges("user", atomic_edges=cut, mincut=False)
        neurite, beside = (
            cg.get_roots([sv[one] for one in of]) for of in ("amxyeb", "cdf")
        )
        assert np.unique(neurite).size == np.unique(beside).size == 1
        assert neurite[0] != beside[0]

    @pytest.mark.timeout(120)
    def test_an_old_id_of_a_layer_above_the_rewrite_s_is_resolved_by_the_last_pass(
        self, gen_graph
    ):
        """
        The level 2 node over `a1` holds, one-sidedly, the old layer 3 node over `c`-`d`
        in its layer 3 cx edges. A split of `c` from `d` rewrites that node at layer 2,
        when the layer 3 node is not yet known stale, and no new ID of a later layer holds
        it: the per-layer step leaves the old ID there, and `run`'s last pass resolves it
        to a node over `d`.
        """
        cg, sv = _row_of_chunks(gen_graph)
        partner = int(cg.get_parent(sv["a1"]))
        old = int(cg.get_parent(cg.get_parent(sv["c"])))
        assert cg.get_chunk_layer(old) == 3
        held = edges([partner, cg.get_parent(sv["d"])], [partner, old])
        write_cell(cg, partner, attributes.Connectivity.CrossChunkEdge[3], held)
        cg.remove_edges("user", source_ids=sv["c"], sink_ids=sv["d"], mincut=False)
        held = partners(cg, partner, 3)
        assert old not in held
        assert cg.get_parent(sv["d"]) in held

    @pytest.mark.timeout(120)
    def test_the_last_pass_goes_through_a_replaced_node_beside_the_one_made_of_it(
        self, gen_graph
    ):
        """
        The nodes of layers 2 and 3 over `y` hold the layer 5 node over `z` at layer 6, and
        those over `z` the layer 3 node over `y`. A merge at both replaces them all:

            x=13  x=14  x=15        x=16
            y2┅┅┅┅y1━━━━y ┅┅┅┅┅┅┅┅┅ z━━z1, at y=5, and ┅┅z2, at y=3
                        w ┅┅┅┅┅┅┅┅┅ w1

        The rewrite at layer 2 passes over the old layer 3 node over `y`, whose row no live
        tree holds. The old layer 5 node stays in the new layer 3 node's cell till the last
        pass, which resolves it from the level 2 node the merge made below.
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=7,
            supervoxels={
                "y": SV(x=15, y=4),
                "y1": SV(x=14, y=4),
                "y2": SV(x=13, y=4),
                "z": SV(x=16, y=4),
                "z1": SV(x=16, y=5),
                "z2": SV(x=16, y=3),
                "w": SV(x=15, y=4, seg=1),
                "w1": SV(x=16, y=4, seg=1),
            },
            edges=[
                ("y", "y1", 0.5),
                ("y1", "y2", 0.5),
                ("z", "z1", 0.5),
                ("z", "z2", 0.5),
                ("y", "z", 0.5),
                ("w", "w1", 0.5),
            ],
            atomic_chunk_bounds=np.array([32, 8, 1]),
        )
        over_y, over_z = above(cg, sv["y"]), above(cg, sv["z"])
        high = cg.get_parent(cg.get_parent(over_z))
        assert [cg.get_chunk_layer(node) for node in (over_y, over_z, high)] == [
            3,
            3,
            5,
        ]
        for one, over, name in (("y", over_y, high), ("z", over_z, over_y)):
            for node in (cg.get_parent(sv[one]), over):
                _write_names(cg, node, 6, [name])
        joins = [[sv["y"], sv["w"]], [sv["z"], sv["w1"]]]
        before = {at: partners(cg, over_y, at) for at in range(3, 7)}
        cg.add_edges("user", joins, affinities=[0.3, 0.3])
        assert {at: partners(cg, over_y, at) for at in range(3, 7)} == before
        assert np.unique(cg.get_roots(list(sv.values()))).size == 1
        lines = [[cg.get_parent(sv[one]), above(cg, sv[one])] for one in "yz"]
        for node, partner in zip(*lines):
            assert partners(cg, node, 6) == [partner]
            assert partners(cg, partner, 6) == [node]

    def _merged_beside_a_stale_partner(self, gen_graph):
        """
        After the cut of `b1` from `bz`, a cut of `a1` from `a` replaces `a`'s level 2
        node with a successor. `b1`'s level 2 node then holds at layer 4 the replaced one,
        stale, in place of the successor: a cell an edit left for a later one to resolve.
        A merge of `b1` with `bz` gives a new level 2 node whose cells hold that stale
        partner, which the merge does not replace. Returns the graph, its supervoxels,
        the stale partner, its successor, and the cx cells of both as they stood before
        the merge.
        """
        cg, sv, _, _ = _far_cut(gen_graph)
        stale_one = cg.get_parent(sv["a"])
        cg.remove_edges("user", source_ids=sv["a1"], sink_ids=sv["a"], mincut=False)
        successor, near_b1 = cg.get_parent(sv["a"]), cg.get_parent(sv["b1"])
        assert successor != stale_one
        assert stale_one in get_stale_nodes(cg, [stale_one])
        column = attributes.Connectivity.CrossChunkEdge[4]
        write_cell(cg, near_b1, column, edges([near_b1, stale_one]))
        before = {}
        for node, cells in cg.get_cross_chunk_edges([stale_one, successor]).items():
            before[node] = {layer: cell.tolist() for layer, cell in cells.items()}
        cg.add_edges("user", [sv["b1"], sv["bz"]], affinities=[0.3])
        assert cg.get_root(sv["b1"]) == cg.get_root(sv["bz"]) == cg.get_root(sv["a"])
        return cg, sv, stale_one, successor, before

    @pytest.mark.timeout(120)
    def test_the_partner_update_writes_no_row_of_a_stale_partner(self, gen_graph):
        """i.1: the stale partner the merge does not replace keeps its cx cells."""
        cg, _, stale_one, _, before = self._merged_beside_a_stale_partner(gen_graph)
        cells = cg.get_cross_chunk_edges([stale_one])[stale_one]
        assert {layer: cell.tolist() for layer, cell in cells.items()} == before[
            stale_one
        ]

    @pytest.mark.timeout(120)
    def test_the_stale_partner_s_successor_holds_what_the_edit_left_it_before(
        self, gen_graph
    ):
        """
        i.2: leaving the stale partner out changes nothing on its successor. The merge
        leaves the successor's cx cells as they stood before it, as the edit did while
        it still wrote the stale partner's row.
        """
        cg, _, _, successor, before = self._merged_beside_a_stale_partner(gen_graph)
        cells = cg.get_cross_chunk_edges([successor])[successor]
        assert {layer: cell.tolist() for layer, cell in cells.items()} == before[
            successor
        ]

    @pytest.mark.timeout(60)
    def test_a_cell_naming_no_old_node_is_left_as_it_is(self, gen_graph):
        cg, sv = _row_of_chunks(gen_graph)
        above_a, far = above(cg, sv["a"]), cg.get_parent(sv["b1"])
        cells = {(above_a, 4): _names(far)}
        assert edits._resolve_old_names(cg, cells, None, Staleness(cg)) == {}


class TestUnresolvedDamage:
    """The edit's answer to stale cx partners resolution cannot replace."""

    def test_the_warning_answer_still_raises_where_no_child_records_an_edge(self):
        unresolved = unresolved_damage(None, None, warn=True)
        lost = np.array([7], dtype=np.uint64)
        with pytest.raises(AssertionError, match="Edge not found: 5 has no child"):
            unresolved([stale.Unreplaced(5, 3, stale.Unresolved.NO_CHILD_EDGE, lost)])

    def test_the_warning_answer_logs_where_nothing_replaces(self, monkeypatch):
        said = []
        monkeypatch.setattr(proof.logger, "warning", said.append)
        lost = np.array([7], dtype=np.uint64)
        unresolved_damage(None, None, warn=True)(
            [stale.Unreplaced(5, 3, stale.Unresolved.NO_REPLACEMENT, lost)]
        )
        assert said == [
            "Edge not found: 5 names no node at layer 3 in place of [7]; None"
        ]
