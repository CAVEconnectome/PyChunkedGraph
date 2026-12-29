"""What the graph object's readers and ID helpers answer, on small graphs."""

from datetime import datetime, timedelta, UTC
from unittest.mock import patch

import numpy as np
import pytest
from kvdbclient.base import OPERATION_ROWS

from ..helpers import SV, build_graph
from ...graph import attributes, serializers
from ...graph.exceptions import PreconditionError


def _ids(*nodes) -> np.ndarray:
    return np.array(nodes, dtype=np.uint64)


class TestParentsAndChildren:
    def test_is_root(self, two_chunks):
        cg, sv = two_chunks
        assert cg.is_root(cg.get_root(sv["a0"])) and not cg.is_root(sv["a0"])

    def test_parents_come_in_the_order_asked(self, two_chunks):
        """Of a set too, as a remesh after an edit asks them."""
        cg, sv = two_chunks
        nodes = {cg.get_parent(one) for one in sv.values()} | set(sv.values())
        found = dict(zip(nodes, cg.get_parents(nodes).tolist()))
        assert found == {node: cg.get_parent(node) for node in nodes}
        assert cg.get_parents(set()).size == 0
        one, _, other = parents = cg.get_parents(_ids(*sv.values()), stored=True)
        assert parents.tolist() == [one, one, other] and one != other
        assert cg.get_chunk_layers(parents).tolist() == [2, 2, 2]

    @pytest.mark.timeout(30)
    def test_every_parent_a_node_had_is_given_newest_first(self, merged):
        cg, sv, old, root, _ = merged
        ((now, before),) = cg.get_parents(_ids(sv["a0"]), current=False)
        assert [now[0], before[0]] == [root, old[0]]
        assert isinstance(now[1], datetime) and now[1] > before[1]

    @pytest.mark.timeout(30)
    def test_children_of_one_node_of_several_and_of_none(self, two_chunks):
        cg, sv = two_chunks
        one, other = cg.get_parents(_ids(sv["a0"], sv["b"]))
        assert sorted(cg.get_children(one, stored=True).tolist()) == [
            sv["a0"],
            sv["a1"],
        ]
        listed = cg.get_children([one, other])
        assert set(listed) == {one, other} and listed[other].tolist() == [sv["b"]]
        together = cg.get_children([one, other], flatten=True)
        assert sorted(together.tolist()) == sorted(sv.values())
        nothing = cg.get_children([], flatten=True)
        assert isinstance(nothing, np.ndarray) and nothing.size == 0

    @pytest.mark.timeout(30)
    def test_a_leaf_of_each_node_whatever_its_layer(self, two_chunks):
        cg, sv = two_chunks
        level2, other = cg.get_parents(_ids(sv["a0"], sv["b"]))
        root = cg.get_root(sv["b"])
        leaves = cg.get_single_leaf_multiple(_ids(root, level2, other))
        assert leaves[0] in sv.values() and leaves[1] in (sv["a0"], sv["a1"])
        assert leaves[2] == sv["b"]

    @pytest.mark.timeout(30)
    def test_the_level_2_nodes_under_nodes_of_any_layer(self, two_chunks):
        """One given is returned with `include_level2` alone."""
        cg, sv = two_chunks
        level2, other = cg.get_parents(_ids(sv["a0"], sv["b"]))
        upper, root = cg.get_root(sv["b"], stop_layer=3), cg.get_root(sv["b"])
        for node in (upper, root):
            assert sorted(cg.get_l2children(_ids(node))) == sorted([level2, other])
        assert cg.get_l2children(_ids(level2)).size == 0
        nodes = _ids(other, upper)
        assert sorted(cg.get_l2children(nodes)) == sorted([level2, other])
        mixed = cg.get_l2children(nodes, include_level2=True)
        assert sorted(mixed) == sorted([other, level2, other])

    @pytest.mark.timeout(30)
    def test_all_parents_by_layer(self, two_chunks):
        cg, sv = two_chunks
        line = {at: cg.get_root(sv["a0"], stop_layer=at) for at in (2, 3, 4)}
        assert cg.get_all_parents_dict(sv["a0"]) == line
        several = cg.get_all_parents_dict_multiple(_ids(sv["a0"], sv["a1"]))
        assert several == {sv["a0"]: line, sv["a1"]: line}


class TestReadsOfNodesNotThere:
    """What the readers of parents and of a chunk answer for a node with no such row."""

    @pytest.fixture
    def graph(self, gen_graph):
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a": SV(), "b": SV(seg=1), "c": SV(x=1)},
            edges=[("a", "b", 0.5)],
        )
        return cg, sv, np.uint64(sv["b"] + 40)

    @pytest.mark.timeout(30)
    def test_a_missing_node_s_parents_are_0_or_a_key_error(self, graph):
        cg, sv, missing = graph
        asked, parent = np.array([sv["a"], missing]), cg.get_parent(sv["a"])
        assert cg.get_parents(asked, fail_to_zero=True).tolist() == [parent, 0]
        with pytest.raises(KeyError) as refused:
            cg.get_parents(asked)
        assert refused.value.__cause__.args == (missing,)
        held, none = cg.get_parents(asked, current=False, fail_to_zero=True)
        assert [one for one, _ in held] == [parent] and none[0][0] == 0
        with pytest.raises(KeyError):
            cg.get_parents(asked, current=False)
        assert cg.get_parent(missing) is None
        assert cg.get_parent(missing, latest=False) is None

    @pytest.mark.timeout(30)
    def test_a_layer_1_chunk_s_rows_are_its_supervoxels(self, graph):
        """No counter says how many supervoxels a chunk has."""
        cg, sv, _ = graph
        chunk = cg.get_chunk_id(sv["a"])
        assert set(cg.range_read_chunk(chunk)) == {sv["a"], sv["b"]}


class TestCrossEdges:
    @pytest.mark.timeout(30)
    def test_a_level_2_node_s_cross_edges(self, two_chunks):
        """Those ingest stored, by supervoxel and by node, at the layer they leave."""
        cg, sv = two_chunks
        one, other = level2 = cg.get_parents(_ids(sv["a0"], sv["b"]))
        atomic = cg.get_atomic_cross_edges(level2)
        assert {node: list(held) for node, held in atomic.items()} == {
            one: [2],
            other: [2],
        }
        assert atomic[one][2].tolist() == [[sv["a0"], sv["b"]]]
        assert atomic[other][2].tolist() == [[sv["b"], sv["a0"]]]
        lifted = cg.get_cross_chunk_edges(level2, stored=True)
        assert lifted[one][2].tolist() == [[one, other]]
        assert lifted[other][2].tolist() == [[other, one]]
        assert cg.get_cross_chunk_edges([], stored=True) == {}

    @pytest.mark.timeout(30)
    def test_a_node_with_none(self, gen_graph):
        cg, sv = build_graph(gen_graph, n_layers=4, supervoxels={"a0": SV()})
        parent = cg.get_parent(sv["a0"])
        assert cg.get_atomic_cross_edges([parent]) == {parent: {}}


class TestRoots:
    @pytest.mark.timeout(30)
    def test_roots_up_to_a_layer(self, two_chunks):
        cg, sv = two_chunks
        svs, root = _ids(*sv.values()), cg.get_root(sv["a0"])
        assert cg.get_roots(svs).tolist() == [root] * 3 and cg.is_root(root)
        assert cg.get_roots(_ids(root), stop_layer=4).tolist() == [root]
        assert cg.get_roots(_ids(0), fail_to_zero=True).tolist() == [0]
        for ceil in (True, False):
            at_3 = cg.get_roots(svs, stop_layer=3, ceil=ceil)
            assert len(set(at_3.tolist())) == 1 and cg.get_chunk_layer(at_3[0]) == 3
            assert cg.get_root(sv["b"], stop_layer=3, ceil=ceil) == at_3[0]

    @pytest.mark.timeout(60)
    def test_get_roots_with_a_stop_layer_for_each_node(self, gen_graph):
        """
        A stop layer for each node gives, in one call, what one call a stop layer
        gave, with `ceil` and without, over nodes of every layer, the empty id, and a
        level 2 node whose parent skips layer 3:

            x=1      x=2    x=3      x=4
            c━d ┅┅┅┅ a1 ━━━ a ┅┅┅┅┅┅ b
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=5,
            supervoxels={
                "c": SV(x=1),
                "d": SV(x=1, seg=1),
                "a1": SV(x=2),
                "a": SV(x=3),
                "b": SV(x=4),
            },
            edges=[
                ("c", "d", 0.5),
                ("d", "a1", 0.5),
                ("a1", "a", 0.5),
                ("a", "b", 0.5),
            ],
        )
        svs = np.array(list(sv.values()), dtype=np.uint64)
        level2 = cg.get_parents(svs)
        last = np.array([0, svs[0]], dtype=np.uint64)
        nodes = np.concatenate([svs, svs, level2, svs, level2, last])
        stops = np.repeat([2, 3, 3, 4, 5, 3, 5], [5, 5, 5, 5, 5, 1, 1])
        assert 4 in cg.get_chunk_layers(cg.get_parents(level2))
        for ceil in (True, False):
            one_call = cg.get_roots(nodes, stop_layer=stops, ceil=ceil)
            per_stop = np.zeros_like(one_call)
            for stop in np.unique(stops):
                at = stops == stop
                per_stop[at] = cg.get_roots(nodes[at], stop_layer=stop, ceil=ceil)
            assert one_call.tolist() == per_stop.tolist()
        assert cg.get_roots(nodes[:0], stop_layer=stops[:0]).size == 0

    @pytest.mark.timeout(30)
    def test_a_replaced_root_and_one_that_never_was_are_not_the_latest(self, merged):
        cg, _, old, root, _ = merged
        asked = _ids(*old, root, 99999999)
        assert cg.is_latest_roots(asked).tolist() == [False, False, True, False]
        assert cg.is_latest_roots(asked[-1:]).tolist() == [False]


class TestOperations:
    @pytest.mark.timeout(30)
    def test_the_operations_of_a_node_and_the_roots_they_proofread(self, merged):
        cg, _, old, root, operation_id = merged
        found = cg.get_operation_ids([root, *old])
        assert {node: [one for one, _ in made] for node, made in found.items()} == {
            node: [operation_id] for node in (root, *old)
        }
        replaced, new = cg.get_proofread_root_ids()
        assert sorted(replaced.tolist()) == sorted(old) and new.tolist() == [root]

    @pytest.mark.timeout(30)
    def test_a_graph_nobody_edited_has_none(self, two_chunks):
        cg, sv = two_chunks
        assert cg.get_operation_ids([cg.get_root(sv["a0"])]) == {}
        assert [part.size for part in cg.get_proofread_root_ids()] == [0, 0]

    @pytest.mark.timeout(30)
    def test_a_split_by_points_needs_as_many_sources_as_sinks(self, two_apart):
        cg, sv = two_apart
        with pytest.raises(PreconditionError, match="same number"):
            cg.remove_edges(
                "TestUser",
                source_ids=[sv["a0"], sv["a0"]],
                sink_ids=[sv["a1"]],
                mincut=False,
            )


class TestTimestamps:
    @pytest.mark.timeout(30)
    def test_a_node_s_time_is_that_of_its_children(self, two_chunks):
        """In both forms; a node with no row counts as of now, and of none there is none."""
        cg, sv = two_chunks
        root, missing = cg.get_root(sv["a0"]), np.uint64(99999999)
        child = attributes.Hierarchy.Child
        stored = cg.client.read_node(root, properties=child)[0].timestamp
        listed = cg.get_node_timestamps(_ids(root, missing), return_numpy=False)
        assert listed[0] == stored < listed[1] <= datetime.now(UTC)
        assert cg.get_node_timestamps(_ids(root)).tolist() == [
            stored.replace(tzinfo=None)
        ]
        assert cg.get_node_timestamps(_ids(missing), return_numpy=False) == []
        none = cg.get_node_timestamps(_ids(missing))
        assert isinstance(none, np.ndarray) and none.size == 0

    def test_earliest_timestamp_is_read_only_to_normalize(self, two_chunks):
        """get_node_timestamps asks for the earliest timestamp only when it normalizes."""
        cg, sv = two_chunks
        root = cg.get_root(sv["a0"])
        with patch.object(
            cg, "get_earliest_timestamp", wraps=cg.get_earliest_timestamp
        ) as earliest:
            plain = cg.get_node_timestamps([root], return_numpy=False)
            assert earliest.call_count == 0
            normalized = cg.get_node_timestamps(
                [root], return_numpy=False, normalize=True
            )
            assert earliest.call_count == 1
        assert normalized[0] >= plain[0]

    @pytest.mark.timeout(30)
    def test_no_edit_moves_the_earliest(self, two_chunks, monkeypatch):
        """Nor is the log looked at for it."""
        cg, sv = two_chunks
        ingested = datetime.fromisoformat(cg.meta.custom_data["earliest_ts"])
        ends = dict(source_ids=sv["a0"], sink_ids=sv["a1"], mincut=False)
        split = cg.remove_edges("TestUser", **ends)
        _, edited = cg.client.read_log_entry(split.operation_id)
        for read in ("read_nodes", "read_node"):
            monkeypatch.setattr(cg.client, read, lambda **_: pytest.fail("read"))
        assert cg.get_earliest_timestamp() == ingested < edited

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize("number", [0, 1, 256])
    def test_with_no_end_of_ingest_told_it_is_just_before_the_first_edit(
        self, two_chunks, number
    ):
        """Whichever row counted that one, and though the row's first was never logged. An
        edit asked before it that was made after it leaves that as it is, and so does
        another try at it, as one that finishes it after its process died."""
        cg, logs = two_chunks[0], attributes.OperationLogs
        del cg.meta.custom_data["earliest_ts"]
        assert cg.get_earliest_timestamp() == datetime.fromtimestamp(0, tz=UTC)
        first = datetime(2026, 6, 1, 12, tzinfo=UTC)

        def logged(one: np.uint64, seconds: int) -> None:
            time = first + timedelta(seconds=seconds)
            cells = {logs.OperationTimeStamp: time, logs.UserID: ""}
            key = serializers.serialize_uint64(one)
            cg.client.write([cg.client.mutate_row(key, cells)])

        waited, made, later = OPERATION_ROWS[number].ids(2, 4)
        logged(made, 0)
        for one in (waited, made, later, OPERATION_ROWS[9].ids(1, 1)[0]):
            logged(one, 8)
            before = cg.get_earliest_timestamp()
            assert before == first - timedelta(milliseconds=500)

    @pytest.mark.timeout(30)
    def test_it_is_the_one_ingest_stamped_above_every_root(self, two_chunks):
        cg, sv = two_chunks
        boundary = cg.get_earliest_timestamp()
        assert boundary == datetime.fromisoformat(cg.meta.custom_data["earliest_ts"])
        root = cg.get_root(sv["a0"])
        [root_ts] = cg.get_node_timestamps(np.array([root]), return_numpy=False)
        assert root_ts < boundary
        ts = datetime(2026, 6, 1, 12, 0, 30, tzinfo=UTC)
        cg.meta.custom_data["earliest_ts"] = ts.isoformat()
        assert cg.get_earliest_timestamp() == ts


class TestIdsAndChunks:
    """The graph object's forms of the functions of `chunks` and `utils.id_helpers`."""

    @pytest.mark.timeout(30)
    def test_ids_and_their_parts(self, two_chunks):
        cg, _ = two_chunks
        node = cg.get_node_id(np.uint64(5), layer=2, x=1, y=0, z=0)
        chunk = cg.get_chunk_id(layer=2, x=1, y=0, z=0)
        assert node == chunk + np.uint64(5) and cg.get_segment_id(node) == 5
        assert cg.get_chunk_id(node_id=node) == chunk
        assert cg.get_segment_id_limit(node) == cg.get_segment_id_limit(chunk) > 5
        assert cg.get_serialized_info() == {"graph_id": cg.graph_id}

    @pytest.mark.timeout(30)
    def test_layers_and_coordinates(self, two_chunks):
        cg, sv = two_chunks
        level2, other = cg.get_parents(_ids(sv["a0"], sv["b"]))
        nodes = _ids(sv["b"], other, level2, cg.get_root(sv["b"]))
        layers, coords = cg.get_chunk_layers_and_coordinates(nodes)
        at = [[1, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]]
        assert layers.tolist() == cg.get_chunk_layers(nodes).tolist() == [1, 2, 2, 4]
        assert coords.tolist() == at
        assert [cg.get_chunk_coordinates(node).tolist() for node in nodes] == at
        assert cg.get_chunk_coordinates_multiple(nodes[1:3]).tolist() == at[1:3]
        assert len(cg.get_chunk_coordinates_multiple(nodes[:0])) == 0
        with pytest.raises(AssertionError, match="must be same layer"):
            cg.get_chunk_coordinates_multiple(nodes[2:])

    @pytest.mark.timeout(30)
    def test_the_chunks_over_and_under_one(self, two_chunks):
        cg, sv = two_chunks
        line = [cg.get_chunk_id(layer=at, x=0, y=0, z=0) for at in (2, 3, 4)]
        assert cg.get_parent_chunk_id(sv["a0"]) == line[0]
        assert cg.get_parent_chunk_ids(sv["a0"]).tolist()[-3:] == line
        level2 = cg.get_parents(_ids(sv["a0"], sv["b"]))
        assert cg.get_parent_chunk_id_multiple(level2).tolist() == [line[1]] * 2
        assert line[1] in cg.get_children_chunk_ids(cg.get_root(sv["a0"]))


class TestSubgraph:
    @pytest.mark.timeout(30)
    def test_nodes_by_layer(self, two_chunks):
        cg, sv = two_chunks
        root, level2 = cg.get_root(sv["a0"]), cg.get_parents(_ids(sv["a0"], sv["b"]))
        found = cg.get_subgraph(root, nodes_only=True)
        assert list(found) == [2] and sorted(found[2]) == sorted(level2)
        found = cg.get_subgraph(root, nodes_only=True, return_layers=[2, 3])
        assert sorted(found[2]) == sorted(level2)
        assert found[3].tolist() == [cg.get_root(sv["a0"], stop_layer=3)]
