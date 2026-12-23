"""Tests for pychunkedgraph.ingest.create.cross_edges"""

import itertools
import multiprocessing as mp
from math import inf

import numpy as np
import pytest

from pychunkedgraph.ingest.create import cross_edges, parent_layer
from pychunkedgraph.ingest.create.cross_edges import (
    _find_min_layer,
    get_children_chunk_cross_edges,
    get_chunk_nodes_cross_edge_layer,
    _get_chunk_nodes_cross_edge_layer_helper,
)
from pychunkedgraph.graph import basetypes
from pychunkedgraph.graph.chunks.atomic import get_bounding_atomic_chunks

from ..helpers import SV, label, create_chunk, fake_timestamp
from ...ingest.create.parent_layer import add_parent_chunk


def _pair(node_ids, layers):
    """One task's answer: its node ids and their layers, aligned by position."""
    return (
        np.array(node_ids, dtype=basetypes.NODE_ID),
        np.array(layers, dtype=np.uint8),
    )


class TestFindMinLayer:
    """Pure unit tests for _find_min_layer helper."""

    def test_single_batch(self):
        """One pair of node ids and layers gives each node its layer."""
        node_layer_d = _find_min_layer([_pair([10, 20, 30], [3, 5, 4])])

        assert node_layer_d == {10: 3, 20: 5, 30: 4}

    def test_multiple_batches_min_wins(self):
        """Two pairs with the same node_id but different layers; smallest layer wins."""
        node_layer_d = _find_min_layer(
            [_pair([10, 20], [5, 7]), _pair([20, 30], [3, 4])]
        )

        # node 20 appears in both pairs with layers 7 and 3; min is 3
        assert node_layer_d == {10: 5, 20: 3, 30: 4}

    def test_empty_batches(self):
        """Empty arrays produce an empty dict."""
        assert _find_min_layer([_pair([], [])]) == {}

    def test_no_batches(self):
        """No pair at all produces an empty dict."""
        assert _find_min_layer([]) == {}

    def test_pairs_in_any_order(self):
        """A node keeps its own layer whatever order the tasks' pairs arrive in."""
        pairs = [_pair([1, 2], [5, 6]), _pair([3, 4], [7, 8]), _pair([2, 5], [4, 9])]
        for order in itertools.permutations(pairs):
            assert _find_min_layer(list(order)) == {1: 5, 2: 4, 3: 7, 4: 8, 5: 9}

    def test_numpy_id_finds_its_layer(self):
        """The builder looks a node up by its numpy id, and the plain int key answers."""
        node_layer_d = _find_min_layer([_pair([10], [3])])

        assert node_layer_d.get(np.uint64(10), 9) == 3
        assert all(type(key) is int for key in node_layer_d)


class TestGetChildrenChunkCrossEdges:
    """Integration tests for get_children_chunk_cross_edges using gen_graph."""

    def test_no_cross_edges(self, gen_graph):
        graph = gen_graph(n_layers=4)
        fake_ts = fake_timestamp()

        create_chunk(
            graph,
            vertices=[label(graph, SV())],
            edges=[],
            timestamp=fake_ts,
        )

        result = get_children_chunk_cross_edges(graph, 3, [0, 0, 0], n_processes=1)
        # Should return empty or no cross edges
        assert len(result) == 0 or result.size == 0

    def test_with_cross_edges(self, gen_graph):
        graph = gen_graph(n_layers=4)
        fake_ts = fake_timestamp()

        create_chunk(
            graph,
            vertices=[label(graph, SV())],
            edges=[
                (label(graph, SV()), label(graph, SV(x=1)), inf),
            ],
            timestamp=fake_ts,
        )
        create_chunk(
            graph,
            vertices=[label(graph, SV(x=1))],
            edges=[
                (label(graph, SV(x=1)), label(graph, SV()), inf),
            ],
            timestamp=fake_ts,
        )

        result = get_children_chunk_cross_edges(graph, 3, [0, 0, 0], n_processes=1)
        assert len(result) > 0

    @pytest.mark.timeout(30)
    def test_no_atomic_chunks_returns_empty(self, gen_graph):
        """When the chunk coordinate is out of bounds, get_touching_atomic_chunks
        returns empty and the function returns early with an empty list."""
        cg = gen_graph(n_layers=3, atomic_chunk_bounds=np.array([1, 1, 1]))
        fake_ts = fake_timestamp()

        create_chunk(
            cg,
            vertices=[label(cg, SV())],
            edges=[],
            timestamp=fake_ts,
        )
        add_parent_chunk(cg, 3, [0, 0, 0], n_processes=1)

        # chunk_coord [1,0,0] is out of bounds for atomic_chunk_bounds=[1,1,1]
        # so get_touching_atomic_chunks returns empty, triggering early return
        result = get_children_chunk_cross_edges(
            cg, layer=3, chunk_coord=[1, 0, 0], n_processes=1
        )
        assert len(result) == 0

    @pytest.mark.timeout(30)
    def test_basic_cross_edges(self, gen_graph):
        """A 4-layer graph with cross-chunk connected SVs returns cross edges
        when called with n_processes=1."""
        cg = gen_graph(n_layers=4)
        fake_ts = fake_timestamp()

        # Chunk A (0,0,0): sv 0 connected cross-chunk to chunk B
        create_chunk(
            cg,
            vertices=[label(cg, SV())],
            edges=[
                (label(cg, SV()), label(cg, SV(x=1)), inf),
            ],
            timestamp=fake_ts,
        )

        # Chunk B (1,0,0): sv 0 connected cross-chunk to chunk A
        create_chunk(
            cg,
            vertices=[label(cg, SV(x=1))],
            edges=[
                (label(cg, SV(x=1)), label(cg, SV()), inf),
            ],
            timestamp=fake_ts,
        )

        # Build parent layer so L3 nodes exist
        add_parent_chunk(cg, 3, [0, 0, 0], n_processes=1)

        # Layer 3, chunk [0,0,0] should have cross edges connecting children chunks
        result = get_children_chunk_cross_edges(
            cg, layer=3, chunk_coord=[0, 0, 0], n_processes=1
        )
        result = np.array(result)
        assert result.size > 0
        assert result.ndim == 2
        assert result.shape[1] == 2


class TestGetChildrenChunkCrossEdgesAdditional:
    """Additional tests for get_children_chunk_cross_edges (serial path)."""

    @pytest.mark.timeout(30)
    def test_multiple_cross_edges(self, gen_graph):
        """Multiple SVs with cross-chunk edges should all be found."""
        cg = gen_graph(n_layers=4)
        fake_ts = fake_timestamp()

        # Chunk A: two SVs, each cross-chunk connected
        create_chunk(
            cg,
            vertices=[label(cg, SV()), label(cg, SV(seg=1))],
            edges=[
                (label(cg, SV()), label(cg, SV(seg=1)), 0.5),
                (label(cg, SV()), label(cg, SV(x=1)), inf),
                (label(cg, SV(seg=1)), label(cg, SV(x=1, seg=1)), inf),
            ],
            timestamp=fake_ts,
        )
        create_chunk(
            cg,
            vertices=[label(cg, SV(x=1)), label(cg, SV(x=1, seg=1))],
            edges=[
                (label(cg, SV(x=1)), label(cg, SV()), inf),
                (label(cg, SV(x=1, seg=1)), label(cg, SV(seg=1)), inf),
            ],
            timestamp=fake_ts,
        )
        add_parent_chunk(cg, 3, [0, 0, 0], n_processes=1)

        result = get_children_chunk_cross_edges(
            cg, layer=3, chunk_coord=[0, 0, 0], n_processes=1
        )
        result = np.array(result)
        assert result.size > 0
        assert result.ndim == 2

    @pytest.mark.timeout(30)
    def test_cross_edges_layer4(self, gen_graph):
        """Cross edges that span L3 chunk boundaries should appear at layer 4.
        The SVs must be on the touching face between L3 children:
        L4 [0,0,0] has L3 children [0,0,0] (x=0,1) and [1,0,0] (x=2,3).
        Touching face is at L2 x=1 and x=2."""
        cg = gen_graph(n_layers=5)
        fake_ts = fake_timestamp()

        # SV at L1 [1,0,0] - on the right boundary of L3 [0,0,0]
        create_chunk(
            cg,
            vertices=[label(cg, SV(x=1))],
            edges=[
                (label(cg, SV(x=1)), label(cg, SV(x=2)), inf),
            ],
            timestamp=fake_ts,
        )
        # SV at L1 [2,0,0] - on the left boundary of L3 [1,0,0]
        create_chunk(
            cg,
            vertices=[label(cg, SV(x=2))],
            edges=[
                (label(cg, SV(x=2)), label(cg, SV(x=1)), inf),
            ],
            timestamp=fake_ts,
        )
        add_parent_chunk(cg, 3, [0, 0, 0], n_processes=1)
        add_parent_chunk(cg, 3, [1, 0, 0], n_processes=1)

        # At layer 4, chunk [0,0,0] should find cross edges at the L3 boundary
        result = get_children_chunk_cross_edges(
            cg, layer=4, chunk_coord=[0, 0, 0], n_processes=1
        )
        result = np.array(result)
        assert result.size > 0
        assert result.ndim == 2


class TestGetChunkNodesCrossEdgeLayer:
    """Tests for get_chunk_nodes_cross_edge_layer (lines 112-147)."""

    @pytest.mark.timeout(60)
    def test_no_threads_with_cross_edges(self, gen_graph):
        """n_processes=1 should return dict mapping node_id to layer.
        Cross edge between [0,0,0] and [2,0,0] has layer 3.
        get_bounding_atomic_chunks(meta, 3, [0,0,0]) returns L2 boundary
        chunks of L3 [0,0,0], which includes L2 at x=0 with AtomicCrossChunkEdge[3].
        """
        cg = gen_graph(n_layers=4)
        fake_ts = fake_timestamp()

        # SV at L1 [0,0,0] with cross edge to [2,0,0] (layer-3 cross edge)
        create_chunk(
            cg,
            vertices=[label(cg, SV())],
            edges=[
                (label(cg, SV()), label(cg, SV(x=2)), inf),
            ],
            timestamp=fake_ts,
        )
        # SV at L1 [2,0,0]
        create_chunk(
            cg,
            vertices=[label(cg, SV(x=2))],
            edges=[
                (label(cg, SV(x=2)), label(cg, SV()), inf),
            ],
            timestamp=fake_ts,
        )
        add_parent_chunk(cg, 3, [0, 0, 0], n_processes=1)
        add_parent_chunk(cg, 3, [1, 0, 0], n_processes=1)

        result = get_chunk_nodes_cross_edge_layer(
            cg, layer=3, chunk_coord=[0, 0, 0], n_processes=1
        )
        assert isinstance(result, dict)
        assert len(result) > 0
        for node_id, layer in result.items():
            assert layer >= 3

    @pytest.mark.timeout(60)
    def test_no_threads_empty_chunk(self, gen_graph):
        """n_processes=1 with out-of-bounds chunk should return empty dict."""
        cg = gen_graph(n_layers=3, atomic_chunk_bounds=np.array([1, 1, 1]))
        fake_ts = fake_timestamp()

        create_chunk(
            cg,
            vertices=[label(cg, SV())],
            edges=[],
            timestamp=fake_ts,
        )
        add_parent_chunk(cg, 3, [0, 0, 0], n_processes=1)

        # Out of bounds chunk coord
        result = get_chunk_nodes_cross_edge_layer(
            cg, layer=3, chunk_coord=[1, 0, 0], n_processes=1
        )
        assert isinstance(result, dict)
        assert len(result) == 0

    @pytest.mark.timeout(60)
    def test_no_cross_edges_returns_empty(self, gen_graph):
        """When chunks have no cross edges at the relevant layers, result is empty."""
        cg = gen_graph(n_layers=4)
        fake_ts = fake_timestamp()

        create_chunk(
            cg,
            vertices=[label(cg, SV())],
            edges=[],
            timestamp=fake_ts,
        )
        add_parent_chunk(cg, 3, [0, 0, 0], n_processes=1)

        result = get_chunk_nodes_cross_edge_layer(
            cg, layer=3, chunk_coord=[0, 0, 0], n_processes=1
        )
        assert isinstance(result, dict)
        assert len(result) == 0


class TestFindMinLayerExtended:
    """Additional tests for _find_min_layer with edge cases."""

    def test_single_node_multiple_batches(self):
        """Same node_id across multiple pairs; lowest layer wins."""
        pairs = [_pair([100], [8]), _pair([100], [3]), _pair([100], [5])]

        assert _find_min_layer(pairs) == {100: 3}

    def test_no_overlap(self):
        """All unique node_ids across pairs should just pass through."""
        pairs = [_pair([1, 2], [5, 6]), _pair([3, 4], [7, 8])]

        assert _find_min_layer(pairs) == {1: 5, 2: 6, 3: 7, 4: 8}


class _InlinePool:
    """Stands in for `mp.Pool`: runs each task in the calling process."""

    def __init__(self, processes=None):
        self.processes = processes

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def map(self, func, tasks):
        return [func(task) for task in tasks]


class _InlineManager:
    """Stands in for `mp.Manager`: its lists belong to the calling process."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def list(self):
        return []


@pytest.fixture
def in_line(monkeypatch):
    """Runs the several-process paths in this process, on the graph a test hands over."""

    def use(cg):
        monkeypatch.setattr(mp, "Pool", _InlinePool)
        monkeypatch.setattr(mp, "Manager", _InlineManager)
        monkeypatch.setattr(cross_edges, "ChunkedGraph", lambda **info: cg)
        monkeypatch.setattr(parent_layer, "ChunkedGraph", lambda **info: cg)

    return use


def _two_lone_nodes(gen_graph):
    """
    A 5-layer graph whose layer-3 chunk [0,0,0] holds two lone level-2 nodes.
    `SV()` has a cross edge at layer 3 and `SV(x=1)` one at layer 4.
    """
    cg = gen_graph(n_layers=5)
    fake_ts = fake_timestamp()
    for near, far in ((SV(), SV(x=2)), (SV(x=1), SV(x=4))):
        for one, other in ((near, far), (far, near)):
            create_chunk(
                cg,
                vertices=[label(cg, one)],
                edges=[(label(cg, one), label(cg, other), inf)],
                timestamp=fake_ts,
            )
    return cg


def _lone_nodes(cg):
    """The level-2 parents of the two supervoxels `_two_lone_nodes` connects outward."""
    supervoxels = [label(cg, SV()), label(cg, SV(x=1))]
    return cg.get_parents(np.array(supervoxels, dtype=basetypes.NODE_ID))


class TestSeveralProcesses:
    """The several-process path answers as the single-process one does."""

    @pytest.mark.timeout(60)
    def test_layers_equal_single_process(self, gen_graph, in_line):
        """Every task's pair lands whole: two processes give the one-process layers."""
        cg = _two_lone_nodes(gen_graph)
        near, far = _lone_nodes(cg)

        one = get_chunk_nodes_cross_edge_layer(
            cg, layer=3, chunk_coord=[0, 0, 0], n_processes=1
        )
        in_line(cg)
        two = get_chunk_nodes_cross_edge_layer(
            cg, layer=3, chunk_coord=[0, 0, 0], n_processes=2
        )

        assert two == one == {near: 3, far: 4}
        for answer in (one, two):
            assert all(type(key) is int for key in answer)

    @pytest.mark.timeout(60)
    def test_helper_returns_one_aligned_pair(self, gen_graph, in_line):
        """A task returns its node ids and layers as one pair, aligned by position."""
        cg = _two_lone_nodes(gen_graph)
        near, far = _lone_nodes(cg)
        in_line(cg)

        atomic_chunks = get_bounding_atomic_chunks(cg.meta, 3, [0, 0, 0])
        node_ids, layers = _get_chunk_nodes_cross_edge_layer_helper(
            (cg.get_serialized_info(), atomic_chunks, 3)
        )

        assert dict(zip(node_ids, layers)) == {near: 3, far: 4}

    @pytest.mark.timeout(60)
    def test_lone_parents_sit_at_their_own_layer(self, gen_graph, in_line):
        """A build on two processes gives each lone node the parent one process does."""
        cg = _two_lone_nodes(gen_graph)
        lone = _lone_nodes(cg)

        add_parent_chunk(cg, 3, [0, 0, 0], n_processes=1)
        first = cg.get_parents(lone)
        in_line(cg)
        add_parent_chunk(cg, 3, [0, 0, 0], n_processes=2)
        second = cg.get_parents(lone)

        assert not np.any(first == second)
        for parents in (first, second):
            assert cg.get_chunk_layers(parents).tolist() == [3, 4]
            assert [len(cg.get_children(parent)) for parent in parents] == [1, 1]

    @pytest.mark.timeout(60)
    def test_task_failure_reaches_the_caller(self, gen_graph, in_line, monkeypatch):
        """A task that cannot open the graph fails the whole call, citing the step."""
        cg = _two_lone_nodes(gen_graph)
        in_line(cg)

        def refuse(**info):
            raise ValueError("no such graph")

        monkeypatch.setattr(cross_edges, "ChunkedGraph", refuse)
        with pytest.raises(RuntimeError, match="cross_edge_layer failed at layer 3"):
            get_chunk_nodes_cross_edge_layer(
                cg, layer=3, chunk_coord=[0, 0, 0], n_processes=2
            )
