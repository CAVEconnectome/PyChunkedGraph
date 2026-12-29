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

from ..helpers import SV, build_graph, label, create_chunk, fake_timestamp
from ...ingest.create.parent_layer import add_parent_chunk


def _pair(node_ids, layers):
    """One task's answer: its node ids and their layers, aligned by position."""
    return (
        np.array(node_ids, dtype=basetypes.NODE_ID),
        np.array(layers, dtype=np.uint8),
    )


class TestFindMinLayer:
    @pytest.mark.parametrize(
        "tasks, lowest",
        [
            ([([10, 20, 30], [3, 5, 4])], {10: 3, 20: 5, 30: 4}),
            ([([10, 20], [5, 7]), ([20, 30], [3, 4])], {10: 5, 20: 3, 30: 4}),
            (
                [([1, 2], [5, 6]), ([3], [7]), ([2, 5], [4, 9])],
                {1: 5, 2: 4, 3: 7, 5: 9},
            ),
            ([([100], [8]), ([100], [3]), ([100], [5])], {100: 3}),
            ([([], [])], {}),
            ([], {}),
        ],
    )
    def test_a_node_gets_the_lowest_layer_any_task_has_for_it(self, tasks, lowest):
        """Whatever order the tasks' answers arrive in."""
        for order in itertools.permutations(tasks):
            assert _find_min_layer([_pair(*one) for one in order]) == lowest

    def test_numpy_id_finds_its_layer(self):
        """The builder looks a node up by its numpy id, and the plain int key answers."""
        node_layer_d = _find_min_layer([_pair([10], [3])])

        assert node_layer_d.get(np.uint64(10), 9) == 3
        assert all(type(key) is int for key in node_layer_d)


@pytest.mark.timeout(60)
@pytest.mark.parametrize(
    "layer, places, edges, joined",
    [
        (3, {"a": SV()}, [], []),
        (3, {"a": SV(), "b": SV(x=1)}, [("a", "b", inf)], ["ab"]),
        (
            3,
            {"a": SV(), "A": SV(seg=1), "b": SV(x=1), "c": SV(x=1, seg=1)},
            [("a", "A", 0.5), ("a", "b", inf), ("A", "c", inf)],
            ["ab", "ac"],
        ),
        (4, {"a": SV(x=1), "b": SV(x=2)}, [("a", "b", inf)], ["ab"]),
    ],
)
def test_the_nodes_right_below_a_chunk_are_joined_by_every_edge_between_its_children(
    gen_graph, layer, places, edges, joined
):
    """Whichever of its ends is first: a face is read from one of its sides."""
    cg, sv = build_graph(gen_graph, n_layers=5, supervoxels=places, edges=edges)
    found = get_children_chunk_cross_edges(cg, layer, [0, 0, 0])
    over = {name: cg.get_root(one, stop_layer=layer - 1) for name, one in sv.items()}
    pairs = {frozenset([over[one], over[other]]) for one, other in joined}
    assert set(map(frozenset, found)) == pairs


@pytest.mark.timeout(60)
@pytest.mark.parametrize("coord", [[0, 0, 0], [1, 0, 0]])
def test_a_chunk_of_no_cross_edge_or_outside_the_volume_has_no_node_with_one(
    gen_graph, coord
):
    cg, _ = build_graph(gen_graph, n_layers=4, supervoxels={"a": SV()})
    assert get_chunk_nodes_cross_edge_layer(cg, 3, coord) == {}
    assert len(get_children_chunk_cross_edges(cg, 3, coord)) == 0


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
    @pytest.mark.parametrize("n_processes", [1, 3])
    def test_a_job_asks_each_counter_once(
        self, gen_graph, in_line, monkeypatch, n_processes
    ):
        """For all its nodes, whatever tasks it splits into: here three of one node, two of
        them in its own chunk's parent, and one in its own."""
        cg = _two_lone_nodes(gen_graph)
        for x in (0, 1):
            alone = label(cg, SV(x=x, seg=5))
            create_chunk(cg, vertices=[alone], edges=[], timestamp=fake_timestamp())
        asked, create = [], type(cg.id_client).create_node_ids

        def counted(client, chunk_id, size, root_chunk=False):
            asked.append((cg.get_chunk_layer(chunk_id), size, root_chunk))
            return create(client, chunk_id, size, root_chunk=root_chunk)

        monkeypatch.setattr(type(cg.id_client), "create_node_ids", counted)
        in_line(cg)
        add_parent_chunk(cg, 3, [0, 0, 0], n_processes=n_processes)
        assert sorted(asked) == [(3, 1, False), (4, 1, False), (5, 2, True)]
        svs = [SV(), SV(x=1), SV(seg=5), SV(x=1, seg=5)]
        svs = np.array([label(cg, one) for one in svs], dtype=basetypes.NODE_ID)
        parents = cg.get_parents(cg.get_parents(svs))
        assert cg.get_chunk_layers(parents).tolist() == [3, 4, 5, 5]
        assert np.unique(parents).size == 4

    @pytest.mark.timeout(60)
    @pytest.mark.parametrize("n_processes", [1, 3])
    def test_the_nodes_of_a_job_that_died_are_passed_over(
        self, gen_graph, in_line, monkeypatch, n_processes
    ):
        """Once it is run again: what the layer above reads of its chunk is the last run's
        alone."""
        cg = _two_lone_nodes(gen_graph)
        lone, write = _lone_nodes(cg), cg.client.write

        def dies(rows, **named):
            write(rows, **named)
            raise RuntimeError("the process is gone")

        in_line(cg)
        with monkeypatch.context() as patch:
            patch.setattr(cg.client, "write", dies)
            with pytest.raises(RuntimeError, match="the process is gone"):
                add_parent_chunk(cg, 3, [0, 0, 0], n_processes=n_processes)
        died = cg.get_parents(lone, fail_to_zero=True)
        assert died.any()
        add_parent_chunk(cg, 3, [0, 0, 0], n_processes=n_processes)
        again = cg.get_parents(lone)
        assert not np.isin(again, died).any()
        read = parent_layer._read_chunk([], cg, 3, [0, 0, 0])
        assert read.tolist() == [
            node for node in again if cg.get_chunk_layer(node) == 3
        ]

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
