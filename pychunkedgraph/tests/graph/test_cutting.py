"""The cut between points of an object: the edges it removes, and what it refuses."""

import logging

import numpy as np
import pytest

from pychunkedgraph.graph.edges import Edges
from pychunkedgraph.graph.edits import cutting
from pychunkedgraph.graph.edits.cutting import (
    Cut,
    LocalMincutGraph,
    PreviewCut,
    SvSplitRequired,
    merge_cross_chunk_edges_graph_tool,
    run_multicut,
)
from pychunkedgraph.graph.exceptions import PostconditionError, PreconditionError
from pychunkedgraph.graph.exceptions import SupervoxelSplitRequiredError

_INF = float("inf")
#: Affinities by the two supervoxels each edge joins.
Affinities = dict[tuple[int, int], float]


def _line(*affinities: float) -> Affinities:
    """1 ── 2 ── 3 and on, an edge for each of `affinities`."""
    return {(at, at + 1): one for at, one in enumerate(affinities, 1)}


def _arrays(edges: Affinities) -> tuple[np.ndarray, np.ndarray]:
    return np.array(list(edges), np.uint64), np.array(list(edges.values()), np.float32)


def _graph(edges: Affinities, sources, sinks, **options) -> LocalMincutGraph:
    options = {"path_augment": False, "disallow_isolating_cut": False, **options}
    ends = (np.array(one, dtype=np.uint64) for one in (sources, sinks))
    return LocalMincutGraph(*_arrays(edges), *ends, **options)


def _cut(edges: Affinities, sources, sinks, **options) -> set[tuple[int, int]]:
    """The edges cut, each once, whichever way round."""
    found = _graph(edges, sources, sinks, **options).compute_mincut()
    return {tuple(sorted(pair)) for pair in found.tolist()}


#: Two ways from 2 to 4, one over a weak edge: the paths of 1 to 6 and of 5 to 8 meet.
_LOOP = {
    **_line(0.9, 0.9, 0.01, 0.9),
    **{(2, 6): 0.9, (6, 7): 0.9, (7, 8): 0.9, (8, 4): 0.9},
}


def _ladder(length: int, affinity: float) -> Affinities:
    """Two rows of `length`, 1 on and `length` + 1 on, joined rung by rung."""
    rows = [
        (at + side, at + side + 1) for side in (0, length) for at in range(1, length)
    ]
    rungs = [(at, at + length) for at in range(1, length + 1)]
    return dict.fromkeys([*rows, *rungs], affinity)


class TestCrossChunkEdges:
    """Those no cut can take, of infinite affinity: their two ends count as one."""

    @pytest.mark.parametrize(
        "edges, joined, left",
        [
            (_line(0.5, _INF, 0.3), {2: {2, 3}}, [(1, 2, 0.5), (2, 4, 0.3)]),
            (_line(0.5, 0.8, 0.3), {}, [(1, 2, 0.5), (2, 3, 0.8), (3, 4, 0.3)]),
            (_line(_INF, _INF), {1: {1, 2, 3}}, []),
            (
                {(1, 2): _INF, (3, 4): _INF, (1, 3): 0.7},
                {1: {1, 2}, 3: {3, 4}},
                [(1, 3, 0.7)],
            ),
            (
                {**_line(_INF, _INF, _INF), (1, 5): 0.7},
                {1: {1, 2, 3, 4}},
                [(1, 5, 0.7)],
            ),
            ({(1, 2): _INF, (2, 1): 0.5}, {1: {1, 2}}, [(1, 1, 0.5)]),
        ],
    )
    def test_each_group_is_its_lowest(self, edges, joined, left):
        mapped, affinities, _, every, groups = merge_cross_chunk_edges_graph_tool(
            *_arrays(edges)
        )
        assert {one: set(those.tolist()) for one, those in groups.items()} == joined
        found = [
            (*pair, round(float(a), 3)) for pair, a in zip(mapped.tolist(), affinities)
        ]
        assert found == left
        stands_for = {one: low for low, those in joined.items() for one in those}
        nodes = {one for pair in edges for one in pair}
        assert dict(every.tolist()) == {one: stands_for.get(one, one) for one in nodes}

    def test_a_cut_beside_them_names_the_edges_the_graph_has(self):
        """Of 2 and 3, which are one, each side of the cut keeps both."""
        assert _cut(_line(0.5, _INF, 0.4), [1], [4]) == {(3, 4)}

    def test_nothing_but_them_can_not_be_cut(self):
        with pytest.raises(PostconditionError, match="cross chunk edges"):
            _graph(_line(_INF, _INF), [1], [3])


class TestCut:
    @pytest.mark.parametrize("path_augment", [True, False])
    @pytest.mark.parametrize(
        "edges, sources, sinks, cut",
        [
            (_line(0.5), [1], [2], {(1, 2)}),
            (_line(0.9, 0.1, 0.9), [1], [4], {(2, 3)}),
            ({**_line(0.9, 0.01, 0.9), (3, 5): 0.9}, [1], [4], {(2, 3)}),
        ],
    )
    def test_it_takes_the_weakest_edges_between(
        self, path_augment, edges, sources, sinks, cut
    ):
        assert _cut(edges, sources, sinks, path_augment=path_augment) == cut

    @pytest.mark.parametrize(
        "edges, sources, sinks",
        [
            (_LOOP, [1, 6], [5, 8]),
            (dict.fromkeys(_LOOP, 0.9), [1, 6], [5, 8]),
            (_ladder(3, 0.3), [1, 4], [3, 6]),
            (_ladder(4, 0.5), [1, 5], [4, 8]),
        ],
        ids=["a weak edge", "none weaker", "three rungs", "four rungs"],
    )
    def test_paths_of_the_two_sides_that_meet_are_told_apart(
        self, edges, sources, sinks
    ):
        """No path is left between the sides, and each is one with itself."""
        cut = _cut(edges, sources, sinks, path_augment=True)
        left = {pair for pair in map(tuple, map(sorted, edges)) if pair not in cut}
        side, grown = set(), {sources[0]}
        while grown != side:
            side = grown
            grown = side | {one for pair in left if side & set(pair) for one in pair}
        assert set(sources) <= side and side.isdisjoint(sinks)
        if edges is _LOOP:
            assert (3, 4) in cut

    @pytest.mark.parametrize("logger", [None, logging.getLogger("cutting")])
    def test_ends_nothing_joins_are_refused(self, logger, caplog):
        caplog.set_level(logging.DEBUG)
        graph = _graph({(1, 2): 0.5, (3, 4): 0.5}, [1], [4], logger=logger)
        with pytest.raises(PreconditionError, match="not connected"):
            graph.compute_mincut()
        assert bool(caplog.records) is (logger is not None)

    def test_with_a_logger_it_says_what_each_step_took(self, caplog):
        caplog.set_level(logging.DEBUG)
        assert _cut(_line(0.9, 0.1), [1], [3], logger=logging.getLogger("cutting"))
        said = " ".join(record.getMessage() for record in caplog.records)
        for step in ("Graph creation", "Mincut comp", "Verifying local graph"):
            assert step in said

    def test_the_check_of_a_partition_passes_one_that_parts_the_ends(self, monkeypatch):
        monkeypatch.setattr(cutting, "DEBUG_MODE", True)
        assert _cut(_line(0.9, 0.1), [1], [3]) == {(2, 3)}

    def test_ends_one_supervoxel_joins_need_it_split(self):
        """Which only a graph whose supervoxels can be split does."""
        asked = _line(0.5, _INF, 0.5), [2], [3]
        with pytest.raises(PreconditionError, match="cross-chunk edge representative"):
            _graph(*asked)
        with pytest.raises(SupervoxelSplitRequiredError):
            _graph(*asked, sv_split_supported=True)


class TestIsolatingCut:
    """One that cuts off nothing but the points, which more edges join to the rest."""

    _ASKED = dict(edges=_line(0.01, 0.9, 0.9), sources=[1], sinks=[4])

    def test_it_is_refused_unless_allowed(self):
        with pytest.raises(PreconditionError, match="cut off only the labeled"):
            _cut(**self._ASKED, disallow_isolating_cut=True)
        assert _cut(**self._ASKED) == {(1, 2)}

    def test_a_preview_says_so(self):
        options = dict(split_preview=True, disallow_isolating_cut=True)
        _, illegal = _graph(**self._ASKED, **options).compute_mincut()
        assert illegal is True

    def test_points_with_no_other_edge_can_be_cut_off(self):
        """All each of them joins is a point too."""
        graph = _graph(dict.fromkeys([(1, 2), (2, 3), (1, 3)], 0.9), [1, 2], [3])
        assert graph.partition_edges_within_label(graph.source_graph_ids) is True
        graph = _graph(_line(0.9, 0.9, 0.9), [1], [4])
        assert graph.partition_edges_within_label(graph.source_graph_ids) is False


class TestRunMulticut:
    @staticmethod
    def _run(edges: Affinities, source: int, sink: int, **options):
        pairs, affinities = _arrays(edges)
        ends = ([np.uint64(one)] for one in (source, sink))
        options = {"disallow_isolating_cut": False, **options}
        return run_multicut(Edges(*pairs.T, affinities=affinities), *ends, **options)

    @pytest.mark.parametrize("path_augment", [True, False])
    def test_a_cut_is_the_edges_to_remove(self, path_augment):
        made = self._run(_line(0.9, 0.05, 0.9), 1, 4, path_augment=path_augment)
        assert isinstance(made, Cut)
        assert set(map(tuple, made.atomic_edges.tolist())) == {(2, 3)}

    @pytest.mark.parametrize("path_augment", [True, False])
    @pytest.mark.parametrize(
        "edges, sink, parts",
        [
            (_line(0.9, 0.05, 0.9), 4, [{1, 2}, {3, 4}]),
            (_line(0.9, 0.9, 0.01, 0.9, 0.9), 6, [{1, 2, 3}, {4, 5, 6}]),
            (_line(0.5, _INF, 0.01), 4, [{1, 2, 3}, {4}]),
            (
                {
                    **dict.fromkeys([(1, 2), (1, 3), (2, 3)], 0.9),
                    **dict.fromkeys([(4, 5), (4, 6), (5, 6)], 0.9),
                    (3, 4): 0.01,
                },
                6,
                [{1, 2, 3}, {4, 5, 6}],
            ),
        ],
    )
    def test_a_preview_is_the_parts_the_sources_first(
        self, path_augment, edges, sink, parts
    ):
        """Every supervoxel in one, those one edge no cut takes joins together."""
        options = dict(split_preview=True, path_augment=path_augment)
        made = self._run(edges, 1, sink, **options)
        assert isinstance(made, PreviewCut) and made.illegal_split is False
        assert [set(part.tolist()) for part in made.supervoxel_ccs] == parts

    def test_a_split_supervoxel_is_asked_for(self):
        """With which supervoxels are one."""
        asked = _line(0.5, _INF, 0.5), 2, 3
        made = self._run(*asked, sv_split_supported=True)
        assert isinstance(made, SvSplitRequired)
        assert made.sv_remapping == {1: 1, 2: 2, 3: 2, 4: 4}
