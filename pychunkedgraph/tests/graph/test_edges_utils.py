"""Tests for pychunkedgraph.graph.edges.utils"""

from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from pychunkedgraph.graph import attributes
from pychunkedgraph.graph.edges import Edges, EDGE_TYPES
from pychunkedgraph.graph.edges import utils as edge_utils
from pychunkedgraph.graph.edges.utils import (
    active_pairs,
    both_ways,
    concatenate_chunk_edges,
    concatenate_edges,
    concatenate_cross_edge_dicts,
    cx_columns,
    cx_rows,
    filter_inactive_cross_edges,
    get_edges_status,
    in2d,
    in2d_either_way,
    listed_by,
    listing_index,
    merge_cross_edge_dicts,
    starting_in,
    get_cross_chunk_edges_layer,
    unmatched_sources,
)
from pychunkedgraph.graph import basetypes, cache, get_valid_timestamp
from pychunkedgraph.graph.exceptions import ListedTwice
from pychunkedgraph.graph.edits.repair import proof, rebuild
from pychunkedgraph.graph.edits.sv_split.edges import add_new_edges
from pychunkedgraph.graph.edits.sv_split.edits import _fetch_subgraph_for_edges
from pychunkedgraph.graph.edits.sv_split.edits import copy_parents_and_add_lineage
from pychunkedgraph.io import edges as io_edges
from pychunkedgraph.profiler import get_profiler

from ..helpers import SV, build_graph, label, last_operation, write_cell


class TestStartingIn:
    """Against numpy's membership test of the whole column."""

    @pytest.mark.parametrize("seed", range(6))
    def test_the_edges_kept_are_those_whose_first_end_is_asked(self, seed):
        """First ends in one chunk or many, and what is asked in it, around it or none."""
        rng = np.random.default_rng(seed)
        chunks = rng.integers(1, 2**20, size=1 if seed % 2 else 5) << 40
        ids = rng.choice(chunks, 300) + rng.integers(1, 200, size=300)
        ids = ids.astype(basetypes.NODE_ID)
        weights = rng.random(300, dtype=np.float32)
        edges = Edges(ids, ids[::-1], affinities=weights, areas=np.arange(300))
        away = rng.integers(1, 2**60, size=40).astype(basetypes.NODE_ID)
        for of in (ids[:50], np.concatenate([ids[:9], away]), away, ids, ids[:0]):
            of = np.unique(of)
            kept, mask = starting_in(edges, of), np.isin(ids, of)
            assert kept.node_ids1.tolist() == ids[mask].tolist()
            assert kept.node_ids2.tolist() == ids[::-1][mask].tolist()
            assert kept.affinities.tolist() == weights[mask].tolist()
            assert kept.areas.tolist() == np.arange(300)[mask].tolist()
        assert len(starting_in(Edges([], []), ids)) == 0


class TestConcatenateChunkEdges:
    def test_basic(self):
        d1 = {
            EDGE_TYPES.in_chunk: Edges([1, 2], [3, 4]),
            EDGE_TYPES.between_chunk: Edges([5], [6]),
            EDGE_TYPES.cross_chunk: Edges([], []),
        }
        d2 = {
            EDGE_TYPES.in_chunk: Edges([7], [8]),
            EDGE_TYPES.between_chunk: Edges([], []),
            EDGE_TYPES.cross_chunk: Edges([9], [10]),
        }
        result = concatenate_chunk_edges([d1, d2])
        assert len(result[EDGE_TYPES.in_chunk]) == 3
        assert len(result[EDGE_TYPES.between_chunk]) == 1
        assert len(result[EDGE_TYPES.cross_chunk]) == 1

    def test_empty(self):
        result = concatenate_chunk_edges([])
        for edge_type in EDGE_TYPES:
            assert len(result[edge_type]) == 0


class TestConcatenateEdges:
    def test_the_parts_keep_their_order_and_values(self):
        """Empty and full parts give one set with each part's rows in turn."""
        parts = [
            Edges([], []),
            Edges([1, 2], [3, 4], affinities=[0.5, 0.25], areas=[7, 8]),
            Edges([], []),
            Edges([5], [6], affinities=[0.75], areas=[9]),
        ]
        joined = concatenate_edges(parts)
        assert joined.node_ids1.tolist() == [1, 2, 5]
        assert joined.node_ids2.tolist() == [3, 4, 6]
        assert joined.affinities.tolist() == [0.5, 0.25, 0.75]
        assert joined.areas.tolist() == [7, 8, 9]

    def test_no_parts_give_no_edges(self):
        """An empty list of parts gives an empty set."""
        joined = concatenate_edges([])
        assert len(joined) == 0
        assert joined.affinities.size == joined.areas.size == 0


class TestConcatenateCrossEdgeDicts:
    def test_no_unique(self):
        d1 = {3: np.array([[1, 2]], dtype=basetypes.NODE_ID)}
        d2 = {3: np.array([[1, 2], [3, 4]], dtype=basetypes.NODE_ID)}
        result = concatenate_cross_edge_dicts([d1, d2], unique=False)
        assert len(result[3]) == 3  # duplicates kept

    def test_unique(self):
        d1 = {3: np.array([[1, 2]], dtype=basetypes.NODE_ID)}
        d2 = {3: np.array([[1, 2], [3, 4]], dtype=basetypes.NODE_ID)}
        result = concatenate_cross_edge_dicts([d1, d2], unique=True)
        assert len(result[3]) == 2  # duplicates removed

    def test_different_layers(self):
        d1 = {3: np.array([[1, 2]], dtype=basetypes.NODE_ID)}
        d2 = {4: np.array([[5, 6]], dtype=basetypes.NODE_ID)}
        result = concatenate_cross_edge_dicts([d1, d2])
        assert 3 in result
        assert 4 in result


class TestMergeCrossEdgeDicts:
    def test_basic(self):
        d1 = {
            np.uint64(100): {3: np.array([[1, 2]], dtype=basetypes.NODE_ID)},
        }
        d2 = {
            np.uint64(100): {3: np.array([[3, 4]], dtype=basetypes.NODE_ID)},
            np.uint64(200): {4: np.array([[5, 6]], dtype=basetypes.NODE_ID)},
        }
        result = merge_cross_edge_dicts(d1, d2)
        assert np.uint64(100) in result
        assert np.uint64(200) in result
        assert len(result[np.uint64(100)][3]) == 2


class TestGetCrossChunkEdgesLayer:
    def test_empty(self, gen_graph):
        graph = gen_graph(n_layers=4)
        result = get_cross_chunk_edges_layer(graph.meta, [])
        assert len(result) == 0

    def test_same_chunk(self, gen_graph):
        graph = gen_graph(n_layers=4)
        sv1 = label(graph, SV(seg=1))
        sv2 = label(graph, SV(seg=2))
        edges = np.array([[sv1, sv2]], dtype=basetypes.NODE_ID)
        result = get_cross_chunk_edges_layer(graph.meta, edges)
        assert result[0] == 1  # same chunk -> layer 1

    def test_adjacent_chunks(self, gen_graph):
        graph = gen_graph(n_layers=4)
        sv1 = label(graph, SV(seg=1))
        sv2 = label(graph, SV(x=1, seg=1))
        edges = np.array([[sv1, sv2]], dtype=basetypes.NODE_ID)
        result = get_cross_chunk_edges_layer(graph.meta, edges)
        assert result[0] >= 2  # different chunks -> higher layer


class _Climbs:
    """
    A graph of fixed answers: each pair's cx edge layer, and each node's top at a stop
    layer, the node itself where none is given; it records each climb's stop layer and
    `stored`, and gives `edges` as any subgraph's.
    """

    meta = None

    def __init__(self, layers, tops, edges=None):
        self.layers, self.tops, self.edges, self.climbs = layers, tops, edges, []

    def get_cross_chunk_edges_layer(self, pairs):
        pairs = np.asarray(pairs).tolist()
        return np.array([self.layers[tuple(pair)] for pair in pairs], dtype=int)

    def get_roots(self, node_ids, *, stop_layer=None, stored=False, **_):
        self.climbs.append((stop_layer, stored))
        nodes = np.asarray(node_ids).tolist()
        stops = np.broadcast_to(np.asarray(stop_layer), (len(nodes),)).tolist()
        tops = [self.tops.get(key, key[0]) for key in zip(nodes, stops)]
        return np.array(tops, dtype=basetypes.NODE_ID)

    get_roots_beside_writes = get_roots

    def get_subgraph(self, root_ids, **_):
        return self.edges


#: Pairs of two cx edge layers, given out of layer order: active are 1-2 at layer 2,
#: its ends under 10 at layer 3, and 1-5 at layer 3, its ends under 30 at layer 4.
_PAIRS = np.array([[3, 4], [1, 2], [1, 5], [5, 6], [2, 6]], dtype=basetypes.NODE_ID)
_LAYERS = {(3, 4): 3, (1, 2): 2, (1, 5): 3, (5, 6): 2, (2, 6): 2}
_TOPS = {
    (1, 3): 10,
    (2, 3): 10,
    (5, 3): 11,
    (6, 3): 12,
    (3, 4): 20,
    (4, 4): 21,
    (1, 4): 30,
    (5, 4): 30,
}


def _per_column(cg, pairs: np.ndarray) -> set[tuple[int, int]]:
    """The pairs `filter_inactive_cross_edges` kept before its fold: one climb a column."""
    layers = cg.get_cross_chunk_edges_layer(pairs)
    kept = set()
    for layer in np.unique(layers):
        at = pairs[layers == layer]
        ones = cg.get_roots(at[:, 0], stop_layer=layer + 1)
        others = cg.get_roots(at[:, 1], stop_layer=layer + 1)
        kept |= {tuple(pair) for pair in at[ones == others].tolist()}
    return kept


class TestActivePairs:
    def test_the_filter_keeps_the_edges_the_per_column_climb_kept(self):
        """Edges of two layers keep those both columns climb to one node, in order, and
        the pairs of the others are given beside them."""
        cg = _Climbs(_LAYERS, _TOPS)
        affinities = np.arange(len(_PAIRS), dtype=basetypes.EDGE_AFFINITY)
        edges = Edges(_PAIRS[:, 0], _PAIRS[:, 1], affinities=affinities)
        kept, left = filter_inactive_cross_edges(cg, edges, listing_index({}))
        assert _per_column(cg, _PAIRS) == {(1, 2), (1, 5)}
        assert kept.get_pairs().tolist() == [[1, 2], [1, 5]]
        assert kept.affinities.tolist() == [1, 2]
        assert left.tolist() == [[3, 4], [5, 6], [2, 6]]

    def test_an_edge_that_leaves_its_node_within_the_chunk_is_not_asked_about(self):
        """1 and 2 are of one node, 7 of another given and 8 of none given, all of one
        chunk: 1-2 climbs, as 1-5 does across chunks, and an end alone outside does not.
        """
        pairs = [[1, 2], [1, 7], [2, 8], [1, 5]]
        layers = {(1, 2): 1, (1, 7): 1, (2, 8): 1, (1, 5): 3}
        cg = _Climbs(layers, {(1, 2): 10, (2, 2): 10, **_TOPS})
        pairs = np.array(pairs, dtype=basetypes.NODE_ID)
        index = listing_index({10: np.array([1, 2]), 20: np.array([7])})
        edges = Edges(pairs[:, 0], pairs[:, 1])
        kept, left = filter_inactive_cross_edges(cg, edges, index)
        assert kept.get_pairs().tolist() == [[1, 2], [1, 5]] and left.size == 0
        assert [stops.tolist() for stops, _ in cg.climbs] == [[2, 2, 4, 4]]

    def test_the_active_results_are_grouped_by_layer_as_before(self, monkeypatch):
        """Edges given out of layer order get their active mask, and keep their active
        edges, grouped by layer, the lowest first, each layer's in their order; the
        existence mask follows the edges' order."""
        cg = _Climbs(_LAYERS, _TOPS, edges=_PAIRS[::-1].copy())
        monkeypatch.setattr(
            edge_utils.chunk_utils,
            "get_chunk_coordinates_multiple",
            lambda meta, ids: np.zeros((len(ids), 3), dtype=int),
        )
        exists, active = get_edges_status(cg, _PAIRS)
        assert exists.tolist() == [True] * len(_PAIRS)
        # Layer 2: 1-2, 5-6, 2-6; then layer 3: 3-4, 1-5.
        assert active.tolist() == [True, False, False, False, True]
        reversed_pairs = _PAIRS[::-1]
        edges = Edges(reversed_pairs[:, 0], reversed_pairs[:, 1])
        kept, _ = filter_inactive_cross_edges(cg, edges, listing_index({}))
        assert kept.get_pairs().tolist() == [[1, 2], [1, 5]]

    def test_one_climb_gives_the_mask_the_per_layer_climbs_gave(self):
        """Pairs of two layers, out of layer order: one `get_roots` of every end, each
        to its own pair's layer, keeps the pairs a climb a layer and column kept."""
        cg = _Climbs(_LAYERS, _TOPS)
        layers = cg.get_cross_chunk_edges_layer(_PAIRS)
        per_layer = _per_column(cg, _PAIRS)
        cg.climbs.clear()
        active = active_pairs(cg, _PAIRS, None, stored=True)
        assert {tuple(pair) for pair in _PAIRS[active].tolist()} == per_layer
        assert active.tolist() == [False, True, True, False, False]
        assert len(cg.climbs) == 1
        stops, stored = cg.climbs[0]
        assert stops.tolist() == np.repeat(layers + 1, 2).tolist()
        assert stored is True


class TestBothWays:
    def test_reversed_and_repeated_pairs(self):
        """Each pair is followed by its reverse; a pair given twice is mirrored twice."""
        pairs = np.array([[1, 2], [3, 4], [1, 2]], dtype=basetypes.NODE_ID)
        mirrored = both_ways(pairs)
        assert mirrored.tolist() == [[1, 2], [3, 4], [1, 2], [2, 1], [4, 3], [2, 1]]
        assert mirrored.dtype == basetypes.NODE_ID
        empty = both_ways(np.empty((0, 2), dtype=basetypes.NODE_ID))
        assert empty.shape == (0, 2)

    def test_a_pair_is_removed_either_way_round(self):
        """A pair matches a removed one given reversed or repeated, as sorted rows do."""
        removed = np.array([[2, 1], [5, 6], [2, 1]], dtype=basetypes.NODE_ID)
        asked = np.array(
            [[1, 2], [2, 1], [6, 5], [3, 4], [1, 2]], dtype=basetypes.NODE_ID
        )
        found = in2d_either_way(asked, removed)
        sorted_rows = in2d(np.sort(asked, axis=1), np.sort(removed, axis=1))
        assert found.tolist() == sorted_rows.tolist() == [True, True, True, False, True]


class TestCxRows:
    def test_no_partner(self):
        """No partner gives no row, two columns wide."""
        rows = cx_rows(7, np.empty(0, dtype=basetypes.NODE_ID))
        assert rows.shape == (0, 2) and rows.dtype == basetypes.NODE_ID

    def test_one_partner(self):
        """One partner gives one row, the node first."""
        rows = cx_rows(7, np.array([9], dtype=basetypes.NODE_ID))
        assert rows.tolist() == [[7, 9]] and rows.dtype == basetypes.NODE_ID


class TestCxColumns:
    def test_cells_flatten_in_order(self):
        """A row for each partner, its cell's node and layer beside it; empty cells none."""
        cells = [
            (7, 2, np.array([9, 8], dtype=basetypes.NODE_ID)),
            (5, 3, np.empty(0, dtype=basetypes.NODE_ID)),
            (5, 4, np.array([9], dtype=basetypes.NODE_ID)),
        ]
        nodes, layers, partners = cx_columns(cells)
        assert nodes.tolist() == [7, 7, 5]
        assert layers.tolist() == [2, 2, 4]
        assert partners.tolist() == [9, 8, 9]
        assert nodes.dtype == partners.dtype == basetypes.NODE_ID
        assert layers.dtype == np.int64

    def test_no_cells(self):
        """No cells give three empty columns of their types."""
        nodes, layers, partners = cx_columns([])
        assert nodes.size == layers.size == partners.size == 0
        assert nodes.dtype == partners.dtype == basetypes.NODE_ID
        assert layers.dtype == np.int64


def _chunk_files(cg, **by_type):
    """
    A stand-in for `read_chunk_edges` over edge files holding `by_type`'s supervoxel pairs,
    each one way round in the file of either end's chunk, as ingest writes them.
    """
    files = {}
    for edge_type, pairs in by_type.items():
        for pair in both_ways(np.array(pairs, dtype=basetypes.NODE_ID).reshape(-1, 2)):
            chunk = int(cg.get_chunk_ids_from_node_ids(cg.get_parents(pair[:1]))[0])
            files.setdefault(chunk, {}).setdefault(edge_type, []).append(pair)

    def read_chunk_edges(chunk_ids, types=EDGE_TYPES, of=None):
        joined = {}
        for edge_type in types:
            held = [files.get(int(c), {}).get(edge_type, []) for c in chunk_ids]
            pairs = np.array(sum(held, []), dtype=basetypes.NODE_ID).reshape(-1, 2)
            edges = Edges(pairs[:, 0], pairs[:, 1])
            joined[edge_type] = edges if of is None else starting_in(edges, of)
        return joined

    return read_chunk_edges


@pytest.fixture
def chunked(gen_graph, monkeypatch):
    """
    Three level 2 chunks in a row along x, each edge type in their edge files, and a fake
    edge a merge stored: the graph, its supervoxels and its level 2 nodes.

        x=1        x=2          x=3
        a━a1 ┅┅┅┅┅ b ━ b1 ┅┅┅┅┅ c
                   d            c1      `d` and `c1` joined by the merge alone
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels={
            "a": SV(x=1),
            "a1": SV(x=1, seg=1),
            "b": SV(x=2),
            "b1": SV(x=2, seg=1),
            "d": SV(x=2, seg=2),
            "c": SV(x=3),
            "c1": SV(x=3, seg=1),
        },
        edges=[
            ("a", "a1", 0.5),
            ("a1", "b", 0.5),
            ("b", "b1", 0.5),
            ("b1", "c", 0.5),
        ],
    )
    cg.add_edges("user", [sv["d"], sv["c1"]], affinities=[0.3])
    cg.mock_edges = None
    files = _chunk_files(
        cg,
        **{
            EDGE_TYPES.in_chunk: [(sv["a"], sv["a1"]), (sv["b"], sv["b1"])],
            EDGE_TYPES.between_chunk: [(sv["a1"], sv["b"]), (sv["d"], sv["c"])],
            EDGE_TYPES.cross_chunk: [(sv["b1"], sv["c"]), (sv["a"], sv["d"])],
        },
    )
    monkeypatch.setattr(cg, "read_chunk_edges", files)
    nodes = np.unique(cg.get_parents(list(sv.values())))
    return cg, sv, nodes


def _every_pair(cg) -> np.ndarray:
    """Every edge of the graph's chunks as its files and its edits hold it, one row for
    each end it is filed under, that end first."""
    chunks = [cg.get_chunk_id(layer=2, x=x, y=0, z=0) for x in (1, 2, 3)]
    edited = cg.get_edges_from_edits(chunks).values()
    parts = [*cg.read_chunk_edges(chunks).values(), *edited]
    return np.concatenate([edges.get_pairs() for edges in parts])


class TestAgglomerations:
    """The local graph of level 2 nodes against every edge of their chunks, sorted out one
    pair at a time."""

    @pytest.mark.timeout(60)
    def test_each_node_holds_the_edges_that_start_in_it(self, chunked):
        cg, _, nodes = chunked
        pairs = _every_pair(cg)
        layers = cg.get_cross_chunk_edges_layer(pairs)
        for asked in (nodes, nodes[:1], nodes[1:3]):
            found, joined = cg.get_l2_agglomerations(asked)
            for node in asked:
                own = cg.get_children(node)
                inside = np.isin(pairs, own)
                starts, within = inside[:, 0], inside.all(axis=1)
                for edges, held in (
                    (found[node].in_edges, within),
                    (found[node].out_edges, starts & ~within & (layers == 1)),
                    (found[node].cross_edges, starts & ~within & (layers > 1)),
                ):
                    assert _sorted(edges.get_pairs()) == _sorted(pairs[held])
                assert np.array_equal(found[node].supervoxels, own)
            listed = np.isin(pairs[:, 0], cg.get_children(asked, flatten=True))
            joined = np.concatenate([edges.get_pairs() for edges in joined])
            assert _sorted(joined) == _sorted(pairs[listed])

    @pytest.mark.timeout(60)
    def test_the_edges_alone_are_those_with_both_ends_in_the_nodes(self, chunked):
        """The edge the merge stored among them, for a later merge to find."""
        cg, sv, nodes = chunked
        pairs = _every_pair(cg)
        for asked in (nodes, nodes[:1], nodes[1:3]):
            both = np.isin(pairs, cg.get_children(asked, flatten=True)).all(axis=1)
            found = cg.get_l2_agglomerations(asked, edges_only=True)
            assert _sorted(found) == _sorted(pairs[both])
        assert [sv["d"], sv["c1"]] in _sorted(cg.get_l2_agglomerations(nodes, True))


def _sorted(pairs: np.ndarray) -> list[list[int]]:
    return sorted(pairs.tolist())


def _by_agglomeration(cg, nodes) -> dict[int, list]:
    """Each node's cross edges as `get_l2_agglomerations` sorts them out of its chunks'."""
    found, _ = cg.get_l2_agglomerations(nodes)
    return {int(n): found[n].cross_edges.get_pairs().tolist() for n in nodes}


def _listed(read) -> dict[int, list]:
    return {int(node): pairs.tolist() for node, pairs in read.items()}


class TestEdgeFilePairs:
    @pytest.mark.timeout(60)
    def test_each_node_gets_the_cross_edges_its_agglomeration_holds(self, chunked):
        """The pairs of the edge files and of the edits that leave the node's chunk, in the
        order the agglomeration has them: of every node at once, of each alone, and of one
        asked twice."""
        cg, sv, nodes = chunked
        of_d = cg.get_parent(sv["d"])
        found = _by_agglomeration(cg, nodes)[int(of_d)]
        for pair in ([sv["d"], sv["c"]], [sv["d"], sv["a"]], [sv["d"], sv["c1"]]):
            assert pair in found
        for asked in (nodes, *nodes.reshape(-1, 1), np.array([of_d, of_d])):
            read = edge_utils.edge_file_pairs(cg, asked, None)
            assert _listed(read) == _by_agglomeration(cg, asked)
            assert {pairs.dtype for pairs in read.values()} == {np.dtype(np.uint64)}

    @pytest.mark.timeout(60)
    def test_an_added_pair_follows_the_edges_of_the_node_of_its_first_end(
        self, chunked
    ):
        cg, sv, nodes = chunked
        added = both_ways(np.array([[sv["a"], sv["c"]]], dtype=basetypes.NODE_ID))
        expected = _by_agglomeration(cg, nodes)
        expected[int(cg.get_parent(sv["a"]))].append([sv["a"], sv["c"]])
        expected[int(cg.get_parent(sv["c"]))].append([sv["c"], sv["a"]])
        assert (
            _listed(edge_utils.edge_file_pairs(cg, nodes, None, added=added))
            == expected
        )

    @pytest.mark.timeout(60)
    def test_the_in_chunk_edges_are_not_asked_for(self, chunked, monkeypatch):
        cg, _, nodes = chunked
        asked, read = [], cg.read_chunk_edges

        def spied(chunk_ids, types=EDGE_TYPES, of=None):
            asked.append(tuple(types))
            return read(chunk_ids, types, of)

        monkeypatch.setattr(cg, "read_chunk_edges", spied)
        edge_utils.edge_file_pairs(cg, nodes, None)
        assert asked == [(EDGE_TYPES.between_chunk, EDGE_TYPES.cross_chunk)]

    @pytest.mark.timeout(60)
    def test_a_supervoxel_two_of_the_nodes_list_raises(self, chunked):
        """As the agglomeration does, and each names the two."""
        cg, sv, nodes = chunked
        twin = cg.get_parent(sv["d"])
        children = np.concatenate([cg.get_children(twin), [sv["b"]]])
        write_cell(cg, twin, attributes.Hierarchy.Child, children)
        both = sorted((int(twin), int(cg.get_parent(sv["b"]))))
        with pytest.raises(ListedTwice, match="conflicting parents") as met:
            edge_utils.edge_file_pairs(cg, nodes, None)
        assert met.value.nodes.tolist() == both
        with pytest.raises(ListedTwice, match="conflicting parents") as met:
            _by_agglomeration(cg, nodes)
        assert met.value.nodes.tolist() == both

    @pytest.mark.timeout(60)
    def test_an_edge_to_a_replaced_supervoxel_is_dropped_where_they_can_be_split(
        self, chunked, monkeypatch
    ):
        """On a graph whose supervoxels a split can replace, `c`, replaced and in no node,
        backs no edge; on any other its cell is never asked for."""
        cg, sv, nodes = chunked
        write_cell(
            cg, sv["c"], attributes.Hierarchy.NewIdentity, np.array([1], np.uint64)
        )
        nodes = nodes[nodes != cg.get_parent(sv["c"])]
        whole = _by_agglomeration(cg, nodes)
        assert _listed(edge_utils.edge_file_pairs(cg, nodes, None)) == whole
        monkeypatch.setattr(cg.meta, "_ocdbt_seg", True)
        left = {n: [p for p in pairs if sv["c"] not in p] for n, pairs in whole.items()}
        assert left != whole
        assert _listed(edge_utils.edge_file_pairs(cg, nodes, None)) == left
        assert _by_agglomeration(cg, nodes) == left


class TestIn2d:
    def test_a_row_matches_itself_and_not_its_reverse(self):
        """A row is found where the other array holds it, never by its reverse."""
        rows = np.array([[1, 2], [2, 1], [3, 4]], dtype=basetypes.NODE_ID)
        held = np.array([[3, 4], [1, 2]], dtype=basetypes.NODE_ID)
        assert in2d(rows, held).tolist() == [True, False, True]

    def test_no_rows_give_no_answers(self):
        """An empty array asks nothing, and nothing is found in one."""
        empty = np.empty((0, 2), dtype=basetypes.NODE_ID)
        rows = np.array([[1, 2]], dtype=basetypes.NODE_ID)
        assert in2d(empty, rows).size == 0
        assert in2d(rows, empty).tolist() == [False]


class TestUnmatchedSources:
    def test_the_rows_only_one_side_holds_give_their_first_ids(self):
        """First ids of the rows only one side holds, the first side's first, in order."""
        one = np.array([[1, 2], [2, 1], [7, 9]], dtype=basetypes.NODE_ID)
        other = np.array([[7, 9], [1, 2], [5, 6]], dtype=basetypes.NODE_ID)
        assert unmatched_sources(one, other).tolist() == [2, 5]

    def test_the_same_rows_in_another_order_give_none(self):
        """Two arrays holding the same rows in different orders differ nowhere."""
        one = np.array([[1, 2], [7, 9]], dtype=basetypes.NODE_ID)
        assert unmatched_sources(one, one[::-1]).size == 0


class TestStoredEdgesAsOfATime:
    """What later edits stored, asked of the readers below an edit that reads at an earlier
    time, as one run again does."""

    @pytest.mark.timeout(60)
    def test_each_reader_has_a_merge_s_edge_from_the_merge_on(
        self, chunked, monkeypatch
    ):
        cg, sv, nodes = chunked
        monkeypatch.setattr(io_edges, "get_chunk_edges", lambda *_, **__: {})
        edge, root = [sv["d"], sv["c1"]], cg.get_root(sv["d"])
        node = np.array([cg.get_parent(sv["d"])], dtype=basetypes.NODE_ID)
        _, merged = cg.client.read_log_entry(last_operation(cg))

        def held(time_stamp) -> list[bool]:
            found, _ = cg.get_l2_agglomerations(nodes, time_stamp=time_stamp)
            svs = np.array([sv["d"]], dtype=basetypes.NODE_ID)
            reads = (
                found[node[0]].cross_edges.get_pairs(),
                cg.get_subgraph(root, edges_only=True, time_stamp=time_stamp),
                edge_utils.edge_file_pairs(cg, nodes, time_stamp)[node[0]],
                rebuild._touching_pairs(cg, node, svs, time_stamp),
            )
            edited = proof._edited(cg, node, time_stamp).size > 0
            return [*(edge in read.tolist() for read in reads), edited]

        assert held(merged - timedelta(milliseconds=1)) == [False] * 5
        assert held(merged) == held(None) == [True] * 5

    @pytest.mark.timeout(60)
    def test_a_supervoxel_split_carries_a_merge_s_edge_stored_after_its_time(
        self, chunked
    ):
        """It moves each edge of the supervoxel it replaces to the new ones: one it leaves
        out names a supervoxel no tree lists, and is lost at every time."""
        cg, sv, _ = chunked
        _, merged = cg.client.read_log_entry(last_operation(cg))
        box = np.array([[0, 0, 0], np.array(cg.meta.graph_config.CHUNK_SIZE) * 4])
        found, *_ = _fetch_subgraph_for_edges(
            cg,
            cg.get_root(sv["d"]),
            box,
            merged - timedelta(milliseconds=1),
            get_profiler(),
        )
        assert sorted([sv["d"], sv["c1"]]) in found.tolist()

    @pytest.mark.timeout(60)
    def test_a_supervoxel_split_later_has_its_parts_and_their_edges_at_every_time(
        self, chunked, monkeypatch
    ):
        """
        The split puts the parts in the old one's place in every row before it, so a
        reader that takes the split's edges from the split's time on alone finds parts
        that nothing joins.
        """
        cg, sv, nodes = chunked
        monkeypatch.setattr(cg.meta, "_ocdbt_seg", True)
        old, node = sv["c"], cg.get_parent(sv["c"])
        beside = _every_pair(cg)
        beside = np.unique(beside[beside[:, 0] == old, 1])
        assert set(beside) == {sv["b1"], sv["d"]}
        parts = np.array([old + 50, old + 51], dtype=basetypes.NODE_ID)
        joined = [parts.tolist(), *([int(parts[0]), int(one)] for one in beside)]
        made = (
            np.array(joined, dtype=basetypes.NODE_ID),
            np.ones(len(joined), dtype=basetypes.EDGE_AFFINITY),
            np.ones(len(joined), dtype=basetypes.EDGE_AREA),
        )
        _, merged = cg.client.read_log_entry(last_operation(cg))
        now, replaced = get_valid_timestamp(None), {old: parts}
        with cache.edit_scope(cg):
            rows = copy_parents_and_add_lineage(cg, 9, replaced, time_stamp=now)
            rows += add_new_edges(cg, made, replaced, time_stamp=now)
        cg.client.write(rows)
        for time_stamp in (merged - timedelta(milliseconds=1), None):
            found, _ = cg.get_l2_agglomerations([node], False, False, time_stamp)
            assert found[node].supervoxels.tolist() == parts.tolist()
            held = (
                found[node].in_edges + found[node].out_edges + found[node].cross_edges
            )
            assert {frozenset(pair) for pair in held.get_pairs().tolist()} == {
                frozenset(pair) for pair in joined
            }
            pairs = edge_utils.edge_file_pairs(cg, nodes, time_stamp)
            assert old not in np.concatenate([*pairs.values()])


def test_an_empty_listing_gives_no_node():
    index = listing_index({})
    assert listed_by(index, np.array([[1, 2]], dtype=np.uint64)).tolist() == [[0, 0]]
