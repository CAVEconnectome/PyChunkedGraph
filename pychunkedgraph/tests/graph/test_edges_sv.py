"""The edges of supervoxels split in fragments: where each of the old ones goes."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pychunkedgraph.graph import attributes, basetypes
from pychunkedgraph.graph.exceptions import PostconditionError
from pychunkedgraph.graph.edits.sv_split.edges import (
    _compact_chunk_edges,
    _get_new_edges,
    _expand_partners,
    _compute_partner_distances,
    validate_split_edges,
)
from pychunkedgraph.graph.edits.sv_split.edges import cKDTree as ProdKDTree

_INF = float("inf")
#: Two supervoxels split in two at once, and where each fragment lies along one axis.
_SPLIT = {10: {101, 102}, 20: {201, 202}}
_AT = {101: 0, 102: 100, 201: 500, 202: 600}
#: The affinity of the edge between two fragments of one supervoxel.
_BETWEEN = 0.001

#: Edges by the two supervoxels each joins, with its affinity.
Joined = dict[frozenset[int], float]


def _routed(held, at, split=_SPLIT, other_object=(), labels=None) -> Joined:
    """What becomes of `held`, affinities by pair, the split supervoxel first, once it is
    `split`: each supervoxel lies `at` its place, and the object of all but those of
    `other_object` is the one edited."""
    places = {**{old: 0 for old in split}, **_AT, **at}
    coords = {sv: np.array([[0, 0, x]], np.float32) for sv, x in places.items()}
    split = {np.uint64(old): set(map(np.uint64, new)) for old, new in split.items()}
    fragments = np.array(list(set.union(*split.values())), dtype=basetypes.NODE_ID)
    roots = {np.uint64(sv): np.uint64(1 + (sv in other_object)) for sv in places}
    edges, affinities, _ = _get_new_edges(
        (
            np.array(list(held), dtype=basetypes.NODE_ID),
            np.array(list(held.values()), dtype=basetypes.EDGE_AFFINITY),
            np.full(len(held), 100, dtype=basetypes.EDGE_AREA),
        ),
        split,
        coords,
        np.uint64(1),
        roots,
        None,
        [ProdKDTree(coords[int(one)]) for one in fragments],
        fragments,
        labels and {np.uint64(sv): label for sv, label in labels.items()},
    )
    found = {
        frozenset(pair): round(float(affinity), 6)
        for pair, affinity in zip(edges.tolist(), affinities)
    }
    assert len(found) == len(edges)
    return found


def _to(routed: Joined, partner: int) -> dict[int, float]:
    """The fragments joined to `partner`, each with its edge's affinity, but its own
    supervoxel's."""
    return {
        one: affinity
        for pair, affinity in routed.items()
        if partner in pair and affinity != _BETWEEN
        for one in pair - {partner}
    }


class TestRouting:
    @pytest.mark.parametrize(
        "affinity, partner_at, second_at, joined",
        [
            (_INF, 2, 5, [101]),
            (0.9, 3, 100, [101]),
            (0.9, 3, 5, [101, 102]),
            (0.9, 15, 100, [101]),
        ],
        ids=["cross chunk: nearest", "near one", "near both", "near none: nearest"],
    )
    def test_to_a_partner_in_the_object(self, affinity, partner_at, second_at, joined):
        at = {50: partner_at, 102: second_at}
        found = _to(_routed({(10, 50): affinity}, at), 50)
        assert found == dict.fromkeys(joined, affinity)

    def test_to_a_partner_of_another_object_from_every_fragment(self):
        """The edge is not active, and none of them is known to have lost it."""
        found = _routed({(10, 99): 0.5}, {99: 3}, other_object=[99])
        assert _to(found, 99) == {101: 0.5, 102: 0.5}

    @pytest.mark.parametrize("label, joined", [(1, 101), (3, 102)])
    def test_a_cross_chunk_edge_to_a_fragment_goes_by_its_side(self, label, joined):
        """And to the nearest where none is of that side."""
        labels, at = {101: 1, 102: 2, 201: label}, {101: 100, 102: 2, 201: 0}
        found = _routed({(10, 201): _INF}, at, labels=labels)
        assert _to(found, 201) == {joined: _INF}

    def test_each_supervoxel_split_at_once_has_its_own(self):
        """To one partner, to one each, and beside an edge that is not active."""
        near = {201: 50, 202: 150}
        held = {(10, 50): 0.9, (20, 50): 0.8, (10, 99): 0.5}
        found = _routed(held, {50: 2, 99: 5, **near}, other_object=[99])
        assert _to(found, 50) == {101: 0.9, 201: 0.8}
        assert _to(found, 99) == {101: 0.5, 102: 0.5}
        found = _routed({(10, 50): _INF, (20, 60): _INF}, {50: 1, 60: 51, **near})
        assert _to(found, 50) == {101: _INF} and _to(found, 60) == {201: _INF}

    def test_the_fragments_of_one_are_joined_each_to_each(self):
        split = {10: {101, 102, 103}, 20: {201, 202}}
        found = _routed({(10, 50): 0.9}, {50: 3, 103: 50}, split)
        between = {pair for pair, affinity in found.items() if affinity == _BETWEEN}
        pairs = [(101, 102), (101, 103), (102, 103), (201, 202)]
        assert between == set(map(frozenset, pairs))


def test_a_partner_that_is_split_too_is_each_of_its_fragments():
    fragments = {np.uint64(501), np.uint64(502)}
    partners, affinities, areas = _expand_partners(
        np.array([np.uint64(50)]),
        np.array([0.9]),
        np.array([100]),
        {np.uint64(50): fragments},
    )
    assert set(partners) == fragments
    assert list(affinities) == [0.9, 0.9] and list(areas) == [100, 100]


def test_the_kept_edges_of_a_chunk_lose_those_of_what_is_split_again():
    """At either end; the new ones come after what is left."""
    kept = attributes.Connectivity
    columns = kept.CompactedSplitEdges, kept.CompactedAffinity, kept.CompactedArea
    before = [[1, 2], [2, 3], [4, 5]], [0.1, 0.2, 0.3], [10, 20, 30]
    cells = {
        column: [SimpleNamespace(value=np.array(value))]
        for column, value in zip(columns, before)
    }
    new = np.array([[6, 7]]), np.array([0.4]), np.array([40])
    found = _compact_chunk_edges(cells, *new, np.array([2]))
    found = [found[column].tolist() for column in columns]
    assert found == [[[4, 5], [6, 7]], [0.3, 0.4], [30, 40]]


class TestValidateSplitEdges:
    #: Each fragment joined to its supervoxel's other, and one of each to the other's.
    _WHOLE = {(101, 102): _BETWEEN, (201, 202): _BETWEEN, (101, 201): 0.5}
    _SIDES = {101: 1, 102: 2, 201: 1, 202: 2}

    @staticmethod
    def _validate(edges, sides=None, split=_SPLIT) -> None:
        pairs = np.array(list(edges), dtype=basetypes.NODE_ID).reshape(-1, 2)
        affinities = np.array(list(edges.values()), dtype=basetypes.EDGE_AFFINITY)
        validate_split_edges(pairs, affinities, split, *([sides] if sides else []))

    @pytest.mark.parametrize(
        "pairs, sides",
        [
            ([(101, 50)], None),
            ([(101, 50), (102, 50)], None),
            ([(101, 50), (201, 50)], _SIDES),
            ([(101, 50), (102, 50)], {**_SIDES, 102: 1}),
            ([(101, 50), (102, 50)], {**_SIDES, 102: 3}),
            ([(101, 201), (102, 201)], _SIDES),
        ],
        ids=[
            "one fragment",
            "no sides known",
            "two supervoxels' of one side",
            "one supervoxel's of one side",
            "one with no point, which the cut places",
            "to a partner split too",
        ],
    )
    def test_cross_chunk_edges_that_hold_no_two_sides_together(self, pairs, sides):
        self._validate({**self._WHOLE, **dict.fromkeys(pairs, _INF)}, sides)

    def test_no_edge_at_all(self):
        self._validate({}, split={})

    @pytest.mark.parametrize(
        "edges, said",
        [
            (
                {**_WHOLE, (101, 50): _INF, (102, 50): _INF},
                "source-side and sink-side",
            ),
            ({**_WHOLE, (101, 101): 0.5}, "Self-loop"),
            ({(201, 202): _BETWEEN, (101, 201): 0.5}, "Missing inter-fragment"),
            ({(101, 102): _BETWEEN}, "no replacement edges"),
        ],
    )
    def test_what_no_split_may_leave(self, edges, said):
        with pytest.raises(PostconditionError, match=said):
            self._validate(edges, self._SIDES)


class TestComputePartnerDistances:
    """Smart-size dispatch in _compute_partner_distances must match scipy on
    both directions (kt.n <= partner.n and kt.n > partner.n) and at F=1."""

    @staticmethod
    def _reference(new_kdtrees_sci, partner_tree_sci):
        distances = np.empty(len(new_kdtrees_sci), dtype=float)
        for i, kt in enumerate(new_kdtrees_sci):
            if kt.n <= partner_tree_sci.n:
                d, _ = partner_tree_sci.query(kt.data, k=1, workers=-1)
            else:
                d, _ = kt.query(partner_tree_sci.data, k=1, workers=-1)
            distances[i] = float(np.min(d))
        return distances

    def _compare(self, frag_sizes, partner_size, seed=0):
        rng = np.random.default_rng(seed)
        partner_coords = rng.integers(0, 40000, size=(partner_size, 3)).astype(np.int32)
        frag_coords = [
            rng.integers(0, 40000, size=(n, 3)).astype(np.int32) for n in frag_sizes
        ]
        prod_partner = ProdKDTree(partner_coords)
        prod_frags = [ProdKDTree(c) for c in frag_coords]
        got = _compute_partner_distances(prod_frags, partner_coords, prod_partner)
        sci_partner = cKDTree(partner_coords)
        sci_frags = [cKDTree(c) for c in frag_coords]
        ref = self._reference(sci_frags, sci_partner)
        np.testing.assert_allclose(got, ref, rtol=0, atol=1e-9)

    @pytest.mark.parametrize(
        "fragments, partner",
        [([50, 200], 1000), ([2000, 5000], 500), ([50, 2000, 100], 500), ([300], 1000)],
    )
    def test_the_distances_are_scipy_s(self, fragments, partner):
        """Whichever of the two is the larger, and asks the other's tree."""
        self._compare(frag_sizes=fragments, partner_size=partner)
