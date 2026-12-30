"""Tests for pychunkedgraph.graph.sv_lookup.main.resolve_supervoxels_at_coords.

Uses a real bigtable-backed ChunkedGraph (gen_graph) so the hierarchy
(get_chunk_layers, get_roots, get_atomic_ids_from_coords) is real.
The seg read goes through get_local_segmentation -> meta.ws_ts_scale; we
attach a sliceable handle via graph.meta.ws_ts_scale to back
lookup_svs_from_seg with known SV ids at known coords.
"""

from math import inf
from typing import NamedTuple

import numpy as np
import pytest

from pychunkedgraph.graph import exceptions as cg_exceptions
from pychunkedgraph.graph.sv_lookup import resolve_supervoxels_at_coords
from pychunkedgraph.graph.sv_lookup import main as sv_lookup_main
from pychunkedgraph.graph.sv_lookup import utils as sv_lookup_utils

from ..helpers import SV, SegmentationVolume, build_graph, parent_of, segmentation_meta
from ...graph.chunkedgraph import ChunkedGraph


class _Graph:
    """A graph whose search is the real one over `volume`, its parent at layer 2."""

    def __init__(self, volume, get_roots) -> None:
        self.meta = segmentation_meta(volume)
        self._get_roots = get_roots

    def get_atomic_ids_from_coords(
        self, coordinates, parent_id, max_dist_nm, blocks=None
    ):
        return sv_lookup_utils.get_atomic_ids_from_coords(
            self.meta,
            coordinates,
            parent_id,
            2,
            None,
            self._get_roots,
            max_dist_nm,
            blocks=blocks,
        )


class TestReadOnceAtTheLargestRadius:
    @pytest.mark.parametrize("far, reads", [(1, 1), (10, 2)])
    def test_a_search_reads_once_past_its_first_radius_and_finds_the_same(
        self, far, reads
    ):
        """i.3, i.4: a search finding other than its per-radius reads find, or reading
        again at each radius past the first."""
        seg = np.zeros((32, 32, 32), dtype=np.uint64)
        seg[16, 16, 16 + far] = 5
        volume = SegmentationVolume(seg, chunk=(32, 32, 32))
        parent, point = np.uint64(100), np.array([[16, 16, 16]])
        get_roots = parent_of(parent, {5})
        radii = [2.0, 4.0, 8.0, 16.0]
        got = sv_lookup_main._resolve_3d_with_root(
            _Graph(volume, get_roots), point, parent, radii
        )
        assert got.tolist() == [5]
        assert len(volume.boxes) == reads
        own = [
            sv_lookup_utils.get_atomic_ids_from_coords(
                segmentation_meta(SegmentationVolume(seg, (32, 32, 32))),
                point,
                parent,
                2,
                None,
                get_roots,
                r,
            )
            for r in radii
        ]
        assert next(r for r, found in zip(radii, own) if found) == next(
            r for r in radii if r >= far
        )


class _Clicked(NamedTuple):
    """`a` and `b` are one object, `c` another; a voxel of each lies at `at[name]`, none
    at `at[""]`. A search answers with what `found` lists for its root, call by call, and
    None past that; `searched` holds the root and the points of each."""

    cg: ChunkedGraph
    sv: dict[str, int]
    at: dict[str, list[int]]
    found: dict[int, list]
    searched: list[tuple[int, list]]

    def resolve(self, *clicks) -> np.ndarray:
        """What each of `clicks`, the name of its point and its node, is resolved to."""
        points = np.array([self.at[name] for name, _ in clicks])
        nodes = np.array([node for _, node in clicks], dtype=np.uint64)
        return resolve_supervoxels_at_coords(self.cg, points, nodes)


@pytest.fixture
def clicked(gen_graph, monkeypatch) -> _Clicked:
    places = {"a": SV(), "c": SV(seg=1), "b": SV(x=1)}
    cg, sv = build_graph(gen_graph, 4, places, [("a", "b", inf)])
    at = {"a": [0, 0, 0], "c": [1, 0, 0], "b": [2, 0, 0], "": [5, 5, 5]}
    volume = SegmentationVolume(np.zeros((8, 8, 8), dtype=np.uint64), (8, 8, 8))
    for name, one in sv.items():
        volume.set_voxel(*at[name], one)
    cg.meta.ws_ts_scale = lambda mip=0: volume
    found, searched = {}, []

    def search(points, parent_id, max_dist_nm, blocks=None):
        searched.append((parent_id, np.asarray(points).tolist()))
        return found[parent_id].pop(0) if found.get(parent_id) else None

    monkeypatch.setattr(cg, "get_atomic_ids_from_coords", search)
    return _Clicked(cg, sv, at, found, searched)


@pytest.mark.parametrize("can_split", [False, True])
def test_a_click_in_2d_is_the_supervoxel_seen_or_where_it_can_be_split_the_one_there(
    clicked, monkeypatch, can_split
):
    """What was seen may lie beside another's voxel or on background, and is taken with no
    read; else the segmentation tells, 0 on background. No root is asked for."""
    meta, sv = clicked.cg.meta, clicked.sv
    volume = meta.ws_ts_scale()
    monkeypatch.setattr(type(meta), "ocdbt_seg", can_split)
    monkeypatch.setattr(type(meta), "ws_ocdbt", volume)
    monkeypatch.setattr(clicked.cg, "get_roots", None)
    clicks = [("a", sv["a"]), ("c", sv["a"]), ("b", sv["b"]), ("", sv["a"])]
    seen, there = [one for _, one in clicks], [sv["a"], sv["c"], sv["b"], 0]
    assert clicked.resolve(*clicks).tolist() == (there if can_split else seen)
    assert bool(volume.boxes) is can_split and not clicked.searched


def test_a_click_in_3d_on_its_object_searches_for_nothing(clicked):
    sv, one, other = clicked.sv, *map(clicked.cg.get_root, map(clicked.sv.get, "ac"))
    clicks = [("a", one), ("c", other), ("b", one)]
    assert clicked.resolve(*clicks).tolist() == [sv["a"], sv["c"], sv["b"]]
    assert not clicked.searched


def test_clicks_off_their_object_are_searched_for_with_the_others_of_it(clicked):
    """On another object or on background, by the root the client gave; each answer has
    its click's place, whatever lies between."""
    sv, one, other = clicked.sv, *map(clicked.cg.get_root, map(clicked.sv.get, "ac"))
    clicked.found.update({one: [[sv["a"], sv["b"]]], other: [[sv["c"]]]})
    clicks = [("c", sv["c"]), ("a", one), ("a", other)]
    clicks += [("c", one), ("b", sv["b"]), ("", one)]
    assert clicked.resolve(*clicks).tolist() == [sv[name] for name in "cacabb"]
    at = clicked.at
    asked = {one: [at["c"], at[""]], other: [at["a"]]}
    assert sorted(clicked.searched) == sorted(asked.items())


def test_a_search_widens_until_it_finds_and_no_farther(clicked):
    root = clicked.cg.get_root(clicked.sv["c"])
    clicked.found[root] = [None, [clicked.sv["c"]], [clicked.sv["a"]]]
    assert clicked.resolve(("", root)).tolist() == [clicked.sv["c"]]
    assert len(clicked.searched) == 2


def test_a_click_no_search_finds_its_object_near_is_refused_by_its_point(clicked):
    root = clicked.cg.get_root(clicked.sv["c"])
    with pytest.raises(cg_exceptions.BadRequest, match=r"\[0, 0, 0\]"):
        clicked.resolve(("a", root))


@pytest.mark.parametrize("points", [[0, 0, 0], [[0, 0], [1, 1]]])
def test_points_of_a_wrong_shape_are_refused_before_any_read(points):
    with pytest.raises(cg_exceptions.BadRequest):
        resolve_supervoxels_at_coords(None, np.array(points), np.array([1]))
