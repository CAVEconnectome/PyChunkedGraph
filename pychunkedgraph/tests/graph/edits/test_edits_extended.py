"""Tests for pychunkedgraph.graph.edits.edits - extended coverage"""

from contextlib import nullcontext
from math import inf
from types import SimpleNamespace

import numpy as np
import pytest

from pychunkedgraph.graph.cache import edit_scope
from pychunkedgraph.graph.edits import edits, err_dump
from pychunkedgraph.graph.edits.ids import IdMaker
from pychunkedgraph.graph.edits.utils import flip_ids
from pychunkedgraph.graph import attributes, basetypes

from ...helpers import SV, above, build_graph, write_cell


def _rows(*rows) -> np.ndarray:
    return np.array(rows, dtype=basetypes.NODE_ID).reshape(-1, 2)


class TestStitchSanity:
    def test_only_a_stitch_mode_edit_checks_its_new_parents_for_shared_children(
        self, gen_graph, monkeypatch
    ):
        """No gate judges a stitch-mode edit, so it alone checks each new parent."""
        checked = []
        monkeypatch.setattr(
            edits, "sanity_check_single", lambda cg, node, opid: checked.append(node)
        )
        cg, sv = build_graph(
            gen_graph,
            n_layers=4,
            supervoxels={
                "a": SV(x=1),
                "b": SV(x=2),
                "c": SV(x=1, seg=1),
                "d": SV(x=2, seg=1),
            },
            edges=[],
        )
        cg.add_edges("user", [sv["a"], sv["b"]], affinities=[0.3])
        assert checked == []
        cg.add_edges("user", [sv["c"], sv["d"]], affinities=[0.3], stitch_mode=True)
        assert len(checked) > 0


class TestStaleNameRewrite:
    def test_a_replaced_partner_the_cell_kept_is_written_once(self, monkeypatch):
        """
        The stale-name rewrite joins a cell's kept rows and its replaced ones unsorted:
        a stale partner replaced by one the cell already holds is written once, each
        row once, as every other cx writer writes it.
        """
        node, kept, other, gone = 5, 7, 3, 9
        stored = {node: {3: _rows([node, kept], [node, gone], [node, other])}}
        # The kept rows, then the replaced one: `gone` became `kept`.
        joined = {3: _rows([node, kept], [node, other], [node, kept])}
        written = {}
        monkeypatch.setattr(
            edits,
            "get_latest_edges_wrapper",
            lambda *_, **__: (joined, np.unique(joined[3])),
        )
        monkeypatch.setattr(edits, "unresolved_damage", lambda *_, **__: None)
        monkeypatch.setattr(
            edits,
            "set_cross_edges",
            lambda cg, at, cells, time_stamp: written.update({at: cells}),
        )
        build = SimpleNamespace(
            cg=SimpleNamespace(get_cross_chunk_edges=lambda nodes, time_stamp: stored),
            _last_ts=None,
            _time_stamp=None,
            _stale_partners=None,
            _profiler=SimpleNamespace(profile=lambda _: nullcontext()),
        )
        nodes = np.array([node], dtype=basetypes.NODE_ID)
        latest, _ = edits.CreateParentNodes._latest_cross_edges(build, nodes)
        assert latest is joined
        assert list(written) == [node]
        assert written[node][3].tolist() == [[node, other], [node, kept]]
        assert written[node][3].dtype == basetypes.NODE_ID


class TestNewIds:
    def test_new_ids_are_placeholders_taken_with_no_counter_call_or_read(self):
        """
        A parent's new IDs drawn from a counter or read as the build makes them,
        rather than placeholders of the chunk, ascending in the order handed out and
        never handed out twice.
        """
        chunk = np.uint64(3) << np.uint64(56)

        def never(*_, **__):
            raise AssertionError("a writing `finish` makes the IDs real")

        cg = SimpleNamespace(
            meta=SimpleNamespace(layer_count=4),
            get_segment_id_limit=lambda node: np.uint64(2**40 - 1),
            get_chunk_layer=lambda node: int(np.uint64(node) >> np.uint64(56)),
            id_client=SimpleNamespace(create_node_ids=never),
            client=SimpleNamespace(read_nodes=never),
        )
        build = SimpleNamespace(cg=cg)
        handed = []
        with edit_scope(cg, ids=IdMaker()):
            for count in (1, 2, 5, 40, 700):
                new_ids = edits.CreateParentNodes._get_new_ids(build, chunk, count)
                assert len(new_ids) == count
                assert new_ids == sorted(new_ids)
                assert all(node & chunk == chunk for node in new_ids)
                handed += new_ids
        assert len(set(handed)) == len(handed)


class TestFlipIds:
    def test_basic(self):
        id_map = {
            np.uint64(1): {np.uint64(10), np.uint64(11)},
            np.uint64(2): {np.uint64(20)},
        }
        result = flip_ids(id_map, [np.uint64(1), np.uint64(2)])
        assert np.uint64(10) in result
        assert np.uint64(11) in result
        assert np.uint64(20) in result

    def test_empty(self):
        id_map = {}
        result = flip_ids(id_map, [])
        assert len(result) == 0


class TestInitOldHierarchy:
    def test_basic(self, gen_graph):
        from pychunkedgraph.graph.edits.utils import _init_old_hierarchy

        cg, sv = build_graph(
            gen_graph,
            n_layers=4,
            supervoxels={"a0": SV(), "a1": SV(seg=1)},
            edges=[("a0", "a1", 0.5)],
        )

        l2_parent = cg.get_parent(sv["a0"])
        result = _init_old_hierarchy(cg, np.array([l2_parent], dtype=np.uint64))
        assert l2_parent in result
        assert 2 in result[l2_parent]


@pytest.mark.timeout(60)
def test_a_stitch_edit_over_two_nodes_that_list_one_level_2_node_fails(
    gen_graph, monkeypatch
):
    """No gate judges it: its own check of each new parent refuses the root over the two,
    and nothing is written."""
    monkeypatch.setattr(err_dump, "dump_err_artifact", lambda *args: None)
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels={"a": SV(), "b": SV(x=1), "c": SV(x=2), "e": SV(x=1, seg=1)},
        edges=[("a", "b", 0.5), ("b", "c", 0.5)],
    )
    other, former = above(cg, sv["c"]), cg.get_root(sv["b"])
    listed = np.append(cg.get_children(other), cg.get_parent(sv["a"]))
    write_cell(cg, other, attributes.Hierarchy.Child, np.sort(listed))
    with pytest.raises(Exception, match="common children"):
        cg.add_edges("user", [sv["b"], sv["e"]], affinities=[0.3], stitch_mode=True)
    assert cg.get_root(sv["b"]) == former != cg.get_root(sv["e"])


@pytest.mark.timeout(60)
def test_a_split_inside_a_node_with_no_cross_edge_makes_two_roots(gen_graph):
    cg, sv = build_graph(
        gen_graph,
        n_layers=3,
        supervoxels={"a": SV(), "b": SV(seg=1)},
        edges=[("a", "b", 0.5)],
    )
    cg.remove_edges("user", source_ids=sv["a"], sink_ids=sv["b"], mincut=False)
    assert cg.get_root(sv["a"]) != cg.get_root(sv["b"])
