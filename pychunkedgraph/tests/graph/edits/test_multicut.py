from datetime import timedelta

import numpy as np
import pytest

from ...helpers import SV, build_graph
from ....graph import operation
from ....graph.edges import EDGE_TYPES, Edges
from ....graph.edits.cutting import Cut, SvSplitRequired, run_multicut
from ....graph.edits.dry_run import dry_run_scope
from ....graph.edits.sv_split import profile
from ..test_edges_utils import _chunk_files


class TestGraphMultiCut:
    @pytest.mark.timeout(30)
    def test_cut_multi_tree(self, gen_graph):
        """
        Multicut on a graph with multiple sources and sinks and parallel paths.
        Sources: [1, 2], Sinks: [5, 6]
        Graph:
           1━━3━━5
           ┃  ┃
           2━━4━━6
        The multicut should find edges to separate {1,2} from {5,6}.
        """
        node_ids1 = np.array([1, 2, 3, 4, 3, 1], dtype=np.uint64)
        node_ids2 = np.array([3, 4, 5, 6, 4, 2], dtype=np.uint64)
        affinities = np.array([0.5, 0.5, 0.5, 0.5, 0.8, 0.9], dtype=np.float32)
        edges = Edges(node_ids1, node_ids2, affinities=affinities)
        source_ids = np.array([1, 2], dtype=np.uint64)
        sink_ids = np.array([5, 6], dtype=np.uint64)

        result = run_multicut(
            edges,
            source_ids,
            sink_ids,
            path_augment=False,
            disallow_isolating_cut=False,
        )
        assert isinstance(result, Cut)
        cut_edges = result.atomic_edges
        assert cut_edges.shape[0] > 0

        # Verify the cut actually separates sources from sinks
        cut_set = set(map(tuple, cut_edges.tolist()))
        remaining = set()
        for i in range(len(node_ids1)):
            e = (int(node_ids1[i]), int(node_ids2[i]))
            if e not in cut_set and (e[1], e[0]) not in cut_set:
                remaining.add(e)

        # BFS from sources through remaining edges
        reachable = set(source_ids.tolist())
        changed = True
        while changed:
            changed = False
            for a, b in remaining:
                if a in reachable and b not in reachable:
                    reachable.add(b)
                    changed = True
                if b in reachable and a not in reachable:
                    reachable.add(a)
                    changed = True
        # Sinks should not be reachable from sources
        for s in sink_ids:
            assert int(s) not in reachable

    @pytest.mark.timeout(30)
    def test_path_augmented_multicut(self, sv_data):
        sv_edges, sv_sources, sv_sinks, sv_affinity, sv_area = sv_data
        edges = Edges(
            sv_edges[:, 0], sv_edges[:, 1], affinities=sv_affinity, areas=sv_area
        )
        result = run_multicut(edges, sv_sources, sv_sinks, path_augment=True)
        assert isinstance(result, Cut)
        assert result.atomic_edges.shape[0] == 350

        # Without path augmentation on this fixture, source/sink share a
        # cross-chunk representative — returned as SvSplitRequired when
        # sv_split_supported=True (no exception escapes run_multicut).
        sv_result = run_multicut(
            edges,
            sv_sources,
            sv_sinks,
            path_augment=False,
            sv_split_supported=True,
        )
        assert isinstance(sv_result, SvSplitRequired)
        assert sv_result.sv_remapping  # non-empty mapping


@pytest.mark.timeout(60)
def test_a_multicut_run_again_meets_no_edge_a_later_merge_stored(
    gen_graph, monkeypatch
):
    """
    a1 ━ a ━ b ━ b1 is parted between `a` and `b`, then `a1` from `a`, and `a1` joined to
    `b1` by an edge of the merge's own. Met by the first cut run again, that one is a way
    round from `a` to `b`, and one edge more would be cut.
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels={"a1": SV(seg=1), "a": SV(), "b": SV(x=1), "b1": SV(x=1, seg=1)},
        edges=[("a1", "a", 0.9), ("a", "b", 0.9), ("b", "b1", 0.9)],
    )
    # A multicut reads the edges merges stored beside edge files alone, which these are.
    cg.mock_edges = None
    within, across = [(sv["a1"], sv["a"]), (sv["b"], sv["b1"])], [(sv["a"], sv["b"])]
    files = {EDGE_TYPES.in_chunk: within, EDGE_TYPES.cross_chunk: across}
    monkeypatch.setattr(cg, "read_chunk_edges", _chunk_files(cg, **files))
    monkeypatch.setattr(cg, "read_chunk_edges_ahead", lambda chunk_ids: None)
    cg.meta.custom_data["split_bounding_offset"] = (10**6, 10**6, 10**6)
    size = np.array(cg.meta.graph_config.CHUNK_SIZE)
    how = {"path_augment": False, "disallow_isolating_cut": False}
    cut = cg.remove_edges(
        "user",
        source_ids=[sv["a"]],
        sink_ids=[sv["b"]],
        source_coords=[(size // 2).tolist()],
        sink_coords=[(size // 2 + size * [1, 0, 0]).tolist()],
        **how,
    )
    cg.remove_edges("user", source_ids=sv["a1"], sink_ids=sv["a"], mincut=False)
    cg.add_edges("user", [sv["a1"], sv["b1"]], affinities=[0.3])
    again = operation.GraphEditOperation.from_operation_id(
        cg, cut.operation_id, multicut_as_split=False, privileged_mode=True
    )
    # The log keeps neither.
    for name, value in how.items():
        setattr(again, name, value)
    _, own = cg.client.read_log_entry(cut.operation_id)
    with dry_run_scope():
        before = own - timedelta(milliseconds=1)
        again.execute(operation_id=cut.operation_id, parent_ts=before, override_ts=own)
    assert {frozenset(pair) for pair in again.removed_edges.tolist()} == {
        frozenset((int(sv["a"]), int(sv["b"])))
    }


@pytest.mark.timeout(60)
def test_the_profile_of_a_split_keeps_the_cut_it_made(gen_graph, monkeypatch, tmp_path):
    """Its wrapper of the multicut notes the cut and hands on all the operation takes."""
    cg, sv = build_graph(
        gen_graph,
        n_layers=3,
        supervoxels={"a": SV(), "b": SV(x=1)},
        edges=[("a", "b", 0.5)],
    )
    size = np.array(cg.meta.graph_config.CHUNK_SIZE)
    points = [(size // 2).tolist()], [(size // 2 + size * [1, 0, 0]).tolist()]
    ends = np.array([sv["a"]]), np.array([sv["b"]]), *points
    monkeypatch.setattr(profile, "_get_sources_and_sinks", lambda cg, payload: ends)
    monkeypatch.setattr(profile, "_CACHE_ROOT", tmp_path)
    monkeypatch.setattr(profile, "configure_logging", lambda level: None)
    monkeypatch.setattr(profile.get_profiler(), "enabled", False)
    _, record = profile.run_split_profile(cg, {"sources": "a", "sinks": "b"})
    assert len(record.result.new_root_ids) == 2
    assert {frozenset(pair) for pair in record.cut.atomic_edges.tolist()} == {
        frozenset((int(sv["a"]), int(sv["b"])))
    }
