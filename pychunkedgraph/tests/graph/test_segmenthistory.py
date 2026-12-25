"""Tests for pychunkedgraph.graph.segmenthistory: the edits in the past of a root."""

from datetime import datetime, UTC
from typing import NamedTuple

import numpy as np
import pytest

from pychunkedgraph.graph import attributes
from pychunkedgraph.graph.chunkedgraph import ChunkedGraph
from pychunkedgraph.graph.segmenthistory import (
    SegmentHistory,
    LogEntry,
    get_all_log_entries,
)

_LOGS = attributes.OperationLogs


class Parted(NamedTuple):
    """`merged` once its object is cut in two again: `roots`, the halves."""

    cg: ChunkedGraph
    svs: list[int]
    merged_root: int
    roots: list[int]
    operations: list[int]


@pytest.fixture
def parted(merged) -> Parted:
    cg, sv, _, root, merge = merged
    ends = dict(source_ids=sv["a0"], sink_ids=sv["a1"], mincut=False)
    split = cg.remove_edges("TestUser", **ends)
    roots, svs = split.new_root_ids.tolist(), sorted(map(int, sv.values()))
    return Parted(cg, svs, root, roots, [merge, int(split.operation_id)])


def test_the_edits_of_a_merged_root(merged):
    """Each reader with the root named and without."""
    cg, sv, old, root, operation = merged
    history, svs = SegmentHistory(cg, root), sorted(map(int, sv.values()))
    assert history.root_ids.tolist() == [root]
    assert set(history.lineage_graph.edges) == {(one, root) for one in old}
    assert history.root_id_operation_id_dict == {
        root: 0,
        **dict.fromkeys(old, operation),
    }
    replaced = history.operation_id_root_id_dict
    assert {one: sorted(ids) for one, ids in replaced.items()} == {
        operation: sorted(old),
        0: [root],
    }
    assert sorted(history.operation_ids.tolist()) == [0, operation]
    times = dict(zip([root, *old], cg.get_node_timestamps([root, *old], False)))
    times = {one: at.timestamp() for one, at in times.items()}
    assert history.root_id_timestamp_dict == times
    assert history.last_edit_timestamp(root_id=root) == times[root]
    for named in ({}, {"root_id": root}):
        assert history.past_operation_ids(**named).tolist() == [operation]
        edited = history.collect_edited_sv_ids(**named)
        assert edited.tolist() == svs and edited.dtype == np.uint64
        past, future = history.past_future_id_mapping(**named)
        assert {one: sorted(ids) for one, ids in past.items()} == {root: sorted(old)}
        assert future == dict.fromkeys(old, root)


def test_the_table_of_a_merged_root(merged):
    cg, _, old, root, operation = merged
    history = SegmentHistory(cg, root)
    (row,) = history.tabular_changelog().to_dict("records")
    logged = cg.client.read_log_entry(operation)[1]
    assert row.pop("timestamp").to_pydatetime() == logged
    assert sorted(row.pop("before_root_ids")) == sorted(old)
    assert row == {
        "operation_id": operation,
        "user_id": "TestUser",
        "after_root_ids": [root],
        "is_merge": True,
        "in_neuron": True,
        "is_relevant": True,
        "combined_operation_id": 0,
    }
    for table in (
        history.tabular_changelogs[root],
        history.tabular_changelog(root_id=root),
    ):
        assert table.equals(history.tabular_changelog())
    filtered = history.tabular_changelogs_filtered[root]
    assert filtered["operation_id"].tolist() == [operation]
    assert set(history.tabular_changelog().columns) - set(filtered.columns) == {
        "in_neuron",
        "is_relevant",
    }
    summary = history.change_log_summary(root_id=root)
    assert (summary["n_mergers"], summary["n_splits"]) == (1, 0)
    assert summary["user_info"] == {"TestUser": {"n_mergers": 1, "n_splits": 0}}
    assert summary["operations_ids"].tolist() == [operation]
    assert sorted(summary["past_ids"].tolist()) == sorted(old)


def test_the_edits_of_a_root_merged_then_split(parted):
    """Both are in its past, and the merge is told by its edges and its points."""
    cg, svs, merged_root, (root, _), operations = parted
    history = SegmentHistory(cg, root)
    assert history.past_operation_ids(root_id=root).tolist() == operations
    table = history.tabular_changelog(root_id=root)
    assert table["is_merge"].tolist() == [True, False]
    assert table["before_root_ids"][1] == [merged_root]
    assert table["after_root_ids"].tolist() == [[merged_root], [root]]
    summary = history.change_log_summary(root_id=root)
    assert (summary["n_mergers"], summary["n_splits"]) == (1, 1)
    past, future = history.past_future_id_mapping(root_id=root)
    assert len(past[root]) == 2 and future == {}
    for named in ({}, {"root_id": root}, {"correct_for_wrong_coord_type": False}):
        log = history.merge_log(**named)
        ((pair,),) = log["merge_edges"]
        assert sorted(pair.tolist()) == svs and len(log["merge_edge_coords"]) == 1
    assert log["merge_edge_coords"][0].reshape(2, -1).tolist() == [[0, 0, 0], [1, 1, 1]]


def test_a_root_nobody_edited_has_no_history(two_apart):
    cg, sv = two_apart
    root = cg.get_root(sv["a0"])
    history = SegmentHistory(cg, root)
    edited = history.collect_edited_sv_ids(root_id=root)
    assert edited.size == 0 and edited.dtype == np.uint64
    summary = history.change_log_summary(root_id=root)
    assert (summary["n_mergers"], summary["n_splits"]) == (0, 0)
    assert summary["past_ids"].size == 0
    assert get_all_log_entries(cg) == []


def test_every_entry_of_the_log(parted):
    """`get_all_log_entries` stops before the newest operation."""
    cg, svs, merged_root, roots, operations = parted
    history = SegmentHistory(cg, roots[0])
    merge, split = (history.log_entry(one) for one in operations)
    assert (merge.log_type, split.log_type) == ("merge", "split")
    assert merge.is_merge and not split.is_merge and merge.user_id == "TestUser"
    for entry, made in ((merge, [merged_root]), (split, roots)):
        assert sorted(entry.edges_failsafe.tolist()) == svs
        user, kind, its_roots, at = entry
        assert (user, kind, at) == (entry.user_id, entry.log_type, entry.timestamp)
        assert its_roots.tolist() == made
        assert str(entry) == f"{user},{kind},{its_roots},{at}"
    assert [str(one) for one in get_all_log_entries(cg)] == [str(merge)]


@pytest.mark.parametrize("merges", [True, False])
def test_a_log_entry_is_of_added_or_of_removed_edges(merges):
    """What its points name comes before its edges, which can be more."""
    pairs, column = np.array([[1, 2]], dtype=np.uint64), "AddedEdge"
    if not merges:
        column = "RemovedEdge"
    row = {
        getattr(_LOGS, column): pairs,
        _LOGS.UserID: "alice",
        _LOGS.RootID: np.array([100], dtype=np.uint64),
        _LOGS.SourceID: np.array([3], dtype=np.uint64),
        _LOGS.SinkID: np.array([4], dtype=np.uint64),
        _LOGS.SourceCoordinate: np.array([0, 0, 0]),
        _LOGS.SinkCoordinate: np.array([1, 1, 1]),
    }
    entry = LogEntry(row, timestamp=datetime.now(UTC))
    assert entry.is_merge is merges and entry.combined_operation_id == 0
    assert entry.edges_failsafe.tolist() == [4, 3]
    assert entry.coordinates.tolist() == [[0, 0, 0], [1, 1, 1]]
    if merges:
        assert entry.added_edges is pairs
        with pytest.raises(AssertionError, match="Not a split"):
            entry.removed_edges
    else:
        assert entry.removed_edges is pairs
        with pytest.raises(AssertionError, match="Not a merge"):
            entry.added_edges
