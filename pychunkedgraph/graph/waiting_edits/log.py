"""
The operation log read for its individual operations: the merges of a combined operation,
each a row of its own, in the place of the combined operation's row.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import numpy as np
from kvdbclient.overlap import together

from .. import attributes
from ..edits.unfinished import just_before

if TYPE_CHECKING:
    from ..chunkedgraph import ChunkedGraph

_LOGS = attributes.OperationLogs
#: The newest value of each column of a log row.
LogRow = dict[attributes._Attribute, object]


def individual(rows: dict[np.uint64, LogRow]) -> dict[np.uint64, LogRow]:
    """`rows`, log rows by operation ID, without those of combined operations: each merge
    of one has its own."""
    column = _LOGS.IndividualOperationIDs
    return {one: row for one, row in rows.items() if column not in row}


def with_roots(
    cg: ChunkedGraph, rows: dict[np.uint64, LogRow]
) -> dict[np.uint64, LogRow]:
    """`rows`, log rows by operation ID, that of each merge made in a combined operation
    with the roots that came of it."""
    column, roots = _LOGS.CombinedOperationID, _LOGS.RootID
    named = {one: row[column] for one, row in rows.items() if row.get(column)}
    if not named:
        return rows
    combined = cg.client.read_log_entries(list(set(named.values())))
    found = {
        one: {**rows[one], roots: combined[by][roots]}
        for one, by in named.items()
        if by in combined
    }
    return {**rows, **found}


def by_merge(
    cg: ChunkedGraph,
    rows: dict[np.uint64, LogRow],
    replaced: dict[np.uint64, list[np.uint64]],
) -> tuple[dict[np.uint64, LogRow], dict[np.uint64, list[np.uint64]]]:
    """
    `rows`, log rows, and `replaced`, the roots replaced, each by operation ID, with the
    merges of a combined operation in the place of that one: the log row of each, and the
    two objects it joined as they were before all of them.
    """
    merges = {
        one: row[_LOGS.IndividualOperationIDs]
        for one, row in rows.items()
        if _LOGS.IndividualOperationIDs in row
    }
    if not merges:
        return rows, replaced
    client, combined = cg.client, list(merges)
    own = client.read_log_entries(np.concatenate(list(merges.values())))
    times = client.read_nodes(node_ids=combined, properties=_LOGS.OperationTimeStamp)
    pairs = [
        np.concatenate([own[merge][_LOGS.AddedEdge] for merge in merges[one]])
        for one in combined
    ]
    roots = together(
        *(
            partial(cg.get_roots, its.ravel(), time_stamp=just_before(times[one]))
            for one, its in zip(combined, pairs)
        )
    )
    rows = {one: row for one, row in rows.items() if one not in merges}
    replaced = {one: old for one, old in replaced.items() if one not in merges}
    for one, joined in zip(combined, roots):
        replaced.update(zip(merges[one], map(list, joined.reshape(-1, 2))))
    return {**rows, **own}, replaced
