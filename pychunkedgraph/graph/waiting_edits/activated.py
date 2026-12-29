"""
Which edges each of several merges makes active when they are made as one edit.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from kvdbclient.id_arrays import unique
from kvdbclient.overlap import together

from .. import types
from ..chunks.utils import normalize_bounding_box
from ..edges.utils import active_pairs, in2d_either_way
from ..edits.edits import inactive_between
from ..utils import mask_nodes_by_bounding_box

if TYPE_CHECKING:
    from ..chunkedgraph import ChunkedGraph
    from ..operation import MergeOperation


class Activated(NamedTuple):
    """The edges a merge makes active: the inactive ones between its two objects near its
    points, or its own pair, a fake edge, where there are none."""

    edges: np.ndarray
    fake: bool


def _near(
    merge: MergeOperation, roots: np.ndarray, parent_ts: datetime | None
) -> tuple[np.ndarray, np.ndarray]:
    """The edges of the objects of `roots` near the points of `merge`, and a mask over
    them, the active."""
    edges = merge.edges_near(roots, parent_ts)
    return edges, active_pairs(merge.cg, edges, parent_ts)


def activated_in_order(
    cg: ChunkedGraph,
    merges: Sequence[MergeOperation],
    parent_ts: datetime | None = None,
) -> list[Activated]:
    """
    The edges each of `merges` makes active when they are one edit, in their order: what
    `merge_preprocess` finds were those before it made. What they activated is active for
    it, a fake edge too where that lies in its box; a side of it is whatever they joined.
    """
    asked = np.concatenate([merge.added_edges.ravel() for merge in merges])
    roots = unique(cg.get_roots(asked, assert_roots=True, time_stamp=parent_ts))
    found = together(*(partial(_near, merge, roots, parent_ts) for merge in merges))
    result, before = [], types.empty_2d
    for merge, (edges, active) in zip(merges, found):
        active = active | in2d_either_way(edges, before)
        box = normalize_bounding_box(cg.meta, merge.box, bbox_is_coordinate=True)
        inside = mask_nodes_by_bounding_box(cg.meta, before.ravel(), box)
        inside = inside.reshape(-1, 2).all(axis=1)
        pair = merge.added_edges
        edges = inactive_between(edges, active, pair.ravel(), joined=before[inside])
        fake = len(edges) == 0
        result.append(Activated(pair if fake else edges, fake))
        before = np.concatenate([before, result[-1].edges])
    return result
