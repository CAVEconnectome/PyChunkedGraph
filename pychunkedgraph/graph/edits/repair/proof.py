"""
Whether supervoxel edges back a cx edge: the false-edge test, the proof that no
supervoxel edge joins two sides, and the edit's answer to what resolution cannot replace.
"""

import datetime
from contextlib import suppress
from typing import Iterator

import numpy as np
from kvdbclient.overlap import Begun

from .... import get_logger
from ... import basetypes
from ... import types
from ...cache import added_pairs, beside, new_nodes
from ...edges.stale import Unresolved, UnresolvedFn
from ...edges.stale import _joined, _lines
from ...edges.utils import active_pairs, both_ways, cx_rows, edge_file_pairs
from ...edges.utils import in2d, in2d_either_way, sole_listers
from ...utils import find_sorted

from .exceptions import DamagedHierarchy
from .records import UNRESOLVED, Damage, Finding

logger = get_logger(__name__)
NODE_ID = basetypes.NODE_ID


# The chunks of a proof's first read; each read after it takes twice as many.
_FIRST_BATCH = 16


def _edge_pairs(cg, nodes: np.ndarray, parent_ts) -> dict[int, np.ndarray]:
    """
    The supervoxel cross edges of each of `nodes` from its chunk's edges as of
    `parent_ts`, active or not, at every layer, one read for all of them; then each pair
    the open edit adds with an end among the node's supervoxels, that end first, since
    storage does not hold those.
    """
    return edge_file_pairs(cg, nodes, parent_ts, added=both_ways(added_pairs(cg)))


def _level2_under(cg, nodes: np.ndarray) -> np.ndarray:
    """
    Every level 2 node under `nodes`, and those of them at level 2, by the children each
    lists, a level a pass; each once, sorted.
    """
    return np.unique(cg.get_l2children(nodes, include_level2=True))


def _near(cg, level2: np.ndarray, others: np.ndarray) -> np.ndarray:
    """
    Those of the level 2 nodes `level2` in a chunk within one, on every axis, of a chunk
    of the level 2 nodes `others`, those in a chunk of `others` first. It rests on one
    fact: every edge of a chunk's edge file joins supervoxels of one chunk or of two that
    share a face.
    """
    if level2.size == 0 or others.size == 0:
        return types.empty_1d
    mine = cg.get_chunk_coordinates_multiple(level2)
    theirs = np.unique(cg.get_chunk_coordinates_multiple(others), axis=0)
    # Every offset of at most one on each axis, the chunk itself included.
    steps = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    around = (theirs[:, None] + steps).reshape(-1, 3)
    every = np.concatenate([mine, theirs, around])
    _, chunk = np.unique(every, axis=0, return_inverse=True)
    split_at = [len(mine), len(mine) + len(theirs)]
    mine_at, theirs_at, around_at = np.split(chunk.reshape(-1), split_at)
    # A chunk's distance from `others`: 0 in one of their chunks, 1 beside one, 2 beyond.
    beside = np.where(np.isin(mine_at, around_at), 1, 2)
    distance = np.where(np.isin(mine_at, theirs_at), 0, beside)
    order = np.argsort(distance, kind="stable")
    return level2[order[distance[order] < 2]]


def _edited(cg, level2: np.ndarray, parent_ts) -> np.ndarray:
    """
    Those of the level 2 nodes `level2` in a chunk whose row holds a pair edits made up to
    `parent_ts`, from one read of their chunks' rows, or in the chunk of an end of a pair
    the open edit adds.
    """
    if level2.size == 0:
        return types.empty_1d
    chunks = cg.get_chunk_ids_from_node_ids(level2)
    rows = cg.get_edges_from_edits(np.unique(chunks), parent_ts)
    held = [chunk for chunk, edges in rows.items() if edges.get_pairs().size]
    stored = np.isin(chunks, np.array(held, dtype=basetypes.NODE_ID))
    mine = cg.get_chunk_coordinates_multiple(level2)
    ends = cg.get_chunk_coordinates_multiple(added_pairs(cg).ravel())
    _, chunk = np.unique(np.concatenate([mine, ends]), axis=0, return_inverse=True)
    chunk = chunk.reshape(-1)
    added = np.isin(chunk[: len(mine)], chunk[len(mine) :])
    return level2[stored | added]


def _batches(
    cg, level2: np.ndarray, others: np.ndarray, parent_ts
) -> Iterator[np.ndarray]:
    """
    The level 2 nodes of `level2` a proof reads against the level 2 nodes `others`, a
    read at a time: those `_near` them by whole chunks, nearest first, `_FIRST_BATCH`
    chunks and then twice as many each read, then those of the rest `_edited` returns.
    """
    slab = _near(cg, level2, others)
    chunks = cg.get_chunk_ids_from_node_ids(slab)
    _, first, inverse = np.unique(chunks, return_index=True, return_inverse=True)
    # Each slab node's chunk by its place in the slab's order, nearest first.
    rank = np.argsort(np.argsort(first))[inverse.reshape(-1)]
    start, size = 0, _FIRST_BATCH
    while start < first.size:
        yield slab[(rank >= start) & (rank < start + size)]
        start, size = start + size, 2 * size
    edited = _edited(cg, level2[~np.isin(level2, slab)], parent_ts)
    if edited.size:
        yield edited


def _far_ends(
    cg, level2: np.ndarray, others: np.ndarray, parent_ts
) -> Iterator[np.ndarray | None]:
    """
    The far ends of the supervoxel edges of the level 2 nodes `level2` that can reach the
    level 2 nodes `others`, a batch for each read of `_batches`: every pair `_edge_pairs`
    gives for its nodes. A batch is None, undecided, when `_edge_pairs` raises
    `ValueError`, as on a supervoxel two level 2 nodes list.
    """
    for batch in _batches(cg, level2, others, parent_ts):
        try:
            pairs = _edge_pairs(cg, batch, parent_ts)
        except ValueError:
            yield None
        else:
            far = [types.empty_1d, *[each[:, 1] for each in pairs.values()]]
            yield np.concatenate(far).astype(basetypes.NODE_ID)


def _none_joined(
    cg, batches: Iterator[np.ndarray | None], onto: np.ndarray, parent_ts
) -> bool:
    """
    Whether no far end of `batches` lies under one of `onto`, read a batch at a time:
    reading stops at the first batch with one that does, and at a None batch, undecided.
    """
    for far in batches:
        if far is None or _joined(cg, far, onto, parent_ts).any():
            return False
    return True


def _reads(one: np.ndarray, other: np.ndarray) -> bool:
    """Whether a proof reads the side `one`, level 2 nodes, against the side `other`: the
    side with fewer of them, `one` on a tie."""
    return one.size <= other.size


def _unjoined(cg, node: int, partners: np.ndarray, parent_ts) -> np.ndarray:
    """
    Those of `partners`, replaced or live, that no supervoxel edge joins to `node`: such
    a cx edge is proved false, whatever any cx edges say. Every edge joining two subtrees
    is among the cross edges of either one's level 2 nodes, so the side with fewer of
    them, `node`'s on a tie, is read; a reader `ValueError` is undecided. A partner the
    open edit made has no stored time and is read as the edit leaves it, and a read stops
    once each partner it serves has a joining end.
    """
    mine = _level2_under(cg, np.array([node]))
    sides = [_level2_under(cg, np.array([partner])) for partner in partners]
    mine_read = [_reads(mine, theirs) for theirs in sides]
    made = np.isin(partners, new_nodes(cg))
    # The partners the read of `node`'s side serves that no batch read so far joins.
    waiting = {index for index, read in enumerate(mine_read) if read}
    if waiting:
        larger = [sides[index] for index in waiting]
        union = np.unique(np.concatenate([types.empty_1d, *larger]))
        for far in _far_ends(cg, mine, union, parent_ts):
            if far is None:
                waiting = set()
                break
            waiting = {
                index
                for index in waiting
                if not _joined(
                    cg,
                    far,
                    np.array([partners[index]], dtype=basetypes.NODE_ID),
                    parent_ts,
                    replaced=not made[index],
                ).any()
            }
            if not waiting:
                break
    onto = np.array([node], dtype=basetypes.NODE_ID)
    apart = []
    for index, partner in enumerate(partners):
        if mine_read[index]:
            proved = index in waiting
        else:
            proved = _apart_level2(cg, sides[index], mine, onto, parent_ts)
        if proved:
            apart.append(partner)
    return np.array(apart, dtype=basetypes.NODE_ID)


def _apart_level2(
    cg, one: np.ndarray, other: np.ndarray, onto: np.ndarray, parent_ts
) -> bool:
    """
    Whether no far end of the supervoxel edges of the level 2 nodes `one` that can reach
    the level 2 nodes `other` lies under one of `onto`, the nodes over `other`: `one` is
    read up to its first joining edge. A reader `ValueError` is undecided, and not apart.
    """
    return _none_joined(cg, _far_ends(cg, one, other, parent_ts), onto, parent_ts)


def _apart(cg, nodes: np.ndarray, others: np.ndarray, parent_ts) -> bool:
    """
    Whether no supervoxel edge joins a level 2 node under `nodes` to one under `others`,
    all live: the side with fewer level 2 nodes, `nodes` on a tie, is read, up to its
    first joining edge. A reader `ValueError` is undecided, and not apart.
    """
    one, other = _level2_under(cg, nodes), _level2_under(cg, others)
    if _reads(one, other):
        return _apart_level2(cg, one, other, others, parent_ts)
    return _apart_level2(cg, other, one, nodes, parent_ts)


class Evidence:
    """
    The supervoxel edges that count for level 2 nodes in one edit, each node's worked out
    once: its chunk's edges active at `time_stamp`, and the pairs the open edit adds,
    which storage does not hold yet, less `removed`, the pairs the edit cuts. None of them
    depends on what the edit states after its pairs, so they can be worked out beside it.
    """

    def __init__(
        self, cg, time_stamp: datetime.datetime | None, removed: np.ndarray
    ) -> None:
        self.time_stamp = time_stamp
        self._cg = cg
        self._removed = np.asarray(removed, dtype=basetypes.NODE_ID).reshape(-1, 2)
        self._pairs: dict[int, np.ndarray] = {}
        self._begun: list[tuple[set[int], Begun]] = []

    def given(self, pairs: dict[int, np.ndarray]) -> None:
        """Take `pairs`, by node, as those counted of it, its own supervoxel first: a
        caller that has read a node's active pairs already."""
        self._pairs.update(pairs)

    def begin(self, nodes: np.ndarray) -> Begun | None:
        """Work out those of `nodes` not begun yet beside the edit, for `of` to give; None
        when there is none."""
        begun = {node for held, _ in self._begun for node in held}
        new = set(np.asarray(nodes).tolist()) - begun
        if not new:
            return None
        asked = np.array(sorted(new), dtype=NODE_ID)
        self._begun.append((new, beside(self._cg, lambda: self._work_out(asked))))
        return self._begun[-1][1]

    def of(self, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Each of `nodes`, once for each of its pairs, and beside it the pair, its own
        supervoxel first: by the nodes' order, then the order its chunk's edges give.
        Raises `ListedTwice` when two of `nodes` list one supervoxel.
        """
        sole_listers(self._cg.get_children(nodes))
        for held, begun in self._begun:
            if held.intersection(nodes.tolist()) and not begun.done:
                # What it raises, if it is a node's asked here, is raised again below.
                with suppress(Exception):
                    begun.result()
        self._work_out(nodes)
        pairs = [self._pairs[node] for node in nodes.tolist()]
        holders = np.repeat(nodes, [len(one) for one in pairs])
        return holders, np.concatenate([types.empty_2d, *pairs]).astype(NODE_ID)

    def _work_out(self, nodes: np.ndarray) -> None:
        """The pairs counted of each of `nodes` not worked out yet, one climb for all."""
        cg = self._cg
        new = [node for node in np.asarray(nodes).tolist() if node not in self._pairs]
        if not new:
            return
        owns = _edge_pairs(cg, np.array(new, dtype=NODE_ID), self.time_stamp)
        holders = np.repeat(np.arange(len(new)), [len(owns[node]) for node in new])
        pairs = np.concatenate([types.empty_2d, *(owns[node] for node in new)])
        pairs = pairs.astype(NODE_ID)
        left = ~in2d_either_way(pairs, self._removed)
        pairs, holders = pairs[left], holders[left]
        added = np.asarray(added_pairs(cg), dtype=NODE_ID).reshape(-1, 2)
        counted = active_pairs(cg, pairs, self.time_stamp, stored=True)
        counted |= in2d(pairs, both_ways(added))
        ends = np.searchsorted(holders[counted], np.arange(len(new) + 1))
        for node, pairs_ in zip(new, np.split(pairs[counted], ends[1:-1])):
            self._pairs[node] = pairs_


def unbacked(
    cg,
    nodes: np.ndarray,
    layers: np.ndarray,
    partners: np.ndarray,
    evidence: Evidence,
) -> list[Finding]:
    """
    For cx edges given in step, each a level 2 node of `nodes`, a layer of `layers` and a
    cx partner of `partners`: one `NO_SUPERVOXEL_EDGE` finding at each node and layer
    holding the node and its partners there that no supervoxel edge `evidence` counts for
    the node at that layer leads to, under it at any depth. The gate's
    `no_supervoxel_edge` and the rebuild's layer 2 pass both ask it.
    """
    nodes = np.asarray(nodes, dtype=basetypes.NODE_ID)
    layers, partners = np.asarray(layers), np.asarray(partners, dtype=basetypes.NODE_ID)
    if nodes.size == 0:
        return []
    holders, pairs = evidence.of(np.unique(nodes))
    cx = (nodes, layers, partners)
    backed = _led_to(cg, holders, pairs, cx, evidence.time_stamp)
    found = []
    for node in np.unique(nodes[~backed]):
        lost = ~backed & (nodes == node)
        for layer in np.unique(layers[lost]):
            there = partners[lost & (layers == layer)]
            found.append(Finding(Damage.NO_SUPERVOXEL_EDGE, layer, [node, *there]))
    return found


def refuse_left_out(found: dict[int, np.ndarray], parent_ts) -> None:
    """
    Fail an edit on the edges `left_out` `found` at the level 2 nodes it makes anew: their
    cx edges come from the active pairs alone, so these would go with none of their pairs
    cut. Each is stated on stored nodes, the far one and the one the edit replaces.
    """
    if found:
        raise DamagedHierarchy.of(
            "level 2 nodes the edit replaces sit apart from nodes that still hold them,"
            f" by a node replaced since, at layers {sorted(found)}; {parent_ts}",
            [
                Finding(Damage.PARTNER_APART, layer, rows.ravel())
                for layer, rows in found.items()
            ],
        )


def _led_to(
    cg,
    holders: np.ndarray,
    pairs: np.ndarray,
    cx: tuple[np.ndarray, np.ndarray, np.ndarray],
    time_stamp: datetime.datetime | None,
) -> np.ndarray:
    """
    Whether each cx edge of `cx`, its node, layer and cx partner in step, has one of its
    node's supervoxel edges at its layer leading to its partner: one of `pairs`, each of
    the node in step in `holders`, whose far end lies under the partner as the edit's own
    parents put it. One climb for all: every far end's, to the highest partner's layer.
    The cell form: `ChunkedGraph.get_cross_chunk_edges`.
    """
    nodes, layers, partners = cx
    held, asked = np.unique(holders), np.unique(partners)
    ends, at = np.unique(pairs[:, 1], return_inverse=True)
    lines = _lines(cg, ends, cg.get_chunk_layers(asked).max(), time_stamp)
    # The partners each pair's far end lies under, by place in `asked`, a row a step up.
    over = find_sorted(asked, lines.ravel()).reshape(lines.shape)[:, at]
    step, pair = np.nonzero(over >= 0)

    def as_number(node_at, layer, partner_at) -> np.ndarray:
        return (node_at * cg.meta.layer_count + layer) * asked.size + partner_at

    pair_layers = cg.get_cross_chunk_edges_layer(pairs)
    led = as_number(
        np.searchsorted(held, holders)[pair], pair_layers[pair], over[step, pair]
    )
    node_at = find_sorted(held, nodes)
    numbers = as_number(node_at, layers.astype(int), np.searchsorted(asked, partners))
    return (node_at >= 0) & np.isin(numbers, led)


def unresolved_damage(cg, parent_ts, warn: bool = False) -> UnresolvedFn:
    """
    What stale resolution's unreplaced cx partners mean to an edit: they raise as
    damage, or with `warn`, the upgrade's case, are logged, but where no child records
    an edge, which always raises.
    """

    def unresolved(
        node: int, layer: int, why: Unresolved, lost: np.ndarray, unpaired: np.ndarray
    ) -> None:
        del unpaired
        # `PARTNER_APART` holds the node beside each of its cx partners.
        nodes = (
            cx_rows(node, lost).ravel() if why is Unresolved.APART else [node, *lost]
        )
        found = [Finding(UNRESOLVED[why], layer, nodes)]
        if why is Unresolved.NO_CHILD_EDGE:
            raise DamagedHierarchy(
                f"Edge not found: {node} has no child with an edge at layer"
                f" {layer} in place of {lost}; {parent_ts}",
                found,
            )
        if why is Unresolved.NO_SUPERVOXEL_EDGE:
            what = f"{node} has no supervoxel edge at layer {layer} to {lost.tolist()}"
        elif why is Unresolved.APART:
            what = f"{node} sits apart above layer {layer} from {lost.tolist()}"
        else:
            what = f"{node} names no node at layer {layer} in place of {lost.tolist()}"
        what = f"{what}; {parent_ts}"
        if warn:
            logger.warning(f"Edge not found: {what}")
            return
        raise DamagedHierarchy(f"Edge not found: {what}", found)

    return unresolved
