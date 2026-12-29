"""
Where damaged trees' own rows say their parents are wrong: the nodes an edit left apart
over the children of one node, told by the cx edges a supervoxel edge stands behind, and
the supervoxels a replaced level 2 node lists that live trees hold already. Both are read
from storage alone; what they find, `rebuild.py` states as corrections of storage.
"""

from dataclasses import replace
from typing import NamedTuple

import numpy as np
from kvdbclient.id_arrays import isin, setdiff1d, unique

from ... import basetypes
from ... import types
from ...chunks.hierarchy import get_chunk_coords_over
from ...edges.utils import listing_index
from .check import PATH, Tree, listed_root, live, own_groups, settled
from .proof import backed

NODE_ID = basetypes.NODE_ID


def held_elsewhere(cg, stale: np.ndarray, parent_ts) -> tuple[np.ndarray, np.ndarray]:
    """
    Of `stale`, replaced level 2 nodes, those each of whose supervoxels a live tree holds
    under another node; and rows of any other and a supervoxel of its held so. A node made
    anew over such a supervoxel would hold it a second time.
    """
    if stale.size == 0:
        return stale, types.empty_2d
    svs, holders = listing_index(cg.get_children(stale))

    def taken_now() -> np.ndarray:
        parents = cg.get_parents(svs, time_stamp=parent_ts, fail_to_zero=True)
        parents = np.asarray(parents, dtype=NODE_ID)
        now = unique(parents[parents != 0])
        held = now[live(cg, listed_root(cg, now, parent_ts), parent_ts)]
        return isin(parents, held) & (parents != holders)

    taken = settled(cg, svs, taken_now, parent_ts)
    gone = setdiff1d(stale, holders[~taken])
    rows = np.column_stack([holders, svs])[taken & ~isin(holders, gone)]
    return gone, rows


class _Parents:
    """
    The parent of each node of a tree, by index, as the edges `share` took in so far put
    it: `up`, by the node's own cell, or another where one was given it, each read through
    `into`, a node given up by the one that took its children.
    """

    def __init__(self, tree: Tree, up: np.ndarray) -> None:
        self._layers, self._up = tree.layers, up
        # A parent's children are those of its list whose own cells say so.
        rows = unique(tree.lists, axis=0)
        self._rows = rows[up[rows[:, 1]] == rows[:, 0]]
        self._size = np.bincount(self._rows[:, 0], minlength=tree.nodes.size)
        self._given: dict[int, int] = {}
        self.into: dict[int, int] = {}

    def _now(self, node: int) -> int:
        """The node that has the children `node` had."""
        while node in self.into:
            node = self.into[node]
        return node

    def over(self, node: int) -> int:
        """The parent of `node` now."""
        return self._now(self._given.get(node, int(self._up[node])))

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """For each node, the one that has its children now, and its parent now."""
        into, up = np.arange(self._up.size), self._up.copy()
        for gone in self.into:
            into[gone] = self._now(gone)
        up[list(self._given)] = list(self._given.values())
        return into, np.where(up >= 0, into[up], -1)

    def _by_layer(self, *nodes: int) -> list[int]:
        return sorted(nodes, key=lambda node: self._layers[node])

    def share(self, layer: int, one: int, other: int) -> None:
        """Bring the ends of a cx edge at `layer`, `one` and `other` or the highest over
        each no higher than it, under one parent: of two parents the lower keeps its end
        and takes the other's, and hangs from the higher."""
        ends = []
        for end in map(self._now, (one, other)):
            while self._layers[self.over(end)] <= layer:
                end = self.over(end)
            ends.append(end)
        if ends[0] == ends[1]:
            return
        low, high = self._by_layer(*map(self.over, ends))
        if self._layers[low] < self._layers[high]:
            self._given[ends[0] if self.over(ends[0]) == high else ends[1]] = low
        self._meet(low, high)

    def _meet(self, low: int, high: int) -> None:
        """Bring `low` and `high` into one line of parents: two of one layer are one node,
        the one with more children taking the other's, and a lower one hangs from a higher
        that would be passed over; and so with what each hung from, up to the first node
        over both."""
        while low != high:
            low, high = self._by_layer(low, high)
            over = self.over(low), self.over(high)
            if self._layers[low] == self._layers[high]:
                gone, kept = sorted((low, high), key=lambda at: (self._size[at], at))
                self.into[gone] = kept
                self._size[kept] += self._size[gone]
                if min(over) < 0:
                    # Two roots: nothing is over one object's.
                    return
                low, high = self._by_layer(*over)
                self._given[kept] = low
            elif self._layers[over[0]] <= self._layers[high]:
                low = over[0]
            else:
                self._given[low] = high
                low, high = high, over[0]

    def taken(self) -> dict[int, int]:
        """Each node whose parent is another than its own cell says, with that one."""
        left = self._rows[isin(self._rows[:, 0], list(self.into)), 1]
        children = {*left.tolist(), *self._given} - self.into.keys()
        over = {child: self.over(child) for child in sorted(children)}
        return {child: at for child, at in over.items() if at != self._up[child]}


def _part_at(cg, nodes: np.ndarray, layers: np.ndarray) -> np.ndarray:
    """Whether the chunks of the two nodes of each row of `nodes`, none above its layer in
    `layers`, part there and share the one over them, as those of the ends of a cx edge
    at that layer do."""
    one, other = (
        get_chunk_coords_over(cg.meta, coords, own, layers)
        for own, coords in map(cg.get_chunk_layers_and_coordinates, nodes.T)
    )
    fanout = cg.meta.graph_config.FANOUT
    return (one != other).any(axis=1) & (one // fanout == other // fanout).all(axis=1)


def _parted(cg, tree: Tree, by_own: Tree, parents: _Parents, parent_ts) -> np.ndarray:
    """
    The cx edges of `tree` between two nodes that `parents` leaves under two parents, of
    one object or of two, each of which a supervoxel edge stands behind, whichever end
    holds it: rows of a layer and the two ends, each the highest node at or below it, the
    lowest layer first. What such an edge joins is one object, so the parents are wrong.
    """
    inside = tree.partner_at >= 0
    layer = tree.cx_layer[inside].astype(np.int64)
    stored = [by_own.lift(at[inside], layer) for at in (tree.cx_node, tree.partner_at)]
    into, up = parents.arrays()
    now = replace(tree, up=up)
    ends = [now.lift(into[at], layer) for at in stored]
    over = np.column_stack([now.climb(at, layer + 1) for at in ends])
    tops = np.column_stack([by_own.climb(at, cg.meta.layer_count) for at in stored])
    rows = (over[:, 0] != over[:, 1]) & (tops >= 0).all(axis=1)
    # Only below a path node was each child's parent cell read.
    rows &= (tree.kind[over] == PATH).all(axis=1)
    edges = unique(np.column_stack([layer, *ends, *stored])[rows], axis=0)
    # Each edge once, its lower end first.
    back = edges[:, 1] > edges[:, 2]
    edges[back] = edges[back][:, [0, 2, 1, 4, 3]]
    edges = unique(edges, axis=0)
    # A supervoxel edge joins its ends' nodes at the one layer their chunks part at.
    edges = edges[_part_at(cg, tree.nodes[edges[:, 3:]], edges[:, 0])]
    asked, at = unique(edges[:, [0, 3, 4]], axis=0, return_inverse=True)
    layer, node, partner = asked.T
    asked = [tree.nodes[node], layer.astype(NODE_ID), tree.nodes[partner]]
    joined = backed(cg, np.column_stack(asked), parent_ts)
    return unique(edges[joined[at.reshape(-1)], :3], axis=0)


class Rejoined(NamedTuple):
    """A tree with each child its own rows show under a wrong parent put under the right
    one; those children, by ID, with the parent that takes each; and, by index, each
    parent left with no child, still in the tree, with the one that took them."""

    tree: Tree
    moved: dict[int, int]
    emptied: dict[int, int]

    def _holding(self, gone: np.ndarray) -> np.ndarray:
        """Whether each node holds any supervoxel, none of `gone`, level 2 nodes, holding
        one: a node above level 2 does when a child that names it as its parent does."""
        tree = self.tree
        named = tree.find(tree.own[tree.lists[:, 1]]) == tree.lists[:, 0]
        rows = tree.lists[named]
        # Only below a path node was each child's parent cell read.
        holding = ((tree.layers == 2) | (tree.kind != PATH)) & ~tree.marked(gone)
        for layer in unique(tree.layers[tree.layers > 2]):
            up = rows[tree.layers[rows[:, 0]] == layer]
            holding[up[holding[up[:, 1]], 0]] = True
        return holding

    def one_group(self, parent: int, gone: np.ndarray) -> bool:
        """Whether the children `parent`, an index, lists are one group at most, an
        emptied one's cx edges those of the node that took its own; asked of an emptied
        `parent`, of the children that node lists. One that holds nothing once the level 2
        nodes `gone` are dropped is in no group."""
        tree, into = self.tree, np.arange(self.tree.nodes.size)
        into[list(self.emptied)] = list(self.emptied.values())
        partner_at = np.where(tree.partner_at >= 0, into[tree.partner_at], -1)
        tree = replace(
            tree, up=_own_up(tree), cx_node=into[tree.cx_node], partner_at=partner_at
        )
        return len(own_groups(tree, int(into[parent]), self._holding(gone))) < 2


def _own_up(tree: Tree) -> np.ndarray:
    """The parent of each node by its own cell, by index, where that was read, else the
    one that lists it; -1 for one outside the tree, or not above the node."""
    up = np.where(tree.parent_read, tree.find(tree.own), tree.up)
    return np.where(tree.layers[up] > tree.layers, up, -1)


def rejoined(cg, tree: Tree, parent_ts) -> Rejoined:
    """`tree` read by each child's own parent cell, its parted children rejoined, until
    no edge is parted: a node that goes under a lower parent can part from another."""
    by_own = replace(tree, up=_own_up(tree))
    parents = _Parents(tree, by_own.up)
    while len(parted := _parted(cg, tree, by_own, parents, parent_ts)):
        for layer, one, other in parted.tolist():
            parents.share(layer, one, other)
    takes = parents.taken()
    if not takes and not parents.into:
        return Rejoined(tree, {}, {})
    child = np.array(list(takes), dtype=np.int64)
    parent = np.array(list(takes.values()), dtype=np.int64)
    own = tree.own.copy()
    own[child] = tree.nodes[parent]
    # A child leaves the list its own cell named, and stays wrong in any other.
    left = isin(tree.lists[:, 1], child)
    left &= by_own.up[tree.lists[:, 1]] == tree.lists[:, 0]
    lists = np.concatenate([tree.lists[~left], np.column_stack([parent, child])])
    lists = unique(lists, axis=0)
    moved = dict(zip(tree.nodes[child].tolist(), tree.nodes[parent].tolist()))
    into, _ = parents.arrays()
    emptied = {at: int(into[at]) for at in parents.into}
    return Rejoined(replace(tree, own=own, lists=lists), moved, emptied)
