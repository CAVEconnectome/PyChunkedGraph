"""
The check of a rebuilt tree along a path, run by an edit after its rebuild and its own
checks.

The tree under the edit's new roots is walked, a level a pass, into one `Tree`, each
node classed by the path of its seeds: path, the seeds and their ancestors; frontier, a
child a path node lists; deep, the rest. Path and frontier nodes are read and judged
whole; a deep node only for the cx layers through which its damage can spread into the
path, and for every cx cell the edit wrote, whatever its class. A deep node is read only
in the shell of its frontier chunk, the level 2 chunks within `SHELL` of a face, or when
a path or frontier node lists it; a fill then reaches the nodes the walk skipped that a
kept row names. The gate of an edit that only joins leaves the shell out: an edge there
goes against what such an edit made only where that left two frontier nodes further apart
than it found them, `_put_apart`. A level is one read, whose rows the client's read cache
keeps for the rest of the edit. With no path every node is a path node, and the tree is
read and judged whole. A repair reads the stored trees the same way, `judge_stored`, along
the path of the damage. Each rule is one function over the tree's arrays. A breach is a
`Finding`; `judge` returns them all, and `damaged` states them as the one failure the edit
raises.
No stale cx partner is resolved: one the edit's own record calls stale is left as it is.
"""

from dataclasses import dataclass, replace
from datetime import datetime
from functools import partial
from typing import Callable, Iterable

import numpy as np

from ... import attributes
from ... import basetypes
from ... import get_valid_timestamp
from ... import types

from kvdbclient.id_arrays import (
    find_sorted,
    intersect1d,
    isin,
    setdiff1d,
    union1d,
    unique,
)
from kvdbclient.rows import NewestCells

from ...cache import CHILD, CROSS, PARENT
from ...cache import Rows, forget, new_nodes, newest_cells, stated_cx
from ...cache import written_rows
from ...chunks.hierarchy import get_chunk_coords_over
from ...edges.stale import Staleness, Unreplaced, Unresolved
from ...edges.stale import get_latest_edges_wrapper
from ...edges.stale import _holds_none, get_ancestors, get_new_nodes, get_stale_nodes
from ...edges.stale import resolve_names
from ...edges.utils import both_ways, cx_columns, cx_rows, flat, in2d
from ...exceptions import ListedTwice, LockingError
from ...utils import flatgraph

from ..edits import EditFacts
from ..utils import _reaching
from .exceptions import DamagedHierarchy
from .proof import Evidence, _unjoined, backed, joining, unbacked
from .records import UNRESOLVED, Damage, Finding

NODE_ID = basetypes.NODE_ID
_PARENT = attributes.Hierarchy.Parent
_CHILD = attributes.Hierarchy.Child
_NEW_PARENT = attributes.Hierarchy.NewParent
_CROSS_EDGES = attributes.Connectivity.CrossChunkEdge

#: A node's class in a tree read along a path: a seed or an ancestor of one; a child a
#: path node lists; any other node.
PATH, FRONTIER, DEEP = 0, 1, 2


@dataclass(frozen=True)
class Writes:
    """The cells the open edit writes, sorted by the table's columns."""

    #: The nodes with a written children cell, and the children each lists, in step.
    listing_parents: np.ndarray
    lists: list[np.ndarray]
    #: Every child those cells list, laid end to end, and beside each the node whose
    #: cell lists it.
    listed: np.ndarray
    owners: np.ndarray
    #: One row for each written cx edge cell: its node and its layer.
    cx_cells: np.ndarray
    #: One row for each cx partner a written cx edge cell holds: the cell's node, its
    #: layer and the partner.
    cx_named: np.ndarray


def _unchanged(before: Rows, key: tuple[int, object], column, value) -> bool:
    """Whether `before` holds `value` at `key`, a node and time stamp, and `column`."""
    row = before.get(key)
    if row is None or column not in row:
        return False
    return np.array_equal(np.asarray(row[column]), np.asarray(value))


def write_set(cg, before: Rows) -> Writes:
    """
    The cells `CreateParentNodes.run` changed, by column: each cell `written_rows` gives
    for the edit open on `cg` that `before`, the edit's cells as `run` started, holds
    no cell at by node, time stamp and column, or holds another value at, arrays
    compared by value.
    """
    cx_edge_columns = set(cg.meta.cross_edge_columns)
    listing_parents, lists, cx_cells = [], [], []
    partner_cells = []
    for key, row in written_rows(cg).items():
        node = key[0]
        for column, value in row.items():
            if _unchanged(before, key, column, value):
                continue
            if column == _CHILD:
                listing_parents.append(node)
                lists.append(np.asarray(value, dtype=NODE_ID))
            elif column in cx_edge_columns:
                cx_cells.append((node, column.index))
                partners = np.asarray(value, dtype=NODE_ID).reshape(-1, 2)[:, 1]
                partner_cells.append((node, column.index, partners))
    nodes, layers, partners = cx_columns(partner_cells)
    listing_parents = np.array(listing_parents, dtype=NODE_ID)
    listed, owners = flat(lists, listing_parents)
    return Writes(
        listing_parents=listing_parents,
        lists=lists,
        listed=listed,
        owners=owners,
        cx_cells=np.array(cx_cells, dtype=NODE_ID).reshape(-1, 2),
        cx_named=np.column_stack([nodes, layers.astype(NODE_ID), partners]),
    )


def misplaced(cg, parents: np.ndarray, children: np.ndarray) -> np.ndarray:
    """
    Whether each of `children` sits at or above the layer of its parent in `parents`, or
    outside its chunk: a child's chunk, a supervoxel's on level 2's grid, divided by the
    fanout once for each layer between the two, is its parent's.
    """
    if len(children) == 0:
        return np.zeros(0, dtype=bool)
    parent_layers, parent_chunks = cg.get_chunk_layers_and_coordinates(parents)
    child_layers, child_chunks = cg.get_chunk_layers_and_coordinates(children)
    lifted = get_chunk_coords_over(cg.meta, child_chunks, child_layers, parent_layers)
    return (child_layers >= parent_layers) | (lifted != parent_chunks).any(axis=1)


def _read_level(
    cg,
    nodes: np.ndarray,
    columns: tuple[attributes._Attribute | attributes._AttributeArray, ...],
    end_time: datetime,
    lowest: int = CROSS,
    stored: bool = False,
) -> NewestCells:
    """
    Each of `nodes`' newest cells of `columns` at `end_time` as the edit open on `cg`
    leaves them, by `newest_cells`: one keyed read of storage, the cx edge columns at
    layer `lowest` and above with the others, for the nodes the edit leaves there; of the
    cells the edit states only those columns, its cx edge cells at every layer, for
    `read_tree` to drop. With `stored` the edit's are left out. No read when no column is
    asked.
    """
    return newest_cells(
        cg, nodes, columns, time_stamp=end_time, lowest=lowest, stored=stored
    )


@dataclass(frozen=True)
class Tree:
    """
    Every node `read_tree` entered under an edit's new roots as the edit leaves it, a
    shut node holding no stored row. `nodes` is sorted and holds no node twice; every
    index below points into it, and -1 stands for none.

    A rule sees a deep node only through one of three views: `judged()` for nodes,
    `spreading()` for cx rows, and `lists` for listers, the parents listing a child. A
    rule added later picks its view here.
    """

    #: Each node's id and its layer.
    nodes: np.ndarray
    layers: np.ndarray
    #: Each node's class: `PATH`, `FRONTIER` or `DEEP`.
    kind: np.ndarray
    #: Whether each node's parent cell was read: true for a path or frontier node,
    #: false for a deep node.
    parent_read: np.ndarray
    #: Each deep node's frontier layer `f`, its frontier ancestor's layer, from which
    #: the partner rules judge its cx edges; 0 for a path or frontier node, which they
    #: judge whole, and above every layer for a deep node under no frontier node.
    spread_from: np.ndarray
    #: Each node's lowest cx layer kept: a deep node's `f`, or `f - 1` when a frontier
    #: node lists it, for `groups_apart` alone; 0 for a path or frontier node.
    needed: np.ndarray
    #: The index of the parent listing each node, -1 for a root.
    up: np.ndarray
    #: Each node's own stored parent where `parent_read`, 0 when it holds none; 0 where
    #: its parent cell is not read, which `misowned` never judges.
    own: np.ndarray
    #: One row for each cx partner in a node's cx edges at a layer: the index of the
    #: node, the layer, the cx partner, its index, -1 for a node outside the tree, and
    #: whether the edit wrote that cell.
    cx_node: np.ndarray
    cx_layer: np.ndarray
    cx_partner: np.ndarray
    partner_at: np.ndarray
    cx_written: np.ndarray
    #: The indices of the nodes a parent lists that the tree held already.
    again: np.ndarray
    #: One row for each child a parent lists, repeats included: the parent's index and
    #: the child's.
    lists: np.ndarray

    def find(self, ids: np.ndarray) -> np.ndarray:
        """The index of each of `ids` among the tree's nodes, -1 for one outside it."""
        return find_sorted(self.nodes, np.asarray(ids, dtype=NODE_ID))

    def beside_rows(self, cx: dict[int, np.ndarray]) -> "Tree":
        """This tree with the cx edges `cx`, by layer, beside its own, each a node and its
        partner: those of two nodes of the tree."""
        edges = np.concatenate([types.empty_2d, *cx.values()]).astype(NODE_ID)
        layer = np.repeat(list(cx), [len(rows) for rows in cx.values()])
        at = self.find(edges)
        inside = (at >= 0).all(axis=1)
        if not inside.any():
            return self
        edges, layer, at = edges[inside], layer[inside], at[inside]
        return replace(
            self,
            cx_node=np.append(self.cx_node, at[:, 0]),
            cx_layer=np.append(self.cx_layer, layer).astype(self.cx_layer.dtype),
            cx_partner=np.append(self.cx_partner, edges[:, 1]),
            partner_at=np.append(self.partner_at, at[:, 1]),
            cx_written=np.append(self.cx_written, np.zeros(len(at), dtype=bool)),
        )

    def judged(self) -> np.ndarray:
        """Whether each node is a path or frontier node, which every rule judges."""
        return self.kind != DEEP

    def spreading(self) -> np.ndarray:
        """
        Whether each cx row is one through which damage can spread into the path: every
        row of a path or frontier node, a deep node's at or above its frontier layer, and
        each of a cell the edit wrote, whatever its node's class.
        """
        return (self.cx_layer >= self.spread_from[self.cx_node]) | self.cx_written

    def climb(self, at: np.ndarray, floor) -> np.ndarray:
        """
        Each index of `at` moved to its first self-or-ancestor at layer `floor` or
        above, -1 where there is none. `floor` is one layer, or one for each index.
        """
        at = np.array(at, dtype=np.int64)
        while True:
            low = (at >= 0) & (self.layers[at] < floor)
            if not low.any():
                return at
            at[low] = self.up[at[low]]

    def lift(self, at: np.ndarray, ceiling) -> np.ndarray:
        """
        Each index of `at` moved to its highest self-or-ancestor at layer `ceiling` or
        below. `ceiling` is one layer, or one for each index; -1 stays -1.
        """
        at = np.array(at, dtype=np.int64)
        while True:
            ahead = self.up[at]
            low = (at >= 0) & (ahead >= 0) & (self.layers[ahead] <= ceiling)
            if not low.any():
                return at
            at[low] = ahead[low]

    def marked(self, ids: np.ndarray) -> np.ndarray:
        """Whether each of the tree's nodes is one of `ids`."""
        at = self.find(ids)
        mask = np.zeros(self.nodes.size, dtype=bool)
        mask[at[at >= 0]] = True
        return mask

    def misowned(self, rows: np.ndarray) -> np.ndarray:
        """
        Those of `rows`, each a parent's index and the index of a child it lists, whose
        child's parent cell was read and holds a stored parent other than that parent. A
        parent of -1 lists none, which only a child holding no stored parent matches. A
        row whose child's parent cell was not read is judged nowhere.
        """
        rows = rows[self.parent_read[rows[:, 1]]]
        parents = np.where(rows[:, 0] >= 0, self.nodes[rows[:, 0]], 0)
        return rows[parents != self.own[rows[:, 1]]]

    def children_of(self, at) -> np.ndarray:
        """The index of each child the parents at `at` list, repeats included."""
        return self.lists[isin(self.lists[:, 0], at), 1]

    def listing_parents_of(self, at) -> np.ndarray:
        """The index of each parent listing a child at `at`, repeats included."""
        return self.lists[isin(self.lists[:, 1], at), 0]


def level_cx(
    nodes: np.ndarray, cells: NewestCells
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    `cells`, the cx edge cells of `nodes`, a level's, as three columns in step, a row for
    each partner a cell holds, each once: the cell's node, its layer and the partner, the
    cells in the order given and each cell's partners ascending. One sort by cell and
    partner, so a cell holding a partner in two rows, the same edge stored twice, gives
    it once.
    """
    cell = np.repeat(np.arange(cells.row.size), cells.size // 2)
    partners = cells.values.reshape(-1, 2)[:, 1]
    order = np.lexsort((partners, cell))
    cell, partners = cell[order], partners[order]
    first = np.ones(cell.size, dtype=bool)
    first[1:] = (cell[1:] != cell[:-1]) | (partners[1:] != partners[:-1])
    cell = cell[first]
    return nodes[cells.row[cell]], cells.column[cell], partners[first]


def _classes(
    level: np.ndarray,
    path: np.ndarray | None,
    by_path: np.ndarray,
    parent_kind: np.ndarray,
    parent_layer: np.ndarray,
    parent_spread: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    The `kind`, `spread_from` and `needed` of each of `level`, a level's nodes, from
    the parent listing it first, its kind, layer and `spread_from` given in step: path
    when one of `path`, or every node when `path` is None; frontier when a path node
    lists it, one of `by_path`; else deep. A deep node a frontier node lists takes that
    node's layer as its frontier layer `f` and keeps its cx edges from `f - 1`; one a
    deep node lists takes that node's `f` for both.
    """
    kind = np.full(level.size, DEEP, dtype=np.int8)
    kind[isin(level, by_path)] = FRONTIER
    on_path = np.ones(level.size, dtype=bool) if path is None else isin(level, path)
    kind[on_path] = PATH
    under_frontier = parent_kind == FRONTIER
    spread_from = np.where(under_frontier, parent_layer, parent_spread).astype(np.int64)
    needed = np.where(under_frontier, parent_layer - 1, parent_spread).astype(np.int64)
    spread_from[kind != DEEP] = 0
    needed[kind != DEEP] = 0
    return kind, spread_from, needed


def _read_classes(
    cg,
    level: np.ndarray,
    layers: np.ndarray,
    kind: np.ndarray,
    end_time: datetime,
    stored: bool,
) -> NewestCells:
    """
    The cells of a level's nodes `read_tree` takes, by one `_read_level`, each node by
    its place in `level`: the cx edges, the children of a node above level 2, and the
    parent of a path or frontier node. A deep node's parent is judged nowhere, and what a
    level 2 node lists are supervoxels.
    """
    columns = (_PARENT, _CHILD, _CROSS_EDGES)
    cells = _read_level(cg, level, columns, end_time, stored=stored)
    left_out = (cells.column == PARENT) & (kind == DEEP)[cells.row]
    left_out |= (cells.column == CHILD) & (layers <= 2)[cells.row]
    return cells.picked(~left_out)


def read_tree(
    cg,
    roots: Iterable[int],
    path: Iterable[int] | None,
    time_stamp: datetime | None = None,
    writes: Writes | None = None,
    *,
    near: bool = False,
    ahead: "_Walk | None" = None,
    judged: Staleness | None = None,
) -> Tree:
    """
    The tree under `roots` as of `time_stamp` along `path`, seeds and their ancestors,
    walked a level a pass by `_Walk`: each node classed by `_classes` as its parents
    are, a root deep unless on `path`, so a tree no seed reaches is all deep and judged
    nowhere. A node is read whole by `_read_classes` when it is a path or frontier
    node, a path or frontier node lists it in the pass it enters, whatever class it
    was first given, it sits under no frontier node, or it lies in the shell,
    `_in_shell`; every other deep node is shut: it enters the tree with its listings,
    but holds no stored row and is never descended by the walk. After the walk the
    fill, `_Walk.fill`, is more passes of the same loop: each opens the shut nodes
    whose region holds a node the tree lacks that a kept row names, or that holds a
    cell the edit wrote, reading their Child cell alone, until none holds one.

    With `judged`, the record of an edit that only joins, the shell is left out, and
    `_Walk.placed`, which seeks live nodes alone, stands for the fill. Where that edit
    left two frontier nodes further apart than it found them, as damage can make it,
    `_put_apart`, all is read as without.

    A node listed again stays under the parent that listed it first, and keeps the
    class it was first given. Each pass's cx edges are laid out at once by `level_cx`,
    each cell's partners once, a deep node's below its `needed` dropped, the open
    edit's included, here alone, but for the cx cells of `writes`, those the edit
    wrote, `writes.cx_cells`, each kept and judged by every rule whatever its node's
    class, a shut node's included. With `path` None it is the whole-tree form: every
    node a path node, so every node is read whole, every rule judges every node, and
    `Tree.judged()` is the whole tree.

    With `near` the walk ends at the nodes the frontier lists: every deep node is shut
    and the fill opens none. `ahead`, a `walk_ahead` of the nodes an edit's path will
    list, stands for the walk below them when it is that walk, by `_Walk.takes`; when it
    is not, every node is read here.
    """
    end_time = get_valid_timestamp(time_stamp)
    if path is not None:
        path = unique(np.asarray(list(path), dtype=NODE_ID))
    cells = types.empty_2d if writes is None else writes.cx_cells
    written = frozenset((int(node), int(layer)) for node, layer in cells)
    walk = _Walk(cg, path, end_time, written, near=near, ahead=ahead, judged=judged)
    roots = unique(np.array(list(roots), dtype=NODE_ID))
    kind, spread_from, needed = _classes(
        roots,
        path,
        types.empty_1d,
        np.full(roots.size, DEEP),
        np.zeros(roots.size, dtype=np.int64),
        np.full(roots.size, walk.nowhere, dtype=np.int64),
    )
    whole = walk.enter(
        _Level(roots, kind, spread_from, needed),
        np.zeros(roots.size, dtype=NODE_ID),
        np.zeros(roots.size, dtype=bool),
    )
    walk.go(whole)
    if ahead is not None:
        if not walk.takes(ahead):
            named = dict(near=near, judged=judged)
            return read_tree(cg, roots, path, time_stamp, writes, **named)
        walk.join(ahead)
    if judged is None:
        while (opened := walk.fill()).nodes.size:
            walk.go(_Level.none(), opened)
        return walk.tree()
    tree = walk.tree()
    if _put_apart(cg, tree, end_time):
        return read_tree(cg, roots, path, time_stamp, writes, near=near)
    return walk.placed(tree)


def walk_ahead(
    cg, nodes: np.ndarray, time_stamp: datetime | None, judged: Staleness | None
) -> "_Walk":
    """
    The walk below `nodes`, stored nodes an edit's new nodes will list, by storage as of
    `time_stamp`: what `read_tree` reads below them, by the same `judged`, whatever the
    edit makes above. With `judged` it goes on to what storage's rows name, `placed`.
    """
    nodes = unique(np.asarray(nodes, dtype=NODE_ID))
    end_time = get_valid_timestamp(time_stamp)
    walk = _Walk(cg, types.empty_1d, end_time, frozenset(), stored=True, judged=judged)
    # The floors of their own rows are the path's to give: every row is kept here.
    zeros = np.zeros(nodes.size, dtype=np.int64)
    level = _Level(nodes, np.full(nodes.size, FRONTIER, dtype=np.int8), zeros, zeros)
    walk.go(walk.enter(level, np.zeros(nodes.size, dtype=NODE_ID), zeros > 0))
    if judged is not None:
        walk.placed(walk.tree())
    return walk


#: How many level 2 chunks inside each face of a deep node's frontier chunk, the chunk
#: of its frontier layer `f` holding it, `read_tree` reads it whole: an edge file joins
#: supervoxels at most one chunk apart, so a deep node lying this far or farther inside
#: every face holds no cx row at or above `f` from one; a far fake edge's row is held,
#: lifted, by the frontier row, whose partners the fill follows.
SHELL = 1


@dataclass(frozen=True)
class _Level:
    """Nodes of a pass, with each one's class, frontier layer and `needed` in step."""

    nodes: np.ndarray
    kind: np.ndarray
    spread_from: np.ndarray
    needed: np.ndarray

    @staticmethod
    def none() -> "_Level":
        """No node."""
        return _Level(
            types.empty_1d,
            np.zeros(0, dtype=np.int8),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
        )

    def __getitem__(self, at) -> "_Level":
        return _Level(
            self.nodes[at], self.kind[at], self.spread_from[at], self.needed[at]
        )

    def join(self, other: "_Level") -> "_Level":
        """These nodes, then `other`'s."""
        return _Level(
            np.concatenate([self.nodes, other.nodes]).astype(NODE_ID),
            np.concatenate([self.kind, other.kind]).astype(np.int8),
            np.concatenate([self.spread_from, other.spread_from]).astype(np.int64),
            np.concatenate([self.needed, other.needed]).astype(np.int64),
        )


def _chunk_size(cg, layers: np.ndarray) -> np.ndarray:
    """How many level 2 chunks a chunk of each of `layers` spans along an axis, a
    column; a supervoxel's chunk is its level 2 chunk."""
    fanout = int(cg.meta.graph_config.FANOUT)
    return (fanout ** np.maximum(np.asarray(layers, dtype=np.int64) - 2, 0))[:, None]


def _spans(cg, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The first and the last level 2 chunk the chunk of each of `nodes` spans, by axis."""
    layers, coords = cg.get_chunk_layers_and_coordinates(nodes)
    size = _chunk_size(cg, layers)
    return coords * size, coords * size + size - 1


def _chunk_of(
    cg, first: np.ndarray, layers: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    The first and the last level 2 chunk, by axis, of the chunk of each of `layers`
    holding the level 2 chunk in step in `first`.
    """
    size = _chunk_size(cg, layers)
    low = first // size * size
    return low, low + size - 1


def _in_shell(cg, nodes: np.ndarray, spread_from: np.ndarray) -> np.ndarray:
    """
    Whether each of `nodes`, deep nodes, has a level 2 span within `SHELL` chunks of a
    face of its frontier chunk, the chunk of its layer in `spread_from` holding it,
    from its id alone.
    """
    if nodes.size == 0:
        return np.zeros(0, dtype=bool)
    first, last = _spans(cg, nodes)
    low, high = _chunk_of(cg, first, spread_from)
    return ((first - low < SHELL) | (high - last < SHELL)).any(axis=1)


def _put_apart(cg, tree: Tree, time_stamp: datetime) -> bool:
    """
    Whether the edit left two frontier nodes of `tree` further apart than it found them:
    at some layer under two nodes, where the stored parents as of `time_stamp`, the tree
    the edit found, had them under one. An edge from a node below one to a node below the
    other then goes against the tree. One between any other two that goes against it went
    against the tree the edit found.
    """
    kept = np.flatnonzero(tree.kind == FRONTIER)
    at = tree.nodes[kept].copy()
    for layer in range(3, cg.meta.layer_count + 1):
        while (low := (at != 0) & (cg.get_chunk_layers(at) < layer)).any():
            asked, where = unique(at[low], return_inverse=True)
            named = dict(time_stamp=time_stamp, fail_to_zero=True, stored=True)
            at[low] = cg.get_parents(asked, **named)[where]
        now = tree.climb(kept, layer)
        over = unique(np.column_stack([at, now.astype(NODE_ID)]), axis=0)[:, 0]
        if ((over[1:] == over[:-1]) & (over[1:] != 0)).any():
            return True
    return False


class _Walk:
    """
    What `read_tree`'s loop has met, a pass's arrays appended in step: the nodes it
    entered, each with the parent listing it first and its class; the parent cells it
    read; the cx rows it kept; the nodes listed again and every listing. The shut
    nodes, entered and not read, wait for the fill, or for `placed`.
    """

    def __init__(
        self,
        cg,
        path,
        end_time: datetime,
        written: frozenset[tuple[int, int]],
        *,
        near: bool = False,
        stored: bool = False,
        ahead: "_Walk | None" = None,
        judged: Staleness | None = None,
    ) -> None:
        self.cg, self.path, self.end_time, self.written = cg, path, end_time, written
        self.near, self.stored = near, stored
        #: The record of an edit that only joins, whose gate reads; None for any other.
        self.judged = judged
        #: What lies over the nodes `placed` seeks: a shut one is opened once it is met.
        self.over_sought = types.empty_1d
        #: The nodes a walk made ahead began from, entered here and not read.
        self.begun = types.empty_1d if ahead is None else ahead.nodes[1]
        self.writers = unique(np.array([node for node, _ in written], dtype=NODE_ID))
        # Above every cx layer: a deep node under no frontier node keeps no cx edge.
        self.nowhere = cg.meta.layer_count + 1
        self.nodes, self.listing_parents = [types.empty_1d], [types.empty_1d]
        self.kinds = [np.zeros(0, dtype=np.int8)]
        self.spreads = [np.zeros(0, dtype=np.int64)]
        self.neededs = [np.zeros(0, dtype=np.int64)]
        self.parents = [(types.empty_1d, types.empty_1d)]
        self.cx_rows = [level_cx(types.empty_1d, NewestCells.laid([]))]
        self.again, self.lists = [types.empty_1d], [types.empty_2d]
        self.seen = types.empty_1d
        self.shut = _Level.none()

    def enter(
        self, level: _Level, listing_parent: np.ndarray, by_judged: np.ndarray
    ) -> _Level:
        """
        Enter `level`, nodes the tree did not hold, each under its first lister in
        `listing_parent`; the nodes to read whole: path and frontier nodes, and deep
        nodes a path or frontier node lists, `by_judged`, under no frontier node, or, with
        no `judged`, in the shell, but with `near` path and frontier nodes alone. The rest
        are shut, each keeping only the cx cells the edit wrote, as the edit states them.
        """
        self.nodes.append(level.nodes)
        self.listing_parents.append(listing_parent)
        self.kinds.append(level.kind)
        self.spreads.append(level.spread_from)
        self.neededs.append(level.needed)
        self.seen = union1d(self.seen, level.nodes)
        whole = level.kind != DEEP
        if not self.near:
            whole |= by_judged | (level.spread_from >= self.nowhere)
        if not self.near and self.judged is None:
            deep = np.flatnonzero(~whole)
            whole[deep] = _in_shell(self.cg, level.nodes[deep], level.spread_from[deep])
        shut = level[~whole]
        self.shut = self.shut.join(shut)
        held = shut.nodes[isin(shut.nodes, self.writers)]
        if held.size:
            # No cx column is as high as `nowhere`, so what the edit states comes alone.
            cx = (_CROSS_EDGES,)
            cells = _read_level(self.cg, held, cx, self.end_time, self.nowhere)
            floors = np.full(held.size, self.nowhere)
            self.keep(held, self.cg.get_chunk_layers(held), floors, cells)
        return level[whole & ~isin(level.nodes, self.begun)]

    def takes(self, ahead: "_Walk") -> bool:
        """
        Whether `ahead`, a `walk_ahead`, is what this walk would read below the path: made
        by the same `judged`, each node it began from entered here as a frontier node, and
        no node met twice by either or by both, since which lister comes first is the
        order of one walk.
        """
        nodes, kinds = np.concatenate(self.nodes), np.concatenate(self.kinds)
        below = np.concatenate([types.empty_1d, *ahead.nodes[2:]])
        again = np.concatenate([*self.again, *ahead.again])
        return (
            ahead.judged is self.judged
            and again.size == 0
            and isin(self.begun, nodes[kinds == FRONTIER]).all()
            and not isin(below, nodes).any()
        )

    def join(self, ahead: "_Walk") -> None:
        """
        Take in what `ahead` met below the nodes it began from, which this walk entered;
        of the cells the edit can have stated meanwhile, those nodes' parents and the cx
        edges of any node, as the edit leaves them in place of storage's.
        """
        for name in ("nodes", "listing_parents", "kinds", "spreads", "neededs"):
            getattr(self, name).extend(getattr(ahead, name)[2:])
        self.lists += ahead.lists
        self.seen = union1d(self.seen, ahead.seen)
        cells = _read_level(self.cg, self.begun, (_PARENT,), self.end_time)
        parents = np.zeros(self.begun.size, dtype=NODE_ID)
        parents[cells.row] = cells.values
        self.parents += [(self.begun, parents), *ahead.parents[2:]]
        nodes = np.concatenate(ahead.nodes)
        stated = nodes[isin(nodes, stated_cx(self.cg))]
        for rows in ahead.cx_rows:
            left = ~isin(rows[0], stated)
            self.cx_rows.append(tuple(part[left] for part in rows))
        cells = _read_level(
            self.cg, stated, (_CROSS_EDGES,), self.end_time, self.nowhere
        )
        # A shut node keeps only what the edit wrote, any other its rows from its floor.
        every = np.concatenate(self.nodes)
        order = np.argsort(every)
        floors = np.concatenate(self.neededs)[order][find_sorted(every[order], stated)]
        floors[isin(stated, ahead.shut.nodes)] = self.nowhere
        self.keep(stated, self.cg.get_chunk_layers(stated), floors, cells)
        self.shut = self.shut.join(ahead.shut)

    def keep(self, nodes, layers, floors, cells: NewestCells) -> None:
        """
        Keep the cx rows `cells` gives each of `nodes`, at layers in step in `layers`, at
        its own layer and above: those at or above its floor in `floors`, and each cell
        the edit wrote.
        """
        own = (cells.column >= CROSS) & (cells.column >= layers[cells.row])
        kept = own & (cells.column >= floors[cells.row])
        for at in np.flatnonzero(own & ~kept & isin(nodes, self.writers)[cells.row]):
            cell = (int(nodes[cells.row[at]]), int(cells.column[at]))
            kept[at] = cell in self.written
        self.cx_rows.append(level_cx(nodes, cells.picked(kept)))

    def read(self, whole: _Level, opened: _Level) -> _Level:
        """
        Read `whole` by `_read_classes`, keeping each one's parent cell and cx rows, and
        the Child cell alone of `opened`, shut nodes the fill opens; enter every child
        either lists, and give those to read whole.
        """
        cg = self.cg
        layers = cg.get_chunk_layers(whole.nodes)
        cells = _read_classes(
            cg, whole.nodes, layers, whole.kind, self.end_time, self.stored
        )
        filled = _read_level(cg, opened.nodes, (_CHILD,), self.end_time)
        own = cells.picked(cells.column == PARENT)
        parents = np.zeros(whole.nodes.size, dtype=NODE_ID)
        parents[own.row] = own.values
        self.parents.append((whole.nodes, parents))
        self.keep(whole.nodes, layers, whole.needed, cells)
        # Children were asked of `whole`'s upper nodes and of `opened`, these after those.
        listers = whole.join(opened)
        lister_layers = np.concatenate([layers, cg.get_chunk_layers(opened.nodes)])
        listed = cells.picked(cells.column == CHILD)
        counts = np.zeros(listers.nodes.size, dtype=np.int64)
        counts[listed.row] = listed.size
        counts[whole.nodes.size + filled.row] = filled.size
        level = np.concatenate([listed.values, filled.values]).astype(NODE_ID)
        listing_parent = np.repeat(listers.nodes, counts)
        by = [
            np.repeat(part, counts)
            for part in (listers.kind, lister_layers, listers.spread_from)
        ]
        # A supervoxel is no part of the tree, whichever node lists it.
        part = cg.get_chunk_layers(level) > 1
        level, listing_parent = level[part], listing_parent[part]
        parent_kind, parent_layer, parent_spread = (one[part] for one in by)
        self.lists.append(np.column_stack([listing_parent, level]))
        by_path = level[parent_kind == PATH]
        by_judged = isin(level, level[parent_kind != DEEP])
        repeat = np.ones(level.size, dtype=bool)
        repeat[unique(level, return_index=True)[1]] = False
        repeat |= isin(level, self.seen)
        self.again.append(level[repeat])
        new = ~repeat
        kind, spread_from, needed = _classes(
            level[new],
            self.path,
            by_path,
            parent_kind[new],
            parent_layer[new].astype(np.int64),
            parent_spread[new],
        )
        return self.enter(
            _Level(level[new], kind, spread_from, needed),
            listing_parent[new],
            by_judged[new],
        )

    def go(self, whole: _Level, opened: _Level | None = None) -> None:
        """Read `whole` and `opened`, and what they list, a level a pass, until a pass
        leaves nothing to read."""
        opened = _Level.none() if opened is None else opened
        while whole.nodes.size or opened.nodes.size:
            whole = self.read(whole, opened)
            opened = self.open(isin(self.shut.nodes, self.over_sought))

    def open(self, held: np.ndarray) -> _Level:
        """The shut nodes where `held`, taken from the shut."""
        opened, self.shut = self.shut[held], self.shut[~held]
        return opened

    def fill(self) -> _Level:
        """
        The shut nodes the next pass opens, taken from the shut, their Child cell alone
        read: those holding a node sought, `_reaching`, a cx partner a kept row names or
        a node holding a cell the edit wrote, that the tree does not hold. None with
        `near`.
        """
        if self.near or self.shut.nodes.size == 0:
            return _Level.none()
        partners = np.concatenate([rows[2] for rows in self.cx_rows])
        sought = setdiff1d(union1d(partners, self.writers), self.seen)
        return self.open(_reaching(self.cg, self.shut.nodes, sought))

    def placed(self, tree: Tree) -> Tree:
        """
        `tree`, what was read, and the shut nodes over each node it lacks, `_sought`, down
        to that one, their Child cell alone read: by the parents stored over it, or, where
        no shut node is among them, by the regions that can hold it, `_reaching`; but in a
        walk made ahead by the parents alone, as what they do not tell can be on the path.
        """
        while self.shut.nodes.size and (sought := self._sought(tree)).size:
            top = self.cg.meta.layer_count
            self.over_sought = get_ancestors(self.cg, sought, top, self.end_time)
            opened = self.open(isin(self.shut.nodes, self.over_sought))
            if opened.nodes.size == 0 and not self.stored:
                opened = self.open(_reaching(self.cg, self.shut.nodes, sought))
            if opened.nodes.size == 0:
                break
            self.go(_Level.none(), opened)
            tree = self.tree()
        return tree

    def _sought(self, tree: Tree) -> np.ndarray:
        """
        The nodes `tree` lacks that hold a cell the edit wrote, or that a kept row names
        as a cx partner and the edit's record does not call stale. Those that only a row
        below its node's frontier layer names, kept to tell groups by, are left out where
        the children of every path and frontier node are one group without them.
        """
        named = tree.partner_at < 0
        if not groups_apart(tree):
            named &= tree.spreading()
        partners = _live(self.cg, unique(tree.cx_partner[named]), self.judged)
        return setdiff1d(union1d(partners, self.writers), tree.nodes)

    def tree(self) -> Tree:
        """The `Tree` of every node entered, shut nodes included."""
        nodes = np.concatenate(self.nodes)
        listing_parents = np.concatenate(self.listing_parents)
        order = np.argsort(nodes)
        nodes = nodes[order]
        read, parents = (np.concatenate(part) for part in zip(*self.parents))
        own = np.zeros(nodes.size, dtype=NODE_ID)
        own[find_sorted(nodes, read)] = parents
        holders, cx_layers, partners = (
            np.concatenate(part) for part in zip(*self.cx_rows)
        )
        cx_written = np.zeros(holders.size, dtype=bool)
        for at in np.flatnonzero(isin(holders, self.writers)):
            cx_written[at] = (int(holders[at]), int(cx_layers[at])) in self.written
        lists = np.concatenate(self.lists).astype(NODE_ID)
        kind = np.concatenate(self.kinds)[order]
        # Each node's rows and list in the nodes' order, whichever pass read them.
        laid = np.lexsort((partners, cx_layers, holders))
        holders, cx_layers, partners = holders[laid], cx_layers[laid], partners[laid]
        cx_written = cx_written[laid]
        lists = lists[np.argsort(lists[:, 0], kind="stable")]
        return Tree(
            nodes=nodes,
            layers=self.cg.get_chunk_layers(nodes).astype(np.int64),
            kind=kind,
            # `_read_classes` reads the parent cell of every path and frontier node
            # alone, and every one is read whole.
            parent_read=kind != DEEP,
            spread_from=np.concatenate(self.spreads)[order],
            needed=np.concatenate(self.neededs)[order],
            up=find_sorted(nodes, listing_parents[order]),
            own=own,
            cx_node=find_sorted(nodes, holders),
            cx_layer=cx_layers,
            cx_partner=partners,
            partner_at=find_sorted(nodes, partners),
            cx_written=cx_written,
            again=find_sorted(nodes, unique(np.concatenate(self.again))),
            lists=np.column_stack(
                [find_sorted(nodes, lists[:, 0]), find_sorted(nodes, lists[:, 1])]
            ),
        )


def findings_by_layer(
    kind: Damage, layers: np.ndarray, *columns: np.ndarray
) -> list[Finding]:
    """
    One finding of `kind` for each layer in `layers`: its rows of `columns`, each row
    once and the rows sorted, laid end to end.
    """
    rows = np.column_stack(columns).astype(NODE_ID)
    return [
        Finding(kind, layer, unique(rows[layers == layer], axis=0).ravel())
        for layer in unique(layers)
    ]


def findings_of(cg, kind: Damage, nodes: np.ndarray, layer=None) -> list[Finding]:
    """
    One finding of `kind` for each layer among `nodes`, each node once: a node's chunk
    layer, or `layer` for every node when given; none when there are no nodes.
    """
    nodes = unique(np.asarray(nodes, dtype=NODE_ID))
    if nodes.size == 0:
        return []
    if layer is None:
        layers = cg.get_chunk_layers(nodes)
    else:
        layers = np.full(nodes.size, layer)
    return findings_by_layer(kind, layers, nodes)


def parent_links(tree: Tree) -> list[Finding]:
    """
    The path and frontier nodes whose stored parent is not the parent listing them; a
    root has none.
    """
    rows = np.column_stack([tree.up, np.arange(tree.nodes.size)])[tree.judged()]
    wrong = tree.misowned(rows)[:, 1]
    return findings_by_layer(Damage.PARENT_LINK, tree.layers[wrong], tree.nodes[wrong])


def listed_twice(tree: Tree) -> list[Finding]:
    """
    The nodes two parents list, or one lists twice, one of whose listers in
    `tree.lists` is a path or frontier node, whatever the node's own class: one a deep
    parent lists first and a path node lists again is found.
    """
    listed = tree.lists[tree.judged()[tree.lists[:, 0]], 1]
    again = tree.again[isin(tree.again, listed)]
    return findings_by_layer(Damage.LISTED_TWICE, tree.layers[again], tree.nodes[again])


def placements(cg, tree: Tree) -> list[Finding]:
    """
    Each path or frontier child at or above its parent's layer, or outside its chunk:
    `misplaced`.
    """
    child = np.flatnonzero((tree.up >= 0) & tree.judged())
    child = child[misplaced(cg, tree.nodes[tree.up[child]], tree.nodes[child])]
    return findings_by_layer(Damage.PLACEMENT, tree.layers[child], tree.nodes[child])


def partners_apart(tree: Tree, kept: bool = False) -> list[Finding]:
    """
    The cx partners of a node, in the tree, that sit apart from it: the two have
    different first self-or-ancestors one layer above the layer of their cx edge. Only
    rows `Tree.spreading` keeps are judged, or with `kept` every row of the tree: those of
    a frontier node's children one layer below it say whether two frontier nodes are one.
    """
    floor = tree.cx_layer + 1
    apart = tree.climb(tree.cx_node, floor) != tree.climb(tree.partner_at, floor)
    apart &= (tree.partner_at >= 0) & (kept | tree.spreading())
    return findings_by_layer(
        Damage.PARTNER_APART,
        tree.cx_layer[apart],
        tree.nodes[tree.cx_node[apart]],
        tree.cx_partner[apart],
    )


def groups_apart(tree: Tree) -> list[Finding]:
    """The path and frontier parents whose children `_sibling_joins` leaves in more than
    one group."""
    judged = tree.judged()
    children = np.flatnonzero(tree.up >= 0)
    children = children[judged[tree.up[children]]]
    if children.size == 0:
        return []
    groups = grouped(_sibling_joins(tree, tree.up, judged), children)
    # Only children of one parent are joined, so a group's first member tells its parent.
    owners = tree.up[[group[0] for group in groups]]
    owners, counts = unique(owners, return_counts=True)
    split = owners[counts > 1]
    # A child two parents list is grouped above under the first alone: the other's own
    # list, with it, can be the one group it was made as.
    shared = tree.listing_parents_of(tree.again)
    whole = [at for at in intersect1d(split, shared) if len(own_groups(tree, at)) < 2]
    split = setdiff1d(split, np.array(whole, dtype=np.int64))
    return findings_by_layer(Damage.GROUP_APART, tree.layers[split], tree.nodes[split])


def _sibling_joins(tree: Tree, up: np.ndarray, parents: np.ndarray) -> np.ndarray:
    """
    Rows of two children, by the parent `up` gives each node, of one parent of the mask
    `parents`: the first's cx edges at the layer below that parent hold the second, or a
    node under it. A frontier parent's deep children have the rows their `needed` keeps.
    """
    parent = up[tree.cx_node]
    joins = (parent >= 0) & (tree.partner_at >= 0) & parents[parent]
    joins &= tree.cx_layer == tree.layers[parent] - 1
    one, parent, other = tree.cx_node[joins], parent[joins], tree.partner_at[joins]
    while True:
        # A cx partner climbs to the child of the same parent it sits under, or out.
        low = (other >= 0) & (up[other] != parent)
        if not low.any():
            break
        other[low] = up[other[low]]
    met = other >= 0
    return np.column_stack([one[met], other[met]])


def grouped(joins: np.ndarray, nodes: np.ndarray) -> list[np.ndarray]:
    """The groups `joins`, rows of two indices, make of `nodes`, indices, each in one."""
    return [one.astype(np.int64) for one in flatgraph.components(joins, nodes)]


def own_groups(
    tree: Tree, parent: int, counted: np.ndarray | None = None
) -> list[np.ndarray]:
    """The groups `_sibling_joins` makes of the children `parent`, an index, lists, each
    listed counted, whoever else lists it; those of the mask `counted` alone, if given.
    """
    kids = unique(tree.children_of(parent))
    kids = kids if counted is None else kids[counted[kids]]
    up, only = tree.up.copy(), np.zeros(tree.nodes.size, dtype=bool)
    up[kids], only[parent] = parent, True
    joins = _sibling_joins(tree, up, only)
    return grouped(joins[isin(joins, kids).all(axis=1)], kids)


def partners_elsewhere(cg, tree: Tree, judged: Staleness) -> list[Finding]:
    """
    The cx partners of a node outside the tree that `judged`, the edit's record, does
    not call stale: a live node of another object, one left under a stale parent, or an
    id with no row, which is never asked of `judged` since no edit replaced it. Only
    rows `Tree.spreading` keeps are judged.
    """
    outside = (tree.partner_at < 0) & tree.spreading()
    partners = unique(tree.cx_partner[outside])
    if partners.size == 0:
        return []
    stale = setdiff1d(partners, _live(cg, partners, judged, rowless=True))
    live = outside & ~isin(tree.cx_partner, stale)
    return findings_by_layer(
        Damage.PARTNER_ELSEWHERE,
        tree.cx_layer[live],
        tree.nodes[tree.cx_node[live]],
        tree.cx_partner[live],
    )


def stale_nodes(tree: Tree, judged: Staleness) -> list[Finding]:
    """
    The nodes of the tree that `judged`, the edit's record, holds as stale: no live tree
    lists one. The build takes a stale name out of each cell it puts right, so the cells
    the edit leaves do not tell of it. One the edit never judged is passed over, as
    nothing is read; one above level 2 leads a repair to what is wrong under it.
    """
    stale, low = judged.known_stale(tree.nodes, mask=True), tree.layers == 2
    kinds = ((Damage.STALE_NODE, stale & low), (Damage.STALE_ABOVE, stale & ~low))
    return [
        found
        for kind, at in kinds
        for found in findings_by_layer(kind, tree.layers[at], tree.nodes[at])
    ]


def _live(
    cg, nodes: np.ndarray, judged: Staleness, rowless: bool = False
) -> np.ndarray:
    """
    Those of `nodes`, each once, that `judged`, the edit's record, does not call stale.
    One with no row is never asked of it, since no edit replaced it; it counts with
    `rowless` alone.
    """
    children = cg.get_children(nodes) if nodes.size else {}
    held = np.array([len(children[node]) > 0 for node in nodes], dtype=bool)
    asked = nodes[held]
    asked = asked[~judged.replaces(asked)]
    live = setdiff1d(asked, judged.among(asked))
    return union1d(live, nodes[~held]) if rowless else live


def cx_edges_not_lifted(tree: Tree, new: np.ndarray) -> list[Finding]:
    """
    For each of `new` above level 2, the cx partners its cx edges hold at a layer and
    its children's do not, or the reverse. Two cx partners are one when they share the
    highest self-or-ancestor at or below the layer.
    """
    upper = tree.marked(new) & (tree.layers > 2)
    parent = tree.up[tree.cx_node]
    own = upper[tree.cx_node]
    below = (parent >= 0) & upper[parent] & (tree.cx_layer >= tree.layers[parent])
    lifted = tree.lift(tree.partner_at, tree.cx_layer)
    partner = np.where(lifted >= 0, tree.nodes[lifted], tree.cx_partner)
    # Every column is an id's type: a column of another type would turn ids to floats.
    layer = tree.cx_layer.astype(NODE_ID)
    held = np.column_stack([layer, tree.nodes[tree.cx_node], partner])[own]
    given = np.column_stack([layer, tree.nodes[parent], partner])[below]
    held, given = (set(map(tuple, rows.tolist())) for rows in (held, given))
    differ = np.array(sorted(held ^ given), dtype=NODE_ID).reshape(-1, 3)
    return findings_by_layer(
        Damage.CROSS_EDGES_NOT_LIFTED, differ[:, 0], differ[:, 1], differ[:, 2]
    )


def lone_holders(
    cg,
    tree: Tree,
    unlifted: list[Finding],
    new: np.ndarray,
    judged: Staleness,
    evidence: Evidence,
) -> list[Finding]:
    """
    The stored nodes the cx edges of `unlifted` come from, each edge held by one of `new`
    and by no child of its: the lowest under the cx partner whose own cx edges lead to the
    new node. Each is told only once `_false_edge` proves its edge false: one it cannot is
    no finding, and leaves the failure as `unlifted` states it.
    """
    if not unlifted:
        return []
    found, stored = [], ~tree.marked(new)[tree.cx_node]
    side = tree.lift(tree.cx_node, tree.cx_layer)
    for one in unlifted:
        ends = tree.find(one.ids).reshape(-1, 2)
        for node, partner in ends[(ends >= 0).all(axis=1)].tolist():
            rows = stored & (tree.cx_layer == one.layer) & (side == partner)
            rows &= tree.lift(tree.partner_at, tree.layers[node]) == node
            holders, onto = tree.nodes[tree.cx_node[rows]], tree.nodes[node]
            try:
                for holder in _lowest_leading(
                    cg, unique(holders), one.layer, onto, judged, evidence.time_stamp
                ):
                    found += _false_edge(cg, holder, one.layer, onto, evidence)
            except ValueError:
                # Two level 2 nodes list one supervoxel, which is a finding of its own.
                continue
    return list(dict.fromkeys(found))


def false_joins(
    cg, tree: Tree, new: np.ndarray, judged: Staleness, evidence: Evidence
) -> list[Finding]:
    """
    Where the children of a parent of `new` are one group by their cx edges and not by the
    supervoxel edges behind these: the stored nodes the false ones come from, told as
    `lone_holders` tells them, or the parent itself when none can be.
    """
    made = tree.marked(new) & (tree.layers > 2)
    joins = unique(_sibling_joins(tree, tree.up, made), axis=0)
    joins = joins[joins[:, 0] != joins[:, 1]]
    if len(joins) == 0:
        return []
    parents = tree.up[joins[:, 0]]
    layers = (tree.layers[parents] - 1).astype(NODE_ID)
    node, onto = tree.nodes[joins].T
    edges = np.column_stack([node, layers, onto])
    proved: dict[int, bool] = {}
    while (needed := _still_needed(joins, proved)).size:
        asked = edges[needed], evidence.time_stamp, evidence.removed
        proved.update(zip(needed.tolist(), backed(cg, *asked).tolist()))
    true = [at for at, held in proved.items() if held]
    groups = grouped(joins[true], unique(joins))
    held_by, count = unique(tree.up[[group[0] for group in groups]], return_counts=True)
    found = []
    for parent in held_by[count > 1]:
        told = []
        for at in np.flatnonzero(parents == parent):
            if proved.get(at, True):
                continue
            node, layer, onto = edges[at]
            for holder in _lowest_leading(
                cg, np.array([node]), int(layer), onto, judged, evidence.time_stamp
            ):
                told += _false_edge(cg, holder, int(layer), onto, evidence)
        apart = Finding(Damage.GROUP_APART, tree.layers[parent], [tree.nodes[parent]])
        found += told or [apart]
    return list(dict.fromkeys(found))


def _still_needed(joins: np.ndarray, proved: dict[int, bool]) -> np.ndarray:
    """The places of those of `joins`, rows of two nodes, still to prove for the groups
    they make to be told: with those `proved` says are true, no loop."""
    group: dict[int, int] = {}

    def of(node: int) -> int:
        while node in group:
            node = group[node]
        return node

    needed = []
    # Those proved come first, so no other is asked for what they join.
    for at in sorted(range(len(joins)), key=lambda at: not proved.get(at, False)):
        one, other = map(of, joins[at].tolist())
        if one != other and proved.get(at, True):
            group[one] = other
            if at not in proved:
                needed.append(at)
    return np.array(needed, dtype=np.int64)


def _lowest_leading(
    cg, nodes: np.ndarray, layer: int, onto: np.uint64, judged: Staleness, time_stamp
) -> np.ndarray:
    """
    The lowest among `nodes` and what lies under them whose cx edges at `layer`, stale
    ones replaced as the open edit replaces them, lead to `onto`, a node of that edit.
    """

    def leading(asked: np.ndarray) -> np.ndarray:
        cells = cg.get_cross_chunk_edges(asked, time_stamp=time_stamp)
        held = {(n, layer): of[layer][:, 1] for n, of in cells.items() if layer in of}
        stale = judged.among(np.concatenate([types.empty_1d, *held.values()]))
        lost = lambda *_: None
        held |= resolve_names(cg, held, stale, time_stamp, judged, unresolved=lost)
        owners = np.array([node for node, _ in held], dtype=NODE_ID)
        partners, holders = flat(list(held.values()), owners)
        lifted = get_new_nodes(cg, partners, cg.get_chunk_layer(onto), time_stamp)
        return unique(holders[lifted == onto])

    lowest, above = [types.empty_1d], leading(nodes)
    while above.size:
        upper = above[cg.get_chunk_layers(above) > 2]
        children = cg.get_children(upper)
        listed, listing = flat([children[node] for node in upper], upper)
        below = leading(unique(listed))
        lowest.append(setdiff1d(above, listing[isin(listed, below)]))
        above = below
    return unique(np.concatenate(lowest))


def _false_edge(
    cg, holder: np.uint64, layer: int, onto: np.uint64, evidence: Evidence
) -> list[Finding]:
    """
    The one finding of `holder`'s cx edge at `layer` that leads to `onto`, with the stored
    cx partners it holds for it, or none while it is not proved false: at level 2 when no
    supervoxel edge `evidence` counts for it leads there; above, where no child of its
    holds the edge, when no supervoxel edge joins it to any of those partners.
    """
    time_stamp = evidence.time_stamp
    held = cg.get_cross_chunk_edges([holder], stored=True, time_stamp=time_stamp)
    partners = unique(held[holder].get(layer, types.empty_2d)[:, 1])
    led = [not _holds_none(cg, one, np.array([onto]), time_stamp) for one in partners]
    partners = partners[np.array(led, dtype=bool)]
    if cg.get_chunk_layer(holder) == 2:
        kind = Damage.NO_SUPERVOXEL_EDGE
        false = bool(unbacked(cg, [holder], [layer], [onto], evidence))
    else:
        kind = Damage.NO_CHILD_EDGE
        asked = cx_rows(holder, partners)
        false = _unjoined(cg, asked, time_stamp, evidence.removed).all()
    if partners.size == 0 or not false:
        return []
    return [Finding(kind, layer, [holder, *partners])]


def lineage(
    cg,
    tree: Tree,
    new: np.ndarray,
    repaired: bool = False,
) -> list[Finding]:
    """
    Those of `new` where the edit's change starts that climb to no root of the tree, and
    the roots none of them climbs to. The change starts at the new level 2 IDs; a
    repair's also at each new node listing no new node, roots included, made over the
    children a replaced node kept.
    """
    new = np.asarray(new, dtype=NODE_ID)
    starts = new[cg.get_chunk_layers(new) == 2]
    if repaired:
        fresh = tree.marked(new)
        over_new = np.zeros(tree.nodes.size, dtype=bool)
        over_new[tree.lists[fresh[tree.lists[:, 1]], 0]] = True
        upper = fresh & ~over_new & (tree.layers > 2)
        starts = np.concatenate([starts, tree.nodes[upper]])
    at = tree.find(starts)
    roots = np.flatnonzero(tree.up < 0)
    reached = tree.climb(at[at >= 0], cg.meta.layer_count)
    bare = roots[~isin(roots, reached)]
    lost = starts[at < 0]
    layers = np.concatenate([cg.get_chunk_layers(lost), tree.layers[bare]])
    return findings_by_layer(
        Damage.LINEAGE, layers, np.concatenate([lost, tree.nodes[bare]])
    )


def detached(cg, tree: Tree, edit: EditFacts) -> list[Finding]:
    """
    Each node `edit.held` holds under a root the edit replaces that `tree`, the new
    trees, does not hold, the edit does not replace, and that no live root the edit
    leaves alone holds through Child cells; none for a plain edit, which holds no `held`.
    """
    if edit.held is None or len(edit.held) == 0:
        return []
    held = np.asarray(edit.held, dtype=NODE_ID).reshape(-1, 2)
    former = np.asarray(edit.former_roots, dtype=NODE_ID)
    nodes = unique(held[isin(held[:, 1], former), 0])
    gone = nodes[~isin(nodes, tree.nodes) & ~isin(nodes, edit.replaced)]
    if gone.size == 0:
        return []
    # One outside `tree.nodes` may sit in a live tree the edit leaves alone, or under a
    # node the walk skipped, whose listed root is then a new root.
    stored = listed_root(cg, gone, edit.parent_ts)
    kept = live(cg, stored, edit.parent_ts) & ~isin(stored, former)
    kept |= isin(stored, np.asarray(edit.new_roots, dtype=NODE_ID))
    lost = gone[~kept]
    return findings_of(cg, Damage.DETACHED, lost)


def roots_of(cg, nodes: np.ndarray, time_stamp) -> np.ndarray:
    """
    The root each of `nodes` climbs to by its stored parents as of `time_stamp`, 0 where
    the climb breaks or stops below the top layer.
    """
    nodes = np.asarray(nodes, dtype=NODE_ID)
    if nodes.size == 0:
        return nodes
    tops = cg.get_roots(nodes, time_stamp=time_stamp, fail_to_zero=True)
    tops = np.array(tops, dtype=NODE_ID)
    tops[cg.get_chunk_layers(tops) != cg.meta.layer_count] = 0
    return tops


def live(cg, roots: np.ndarray, time_stamp) -> np.ndarray:
    """
    Whether each of `roots` is a root no edit had replaced at `time_stamp`, False for
    0: each other root asked once.
    """
    roots = np.asarray(roots, dtype=NODE_ID)
    mask = np.zeros(roots.size, dtype=bool)
    known = roots != 0
    if known.any():
        asked, at = unique(roots[known], return_inverse=True)
        latest = cg.is_latest_roots(asked, time_stamp=time_stamp)
        mask[known] = np.asarray(latest, dtype=bool)[at.reshape(-1)]
    return mask


def settled(
    cg, nodes: np.ndarray, ask: Callable[[], np.ndarray], time_stamp: datetime | None
) -> np.ndarray:
    """
    `ask()`, whether a live tree holds each of `nodes`, made sure of where it says none
    does: a node of an object another edit is writing, or finished writing between two of
    the reads, can seem so. The rows over such a node are read again, and the edit fails
    when one is missing, since an edit writes its new roots' rows last, or when `ask` then
    answers otherwise.
    """
    held = ask()
    lost = nodes[~held]
    if lost.size == 0:
        return held
    top = cg.meta.layer_count
    forget(cg, union1d(lost, get_ancestors(cg, lost, top, time_stamp)))
    read = partial(
        cg.client.read_nodes,
        properties=[_CHILD, _NEW_PARENT],
        end_time=get_valid_timestamp(time_stamp),
    )
    over = get_ancestors(cg, lost, top, time_stamp)
    rows = read(node_ids=over)
    newer = [row[_NEW_PARENT][0].value for row in rows.values() if _NEW_PARENT in row]
    newer = unique(np.concatenate([types.empty_1d, *newer])).astype(NODE_ID)
    rows = {**rows, **read(node_ids=newer)}
    ids = union1d(over, newer).tolist()
    missing = [node for node in ids if _CHILD not in rows.get(node, {})]
    if missing:
        raise LockingError(f"An edit has not finished writing {missing}.")
    if not np.array_equal(ask(), held):
        raise LockingError("An edit of a tree beside ended while it was read.")
    return held


def listed_twice_damage(
    cg, met: ListedTwice, time_stamp: datetime | None
) -> DamagedHierarchy | None:
    """The damage behind `met`, level 2 nodes listing one supervoxel, with what its run
    noted: those of them an edit had replaced at `time_stamp`. None where it replaced
    none, since no stored fact then says which of them is wrong."""
    # The nodes the run made ended with it: storage has no row of theirs to ask.
    stored = [node for node in met.nodes.tolist() if node not in met.created]
    stale = get_stale_nodes(cg, stored, time_stamp)
    if stale.size == 0:
        return None
    damaged = DamagedHierarchy.of(
        str(met), findings_of(cg, Damage.STALE_NODE, stale, layer=2)
    )
    damaged.created, damaged.level2 = met.created, met.level2
    return damaged


def listed_root(cg, nodes: np.ndarray, time_stamp: datetime | None) -> np.ndarray:
    """
    The root each of `nodes` climbs to through Parent cells as the edit open on `cg`
    leaves them, a layer at a time for all at once; 0 where a parent does not list the
    node it is climbed from, or the climb stops below the top layer.
    """
    top = cg.meta.layer_count
    at = np.array(nodes, dtype=NODE_ID)
    # A climb through strictly higher layers reaches the top within `top` steps.
    for _ in range(top):
        climbing = (at != 0) & (cg.get_chunk_layers(at) < top)
        if not climbing.any():
            break
        below = unique(at[climbing])
        parents = cg.get_parents(below, fail_to_zero=True, time_stamp=time_stamp)
        parents = np.asarray(parents, dtype=NODE_ID)
        held = unique(parents[parents != 0])
        listing = cg.get_children(held) if held.size else {}
        # A parent not listing its child holds nothing, whatever the child points to.
        kept = [
            parent != 0 and isin(node, listing[parent]).item()
            for node, parent in zip(below, parents)
        ]
        step = np.where(np.array(kept, dtype=bool), parents, 0).astype(NODE_ID)
        at[climbing] = step[np.searchsorted(below, at[climbing])]
    at[(at != 0) & (cg.get_chunk_layers(at) != top)] = 0
    return at


def no_supervoxel_edge(
    cg, tree: Tree, writes: Writes, evidence: Evidence
) -> list[Finding]:
    """
    For each level 2 node with a cx edge cell of `writes`, the cells
    `CreateParentNodes.run` changed: the partners `run` rewrites and the new level 2
    IDs whose cx edges its layer 2 pass restates. The cx partners of the tree
    in its cx edges at a layer that no supervoxel edge of the node at that layer leads
    to, as `unbacked` decides it from those `evidence` counts. An edge with no cx edge is
    no finding.

    A repair counts them by their history. A split can cut a pair and leave its object
    whole: the pair's ends share their parents still, and the nodes over them go on
    holding each other, as any edit has it. So at a node the edit keeps an edge the
    parents call one is no finding, and its history is asked only where they do not. That
    such an edge holds no two parts of a new parent together is `false_joins`'.
    """
    judged = unique(writes.cx_cells[:, 0]).astype(NODE_ID)
    if judged.size == 0:
        return []
    held = isin(tree.nodes[tree.cx_node], judged[cg.get_chunk_layers(judged) == 2])
    held &= tree.partner_at >= 0
    nodes = tree.nodes[tree.cx_node[held]]
    layers, partners = tree.cx_layer[held], tree.cx_partner[held]
    if not evidence.repaired:
        return unbacked(cg, nodes, layers, partners, evidence)
    kept = ~isin(nodes, new_nodes(cg))
    by_parents = Evidence(cg, evidence.time_stamp, evidence.removed)
    left = unbacked(cg, nodes[kept], layers[kept], partners[kept], by_parents)
    left = [(one.nodes[0], one.layer, to) for one in left for to in one.nodes[1:]]
    found = unbacked(cg, nodes[~kept], layers[~kept], partners[~kept], evidence)
    return found + (unbacked(cg, *zip(*left), evidence) if left else [])


def _stored_rules(cg, tree: Tree, judged: Staleness) -> list[Finding]:
    """
    Every breach in `tree` of the rules any tree answers to, stored or rebuilt, in
    order: parent links, nodes listed twice, placements, cx partners apart, children
    groups apart, and cx partners elsewhere that `judged` does not call stale.
    """
    return [
        *parent_links(tree),
        *listed_twice(tree),
        *placements(cg, tree),
        *partners_apart(tree),
        *groups_apart(tree),
        *partners_elsewhere(cg, tree, judged),
    ]


def judge(
    cg,
    tree: Tree,
    edit: EditFacts,
    judged: Staleness,
    writes: Writes,
) -> list[Finding]:
    """
    Every breach of every rule in `tree`, the tree under the new roots of `edit`, open on
    `cg`, as the edit leaves it and as of the time it reads its parents at; `writes`,
    the cells the edit's `CreateParentNodes.run` changed.
    """
    new = new_nodes(cg)
    evidence = edit.evidence
    if evidence is None:
        evidence = Evidence(cg, edit.parent_ts, edit.removed)
    unlifted = cx_edges_not_lifted(tree, new)
    return [
        *_stored_rules(cg, tree, judged),
        *stale_nodes(tree, judged),
        *unlifted,
        *lone_holders(cg, tree, unlifted, new, judged, evidence),
        *lineage(cg, tree, new, edit.repaired),
        *no_supervoxel_edge(cg, tree, writes, evidence),
        *detached(cg, tree, edit),
        *(false_joins(cg, tree, new, judged, evidence) if edit.repaired else ()),
    ]


def judge_stored(
    cg,
    roots: Iterable[int],
    path: Iterable[int] | None,
    parent_ts,
    judged: Staleness,
    near: bool = False,
) -> tuple[Tree, list[Finding], np.ndarray]:
    """
    The stored trees under `roots` at `parent_ts`, read along `path`, whole when it is
    None; the breaches it meets of the rules any tree answers to, with each stale level 2
    node on the path or listed by it; and the stale nodes above level 2 it meets, each
    stale by a level 2 node under it that lost its supervoxels to another. With `near`
    the tree ends at the path's children, and only the rules that need nothing below them
    judge. `judged` is one record for every judging of a repair: of each node it asks once
    whether it is stale, a node above level 2 by one chain of first children under it,
    down to a supervoxel, and that one's climb.
    """
    tree = read_tree(cg, roots, path, parent_ts, near=near)
    if near:
        found = [*parent_links(tree), *listed_twice(tree), *placements(cg, tree)]
    else:
        found = _stored_rules(cg, tree, judged)
    stale = unique(judged.among(tree.nodes[tree.judged()]))
    low = cg.get_chunk_layers(stale) == 2
    return (
        tree,
        [*found, *findings_of(cg, Damage.STALE_NODE, stale[low], layer=2)],
        stale[~low],
    )


class Asked:
    """
    What the judgings of one repair ask of storage beside the trees' rows, as of
    `parent_ts`, each once: nothing is written between its runs, so no answer changes.
    """

    def __init__(self, cg, parent_ts) -> None:
        self._cg, self._parent_ts = cg, parent_ts
        #: Which nodes are stale.
        self.stale = Staleness(cg, parent_ts)
        #: Each node met with its stale cx partners that resolution cannot replace, told
        #: as `by_pairs` tells it.
        self.unresolved: list[Finding] = []
        # A node and such a partner -> what `_ends` gives of them.
        self._behind: dict[tuple[int, int], dict[int, np.ndarray]] = {}
        # Whether told, and a layer -> the cx edges resolution was asked of, each a node
        # and its partner; and by layer those it gave in the place of the stale ones, from
        # both ends.
        self._cx: dict[tuple[bool, int], np.ndarray] = {}
        self._now: dict[int, np.ndarray] = {}

    def named_now(self, tree: Tree) -> Tree:
        """
        `tree`, stored trees, with a cx row each way between a node that holds a stale cx
        partner and each node of the tree now in that partner's place. An edit makes the
        node at each end of a pair it cuts anew, so one that still holds a replaced node
        was cut from none of what that held, whatever the cells across say. A partner
        outside the tree can be stale, and one in it where `judge_stored` found it so;
        `unresolved` takes those of the first that nothing replaces, in the rows
        `Tree.spreading` keeps: one in the tree is a finding itself, or sits over one.
        """
        inside = tree.partner_at >= 0
        known = self.stale.known_stale(tree.nodes, mask=True)
        spreading = tree.spreading()
        self._ask(tree, ~inside & spreading, True)
        self._ask(tree, ~inside & ~spreading | inside & known[tree.partner_at], False)
        return tree.beside_rows(self._now)

    def _ask(self, tree: Tree, stale: np.ndarray, tell: bool) -> None:
        """Resolve the partners of `tree`'s rows `stale` once each, for `_name`; `tell`
        says whether `unresolved` takes those nothing replaces, for which a row asked
        without it, as one a longer path has since brought in, is asked again."""
        asked = {}
        for layer in unique(tree.cx_layer[stale]).tolist():
            at = stale & (tree.cx_layer == layer)
            rows = np.column_stack([tree.nodes[tree.cx_node[at]], tree.cx_partner[at]])
            rows = rows.astype(NODE_ID)
            before = [
                self._cx.get((told, layer), types.empty_2d) for told in (tell, True)
            ]
            new = ~in2d(rows, np.concatenate(before))
            if new.any():
                # A node's cx edges at a layer are resolved from one another.
                asked[layer] = rows[isin(rows[:, 0], rows[new, 0])]
                self._cx[tell, layer] = np.concatenate([before[0], rows[new]])
        if not asked:
            return
        now, _ = get_latest_edges_wrapper(
            self._cg,
            asked,
            parent_ts=self._parent_ts,
            judged=self.stale,
            unresolved=partial(self._lost, tell),
        )
        for layer, rows in asked.items():
            self._name(layer, now[layer][~in2d(now[layer], rows)])

    def _name(self, layer: int, rows: np.ndarray) -> None:
        """Take in `rows`, a node and one now in its stale partner's place, at `layer`."""
        rows = np.concatenate([self._now.get(layer, types.empty_2d), both_ways(rows)])
        self._now[layer] = unique(rows.astype(NODE_ID), axis=0)

    def _lost(self, tell: bool, unreplaced: list[Unreplaced]) -> None:
        """What stale resolution tells of nodes: others that sit apart from one, though in
        a stale partner's place, which are its cx partners now; or, where `tell`, partners
        nothing replaces."""
        for node, layer, why, lost in unreplaced:
            nodes = [node, *lost.tolist()]
            if why is Unresolved.APART:
                self._name(layer, cx_rows(node, lost))
                nodes = cx_rows(node, lost).ravel()
            elif not tell:
                continue
            self.unresolved += self.by_pairs([Finding(UNRESOLVED[why], layer, nodes)])

    def by_pairs(self, findings: Iterable[Finding]) -> list[Finding]:
        """
        `findings`, each cx partner nothing replaces told by the supervoxel edges behind
        it. Where some join its two sides, the two belong together, though the nodes
        between have lost it: the level 2 nodes over their ends are each other's cx
        partners from now on, `_name`, and found apart in its place. One nothing joins
        stays as it is, for the sort to prove false, and so does one a read cannot settle
        or an end of whose edges no live object holds, which ends the edit.
        """
        told = []
        for found in findings:
            if found.kind not in (Damage.NO_REPLACEMENT, Damage.NO_CHILD_EDGE):
                told.append(found)
                continue
            node, *partners = found.nodes
            ends = {partner: self._ends(node, partner) for partner in partners}
            for by_layer in ends.values():
                for layer, rows in by_layer.items():
                    self._name(layer, rows)
                    told.append(Finding(Damage.PARTNER_APART, layer, rows.ravel()))
            left = [partner for partner in partners if not ends[partner]]
            if left:
                told.append(Finding(found.kind, found.layer, [node, *left]))
        return told

    def _ends(self, node: int, partner: int) -> dict[int, np.ndarray]:
        """
        By layer, the level 2 nodes now over the two ends of each supervoxel edge that
        joins `node` to its stale cx partner `partner`, a row each. None at all where no
        edge joins the two, where a read cannot settle it, or where an end of any lies in
        no live object: nothing tells where that one belongs, and the rest would hide it.
        """
        if (node, partner) not in self._behind:
            cg, at = self._cg, self._parent_ts
            pairs = joining(cg, NODE_ID.type(node), NODE_ID.type(partner), at)
            pairs = types.empty_2d if pairs is None else pairs
            over = cg.get_parents(pairs.ravel(), time_stamp=at, fail_to_zero=True)
            over = np.asarray(over, dtype=NODE_ID)
            tops = np.zeros(over.size, dtype=NODE_ID)
            tops[over != 0] = roots_of(cg, over[over != 0], at)
            if not live(cg, tops, at).all():
                pairs = over = types.empty_2d
            layers = np.asarray(cg.get_cross_chunk_edges_layer(pairs))
            rows = over.reshape(-1, 2)
            self._behind[node, partner] = {
                layer: unique(rows[layers == layer], axis=0)
                for layer in unique(layers).tolist()
            }
        return self._behind[node, partner]


def damaged(
    tree: Tree, found: list[Finding], made: Iterable[int] = ()
) -> DamagedHierarchy:
    """
    The failure stating `found`, breaches `judge` met in `tree`, by their kinds, with
    `made`, the new IDs of the run that met them.
    """
    return DamagedHierarchy.of(
        f"the tree under the new roots {tree.nodes[tree.up < 0].tolist()} is"
        " inconsistent",
        found,
        made,
    )
