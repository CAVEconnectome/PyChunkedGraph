"""
Stale cross edges: finding the cx partners a later edit replaced, and replacing them.

A node's cx edges at a layer cache its supervoxel edges as the ids of their far ends. An
edit rewrites only the cx edges of its new nodes' direct partners, so any other node's
cx edges can keep holding an ID since replaced. Such an ID is never searched for: the
cx edges holding it are rebuilt from the cx edges one level down, which edits leave
fresher, and a level 2 node's from its own supervoxel edges.
"""

import datetime
from collections import defaultdict
from enum import Enum
from typing import Callable, Iterable, NamedTuple

import numpy as np
from kvdbclient.id_arrays import find_sorted, isin, union1d, unique
from cachetools import LRUCache

from pychunkedgraph import get_logger
from pychunkedgraph.graph import attributes
from pychunkedgraph.graph import basetypes
from pychunkedgraph.graph import types

from ..cache import new_nodes
from ..chunks.hierarchy import get_chunk_coords_over
from ..utils import get_parents_at_timestamp, parents_by_time
from .utils import active_pairs, cx_rows, edge_file_pairs, flat, in2d

logger = get_logger(__name__)


class Unresolved(Enum):
    """Why resolution found no node, or not every one, to take a stale partner's place."""

    NO_SUPERVOXEL_EDGE = "no active supervoxel edge lay under it"
    NO_CHILD_EDGE = "no child records an edge at its layer"
    NO_REPLACEMENT = "no node over any of its supervoxels is a cx partner now"
    APART = "a supervoxel edge of one object that lay under it is not active"


class Unreplaced(NamedTuple):
    """The stale cx partners `lost` of `node` at `layer` that nothing replaces, for `why`.
    For `APART`, `lost` holds the level 2 nodes, of `node`'s object, at the far ends of the
    edges not active."""

    node: int
    layer: int
    why: Unresolved
    lost: np.ndarray


#: What a caller does with all that one step of a resolution found nothing to replace.
UnresolvedFn = Callable[[list[Unreplaced]], None]

# Set by the upgrade alone, for one worker's task: each parent a node ever had, by time
# stamp, and a node's children. Every reader below goes through them when they are set.
PARENTS_CACHE: LRUCache = None
CHILDREN_CACHE: LRUCache = None


def get_new_nodes(
    cg,
    nodes: np.ndarray,
    layer,
    parent_ts: datetime.datetime = None,
    *,
    stored: bool = False,
):
    """
    Each of `nodes` lifted: its highest ancestor at or below `layer`, as of `parent_ts`.
    `layer` is one layer for all of them, or one for each.
    `stored=True` climbs storage's rows alone, leaving out what an open edit stated.
    """
    lifted = np.array(nodes, dtype=basetypes.NODE_ID).ravel()
    for places, parents in _climb(cg, lifted, layer, parent_ts, stored):
        lifted[places] = parents
    return lifted


def get_ancestors(
    cg, nodes: np.ndarray, layer, parent_ts: datetime.datetime = None
) -> np.ndarray:
    """
    Every ancestor of `nodes` at or below `layer`, as of `parent_ts`: each node a lift
    to any layer up to that one can end at. `layer` is one layer, or one for each node.
    """
    passed = [types.empty_1d]
    for _, parents in _climb(cg, nodes, layer, parent_ts, False):
        passed.append(parents)
    return unique(np.concatenate(passed))


def _climb(cg, nodes: np.ndarray, layer, parent_ts, stored: bool):
    """
    `nodes` climbing to `layer` together, a level a read: yields, for each level, the
    places in `nodes` of those that moved up and the parents they moved to. A node is
    asked for only while it still climbs, and the empty id never.
    """
    at = np.array(nodes, dtype=basetypes.NODE_ID).ravel()
    layers = np.broadcast_to(np.asarray(layer), at.shape)
    climbing = np.flatnonzero(at)
    while climbing.size:
        asked, inverse = unique(at[climbing], return_inverse=True)
        parents = cg.get_parents(
            asked, time_stamp=parent_ts, fail_to_zero=True, stored=stored
        )[inverse]
        up = (parents != 0) & (cg.get_chunk_layers(parents) <= layers[climbing])
        climbing, parents = climbing[up], parents[up]
        at[climbing] = parents
        yield climbing, parents


def get_stale_nodes(
    cg, nodes: Iterable[basetypes.NODE_ID], parent_ts: datetime.datetime = None
):
    """
    Checks to see if given nodes are stale.
    This is done by getting a supervoxel of a node and checking
    if it has a new parent at the same layer as the node.
    """
    nodes = unique(np.array(nodes, dtype=basetypes.NODE_ID))
    if nodes.size:
        nodes = nodes[~isin(nodes, new_nodes(cg))]
    if nodes.size == 0:
        return types.empty_1d.copy()
    supervoxels = cg.get_single_leaf_multiple(nodes)
    # nodes can be at different layers due to skip connections: each supervoxel
    # climbs to its own node's layer, all of them in the one climb
    node_layers = cg.get_chunk_layers(nodes)
    stale = get_new_nodes(cg, supervoxels, node_layers, parent_ts) != nodes
    return nodes[stale][np.argsort(node_layers[stale], kind="stable")]


class Staleness:
    """
    Which nodes are stale as of one read time, each judged once: one per edit.

    A node the edit does not replace stays as first judged, since no row under it
    changes while the edit runs. One of `replaced`, the nodes the edit replaces, turns
    stale as the edit builds: it is stale once the edit has built up to its layer,
    and is judged afresh each time before that. `fresh` holds the level 2 nodes whose
    cross edges the edit read from the supervoxel edges themselves. `met` turns true
    once a stale cx partner in a current node's cx edges was replaced for the edit.
    """

    def __init__(
        self,
        cg,
        parent_ts: datetime.datetime = None,
        replaced: Iterable = (),
        fresh: Iterable = (),
    ):
        self._cg = cg
        self._parent_ts = parent_ts
        self.fresh = np.array(list(fresh), dtype=basetypes.NODE_ID)
        self.replaced = unique(np.array(list(replaced), dtype=basetypes.NODE_ID))
        self._replaced_layers = cg.get_chunk_layers(self.replaced)
        self.met = False
        # Each sorted, no node twice: a judged node is looked up, never scanned for.
        self._current = types.empty_1d.copy()
        self._stale = types.empty_1d.copy()

    def built(self, layer: int) -> None:
        """Tell that the edit's new nodes exist up to `layer`: what it replaced there is stale."""
        self._stale = union1d(
            self._stale, self.replaced[self._replaced_layers <= layer]
        )

    def among(self, nodes: Iterable[basetypes.NODE_ID]) -> np.ndarray:
        """The stale ones of `nodes`."""
        nodes = unique(np.array(nodes, dtype=basetypes.NODE_ID))
        known = find_sorted(self._stale, nodes) >= 0
        asked = ~known & (find_sorted(self._current, nodes) < 0)
        found = get_stale_nodes(self._cg, nodes[asked], parent_ts=self._parent_ts)
        settled = nodes[asked & ~self.replaces(nodes)]
        if settled.size:
            is_stale = isin(settled, found)
            self._stale = union1d(self._stale, settled[is_stale])
            self._current = union1d(self._current, settled[~is_stale])
        return np.concatenate([nodes[known], found])

    def known_stale(self, nodes: np.ndarray, mask: bool = False) -> np.ndarray:
        """Those of `nodes` already judged stale, or a mask over them; nothing is read."""
        known = find_sorted(self._stale, nodes) >= 0
        return known if mask else nodes[known]

    def current(self, nodes: np.ndarray) -> None:
        """Take `nodes` as current: each is where a climb of today's rows ended."""
        nodes = nodes[~self.replaces(nodes)]
        if nodes.size:
            self._current = union1d(self._current, nodes)

    def replaces(self, nodes: np.ndarray) -> np.ndarray:
        """A mask over `nodes`: those the edit replaces."""
        return find_sorted(self.replaced, nodes) >= 0

    def afresh(self) -> "Staleness":
        """A record of the same edit, built as far, that has judged no other node yet."""
        record = Staleness(self._cg, self._parent_ts, self.replaced, self.fresh)
        record._stale = self._stale[self.replaces(self._stale)]
        return record


def _through_cache(
    cache: LRUCache, nodes: Iterable, read: Callable[[list], dict], keep: bool
) -> dict | None:
    """
    Each of `nodes` through `cache`, a module LRU: a node it holds is looked up, which
    marks it used; those it misses are read in one `read(missed)` call, each answer the
    read gives stored. The answers by node when `keep`, else None, the cache filled alone.
    """
    found, missed = {}, []
    for node in nodes:
        try:
            found[node] = cache[node]
        except KeyError:
            missed.append(node)
    for node, answer in read(missed).items():
        cache[node] = found[node] = answer
    return found if keep else None


def _children(cg, nodes: np.ndarray, *, stored: bool = False) -> dict[int, np.ndarray]:
    """
    The children of each of `nodes`, through `CHILDREN_CACHE` when it is set; with
    `stored` those it was made over, as storage holds them: an open repair corrects the
    list of an old node to what it keeps of it.
    """
    if CHILDREN_CACHE is not None:
        return _through_cache(CHILDREN_CACHE, nodes, cg.get_children, keep=True)
    if not stored:
        return cg.get_children(nodes)
    column = attributes.Hierarchy.Child
    rows = cg.client.read_nodes(node_ids=nodes, properties=column)
    return {
        node: rows[node][0].value if node in rows else types.empty_1d for node in nodes
    }


def _populate_parents_cache(cg, children: np.ndarray) -> None:
    """`PARENTS_CACHE` holding the parents by time of each of `children`, those it holds
    marked used, since they are needed soon."""
    _through_cache(
        PARENTS_CACHE, children, lambda missed: parents_by_time(cg, missed), keep=False
    )


def _parents(cg, nodes: np.ndarray, parent_ts) -> np.ndarray:
    """The parent of each of `nodes` as of `parent_ts`, through `PARENTS_CACHE` when set."""
    if PARENTS_CACHE is None or len(nodes) == 0:
        return cg.get_parents(nodes, time_stamp=parent_ts)
    _populate_parents_cache(cg, nodes)
    found, missed = get_parents_at_timestamp(nodes, PARENTS_CACHE, parent_ts)
    parents = np.zeros(len(nodes), dtype=basetypes.NODE_ID)
    held = ~isin(nodes, missed)
    parents[held] = found
    if missed:
        # the cache let go of these while it filled: one read for all of them
        parents[~held] = cg.get_parents(nodes[~held], time_stamp=parent_ts)
    return parents


def _unheld(
    cg, partners: np.ndarray, current: np.ndarray, holder_layer: int, parent_ts
) -> np.ndarray:
    """
    Those of `partners` that cx edges holding `current` do not hold yet: neither among
    them, nor under one of them that sits above the holding node's layer, where a lift
    cannot reach.
    """
    partners = partners[~isin(partners, current)]
    above = current[cg.get_chunk_layers(current) > holder_layer]
    if partners.size == 0 or above.size == 0:
        return partners
    return partners[_joined(cg, partners, above, parent_ts) == 0]


def _settled_successors(
    cg, node: int, layer: int, partners: np.ndarray, parent_ts, fresh: np.ndarray
) -> dict[int, np.ndarray]:
    """
    The successors of each level 2 node of `partners` in `node`'s cross edges at `layer`,
    where the rows at hand settle them: the one parent all its supervoxels have now, or,
    when those parents are all among `fresh`, the ones with `node` as a cx partner, since
    the open edit read their cross edges from the supervoxel edges.
    The cell form: `ChunkedGraph.get_cross_chunk_edges`.
    """
    settled = {}
    partners = partners[cg.get_chunk_layers(partners) == 2]
    if partners.size == 0:
        return settled
    children_d = _children(cg, partners)
    supervoxels = [children_d[name] for name in partners]
    # one read holds the parent of every supervoxel of every cx partner
    parents = _parents(cg, np.concatenate(supervoxels), parent_ts)
    bounds = np.cumsum([len(of_partner) for of_partner in supervoxels])[:-1]
    split = {}
    for name, of_partner in zip(partners, np.split(parents, bounds)):
        pieces = unique(of_partner)
        if pieces.size == 1:
            settled[name] = pieces
        elif isin(pieces, fresh).all():
            split[name] = pieces
    if split:
        pieces = unique(np.concatenate(list(split.values())))
        mine = np.array([node], dtype=basetypes.NODE_ID)
        asked = [(piece, layer, mine) for piece in pieces]
        holding = pieces[_holding(cg, asked, parent_ts)]
        for name, of_name in split.items():
            settled[name] = of_name[isin(of_name, holding)]
    return settled


def _lie_over(
    cg,
    nodes: np.ndarray,
    places: np.ndarray,
    first: np.ndarray,
    sought: np.ndarray,
    stored: bool = False,
) -> np.ndarray:
    """
    For each place, whether one of `nodes`, live or replaced, each for its place in
    `places`, is or lies over one of the place's nodes in `sought`, rows of a place and a
    node, all of one chunk, one of them in `first`. Down the children each lists, which no
    later edit changes: one read a level, into the chunks over the nodes sought, and none
    more for a place once one is met. `stored` as `_children` takes it.
    """
    found = np.zeros(len(first), dtype=bool)
    low, corners = cg.get_chunk_layers_and_coordinates(first)
    while nodes.size:
        found[places[in2d(np.column_stack((places, nodes)), sought)]] = True
        above, coords = cg.get_chunk_layers_and_coordinates(nodes)
        over = get_chunk_coords_over(cg.meta, corners[places], low[places], above)
        down = (above > low[places]) & (coords == over).all(axis=1) & ~found[places]
        places, nodes = places[down], nodes[down]
        lists = _children(cg, unique(nodes), stored=stored) if nodes.size else {}
        nodes, places = flat([lists[node] for node in nodes], places)
    return found


def _holding(
    cg,
    asked: list[tuple[int, int, np.ndarray]],
    parent_ts,
    *,
    stored: bool = False,
    level2: bool = False,
) -> np.ndarray:
    """
    For each of `asked`, a node, a layer, and nodes of one chunk across from it: whether
    the node's cx edges at the layer hold one of those, or a node over one of them, live
    or replaced since: one read of every cell, then `_lie_over`'s. `stored=True` reads the
    cells, and what a held node lies over, without what an open edit stated or corrected;
    with `level2` a cell counts for its cx partners at level 2 alone, each one node's and
    no other's.
    """
    if not asked:
        return np.zeros(0, dtype=bool)
    nodes, layers, sought = zip(*asked)
    cells = cg.get_cross_chunk_edges(unique(nodes), time_stamp=parent_ts, stored=stored)
    held = [cells[n].get(at, types.empty_2d)[:, 1] for n, at in zip(nodes, layers)]
    if level2:
        held = [one[cg.get_chunk_layers(one) == 2] for one in held]
    # Each held node, and beside it the place in `asked` it is held for.
    every = np.arange(len(asked), dtype=basetypes.NODE_ID)
    held, places = flat(held, every)
    first = np.array([one[0] for one in sought], dtype=basetypes.NODE_ID)
    sought = np.column_stack(flat(sought, every)[::-1])
    return _lie_over(cg, held, places, first, sought, stored)


def _lines(
    cg, nodes: np.ndarray, layer, parent_ts, *, stored: bool = False
) -> np.ndarray:
    """Each of `nodes` over its ancestors at or below `layer`, one layer or one for each
    node, a column a node; 0 past its last. `stored` as `get_new_nodes` takes it."""
    lines = [np.array(nodes, dtype=basetypes.NODE_ID).ravel()]
    for places, parents in _climb(cg, lines[0], layer, parent_ts, stored):
        level = np.zeros(len(lines[0]), dtype=basetypes.NODE_ID)
        level[places] = parents
        lines.append(level)
    return np.stack(lines)


def _lost_names(
    cg,
    was_stale: dict[tuple[int, int], np.ndarray],
    names_now: dict[tuple[int, int], np.ndarray],
    parent_ts,
) -> dict[tuple[int, int], np.ndarray]:
    """
    By node and layer, the stale cx partners of `was_stale` that no cx partner the node
    holds now, in `names_now`, took the place of: no supervoxel of such a one lies under
    one of them.

    A stale cx partner's first supervoxel settles most, in one climb for all of them; only
    one it does not settle has its subtree read, by `_holds_none`.
    """
    stale = unique(np.concatenate([types.empty_1d, *was_stale.values()]))
    every = np.concatenate([types.empty_1d, *names_now.values()])
    if stale.size == 0:
        return {}
    top = cg.get_chunk_layers(every).max() if every.size else 2
    lines = _lines(cg, cg.get_single_leaf_multiple(stale), top, parent_ts)
    lost = {}
    for key, partners in was_stale.items():
        of_names = lines[:, np.searchsorted(stale, partners)]
        unsettled = partners[~isin(of_names, names_now[key]).any(axis=0)]
        gone = [n for n in unsettled if _holds_none(cg, n, names_now[key], parent_ts)]
        if gone:
            lost[key] = np.array(gone, dtype=basetypes.NODE_ID)
    return lost


def _holds_none(cg, name: int, partners: np.ndarray, parent_ts) -> bool:
    """
    Whether no supervoxel of the stale node `name` lies under one of `partners`, by the
    parents the open edit leaves or by storage's. An edit builds a layer at a time: a node
    it has yet to replace is current until then, though no node it made leads to it.

    The subtree of `name` is read a level at a time, each node by its first supervoxel.
    A current node no higher than any of `partners` is read no further: all its supervoxels
    climb the way its first one does from there.
    """
    if partners.size == 0:
        return True
    name_layers = cg.get_chunk_layers(partners)
    frontier = np.array([name], dtype=basetypes.NODE_ID)
    while frontier.size:
        children = np.concatenate(list(_children(cg, frontier).values()))
        layers = cg.get_chunk_layers(children)
        firsts = children.copy()
        firsts[layers > 1] = cg.get_single_leaf_multiple(children[layers > 1])
        top = max(name_layers.max(), layers.max())
        lines = _lines(cg, firsts, top, parent_ts)
        stored = _lines(cg, firsts, top, parent_ts, stored=True)
        if isin(lines, partners).any() or isin(stored, partners).any():
            return False
        current = (lines == children).any(axis=0)
        frontier = children[~(current & (layers <= name_layers.min()))]
        frontier = frontier[cg.get_chunk_layers(frontier) > 1]
    return True


def _joined(cg, far: np.ndarray, nodes: np.ndarray, parent_ts=None) -> np.ndarray:
    """
    For each of the supervoxels `far`, the lowest of the live `nodes` it lies under, 0 for
    none, as of `parent_ts`, through the parents an open edit stated: one climb to the
    highest of `nodes`' layers.
    """
    under = np.zeros(len(far), dtype=basetypes.NODE_ID)
    if len(far) == 0 or len(nodes) == 0:
        return under
    start = isin(far, nodes)
    under[start] = far[start]
    top = cg.get_chunk_layers(nodes).max()
    for places, parents in _climb(cg, far, top, parent_ts, False):
        held = (under[places] == 0) & isin(parents, nodes)
        under[places[held]] = parents[held]
    return under


def lay_under(cg, svs: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """
    Whether each of the supervoxels `svs` lay under the node in step in `nodes`, replaced
    or live, as that was made: its subtree is whole then and never changes after. A level
    2 node is read by its children, one above by the parents of its own time, one climb
    for all.
    """
    own, coords = cg.get_chunk_layers_and_coordinates(svs)
    layers, corners = cg.get_chunk_layers_and_coordinates(nodes)
    # Chunks nest: no node of another chunk was over it.
    under = (get_chunk_coords_over(cg.meta, coords, own, layers) == corners).all(axis=1)
    low = np.flatnonzero(under & (layers == 2))
    if low.size:
        lists = _children(cg, unique(nodes[low]))
        owners = np.array(list(lists), dtype=basetypes.NODE_ID)
        listed = np.column_stack(flat(lists.values(), owners))
        under[low] = in2d(np.column_stack([svs[low], nodes[low]]), listed)
    upper = np.flatnonzero(under & (layers > 2))
    if upper.size == 0:
        return under
    tops, top = unique(nodes[upper], return_inverse=True)
    made = cg.get_node_timestamps(tops, return_numpy=False)
    made = np.array([when.timestamp() for when in made])[top]
    at, climbing = svs[upper], np.arange(upper.size)
    while climbing.size:
        parents = _parents_at(cg, at[climbing], made[climbing])
        up = (parents != 0) & (cg.get_chunk_layers(parents) <= layers[upper[climbing]])
        climbing, parents = climbing[up], parents[up]
        at[climbing] = parents
    under[upper] = at == nodes[upper]
    return under


def _parents_at(cg, nodes: np.ndarray, times: np.ndarray) -> np.ndarray:
    """The parent storage held for each of `nodes` at the time in step in `times`, seconds
    since the epoch; 0 for none. One read for all."""
    asked, at = unique(nodes, return_inverse=True)
    lives = cg.get_parents(asked, current=False, fail_to_zero=True)
    owners = np.repeat(np.arange(len(lives)), [len(life) for life in lives])
    held = [one for life in lives for one in reversed(life)]
    parents = np.array([parent for parent, _ in held], dtype=basetypes.NODE_ID)
    since = np.array([when.timestamp() for _, when in held])
    # The parents of all in one order: by node, then by the time each began.
    stamps, rank = unique(np.concatenate([since, times]), return_inverse=True)
    began, asked_at = np.split(rank, [since.size])
    place = np.searchsorted(
        owners * stamps.size + began, at * stamps.size + asked_at, side="right"
    )
    found = np.where(place > 0, place - 1, 0)
    return np.where((place > 0) & (owners[found] == at), parents[found], 0)


def on_chain(
    cg, far: np.ndarray, nodes: np.ndarray, parent_ts=None, *, replaced: bool = False
) -> np.ndarray:
    """
    The chain test: a mask, a row for each of `far` and a column for each of `nodes`,
    true where the two lie on one chain, so a far end gets every held node of its chain,
    not only the lowest one `_joined` gives. `far` may hold nodes as well as supervoxels.
    X is on Y's chain when X lifted to Y's layer is Y, or Y lifted to X's layer is X.
    Live ones climb together, in the one climb: each far end to the highest of `nodes`'
    layers, meeting the held nodes over it, and each held node below a far end's layer
    to the highest of those, meeting the far ends over it. `replaced` nodes are read by
    `lay_under`, each far end a supervoxel credited every one.
    The cell form: `ChunkedGraph.get_cross_chunk_edges`.
    """
    far = np.asarray(far, dtype=basetypes.NODE_ID).ravel()
    nodes = np.asarray(nodes, dtype=basetypes.NODE_ID).ravel()
    held = np.equal.outer(far, nodes)
    if held.size == 0:
        return held
    layers = cg.get_chunk_layers(nodes)
    if replaced:
        each = np.repeat(far, nodes.size), np.tile(nodes, far.size)
        return held | lay_under(cg, *each).reshape(held.shape)
    far_top = cg.get_chunk_layers(far).max()
    rise = np.flatnonzero(layers < far_top)
    climbing = np.concatenate([far, nodes[rise]])
    tops = np.concatenate(
        [np.full(far.size, layers.max()), np.full(rise.size, far_top)]
    )
    for places, parents in _climb(cg, climbing, tops, parent_ts, False):
        own = places < far.size
        held[places[own]] |= np.equal.outer(parents[own], nodes)
        columns = rise[places[~own] - far.size]
        held[:, columns] |= np.equal.outer(far, parents[~own])
    return held


class _Behind(NamedTuple):
    """The active supervoxel pairs of a level 2 node that lay under its stale cx partners
    at a layer, a place for each pair."""

    near: np.ndarray
    #: The parent of the pair's far end, a level 2 node.
    far: np.ndarray
    #: A column for each stale cx partner: whether the far end lay under it.
    under: np.ndarray


def _held_back(
    cg, behind: dict[tuple[int, int], _Behind], parent_ts
) -> dict[tuple[int, int], np.ndarray]:
    """
    By node and layer, those of the far nodes of `behind` a stale cx partner stood for:
    the ones that hold the node back, by `_holding`. A cx edge is held from both its ends,
    so an active pair that neither end's cx edges hold joins nothing yet. A stale cx
    partner none of whose far nodes holds the node back stood for all of them, so one with
    a single far node is not asked about.
    The cell form: `ChunkedGraph.get_cross_chunk_edges`.
    """
    asked = []
    for (node, layer), one in behind.items():
        parted = [unique(one.far[lay]) for lay in one.under.T]
        parted = [types.empty_1d, *(far for far in parted if far.size > 1)]
        for far in unique(np.concatenate(parted)):
            near = unique(one.near[one.far == far])
            asked.append(((node, layer), (far, layer, near)))
    holding = _holding(cg, [one for _, one in asked], parent_ts)
    back = defaultdict(list)
    for (key, (far, *_)), holds in zip(asked, holding):
        if holds:
            back[key].append(far)
    given = {}
    for key, one in behind.items():
        held = isin(one.far, np.array(back[key], dtype=basetypes.NODE_ID))
        unknown = ~one.under[held].any(axis=0)
        given[key] = unique(one.far[held | one.under[:, unknown].any(axis=1)])
    return given


def _left_apart(
    cg,
    pairs: np.ndarray,
    under: np.ndarray,
    stale_partners: np.ndarray,
    parent_ts,
) -> np.ndarray:
    """
    The far ends of those of a level 2 node's supervoxel `pairs`, of one layer, that are
    edges still, though they read inactive, their two ends apart in one live object or in
    two; `under` has a column for each of the node's `stale_partners`, true where a pair
    lay under it. Such a pair was an edge
    while that partner was current: the stored level 2 node over the pair's near end holds
    the partner, and the level 2 node over the pair's far end at the partner's own time
    held the node back, one of the two by a level 2 node. A cx partner above level 2 lies
    over other nodes too, so two of those can meet over nodes that only touch. None has
    been cut since: an edit makes the node at each end of a pair it cuts anew, from the
    active pairs alone. A node an open edit makes of several is not asked: it holds what
    any of them held, beside pairs that were cut from another.
    """
    roots = cg.get_live_roots(pairs.ravel(), parent_ts, stored=True)
    held = roots.reshape(-1, 2).all(axis=1)
    pairs, under = pairs[held], under[held]
    if len(pairs) == 0:
        return types.empty_1d
    layer = int(cg.get_cross_chunk_edges_layer(pairs[:1])[0])
    listed = cg.get_parents(pairs[:, 0], time_stamp=parent_ts, stored=True)
    listed, of = unique(listed, return_inverse=True)
    cells = cg.get_cross_chunk_edges(listed, time_stamp=parent_ts, stored=True)
    holds = [cells[node].get(layer, types.empty_2d)[:, 1] for node in listed]
    under = under & np.array([isin(stale_partners, one) for one in holds])[of]
    low = cg.get_chunk_layers(stale_partners) == 2
    ends = [types.empty_1d]
    for level2, columns in ((False, low), (True, ~low)):
        asked, places = [], []
        for column in np.flatnonzero(columns & under.any(axis=0)):
            at = np.flatnonzero(under[:, column])
            partner = stale_partners[[column]]
            created = cg.get_node_timestamps(partner, return_numpy=False)[0]
            was = get_new_nodes(cg, pairs[at, 1], 2, created, stored=True)
            for node in unique(was):
                here = at[was == node]
                asked.append((node, layer, unique(pairs[here, 0])))
                places.append(here)
        held = _holding(cg, asked, parent_ts, stored=True, level2=level2)
        ends += [pairs[here, 1] for here, holds in zip(places, held) if holds]
    return unique(np.concatenate(ends))


def _far_parents(
    cg,
    pairs: np.ndarray,
    stale_partners: np.ndarray,
    parent_ts,
) -> tuple[_Behind, np.ndarray, np.ndarray]:
    """
    The supervoxel `pairs` that lay under one of `stale_partners` and whose edge is active,
    each with its far end's parent as of `parent_ts`: both ends shared a node one layer
    above the pair's cx edge layer in storage at `parent_ts`. With them, those of
    `stale_partners` that no active edge lay under, and the far ends' parents of the edges
    `_left_apart` finds.
    The cell form: `ChunkedGraph.get_cross_chunk_edges`.
    """
    # For each pair, every stale cx partner its far end lay under.
    under = on_chain(cg, pairs[:, 1], stale_partners, replaced=True)
    paired = under.any(axis=1)
    pairs, under = pairs[paired], under[paired]
    apart = types.empty_1d
    if len(pairs):
        active = active_pairs(cg, pairs, parent_ts, stored=True)
        if not active.all():
            off, lay = pairs[~active], under[~active]
            ends = _left_apart(cg, off, lay, stale_partners, parent_ts)
            apart = unique(_parents(cg, ends, parent_ts))
        pairs, under = pairs[active], under[active]
    lost = stale_partners[~under.any(axis=0)]
    ends, places = unique(pairs[:, 1], return_inverse=True)
    far = _parents(cg, ends, parent_ts)[places]
    return _Behind(pairs[:, 0], far, under), lost, apart


def _level2_replacements(
    cg,
    held: dict[int, dict[int, np.ndarray]],
    wanted: dict[int, set[int]],
    stale: np.ndarray,
    parent_ts,
    fresh: np.ndarray = types.empty_1d,
    atomic_cross_edges_stored: bool = False,
    *,
    old_ids: np.ndarray = types.empty_1d,
    unresolved: UnresolvedFn,
) -> dict[tuple[int, int], np.ndarray]:
    """
    The cx partners that take the place of each level 2 node's stale ones, from its own
    supervoxel edges. A version 3 graph expires the pairs stored with a level 2 node, so
    they are never read for one: the rows at hand settle a stale cx partner, or else the
    chunk's edges do. `atomic_cross_edges_stored` says the graph is version 2, where every
    level 2 node holds its pairs, and they are read first; `old_ids` are the nodes the
    open edit replaces; `unresolved` takes the stale cx partners no active supervoxel edge
    lay under, and the nodes of its object at the far ends of those not active.
    """
    nodes = np.array(list(wanted), dtype=basetypes.NODE_ID)
    stored = cg.get_atomic_cross_edges(nodes) if atomic_cross_edges_stored else {}
    found, unsettled = {}, {}
    for node in nodes:
        for layer in wanted[node]:
            layer_partners = held[node][layer]
            stale_partners = layer_partners[isin(layer_partners, stale)]
            settled = {}
            if stored.get(node, {}).get(layer) is None:
                settled = _settled_successors(
                    cg, node, layer, stale_partners, parent_ts, fresh
                )
            found[(node, layer)] = [types.empty_1d, *settled.values()]
            unsettled[(node, layer)] = stale_partners[
                ~isin(stale_partners, list(settled))
            ]

    pairs = _supervoxel_pairs(cg, unsettled, stored, parent_ts, old_ids)
    behind, unreplaced = {}, []
    for (node, layer), stale_partners in unsettled.items():
        if stale_partners.size:
            behind[(node, layer)], lost, apart = _far_parents(
                cg, pairs[(node, layer)], stale_partners, parent_ts
            )
            whys = (Unresolved.NO_SUPERVOXEL_EDGE, lost), (Unresolved.APART, apart)
            unreplaced += [Unreplaced(node, layer, *one) for one in whys if one[1].size]
    if unreplaced:
        unresolved(unreplaced)
    # The pairs stored with a node are those it was joined by: each far node is one's.
    joined = {key for key in behind if stored.get(key[0], {}).get(key[1]) is not None}
    for key in joined:
        found[key].append(unique(behind.pop(key).far))
    for key, far in _held_back(cg, behind, parent_ts).items():
        found[key].append(far)
    replaced = {}
    for node, layer in unsettled:
        layer_partners = held[node][layer]
        replaced[(node, layer)] = _unheld(
            cg,
            unique(np.concatenate(found[(node, layer)])),
            layer_partners[~isin(layer_partners, stale)],
            2,
            parent_ts,
        )
    return replaced


def _supervoxel_pairs(
    cg,
    unsettled: dict[tuple[int, int], np.ndarray],
    stored: dict[int, dict[int, np.ndarray]],
    parent_ts,
    old_ids: np.ndarray,
) -> dict[tuple[int, int], np.ndarray]:
    """
    The supervoxel cross edges of each level 2 node at its layer, for every node and layer
    of `unsettled` a stale cx partner is left on: those `stored` holds for it, else the
    chunk's as of `parent_ts`, read once for all such nodes; apart for those of `old_ids`,
    the nodes the open edit replaces, since the nodes it made list their supervoxels too.
    """
    pairs = {
        (node, layer): stored.get(node, {}).get(layer)
        for (node, layer), partners in unsettled.items()
        if partners.size
    }
    unread = [node for (node, _), held in pairs.items() if held is None]
    unread = unique(np.array(unread, dtype=basetypes.NODE_ID))
    old, from_file = isin(unread, old_ids), {}
    for nodes in (unread[~old], unread[old]):
        if nodes.size:
            from_file.update(edge_file_pairs(cg, nodes, parent_ts))
    for (node, layer), held in pairs.items():
        if held is None:
            of_node = from_file[node]
            pairs[(node, layer)] = of_node[
                cg.get_cross_chunk_edges_layer(of_node) == layer
            ]
    return pairs


def _replacements(
    cg,
    held: dict[int, dict[int, np.ndarray]],
    wanted: dict[int, set[int]],
    stale: np.ndarray,
    parent_ts,
    judged: Staleness,
    atomic_cross_edges_stored: bool = False,
    *,
    unresolved: UnresolvedFn,
) -> dict[tuple[int, int], np.ndarray]:
    """
    For each node and layer of `wanted`, the cx partners that take the place of the node's
    stale ones at that layer: a level 2 node's from its supervoxel edges, any other node's
    from its children's cx edges there.

    `held` holds each wanted node's cx partners by layer, and `stale` the stale nodes
    among them. A stale cx partner no cx edges below account for gets no replacement.
    """
    level2 = {n: ls for n, ls in wanted.items() if cg.get_chunk_layer(n) == 2}
    upper = {n: ls for n, ls in wanted.items() if n not in level2}
    replaced = {}
    if level2:
        replaced.update(
            _level2_replacements(
                cg,
                held,
                level2,
                stale,
                parent_ts,
                judged.fresh,
                atomic_cross_edges_stored,
                old_ids=judged.replaced,
                unresolved=unresolved,
            )
        )
    if upper:
        replaced.update(
            _upper_replacements(
                cg,
                held,
                upper,
                stale,
                parent_ts,
                judged,
                atomic_cross_edges_stored,
                unresolved=unresolved,
            )
        )
    return replaced


class _Told(NamedTuple):
    """The cx partners of one child of a node at one cx edge layer, and their lifts."""

    node: int
    layer: int
    child: int
    partners: np.ndarray
    #: Each cx partner lifted to the node's layer; 0 for one already judged stale.
    lifted: np.ndarray


def _upper_replacements(
    cg,
    held: dict[int, dict[int, np.ndarray]],
    wanted: dict[int, set[int]],
    stale: np.ndarray,
    parent_ts,
    judged: Staleness,
    atomic_cross_edges_stored: bool,
    *,
    unresolved: UnresolvedFn,
) -> dict[tuple[int, int], np.ndarray]:
    """
    `_replacements` for nodes above level 2: the cx partners of each node's children at
    the layer, their own stale ones replaced the same way, each lifted to its layer, less
    the node's own; `unresolved` takes a stale cx partner nothing takes the place of.
    """
    nodes = np.array(list(wanted), dtype=basetypes.NODE_ID)
    node_layers = cg.get_chunk_layers(nodes)
    children_d = _children(cg, nodes)
    children = unique(np.concatenate([children_d[node] for node in nodes]))
    child_named = _child_names(cg, children, set().union(*wanted.values()), parent_ts)
    told = _lifted(
        cg, wanted, nodes, node_layers, children_d, child_named, judged, parent_ts
    )
    current = {
        (node, layer): held[node][layer][~isin(held[node][layer], stale)]
        for node in nodes
        for layer in wanted[node]
    }
    stale_lifts = _stale_lifts(told, current, judged)
    found, below = _from_below(
        cg,
        told,
        stale_lifts,
        child_named,
        parent_ts,
        judged,
        atomic_cross_edges_stored,
        unresolved=unresolved,
    )

    recorded = {(one.node, one.layer) for one in told}
    keys, lowers = [], []
    for node, node_layer in zip(nodes, node_layers):
        for layer in wanted[node]:
            keys.append((node, node_layer, layer))
            lowers.append(
                np.concatenate(
                    [types.empty_1d]
                    + [below.get((c, layer), types.empty_1d) for c in children_d[node]]
                )
            )
    # Every cell's replacements from below lifted to its node's layer in one climb.
    lifted = _each_lifted(cg, lowers, [key[1] for key in keys], parent_ts)
    replaced, was_stale, names_now, unreplaced = {}, {}, {}, []
    for (node, node_layer, layer), lower in zip(keys, lifted):
        layer_partners = held[node][layer]
        stale_partners = layer_partners[isin(layer_partners, stale)]
        if (node, layer) in recorded:
            was_stale[(node, layer)] = stale_partners
        else:
            # Where no child records an edge at all, nothing replaces a cx partner.
            if stale_partners.size:
                why = Unresolved.NO_CHILD_EDGE
                unreplaced.append(Unreplaced(node, layer, why, stale_partners))
        partners = np.concatenate([*found[(node, layer)], lower])
        replaced[(node, layer)] = _unheld(
            cg, unique(partners), current[(node, layer)], node_layer, parent_ts
        )
        names_now[(node, layer)] = np.concatenate(
            [current[(node, layer)], replaced[(node, layer)]]
        )
    # A stale cx partner stood for an edge. With no node over any of its supervoxels among
    # the node's cx partners now, nothing below accounts for that edge: it is not found.
    # One that has such a node is taken as replaced; the cx edges say which piece has it.
    for (node, layer), lost in _lost_names(cg, was_stale, names_now, parent_ts).items():
        if lost.size:
            why = Unresolved.NO_REPLACEMENT
            unreplaced.append(Unreplaced(node, layer, why, lost))
    if unreplaced:
        unresolved(unreplaced)
    return replaced


def _child_names(
    cg, children: np.ndarray, layers: set[int], parent_ts
) -> dict[int, dict[int, np.ndarray]]:
    """The cx partners of each of `children` at each of `layers`, as of `parent_ts`."""
    cells = cg.get_cross_chunk_edges(children, time_stamp=parent_ts)
    return {
        child: {at: e[:, 1] for at, e in of_child.items() if at in layers and len(e)}
        for child, of_child in cells.items()
    }


def _lifted(
    cg,
    wanted: dict[int, set[int]],
    nodes: np.ndarray,
    node_layers: np.ndarray,
    children_d: dict[int, np.ndarray],
    child_named: dict[int, dict[int, np.ndarray]],
    judged: Staleness,
    parent_ts,
) -> list[_Told]:
    """
    What every child tells of its node at each wanted layer, each cx partner lifted to the
    node's layer: one climb for all the nodes, each partner to its own node's layer. One
    already judged stale is not climbed and lifts to 0.
    """
    keys, given, lift_to = [], [], []
    for node_layer in unique(node_layers):
        for node in nodes[node_layers == node_layer]:
            for layer in wanted[node]:
                for child in children_d[node]:
                    if layer in child_named[child]:
                        keys.append((node, layer, child))
                        given.append(child_named[child][layer])
                        lift_to.append(node_layer)
    if not keys:
        return []
    partners = np.concatenate([types.empty_1d, *given])
    partners[judged.known_stale(partners, mask=True)] = 0
    bounds = np.cumsum([len(part) for part in given])[:-1]
    lifted = _each_lifted(cg, np.split(partners, bounds), lift_to, parent_ts)
    return [_Told(*key, part, lift) for key, part, lift in zip(keys, given, lifted)]


def _each_lifted(
    cg, parts: list[np.ndarray], layers: list[int], parent_ts
) -> list[np.ndarray]:
    """
    `get_new_nodes` of each of `parts` to its layer in `layers`, all of them in one
    climb, a piece for each part in order.
    """
    sizes = [len(part) for part in parts]
    every = np.concatenate([types.empty_1d, *parts])
    lifted = get_new_nodes(cg, every, np.repeat(layers, sizes), parent_ts)
    return np.split(lifted, np.cumsum(sizes)[:-1]) if parts else []


def _stale_lifts(
    told: list[_Told], current: dict[tuple[int, int], np.ndarray], judged: Staleness
) -> np.ndarray:
    """
    The stale ones among the lifts not yet among a node's cx partners. A lift among them
    is not judged: it stands for an edge the node has.
    """
    unheld = [
        one.lifted[~isin(one.lifted, current[(one.node, one.layer)])] for one in told
    ]
    unheld = np.concatenate([types.empty_1d, *unheld])
    return judged.among(unheld[unheld != 0])


def _from_below(
    cg,
    told: list[_Told],
    stale_lifts: np.ndarray,
    child_named: dict[int, dict[int, np.ndarray]],
    parent_ts,
    judged: Staleness,
    atomic_cross_edges_stored: bool,
    *,
    unresolved: UnresolvedFn,
) -> tuple[dict[tuple[int, int], list[np.ndarray]], dict[tuple[int, int], np.ndarray]]:
    """
    The current lifts of each node and layer, and, by child and layer, the replacements
    of every child's cx partner that is stale or lifts to a stale node: `_replacements` on
    the children.
    """
    stale_below, deeper = [types.empty_1d], defaultdict(set)
    found = defaultdict(lambda: [types.empty_1d])
    for one in told:
        is_stale = (one.lifted == 0) | isin(one.lifted, stale_lifts)
        found[(one.node, one.layer)].append(one.lifted[~is_stale])
        if is_stale.any():
            stale_below.append(one.partners[is_stale])
            deeper[one.child].add(one.layer)
    below = _replacements(
        cg,
        child_named,
        deeper,
        unique(np.concatenate(stale_below)),
        parent_ts,
        judged,
        atomic_cross_edges_stored,
        unresolved=unresolved,
    )
    return found, below


def _as_edges(replaced: dict[tuple[int, int], np.ndarray], layer: int = None):
    """`replaced` as rows [[node, cx partner]], of one layer when `layer` is given."""
    rows = [types.empty_2d]
    for (node, at), partners in replaced.items():
        if layer is None or at == layer:
            rows.append(cx_rows(node, partners))
    return np.concatenate(rows).astype(basetypes.NODE_ID)


def resolve_names(
    cg,
    cells: dict[tuple[int, int], np.ndarray],
    stale: np.ndarray,
    parent_ts,
    judged: Staleness,
    *,
    unresolved: UnresolvedFn,
) -> dict[tuple[int, int], np.ndarray]:
    """
    By node and layer, the cx edges in `cells` holding one of `stale`, those cx partners
    replaced as any stale one is: from the cx edges below, a level 2 node's from its
    supervoxel edges; `unresolved` takes one nothing takes the place of.
    """
    held, wanted = defaultdict(dict), defaultdict(set)
    for (node, layer), partners in cells.items():
        if isin(partners, stale).any():
            held[node][layer] = partners
            wanted[node].add(layer)
    if not wanted:
        return {}
    resolved = {}
    replaced = _replacements(
        cg, held, wanted, stale, parent_ts, judged, unresolved=unresolved
    )
    for (node, layer), partners in replaced.items():
        judged.current(partners)
        layer_partners = held[node][layer]
        resolved[(node, layer)] = union1d(
            layer_partners[~isin(layer_partners, stale)], partners
        )
    return resolved


def get_latest_edges_wrapper(
    cg,
    cx_edges_d: dict[int, np.ndarray],
    parent_ts: datetime.datetime = None,
    *,
    judged: Staleness = None,
    atomic_cross_edges_stored: bool = False,
    unresolved: UnresolvedFn,
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """
    The edges of `cx_edges_d` with each stale cx partner of a current source replaced by
    the latest, and the nodes they hold; `judged`, an edit's record of the cx partners it
    has judged, spares judging one twice. `atomic_cross_edges_stored` is the upgrade's
    alone to set: a version 2 graph stores each level 2 node's supervoxel cross edges with
    it, and a version 3 graph expires them. `unresolved` takes each stale cx partner
    nothing takes the place of: the caller decides what that means.
    """
    all_edges = np.concatenate(list(cx_edges_d.values()))
    all_edge_nodes = unique(all_edges)
    if judged is None:
        judged = Staleness(cg, parent_ts)
    all_stale_nodes = judged.among(all_edge_nodes)
    if all_stale_nodes.size == 0:
        return cx_edges_d, all_edge_nodes

    kept, held, wanted = _naming_stale(cx_edges_d, all_stale_nodes)
    judged.met = judged.met or bool(wanted)
    replaced = _replacements(
        cg,
        held,
        wanted,
        all_stale_nodes,
        parent_ts,
        judged,
        atomic_cross_edges_stored,
        unresolved=unresolved,
    )
    for (node, layer), partners in replaced.items():
        judged.current(partners)
        logger.debug(
            f"{node} at layer {layer}: stale partners -> {partners}; {parent_ts}"
        )

    nodes = [types.empty_1d]
    new_cx_edges_d = {0: types.empty_2d}
    for layer, parts in kept.items():
        parts.append(_as_edges(replaced, layer))
        new_cx_edges_d[layer] = np.concatenate(parts).astype(basetypes.NODE_ID)
        nodes.append(unique(new_cx_edges_d[layer]))
    return new_cx_edges_d, np.concatenate(nodes)


def _naming_stale(
    cx_edges_d: dict[int, np.ndarray], stale: np.ndarray
) -> tuple[
    dict[int, list[np.ndarray]], dict[int, dict[int, np.ndarray]], dict[int, set[int]]
]:
    """
    The edges of `cx_edges_d` sorted three ways: by layer, those kept as they are, an
    edge from a stale node or one with no stale cx partner; every cx partner, by layer, of
    each current node with a stale one; and the layers each such node has one at.
    """
    kept = {}
    held, wanted = defaultdict(dict), defaultdict(set)
    for layer, _cx_edges in cx_edges_d.items():
        if _cx_edges.size == 0:
            continue
        stale_source_mask = isin(_cx_edges[:, 0], stale)
        current = _cx_edges[~stale_source_mask]
        stale_destination_mask = isin(current[:, 1], stale)
        kept[layer] = [_cx_edges[stale_source_mask], current[~stale_destination_mask]]
        for node in unique(current[stale_destination_mask][:, 0]):
            held[node][layer] = current[current[:, 0] == node][:, 1]
            wanted[node].add(layer)
    return kept, held, wanted


def left_out(cg, pairs: np.ndarray, parent_ts) -> dict[int, np.ndarray]:
    """
    Of supervoxel cross `pairs` that read inactive, near ends first, the edges the near
    ends' level 2 nodes were made without: by layer, rows of the far end's level 2 node
    and the near end's. The edit that made the near node read the pair inactive too and
    wrote it on neither end, so the far node alone still holds it, by a node replaced
    since; `_left_apart` says which of those were edges. It reads nothing an open edit
    stated, so it can run beside one.
    The cell form: `ChunkedGraph.get_cross_chunk_edges`.
    """
    found = {}
    if len(pairs) == 0:
        return found
    layers = np.asarray(cg.get_cross_chunk_edges_layer(pairs))
    nodes = cg.get_parents(pairs.ravel(), time_stamp=parent_ts, stored=True)
    nodes = np.asarray(nodes, dtype=basetypes.NODE_ID).reshape(-1, 2)
    at, held = _held_over(cg, pairs[:, 0], nodes, layers, parent_ts)
    every, near = np.arange(len(at), dtype=basetypes.NODE_ID), pairs[at, 0]
    over = _lie_over(cg, held, every, near, np.column_stack([every, near]))
    at, held = at[over], held[over]
    rows = np.column_stack([nodes[at, 1], layers[at].astype(basetypes.NODE_ID)])
    for far, layer in unique(rows, axis=0):
        mine = (nodes[at, 1] == far) & (layers[at] == layer)
        ends, place = unique(at[mine], return_inverse=True)
        partners, column = unique(held[mine], return_inverse=True)
        under = np.zeros((len(ends), len(partners)), dtype=bool)
        under[place, column] = True
        near = _left_apart(cg, pairs[ends][:, ::-1], under, partners, parent_ts)
        if near.size:
            near = unique(nodes[ends[isin(pairs[ends, 0], near)], 0])
            found.setdefault(int(layer), []).append(cx_rows(far, near))
    return {layer: np.concatenate(rows) for layer, rows in found.items()}


def _held_over(
    cg, near: np.ndarray, nodes: np.ndarray, layers: np.ndarray, parent_ts
) -> tuple[np.ndarray, np.ndarray]:
    """
    For supervoxel pairs, their `near` ends, level 2 `nodes`, near and far, and `layers`:
    the place of each, repeated, with each cx partner of its far node at its layer whose
    chunk lies over the near end and which is not a node over it now.
    """
    cells = cg.get_cross_chunk_edges(
        unique(nodes[:, 1]), time_stamp=parent_ts, stored=True
    )
    keys = np.column_stack([nodes[:, 1], layers.astype(basetypes.NODE_ID)])
    keys, key_of = unique(keys, axis=0, return_inverse=True)
    held = [
        unique(cells[far].get(int(layer), types.empty_2d)[:, 1]) for far, layer in keys
    ]
    key_of = key_of.ravel()
    at = np.repeat(np.arange(len(near)), np.array([len(one) for one in held])[key_of])
    partners = np.concatenate([types.empty_1d, *(held[key] for key in key_of)])
    partners = partners.astype(basetypes.NODE_ID)
    low, corners = cg.get_chunk_layers_and_coordinates(near)
    above, coords = cg.get_chunk_layers_and_coordinates(partners)
    over = get_chunk_coords_over(cg.meta, corners[at], low[at], above)
    here = (coords == over).all(axis=1)
    at, partners = at[here], partners[here]
    if at.size:
        starts, place = unique(nodes[at, 0], return_inverse=True)
        top = cg.meta.layer_count - 1
        lines = _lines(cg, starts, top, parent_ts, stored=True)
        old = ~(lines[:, place] == partners).any(axis=0)
        at, partners = at[old], partners[old]
    return at, partners
