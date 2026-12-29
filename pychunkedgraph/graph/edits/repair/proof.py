"""
Whether supervoxel edges back a cx edge: the false-edge test, the proof that no
supervoxel edge joins two sides, and the edit's answer to what resolution cannot replace.
"""

import datetime
from contextlib import suppress
from functools import partial
from typing import NamedTuple

import numpy as np
from kvdbclient.id_arrays import find_sorted, isin, setdiff1d, union1d, unique
from kvdbclient.overlap import Begun

from .... import get_logger
from ... import basetypes
from ... import types
from ...cache import added_pairs, beside, new_nodes
from ...chunks.hierarchy import get_chunk_coords_over
from ...chunks.utils import get_chunk_ids_from_coords
from ...edges.stale import Unreplaced, Unresolved, UnresolvedFn
from ...edges.stale import _lines, get_new_nodes, lay_under
from ...edges.utils import active_pairs, both_ways, cx_cells, cx_columns, cx_rows
from ...edges.utils import edge_file_pairs, flat
from ...edges.utils import in2d, in2d_either_way, listed_by, listing_index
from ...edges.utils import sole_listers

from .exceptions import DamagedHierarchy
from .history import still_edges, untouched_joins
from .records import UNRESOLVED, Damage, Finding

logger = get_logger(__name__)
NODE_ID = basetypes.NODE_ID


# The chunks of a proof's first read; each read after it takes twice as many.
_FIRST_BATCH = 16
# How many supervoxel edges are asked at first behind a cx edge to a node above level 2,
# which does not list their far ends itself.
_FIRST_EDGES = 4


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
    return unique(cg.get_l2children(nodes, include_level2=True))


def _near(cg, level2: np.ndarray, others: np.ndarray) -> np.ndarray:
    """
    Those of the level 2 nodes `level2` in a chunk within one, on every axis, of a chunk
    of the level 2 nodes `others`, those in a chunk of `others` first. It rests on one
    fact: every edge of a chunk's edge file joins supervoxels of one chunk or of two that
    share a face.
    """
    if level2.size == 0 or others.size == 0:
        return types.empty_1d
    mine, theirs = map(cg.get_chunk_coordinates_multiple, (level2, others))
    # A chunk as one number: along an axis they count from 1, 0 left for one beside them.
    span = max(mine.max(), theirs.max()) + 3
    unit = np.array([span * span, span, 1])
    # Every offset of at most one on each axis, the chunk itself included.
    steps = (np.indices((3, 3, 3)).reshape(3, -1).T - 1) @ unit
    mine, theirs = (mine + 1) @ unit, unique((theirs + 1) @ unit)
    # A chunk's distance from `others`: 0 in one of their chunks, 1 beside one, 2 beyond.
    beside = np.where(isin(mine, theirs[:, None] + steps), 1, 2)
    distance = np.where(isin(mine, theirs), 0, beside)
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
    rows = cg.get_edges_from_edits(unique(chunks), parent_ts)
    held = [chunk for chunk, edges in rows.items() if edges.get_pairs().size]
    stored = isin(chunks, np.array(held, dtype=basetypes.NODE_ID))
    mine = cg.get_chunk_coordinates_multiple(level2)
    ends = cg.get_chunk_coordinates_multiple(added_pairs(cg).ravel())
    _, chunk = unique(np.concatenate([mine, ends]), axis=0, return_inverse=True)
    chunk = chunk.reshape(-1)
    added = isin(chunk[: len(mine)], chunk[len(mine) :])
    return level2[stored | added]


def _batches(cg, level2: np.ndarray, others: np.ndarray) -> list[np.ndarray]:
    """
    Those of the level 2 nodes `level2` `_near` the level 2 nodes `others`, a read at a
    time: by whole chunks, nearest first, `_FIRST_BATCH` chunks and then twice as many
    each read.
    """
    slab = _near(cg, level2, others)
    chunks = cg.get_chunk_ids_from_node_ids(slab)
    _, first, inverse = unique(chunks, return_index=True, return_inverse=True)
    # Each slab node's chunk by its place in the slab's order, nearest first.
    rank = np.argsort(np.argsort(first))[inverse.reshape(-1)]
    batches, start, size = [], 0, _FIRST_BATCH
    while start < first.size:
        batches.append(slab[(rank >= start) & (rank < start + size)])
        start, size = start + size, 2 * size
    return batches


class _Sides(NamedTuple):
    """
    What one proof asks: whether a supervoxel edge joins two sides. `read`, level 2 nodes,
    is the side whose edges are read, the one with fewer of them, and `others` the level 2
    nodes of the other; an edge joins them when it leads under one of `onto`, the nodes
    over `others`: one alone, as it was made, with `as_made`, else as the open edit leaves
    them.
    """

    read: np.ndarray
    others: np.ndarray
    onto: np.ndarray
    as_made: bool = False


def _leading(cg, svs, at, asked: list[_Sides], parent_ts) -> np.ndarray:
    """Whether each of the supervoxels `svs` lies under one of the nodes `onto` of the one
    of `asked` whose place is in step in `at`: at most two climbs for all."""
    under = np.zeros(len(svs), dtype=bool)
    as_made = np.array([one.as_made for one in asked])[at]
    if as_made.any():
        onto = np.array([one.onto[0] for one in asked], dtype=NODE_ID)
        under[as_made] = lay_under(cg, svs[as_made], onto[at[as_made]])
    if not as_made.all():
        left = [one.onto if not one.as_made else types.empty_1d for one in asked]
        onto = np.column_stack(flat(left, np.arange(len(asked), dtype=NODE_ID)))
        ends, place = unique(svs[~as_made], return_inverse=True)
        lines = _lines(cg, ends, cg.get_chunk_layers(onto[:, 0]).max(), parent_ts)
        for line in lines:
            under[~as_made] |= in2d(np.column_stack([line[place], at[~as_made]]), onto)
    return under


def _joining(
    cg, asked: list[_Sides], batch: dict[int, np.ndarray], parent_ts, removed
) -> list[int]:
    """
    The places in `asked` of those an edge that counts joins, among the edges of the level
    2 nodes `batch` holds for each, by one read of them all; and of those that cannot be
    told, `_edge_pairs` raising `ValueError` on their nodes alone, as on a supervoxel two
    of them list.
    """
    nodes = unique(np.concatenate([types.empty_1d, *batch.values()]))
    if nodes.size == 0:
        return []
    try:
        pairs = _edge_pairs(cg, nodes, parent_ts)
    except ValueError:
        if len(batch) == 1:
            return list(batch)
        each = [
            _joining(cg, asked, {at: batch[at]}, parent_ts, removed) for at in batch
        ]
        return [at for one in each for at in one]
    held = [(at, pairs[node]) for at, side in batch.items() for node in side.tolist()]
    # An id's type: beside ids, a place of another would turn them to floats.
    at = np.array([at for at, _ in held], dtype=NODE_ID)
    at = np.repeat(at, [len(one) for _, one in held])
    pairs = np.concatenate([one for _, one in held]).astype(NODE_ID)
    leading = _leading(cg, pairs[:, 1], at, asked, parent_ts)
    pairs, at = pairs[leading], at[leading]
    return unique(at[_counted(cg, pairs, parent_ts, removed)]).tolist()


def _none_joined(
    cg, asked: list[_Sides], parent_ts, removed: np.ndarray = types.empty_2d
) -> np.ndarray:
    """
    Whether no supervoxel edge that counts joins the two sides of each of `asked`, all of
    them read together: a batch of `_batches` each at a time, until one of its edges joins
    them, then, of those none did, the nodes `_edited` gives of the rest. One that cannot
    be told is not proved.
    """
    apart = np.ones(len(asked), dtype=bool)
    batches = [_batches(cg, one.read, one.others) for one in asked]
    for step in range(max(map(len, batches), default=0)):
        left = [at for at in np.flatnonzero(apart) if step < len(batches[at])]
        batch = {at: batches[at][step] for at in left}
        apart[_joining(cg, asked, batch, parent_ts, removed)] = False
    left = np.flatnonzero(apart).tolist()
    read = [np.concatenate([types.empty_1d, *batches[at]]) for at in left]
    rest = [setdiff1d(asked[at].read, one) for at, one in zip(left, read)]
    edited = _edited(cg, unique(np.concatenate([types.empty_1d, *rest])), parent_ts)
    batch = {at: one[isin(one, edited)] for at, one in zip(left, rest)}
    batch = {at: one for at, one in batch.items() if one.size}
    apart[_joining(cg, asked, batch, parent_ts, removed)] = False
    return apart


def _counted(cg, pairs: np.ndarray, parent_ts, removed: np.ndarray) -> np.ndarray:
    """Whether each of the supervoxel cross `pairs` counts as an edge of an object: one by
    its history, `still_edges`, or one the open edit adds, and none it cuts, `removed`.
    """
    if len(pairs) == 0:
        return np.zeros(0, dtype=bool)
    added = np.asarray(added_pairs(cg), dtype=NODE_ID).reshape(-1, 2)
    counted = in2d(pairs, both_ways(added)) | still_edges(cg, pairs, parent_ts)
    return counted & ~in2d_either_way(pairs, removed)


def _reads(one: np.ndarray, other: np.ndarray) -> bool:
    """Whether a proof reads the side `one`, level 2 nodes, against the side `other`: the
    side with fewer of them, `one` on a tie."""
    return one.size <= other.size


def _ends_of(cg, edges: np.ndarray) -> list[_Sides]:
    """
    What asks whether a supervoxel edge joins the two ends of each of the cx edges
    `edges`, rows of a node and a cx partner of it, replaced or live. Every edge joining
    two subtrees is among the cross edges of either one's level 2 nodes, so the side with
    fewer of them, the node's on a tie, is read. A partner the open edit made has no
    stored time and is read as the edit leaves it.
    """
    # One walk of all fills the request's cache for the walk of each.
    _level2_under(cg, unique(edges))
    under = {node: _level2_under(cg, node[None]) for node in unique(edges)}
    as_made = ~isin(edges[:, 1], new_nodes(cg))
    asked = []
    for (node, partner), stored in zip(edges, as_made.tolist()):
        mine, theirs = under[node], under[partner]
        if _reads(mine, theirs):
            asked.append(_Sides(mine, theirs, partner[None], stored))
        else:
            asked.append(_Sides(theirs, mine, node[None]))
    return asked


def _unjoined(
    cg, edges: np.ndarray, parent_ts, removed: np.ndarray = types.empty_2d
) -> np.ndarray:
    """
    Whether each of the cx edges `edges`, as `_ends_of` takes them, is proved false: no
    supervoxel edge joins the two, less `removed`, those the open edit cuts, whatever any
    cx edges above level 2 say. All of them are read together; a reader `ValueError` is
    undecided, and not proved.
    """
    edges = np.asarray(edges, dtype=NODE_ID).reshape(-1, 2)
    return _none_joined(cg, _ends_of(cg, edges), parent_ts, removed)


def joining(cg, node: np.uint64, partner: np.uint64, parent_ts) -> np.ndarray | None:
    """
    Every supervoxel edge that counts and joins `node` to its cx partner `partner`, the
    end under `node` first: none where `_unjoined` proves the cx edge false, and None
    where a read cannot settle it.
    """
    [side] = _ends_of(cg, np.array([[node, partner]], dtype=NODE_ID))
    near = _near(cg, side.read, side.others)
    rest = _edited(cg, setdiff1d(side.read, near), parent_ts)
    nodes = unique(np.concatenate([near, rest]).astype(NODE_ID))
    if nodes.size == 0:
        return types.empty_2d
    try:
        held = _edge_pairs(cg, nodes, parent_ts)
    except ValueError:
        return None
    pairs = np.concatenate([types.empty_2d, *held.values()]).astype(NODE_ID)
    at = np.zeros(len(pairs), dtype=NODE_ID)
    pairs = pairs[_leading(cg, pairs[:, 1], at, [side], parent_ts)]
    pairs = pairs[_counted(cg, pairs, parent_ts, types.empty_2d)]
    # The side read is the partner's where that one has fewer level 2 nodes.
    return pairs if side.onto[0] == partner else pairs[:, ::-1]


def _led_there(
    cg, nodes: np.ndarray, edges: np.ndarray, parent_ts
) -> tuple[np.ndarray, np.ndarray]:
    """
    The cx partners the cells of `nodes` hold at the layer of the edge in step in `edges`,
    rows of a node, a layer and a cx partner, that lead to that partner: one that lies
    under it now, or whose first supervoxel does; and the place of each one's holder.
    """
    cells = cg.get_cross_chunk_edges(unique(nodes), time_stamp=parent_ts)
    held = [
        cells[node].get(int(layer), types.empty_2d)[:, 1]
        for node, layer in zip(nodes, edges[:, 1])
    ]
    partners, place = flat(held, np.arange(len(nodes)))
    if partners.size == 0:
        return partners, place
    onto = edges[place, 2]
    layers, coords = cg.get_chunk_layers_and_coordinates(partners)
    tops, corners = cg.get_chunk_layers_and_coordinates(onto)
    # Chunks nest: a partner whose chunk lies apart from `onto`'s has nothing under it.
    near = (
        get_chunk_coords_over(cg.meta, coords, layers, tops)
        == get_chunk_coords_over(cg.meta, corners, tops, layers)
    ).all(axis=1)
    partners, place, onto, tops = partners[near], place[near], onto[near], tops[near]
    leads = get_new_nodes(cg, partners, tops, parent_ts) == onto
    # A replaced partner's own parents lead away: its first supervoxel is where it went.
    left = np.flatnonzero(~leads)
    lists = cg.get_children(unique(partners[left])) if left.size else {}
    left = left[np.array([len(lists[one]) > 0 for one in partners[left]], dtype=bool)]
    if left.size:
        stale, at = unique(partners[left], return_inverse=True)
        first = cg.get_single_leaf_multiple(stale)[at]
        leads[left] = get_new_nodes(cg, first, tops[left], parent_ts) == onto[left]
    return partners[leads], place[leads]


def backed(
    cg, edges: np.ndarray, parent_ts, removed: np.ndarray = types.empty_2d
) -> np.ndarray:
    """
    Whether a supervoxel edge that counts stands behind each of `edges`, rows of a node, a
    layer and a cx partner of it there: most that are true `_met_below` meets in a few
    reads, and `_unjoined` tells the rest.
    """
    if len(edges) == 0:
        return np.zeros(0, dtype=bool)
    met = _met_below(cg, edges, parent_ts, removed)
    met[~met] = ~_unjoined(cg, edges[~met][:, [0, 2]], parent_ts, removed)
    return met


def _met_below(cg, edges: np.ndarray, parent_ts, removed: np.ndarray) -> np.ndarray:
    """
    Whether a supervoxel edge that counts is met behind each of `edges`, as `backed` takes
    them, down one chain of children whose own cx edges lead to the partner. At level 2
    an edge of the ingest no edit has touched is met with no edge file read. It proves
    none false.
    """
    met = np.zeros(len(edges), dtype=bool)
    nodes, at = edges[:, 0], np.arange(len(edges))
    while (upper := cg.get_chunk_layers(nodes) > 2).any():
        lists = cg.get_children(unique(nodes[upper]))
        listed, place = flat([lists[node] for node in nodes[upper]], at[upper])
        leads = unique(_led_there(cg, listed, edges[place], parent_ts)[1])
        place, first = unique(place[leads], return_index=True)
        nodes = np.concatenate([nodes[~upper], listed[leads][first]])
        at = np.concatenate([at[~upper], place])
    partners, place = _led_there(cg, nodes, edges[at], parent_ts)
    low = cg.get_chunk_layers(partners) == 2
    partners, place = partners[low], place[low]
    layers = edges[at[place], 1]
    known = untouched_joins(cg, nodes[place], layers, partners, parent_ts)
    met[at[place[known]]] = True
    left = ~met[at]
    nodes, at = nodes[left], at[left]
    if nodes.size == 0:
        return met
    try:
        of_node = _edge_pairs(cg, unique(nodes), parent_ts)
    except ValueError:
        return met
    held = [of_node[node] for node in nodes]
    pairs = np.concatenate([types.empty_2d, *held]).astype(NODE_ID)
    at = np.repeat(at, [len(one) for one in held])
    across = np.asarray(cg.get_cross_chunk_edges_layer(pairs)) == edges[at, 1]
    pairs, at = pairs[across], at[across]
    onto = edges[at, 2]
    under = get_new_nodes(cg, pairs[:, 1], cg.get_chunk_layers(onto), parent_ts) == onto
    pairs, at = pairs[under], at[under]
    # One pair tells an edge, and nearly any of a true one's does: the first of each is
    # asked before the rest.
    _, first = unique(at, return_index=True)
    met[at[first[_counted(cg, pairs[first], parent_ts, removed)]]] = True
    left = ~met[at]
    met[at[left][_counted(cg, pairs[left], parent_ts, removed)]] = True
    return met


def _apart(cg, sides: list[tuple[np.ndarray, np.ndarray]], parent_ts) -> np.ndarray:
    """
    Of each of `sides`, two arrays of live nodes, whether no supervoxel edge joins a level
    2 node under one to one under the other: the side with fewer level 2 nodes, the first
    on a tie, is read up to its first joining edge, those of all of `sides` together. A
    reader `ValueError` is undecided, and not apart.
    """
    if not sides:
        return np.zeros(0, dtype=bool)
    # One walk of all fills the request's cache for the walk of each.
    _level2_under(cg, unique(np.concatenate([one for both in sides for one in both])))
    asked = []
    for nodes, others in sides:
        one, other = _level2_under(cg, nodes), _level2_under(cg, others)
        if _reads(one, other):
            asked.append(_Sides(one, other, others))
        else:
            asked.append(_Sides(other, one, nodes))
    return _none_joined(cg, asked, parent_ts)


def _alike(rows: np.ndarray, among: np.ndarray, most: int) -> np.ndarray:
    """The places of each of `rows` and of the first `most` of `among` like it, a row for
    each such two, those of one of `rows` in the order of `among`."""
    _, number = unique(np.concatenate([among, rows]), axis=0, return_inverse=True)
    number, asked = np.split(number.reshape(-1), [len(among)])
    order = np.argsort(number, kind="stable")
    start = np.searchsorted(number[order], asked)
    many = np.searchsorted(number[order], asked, side="right") - start
    many = np.minimum(many, most)
    within = np.arange(many.sum()) - np.repeat(np.cumsum(many) - many, many)
    return np.column_stack(
        [np.repeat(np.arange(len(rows)), many), order[np.repeat(start, many) + within]]
    )


class Evidence:
    """
    The supervoxel edges that count for level 2 nodes in one edit, each node's worked out
    once: its chunk's edges active at `time_stamp`, or in a repair, which mends the
    parents that tells by, those still edges by their history; and the pairs the open edit
    adds, which storage does not hold yet, less `removed`, the pairs the edit cuts. None
    of them depends on what the edit states after its pairs, so they can be worked out
    beside it. One edge proves a cx edge, and `met` asks after no more where it finds one;
    `of` tells all of them, each a climb of its two ends.
    """

    def __init__(
        self,
        cg,
        time_stamp: datetime.datetime | None,
        removed: np.ndarray,
        repaired: bool = False,
    ) -> None:
        self.time_stamp, self.repaired = time_stamp, repaired
        self._counts = still_edges if repaired else partial(active_pairs, stored=True)
        self._cg = cg
        self.removed = np.asarray(removed, dtype=basetypes.NODE_ID).reshape(-1, 2)
        #: Each node's pairs, whether they count or not; and those that count.
        self._held: dict[int, np.ndarray] = {}
        self._pairs: dict[int, np.ndarray] = {}
        #: The far ends of the pairs climbed from, whose rows are read.
        self._climbed = types.empty_1d
        self._begun: list[tuple[set[int], Begun]] = []

    def given(self, pairs: dict[int, np.ndarray]) -> None:
        """Take `pairs`, by node, as those counted of it, its own supervoxel first: a
        caller that has read a node's active pairs already."""
        self._pairs.update(pairs)

    def begin(self, nodes: np.ndarray) -> Begun | None:
        """Read what tells the pairs of those of `nodes` not begun yet beside the edit,
        for `met` and `of` to go on from; None when there is none."""
        begun = {node for held, _ in self._begun for node in held}
        new = set(np.asarray(nodes).tolist()) - begun
        if not new:
            return None
        asked = np.array(sorted(new), dtype=NODE_ID)
        if self.repaired:
            work = partial(self._work_out, asked)
        else:
            # What the edit has stated by now of the nodes it made, before it states more.
            made = asked[isin(asked, new_nodes(self._cg))]
            cells = self._cg.get_cross_chunk_edges(made, time_stamp=self.time_stamp)
            work = partial(self._foresee, asked, cells)
        self._begun.append((new, beside(self._cg, work)))
        return self._begun[-1][1]

    def _foresee(self, nodes: np.ndarray, made: dict[int, dict]) -> None:
        """
        Hold the pairs of `nodes`, and climb from the first behind each cx edge they have:
        by the cells `made` gives of those the edit made, by storage's of any other. The
        edit restates most of these cx edges, some to partners it makes anew, and `met`
        then finds the rows it asks for read.
        """
        stored = nodes[~isin(nodes, np.fromiter(made, dtype=NODE_ID, count=len(made)))]
        cells = self._cg.get_cross_chunk_edges(
            stored, stored=True, time_stamp=self.time_stamp
        )
        holders, pairs = self._hold(nodes)
        cx = cx_columns([*cx_cells(made), *cx_cells(cells)])
        self._count(pairs[unique(self._first(holders, pairs, *cx)[:, 1])])

    def _wait_for(self, nodes: np.ndarray) -> None:
        """Take in what was begun of any of `nodes`."""
        for held, begun in self._begun:
            if held.intersection(nodes.tolist()) and not begun.done:
                # What it raises, if it is a node's asked here, is raised again later.
                with suppress(Exception):
                    begun.result()

    def met(
        self, nodes: np.ndarray, layers: np.ndarray, partners: np.ndarray
    ) -> np.ndarray:
        """
        Whether one of the first pairs asked behind each of the cx edges given in step, a
        level 2 node's of `nodes` at a layer to a partner, counts and leads there: of the
        node's pairs at the layer one whose far end the partner lists, or `_FIRST_EDGES`
        whose far ends lie in its chunk; of those climbed from before, where there are.
        It proves none unbacked. False for each where the nodes' pairs are told already,
        and in a repair, which asks them all at once. Raises `ListedTwice` when two of
        `nodes` list one supervoxel.
        """
        asked, found = unique(nodes), np.zeros(nodes.size, dtype=bool)
        if self.repaired or all(node in self._pairs for node in asked.tolist()):
            return found
        sole_listers(self._cg.get_children(asked))
        self._wait_for(asked)
        holders, pairs = self._hold(asked)
        chosen = self._first(holders, pairs, nodes, layers, partners)
        first = unique(chosen[:, 1])
        first = first[self._count(pairs[first])]
        at = unique(chosen[isin(chosen[:, 1], first), 0])
        if at.size:
            cx = nodes[at], layers[at], partners[at]
            found[at] = _led_to(
                self._cg, holders[first], pairs[first], cx, self.time_stamp
            )
        return found

    def _first(self, holders, pairs, nodes, layers, partners) -> np.ndarray:
        """
        The pairs `met` asks at first behind each cx edge, rows of the edge's place and
        the pair's: of those climbed from before, or else by the order of its chunk.
        """
        cg = self._cg
        known = isin(pairs[:, 1], self._climbed)
        asked = np.argsort(~known, kind="stable")
        ends, known = pairs[asked, 1], known[asked]
        pair_layers = np.asarray(cg.get_cross_chunk_edges_layer(pairs), dtype=NODE_ID)
        tops, spans = cg.get_chunk_layers_and_coordinates(partners)
        end_layers, corners = cg.get_chunk_layers_and_coordinates(ends)
        found = [np.zeros((0, 2), dtype=np.int64)]
        for top in unique(tops).tolist():
            at = np.flatnonzero(tops == top)
            if top == 2:
                # It lists the far ends that prove it, so any one of these does.
                lists = cg.get_children(unique(partners[at]))
                under, over = listed_by(listing_index(lists), ends), partners[at]
            else:
                corner = get_chunk_coords_over(cg.meta, corners, end_layers, top)
                under = get_chunk_ids_from_coords(cg.meta, top, corner)
                over = get_chunk_ids_from_coords(cg.meta, top, spans[at])
            cx = np.column_stack([nodes[at], np.asarray(layers, NODE_ID)[at], over])
            among = np.column_stack([holders[asked], pair_layers[asked], under])
            two = _alike(cx, among, 1 if top == 2 else _FIRST_EDGES)
            # Where some of an edge's were climbed from before, these alone.
            any_known = np.zeros(at.size, dtype=bool)
            any_known[two[known[two[:, 1]], 0]] = True
            two = two[known[two[:, 1]] | ~any_known[two[:, 0]]]
            found.append(np.column_stack([at[two[:, 0]], asked[two[:, 1]]]))
        found = np.concatenate(found)
        self._climbed = union1d(self._climbed, pairs[found[:, 1], 1])
        return found

    def _hold(self, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each of `nodes`, once for each of its pairs, and beside it the pair, its own
        supervoxel first, whether it counts or not: each its chunk holds or the open edit
        adds, but those the edit cuts."""
        new = [node for node in nodes.tolist() if node not in self._held]
        if new:
            of_new = _edge_pairs(self._cg, np.array(new, NODE_ID), self.time_stamp)
            for node, pairs in of_new.items():
                self._held[int(node)] = pairs[~in2d_either_way(pairs, self.removed)]
        pairs = [self._held[node] for node in nodes.tolist()]
        holders = np.repeat(nodes, [len(one) for one in pairs])
        return holders, np.concatenate([types.empty_2d, *pairs]).astype(NODE_ID)

    def _count(self, pairs: np.ndarray) -> np.ndarray:
        """Whether each of `pairs` counts."""
        added = np.asarray(added_pairs(self._cg), dtype=NODE_ID).reshape(-1, 2)
        counted = self._counts(self._cg, pairs, self.time_stamp)
        return counted | in2d(pairs, both_ways(added))

    def of(self, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Each of `nodes`, once for each of its pairs, and beside it the pair, its own
        supervoxel first: by the nodes' order, then the order its chunk's edges give.
        Raises `ListedTwice` when two of `nodes` list one supervoxel.
        """
        sole_listers(self._cg.get_children(nodes))
        self._wait_for(nodes)
        self._work_out(nodes)
        pairs = [self._pairs[node] for node in nodes.tolist()]
        holders = np.repeat(nodes, [len(one) for one in pairs])
        return holders, np.concatenate([types.empty_2d, *pairs]).astype(NODE_ID)

    def _work_out(self, nodes: np.ndarray) -> None:
        """The pairs counted of each of `nodes` not worked out yet, one climb for all."""
        new = [node for node in np.asarray(nodes).tolist() if node not in self._pairs]
        if not new:
            return
        _, pairs = self._hold(np.array(new, dtype=NODE_ID))
        counted = self._count(pairs)
        ends = np.cumsum([len(self._held[node]) for node in new])[:-1]
        for node, its, kept in zip(new, np.split(pairs, ends), np.split(counted, ends)):
            self._pairs[node] = its[kept]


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
    backed = evidence.met(nodes, layers, partners)
    if (left := ~backed).any():
        holders, pairs = evidence.of(unique(nodes[left]))
        cx = nodes[left], layers[left], partners[left]
        backed[left] = _led_to(cg, holders, pairs, cx, evidence.time_stamp)
    found = []
    for node in unique(nodes[~backed]):
        lost = ~backed & (nodes == node)
        for layer in unique(layers[lost]):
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
    held, asked = unique(holders), unique(partners)
    ends, at = unique(pairs[:, 1], return_inverse=True)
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
    return (node_at >= 0) & isin(numbers, led)


def unresolved_damage(cg, parent_ts, warn: bool = False) -> UnresolvedFn:
    """
    What stale resolution's unreplaced cx partners mean to an edit: they raise as
    damage, all of them at once, or with `warn`, the upgrade's case, are logged, but
    where no child records an edge, which always raises.
    """

    def unresolved(unreplaced: list[Unreplaced]) -> None:
        raised = []
        for one in unreplaced:
            what = f"Edge not found: {_told(one)}; {parent_ts}"
            if warn and one.why is not Unresolved.NO_CHILD_EDGE:
                logger.warning(what)
            else:
                raised.append((what, one))
        if raised:
            # The first says what failed; the findings say the rest.
            found = [_finding(one) for _, one in raised]
            raise DamagedHierarchy(raised[0][0], found)

    return unresolved


def _finding(one: Unreplaced) -> Finding:
    """The finding of `one`: `PARTNER_APART` holds the node beside each partner."""
    apart = one.why is Unresolved.APART
    nodes = cx_rows(one.node, one.lost).ravel() if apart else [one.node, *one.lost]
    return Finding(UNRESOLVED[one.why], one.layer, nodes)


def _told(one: Unreplaced) -> str:
    """`one` in words."""
    node, layer, why, lost = one
    if why is Unresolved.NO_CHILD_EDGE:
        return f"{node} has no child with an edge at layer {layer} in place of {lost}"
    if why is Unresolved.NO_SUPERVOXEL_EDGE:
        return f"{node} has no supervoxel edge at layer {layer} to {lost.tolist()}"
    if why is Unresolved.APART:
        return f"{node} sits apart above layer {layer} from {lost.tolist()}"
    return f"{node} names no node at layer {layer} in place of {lost.tolist()}"
