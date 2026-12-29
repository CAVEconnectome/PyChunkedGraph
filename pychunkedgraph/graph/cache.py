# pylint: disable=invalid-name
"""
The hierarchy one edit has stated and not written yet.

`request_scope` opens one read cache of storage rows on a graph object, for a whole
request. `edit_scope` opens an edit on a graph object. Inside it the write functions state
facts, `newest_cells` answers a stated node from the edit and any other from storage, and
`pending_rows` builds the rows of the edit's final state. A
repair's corrections of storage are kept apart from those facts: every read answers
them, a `stored=True` one included, but for one of a time before theirs, which storage
answers as it was, and no row carries them. Nothing outside this module
reads or writes that state. An edit keeps one thing that is not hierarchy, `gate_s`, how
long its gate took, which `add_gate_time` adds to and the edit's opener reads; a request
keeps the reader of the edge files it has fetched, `edge_files`, and `worked_out`.

An edit's new nodes carry placeholder IDs, `take`n from the maker of new IDs its caller
hands its scope, `edits/ids.py`'s `IdMaker`, until a writing `finish` makes them real and
`swap_ids` puts the real ones in every cell. A scope handed no maker makes no new IDs.
"""

from collections import defaultdict
from contextlib import contextmanager
from functools import partial, wraps
from typing import Callable, NamedTuple

import fastremap
import numpy as np
from kvdbclient import overlap, read_scope
from kvdbclient.base import RowsAlike
from kvdbclient.id_arrays import isin
from kvdbclient.rows import NewestCells

from pychunkedgraph.graph import attributes
from pychunkedgraph.graph import basetypes
from pychunkedgraph.graph import serializers
from pychunkedgraph.graph import types

_PARENT = attributes.Hierarchy.Parent
_CHILD = attributes.Hierarchy.Child
# One column per layer. A cell keyed by the array itself holds `{layer: edges}`,
# a node's cross edges whole.
_CROSS_EDGES = attributes.Connectivity.CrossChunkEdge
#: The numbers `newest_cells` calls the hierarchy's columns by: a cross edge column's is
#: its layer, `CROSS` or above.
PARENT, CHILD, CROSS = 0, 1, 2
_NUMBERS = {_PARENT: PARENT, _CHILD: CHILD, _CROSS_EDGES: CROSS}
#: The cells of an edit by node and time stamp, then by column, as `written_rows` gives.
Rows = dict[tuple[int, object], dict[attributes._Attribute, object]]


class Listed(NamedTuple):
    """The parent cells of one list of children: `parent` in each child's, at one time."""

    children: np.ndarray
    parent: object
    time_stamp: object


# The attribute a request holds its reader of edge files in, None until its first read.
_FILES = "_request_edge_files"
# The attribute an open edit holds on its graph object.
_ATTR = "_edit"
_UNSTATED = object()


class _Stored(NamedTuple):
    """A value storage holds already, or the caller writes itself: readers answer it,
    no row of the edit carries it."""

    value: object


def _frozen(value):
    """`value` as the edit keeps it: an array read-only, a caller's writable array
    copied first, so the caller keeps an array it may change."""
    if isinstance(value, np.ndarray) and value.flags.writeable:
        value = value.copy()
        value.flags.writeable = False
    return value


class _StatedCell:
    """What the edit stated of one cell: storage's value, and each value the edit
    writes, by time stamp. Readers take the last write, else storage's value, the
    older fact, which never replaces a write."""

    __slots__ = ("column", "seed", "written", "last")

    def __init__(self, column):
        self.column = column
        self.seed = None
        self.written = {}
        self.last = _UNSTATED

    def state(self, value, time_stamp) -> None:
        if isinstance(value, _Stored):
            if self.last is _UNSTATED:
                self.seed = _frozen(value.value)
            return
        self.written[time_stamp] = _frozen(value)
        self.last = time_stamp

    @property
    def value(self):
        return self.seed if self.last is _UNSTATED else self.written[self.last]

    def held(self) -> list[tuple[int, object]]:
        """The cell's number and value."""
        return [(_NUMBERS[self.column], self.value)]

    def writes(self):
        """Each `(column, time stamp, value)` the edit writes of the cell."""
        for time_stamp, value in self.written.items():
            yield self.column, time_stamp, value

    def final(self) -> dict[attributes._Attribute, object]:
        """The cell's value by column, as a created node's row holds it."""
        return {self.column: self.value}


class _StatedCrossEdges:
    """A node's cross edges as the edit stated them: the layers its last statement
    listed, which readers answer, and a stated cell for each layer ever stated."""

    __slots__ = ("layers", "cells")

    def __init__(self):
        self.layers = ()
        self.cells = {}

    def state(self, edges_by_layer, time_stamp) -> None:
        self.layers = tuple(edges_by_layer)
        cells = self.cells
        for layer, edges in edges_by_layer.items():
            cell = cells.get(layer)
            if cell is None:
                cell = cells[layer] = _StatedCell(_CROSS_EDGES[layer])
            cell.state(edges, time_stamp)

    def held(self) -> list[tuple[int, object]]:
        """The last statement's layers, each its cell's number, and their edges."""
        return [(layer, self.cells[layer].value) for layer in self.layers]

    def writes(self):
        for cell in self.cells.values():
            yield from cell.writes()

    def final(self) -> dict[attributes._Attribute, object]:
        cells = self.cells
        return {cells[layer].column: cells[layer].value for layer in self.layers}


class _Parents:
    """The parents an edit stated, each by a node's whole list of children: thousands of
    supervoxels share one, so no child has a cell of its own here."""

    __slots__ = ("of", "written", "lists")

    def __init__(self):
        # child -> the parent readers answer: its last written one, else storage's.
        self.of = {}
        # The children with a parent the edit writes.
        self.written = set()
        # Each list the edit writes, in the order stated.
        self.lists: list[Listed] = []

    def state(self, children: np.ndarray, parent, time_stamp, stored: bool) -> None:
        """Give each of `children` `parent`: a write, or with `stored` storage's value,
        the older fact, which never replaces a write."""
        listed = children.tolist()
        if stored:
            listed = [child for child in listed if child not in self.written]
        else:
            self.written.update(listed)
            self.lists.append(Listed(children, parent, time_stamp))
        self.of.update(dict.fromkeys(listed, parent))

    def writes(self) -> list[Listed]:
        """Each cell the edit writes, once: of the lists that hold a child at one time
        stamp, the last keeps it."""
        if sum(one.children.size for one in self.lists) == len(self.written):
            return self.lists
        kept, later = [], defaultdict(set)
        for one in reversed(self.lists):
            seen = later[one.time_stamp]
            own = [c for c in dict.fromkeys(one.children.tolist()) if c not in seen]
            seen.update(own)
            kept.append(one._replace(children=np.array(own, dtype=basetypes.NODE_ID)))
        return kept[::-1]

    def swap(self, real: dict[int, np.uint64], lists: list[np.ndarray]) -> None:
        """Each placeholder of `real` swapped for its real ID; `lists` holds the children
        of each of `self.lists` swapped already."""
        get = real.get
        self.of = {get(child, child): get(up, up) for child, up in self.of.items()}
        self.written = {get(child, child) for child in self.written}
        self.lists = [
            Listed(children, get(one.parent, one.parent), one.time_stamp)
            for one, children in zip(self.lists, lists)
        ]


# A stated cell's slot holding storage's value rather than a write.
_SEED = object()


class _Edit:
    """What one edit has stated. Only the edit's own thread states it, and a pool
    thread reads it only while that thread waits on the pool."""

    def __init__(self, ids):
        # A reference to the operation's maker of new IDs, a round of it this edit's;
        # None for an edit that makes no new IDs.
        self.ids = ids
        # column -> node -> what the edit stated of the node's cells in the column.
        self.stated = {_CHILD: {}, _CROSS_EDGES: {}}
        # The parents it stated, with the children's lists.
        self.parents = _Parents()
        # column -> node -> the value a repair proved storage should hold, and the time it
        # should hold it from, None for ever. Every read at that time or later answers it,
        # a `stored=True` one included, and a read that is not `stored` answers a
        # statement of the cell before it; no row carries it.
        self.corrected = {_PARENT: {}, _CHILD: {}}
        # node -> the time stamp its children were written at, in order.
        # Storage holds nothing of such a node, so no reader asks storage for it.
        self.created = {}
        # The supervoxel pairs the edit adds, one array a statement, in order stated.
        self.added: list[np.ndarray] = []
        # The stored level 2 nodes the edit replaces.
        self.level2 = types.empty_1d
        # What was begun beside the edit, each closed with it.
        self.begun: list[overlap.Begun] = []
        # The seconds the edit's gate took; None until the gate has run.
        self.gate_s: float | None = None

    def state(self, cells: dict[int, dict[object, object]], time_stamp) -> None:
        """Give each value of one statement to its cell's record."""
        for node, columns in cells.items():
            for column, value in columns.items():
                by_node = self.stated[column]
                stated = by_node.get(node)
                if stated is None:
                    stated = by_node[node] = (
                        _StatedCrossEdges()
                        if column is _CROSS_EDGES
                        else _StatedCell(column)
                    )
                stated.state(value, time_stamp)
                if column is _CHILD and not isinstance(value, _Stored):
                    self.created[node] = time_stamp

    def cells(
        self, column, nodes: list[int], asked: set[int], stored: bool, time_stamp
    ) -> tuple[list[tuple[int, int, object]], list[int]]:
        """
        What the edit answers of `column` for `nodes`, `asked` as a set: a stated node's
        cells first, unless `stored`, then a corrected one's, when it holds at
        `time_stamp`, each as the node's place, the cell's number and its value; and the
        places storage is not asked for: those, and a node the edit created and stated
        nothing of.
        """
        held = {} if stored else self._held(column, asked)
        created = {} if stored else self.created
        corrected = self.corrected.get(column, {})
        known = {
            node
            for node in corrected.keys() & asked
            if None in (time_stamp, corrected[node].since)
            or corrected[node].since <= time_stamp
        }
        known |= held.keys()
        known |= created.keys() & asked
        if not known:
            return [], []
        cells, places = [], [at for at, node in enumerate(nodes) if node in known]
        for at in places:
            node = nodes[at]
            if node in held:
                cells += [(at, number, value) for number, value in held[node]]
            elif node in corrected:
                cells.append((at, _NUMBERS[column], corrected[node].value))
        return cells, places

    def _held(self, column, asked: set[int]) -> dict[int, list[tuple[int, object]]]:
        """Of `asked`, each node the edit stated cells of in `column`: their numbers and
        values."""
        if column is _PARENT:
            of = self.parents.of
            return {node: [(PARENT, of[node])] for node in of.keys() & asked}
        by_node = self.stated[column]
        return {node: by_node[node].held() for node in by_node.keys() & asked}

    def knows_any(self, nodes: list[int], stored: bool) -> bool:
        """Whether `cells` would answer anything of `nodes`, or keep storage from being
        asked of one."""
        held = [*self.corrected.values()]
        if not stored:
            held += [*self.stated.values(), self.parents.of, self.created]
        return any(one and not one.keys().isdisjoint(nodes) for one in held)

    def rows(self) -> Rows:
        """(node, time stamp) -> column -> value: each cell the edit writes, once, but the
        parents, which `parents` has."""
        rows = defaultdict(dict)
        created = self.created
        for column, by_node in self.stated.items():
            for node, stated in by_node.items():
                born = created.get(node, _UNSTATED)
                for cell_column, time_stamp, value in stated.writes():
                    # A created node's own row at its creation is built whole below.
                    if time_stamp == born:
                        continue
                    rows[(node, time_stamp)][cell_column] = value
        cross_edges = self.stated[_CROSS_EDGES]
        for node, time_stamp in created.items():
            row = rows[(node, time_stamp)]
            row.update(self.stated[_CHILD][node].final())
            if node in cross_edges:
                row.update(cross_edges[node].final())
        return rows

    def swap(
        self, real: dict[int, np.uint64], also: list[np.ndarray]
    ) -> list[np.ndarray]:
        """
        Each placeholder of `real` swapped for its real ID in the stated cells' keys and
        values and the created nodes, and in each array of `also`, returned swapped: the
        values in one remap.
        """
        slots, values = [], []
        for by_node in self.stated.values():
            for stated in by_node.values():
                cells = (
                    stated.cells.values()
                    if isinstance(stated, _StatedCrossEdges)
                    else (stated,)
                )
                for cell in cells:
                    if cell.seed is not None:
                        slots.append((cell, _SEED))
                        values.append(cell.seed)
                    for time_stamp, value in cell.written.items():
                        slots.append((cell, time_stamp))
                        values.append(value)
        values += [one.children for one in self.parents.lists]
        flat = [
            np.asarray(v, dtype=basetypes.NODE_ID).ravel() for v in (*values, *also)
        ]
        swapped = fastremap.remap(
            np.concatenate([types.empty_1d, *flat]).astype(basetypes.NODE_ID),
            real,
            preserve_missing_labels=True,
        )
        parts = np.split(swapped, np.cumsum([part.size for part in flat])[:-1])
        for (cell, key), value, part in zip(slots, values, parts):
            if np.ndim(value) == 0:
                part = part[0]
            else:
                part = part.reshape(np.shape(value))
                part.flags.writeable = False
            if key is _SEED:
                cell.seed = part
            else:
                cell.written[key] = part
        get = real.get
        for column, by_node in self.stated.items():
            self.stated[column] = {
                get(node, node): cell for node, cell in by_node.items()
            }
        self.created = {get(node, node): ts for node, ts in self.created.items()}
        self.parents.swap(real, parts[len(slots) : len(values)])
        return [
            part.reshape(np.shape(array))
            for array, part in zip(also, parts[len(values) :])
        ]


def _open_edit(cg) -> _Edit:
    try:
        return vars(cg)[_ATTR]
    except KeyError:
        raise RuntimeError("no edit is open on this graph object") from None


class _RequestClient(read_scope.CachedClient):
    """A request's read cache of rows, and beside them what was worked out from them. That
    goes with any row: every call that can change one, or drops one, empties it. What was
    begun `ahead` of its use goes with any row forgotten."""

    def __init__(self, client) -> None:
        super().__init__(client)
        self.worked_out = {}
        self.ahead: overlap.Begun | None = None
        #: Reads begun for the rows they have the request keep, which nobody waits for.
        self.coming: list[overlap.Begun] = []
        # Its own attributes are the client's calls that read rows, or can change one.
        for name, call in list(vars(self).items()):
            if callable(call) and not name.startswith(("_", "read_")):
                setattr(self, name, self._emptying(call))

    def _emptying(self, call):
        @wraps(call)
        def empty_then_call(*args, **kwargs):
            self.worked_out.clear()
            return call(*args, **kwargs)

        return empty_then_call

    def close(self) -> None:
        self._drop_beside()
        super().close()

    def forget(self, node_ids) -> None:
        self._drop_beside()
        super().forget(node_ids)

    def _drop_beside(self) -> None:
        self.worked_out.clear()
        begun, self.ahead, self.coming = [*self.coming, self.ahead], None, []
        for one in begun:
            if one is not None:
                one.close()


@contextmanager
def request_scope(cg):
    """One read cache over `cg`'s storage rows and one of its edge files, from entry to
    every way out.

    `cg.client` is a `CachedClient` over the graph object's own client, serving the
    opening thread, and the client is put back and the cache emptied on every way out.
    With a `CachedClient` set on `cg` already, it does nothing: a cache made over
    another fronts no read and empties the outer one on its close, so scopes share the
    outermost. The cache keeps no lock cell and drops each row its client writes, so a
    lock read or a written row is storage's.
    """
    client = cg.client
    if isinstance(client, read_scope.CachedClient):
        yield
        return
    cached = _RequestClient(client)
    # Set on `cg` alone: another graph object sharing the client keeps its own.
    cg.client = cached
    vars(cg)[_FILES] = None
    try:
        yield
    finally:
        cg.client = client
        del vars(cg)[_FILES]
        cached.close()


def forget(cg, node_ids=None) -> None:
    """Drop rows from the read cache of the request scope open on `cg`, so the next read
    of each is storage's: those of `node_ids`, or every row when None. With no scope
    open nothing is kept, and this does nothing."""
    client = cg.client
    if not isinstance(client, read_scope.CachedClient):
        return
    if node_ids is None:
        client.close()
    else:
        client.forget(node_ids)


@contextmanager
def edit_scope(cg, ids=None):
    """Open one edit on `cg`, the edit's own graph object, and yield it.

    The edit's state exists on `cg` from entry to every way out, and nowhere else. Its
    reads go through a `request_scope`: the one open on `cg` already, left open at the
    edit's exit, or else one of the edit's own, closed with it. A thread handed `cg`
    inside the scope reads the edit's facts as the opening thread does. The edit is a
    round of `ids`, its operation's maker of new IDs, which its caller owns; an edit
    handed none makes no new IDs, `take` and `id_maker` raising.
    """
    if _ATTR in vars(cg):
        raise RuntimeError("an edit is open on this graph object already")
    if ids is not None:
        ids.open_round()
    edit = vars(cg)[_ATTR] = _Edit(ids)
    try:
        with request_scope(cg):
            try:
                yield edit
            finally:
                for begun in edit.begun:
                    begun.close()
    finally:
        del vars(cg)[_ATTR]


def beside(cg, function: Callable[[], object]) -> overlap.Begun:
    """
    `function` begun beside the edit open on `cg`, by `overlap`: it reads while the edit
    waits for its own reads, and is closed with the edit. It must read nothing the edit
    states after this.
    """
    begun = overlap.beside(function)
    _open_edit(cg).begun.append(begun)
    return begun


def _maker(edit: _Edit):
    """The maker of new IDs `edit` is a round of, raising for an edit handed none."""
    if edit.ids is None:
        raise RuntimeError("the edit open on this graph object makes no new IDs")
    return edit.ids


def take(cg, chunk, count: int) -> np.ndarray:
    """`count` placeholder IDs in `chunk`, from the maker of the edit open on `cg`."""
    return _maker(_open_edit(cg)).take(cg, chunk, count)


def id_maker(cg):
    """The maker of new IDs the edit open on `cg` is a round of."""
    return _maker(_open_edit(cg))


def swap_ids(
    cg, real: dict[int, np.uint64], also: list[np.ndarray] = ()
) -> list[np.ndarray]:
    """
    Each placeholder of `real` swapped for its real ID in the edit open on `cg`, its
    stated cells' keys and values and its created nodes, and in each array of `also`,
    returned swapped: one remap of them all.
    """
    return _open_edit(cg).swap(real, list(also))


def newest_cells(
    cg, node_ids, columns, *, time_stamp=None, stored=False, lowest=CROSS
) -> NewestCells:
    """
    The newest cell at `time_stamp` of each of `columns`, of `Parent`, `Child` and the
    cross edge columns at layer `lowest` and above, of each of `node_ids`, by the numbers
    `PARENT`, `CHILD` and a layer, in the nodes' order.

    Inside an edit a node the edit stated is answered with the edit's value, whatever
    `time_stamp`: its last write, else storage's value it was told; else a node a repair
    corrected, with the correction, when it holds at `time_stamp`; a node it created and
    stated nothing of holds no cell; storage is asked once, for the others. With
    `stored=True` the edit answers corrections alone. The arrays are read-only.
    """
    node_ids = np.asarray(node_ids, dtype=basetypes.NODE_ID)
    numbered = {}
    for column in columns:
        if column is _CROSS_EDGES:
            layers = [layer for layer in cg.meta.cross_edge_layers if layer >= lowest]
            numbered.update((_CROSS_EDGES[layer], layer) for layer in layers)
        else:
            numbered[column] = _NUMBERS[column]
    how = numbered, time_stamp, time_stamp is not None
    edit, nodes, told = vars(cg).get(_ATTR), node_ids.tolist(), []
    if nodes and numbered and (edit is None or not edit.knows_any(nodes, stored)):
        return cg.client.read_newest(node_ids, *how)
    # Whether storage is asked of a node's place for a column, by its number.
    asked = np.zeros((node_ids.size, len(_NUMBERS)), dtype=bool)
    asked[:, [_NUMBERS[column] for column in columns]] = True
    if edit is not None:
        every = set(nodes)
        for column in columns:
            cells, places = edit.cells(column, nodes, every, stored, time_stamp)
            told += cells
            asked[places, _NUMBERS[column]] = False
    parts, places = [NewestCells.laid(told)], np.flatnonzero(asked.any(axis=1))
    if places.size and numbered:
        found = cg.client.read_newest(node_ids[places], *how).placed(places)
        wanted = asked[found.row, np.minimum(found.column, CROSS)]
        parts.append(found if wanted.all() else found.picked(wanted))
    return NewestCells.joined(parts)


def stated_cx(cg) -> np.ndarray:
    """The nodes whose cx edges the edit open on `cg` states, none with no edit open."""
    edit = vars(cg).get(_ATTR)
    nodes = {} if edit is None else edit.stated[_CROSS_EDGES]
    return np.fromiter(nodes, dtype=basetypes.NODE_ID, count=len(nodes))


def written_rows(cg) -> Rows:
    """
    Each cell the edit open on `cg` writes, by node and time stamp, then by column, but
    the parents of the children it lists, `written_parents`: the cells `pending_rows`
    writes; none with no edit open.
    """
    edit = vars(cg).get(_ATTR)
    return {} if edit is None else edit.rows()


def written_parents(cg) -> list[Listed]:
    """Each parent cell the edit open on `cg` writes, by the lists of children it stated;
    none with no edit open."""
    edit = vars(cg).get(_ATTR)
    return [] if edit is None else edit.parents.writes()


def edit_write(fact):
    """Decorate `fact(cg, ..., *, time_stamp) -> {node: {column: value}}`, the cells of
    one fact of the edit open on `cg`.

    `fact` always runs. Each cell it returns is the edit's last write of that cell:
    readers answer it from then on, and `pending_rows` writes it at `time_stamp`. A
    cross edge cell is `{layer: edges}` under the column array and replaces, for
    readers, the node's cross edges whole. A value wrapped as stored is storage's:
    readers answer it until the edit writes that cell, and only a created node's row
    carries it. No row is built here, and an array stated is read-only from then on.
    """

    @wraps(fact)
    def write(cg, *args, time_stamp, **kwargs):
        edit = _open_edit(cg)
        edit.state(fact(cg, *args, time_stamp=time_stamp, **kwargs), time_stamp)

    return write


def set_children(cg, node, children, *, time_stamp, stored=False):
    """State that `node` has `children` and each of them has `node` as parent.

    The edit creates `node` at `time_stamp` and writes both sides, unless `stored`:
    storage holds the fact, or the caller writes it, and the edit only reads it back.
    """
    children = _frozen(np.asarray(children, dtype=basetypes.NODE_ID))
    _set_child_cell(cg, node, children, time_stamp=time_stamp, stored=stored)
    _open_edit(cg).parents.state(children, node, time_stamp, stored)


@edit_write
def _set_child_cell(_, node, children, *, time_stamp, stored):
    """`node`'s own side of `set_children`."""
    return {node: {_CHILD: _Stored(children) if stored else children}}


class _Corrected(NamedTuple):
    """What storage should hold in a cell, and the time from which, None for ever."""

    value: object
    since: object


def _correct(cg, column, node, value, since) -> None:
    """Correct storage's cell of `column` for `node` to `value`, in the edit open on
    `cg`: every read at `since` or later answers it, and no row carries it."""
    corrected = _Corrected(_frozen(value), since)
    _open_edit(cg).corrected[column][node] = corrected


def correct_parent(cg, node, parent, since=None) -> None:
    """Correct storage's parent of `node`, an old node, to `parent` from `since` on, as a
    repair proved storage should hold it; `parent`'s children are left as they are."""
    _correct(cg, _PARENT, node, parent, since)


def correct_children(cg, node, children, since=None) -> None:
    """Correct storage's children of `node`, an old node, to `children` from `since` on,
    as a repair proved storage should hold them; each child's parent is left as it is.
    """
    _correct(cg, _CHILD, node, children, since)


@edit_write
def set_cross_edges(cg, node, edges_by_layer, *, time_stamp, layers=None):
    """State `node`'s cross edges, whole: readers answer exactly `edges_by_layer`.

    `layers` lists the layers to write at `time_stamp`, for a node whose other layers
    storage holds as given; every layer is written when it is left out. A node the edit
    created is written its last stated cross edges at its own time stamp regardless.
    """
    cell = {
        layer: edges if layers is None or layer in layers else _Stored(edges)
        for layer, edges in edges_by_layer.items()
    }
    return {node: {_CROSS_EDGES: cell}}


def pending_rows(
    cg, refuse: Callable[[np.ndarray], None] | None = None, more: Rows | None = None
) -> list[object]:
    """The rows of the open edit's final state, one mutation per node and time stamp, those
    that hold a parent alone as `RowsAlike` for each list of children.

    A cell written more than once at one time stamp is written once, with its last
    value; a write at another time stamp keeps the value stated for it. A node the edit
    created carries, at its own time stamp, its children and the cross edges readers
    answer for it at this call. The cells of `more` join the mutation of their node.
    `refuse`, when given, is handed every ID the rows hold before any is built, to raise
    on one that must not be written.
    """
    _open_edit(cg)
    rows = dict(written_rows(cg))
    for key, cells in (more or {}).items():
        rows[key] = {**rows.get(key, {}), **cells}
    alone = _parents_alone(rows, written_parents(cg))
    if refuse is not None:
        refuse(_row_ids(rows, alone))
    mutate_row = cg.client.mutate_row
    return [
        mutate_row(serializers.serialize_uint64(node), row, time_stamp=time_stamp)
        for (node, time_stamp), row in rows.items()
    ] + [
        RowsAlike(one.children, {_PARENT: one.parent}, one.time_stamp) for one in alone
    ]


def _parents_alone(rows: Rows, lists: list[Listed]) -> list[Listed]:
    """`lists` without the children that `rows` hold a row of at that time, each of which
    takes its parent into it."""
    nodes = np.fromiter((node for node, _ in rows), basetypes.NODE_ID, len(rows))
    alone = []
    for one in lists:
        left = np.ones(one.children.size, dtype=bool)
        for at in np.flatnonzero(isin(one.children, nodes)).tolist():
            row = rows.get((int(one.children[at]), one.time_stamp))
            if row is not None:
                row[_PARENT] = one.parent
                left[at] = False
        if left.any():
            alone.append(one._replace(children=one.children[left]))
    return alone


def _row_ids(rows: Rows, lists: list[Listed]) -> np.ndarray:
    """Every ID `rows` and `lists` hold: each row's node and each value of its cells."""
    nodes = np.fromiter((node for node, _ in rows), basetypes.NODE_ID, len(rows))
    parents = np.array([one.parent for one in lists], dtype=basetypes.NODE_ID)
    values = [
        np.asarray(value, dtype=basetypes.NODE_ID).ravel()
        for row in rows.values()
        for value in row.values()
    ]
    children = [one.children for one in lists]
    return np.concatenate([nodes, parents, *values, *children])


def edge_files(cg, make):
    """The reader of edge files the request open on `cg` keeps, `make`'s on its first use.

    None with no request open. What the reader keeps of a file lasts the request, its
    edit's every run and what is judged between them: ingest alone writes edge files.
    """
    kept = vars(cg)
    if _FILES not in kept:
        return None
    if kept[_FILES] is None:
        kept[_FILES] = make()
    return kept[_FILES]


def worked_out(cg) -> dict[object, object]:
    """What the request open on `cg` has worked out from stored rows alone, by a key of
    whoever did, for the next time it is asked: kept until one of its rows is written or
    dropped. One of the caller's own with no request open."""
    return getattr(cg.client, "worked_out", {})


def keep_ahead(cg, node_ids: np.ndarray) -> None:
    """
    Begin one read of the rows of `node_ids` beside the request open on `cg`, which keeps
    each as it comes. `forget` ends it, as the request's end does, and a row asked for
    before it is in is read by whoever asks.
    """
    client = cg.client
    read = partial(client.read_newest, node_ids, (_PARENT,))
    client.coming.append(overlap.beside(read))


def read_ahead(cg, read: Callable[[], object]) -> None:
    """
    Begin `read` beside the request open on `cg`, for `taken_ahead` to give what it
    returns. `forget` closes it, as the request's end does; it must read nothing that the
    request writes before it is taken, and forget nothing itself. With a client whose
    calls do not give way to each other nothing is begun.
    """
    client = cg.client
    if client.takes_turns:
        client.ahead = overlap.beside(read)


def taken_ahead(cg) -> object | None:
    """What the function `read_ahead` began returns, waited for, the first time it is
    asked; None then on, and where nothing was begun or a row was forgotten since."""
    client = cg.client
    begun = getattr(client, "ahead", None)
    if begun is None:
        return None
    client.ahead = None
    return begun.result()


def add_gate_time(cg, seconds: float) -> None:
    """Add `seconds` to the time the edit open on `cg` has spent in its gate."""
    edit = _open_edit(cg)
    edit.gate_s = (edit.gate_s or 0.0) + seconds


def new_nodes(cg) -> np.ndarray:
    """The nodes the edit open on `cg` created, in the order it stated their children.
    Empty with no edit open."""
    edit = vars(cg).get(_ATTR)
    if edit is None:
        return types.empty_1d.copy()
    return np.fromiter(edit.created, dtype=basetypes.NODE_ID, count=len(edit.created))


def state_added(cg, pairs: np.ndarray) -> None:
    """Record `pairs`, supervoxel pairs the edit open on `cg` adds, beside those it stated
    before. Nothing is kept with no edit open."""
    edit = vars(cg).get(_ATTR)
    if edit is not None:
        edit.added.append(np.asarray(pairs, dtype=basetypes.NODE_ID).reshape(-1, 2))


def state_level2(cg, nodes: np.ndarray) -> None:
    """Record `nodes`, the stored level 2 nodes the edit open on `cg` replaces, once it
    knows them. Nothing is kept with no edit open."""
    edit = vars(cg).get(_ATTR)
    if edit is not None:
        edit.level2 = np.array(nodes, dtype=basetypes.NODE_ID)


def replaced_level2(cg) -> np.ndarray:
    """The stored level 2 nodes the edit open on `cg` replaces, none before it knows
    them. Empty with no edit open."""
    edit = vars(cg).get(_ATTR)
    return types.empty_1d if edit is None else edit.level2


def added_pairs(cg) -> np.ndarray:
    """The supervoxel pairs the edit open on `cg` adds, as one array of pairs in the order
    stated. Empty with no edit open."""
    edit = vars(cg).get(_ATTR)
    if edit is None:
        return types.empty_2d
    return np.concatenate([types.empty_2d, *edit.added])
