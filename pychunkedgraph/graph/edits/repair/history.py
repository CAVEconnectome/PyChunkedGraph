"""
Which supervoxel pairs are edges of an object still: those the ingest or a merge joined
and no edit was asked to cut since, where the level 2 node over one end holds the other
yet. The ingest's word is in the cells it wrote, a merge's in those of the nodes it made,
and that of a split or an undo in its log row. The parents over a pair's two ends are what
damage gets wrong: they are not asked, nor is what a split gave by them.
"""

from collections import defaultdict
from datetime import datetime, timedelta, timezone
from itertools import product

import numpy as np
from kvdbclient.id_arrays import isin, setdiff1d, unique

from ... import attributes
from ... import basetypes
from ... import get_valid_timestamp
from ... import types
from ...cache import worked_out
from ...edges.stale import _holding
from ...edges.utils import flat
from .exceptions import DamagedHierarchy

NODE_ID = basetypes.NODE_ID
# Later than any cell.
_LAST = datetime.max.replace(tzinfo=timezone.utc)
#: Every level 2 node ever over a supervoxel with the time it took it, newest first.
Life = tuple[tuple[int, datetime], ...]
#: By level 2 node and layer, each cell of its cx edges there, newest first: its time
#: and the partners it held.
Cells = dict[tuple[int, int], list[tuple[datetime, set[int]]]]


def still_edges(cg, pairs: np.ndarray, parent_ts) -> np.ndarray:
    """
    Whether each of the supervoxel cross `pairs` is an edge of an object as of
    `parent_ts`: one that `_held` finds held still, on which the last word is a join. All
    it reads is as storage holds it, whatever an open repair stated or corrected, so a
    request works each pair out once.
    """
    pairs = np.sort(np.asarray(pairs, dtype=NODE_ID).reshape(-1, 2), axis=1)
    told = worked_out(cg).setdefault((still_edges, parent_ts), {})
    asked = list(map(tuple, pairs.tolist()))
    new = np.array([one not in told for one in asked], dtype=bool)
    if new.any():
        fresh = unique(pairs[new], axis=0)
        edges = _work_out(cg, fresh, parent_ts)
        told.update(zip(map(tuple, fresh.tolist()), edges.tolist()))
    return np.array([told[one] for one in asked], dtype=bool)


def _work_out(cg, pairs: np.ndarray, parent_ts) -> np.ndarray:
    """`still_edges` of `pairs`, one at least."""
    svs, at = unique(pairs, return_inverse=True)
    lives = cg.get_parents(svs, current=False, fail_to_zero=True, time_stamp=parent_ts)
    layers = np.asarray(cg.get_cross_chunk_edges_layer(pairs))
    kinds, kind = _kinds(lives, at.reshape(-1, 2), layers)
    edges = _held(cg, pairs, kinds, kind, parent_ts)
    asked = np.flatnonzero(edges)
    edges[asked] = _joined(cg, pairs[asked], kinds, kind[asked], parent_ts)
    return edges


def _kinds(
    lives: list[Life], ends: np.ndarray, layers: np.ndarray
) -> tuple[list[tuple[int, tuple[Life, Life]]], np.ndarray]:
    """
    The kinds of some pairs, whose ends' places in `lives` are in `ends` and whose layers
    in `layers`, and the place among them of each one's: a kind is a layer and two lives.
    What the nodes over one pair tell of it they tell of all of its kind, and where edits
    were many there are far fewer kinds than pairs.
    """
    apart: dict[tuple, int] = {}
    life = np.array([apart.setdefault(tuple(one), len(apart)) for one in lives])
    rows = np.column_stack([life[ends], layers])
    rows, kind = unique(rows, axis=0, return_inverse=True)
    lives = list(apart)
    kinds = [(layer, (lives[one], lives[other])) for one, other, layer in rows.tolist()]
    return kinds, kind.reshape(-1)


def _held(cg, pairs, kinds, kind, parent_ts) -> np.ndarray:
    """
    Whether the level 2 node over either end of each pair holds the other, by the level 2
    node over it now, one replaced since, or a node above. An edit that takes a pair out
    makes the nodes over both its ends anew without it, and a fault can lose it at one.
    """
    now = [life[0][0] for _, both in kinds for life in both]
    now = setdiff1d(np.array(now, dtype=NODE_ID), [NODE_ID.type(0)])
    cells = cg.get_cross_chunk_edges(now, time_stamp=parent_ts, stored=True)
    partners: dict[tuple[int, int], set[int]] = {}
    held, above = np.zeros(len(kinds), dtype=bool), {}
    for at, (layer, both) in enumerate(kinds):
        nodes = [life[0][0] for life in both]
        if 0 in nodes:
            continue
        for node, other in zip(nodes, reversed(both)):
            if (node, layer) not in partners:
                there = cells[NODE_ID.type(node)].get(layer, types.empty_2d)[:, 1]
                partners[node, layer] = set(there.tolist())
            held[at] |= not partners[node, layer].isdisjoint(one for one, _ in other)
        if not held[at]:
            above[at] = layer, nodes
    upper = {key for key, held_ in partners.items() if _any_above(cg, held_)}
    held, asked = held[kind], []
    for at in np.flatnonzero(isin(kind, list(above))).tolist():
        layer, nodes = above[kind[at]]
        asked += [
            (at, (NODE_ID.type(node), layer, pairs[at, [far]]))
            for far, node in zip((1, 0), nodes)
            if (node, layer) in upper
        ]
    if asked:
        places, rows = zip(*asked)
        met = _holding(cg, list(rows), parent_ts, stored=True)
        held[np.array(places)[met]] = True
    return held


def _any_above(cg, nodes: set[int]) -> bool:
    """Whether any of `nodes` is above level 2."""
    return bool((cg.get_chunk_layers(np.array(list(nodes), dtype=NODE_ID)) > 2).any())


def _joined(cg, pairs, kinds, kind, parent_ts) -> np.ndarray:
    """
    Whether the last word on each of `pairs` is a join: the ingest's or a merge's, by the
    cells it wrote, and no split's that was asked to cut the pair, by its log row. A split
    makes the node over each end of a pair it cuts anew. One that makes a node with a pair
    says nothing: it gives back what reads active, by parents that can be wrong.
    """
    joined = np.zeros(len(pairs), dtype=bool)
    if not len(pairs):
        return joined
    lives = {life for at in unique(kind) for life in kinds[at][1]}
    # The first node over a supervoxel is the ingest's.
    cuts = _cuts(cg, dict(one for life in lives for one in life[:-1]))
    line = _split_from(cg, unique(pairs))
    cells = _level2_cells(cg, [node for life in lives for node, _ in life], parent_ts)
    begun = _begun(cg, lives, cuts, cells)
    # Of each kind, the edits that made a node at an end, newest first, with what each was
    # asked to cut where a record tells, and those of them asked to cut any pair; and by
    # the one that cut a pair, the last word.
    edits, splits, words = {}, {}, {}
    for place, (at, pair) in enumerate(zip(kind.tolist(), pairs)):
        layer, both = kinds[at]
        if at not in edits:
            edits[at] = [
                (when, ends, [cuts[one] for one, *_ in ends if cuts[one] is not None])
                for when, ends in _taken(*both)
            ]
            splits[at] = [
                (number, one)
                for number, (*_, asked) in enumerate(edits[at])
                for one in asked
                if one
            ]
        named = set(map(frozenset, product(*(line[end] for end in pair.tolist()))))
        cut = next((n for n, one in splits[at] if not named.isdisjoint(one)), None)
        if (at, cut) not in words:
            # Whether each edit since, no split's, is a merge or one no record tells of.
            since = [
                (when, ends, bool(asked))
                for when, ends, asked in edits[at][:cut]
                if not any(asked)
            ]
            word = cut is None and _ingested(cells, layer, both, begun)
            joined[place] = _after(cg, cells, since, word, pair, layer, both)
            if not all(merge for *_, merge in since):
                # What such an edit did to a pair is told by the pair's own supervoxels.
                continue
            words[at, cut] = joined[place]
        joined[place] = words[at, cut]
    return joined


def _after(
    cg, cells: Cells, since: list[tuple], word: bool, pair, layer: int, both
) -> bool:
    """
    Whether a pair is joined that was, or not, by `word`, before the edits `since`, newest
    first: the time of each, the ends it made nodes at as `_taken` gives them, and whether
    it is a merge, or one no record tells of. The last such can have cut the pair where it
    lost it at both ends, or joined it where it took it in: where that decides, the repair
    ends.
    """
    lost = got = None
    for when, ends, merge in since:
        if merge:
            if _put_in(cg, cells, when, ends, layer, both):
                word = True
                break
            continue
        held, had = _held_as_made(cg, when, ends, layer, pair)
        if (held & ~had).any():
            got = ends
        if (had & ~held).any() and len(ends) == 2:
            lost = ends
    if unsure := lost if word else got:
        raise DamagedHierarchy(
            f"no record tells what the edit that made the level 2 nodes "
            f"{[int(node) for node, *_ in unsure]} cut, which cut or joined the "
            f"supervoxels {pair.tolist()}"
        )
    return word


def _level2_cells(cg, nodes, parent_ts) -> Cells:
    """By level 2 node of `nodes` and layer, each cell of its cx edges there by
    `parent_ts`: its time and the partners it held."""
    columns = dict(zip(cg.meta.cross_edge_columns, cg.meta.cross_edge_layers))
    rows = cg.client.read_nodes(
        node_ids=unique(np.asarray(nodes, dtype=NODE_ID)),
        properties=list(columns),
        end_time=get_valid_timestamp(parent_ts),
        end_time_inclusive=True,
    )
    return {
        (int(node), layer): [
            (cell.timestamp, set(cell.value[:, 1].tolist())) for cell in row[column]
        ]
        for node, row in rows.items()
        for column, layer in columns.items()
        if column in row
    }


def _begun(
    cg, lives: set[Life], cuts: dict[int, set | None], cells: Cells
) -> dict[int, datetime]:
    """
    By level 2 node of the ingest's among those of `lives`, the time it got its first
    parent: the ingest writes its cx edges with that, in one row.
    Such are the first node over a supervoxel, and each no edit made, by `cuts`, that
    waited for its parent, as no edit's does: the ingest can build a chunk twice. One
    whose cells all came later, as a migration writes them, ends the repair.
    """
    first = {life[-1] for life in lives}
    others = {one for life in lives for one in life[:-1]}
    nodes = [*first, *(one for one in others - first if cuts[one[0]] is None)]
    started, begun = _first_parents(cg, [node for node, _ in nodes]), {}
    for node, made in nodes:
        when = started[int(node)]
        if when and ((node, made) in first or when > made):
            begun[int(node)] = when
    oldest = defaultdict(lambda: _LAST)
    for (node, _), of_node in cells.items():
        oldest[node] = min(oldest[node], *(when for when, _ in of_node))
    late = [node for node, when in begun.items() if when < oldest[node] < _LAST]
    if late:
        raise DamagedHierarchy(
            f"the cx edges of the level 2 nodes {sorted(late)[:10]} were not written by "
            f"the ingest that made them, so no repair can tell which edges it joined"
        )
    return begun


def untouched_joins(cg, nodes, layers, partners, parent_ts) -> np.ndarray:
    """
    Whether the ingest joined each level 2 node of `nodes` to the one in step in
    `partners`, at the layer in step in `layers`, and no edit has made either anew since:
    a supervoxel edge joins the two still, as an edit makes the node at each end of a pair
    it cuts anew. An edit has when any supervoxel of a node was ever under another. It
    reads no edge file, and a tree is mostly such edges.
    """
    edges = np.column_stack([nodes, np.asarray(layers, dtype=NODE_ID), partners])
    joined = np.ones(len(edges), dtype=bool)

    def leave(asked: slice) -> None:
        """Take out the edges of a node one of whose supervoxels `asked` for was ever
        under another."""
        every = unique(edges[joined][:, [0, 2]])
        lists = cg.get_children(every)
        svs, holders = flat([lists[node][asked] for node in every], every)
        lives = cg.get_parents(
            svs, current=False, fail_to_zero=True, time_stamp=parent_ts
        )
        touched = [
            life[0][0] != node or len(life) > 1 for node, life in zip(holders, lives)
        ]
        own = setdiff1d(holders, holders[np.array(touched, dtype=bool)])
        joined[joined] = isin(edges[joined][:, [0, 2]], own).all(axis=1)

    # An edited node can list thousands of supervoxels, each with a parent of every edit:
    # its first tells it, and only a node that one leaves is asked for all of its own.
    leave(slice(1))
    left = unique(edges[joined, 0])
    cells, begun = _level2_cells(cg, left, parent_ts), _first_parents(cg, left)
    joined[joined] = [
        any(
            when == begun[node] and partner in held
            for when, held in cells.get((node, layer), ())
        )
        for node, layer, partner in edges[joined].tolist()
    ]
    leave(slice(None))
    return joined


def _first_parents(cg, nodes) -> dict[int, datetime | None]:
    """When each of `nodes` got its first parent, None for one that has none."""
    nodes = np.asarray(nodes, dtype=NODE_ID)
    lives = cg.get_parents(nodes, current=False, fail_to_zero=True)
    return {
        int(node): life[-1][1] if life[-1][0] else None
        for node, life in zip(nodes, lives)
    }


def _ingested(cells: Cells, layer: int, both, begun: dict[int, datetime]) -> bool:
    """Whether the ingest joined a pair, `both` its ends' level 2 nodes ever: one of its
    own held one of the other end's from its beginning, `begun`."""
    return any(
        when == begun.get(node) and not partners.isdisjoint(one for one, _ in other)
        for life, other in (both, both[::-1])
        for node, _ in life
        for when, partners in cells.get((node, layer), ())
    )


def _put_in(cg, cells: Cells, when, ends, layer: int, both) -> bool:
    """
    Whether the merge at `when` joined a pair, `both` its ends' level 2 nodes ever: at one
    of `ends`, as `_taken` gives them, the node it made holds one of the other end's, and
    the one before held none, nor a node above one.
    """
    was = when - timedelta(milliseconds=1)

    def held(node, time_stamp) -> set[int]:
        of_node = cells.get((node, layer), ())
        return next((some for at, some in of_node if at <= time_stamp), set())

    for node, before, far in ends:
        over, prior = {one for one, _ in both[far]}, held(before, was)
        if held(node, when).isdisjoint(over) or not prior.isdisjoint(over):
            continue
        last = [(NODE_ID.type(before), layer, np.array(sorted(over), dtype=NODE_ID))]
        if not _any_above(cg, prior) or not _holding(cg, last, was, stored=True)[0]:
            return True
    return False


def _taken(*lives) -> list[tuple]:
    """Each time a level 2 node took the place of another over one or both of a pair's two
    ends, newest first, with the ends it was at: each one's new node, the one it replaced,
    and the place of the other end in the pair."""
    taken = defaultdict(list)
    for far, life in zip((1, 0), lives):
        for (node, when), (before, _) in zip(life, life[1:]):
            taken[when].append((node, before, far))
    return sorted(taken.items(), reverse=True)


def _held_as_made(cg, when, ends, layer, pair) -> np.ndarray:
    """For each of `ends`, as `_taken` gives them, whether its new node held the other
    supervoxel of `pair` in its cx edges at `layer` as of `when`, and whether the one
    before held it until then."""
    nodes, before, far = zip(*ends)
    times = (nodes, when), (before, when - timedelta(milliseconds=1))
    return np.array(
        [
            _holding(
                cg,
                [(NODE_ID.type(n), layer, pair[[at]]) for n, at in zip(those, far)],
                time_stamp,
                stored=True,
            )
            for those, time_stamp in times
        ]
    )


def _split_from(cg, svs: np.ndarray) -> dict[int, list[int]]:
    """Each of `svs` with every supervoxel it was split from: a cut of the whole is one of
    each part. Only a graph with an OCDBT segmentation splits any."""
    line = {sv: [sv] for sv in svs.tolist()}
    left = list(line) if cg.meta.ocdbt_seg else []
    while left:
        former = cg.client.read_nodes(
            node_ids=unique(np.array([line[sv][-1] for sv in left], dtype=NODE_ID)),
            properties=attributes.Hierarchy.FormerIdentity,
        )
        left = [sv for sv in left if former.get(NODE_ID.type(line[sv][-1]))]
        for sv in left:
            line[sv].append(int(former[NODE_ID.type(line[sv][-1])][0].value[0]))
    return line


def _cuts(cg, made: dict[int, datetime]) -> dict[int, set | None]:
    """
    For each of `made`, level 2 nodes with the time each was made at, the pairs the edit
    that made it was asked to cut, none for a merge; None where no record tells. The root
    first over a node, by the first parent of each, is of that edit too, and its row names
    the edit at the node's own time.
    """
    nodes = np.array(list(made), dtype=NODE_ID)
    at, top = nodes.copy(), cg.meta.layer_count
    while (low := (at != 0) & (cg.get_chunk_layers(at) < top)).any():
        under, place = unique(at[low], return_inverse=True)
        lives = cg.get_parents(under, current=False, fail_to_zero=True)
        at[low] = np.array([life[-1][0] for life in lives], dtype=NODE_ID)[place]
    logs, roots, named = attributes.OperationLogs, unique(at[at != 0]), {}
    if roots.size:
        named = cg.client.read_nodes(node_ids=roots, properties=logs.OperationID)
    edits = {
        node: [int(one.value) for one in named.get(root, ()) if one.timestamp == when]
        for (node, when), root in zip(made.items(), at)
    }
    known = {one for of_node in edits.values() for one in of_node}
    if known and not all(edits.values()):
        # An edit whose process died is finished under its own ID and at a later time: its
        # log row holds the time of each try, and a node of the first is under no root.
        tries = cg.client.read_nodes(
            node_ids=np.array(sorted(known), dtype=NODE_ID),
            properties=logs.OperationTimeStamp,
        )
        tries = {
            int(one): {get_valid_timestamp(cell.value) for cell in cells}
            for one, cells in tries.items()
        }
        for node, when in made.items():
            if not edits[node]:
                edits[node] = [one for one, times in tries.items() if when in times]
    asked = _asked_to_cut(cg, known)
    cuts = {
        node: [asked.get(one) for one in of_node] for node, of_node in edits.items()
    }
    return {
        node: set().union(*of_node) if of_node and None not in of_node else None
        for node, of_node in cuts.items()
    }


def _asked_to_cut(cg, edits: set[int]) -> dict[int, set[frozenset[int]]]:
    """
    The pairs each of `edits` was asked to cut, by its log row, none for a merge. An undo or
    a redo that cuts names its pairs as a split does, the undo of a merge every one that
    merge made active.
    """
    logs, ids = attributes.OperationLogs, np.array(sorted(edits), dtype=NODE_ID)
    if ids.size == 0:
        return {}
    # The client takes a log row's time from its `RootID` cell.
    rows = cg.client.read_log_entries(ids, properties=[logs.RemovedEdge, logs.RootID])
    named = {
        int(edit): np.reshape(row.get(logs.RemovedEdge, ()), (-1, 2)).tolist()
        for edit, row in rows.items()
    }
    return {edit: set(map(frozenset, pairs)) for edit, pairs in named.items()}
