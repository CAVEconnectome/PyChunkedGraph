"""
A repair's build, a delta like an edit: each damaged node `judging.py` made sure of is
replaced at its own layer, a level 2 node with cx edges from its supervoxel pairs as
ingest makes them, a node above with its children's cx edges lifted, and the edit's
parent step rebuilds only their ancestors.
"""

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Callable

import numpy as np

from ... import basetypes
from ... import get_valid_timestamp
from ... import types
from ...cache import (
    correct_children,
    correct_parent,
    set_children,
    set_cross_edges,
    state_added,
)
from ...edges import Edges
from ...edges.stale import left_out
from ...edges.utils import active_pairs, both_ways, concatenate_edges
from ...edges.utils import in2d, in2d_either_way, listed_by, listing_index
from ...utils.flatgraph import components
from ..edits import CreateParentNodes, new_ids_by_chunk
from ..utils import _init_old_hierarchy
from .check import PATH, Tree, findings_of, live, roots_of, settled
from .exceptions import DamagedHierarchy
from .judging import Scope
from .rejoin import held_elsewhere, rejoined
from .proof import refuse_left_out
from .records import Damage, Repair, nodes_of

NODE_ID = basetypes.NODE_ID
#: The chunks whose edge files the repair reads at once: a file holds every pair of its
#: chunk, so many chunks read together can exhaust memory.
_CHUNKS_A_READ = 64


@dataclass(frozen=True)
class Seeds:
    """
    What the repair replaces and what it corrects of storage: the level 2 nodes and the
    nodes above it replaces, each old parent with the children it leaves out, and each
    child whose parent is another than its own cell names, that parent by child. And
    `gone`, the nodes it drops with none in their place: the replaced level 2 nodes whose
    supervoxels live trees hold, and the nodes above that keep no child; and `elsewhere`,
    rows of another replaced level 2 node and a supervoxel of its a live tree holds.
    """

    level2: np.ndarray
    upper: np.ndarray
    dropped: dict[int, np.ndarray]
    moved: dict[int, int]
    gone: np.ndarray
    elsewhere: np.ndarray


def _damaged_in(
    tree: Tree,
    nodes: np.ndarray,
    apart: np.ndarray,
    gone: np.ndarray,
    placed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    In `tree`: the indices of every finding's node and of the children of a parent of
    `apart`, less those parents and `gone`, replaced nodes dropped with none in their
    place; the rows listing one of them whose stored parent is another node; and the rows
    listing one of `gone` or of `placed`, children no parent may keep.
    """
    at, apart_at, gone_at, placed_at = map(tree.find, (nodes, apart, gone, placed))
    under = tree.children_of(apart_at[apart_at >= 0])
    at = np.union1d(at[at >= 0], under)
    at = np.setdiff1d(at, np.union1d(apart_at, gone_at))
    wrong = tree.misowned(tree.lists[np.isin(tree.lists[:, 1], at)])
    unkept = np.union1d(gone_at, placed_at)
    unkept = tree.lists[np.isin(tree.lists[:, 1], unkept[unkept >= 0])]
    return at, wrong, unkept


def _moved_children(
    cg, trees: list[Tree], wrong: list[np.ndarray], parent_ts
) -> dict[int, int]:
    """
    Each child of the rows `wrong` whose stored parent, or none, sits under no live
    root, with the one live node listing it: the dead tree was replaced, so that live
    node holds it. A child two live nodes list fails the edit: no stored fact picks one.
    """
    children = [tree.nodes[rows[:, 1]] for tree, rows in zip(trees, wrong)]
    children = np.unique(np.concatenate([types.empty_1d, *children])).astype(NODE_ID)
    held = settled(
        cg,
        children,
        lambda: live(cg, roots_of(cg, children, parent_ts), parent_ts),
        parent_ts,
    )
    dead = children[~held]
    moved, twice = {}, []
    for child in dead.tolist():
        listing_parents = set()
        for tree in trees:
            at = tree.find(np.array([child], dtype=NODE_ID))[0]
            if at >= 0:
                listing_parents.update(tree.nodes[tree.listing_parents_of(at)].tolist())
        if len(listing_parents) > 1:
            twice.append(child)
        else:
            moved[int(child)] = int(listing_parents.pop())
    if twice:
        twice = np.array(twice, dtype=NODE_ID)
        raise DamagedHierarchy.of(
            f"no stored fact picks which live parent holds {twice.tolist()}, listed by"
            " two under no live stored parent",
            findings_of(cg, Damage.LISTED_TWICE, twice),
        )
    return moved


def _kept(
    tree: Tree, base: np.ndarray, wrong: np.ndarray
) -> tuple[np.ndarray, set[tuple[int, int]], np.ndarray]:
    """
    The nodes of `base` the repair replaces, and the rows `wrong` grown by each one above
    level 2 keeping no child, dropped from each node listing it until none is empty; an
    empty root fails. No row of an empty one is given: it is in no tree now, and its
    stored children say what a cx edge holding it stood for. Those empty ones, last.
    """
    drops, gone = {tuple(row) for row in wrong.tolist()}, np.zeros(0, dtype=np.int64)
    # Only below a path node was each child's parent cell read, which `kept` rests on.
    unread = tree.nodes[base[tree.kind[base] != PATH]]
    assert unread.size == 0, f"the repair decides on {unread.tolist()}, not judged"
    while True:
        seeds = np.setdiff1d(base, gone)
        upper = seeds[tree.layers[seeds] > 2]
        kept = {
            seed
            for seed, child in tree.lists[np.isin(tree.lists[:, 0], upper)].tolist()
            if (seed, child) not in drops and tree.own[child] == tree.nodes[seed]
        }
        empty = np.array([at for at in upper.tolist() if at not in kept], dtype=int)
        if empty.size == 0:
            left = set(gone.tolist())
            return seeds, {row for row in drops if row[0] not in left}, gone
        roots = tree.nodes[empty[tree.up[empty] < 0]]
        if roots.size:
            raise DamagedHierarchy(
                f"the repair leaves the roots {roots.tolist()} no child, and no stored"
                " fact says their objects end"
            )
        listing = tree.lists[np.isin(tree.lists[:, 1], empty)]
        drops |= {tuple(row) for row in listing.tolist()}
        gone = np.union1d(gone, empty)
        base = np.union1d(base, listing[:, 0])


def _damaged(cg, scope: Scope, parent_ts) -> Seeds:
    """
    The seeds of `scope`'s findings: every finding's node in the trees read, the
    children of a parent whose children no cx edges connect in its place, each parent
    that gives a child up or takes one, and each node listing a seed that keeps no child.
    A parent gives up a child whose stored parent is another node under a live root, a
    misplaced one, a replaced level 2 node whose supervoxels live trees hold, and one
    `rejoined` puts under another.
    """
    of = defaultdict(list)
    for finding in scope.findings:
        of[finding.kind].append(finding.ids)
    stale = nodes_of(one for one in scope.findings if one.kind is Damage.STALE_NODE)
    gone, elsewhere = held_elsewhere(cg, stale, parent_ts)
    # A cx edge no child of its node holds says nothing against its cx partners.
    named = [
        found.ids[:1] if found.kind is Damage.NO_CHILD_EDGE else found.ids
        for found in scope.findings
    ]
    nodes = np.setdiff1d(np.concatenate([types.empty_1d, *named]), gone)
    apart = np.concatenate([types.empty_1d, *of[Damage.GROUP_APART]])
    placed, left = np.concatenate([types.empty_1d, *of[Damage.PLACEMENT]]), [gone]
    found = [_damaged_in(tree, nodes, apart, gone, placed) for tree in scope.trees]
    moved = _moved_children(
        cg, scope.trees, [wrong for _, wrong, _ in found], parent_ts
    )
    moved_ids = np.array(list(moved), dtype=NODE_ID)
    listing_parents = np.array(list(moved.values()), dtype=NODE_ID)
    level2, upper, dropped = [types.empty_1d], [types.empty_1d], defaultdict(set)
    for tree, (at, wrong, unkept) in zip(scope.trees, found):
        # A moved child counts as a child of the live node listing it, for the drops
        # and the ancestor rule.
        own, moved_at = tree.own.copy(), tree.find(moved_ids)
        own[moved_at[moved_at >= 0]] = listing_parents[moved_at >= 0]
        before = replace(tree, own=own)
        tree, taken, _ = rejoined(cg, before, parent_ts)
        moved.update(taken)
        child = tree.find(np.array(list(taken), dtype=NODE_ID))
        touched = tree.find(np.concatenate([before.own[child], tree.own[child]]))
        wrong = np.concatenate([tree.misowned(wrong), unkept])
        base = np.unique(np.concatenate([at, wrong[:, 0], touched]))
        seeds, drops, empty = _kept(tree, base, wrong)
        left.append(tree.nodes[empty])
        level2.append(tree.nodes[seeds[tree.layers[seeds] == 2]])
        upper.append(tree.nodes[seeds[tree.layers[seeds] > 2]])
        for listing_parent, child in drops:
            dropped[int(tree.nodes[listing_parent])].add(int(tree.nodes[child]))
    return Seeds(
        level2=np.unique(np.concatenate(level2)).astype(NODE_ID),
        upper=np.unique(np.concatenate(upper)).astype(NODE_ID),
        dropped={
            parent: np.array(sorted(children), dtype=NODE_ID)
            for parent, children in dropped.items()
        },
        moved=moved,
        gone=np.unique(np.concatenate(left)).astype(NODE_ID),
        elsewhere=elsewhere,
    )


def _correct(cg, seeds: Seeds, parent_ts) -> None:
    """
    State `seeds`' decisions about old nodes as corrections of storage as of the edit's
    read time: each moved child's parent, and each old parent's children, those it takes
    beside its own, less those it leaves out. Every read of the edit answers them, but
    for one of an earlier time, and no row carries them.
    """
    since, takes = get_valid_timestamp(parent_ts), defaultdict(list)
    for child, listing_parent in seeds.moved.items():
        correct_parent(cg, child, listing_parent, since)
        takes[listing_parent].append(child)
    listing_parents = np.array(sorted({*seeds.dropped, *takes}), dtype=NODE_ID)
    if listing_parents.size == 0:
        return
    for listing_parent, children in cg.get_children(
        listing_parents, stored=True
    ).items():
        taken = np.array(takes[int(listing_parent)], dtype=NODE_ID)
        left = seeds.dropped.get(int(listing_parent), types.empty_1d)
        children = np.setdiff1d(np.union1d(children, taken), left)
        correct_children(cg, listing_parent, children, since)


def _held(cg, scope: Scope) -> np.ndarray:
    """
    Rows of a node and the root it was under, the cut of the trees judged below their
    path: each path node at level 2 and each other child a path node lists. Every other
    level 2 node of a tree is one of these or under one, whose subtree an edit leaves as
    it is.
    """
    rows = [types.empty_2d]
    for tree in scope.trees:
        on_path = tree.kind == PATH
        cut = np.zeros(tree.nodes.size, dtype=bool)
        cut[tree.children_of(np.flatnonzero(on_path))] = True
        cut = np.flatnonzero(np.where(on_path, tree.layers == 2, cut))
        tops = tree.climb(cut, cg.meta.layer_count)
        roots = np.where(tops >= 0, tree.nodes[np.maximum(tops, 0)], 0)
        rows.append(np.column_stack([tree.nodes[cut], roots]).astype(NODE_ID))
    return np.unique(np.concatenate(rows).astype(NODE_ID), axis=0)


def _listing(
    cg, level2: np.ndarray, elsewhere: np.ndarray, parent_ts
) -> tuple[np.ndarray, np.ndarray]:
    """
    Each supervoxel the child lists of `level2` hold, less the rows `elsewhere` of a node
    and one of its supervoxels, sorted, and its one parent among them: of two that list
    it, its stored parent, else the first that lists it.
    """
    svs, holders = listing_index(cg.get_children(level2))
    if elsewhere.size:
        left = in2d(np.column_stack([holders, svs]), elsewhere)
        svs, holders = svs[~left], holders[~left]
    shared = np.unique(svs[1:][svs[1:] == svs[:-1]])
    if shared.size == 0:
        return svs, holders
    parents = cg.get_parents(shared, time_stamp=parent_ts, fail_to_zero=True)
    stored = np.zeros(svs.size, dtype=NODE_ID)
    among = np.isin(svs, shared)
    stored[among] = np.asarray(parents, dtype=NODE_ID)[
        np.searchsorted(shared, svs[among])
    ]
    order = np.lexsort((np.arange(svs.size), holders != stored, svs))
    svs, holders = svs[order], holders[order]
    first = np.r_[True, svs[1:] != svs[:-1]]
    return svs[first], holders[first]


def _touching_pairs(cg, level2: np.ndarray, svs: np.ndarray, parent_ts) -> np.ndarray:
    """
    The supervoxel pairs of the edge files and the edits' of `parent_ts` with an end among
    `svs`, those `level2` list, read `_CHUNKS_A_READ` of their chunks at a time and past
    the open edit's memo, which would keep every file read. None is of a supervoxel a
    split replaced: its parent cell can still hold one of `level2`.
    """
    # pylint: disable-next=import-outside-toplevel
    from ....io.edges import get_chunk_edges

    if cg.mock_edges is not None:
        pairs = cg.mock_edges.get_pairs()
        pairs = pairs[np.isin(pairs, svs).any(axis=1)].astype(NODE_ID)
        return cg.without_replaced_svs(Edges(*pairs.T), svs).get_pairs()
    chunks = np.unique(cg.get_chunk_ids_from_node_ids(level2))
    found = [types.empty_2d]
    for start in range(0, chunks.size, _CHUNKS_A_READ):
        batch = chunks[start : start + _CHUNKS_A_READ]
        files = get_chunk_edges(
            cg.meta.data_source.EDGES, cg.get_chunk_coordinates_multiple(batch)
        )
        edited = cg.get_edges_from_edits(batch, parent_ts).values()
        pairs = concatenate_edges([*files.values(), *edited]).get_pairs()
        found.append(pairs[np.isin(pairs[:, 0], svs) | np.isin(pairs[:, 1], svs)])
    pairs = np.unique(np.concatenate(found).astype(NODE_ID), axis=0)
    return cg.without_replaced_svs(Edges(*pairs.T), svs).get_pairs()


def _remade(
    cg,
    edited: np.ndarray,
    listed: tuple[np.ndarray, np.ndarray],
    pairs: np.ndarray,
    ends: np.ndarray,
    joins: np.ndarray,
    time_stamp,
) -> dict[int, np.ndarray]:
    """
    The level 2 nodes `edited` made anew, as the edit's level 2 step makes them: each
    new node, stated with its supervoxels, a group of theirs that `pairs`, of level 2
    nodes `ends`, join inside one node, or that one of the edit's own `joins` joins
    inside one chunk.
    """
    svs = listed[0][np.isin(listed[1], edited)]
    chunks = cg.get_chunk_ids_from_node_ids(ends.ravel()).reshape(ends.shape)
    inside = np.isin(ends, edited).all(axis=1)
    inside &= (ends[:, 0] == ends[:, 1]) | (joins & (chunks[:, 0] == chunks[:, 1]))
    groups = components(pairs[inside], svs)
    # A group lies in one level 2 chunk, the chunk of the old node holding it.
    firsts = np.array([group[0] for group in groups], dtype=NODE_ID)
    chunk_of = cg.get_chunk_ids_from_node_ids(listed_by(listed, firsts))
    new_ids = new_ids_by_chunk(cg, chunk_of)
    made = {}
    for chunk in np.unique(chunk_of).tolist():
        at = np.flatnonzero(chunk_of == chunk)
        for new_id, i in zip(new_ids[chunk], at.tolist()):
            made[int(new_id)] = groups[i]
            set_children(cg, new_id, groups[i], time_stamp=time_stamp)
    return made


def _cx(
    cg, level2: np.ndarray, pairs: np.ndarray, ends: np.ndarray
) -> dict[int, dict[int, np.ndarray]]:
    """
    Each of `level2`'s cx edges by layer, from the cross-chunk pairs of `pairs`, whose
    level 2 nodes are `ends`, every layer stated so no stored cx edge survives.
    """
    layers = range(2, cg.meta.layer_count)
    cx = {node: {layer: types.empty_2d for layer in layers} for node in level2.tolist()}
    if pairs.size == 0:
        return cx
    at = np.asarray(cg.get_cross_chunk_edges_layer(pairs))
    ends, at = ends[at >= 2], at[at >= 2]
    ends = both_ways(ends).astype(NODE_ID)
    at = np.concatenate([at, at])
    mine = np.isin(ends[:, 0], level2)
    ends, at = ends[mine], at[mine]
    for layer in np.unique(at).tolist():
        rows = np.unique(ends[at == layer], axis=0)
        starts, first = np.unique(rows[:, 0], return_index=True)
        for node, edges in zip(starts.tolist(), np.split(rows, first[1:])):
            cx[node][layer] = edges
    return cx


def repair_edit(
    cg,
    *,
    scope: Scope,
    operation_id,
    time_stamp,
    repair: Repair,
    check: Callable[..., None],
    added: np.ndarray = types.empty_2d,
    removed: np.ndarray = types.empty_2d,
    parent_ts=None,
):
    """
    The edit with every damaged node `scope` found replaced: the level 2 ones made anew
    with the edit's own, and the parent step regrouping the children each one above
    keeps, up to the roots, the gate `check` judging the result. Returns the new roots, a
    merge's own first, the level 2 IDs to mesh from, and the rows to write.
    """
    added = np.asarray(added, dtype=NODE_ID).reshape(-1, 2)
    removed = np.asarray(removed, dtype=NODE_ID).reshape(-1, 2)
    touched = np.unique(np.concatenate([added.ravel(), removed.ravel()]))
    seeds = _damaged(cg, scope, parent_ts)
    # The repair's decisions correct storage before any old row is read, so every read
    # of the edit, a `stored=True` one included, follows the live tree.
    _correct(cg, seeds, parent_ts)
    damaged, upper = seeds.level2, seeds.upper
    own = cg.get_parents(touched, time_stamp=parent_ts, fail_to_zero=True)
    old_l2 = np.union1d(damaged, np.asarray(own, dtype=NODE_ID)[np.asarray(own) != 0])
    listed = _listing(cg, old_l2, seeds.elsewhere, parent_ts)
    old_l2 = np.unique(listed[1])

    pairs = _touching_pairs(cg, old_l2, listed[0], parent_ts)
    joins = np.repeat([False, True], [len(pairs), len(added)])
    pairs = np.concatenate([pairs, added])
    ends = listed_by(listed, pairs)
    outside = ends == 0
    stored = cg.get_parents(pairs[outside], time_stamp=parent_ts, fail_to_zero=True)
    ends[outside] = np.asarray(stored, dtype=NODE_ID)
    # A pair is active as the edits test it, its ends sharing the node one layer above
    # its layer; only the edit's own added pairs join anew. The test climbs corrected
    # storage, so a moved child's pairs go through the live node listing it.
    keep = (ends != 0).all(axis=1)
    active = active_pairs(cg, pairs, parent_ts, stored=True)
    off = keep & ~joins & ~active
    if removed.size:
        off &= ~in2d_either_way(pairs, removed)
    off = both_ways(pairs[off])
    off = off[np.isin(off[:, 0], listed[0])]
    off = off[np.asarray(cg.get_cross_chunk_edges_layer(off)) > 1]
    refuse_left_out(left_out(cg, off, parent_ts), parent_ts)
    keep &= joins | active
    if removed.size:
        keep &= ~in2d_either_way(pairs, removed)
    pairs, ends, joins = pairs[keep], ends[keep], joins[keep]
    # Every old row is read before a new one is stated: the edit cache answers a stated
    # cell at any time, so a later climb from an old node would reach the new ones.
    old_hierarchy_d = _init_old_hierarchy(cg, old_l2, parent_ts=parent_ts)
    # A damaged node beside those over the remade level 2 nodes is replaced as they are,
    # and so are its own ancestors.
    upper = upper[~np.isin(upper, np.array(list(old_hierarchy_d), dtype=NODE_ID))]
    root = cg.get_chunk_layers(upper) == cg.meta.layer_count
    old_hierarchy_d.update((node, {cg.meta.layer_count: node}) for node in upper[root])
    if not root.all():
        above = _init_old_hierarchy(cg, upper[~root], parent_ts=parent_ts)
        old_hierarchy_d.update(above)

    made = _remade(cg, old_l2, listed, pairs, ends, joins, time_stamp)
    replaced = listed_by(listing_index(made), pairs)
    ends = np.where(replaced != 0, replaced, ends)
    new_l2 = np.array(list(made), dtype=NODE_ID)
    state_added(cg, added)
    for node, cx in _cx(cg, new_l2, pairs, ends).items():
        set_cross_edges(cg, node, cx, time_stamp=time_stamp)

    new_old_id_d, old_new_id_d = defaultdict(set), defaultdict(set)
    for new_id, svs in made.items():
        for old in np.unique(listed_by(listed, svs)).tolist():
            new_old_id_d[new_id].add(old)
            old_new_id_d[old].add(new_id)
    create_parents = CreateParentNodes(
        cg,
        new_l2_ids=new_l2,
        old_hierarchy_d=old_hierarchy_d,
        new_old_id_d=new_old_id_d,
        old_new_id_d=old_new_id_d,
        operation_id=operation_id,
        time_stamp=time_stamp,
        parent_ts=parent_ts,
        l2_edges_from_supervoxels=True,
        removed=removed,
        repaired=True,
        dropped=seeds.gone,
        held=_held(cg, scope),
    )
    new_roots = create_parents.run()
    # A round the checks fail reports the placeholder roots it made, which exist nowhere;
    # one that passes, the real roots `finish` makes of them.
    at = len(repair.rebuilt)
    repair.rebuilt.extend(int(root) for root in new_roots)
    new_roots, new_l2, rows = create_parents.finish(new_roots, check)
    if added.size:
        # A viewer shows the first new root of a merge, which alone makes one.
        merged = cg.get_root(added[0, 0], time_stamp=parent_ts)
        new_roots = sorted(new_roots, key=lambda root: root != merged)
    repair.rebuilt[at:] = [int(root) for root in new_roots]
    return new_roots, new_l2, rows
