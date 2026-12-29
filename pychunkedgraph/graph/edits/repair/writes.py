"""
The checks of the rows `CreateParentNodes.run` writes, or must write, against storage and
the request, run after the check of the whole tree. The cells judged are those `run`
changed, `write_set` against the edit's cells as `run` started: a cell only the level 2
rebuild wrote is not judged here. Each rule is one function over the edit's record and
those cells, reading the old IDs' stored rows with `stored=True`, as a repair corrected
them; `check_writes` raises every finding at once, and no repair mends one.
"""

from dataclasses import dataclass

import numpy as np
from kvdbclient.id_arrays import isin, setdiff1d, union1d, unique

from ... import basetypes
from ... import types

from ...cache import new_nodes
from ...edges.utils import flat

from ..edits import EditFacts
from .exceptions import DamagedHierarchy
from .records import Damage, Finding
from .check import Writes, findings_by_layer, findings_of, misplaced

NODE_ID = basetypes.NODE_ID


@dataclass(frozen=True)
class Before:
    """What storage held of the edit's old IDs, at the time the edit reads at."""

    #: The stored children of the old IDs above level 2 that are no old ID and whose
    #: stored parent is that old ID: the children the new IDs above level 2 must list.
    children: np.ndarray
    #: The stored parent of each old ID, in the order of `replaced`, 0 for none.
    parents: np.ndarray


def stored_before(cg, edit: EditFacts) -> Before:
    """
    The children the new IDs above level 2 must list, and each old ID's stored parent,
    from one read of the stored children of the old IDs above level 2 and one of the
    stored parents of those children and of every old ID, as of the time the edit reads
    at, storage as an open repair corrected it.
    """
    old_ids = np.asarray(edit.replaced, dtype=NODE_ID)
    upper = old_ids[cg.get_chunk_layers(old_ids) > 2] if old_ids.size else old_ids
    children = cg.get_children(upper, stored=True)
    lists = [children.get(node, types.empty_1d) for node in upper]
    held, holders = flat(lists, upper)
    not_old = ~isin(held, old_ids)
    held, holders = held[not_old], holders[not_old]
    asked = np.concatenate([held, old_ids])
    parents = cg.get_parents(
        asked, stored=True, fail_to_zero=True, time_stamp=edit.parent_ts
    )
    parents = np.asarray(parents, dtype=NODE_ID)
    count = held.size
    owed = parents[:count] == holders
    return Before(children=held[owed], parents=parents[count:])


def replacement(cg, edit: EditFacts, before: Before, writes: Writes) -> list[Finding]:
    """
    The children the children cells `run` changed list wrongly. Each of
    `before.children` and each new ID below the new roots is listed once and nothing else
    is, each in its parent's chunk below its layer; every node with such a cell lists a
    child, and each new root is a new ID.
    """
    parents, listed = writes.listing_parents, writes.listed
    sizes = np.array([len(one) for one in writes.lists], dtype=int)
    listed_ids, counts = unique(listed, return_counts=True)
    roots = np.asarray(edit.new_roots, dtype=NODE_ID)
    new_ids = new_nodes(cg)
    below = new_ids[~isin(new_ids, roots)]
    expected = union1d(before.children, below)
    root_layers = cg.get_chunk_layers(roots)
    top = root_layers == cg.meta.layer_count
    # A root at level 2 lists its children in the level 2 rebuild's cell, never `run`'s.
    lists_own = isin(roots, parents) | (root_layers == 2)
    faults = [
        setdiff1d(listed_ids, expected),
        setdiff1d(expected, listed_ids),
        listed_ids[counts > 1],
        parents[sizes == 0],
        roots[~(top & lists_own)],
        listed[misplaced(cg, writes.owners, listed)],
    ]
    return findings_of(cg, Damage.REPLACEMENT, np.concatenate(faults))


def _former(cg, edit: EditFacts, before: Before) -> np.ndarray:
    """Whether each old ID of `edit` is a former root: top layer, no stored parent."""
    layers = cg.get_chunk_layers(np.asarray(edit.replaced, dtype=NODE_ID))
    return (before.parents == 0) & (layers == cg.meta.layer_count)


def root_lineage(cg, edit: EditFacts, before: Before) -> list[Finding]:
    """
    The roots of `edit.former_roots`, which the lineage cells are written from, and the
    old roots its old IDs climb to, where the two differ.
    """
    ends = np.asarray(edit.replaced, dtype=NODE_ID)[_former(cg, edit, before)]
    wrong = np.setxor1d(np.asarray(edit.former_roots, dtype=NODE_ID), ends)
    layers = np.full(wrong.size, cg.meta.layer_count)
    return findings_by_layer(Damage.ROOT_LINEAGE, layers, wrong)


def cx_edges_written(cg, edit: EditFacts, writes: Writes) -> list[Finding]:
    """
    Each old ID of `edit` held by a cx edge cell `run` changed, with that cell's node,
    where the node is a new ID or its cx edges there hold no new ID beside.
    """
    new_ids = new_nodes(cg)
    held = writes.cx_named
    if held.size == 0:
        return []
    _, cell = unique(held[:, :2], axis=0, return_inverse=True)
    cell = cell.reshape(-1)
    names_new = np.zeros(cell.max() + 1, dtype=bool)
    np.logical_or.at(names_new, cell, isin(held[:, 2], new_ids))
    old = isin(held[:, 2], np.asarray(edit.replaced, dtype=NODE_ID))
    stale = held[old & (isin(held[:, 0], new_ids) | ~names_new[cell])]
    return findings_by_layer(
        Damage.CROSS_EDGE_WRITE, stale[:, 1], stale[:, 0], stale[:, 2]
    )


def check_writes(cg, edit: EditFacts, writes: Writes) -> None:
    """
    Judge every cell `CreateParentNodes.run` changed, `writes`, or must write, by the
    rules above, against storage and `edit`. Every finding of every rule is raised at
    once, as one `DamagedHierarchy`.
    """
    before = stored_before(cg, edit)
    found = [
        *replacement(cg, edit, before, writes),
        *root_lineage(cg, edit, before),
        *cx_edges_written(cg, edit, writes),
    ]
    if found:
        raise DamagedHierarchy.of(
            f"the rows the edit writes for the new roots {edit.new_roots.tolist()}"
            " are inconsistent",
            found,
        )
