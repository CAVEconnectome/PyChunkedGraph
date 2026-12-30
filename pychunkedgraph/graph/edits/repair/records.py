"""
The damage an edit's checks find, and what its retry did about it: the kinds of
inconsistency, the kind each reason stale resolution gives makes, one finding, the
findings a run's new IDs leave unmet, the retry's repairs, and the `Integrity` cell
that states a root's state.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

import numpy as np
from kvdbclient.id_arrays import unique

from ... import attributes
from ... import basetypes
from ... import types
from ...edges.stale import Unresolved


def integrity_cell(
    state: attributes.Hierarchy.IntegrityStates,
) -> dict[attributes._Attribute, object]:
    """The `Integrity` cell stating `state` on a root's row."""
    return {attributes.Hierarchy.Integrity: state.value}


class Damage(Enum):
    """What a damage check found, each said of the nodes its `Finding` holds."""

    KEPT_PARTNER = (
        "share a cross edge with the nodes being grouped but have another parent"
    )
    KEPT_SIBLING = "are children of an old ID but have another parent"
    NO_SUPERVOXEL_EDGE = (
        "are a level 2 node and the cx partners it has no supervoxel edge to"
    )
    NO_CHILD_EDGE = "are a node and the cx partners no child of it has an edge for"
    NO_REPLACEMENT = "are a node and the stale cx partners no node takes the place of"
    STALE_NODE = "are level 2 nodes a tree lists that an edit has replaced"
    STALE_ABOVE = (
        "are nodes above level 2 a tree lists whose supervoxels an edit has put under"
        " others"
    )
    FAILED_CHECK = "are new roots whose trees failed a check after the rebuild"
    PARENT_LINK = (
        "are listed by a node their own parent cell does not name, or are roots"
        " holding a parent cell"
    )
    LISTED_TWICE = "are listed by two parents, or twice by one"
    PLACEMENT = "are children at or above their parent's layer, or outside its chunk"
    PARTNER_APART = (
        "are, pair by pair, a node and a cx partner in its cx edges at a layer, a node"
        " of its tree that sits under another node one layer above that layer"
    )
    GROUP_APART = "are parents whose children their cx edges do not join into one group"
    PARTNER_ELSEWHERE = (
        "are, pair by pair, a node and a cx partner in its cx edges, a node outside its"
        " tree that is not stale"
    )
    CROSS_EDGES_NOT_LIFTED = (
        "are, pair by pair, a new ID and a cx partner that only its cx edges hold, or"
        " only its children's"
    )
    LINEAGE = (
        "are new level 2 IDs under no new root, or new roots over no new level 2 ID"
    )
    DETACHED = "are nodes a tree a repair replaces held that no live tree holds then"
    REPLACEMENT = (
        "are children the new IDs list that no old ID held, children of old IDs no new"
        " ID lists, children listed twice or out of place, or new IDs listing none"
    )
    ROOT_LINEAGE = (
        "are roots the lineage names as former that no old ID climbs to, or old roots the"
        " old IDs climb to that it leaves out"
    )
    CROSS_EDGE_WRITE = (
        "are, pair by pair, a node the edit writes cx edges on and an old ID they name,"
        " where the node is a new ID or its cx edges name no new ID beside it"
    )


#: The finding each reason stale resolution gives for a cx partner it cannot replace.
UNRESOLVED = {
    Unresolved.NO_SUPERVOXEL_EDGE: Damage.NO_SUPERVOXEL_EDGE,
    Unresolved.NO_CHILD_EDGE: Damage.NO_CHILD_EDGE,
    Unresolved.NO_REPLACEMENT: Damage.NO_REPLACEMENT,
    Unresolved.APART: Damage.PARTNER_APART,
}


@dataclass(frozen=True)
class Finding:
    """One inconsistency a damage check met: its kind, the layer and the nodes."""

    kind: Damage
    layer: int
    nodes: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, "layer", int(self.layer))
        object.__setattr__(self, "nodes", tuple(int(node) for node in self.nodes))

    @property
    def ids(self) -> np.ndarray:
        """
        The nodes as one `NODE_ID` array: a finding holds Python ints, each made
        `NODE_ID` before numpy mixes them.
        """
        return np.asarray(self.nodes, dtype=basetypes.NODE_ID)


def nodes_of(findings: Iterable[Finding]) -> np.ndarray:
    """Every node `findings` hold, each once, sorted."""
    ids = [found.ids for found in findings]
    return unique(np.concatenate([types.empty_1d, *ids]))


def unmet(
    findings: Iterable[Finding], met: Iterable[Finding], made: frozenset[int]
) -> list[Finding]:
    """
    Each of `findings` holding a node outside `made`, a run's new IDs, that no finding
    of `met` of its kind and layer holds, whole: a finding's nodes keep its kind's layout.
    """
    held: dict[tuple[Damage, int], set[int]] = defaultdict(set)
    for found in met:
        held[(found.kind, found.layer)].update(found.nodes)
    return [
        found
        for found in findings
        if any(
            node not in made and node not in held[(found.kind, found.layer)]
            for node in found.nodes
        )
    ]


@dataclass
class Repair:
    """
    What an edit's retry, the run after its strict first run met damage, did to that
    damage, for its log row.
    """

    #: Whether this is the retry's, the run after the first run met damage.
    retry: bool = False
    #: The new roots its rebuild made of the locked trees, the edit applied.
    rebuilt: list[int] = field(default_factory=list)
    #: The live roots beside the edit's own whose locks it took, all at once, to rebuild.
    beside: list[int] = field(default_factory=list)
    #: The `judging.Scope` judging every tree involved found, its findings the sure
    #: ones: what the retry repairs, whichever operation's `_apply` runs it. Held
    #: opaque here, as this leaf imports nothing else of the repair.
    scope: object = None
