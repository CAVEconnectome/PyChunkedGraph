"""
What a repair judges: after an edit's first run raises, and after each of a repair's that
does, every stored tree the damage leads to, along the edit's path and the damage met on
it, as the gate reads an edit's own. What the judgings find is sorted into the sure, which
a repair acts on, and the rest, which ends the edit.
"""

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from ... import basetypes
from ... import types
from ...edges.stale import get_ancestors
from ...edges.utils import flat
from ..utils import _reaching
from .check import PATH, Asked, Tree, judge_stored, live, own_groups
from .check import partners_apart, roots_of
from .exceptions import DamagedHierarchy
from .proof import _apart, _unjoined
from .records import Damage, Finding, nodes_of, unmet
from .rejoin import held_elsewhere, rejoined

NODE_ID = basetypes.NODE_ID


@dataclass(frozen=True)
class Scope:
    """
    What the judging of every tree involved found: `trees`, one for each of `groups`, the
    roots judged together, as read along its path; the findings; and `seeds`, the nodes
    those paths were read for.
    """

    trees: list[Tree]
    findings: list[Finding]
    groups: list[np.ndarray]
    seeds: np.ndarray

    @property
    def roots(self) -> np.ndarray:
        """Every root judged."""
        return np.unique(np.concatenate(self.groups))

    @property
    def path(self) -> np.ndarray:
        """Every path node: each root judged and each node a repair decides on among
        them."""
        on_path = [tree.nodes[tree.kind == PATH] for tree in self.trees]
        return np.unique(np.concatenate(on_path))


class Met:
    """
    What an edit's runs and the judgings between them have met, for the rounds of its
    repair: `findings`, what the runs raised that holds a stored node, which each round
    sorts with its own; `seeds`, the stored level 2 nodes the edit replaces, along which
    the trees are judged beside the findings' nodes, since a run can fail on its own new
    nodes alone; and `last`, what the last judging found: the next goes on from its roots
    and its seeds, or it would come upon a root the damage led to with nothing under it
    to read it for. `asked` is what the judgings asked of storage at `parent_ts` beside
    the trees' rows.
    """

    def __init__(self, cg, first: DamagedHierarchy, parent_ts) -> None:
        self._cg, self._parent_ts = cg, parent_ts
        self.asked = Asked(cg, parent_ts)
        # What the first run's gate finds on its new IDs alone goes with that run; what
        # its rebuild refuses of them, before the gate, a repair makes again without. A
        # finding no reading of storage proves judges that run's own result, and goes with
        # it too: its stored nodes only lead the judging to where the run failed.
        stored = first.stored_findings()
        self.findings = tuple(found for found in stored if found.kind in PROVABLE)
        led = nodes_of(found for found in stored if found.kind not in PROVABLE)
        made = np.array(list(first.made | first.created), dtype=NODE_ID)
        self.seeds = np.union1d(first.level2, np.setdiff1d(led, made)).astype(NODE_ID)
        self.last: Scope | None = None
        self._judged: set[Finding] = set()

    def ask_anew(self) -> None:
        """Ask storage again, from now on, what it was asked of: its rows can differ."""
        self.asked = Asked(self._cg, self._parent_ts)

    def raised(self, damaged: DamagedHierarchy) -> bool:
        """
        Take in what a round's run raised, less what is on its own new IDs alone, which
        goes with it. Whether a round can follow: when any of it is new, and each new
        finding is of a kind a sort can prove.
        """
        fresh = unmet(damaged.findings, self.findings, damaged.made | damaged.created)
        self.findings += tuple(fresh)
        return bool(fresh) and all(found.kind in PROVABLE for found in fresh)

    def judged(self, scope: Scope) -> bool:
        """Take in what a round's judging found. Whether any of it is new: a round that
        repairs what the last one did ends as the last one did."""
        new = not self._judged.issuperset(scope.findings)
        self._judged.update(scope.findings)
        self.last = scope
        return new


def _listing_chains(cg, roots: np.ndarray, sought: np.ndarray) -> np.ndarray:
    """
    Every node on a chain of child lists from one of `roots` down to one of `sought`,
    storage's lists walked a layer a read, only into nodes whose chunk can hold one.
    """
    nodes, seen, links = roots, roots, [types.empty_2d]
    while nodes.size:
        nodes = nodes[_reaching(cg, nodes, sought)]
        children = cg.get_children(nodes) if nodes.size else {}
        listed, listing = flat([children[node] for node in nodes], nodes)
        links.append(np.column_stack([listing, listed]))
        upper = listed[cg.get_chunk_layers(listed) > 2]
        nodes = np.setdiff1d(upper, seen)
        seen = np.union1d(seen, nodes)
    links = np.concatenate(links).astype(NODE_ID)
    chain, under = types.empty_1d, sought
    while under.size:
        under = np.setdiff1d(links[np.isin(links[:, 1], under), 0], chain)
        chain = np.union1d(chain, under)
    return chain


def _decided(tree: Tree, findings: list[Finding]) -> np.ndarray:
    """
    The nodes of `tree` a repair of `findings` decides on: every finding's node, the
    children of a parent whose groups they find apart, and every node listing one of
    these, up to the tree's roots.
    """
    apart = [found.ids for found in findings if found.kind is Damage.GROUP_APART]
    at = tree.find(nodes_of(findings))
    parents = tree.find(np.concatenate([types.empty_1d, *apart]))
    at = np.union1d(at[at >= 0], tree.children_of(parents[parents >= 0]))
    while True:
        listing = np.setdiff1d(tree.listing_parents_of(at), at)
        if listing.size == 0:
            return tree.nodes[at.astype(np.int64)]
        at = np.union1d(at, listing)


class _Reach:
    """
    How far a round's judging reads: `groups`, roots judged together, the edit's own
    first and then the live roots a finding's node climbs to by its stored parents, since
    a node a tree lists may climb into another; and in each group's trees a path: the
    seeds, their stored ancestors, and every node on a chain of child lists from a root
    down to one of these. It grows until every node a repair decides on is a path node,
    whose children's parent cells are read.
    """

    def __init__(
        self, cg, groups: list[np.ndarray], seeds: np.ndarray, parent_ts
    ) -> None:
        self._cg, self._parent_ts = cg, parent_ts
        self.groups = [np.unique(np.asarray(group, dtype=NODE_ID)) for group in groups]
        self.seeds = types.empty_1d
        self.paths: list[np.ndarray] = []
        self._lengthen(types.empty_1d, seeds)

    @property
    def roots(self) -> np.ndarray:
        """Every root judged."""
        return np.unique(np.concatenate(self.groups))

    def _lengthen(self, roots: np.ndarray, seeds: np.ndarray) -> bool:
        """Judge `roots` too when there are any, and along `seeds`; whether any path is
        new."""
        cg, before = self._cg, self.paths
        if roots.size:
            self.groups.append(roots)
        self.seeds = np.union1d(self.seeds, seeds).astype(NODE_ID)
        # A climb ends at a node with no stored parent, as one of a dead tree can be.
        lines = get_ancestors(cg, self.seeds, cg.meta.layer_count, self._parent_ts)
        lines = np.union1d(self.seeds, lines)
        self.paths = [
            np.unique(np.concatenate([group, lines, _listing_chains(cg, group, lines)]))
            for group in self.groups
        ]
        return len(before) != len(self.paths) or not all(
            map(np.array_equal, before, self.paths)
        )

    def grow(
        self, trees: list[Tree], findings: list[Finding], stale: list[np.ndarray] = ()
    ) -> bool:
        """
        Reach what `findings` in `trees` lead to, and `stale`, nodes above level 2, each
        down to the level 2 node it is stale by. Whether that is further than before.
        """
        cg, nodes = self._cg, nodes_of(findings)
        tops = roots_of(cg, nodes, self._parent_ts)
        held = np.unique(tops[live(cg, tops, self._parent_ts)])
        decided = [_decided(tree, findings) for tree in trees]
        return self._lengthen(
            held[~np.isin(held, self.roots)], np.concatenate([nodes, *decided, *stale])
        )


def judge_involved(cg, roots: np.ndarray, parent_ts, met: Met) -> Scope:
    """
    Every tree under `roots`, the edit's own, and under each other live root the damage
    leads to, judged at `parent_ts` along the path of the nodes a repair decides on:
    `met`'s, what its last judging read among them, and those this one finds. What needs
    only the path and its children is judged first, since each finding can lengthen the
    path, then the trees, and the stale cx partners last.
    """
    first, asked = list(met.findings), met.asked
    seeds, groups = [met.seeds, nodes_of(first)], [roots]
    if met.last is not None:
        seeds, groups = [*seeds, met.last.seeds], met.last.groups
    reach = _Reach(cg, groups, np.concatenate(seeds), parent_ts)
    while True:
        near = [
            judge_stored(cg, group, path, parent_ts, asked.stale, near=True)
            for group, path in zip(reach.groups, reach.paths)
        ]
        trees, found, stale = zip(*near)
        if reach.grow(trees, sum(found, []), stale):
            continue
        whole = [
            judge_stored(cg, group, path, parent_ts, asked.stale)
            for group, path in zip(reach.groups, reach.paths)
        ]
        trees, found, stale = zip(*whole)
        findings = first + sum(found, [])
        if reach.grow(trees, findings, stale):
            continue
        named = [asked.named_now(tree) for tree in trees]
        findings += asked.unresolved
        findings += [
            found for tree in named for found in partners_apart(tree, kept=True)
        ]
        if not reach.grow(trees, findings):
            findings = _but_parted(cg, trees, named, findings, parent_ts)
            return Scope(named, findings, reach.groups, reach.seeds)


def _but_parted(
    cg,
    trees: Iterable[Tree],
    named: Iterable[Tree],
    findings: Iterable[Finding],
    parent_ts,
) -> list[Finding]:
    """
    `findings`, each once, less each parent whose children fall apart only where an edit
    left two nodes over the children of one, or a node it replaced, in every tree of
    `trees` holding it: they are several groups, and one once `rejoined` puts those nodes
    together in the same tree of `named`, less what a repair drops. What parts them is
    found on its own.
    """
    findings = list(dict.fromkeys(findings))
    apart = [found for found in findings if found.kind is Damage.GROUP_APART]
    if not apart:
        return findings
    stale = nodes_of(found for found in findings if found.kind is Damage.STALE_NODE)
    gone, _ = held_elsewhere(cg, stale, parent_ts)
    parents, mended, broken = nodes_of(apart), set(), set()
    for tree, now in zip(trees, named):
        after, at = rejoined(cg, now, parent_ts), tree.find(parents)
        for parent, place in zip(parents[at >= 0].tolist(), at[at >= 0].tolist()):
            one = len(own_groups(tree, place)) > 1 and after.one_group(place, gone)
            (mended if one else broken).add(parent)
    left = []
    for found in findings:
        if found.kind is Damage.GROUP_APART:
            nodes = [node for node in found.nodes if node not in mended - broken]
            if not nodes:
                continue
            found = Finding(found.kind, found.layer, nodes)
        left.append(found)
    return left


#: Kinds two stored rows contradicting each other make sure as read. A cx edge whose
#: ends share no node one layer above its layer backs no active pair, so a partner in
#: another tree, kept apart, or kept by another parent makes a false edge.
_SURE_AS_READ = {
    Damage.PARENT_LINK,
    Damage.LISTED_TWICE,
    Damage.PLACEMENT,
    Damage.STALE_NODE,
    Damage.KEPT_SIBLING,
    Damage.NO_SUPERVOXEL_EDGE,
    Damage.PARTNER_APART,
    Damage.PARTNER_ELSEWHERE,
    Damage.KEPT_PARTNER,
}
#: Kinds, each a node and cx partners of it, sure only when `_unjoined` proves each of
#: those cx edges false.
_SURE_ON_UNJOINED = {
    Damage.NO_REPLACEMENT,
    Damage.NO_CHILD_EDGE,
}
#: Every kind a sort can prove sure; a finding of any other kind judges a run's result,
#: which no reading of storage proves.
PROVABLE = frozenset(_SURE_AS_READ | _SURE_ON_UNJOINED | {Damage.GROUP_APART})


def _proved_apart(cg, scope: Scope, finding: Finding, parent_ts) -> bool:
    """Whether every parent `finding` reports holds children groups proved apart."""
    for parent in finding.ids.tolist():
        for tree in scope.trees:
            at = tree.find(np.array([parent], dtype=NODE_ID))[0]
            if at < 0:
                continue
            groups = own_groups(tree, at)
            if len(groups) < 2:
                return False
            for group in groups:
                rest = np.setdiff1d(tree.children_of(at), group)
                if not _apart(cg, tree.nodes[group], tree.nodes[rest], parent_ts):
                    return False
    return True


def sort_findings(cg, scope: Scope, parent_ts) -> tuple[list[Finding], list[Finding]]:
    """
    `scope`'s findings split into the sure and the rest: sure as read when two stored
    rows contradict each other, a reported cx edge only once `_unjoined` proves it
    false, a parent's children groups only once `_apart` proves them apart.
    """
    sure, unsure = [], []
    for finding in scope.findings:
        if finding.kind not in PROVABLE:
            proved = False
        elif finding.kind in _SURE_AS_READ:
            proved = True
        elif finding.kind in _SURE_ON_UNJOINED:
            node, partners = finding.ids[0], finding.ids[1:]
            unjoined = _unjoined(cg, int(node), partners, parent_ts)
            proved = np.isin(partners, unjoined).all()
        else:
            proved = _proved_apart(cg, scope, finding, parent_ts)
        (sure if proved else unsure).append(finding)
    return sure, unsure
