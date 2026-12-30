"""
What a repair judges: after an edit's first run raises, and after each of a repair's that
does, every stored tree the damage leads to, along the edit's path and the damage met on
it, as the gate reads an edit's own. What the judgings find is sorted into the sure, which
a repair acts on, and the rest, which ends the edit.
"""

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from kvdbclient.id_arrays import isin, setdiff1d, union1d, unique

from ... import basetypes
from ... import types
from ...edges.stale import get_ancestors
from ...edges.utils import cx_rows, flat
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
    What the judging of every root involved found: `tree`, the trees under all of `roots`
    read as one along their path; the findings; and `seeds`, the nodes the path was read
    for.
    """

    tree: Tree
    findings: list[Finding]
    roots: np.ndarray
    seeds: np.ndarray

    @property
    def path(self) -> np.ndarray:
        """Every path node: each root judged and each node a repair decides on among
        them."""
        return self.tree.nodes[self.tree.kind == PATH]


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
        self.seeds = union1d(first.level2, setdiff1d(led, made)).astype(NODE_ID)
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
        nodes = setdiff1d(upper, seen)
        seen = union1d(seen, nodes)
    links = np.concatenate(links).astype(NODE_ID)
    chain, under = types.empty_1d, sought
    while under.size:
        under = setdiff1d(links[isin(links[:, 1], under), 0], chain)
        chain = union1d(chain, under)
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
    at = union1d(at[at >= 0], tree.children_of(parents[parents >= 0]))
    while True:
        listing = setdiff1d(tree.listing_parents_of(at), at)
        if listing.size == 0:
            return tree.nodes[at.astype(np.int64)]
        at = union1d(at, listing)


class _Reach:
    """
    How far a round's judging reads: `roots`, the edit's own and the live roots a
    finding's node climbs to by its stored parents, since a node a tree lists may climb
    into another; and in their trees a path: the seeds, their stored ancestors, and every
    node on a chain of child lists from a root down to one of these. It grows until every
    node a repair decides on is a path node, whose children's parent cells are read.
    """

    def __init__(self, cg, roots: np.ndarray, seeds: np.ndarray, parent_ts) -> None:
        self._cg, self._parent_ts = cg, parent_ts
        self.roots = unique(np.asarray(roots, dtype=NODE_ID))
        self.seeds = self.path = types.empty_1d
        self._lengthen(types.empty_1d, seeds)

    def _lengthen(self, roots: np.ndarray, seeds: np.ndarray) -> bool:
        """Judge `roots` too, and along `seeds`; whether a root or the path is new."""
        cg, before = self._cg, self.path
        self.roots = union1d(self.roots, roots).astype(NODE_ID)
        self.seeds = union1d(self.seeds, seeds).astype(NODE_ID)
        # A climb ends at a node with no stored parent, as one of a dead tree can be.
        lines = get_ancestors(cg, self.seeds, cg.meta.layer_count, self._parent_ts)
        lines = union1d(self.seeds, lines)
        chains = _listing_chains(cg, self.roots, lines)
        self.path = unique(np.concatenate([self.roots, lines, chains]))
        return roots.size > 0 or not np.array_equal(before, self.path)

    def grow(
        self, tree: Tree, findings: list[Finding], stale: np.ndarray = types.empty_1d
    ) -> bool:
        """
        Reach what `findings` in `tree` lead to, and `stale`, nodes above level 2, each
        down to the level 2 node it is stale by. Whether that is further than before.
        """
        cg, nodes = self._cg, nodes_of(findings)
        tops = roots_of(cg, nodes, self._parent_ts)
        held = unique(tops[live(cg, tops, self._parent_ts)])
        seeds = np.concatenate([nodes, _decided(tree, findings), stale])
        return self._lengthen(setdiff1d(held, self.roots), seeds)


def judge_involved(cg, roots: np.ndarray, parent_ts, met: Met) -> Scope:
    """
    The trees under `roots`, the edit's own, and under each other live root the damage
    leads to, judged as one at `parent_ts` along the path of the nodes a repair decides
    on: `met`'s, what its last judging read among them, and those this one finds. What
    needs only the path and its children is judged first, since each finding can lengthen
    the path, then the trees, and the stale cx partners last.
    """
    asked = met.asked
    first = asked.by_pairs(met.findings)
    seeds = [met.seeds, nodes_of(met.findings), nodes_of(first)]
    if met.last is not None:
        seeds, roots = [*seeds, met.last.seeds], met.last.roots
    reach = _Reach(cg, roots, np.concatenate(seeds), parent_ts)
    while True:
        tree, found, stale = judge_stored(
            cg, reach.roots, reach.path, parent_ts, asked.stale, near=True
        )
        if reach.grow(tree, found, stale):
            continue
        tree, found, stale = judge_stored(
            cg, reach.roots, reach.path, parent_ts, asked.stale
        )
        findings = first + found
        if reach.grow(tree, findings, stale):
            continue
        named = asked.named_now(tree)
        findings = findings + asked.unresolved + partners_apart(named, kept=True)
        if not reach.grow(tree, findings):
            findings = _but_parted(cg, tree, named, findings, parent_ts)
            return Scope(named, findings, reach.roots, reach.seeds)


def _but_parted(
    cg, tree: Tree, named: Tree, findings: Iterable[Finding], parent_ts
) -> list[Finding]:
    """
    `findings` in `tree`, each once, less each parent whose children fall apart only where
    an edit left two nodes over the children of one, or a node it replaced: they are
    several groups, and one once `rejoined` puts those nodes together in `named`, the
    same tree, less what a repair drops. What parts them is found on its own.
    """
    findings = list(dict.fromkeys(findings))
    apart = [found for found in findings if found.kind is Damage.GROUP_APART]
    if not apart:
        return findings
    stale = nodes_of(found for found in findings if found.kind is Damage.STALE_NODE)
    gone, _ = held_elsewhere(cg, stale, parent_ts)
    parents, after = nodes_of(apart), rejoined(cg, named, parent_ts)
    at = tree.find(parents)
    mended = {
        parent
        for parent, place in zip(parents.tolist(), at.tolist())
        if place >= 0
        and len(own_groups(tree, place)) > 1
        and after.one_group(place, gone)
    }
    left = []
    for found in findings:
        if found.kind is Damage.GROUP_APART:
            nodes = [node for node in found.nodes if node not in mended]
            if not nodes:
                continue
            found = Finding(found.kind, found.layer, nodes)
        left.append(found)
    return left


#: Kinds two stored rows contradicting each other make sure as read: one of the two is
#: wrong. Which one is never read off them: the supervoxel edges behind a cx edge say
#: whether its ends belong together, `rejoined`, and a node made anew keeps those alone.
_SURE_AS_READ = {
    Damage.PARENT_LINK,
    Damage.LISTED_TWICE,
    Damage.PLACEMENT,
    Damage.STALE_NODE,
    Damage.STALE_ABOVE,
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


def _proved_apart(
    cg, tree: Tree, told: list[Finding], parent_ts
) -> dict[Finding, bool]:
    """
    Whether every parent a finding of `told` reports holds groups of children, two at
    least, each proved apart from the rest, all of them in the same reads; no word on a
    finding with a parent whose children are one group.
    """
    sides, asked = [], {}
    for finding in told:
        parents = [at for at in tree.find(finding.ids).tolist() if at >= 0]
        groups = [own_groups(tree, at) for at in parents]
        if any(len(held) < 2 for held in groups):
            continue
        first = len(sides)
        for at, held in zip(parents, groups):
            rest = [setdiff1d(tree.children_of(at), group) for group in held]
            sides += [
                (tree.nodes[one], tree.nodes[two]) for one, two in zip(held, rest)
            ]
        asked[finding] = slice(first, len(sides))
    apart = _apart(cg, sides, parent_ts)
    return {finding: apart[its].all() for finding, its in asked.items()}


def sort_findings(cg, scope: Scope, parent_ts) -> tuple[list[Finding], list[Finding]]:
    """
    `scope`'s findings split into the sure and the rest: sure as read when two stored
    rows contradict each other, a reported cx edge only once `_unjoined` proves it
    false, a parent's children groups only once `_apart` proves them apart.
    """
    told = [found for found in scope.findings if found.kind in _SURE_ON_UNJOINED]
    edges = [cx_rows(found.ids[0], found.ids[1:]) for found in told]
    false = _unjoined(cg, np.concatenate([types.empty_2d, *edges]), parent_ts)
    ends = np.cumsum([len(one) for one in edges])[:-1]
    proven = {found: one.all() for found, one in zip(told, np.split(false, ends))}
    parted = [found for found in scope.findings if found.kind is Damage.GROUP_APART]
    proven |= _proved_apart(cg, scope.tree, parted, parent_ts)
    sure, unsure = [], []
    for finding in scope.findings:
        proved = finding.kind in _SURE_AS_READ or proven.get(finding, False)
        (sure if proved else unsure).append(finding)
    return sure, unsure
