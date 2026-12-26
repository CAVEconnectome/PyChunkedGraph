"""
The check of the rebuilt tree along the edit's path: after an edit's rebuild the tree
under its new roots is judged, its path and frontier nodes whole and a deep node only
where its damage can spread into the path, and each breach fails the edit as damage.

A test of a rule the stored tree can break writes that damage into a small graph, as a
table holds it, and runs a user's edit on the object, or judges the stored tree along a
path that holds the damage on its frontier or deep under it. The two rules of an edit's
own new nodes, which no stored damage reaches, are run on a tree as read.
"""

import copy
from dataclasses import dataclass, field, fields, replace
from types import SimpleNamespace
from typing import Iterable

import numpy as np
import pytest
from kvdbclient.base import NewestCells

from ..helpers import SV, StorageReads, above, build_graph, edges, partners, spy
from ..helpers import while_written, write_cell
from ...graph import attributes, cache, get_valid_timestamp
from ...graph.edits import edits
from ...graph import basetypes, operation, types
from ...graph.edges import stale
from ...graph.edges.utils import active_pairs, cx_columns, in2d_either_way
from ...graph.edits.repair import proof
from ...graph.edits.repair.exceptions import DamagedHierarchy
from ...graph.edits.repair.records import Damage, Finding, Repair
from ...graph.edits.repair import check, gate, state
from ...graph.exceptions import LockingError
from .test_repair import _failure_text, _false_name, _flags, _named
from .test_repair import _over_a_gap, _retried
from .test_repair import _split, _stored_cells, _two_objects
from .test_repair import cut_and_whole
from .test_stale_edges import _far_cut, _row_of_chunks

_CX = attributes.Connectivity.CrossChunkEdge

_CHILD = attributes.Hierarchy.Child
_PARENT = attributes.Hierarchy.Parent
_STATES = attributes.Hierarchy.IntegrityStates


@dataclass
class _Met:
    """What the first runs that met damage found, and the operations they ran in."""

    findings: list[Finding] = field(default_factory=list)
    operations: list[int] = field(default_factory=list)

    def of(self, kind: Damage) -> list[Finding]:
        """The findings of `kind`, in the order met."""
        return [found for found in self.findings if found.kind is kind]


@pytest.fixture
def met(monkeypatch) -> _Met:
    """
    The findings each first run handed to the one path of damage, which it takes; a
    clean verdict holds none.
    """
    told = _Met()

    def record(self, lock, timestamp, found, repair):
        told.findings.extend(found.findings)
        told.operations.append(lock.operation_id)

    spy(monkeypatch, operation.GraphEditOperation, "_rerun", record)
    return told


def _scoped(monkeypatch) -> list[Repair | None]:
    """The repair each `_apply_scoped` ran with, in order, None for a strict run."""
    runs = []
    spy(
        monkeypatch,
        operation.GraphEditOperation,
        "_apply_scoped",
        lambda self, lock, timestamp, *, repair=None: runs.append(repair),
    )
    return runs


@dataclass
class _Run:
    """
    One `_apply_scoped` run: its repair, None for the strict run, the roots the lock
    held as it started, and what the test's read returned then.
    """

    repair: Repair | None
    locked: set[int]
    read: object


def _rounds(
    monkeypatch,
    forced: dict[int, Finding],
    read=lambda: None,
    made: dict[int, list[int]] | None = None,
) -> list[_Run]:
    """
    Each `_apply_scoped` run, in order. Round `n`'s run, for each `n` in `forced`, runs
    whole, writing nothing, then raises damage holding `forced[n]`, as a repaired run
    that meets stored damage no judging read does, `made[n]` its new IDs.
    """
    runs, scoped, made = [], operation.GraphEditOperation._apply_scoped, made or {}

    def forcing(self, lock, timestamp, *, repair=None):
        number = len(runs)
        runs.append(_Run(repair, {int(root) for root in lock.locked_root_ids}, read()))
        applied = scoped(self, lock, timestamp, repair=repair)
        if number in forced:
            raise DamagedHierarchy(
                "met by a repaired run", [forced[number]], made.get(number, ())
            )
        return applied

    monkeypatch.setattr(operation.GraphEditOperation, "_apply_scoped", forcing)
    return runs


def _two_rounds(gen_graph):
    """
    `_two_objects` with two damages. A split of `m` from `m1` meets the first: `u`'s
    level 2 node, on the frontier of the split's path, holds `q`'s as a partner at
    layer 2, though they join at layer 3, which the rebuild of the parent over `u`
    meets as a partner another parent keeps. No judging of the edit's tree reads the
    second: `w`'s level 2 node, of the other object, holds `s`'s as a partner, with no
    edge back. Returns the graph, its supervoxels and the finding a run meeting the
    second raises.
    """
    cg, sv = _two_objects(gen_graph)
    _named(cg, cg.get_parent(sv["u"]), 2, cg.get_parent(sv["q"]))
    holder, partner = int(cg.get_parent(sv["w"])), int(cg.get_parent(sv["s"]))
    _named(cg, holder, 2, partner)
    return cg, sv, Finding(Damage.PARTNER_ELSEWHERE, 2, [holder, partner])


def _marks(monkeypatch) -> list[state.States]:
    """The state of each mark an edit made on its roots, in order."""
    made = []
    spy(
        monkeypatch,
        operation,
        "mark",
        lambda cg, roots, held, time: made.append(held),
    )
    return made


@pytest.fixture
def unproved(monkeypatch) -> None:
    """
    Every proof undecided, so a repair run mends nothing.
    """
    undecided = lambda cg, asked, *_: np.zeros(len(asked), dtype=bool)
    monkeypatch.setattr(proof, "_none_joined", undecided)


def _listed(cg, listing_parent: int, node: int) -> None:
    """Damage the children of `listing_parent`, to list `node` after those it holds."""
    listed = np.append(cg.get_children(listing_parent), np.uint64(node))
    write_cell(cg, listing_parent, _CHILD, listed)


def _reads(monkeypatch, cg) -> StorageReads:
    """What storage is asked for from now on, under the phase None."""
    return StorageReads(monkeypatch, cg.client)


def _off_path(cg, t: int) -> int:
    """
    `t`'s level 2 node, which a split of `r` from `r1` reads nothing of: no climb the
    edit makes starts under it, since its parent's first supervoxel lies elsewhere.
    """
    node = cg.get_parent(t)
    assert cg.get_children(above(cg, t))[0] != node
    return int(node)


def stored_path(cg, seeds: Iterable[int], time_stamp) -> np.ndarray:
    """
    `seeds` and every ancestor their stored parent cells as of `time_stamp` climb to,
    sorted, each once: one climb, a layer at a time for all at once, that stops where a
    node holds no parent.
    """
    top = cg.meta.layer_count
    at = np.unique(np.asarray(list(seeds), dtype=basetypes.NODE_ID))
    found = [at]
    # A climb through strictly higher layers reaches the top within `top` steps.
    for _ in range(top):
        at = at[(at != 0) & (cg.get_chunk_layers(at) < top)]
        if at.size == 0:
            break
        parents = cg.get_parents(at, fail_to_zero=True, time_stamp=time_stamp)
        at = np.unique(np.asarray(parents, dtype=basetypes.NODE_ID))
        at = at[at != 0]
        found.append(at)
    return np.unique(np.concatenate(found))


def _path(cg, *supervoxels: int) -> np.ndarray:
    """
    The path of the level 2 nodes of `supervoxels`: those nodes and every ancestor
    their stored parents climb to. Given every supervoxel, a tree read along it is
    judged whole.
    """
    return stored_path(cg, [cg.get_parent(one) for one in supervoxels], None)


def _skipping(gen_graph):
    """
    One object over three level 2 chunks in a row along x, in a five layer graph:

        x=2      x=3         x=4
        a1 ───── a ┅┅┅┅┅┅┅┅ b━b1
                             ┗━b2

    `a1`-`a` crosses at layer 2 and `a`-`b` at layer 4. `b`'s level 2 node has no parent
    below layer 4, so the cross edges of the layer 3 node over `a` hold it at layer 4.
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=5,
        supervoxels={
            "a1": SV(x=2),
            "a": SV(x=3),
            "b": SV(x=4),
            "b1": SV(x=4, seg=1),
            "b2": SV(x=4, seg=2),
        },
        edges=[("a1", "a", 0.5), ("a", "b", 0.5), ("b", "b1", 0.5), ("b", "b2", 0.5)],
    )
    namer, held = above(cg, sv["a"]), cg.get_parent(sv["b"])
    layers = cg.get_chunk_layers(np.array([namer, above(cg, sv["b"])]))
    assert layers.tolist() == [3, 4] and partners(cg, namer, 4) == [held]
    return cg, sv


@pytest.mark.timeout(120)
def test_a_clean_split_and_a_clean_merge_have_no_finding(gen_graph, met):
    """
    A split, then a merge across a gap no edge of the graph spans, so that only the
    edge the merge stores joins the two objects: each edit passes the check.
    """
    cg, sv = _two_objects(gen_graph)
    _split(cg, sv["r"], sv["r1"])
    cg.add_edges("user", [sv["q"], sv["v"]], affinities=[0.3])
    assert met.findings == []
    assert cg.get_root(sv["r1"]) != cg.get_root(sv["r"]) == cg.get_root(sv["w"])


@pytest.mark.timeout(120)
def test_a_parent_cell_off_the_path_naming_another_node_fails_no_edit(gen_graph, met):
    """
    A node whose own parent pointer points to a node whose child list does not contain
    it, `PARENT_LINK`, deep off the split's path: the split meets nothing and lands,
    the damage left for an edit whose path meets it.
    """
    cg, sv = _two_objects(gen_graph)
    node = _off_path(cg, sv["t"])
    write_cell(cg, node, _PARENT, above(cg, sv["q"]))
    _split(cg, sv["r"], sv["r1"])
    assert met.findings == []
    assert cg.get_root(sv["r1"]) != cg.get_root(sv["r"])


@pytest.mark.timeout(120)
def test_a_node_listed_twice_is_a_finding_with_no_sanity_check(
    gen_graph, met, first_run_only
):
    """
    A node its parent lists twice: `LISTED_TWICE`, `q`'s level 2 node, deep, listed
    twice by the frontier layer 3 node over it. The merge runs no sanity check, so no
    walk of its new root is made but the check's, which fails it.
    """
    cg, sv = _two_objects(gen_graph)
    listing_parent, node = above(cg, sv["q"]), cg.get_parent(sv["q"])
    _listed(cg, listing_parent, node)
    with pytest.raises(RuntimeError, match="inconsistent: LISTED_TWICE"):
        cg.add_edges("user", [sv["s"], sv["v"]], affinities=[0.3])
    assert met.findings == [Finding(Damage.LISTED_TWICE, 2, [node])]
    assert cg.get_root(sv["s"]) != cg.get_root(sv["v"])


@pytest.mark.timeout(120)
@pytest.mark.parametrize("seed", ["q", "r"], ids=["frontier", "deep"])
def test_a_child_outside_its_parent_s_chunk_is_a_finding(gen_graph, seed):
    """
    A node listed by the layer 3 node over `q`, whose chunk does not hold its own:
    `PLACEMENT` when that node is on the path, so the stray is frontier; none when the
    stray is deep, seeded at `r`'s level 2 node.
    """
    cg, sv = _two_objects(gen_graph)
    stray = int(cg.get_parent(sv["v"]))
    _listed(cg, above(cg, sv["q"]), stray)
    tree = check.read_tree(cg, [cg.get_root(sv["r"])], _path(cg, sv[seed]))
    found = [one for one in _stored_rules(cg, tree) if one.kind is Damage.PLACEMENT]
    assert found == ([Finding(Damage.PLACEMENT, 2, [stray])] if seed == "q" else [])


@pytest.mark.timeout(120)
@pytest.mark.parametrize("seed", ["u", "r"], ids=["frontier", "deep"])
def test_a_partner_under_another_parent_is_a_finding(gen_graph, seed):
    """
    A node's cx edges holding, at layer 2, a node of its tree another layer 3 node
    holds: `PARTNER_APART`, said of the node and the cx partner, when the node is
    frontier; none when it is deep, the row below its frontier layer.
    """
    cg, sv = _two_objects(gen_graph)
    node, name = _off_path(cg, sv["t"]), int(cg.get_parent(sv["s"]))
    _named(cg, node, 2, name)
    tree = check.read_tree(cg, [cg.get_root(sv["r"])], _path(cg, sv[seed]))
    apart = [Finding(Damage.PARTNER_APART, 2, [node, name])]
    assert _stored_rules(cg, tree) == (apart if seed == "u" else [])


@pytest.mark.timeout(120)
def test_children_no_name_joins_are_a_finding(gen_graph, met, first_run_only):
    """
    A parent listing a node that no partner joins to its other children: `GROUP_APART`.
    """
    cg, sv = _two_objects(gen_graph)
    listing_parent = above(cg, sv["u"])
    _listed(cg, listing_parent, cg.get_parent(sv["w"]))
    with pytest.raises(RuntimeError, match="GROUP_APART"):
        _split(cg, sv["r"], sv["r1"])
    assert met.of(Damage.GROUP_APART) == [
        Finding(Damage.GROUP_APART, 3, [listing_parent])
    ]


@pytest.mark.timeout(120)
def test_a_live_partner_outside_the_tree_is_a_finding(
    gen_graph, met, unproved, first_run_only
):
    """
    A cx edge to a node of another object, which is not stale, at the frontier layer of
    a node deep off the split's path: `PARTNER_ELSEWHERE`.
    """
    cg, sv = _two_objects(gen_graph)
    node, name = _off_path(cg, sv["t"]), cg.get_parent(sv["v"])
    _named(cg, node, 3, name)
    with pytest.raises(RuntimeError, match="inconsistent: PARTNER_ELSEWHERE"):
        _split(cg, sv["r"], sv["r1"])
    assert met.findings == [Finding(Damage.PARTNER_ELSEWHERE, 3, [node, name])]


@pytest.mark.timeout(120)
def test_a_partner_with_no_row_is_a_finding(gen_graph, met, unproved, first_run_only):
    """
    A cx edge to an id no row holds, at the frontier layer of a node deep off the
    split's path: `PARTNER_ELSEWHERE`, raised as the damage it is and never as the
    error of asking whether a node with no row is stale.
    """
    cg, sv = _two_objects(gen_graph)
    node, name = _off_path(cg, sv["t"]), int(cg.get_parent(sv["v"])) + 1000
    assert cg.get_children(np.uint64(name)).size == 0
    _named(cg, node, 3, name)
    with pytest.raises(RuntimeError, match="inconsistent: PARTNER_ELSEWHERE"):
        _split(cg, sv["r"], sv["r1"])
    assert met.findings == [Finding(Damage.PARTNER_ELSEWHERE, 3, [node, name])]


def _unbacked_asked(monkeypatch) -> list[list[Finding]]:
    """What each call of `unbacked` from the rebuild's layer 2 pass found, in order."""
    asked, helper = [], edits.unbacked

    def spied(*args):
        found = helper(*args)
        asked.append(found)
        return found

    monkeypatch.setattr(edits, "unbacked", spied)
    return asked


@pytest.mark.timeout(120)
def test_a_new_level_2_cx_edge_no_supervoxel_edge_backs_fails_a_strict_run(
    gen_graph, met, monkeypatch
):
    """
    A merge gives its new level 2 node the cx edges of the node it replaces, one of them
    to a node no supervoxel edge of the node leads to. A run that cannot run again is
    strict: the layer 2 pass fails it on `NO_SUPERVOXEL_EDGE` holding the new node and
    that partner, nothing is written, and the roots read invalid.
    """
    cg, sv = _two_objects(gen_graph)
    old, name = int(cg.get_parent(sv["q"])), int(cg.get_parent(sv["m"]))
    roots = [int(cg.get_root(sv["q"])), int(cg.get_root(sv["v"]))]
    _named(cg, old, 3, name)
    monkeypatch.setattr(operation.MergeOperation, "_repeatable", lambda self: False)
    runs = _scoped(monkeypatch)
    with pytest.raises(RuntimeError, match="NO_SUPERVOXEL_EDGE"):
        cg.add_edges("user", [sv["q"], sv["v"]], affinities=[0.3])
    assert runs == [None]
    [found] = met.findings
    assert (found.kind, found.layer, found.nodes[1:]) == (
        Damage.NO_SUPERVOXEL_EDGE,
        3,
        (name,),
    )
    assert found.nodes[0] != old and cg.get_parent(sv["q"]) == old
    assert _flags(cg, roots) == {root: _STATES.INVALID.value for root in roots}


@pytest.mark.timeout(180)
def test_a_new_level_2_cx_edge_no_supervoxel_edge_backs_is_rebuilt_away(
    gen_graph, met, monkeypatch
):
    """
    The same merge, free to run again: the strict first run fails on the finding, and
    the retry rebuilds both trees from their supervoxel pairs and writes the merge, the
    new level 2 node over `q` with no cross edge to `name`, its former roots read
    repaired and its log row recording the rebuild.
    """
    cg, sv = _two_objects(gen_graph)
    old, name = int(cg.get_parent(sv["q"])), int(cg.get_parent(sv["m"]))
    roots = [int(cg.get_root(sv["q"])), int(cg.get_root(sv["v"]))]
    _named(cg, old, 3, name)
    runs = _scoped(monkeypatch)
    cg.add_edges("user", [sv["q"], sv["v"]], affinities=[0.3])
    assert [run is not None and run.retry for run in runs] == [False, True]
    assert [found.kind for found in met.findings] == [Damage.NO_SUPERVOXEL_EDGE]
    new = cg.get_parent(sv["q"])
    assert new != old and name not in partners(cg, new, 3)
    assert cg.get_root(sv["q"]) == cg.get_root(sv["v"])
    assert _flags(cg, roots) == {root: _STATES.REPAIRED.value for root in roots}
    log, _ = cg.client.read_log_entry(met.operations[0])
    told = log[attributes.OperationLogs.OperationException].split("\n")
    assert told[1].startswith("retry's repair repaired the damaged nodes, making roots")


@pytest.mark.timeout(120)
def test_a_merge_with_every_cx_edge_backed_is_unchanged(gen_graph, met, monkeypatch):
    """
    A merge whose new level 2 nodes hold only cx edges a supervoxel edge backs: the
    layer 2 pass finds nothing, the edit runs once, strict, and no root is marked.
    """
    cg, sv = _two_objects(gen_graph)
    runs, asked = _scoped(monkeypatch), _unbacked_asked(monkeypatch)
    marks = _marks(monkeypatch)
    cg.add_edges("user", [sv["q"], sv["v"]], affinities=[0.3])
    assert asked == [[]]
    assert runs == [None]
    assert met.findings == [] and met.operations == [] and marks == []


@pytest.mark.timeout(120)
def test_a_merge_states_its_own_edge_for_the_edit(gen_graph, met, monkeypatch):
    """
    A merge across a gap stores its edge only when the edit is written, so the edit
    states the pair for its readers, the gate among them; the merge has no finding.
    """
    cg, sv = _two_objects(gen_graph)
    stated, rule = [], check.no_supervoxel_edge

    def spied(graph, *args):
        stated.extend(sorted(pair) for pair in cache.added_pairs(graph).tolist())
        return rule(graph, *args)

    monkeypatch.setattr(check, "no_supervoxel_edge", spied)
    cg.add_edges("user", [sv["q"], sv["v"]], affinities=[0.3])
    assert met.findings == []
    assert stated == [sorted([int(sv["q"]), int(sv["v"])])]


@pytest.mark.timeout(180)
def test_an_edge_is_active_when_its_ends_share_the_node_above_its_layer(gen_graph):
    """
    `a`-`b` closes a loop through another layer 3 chunk: active until a split cuts it,
    then inactive though the loop keeps one root, its ends now under two layer 3 nodes;
    `a`-`e` and `e`-`f` stay active.
    """
    supervoxels = {
        "a": SV(),
        "e": SV(y=1),
        "f": SV(y=2),
        "g": SV(x=1, y=2),
        "h": SV(x=1, y=1),
        "b": SV(x=1),
    }
    loop = [("a", "e"), ("e", "f"), ("f", "g"), ("g", "h"), ("h", "b"), ("a", "b")]
    cg, sv = build_graph(gen_graph, 4, supervoxels, [(*pair, 0.5) for pair in loop])
    pairs = np.array(
        [[sv["a"], sv["b"]], [sv["a"], sv["e"]], [sv["e"], sv["f"]]], dtype=np.uint64
    )
    assert stale.active_pairs(cg, pairs, None).tolist() == [True, True, True]
    _split(cg, sv["a"], sv["b"])
    assert cg.get_root(sv["a"]) == cg.get_root(sv["b"])
    assert stale.active_pairs(cg, pairs, None).tolist() == [False, True, True]


@pytest.mark.timeout(120)
def test_a_partner_the_edit_made_is_read_as_the_edit_leaves_it(gen_graph, monkeypatch):
    """
    Inside a split, the edit's new layer 3 ID has no stored time, so the proof reads
    it as the edit leaves it: a level 2 node a supervoxel edge joins to it is not apart,
    and one no supervoxel edge joins to it is.
    """
    cg, sv = _over_a_gap(gen_graph)
    joined, apart = int(cg.get_parent(sv["a"])), int(cg.get_parent(sv["d"]))
    made, proved, rule = [], [], check.no_supervoxel_edge

    def spied(graph, tree, writes, evidence):
        new = cache.new_nodes(graph)
        made.extend(new[graph.get_chunk_layers(new) == 3].tolist())
        for node in (joined, apart):
            asked = [[node, partner] for partner in made]
            proved.extend(proof._unjoined(graph, asked, evidence.time_stamp).tolist())
        return rule(graph, tree, writes, evidence)

    monkeypatch.setattr(check, "no_supervoxel_edge", spied)
    _split(cg, sv["b"], sv["b1"])
    assert len(made) == 1 and proved == [False, True]


@pytest.mark.timeout(120)
def test_the_proof_reads_the_pairs_the_open_edit_adds(gen_graph, monkeypatch):
    """
    Inside a merge across a gap, the merge's own pair is the one supervoxel edge joining
    its two new level 2 nodes: the proof reads it and proves neither apart, and with no
    pair stated it proves the other apart.
    """
    cg, sv = _two_objects(gen_graph)
    proved, rule = [], check.no_supervoxel_edge

    def spied(graph, tree, writes, evidence):
        new = cache.new_nodes(graph)
        asked, at = [new[graph.get_chunk_layers(new) == 2]], evidence.time_stamp
        proved.extend(proof._unjoined(graph, asked, at).tolist())
        with monkeypatch.context() as unstated:
            unstated.setattr(proof, "added_pairs", lambda graph: types.empty_2d)
            proved.extend(proof._unjoined(graph, asked, at).tolist())
        return rule(graph, tree, writes, evidence)

    monkeypatch.setattr(check, "no_supervoxel_edge", spied)
    cg.add_edges("user", [sv["q"], sv["v"]], affinities=[0.3])
    assert proved == [False, True]


@pytest.mark.timeout(120)
def test_the_reader_joins_the_pairs_the_open_edit_adds(gen_graph, monkeypatch):
    """
    Inside a merge across a gap, the supervoxel pairs read for one of its two new level 2
    nodes hold the merge's own pair, that node's supervoxel first; with no pair stated
    they do not hold it.
    """
    cg, sv = _two_objects(gen_graph)
    read, bare, rule, over = {}, {}, check.no_supervoxel_edge, {}

    def spied(graph, *args):
        new = cache.new_nodes(graph)
        one = new[graph.get_chunk_layers(new) == 2][:1]
        read.update(proof._edge_pairs(graph, one, None))
        with monkeypatch.context() as unstated:
            unstated.setattr(proof, "added_pairs", lambda graph: types.empty_2d)
            bare.update(proof._edge_pairs(graph, one, None))
        # The gate judges the edit's placeholder IDs: each end's parent as it sees it.
        over.update({end: graph.get_parent(sv[end]) for end in ("q", "v")})
        return rule(graph, *args)

    monkeypatch.setattr(check, "no_supervoxel_edge", spied)
    cg.add_edges("user", [sv["q"], sv["v"]], affinities=[0.3])
    ((node, pairs),) = read.items()
    ends = [int(sv["q"]), int(sv["v"])]
    if over["v"] == node:
        ends.reverse()
    assert over["v" if ends[0] == sv["v"] else "q"] == node
    assert ends in pairs.tolist()
    assert ends not in bare[node].tolist() and ends[::-1] not in bare[node].tolist()


@pytest.mark.timeout(180)
def test_a_stale_name_left_by_design_is_no_finding(gen_graph, met):
    """
    An edit replaces a node that a cell it does not rewrite holds as a partner. That
    cell keeps the partner through this edit and the next one on the object, and neither
    finds anything.
    """
    cg, sv = _skipping(gen_graph)
    namer, replaced = above(cg, sv["a"]), cg.get_parent(sv["b"])
    _split(cg, sv["b"], sv["b1"])
    assert cg.get_parent(sv["b"]) != replaced and partners(cg, namer, 4) == [replaced]
    _split(cg, sv["b"], sv["b2"])
    assert partners(cg, namer, 4) == [replaced]
    assert met.findings == []
    roots = [int(cg.get_root(sv[name])) for name in ("a1", "b", "b1", "b2")]
    assert roots[0] == roots[1] and len(set(roots)) == 3


@pytest.mark.timeout(120)
def test_cx_edges_its_children_s_do_not_give_are_a_finding(gen_graph):
    """
    Each layer 3 node of a built tree holds its children's cx edges, lifted. Read without
    one child's, its parent holds two cx partners none gives: `CROSS_EDGES_NOT_LIFTED`.
    """
    cg, sv = _two_objects(gen_graph)
    tree = check.read_tree(cg, [cg.get_root(sv["q"])], _path(cg, *sv.values()))
    new = tree.nodes[tree.layers == 3]
    assert check.cx_edges_not_lifted(tree, new) == []
    kept = tree.cx_node != tree.find([cg.get_parent(sv["q"])])[0]
    cut = replace(
        tree,
        cx_node=tree.cx_node[kept],
        cx_layer=tree.cx_layer[kept],
        cx_partner=tree.cx_partner[kept],
        partner_at=tree.partner_at[kept],
    )
    holder = above(cg, sv["q"])
    partners = sorted(int(above(cg, sv[at])) for at in ("r", "u"))
    pairs = [holder, partners[0], holder, partners[1]]
    assert check.cx_edges_not_lifted(cut, new) == [
        Finding(Damage.CROSS_EDGES_NOT_LIFTED, 3, pairs)
    ]


@pytest.mark.timeout(120)
def test_a_new_node_under_no_root_and_a_root_over_none_are_findings(gen_graph):
    """
    `LINEAGE`: a new level 2 node the tree does not hold, and a root of the tree that
    no new level 2 node climbs to. With one such node under each root, neither.
    """
    cg, sv = _two_objects(gen_graph)
    wide, narrow = cg.get_root(sv["q"]), cg.get_root(sv["w"])
    new = np.array([cg.get_parent(sv["q"]), cg.get_parent(sv["v"])], dtype=np.uint64)
    every = _path(cg, *sv.values())
    both = check.read_tree(cg, [wide, narrow], every)
    assert check.lineage(cg, both, new) == []
    assert check.lineage(cg, both, new[:1]) == [Finding(Damage.LINEAGE, 4, [narrow])]
    one = check.read_tree(cg, [wide], every)
    assert check.lineage(cg, one, new) == [Finding(Damage.LINEAGE, 2, [new[1]])]


@pytest.mark.timeout(120)
def test_a_repaired_root_over_kept_children_passes_lineage(gen_graph):
    """
    A new root listing no new node, as a repair makes one over the children a replaced
    root kept: a repaired run's change starts at it, so `lineage` passes it, while a
    plain run's root over no new level 2 node is a finding.
    """
    cg, sv = _two_objects(gen_graph)
    wide, narrow = cg.get_root(sv["q"]), cg.get_root(sv["w"])
    both = check.read_tree(cg, [wide, narrow], _path(cg, *sv.values()))
    new = np.array([cg.get_parent(sv["q"]), narrow], dtype=np.uint64)
    assert check.lineage(cg, both, new) == [Finding(Damage.LINEAGE, 4, [narrow])]
    assert check.lineage(cg, both, new, repaired=True) == []


@pytest.mark.timeout(120)
@pytest.mark.parametrize("layer", [2, 3])
def test_the_gate_refuses_a_repair_that_detaches_a_node(gen_graph, layer):
    """
    A node a repair's judging read under a root it replaces, at level 2 or above, that the
    new trees do not hold, the edit does not replace, and no live tree the edit leaves
    alone holds: `DETACHED`, and the gate refuses the edit on it. A plain edit holds none.
    """
    cg, sv = _two_objects(gen_graph)
    wide, narrow = int(cg.get_root(sv["q"])), int(cg.get_root(sv["w"]))
    lost = int(cg.get_parent(sv["w"]) if layer == 2 else above(cg, sv["w"]))
    facts = edits.EditFacts(
        parent_ts=None,
        time_stamp=get_valid_timestamp(None),
        joins_roots=False,
        replaced=types.empty_1d,
        new_roots=np.array([wide], dtype=np.uint64),
        former_roots=np.array([narrow], dtype=np.uint64),
        removed=types.empty_2d,
        before_run={},
        repaired=True,
        held=np.array([[lost, narrow]], dtype=np.uint64),
    )
    tree = check.read_tree(cg, [wide], _path(cg, *sv.values()))
    detached = Finding(Damage.DETACHED, layer, [lost])
    assert check.detached(cg, tree, facts) == [detached]
    assert check.detached(cg, tree, replace(facts, held=None)) == []
    unreplaced = replace(facts, former_roots=np.array([wide], dtype=np.uint64))
    assert check.detached(cg, tree, unreplaced) == []
    replaced = replace(facts, replaced=np.array([lost], dtype=np.uint64))
    assert check.detached(cg, tree, replaced) == []
    # One held under a replaced root that a live tree the edit leaves alone holds.
    moved = replace(unreplaced, held=np.array([[lost, wide]], dtype=np.uint64))
    assert check.detached(cg, tree, moved) == []
    with cache.edit_scope(cg), pytest.raises(DamagedHierarchy) as refused:
        gate.check_edit(cg, facts, stale.Staleness(cg, None))
    assert detached in refused.value.findings


@pytest.mark.timeout(120)
@pytest.mark.parametrize("step", [1, 2], ids=["parent", "root"])
def test_detached_counts_no_parent_that_does_not_list_its_child(gen_graph, step):
    """
    A held level 2 node whose Parent cells climb to a live root the edit leaves alone is
    held while each parent lists the node below it, and `DETACHED` once the parent of the
    climb's `step` drops it from its Child cell, the level 2 node's parent or the root.
    """
    cg, sv = _two_objects(gen_graph)
    wide, narrow = int(cg.get_root(sv["q"])), int(cg.get_root(sv["w"]))
    lost = int(cg.get_parent(sv["w"]))
    facts = edits.EditFacts(
        parent_ts=None,
        time_stamp=get_valid_timestamp(None),
        joins_roots=False,
        replaced=types.empty_1d,
        new_roots=np.array([wide], dtype=np.uint64),
        former_roots=np.array([wide], dtype=np.uint64),
        removed=types.empty_2d,
        before_run={},
        repaired=True,
        held=np.array([[lost, wide]], dtype=np.uint64),
    )
    tree = check.read_tree(cg, [wide], _path(cg, *sv.values()))
    assert check.detached(cg, tree, facts) == []
    chain = [lost, int(cg.get_parent(lost))]
    chain.append(int(cg.get_parent(chain[-1])))
    assert chain[-1] == narrow
    below, parent = chain[step - 1], chain[step]
    kept = cg.get_children(parent)
    write_cell(cg, parent, _CHILD, kept[kept != below])
    assert int(cg.get_parent(below)) == parent and int(cg.get_root(lost)) == narrow
    assert check.detached(cg, tree, facts) == [Finding(Damage.DETACHED, 2, [lost])]


@pytest.mark.timeout(120)
def test_detached_keeps_a_held_node_under_a_skipped_node(gen_graph):
    """
    In a repair run, `k1`'s level 2 node, under the layer 3 node the walk shuts, is in no
    `tree.nodes`, yet its listed root is the new root: not `DETACHED`. `w`'s, whose
    listed root is a replaced root no new root holds, still is.
    """
    cg, sv, shut = _interior(gen_graph)
    root, other = int(cg.get_root(sv["a"])), int(cg.get_root(sv["w"]))
    under, alone = int(cg.get_parent(sv["k1"])), int(cg.get_parent(sv["w"]))
    tree = check.read_tree(cg, [root], _path(cg, sv["a"]))
    assert tree.find([under])[0] < 0 and int(cg.get_parent(under)) == shut
    facts = edits.EditFacts(
        parent_ts=None,
        time_stamp=get_valid_timestamp(None),
        joins_roots=False,
        replaced=types.empty_1d,
        new_roots=np.array([root], dtype=np.uint64),
        former_roots=np.array([root, other], dtype=np.uint64),
        removed=types.empty_2d,
        before_run={},
        repaired=True,
        held=np.array([[under, root], [alone, other]], dtype=np.uint64),
    )
    assert check.detached(cg, tree, facts) == [Finding(Damage.DETACHED, 2, [alone])]


@dataclass(frozen=True)
class _Request:
    """
    One keyed read of a client: the nodes it reads, the columns it asks for, and whether
    the client's read cache keeps the rows it lacks.
    """

    nodes: np.ndarray
    columns: list
    keep: bool

    def of_path(self) -> bool:
        """Whether it asks for the Parent column, as only a read of path and frontier
        nodes does."""
        return any(column is _PARENT for column in self.columns)

    def cx_layers(self, cg) -> list[int]:
        """The layers of the cx edge columns it asks for, ascending."""
        every = set(cg.meta.cross_edge_columns)
        return sorted(column.index for column in self.columns if column in every)


def _requests(monkeypatch, cg) -> list[_Request]:
    """Each read of nodes' newest cells `cg`'s client makes from now, in order."""
    reads, read_newest = [], cg.client.read_newest

    def counted(node_ids, columns, end_time=None, end_time_inclusive=False, keep=True):
        reads.append(_Request(np.asarray(node_ids), list(columns), keep))
        return read_newest(node_ids, columns, end_time, end_time_inclusive, keep)

    monkeypatch.setattr(cg.client, "read_newest", counted)
    return reads


def _assert_columns(cg, tree: check.Tree, reads: list[_Request]) -> None:
    """
    Each of `reads` of path and frontier nodes asks every cx column, the rows the read
    cache lacks kept; each other, of deep nodes, those from the lowest `needed` of its
    nodes up, with `keep=False`.
    """
    layers = list(cg.meta.cross_edge_layers)
    for read in reads:
        lowest = 0 if read.of_path() else tree.needed[tree.find(read.nodes)].min()
        assert read.cx_layers(cg) == [layer for layer in layers if layer >= lowest]
        assert read.keep is read.of_path()


@pytest.mark.timeout(120)
def test_the_tree_is_read_in_at_most_two_requests_a_level(gen_graph, monkeypatch):
    """
    Three levels under a root: the root, its children, and their level 2 children,
    whose own children are not read. Seeded at `r`'s level 2 node, a level's path and
    frontier nodes are one request and its deep nodes another, whether a level holds
    two nodes or six, or the levels of two trees at once: four for `r`'s tree, whose
    last level holds both, two for the other object's, all deep, and six for both. A
    request of path and frontier nodes asks every cx column; a deep one those from the
    lowest `needed` of its nodes up, none for a tree no seed reaches.
    """
    cg, sv = _two_objects(gen_graph)
    wide, narrow = cg.get_root(sv["q"]), cg.get_root(sv["w"])
    path = _path(cg, sv["r"])
    reads = _requests(monkeypatch, cg)
    sizes = []
    for roots, count in (([wide], 4), ([narrow], 2), ([wide, narrow], 6)):
        del reads[:]
        tree = check.read_tree(cg, roots, path)
        sizes.append(tree.nodes.size)
        assert len(reads) == count <= 2 * 3
        _assert_columns(cg, tree, reads)
    assert sizes == [1 + 3 + 6, 1 + 1 + 2, 14]


@pytest.mark.timeout(120)
def test_a_deep_request_asks_the_cx_columns_from_the_level_s_lowest_needed(
    gen_graph, monkeypatch
):
    """
    Seeded at `b`'s level 2 node in a five layer graph, the layer 3 node over `a` is
    deep under the frontier layer 4 node over it, so it keeps its cx edges from layer
    3, and the level 2 nodes under it theirs from layer 4: the deep requests ask the cx
    columns at layers 3 and 4, then at 4 alone, while every other asks them all.
    """
    cg, sv = _skipping(gen_graph)
    namer = above(cg, sv["a"])
    assert cg.get_chunk_layer(cg.get_parent(namer)) == 4
    root, path = cg.get_root(sv["a"]), _path(cg, sv["b"])
    reads = _requests(monkeypatch, cg)
    tree = check.read_tree(cg, [root], path)
    _assert_columns(cg, tree, reads)
    deep = [read.cx_layers(cg) for read in reads if not read.of_path()]
    assert deep == [[3, 4], [4]]
    at = tree.find([namer, cg.get_parent(sv["a"])])
    assert tree.kind[at].tolist() == [check.DEEP, check.DEEP]
    assert tree.needed[at].tolist() == [3, 4]


def _stored_rules(cg, tree: check.Tree) -> list[Finding]:
    """What the rules any tree answers to find in `tree`, as a stored tree is judged."""
    return check._stored_rules(cg, tree, stale.Staleness(cg, None))


@pytest.mark.timeout(120)
@pytest.mark.parametrize("layer", [3, 2], ids=["frontier layer", "below it"])
def test_a_deep_node_s_cx_edges_are_judged_from_its_frontier_layer(gen_graph, layer):
    """
    Seeded at `r`'s level 2 node, `t`'s is deep under the frontier layer 3 node over
    it, its frontier layer. Its cx edges holding `v`'s level 2 node, of the other
    object, at that layer are `PARTNER_ELSEWHERE`; one layer below, the row climbs
    only through nodes off the path, and no rule finds it.
    """
    cg, sv = _two_objects(gen_graph)
    node, name = int(cg.get_parent(sv["t"])), int(cg.get_parent(sv["v"]))
    _named(cg, node, layer, name)
    tree = check.read_tree(cg, [cg.get_root(sv["r"])], _path(cg, sv["r"]))
    at = tree.find([node])[0]
    assert (tree.kind[at], tree.spread_from[at]) == (check.DEEP, 3)
    spread = [Finding(Damage.PARTNER_ELSEWHERE, 3, [node, name])]
    assert _stored_rules(cg, tree) == (spread if layer == 3 else [])


@pytest.mark.timeout(120)
@pytest.mark.parametrize("frontier", [False, True], ids=["deep", "frontier"])
def test_a_split_group_is_judged_only_under_a_path_or_frontier_parent(
    gen_graph, frontier
):
    """
    The layer 3 node over `a1` and `a` with its two level 2 children's cx edges at
    layer 2 emptied, so nothing joins them. Seeded at `b`'s level 2 node it is deep,
    under the frontier layer 4 node over it, and passes; seeded at that layer 4 node it
    is frontier, its children's rows at layer 2 kept, and `GROUP_APART`.
    """
    cg, sv = _skipping(gen_graph)
    namer = int(above(cg, sv["a"]))
    for child in (cg.get_parent(sv["a1"]), cg.get_parent(sv["a"])):
        write_cell(cg, child, _CX[2], edges())
    seed = cg.get_parent(namer) if frontier else cg.get_parent(sv["b"])
    path = stored_path(cg, [seed], None)
    tree = check.read_tree(cg, [cg.get_root(sv["a"])], path)
    at = tree.find([namer])[0]
    assert tree.kind[at] == (check.FRONTIER if frontier else check.DEEP)
    split = [Finding(Damage.GROUP_APART, 3, [namer])]
    assert _stored_rules(cg, tree) == (split if frontier else [])


@pytest.mark.timeout(120)
@pytest.mark.parametrize("seed", ["r", "u"], ids=["deep", "frontier"])
def test_a_deep_node_s_parent_cell_is_judged_nowhere(gen_graph, seed):
    """
    `t`'s level 2 node with a parent cell naming the layer 3 node over `q`. Seeded at
    `r`'s level 2 node it is deep, and no rule finds it; seeded at `u`'s it is
    frontier, `PARENT_LINK`.
    """
    cg, sv = _two_objects(gen_graph)
    node = int(cg.get_parent(sv["t"]))
    write_cell(cg, node, _PARENT, above(cg, sv["q"]))
    tree = check.read_tree(cg, [cg.get_root(sv["r"])], _path(cg, sv[seed]))
    linked = [Finding(Damage.PARENT_LINK, 2, [node])]
    assert _stored_rules(cg, tree) == ([] if seed == "r" else linked)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("lister", ["r", "u", "w"], ids=["path", "frontier", "deep"])
def test_a_node_a_deep_parent_lists_first_is_listed_twice_when_the_path_lists_it(
    gen_graph, lister
):
    """
    Both objects' trees read along the path of `r`'s level 2 node: the other object's
    root, off the path and so deep, lists `v`'s level 2 node beside the layer 3 node
    over it, so `v`'s is first listed by a deep parent and stays deep. Listed again by
    the layer 3 node over `r`, a path node, or over `u`, a frontier node, it is
    `LISTED_TWICE`; listed again only by its own layer 3 node, deep, it is not.
    """
    cg, sv = _two_objects(gen_graph)
    wide, narrow = cg.get_root(sv["r"]), cg.get_root(sv["w"])
    node = int(cg.get_parent(sv["v"]))
    _listed(cg, narrow, node)
    if lister != "w":
        _listed(cg, above(cg, sv[lister]), node)
    tree = check.read_tree(cg, [wide, narrow], _path(cg, sv["r"]))
    assert tree.kind[tree.find([node])[0]] == check.DEEP
    listed = [] if lister == "w" else [Finding(Damage.LISTED_TWICE, 2, [node])]
    assert _stored_rules(cg, tree) == listed


@pytest.mark.timeout(120)
def test_a_deep_child_s_row_below_its_frontier_layer_joins_its_group_alone(gen_graph):
    """
    Seeded at `r`'s level 2 node, `t`'s is deep, a direct child of the frontier layer 3
    node over it, with a layer 2 cx edge to `s`'s, under another parent. That row is
    below `t`'s frontier layer, so no partner rule finds it; it is kept for
    `groups_apart` alone: with every layer 2 row of that node's children left out, its
    group splits.
    """
    cg, sv = _two_objects(gen_graph)
    node, name = int(cg.get_parent(sv["t"])), int(cg.get_parent(sv["s"]))
    _named(cg, node, 2, name)
    tree = check.read_tree(cg, [cg.get_root(sv["r"])], _path(cg, sv["r"]))
    over = int(above(cg, sv["t"]))
    at, parent = tree.find([node, over])
    assert (tree.spread_from[at], tree.needed[at]) == (3, 2)
    assert _stored_rules(cg, tree) == []
    held = (tree.cx_node == at) & (tree.cx_layer == 2)
    joined = [int(cg.get_parent(sv[one])) for one in ("u", "m", "s")]
    assert sorted(tree.cx_partner[held].tolist()) == sorted(joined)
    under = np.isin(tree.cx_node, tree.children_of(parent)) & (tree.cx_layer == 2)
    rows = ("cx_node", "cx_layer", "cx_partner", "partner_at", "cx_written")
    cut = replace(tree, **{one: getattr(tree, one)[~under] for one in rows})
    assert check.groups_apart(cut) == [Finding(Damage.GROUP_APART, 3, [over])]


@pytest.mark.timeout(120)
def test_a_deep_row_below_its_needed_reaches_no_rule_stored_or_stated(gen_graph):
    """
    Seeded at `b`'s level 2 node in a five layer graph, the level 2 nodes under the
    deep layer 3 node over `a` keep their cx edges from layer 4. `a1`'s stored row at
    layer 2 and its row at layer 3 an open edit states, named to `read_tree` as no cell
    the edit wrote, are both left out; read along the path of every node, the tree
    holds both.
    """
    cg, sv = _skipping(gen_graph)
    node, other = int(cg.get_parent(sv["a1"])), int(cg.get_parent(sv["a"]))
    root = cg.get_root(sv["a"])
    seeded, whole = _path(cg, sv["b"]), _path(cg, *sv.values())
    cells = cg.get_cross_chunk_edges([node])[node]
    assert sorted(cells) == [2]
    with cache.edit_scope(cg):
        stated = {**cells, 3: edges([node, other])}
        now = get_valid_timestamp(None)
        cache.set_cross_edges(cg, node, stated, time_stamp=now, layers={3})
        for path, layers in ((seeded, []), (whole, [2, 3])):
            tree = check.read_tree(cg, [root], path)
            at = tree.find([node])[0]
            assert sorted(tree.cx_layer[tree.cx_node == at].tolist()) == layers


@pytest.mark.timeout(120)
def test_a_one_sided_cell_the_edit_writes_deep_below_its_needed_is_judged(gen_graph):
    """
    Seeded at `b`'s level 2 node in a five layer graph, `a1`'s level 2 node is deep,
    its cx edges kept from layer 4. A cell the open edit writes at layer 3, holding
    `b`'s level 2 node with no edge back and no supervoxel edge to it, is kept whatever
    the node's class: `partners_apart` finds the two apart and `no_supervoxel_edge`
    finds the cell unbacked. Named as no cell the edit wrote, it reaches no rule.
    """
    cg, sv = _skipping(gen_graph)
    node, name = int(cg.get_parent(sv["a1"])), int(cg.get_parent(sv["b"]))
    root, path = cg.get_root(sv["a"]), _path(cg, sv["b"])
    cells = cg.get_cross_chunk_edges([node])[node]
    found = [
        Finding(Damage.PARTNER_APART, 3, [node, name]),
        Finding(Damage.NO_SUPERVOXEL_EDGE, 3, [node, name]),
    ]
    with cache.edit_scope(cg):
        now = get_valid_timestamp(None)
        stated = {**cells, 3: edges([node, name])}
        cache.set_cross_edges(cg, node, stated, time_stamp=now, layers={3})
        writes = check.write_set(cg, {})
        assert [node, 3] in writes.cx_cells.tolist()
        for named, expected in ((writes, found), (None, [])):
            tree = check.read_tree(cg, [root], path, None, named)
            assert tree.kind[tree.find([node])[0]] == check.DEEP
            unbacked = check.no_supervoxel_edge(cg, tree, writes, _counted(cg))
            assert [*check.partners_apart(tree), *unbacked] == expected


@pytest.mark.timeout(180)
def test_deep_damage_one_edit_passes_refuses_a_later_edit_whose_path_meets_it(
    gen_graph, met, unproved, first_run_only
):
    """
    `t`'s level 2 node holds `v`'s, of the other object, at layer 2. A split of `r`
    from `r1` leaves it deep under the frontier layer 3 node over it, the row below
    its frontier layer, so the split lands; a split of `m` from `m1` makes a new parent
    over it, its path's frontier, and refuses on the damage.
    """
    cg, sv = _two_objects(gen_graph)
    node, name = int(cg.get_parent(sv["t"])), int(cg.get_parent(sv["v"]))
    _named(cg, node, 2, name)
    _split(cg, sv["r"], sv["r1"])
    assert met.findings == []
    assert cg.get_root(sv["r1"]) != cg.get_root(sv["r"])
    with pytest.raises(RuntimeError):
        _split(cg, sv["m"], sv["m1"])
    assert met.findings == [Finding(Damage.KEPT_PARTNER, 2, [name])]
    assert cg.get_root(sv["m"]) == cg.get_root(sv["m1"])


def _interior(gen_graph):
    """
    One object over seven level 2 chunks in a row along x at y and z 2, in a six layer
    graph, and `w` alone, another object, at x 7 and y and z 5:

        x=5    x=6    x=7       x=8    x=9    x=10   x=11
        a2 ─── a1 ━━━ a ┅┅┅┅┅┅┅ b ━━━━ c ──── k1 ━━━ k2

    `a`-`b` crosses at layer 5, on the face of two layer 5 chunks. Seeded at `a`'s level
    2 node, the layer 5 node over `b` is frontier, its chunk spanning x 8 to 15 and y
    and z 0 to 7: the layer 3 node over `k1` and `k2`, spanning x 10 to 11 and y and z
    2 to 3, lies a chunk or more inside every face, as does `c`'s level 2 node, so the
    walk shuts both and enters no node under the layer 3 one, which is returned.
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=6,
        supervoxels={
            "a2": SV(x=5, y=2, z=2),
            "a1": SV(x=6, y=2, z=2),
            "a": SV(x=7, y=2, z=2),
            "b": SV(x=8, y=2, z=2),
            "c": SV(x=9, y=2, z=2),
            "k1": SV(x=10, y=2, z=2),
            "k2": SV(x=11, y=2, z=2),
            "w": SV(x=7, y=5, z=5),
        },
        edges=[
            ("a2", "a1", 0.5),
            ("a1", "a", 0.5),
            ("a", "b", 0.5),
            ("b", "c", 0.5),
            ("c", "k1", 0.5),
            ("k1", "k2", 0.5),
        ],
    )
    shut = int(above(cg, sv["k1"]))
    assert cg.get_chunk_layer(shut) == 3 == cg.get_chunk_layer(above(cg, sv["a"]))
    assert cg.get_chunk_layer(cg.get_root(sv["a"])) == 6
    return cg, sv, shut


@pytest.mark.timeout(120)
def test_a_far_fake_edge_its_frontier_row_holds_is_followed_and_judged(
    gen_graph, monkeypatch
):
    """
    `k2`'s level 2 node, under the shut layer 3 node, and the frontier node over `b`
    each given `w`'s, of the other object, as a partner at layer 5, as a stored fake
    edge from `k2` to `w` leaves both, the frontier's lifted: the walk never reads
    `k2`'s row, yet follows the frontier row's to `w`, `PARTNER_ELSEWHERE`, which the
    walk along the path of every node finds on both rows.
    """
    cg, sv, shut = _interior(gen_graph)
    node, name = int(cg.get_parent(sv["k2"])), int(cg.get_parent(sv["w"]))
    frontier = cg.get_parent(sv["b"])
    while cg.get_chunk_layer(frontier) < 5:
        frontier = cg.get_parent(frontier)
    frontier = int(frontier)
    assert cg.get_chunk_layer(frontier) == 5
    _named(cg, node, 5, name)
    _named(cg, frontier, 5, name)
    root = cg.get_root(sv["a"])
    reads = _requests(monkeypatch, cg)
    tree = check.read_tree(cg, [root], _path(cg, sv["a"]))
    assert not any(node in read.nodes for read in reads if read.cx_layers(cg))
    lifted = [Finding(Damage.PARTNER_ELSEWHERE, 5, [frontier, name])]
    assert _stored_rules(cg, tree) == lifted
    whole = check.read_tree(cg, [root], _path(cg, *sv.values()))
    rows = np.unique(edges([frontier, name], [node, name]), axis=0).ravel().tolist()
    assert _stored_rules(cg, whole) == [Finding(Damage.PARTNER_ELSEWHERE, 5, rows)]


def _deeper_interior(gen_graph):
    """
    One object in a seven layer graph: `a` at x 15, and a row of supervoxels at x 16 to
    31, each joined to the next, all at y and z 5:

        x=15    x=16 ... x=19   x=20 x=21 x=22 x=23   x=24 ... x=31
        a ┅┅┅┅┅ x16 ─── x19 ─── x20 ─ x21 ━ x22 ─ x23 ─── x24 ─── x31

    `a`-`x16` crosses at layer 6, so seeded at `a`'s level 2 node the layer 6 node over
    the row is frontier, its chunk spanning x 16 to 31 and y and z 0 to 15. The layer 4
    node over `x20` to `x23` and the layer 3 node over `x20` and `x21` lie a chunk or
    more inside every face of it, so a node under both is two levels under a shut one.
    """
    row = {f"x{x}": SV(x=x, y=5, z=5) for x in range(16, 32)}
    links = [(f"x{x}", f"x{x + 1}", 0.5) for x in range(16, 31)]
    cg, sv = build_graph(
        gen_graph,
        n_layers=7,
        supervoxels={"a": SV(x=15, y=5, z=5), **row},
        edges=[("a", "x16", 0.5), *links],
    )
    assert cg.get_chunk_layer(cg.get_root(sv["a"])) == 7
    return cg, sv


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "layer, x, y, z, read",
    [
        (2, 20, 5, 5, False),
        (2, 16, 5, 5, True),
        (2, 31, 5, 5, True),
        (2, 20, 0, 5, True),
        (2, 20, 15, 5, True),
        (2, 20, 5, 0, True),
        (2, 20, 5, 15, True),
        (3, 10, 2, 2, False),
        (3, 15, 2, 2, True),
        (3, 10, 7, 2, True),
    ],
    ids=[
        "inside",
        "low x face",
        "high x face",
        "low y face",
        "high y face",
        "low z face",
        "high z face",
        "layer 3 inside",
        "layer 3 at high x",
        "layer 3 at high y",
    ],
)
def test_the_shell_holds_each_node_near_any_face_of_its_frontier_chunk(
    gen_graph, layer, x, y, z, read
):
    """
    Under a frontier node of layer 6, whose chunk spans level 2 chunks 16 to 31 on x and
    0 to 15 on y and z: a node is in the shell when its level 2 span touches a face, low
    or high, on any one axis, and shut only when it is a chunk or more inside every one.
    """
    cg = gen_graph(n_layers=7)
    node = cg.get_node_id(np.uint64(1), layer=layer, x=x, y=y, z=z)
    nodes = np.array([node], dtype=basetypes.NODE_ID)
    assert check._in_shell(cg, nodes, np.array([6])).tolist() == [read]


@pytest.mark.timeout(120)
def test_a_partner_two_levels_under_a_skipped_node_is_found_by_two_fills(
    gen_graph, monkeypatch
):
    """
    `a`'s level 2 node, on the path, given `x20`'s as a partner at layer 6 beside those
    it holds: `x20`'s lies under the shut layer 3 node over `x20` and `x21`, itself
    under the shut layer 4 node, so the fill opens the layer 4 node, then the layer 3
    one, each by its Child cell alone. The partner then climbs as in the tree read
    along the path of every node, and no rule finds it, as none does there.
    """
    cg, sv = _deeper_interior(gen_graph)
    node, name = int(cg.get_parent(sv["a"])), int(cg.get_parent(sv["x20"]))
    three = int(cg.get_parent(name))
    four = int(cg.get_parent(three))
    assert (cg.get_chunk_layer(three), cg.get_chunk_layer(four)) == (3, 4)
    _named(cg, node, 6, name)
    root = cg.get_root(sv["a"])
    reads = _requests(monkeypatch, cg)
    tree = check.read_tree(cg, [root], _path(cg, sv["a"]))
    opened = [read for read in reads if four in read.nodes or three in read.nodes]
    assert [read.cx_layers(cg) for read in opened] == [[], []]
    assert four in opened[0].nodes and three in opened[1].nodes
    whole = check.read_tree(cg, [root], _path(cg, *sv.values()))
    climbs = []
    for one in (tree, whole):
        at = one.find([name])
        assert at[0] >= 0
        climbs.append([int(one.nodes[one.climb(at, top)[0]]) for top in range(3, 8)])
    assert climbs[0] == climbs[1]
    assert _stored_rules(cg, tree) == [] == _stored_rules(cg, whole)


@pytest.mark.timeout(120)
def test_a_near_tree_is_the_whole_one_s_path_and_frontier(gen_graph, monkeypatch):
    """
    Read with `near`, the tree holds what the whole read holds of each path and frontier
    node, its row and what it lists, and storage is asked for no other node.
    """
    cg, sv, _ = _interior(gen_graph)
    root, path = cg.get_root(sv["a"]), _path(cg, sv["a"])
    whole = check.read_tree(cg, [root], path)
    reads = _reads(monkeypatch, cg)
    near = check.read_tree(cg, [root], path, near=True)
    judged = near.nodes[near.judged()]
    assert reads.asked[None] == set(judged.tolist())
    assert judged.tolist() == whole.nodes[whole.judged()].tolist()
    for tree in (near, whole):
        at = tree.find(judged)
        assert tree.own[at].tolist() == near.own[near.find(judged)].tolist()
        assert tree.kind[at].tolist() == near.kind[near.find(judged)].tolist()

    def held(tree):
        listed = {tuple(tree.nodes[row].tolist()) for row in tree.lists}
        rows = zip(tree.nodes[tree.cx_node], tree.cx_layer, tree.cx_partner)
        cells = {(int(node), int(layer), int(name)) for node, layer, name in rows}
        kept = set(judged.tolist())
        return (
            {one for one in listed if one[0] in kept},
            {one for one in cells if one[0] in kept},
        )

    assert held(near) == held(whole)
    assert any(near.kind == check.DEEP), "the frontier lists what the walk never reads"


@pytest.mark.timeout(120)
def test_a_kept_tree_is_read_again_from_what_was_kept(gen_graph, monkeypatch):
    """With `kept` a second read of the tree asks storage nothing, and gives the same."""
    cg, sv, _ = _interior(gen_graph)
    root, path = cg.get_root(sv["a"]), _path(cg, sv["a"])
    reads = _reads(monkeypatch, cg)
    with cache.request_scope(cg):
        first = check.read_tree(cg, [root], path, kept=True)
        reads.phase = "again"
        again = check.read_tree(cg, [root], path, kept=True)
    assert reads.asked[None] and not reads.asked["again"]
    for one in fields(check.Tree):
        assert np.array_equal(getattr(first, one.name), getattr(again, one.name)), one


@pytest.mark.timeout(120)
def test_a_stale_partner_is_asked_of_once_and_answered_as_anew(gen_graph, monkeypatch):
    """
    `w`'s level 2 node, of the other object, still holds the node a split of `u` replaced:
    a second judging of its tree asks storage and the edges nothing, and holds what one
    made anew would.
    """
    cg, sv = _two_objects(gen_graph)
    holder, gone = int(cg.get_parent(sv["w"])), int(cg.get_parent(sv["u"]))
    _split(cg, sv["u"], sv["u1"])
    _named(cg, holder, 2, gone)
    tree = check.read_tree(cg, [cg.get_root(sv["w"])], None)
    reads, files = _reads(monkeypatch, cg), []
    spy(monkeypatch, cg, "chunk_edge_parts", lambda *args, **_: files.append(args))
    asked = check.Asked(cg, None)
    asked.named_now(tree)
    assert reads.asked[None] and files
    found, reads.phase = list(asked.unresolved), "again"
    before = len(files)
    asked.named_now(tree)
    assert not reads.asked["again"] and len(files) == before
    anew = check.Asked(cg, None)
    anew.named_now(tree)
    assert found == asked.unresolved == anew.unresolved
    assert [set(one.nodes) for one in found] == [{holder, gone}]


@pytest.mark.timeout(120)
def test_a_partner_met_off_the_path_is_told_once_a_path_reaches_it(gen_graph):
    """
    `s`'s level 2 node holds one a split replaced, with no supervoxel pair of its under
    it. Along `t`'s path that row is a frontier node's child's, below that node, and is
    asked for what stands in the partner's place alone; along `s`'s own it is told.
    """
    cg, sv = _two_objects(gen_graph)
    node, gone = _false_name(cg, sv["s"], sv["u"], sv["u1"])
    asked, roots = check.Asked(cg, None), [cg.get_root(sv["s"])]
    for seed, told in (("t", []), ("s", [{node, gone}])):
        asked.named_now(check.read_tree(cg, roots, _path(cg, sv[seed])))
        assert [set(one.nodes) for one in asked.unresolved] == told


@pytest.mark.timeout(120)
def test_a_partner_below_a_skipped_node_is_found_by_the_fill(gen_graph, monkeypatch):
    """
    `a`'s level 2 node, on the path, given `k1`'s as a partner at layer 5 beside those
    it holds: `k1`'s lies under the shut layer 3 node, which the fill opens, reading its
    Child cell alone. The row's partner is then a node of the tree, climbing to each
    layer as in the tree read along the path of every node, and no rule finds it, as
    none does there.
    """
    cg, sv, shut = _interior(gen_graph)
    node, name = int(cg.get_parent(sv["a"])), int(cg.get_parent(sv["k1"]))
    _named(cg, node, 5, name)
    root = cg.get_root(sv["a"])
    reads = _requests(monkeypatch, cg)
    tree = check.read_tree(cg, [root], _path(cg, sv["a"]))
    opened = [read for read in reads if shut in read.nodes]
    assert len(opened) == 1 and opened[0].cx_layers(cg) == []
    assert not opened[0].of_path() and not opened[0].keep
    row = (tree.cx_node == tree.find([node])[0]) & (tree.cx_partner == name)
    assert tree.partner_at[row].tolist() == tree.find([name]).tolist()
    whole = check.read_tree(cg, [root], _path(cg, *sv.values()))
    climbs = []
    for one in (tree, whole):
        at = one.find([name])
        assert at[0] >= 0 and int(one.nodes[one.up[at[0]]]) == shut
        climbs.append([int(one.nodes[one.climb(at, top)[0]]) for top in range(3, 7)])
    assert climbs[0] == climbs[1]
    assert _stored_rules(cg, tree) == [] == _stored_rules(cg, whole)


@pytest.mark.timeout(120)
def test_a_repeat_between_two_read_listers_refuses_with_the_child_skipped(
    gen_graph, monkeypatch
):
    """
    Seeded at `a`'s level 2 node, the layer 3 node over `k1` and `k2` is shut: the
    walk enters it under its read lister, the layer 4 node under the frontier node over
    `b`, a pass before the path node over `a`, read too, lists it again. Judged along
    the path it is `LISTED_TWICE`, none of its cells read, as it is read whole along the
    path of every node.
    """
    cg, sv, shut = _interior(gen_graph)
    _listed(cg, above(cg, sv["a"]), shut)
    root = cg.get_root(sv["a"])
    reads = _requests(monkeypatch, cg)
    tree = check.read_tree(cg, [root], _path(cg, sv["a"]))
    assert tree.kind[tree.find([shut])[0]] == check.DEEP
    assert not any(shut in read.nodes for read in reads)
    found = [Finding(Damage.LISTED_TWICE, 3, [shut])]
    assert _stored_rules(cg, tree) == found
    whole = check.read_tree(cg, [root], _path(cg, *sv.values()))
    assert _stored_rules(cg, whole) == found


def _assert_read_as_the_readers(cg, tree: check.Tree, time_stamp) -> None:
    """
    Each node of `tree` holds the parent and cx partners `get_parents` and
    `get_cross_chunk_edges` give at `time_stamp`, and lists what `get_children` gives.
    """
    parents = cg.get_parents(tree.nodes, time_stamp=time_stamp, fail_to_zero=True)
    assert tree.own.tolist() == parents.tolist()
    cx_edges = cg.get_cross_chunk_edges(tree.nodes, time_stamp=time_stamp)
    for at, node in enumerate(tree.nodes):
        given = {
            int(layer): sorted(set(edges[:, 1].tolist()))
            for layer, edges in cx_edges[node].items()
            if len(edges)
        }
        mine = tree.cx_node == at
        held = {
            int(layer): tree.cx_partner[mine & (tree.cx_layer == layer)].tolist()
            for layer in np.unique(tree.cx_layer[mine])
        }
        assert {layer: sorted(partners) for layer, partners in held.items()} == given
        if tree.layers[at] > 2:
            listed = sorted(tree.nodes[tree.up == at].tolist())
            assert listed == sorted(cg.get_children(node).tolist())


@pytest.mark.timeout(120)
def test_the_tree_read_lays_the_open_edit_over_storage_as_the_readers_do(gen_graph):
    """
    After a split, the level 2 node of `s` holds two parent cells. Inside an open edit
    that creates a root over its new parent and states nothing else of the root, the
    tree under the former root before the split and the tree under the created root
    after it hold what the graph's readers give at those times.
    """
    cg, sv = _two_objects(gen_graph)
    before, former = get_valid_timestamp(None), int(cg.get_root(sv["s"]))
    level2 = cg.get_parent(sv["s"])
    every = _path(cg, *sv.values())
    _split(cg, sv["r"], sv["r1"])
    after = get_valid_timestamp(None)
    assert len(cg.get_parents([level2], current=False)[0]) == 2
    held = np.array([above(cg, sv["s"])], dtype=np.uint64)
    top = cg.get_chunk_id(layer=4, x=0, y=0, z=0)
    root = cg.id_client.create_node_ids(top, size=1)[0]
    every = np.union1d(every, np.append(_path(cg, *sv.values()), root))
    with cache.edit_scope(cg):
        cache.set_children(cg, root, held, time_stamp=after)
        for roots, time_stamp in (([former], before), ([root], after)):
            tree = check.read_tree(cg, roots, every, time_stamp)
            assert level2 in tree.nodes
            _assert_read_as_the_readers(cg, tree, time_stamp)


def _per_cell(cells) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A level's cx rows as `read_tree` laid them out before `level_cx`: a cell at a time,
    each cell's partners by `numpy.unique`."""
    return cx_columns([(node, at, np.unique(edges[:, 1])) for node, at, edges in cells])


def _cells(rng, doubled: bool) -> list[tuple[int, int, np.ndarray]]:
    """
    Cx edge cells of nodes in no order, up to three layers a node and up to five
    partners a cell, rows shuffled, some cells empty; with `doubled`, each cell that
    holds a row holds one or two of its rows twice.
    """
    cells = []
    nodes = rng.choice(2**40, size=60, replace=False).astype(np.uint64) + np.uint64(
        2**58
    )
    for node in nodes:
        for layer in rng.choice(
            np.arange(2, 9), size=rng.integers(0, 4), replace=False
        ):
            held = rng.choice(2**40, size=rng.integers(0, 6), replace=False)
            held = held.astype(np.uint64) + np.uint64(2**57)
            rows = np.column_stack([np.full(held.size, node, dtype=np.uint64), held])
            if doubled and held.size:
                again = rng.integers(0, held.size, size=rng.integers(1, 3))
                rows = np.concatenate([rows, rows[again]])
            cells.append((node, int(layer), rows[rng.permutation(len(rows))]))
    return cells


def _level_cx(cells) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`level_cx` of `cells`, each a node's own place in its level."""
    nodes = np.array([node for node, _, _ in cells], dtype=np.uint64)
    placed = [(at, layer, held) for at, (_, layer, held) in enumerate(cells)]
    return check.level_cx(nodes, NewestCells.laid(placed))


@pytest.mark.parametrize("doubled", [False, True], ids=["once", "twice"])
def test_a_level_s_cx_rows_are_those_a_unique_a_cell_gave(doubled):
    """
    A level's cx cells laid out at once by `level_cx` give the rows, in the order and of
    the dtypes, that a `numpy.unique` of each cell's partners gave, whether each row is
    stored once or some twice: a row stored twice is read once.
    """
    rng = np.random.default_rng(179)
    for _ in range(20):
        cells = _cells(rng, doubled)
        mine, before = _level_cx(cells), _per_cell(cells)
        for one, other in zip(mine, before):
            assert one.dtype == other.dtype and one.tolist() == other.tolist()
        distinct = sum(np.unique(edges[:, 1]).size for _, _, edges in cells)
        assert mine[2].size == distinct
    empty = _level_cx([])
    assert [part.dtype for part in empty] == [part.dtype for part in _per_cell([])]
    assert [part.size for part in empty] == [0, 0, 0]


@pytest.mark.timeout(120)
def test_a_cx_row_stored_twice_is_read_once_and_fails_no_edit(gen_graph, met):
    """
    The layer 3 node over `q` stored again with one of its layer 3 cx rows held twice:
    the tree under its root reads as it did before, every field the same, and a split
    and a merge after it pass the check.
    """
    cg, sv = _two_objects(gen_graph)
    root, holder = cg.get_root(sv["q"]), above(cg, sv["q"])
    every = _path(cg, *sv.values())
    before = check.read_tree(cg, [root], every)
    held = cg.get_cross_chunk_edges([holder])[holder][3]
    assert len(held) == 2
    column = attributes.Connectivity.CrossChunkEdge[3]
    write_cell(cg, holder, column, np.concatenate([held, held[:1]]))
    assert partners(cg, holder, 3) == held[:, 1].tolist() + held[:1, 1].tolist()
    after = check.read_tree(cg, [root], every)
    for one in fields(check.Tree):
        mine, then = getattr(after, one.name), getattr(before, one.name)
        assert mine.dtype == then.dtype and mine.tolist() == then.tolist(), one.name
    _split(cg, sv["r"], sv["r1"])
    cg.add_edges("user", [sv["q"], sv["v"]], affinities=[0.3])
    assert met.findings == []
    assert cg.get_root(sv["r1"]) != cg.get_root(sv["r"]) == cg.get_root(sv["w"])


@pytest.mark.timeout(120)
def test_a_partner_s_level_2_name_no_supervoxel_edge_leads_to_is_a_finding(
    gen_graph, met, monkeypatch, first_run_only
):
    """
    A split of `r` from `r1` rewrites the level 2 node of `s`, a partner it does not
    create, to hold the replacement of `r`. Rewritten to hold that of `r1` instead, which
    no supervoxel edge of it leads to, the split meets `NO_SUPERVOXEL_EDGE` of the two.
    """
    cg, sv = _two_objects(gen_graph)
    partner, kept, cut = int(cg.get_parent(sv["s"])), sv["r"], sv["r1"]
    rewrite, held = edits._update_neighbor_cx_edges, []

    def misnamed(graph, new_ids, new_old_id_d, *, time_stamp, **named):
        rewritten = rewrite(
            graph, new_ids, new_old_id_d, time_stamp=time_stamp, **named
        )
        if graph.get_chunk_layers(new_ids)[0] != 2:
            return rewritten
        kept_parent, wrong = graph.get_parent(kept), graph.get_parent(cut)
        cells = graph.get_cross_chunk_edges([partner])[partner]
        edges = cells[2].copy()
        edges[edges[:, 1] == kept_parent, 1] = wrong
        cache.set_cross_edges(
            graph, partner, {**cells, 2: edges}, time_stamp=time_stamp, layers={2}
        )
        held.append(int(wrong))
        return rewritten

    monkeypatch.setattr(edits, "_update_neighbor_cx_edges", misnamed)
    with pytest.raises(RuntimeError):
        _split(cg, kept, cut)
    found = Finding(Damage.NO_SUPERVOXEL_EDGE, 2, [partner, held[0]])
    assert found in met.findings


@pytest.mark.timeout(120)
@pytest.mark.parametrize("made", [False, True])
def test_a_cut_pair_a_node_holds_is_a_finding_where_a_repair_made_the_node(
    cut_and_whole, monkeypatch, made
):
    """
    `a` and `b` were cut in an object that stayed whole, and a split of `a1` from `a` gave
    the node it made the pair back. In a repair a node the edit keeps goes by the parents
    over its pairs too, and one it makes by their history alone.
    """
    cg, sv = cut_and_whole
    _split(cg, sv["a"], sv["a1"])
    a, b = cg.get_parents([sv["a"], sv["b"]])
    new = np.array([a] if made else [], dtype=np.uint64)
    monkeypatch.setattr(check, "new_nodes", lambda cg: new)
    tree = check.read_tree(cg, [cg.get_root(a)], _path(cg, sv["a"]))
    writes = SimpleNamespace(cx_cells=np.array([[a, 2]], dtype=np.uint64))
    evidence = proof.Evidence(cg, None, types.empty_2d, repaired=True)
    found = [Finding(Damage.NO_SUPERVOXEL_EDGE, 2, [a, b])] if made else []
    assert check.no_supervoxel_edge(cg, tree, writes, evidence) == found


@pytest.mark.timeout(120)
def test_a_held_node_any_far_end_lies_under_at_any_depth_is_backed(gen_graph):
    """
    `b`'s level 2 cell at layer 4 holding the parent of `a`'s level 2 node, alone or
    beside it, one chain: the edge to `a` lies under each, so `unbacked` finds none.
    A held node on no true partner's chain, the layer 3 node over `c`, is still found.
    """
    cg, sv = _row_of_chunks(gen_graph)
    near_b, near_a = cg.get_parent(sv["b1"]), cg.get_parent(sv["a"])
    above_a, beside = cg.get_parent(near_a), above(cg, sv["c"])
    for held in ([above_a], [near_a, above_a]):
        nodes, layers = [near_b] * len(held), [4] * len(held)
        assert proof.unbacked(cg, nodes, layers, held, _counted(cg)) == []
    held = [near_a, above_a, beside]
    found = proof.unbacked(cg, [near_b] * 3, [4] * 3, held, _counted(cg))
    assert found == [Finding(Damage.NO_SUPERVOXEL_EDGE, 4, [near_b, beside])]


def _counted(cg, removed: np.ndarray = types.empty_2d) -> proof.Evidence:
    """The supervoxel edges stored now, less `removed`."""
    return proof.Evidence(cg, None, removed)


def _unbacked_a_climb_a_layer(cg, nodes, layers, held, removed) -> list[Finding]:
    """`proof.unbacked` as its loop gave it: a climb by `on_chain` for each node and layer."""
    nodes, layers = np.array(nodes, dtype=np.uint64), np.array(layers)
    held = np.array(held, dtype=np.uint64)
    found = []
    for node in np.unique(nodes):
        own = proof._edge_pairs(cg, np.array([node]), None)[node]
        own = own[~in2d_either_way(own, removed)]
        own = own[active_pairs(cg, own, None, stored=True)]
        at = cg.get_cross_chunk_edges_layer(own)
        for layer in np.unique(layers[nodes == node]):
            partners_there = held[(nodes == node) & (layers == layer)]
            under = stale.on_chain(cg, own[at == layer][:, 1], partners_there)
            lost = partners_there[~under.any(axis=0)]
            if lost.size:
                found.append(Finding(Damage.NO_SUPERVOXEL_EDGE, layer, [node, *lost]))
    return found


@pytest.mark.timeout(180)
@pytest.mark.parametrize("seed", range(6))
def test_one_climb_finds_what_a_climb_for_each_node_and_layer_found(gen_graph, seed):
    """
    Each level 2 node of a row of chunks with cx partners drawn from every node of the
    graph, at every height, right and wrong ones beside each other at each layer, and one
    of its edges cut: the findings, their order and their partners' order are the loop's.
    """
    cg, sv = _row_of_chunks(gen_graph)
    svs = np.array(list(sv.values()), dtype=np.uint64)
    level2 = np.unique(cg.get_parents(svs))
    lines = cg.get_all_parents_dict_multiple(svs).values()
    every = np.unique(np.concatenate([[*line.values()] for line in lines]))
    rng = np.random.default_rng(seed)
    size = 60
    nodes = rng.choice(level2, size)
    layers = rng.integers(2, cg.meta.layer_count, size)
    held = rng.choice(every, size)
    cut = edges([sv["b1"], sv["a"]]) if seed % 2 else types.empty_2d
    expected = _unbacked_a_climb_a_layer(cg, nodes, layers, held, cut)
    assert 0 < sum(len(finding.nodes) - 1 for finding in expected) < size
    assert proof.unbacked(cg, nodes, layers, held, _counted(cg, cut)) == expected


@pytest.mark.timeout(180)
def test_a_merged_cell_holding_a_partner_and_its_parent_passes_the_gate(gen_graph, met):
    """
    After the cut, `b1`'s level 2 cell at layer 4 holds `a`'s level 2 node and its
    parent, one chain. `b1` merged back with `bz`, the new level 2 node's cell keeps
    both: the proof before any parent and the gate after back each by the edge to `a`,
    no run meets damage, and the merge lands.
    """
    cg, sv, _, above_a = _far_cut(gen_graph)
    near_b1, near_a = cg.get_parent(sv["b1"]), cg.get_parent(sv["a"])
    write_cell(cg, near_b1, _CX[4], edges([near_b1, near_a], [near_b1, above_a]))
    cg.add_edges("user", [sv["b1"], sv["bz"]], affinities=[0.3])
    assert met.findings == []
    assert cg.get_root(sv["b1"]) == cg.get_root(sv["bz"]) == cg.get_root(sv["a"])


@pytest.mark.timeout(180)
def test_a_held_parent_of_a_merged_node_is_stale_for_the_proof(gen_graph, met):
    """
    After the cut, `b1`'s level 2 cell at layer 4 holds the layer 3 node over `a1` and
    `a` in place of `a`'s level 2 node, its first supervoxel `a1`'s. A merge of `b1`
    with `bz` and of `a` with `e` replaces that node, yet leaves it in the new cell:
    its first supervoxel still climbs to it, while no far end does. Stale for the
    proof, it is the stale step's, no run meets damage, and the merge lands.
    """
    cg, sv, _, above_a = _far_cut(gen_graph)
    near_a1, near_a = cg.get_parent(sv["a1"]), cg.get_parent(sv["a"])
    write_cell(cg, above_a, _CHILD, np.array([near_a1, near_a], dtype=np.uint64))
    assert cg.get_single_leaf_multiple(np.array([above_a]))[0] == sv["a1"]
    near_b1 = cg.get_parent(sv["b1"])
    write_cell(cg, near_b1, _CX[4], edges([near_b1, above_a]))
    merged = [[sv["b1"], sv["bz"]], [sv["a"], sv["e"]]]
    cg.add_edges("user", merged, affinities=[0.3, 0.3])
    assert met.findings == []
    assert len({cg.get_root(sv[at]) for at in ("a1", "a", "b1", "bz", "e")}) == 1


@pytest.mark.timeout(120)
def test_every_finding_is_reported_at_once(gen_graph, met, unproved, first_run_only):
    """
    Two kinds of damage off the edit's path that can spread into it: the frontier layer
    3 node over `u` listing `w`'s level 2 node, which nothing joins to its children,
    and `m`'s, deep under it, holding `v`'s at its frontier layer. The strict first
    run's one failure carries both, the log row states them as met and as failed, and
    the root reads invalid.
    """
    cg, sv = _two_objects(gen_graph)
    listing_parent, namer = above(cg, sv["u"]), cg.get_parent(sv["m"])
    name, other_root = cg.get_parent(sv["v"]), cg.get_root(sv["v"])
    root = cg.get_root(sv["r"])
    _listed(cg, listing_parent, cg.get_parent(sv["w"]))
    _named(cg, namer, 3, name)
    with pytest.raises(RuntimeError, match="GROUP_APART, PARTNER_ELSEWHERE"):
        _split(cg, sv["r"], sv["r1"])
    assert met.findings == [
        Finding(Damage.GROUP_APART, 3, [listing_parent]),
        Finding(Damage.PARTNER_ELSEWHERE, 3, [namer, name]),
    ]
    text = _failure_text(cg, met.operations[0])
    for kind in (Damage.GROUP_APART, Damage.PARTNER_ELSEWHERE):
        assert text.count(kind.value) == 2
    assert f"{name} is under root {other_root}, not a root of this edit" in text
    assert _flags(cg, [root]) == {int(root): _STATES.INVALID.value}


@pytest.mark.timeout(180)
def test_an_off_path_cx_edge_a_supervoxel_edge_joins_is_rebuilt_away(gen_graph, met):
    """
    A cx edge off the edit's path, on its frontier, between two nodes of its tree under
    different parents, at a layer below the pair joining them: the strict first run's
    rebuild of the parent over the node meets the partner another parent keeps, and
    the retry's rebuild states the node's cx edges from its pairs, holding the partner
    at the pair's layer alone.
    """
    cg, sv = _two_objects(gen_graph)
    node, partner = int(cg.get_parent(sv["u"])), int(cg.get_parent(sv["q"]))
    _named(cg, node, 2, partner)
    _split(cg, sv["m"], sv["m1"])
    assert met.findings == [Finding(Damage.KEPT_PARTNER, 2, [partner])]
    now, partner_now = int(cg.get_parent(sv["u"])), int(cg.get_parent(sv["q"]))
    assert now != node
    assert partner_now not in partners(cg, now, 2) and partner_now in partners(
        cg, now, 3
    )
    assert cg.get_root(sv["m1"]) != cg.get_root(sv["m"]) == cg.get_root(sv["r"])


@pytest.mark.timeout(180)
def test_a_round_that_raises_leaves_storage_as_it_was_for_the_next(
    gen_graph, monkeypatch
):
    """
    Round 1's run meets damage no judging read and raises once it is done: storage
    reads at round 2's start as it did before the edit, and round 2's run, which the
    gate passes, is written as the split.
    """
    cg, sv, unread = _two_rounds(gen_graph)
    before = _stored_cells(cg)
    runs = _rounds(monkeypatch, {1: unread}, read=lambda: _stored_cells(cg))
    _split(cg, sv["m"], sv["m1"])
    assert [_retried(run.repair) for run in runs] == [False, True, True]
    for run in runs:
        assert {key: run.read[key] for key in before} == before
    assert cg.get_root(sv["m1"]) != cg.get_root(sv["m"]) == cg.get_root(sv["r"])


@pytest.mark.timeout(180)
def test_a_root_a_later_round_meets_is_locked_before_its_run(
    gen_graph, met, monkeypatch
):
    """
    The first run meets only the damage of the edit's tree, and round 1's run, with no
    root locked beside the edit's, meets `w`'s and raises. Round 2 judges `w`'s tree
    too and locks its root before its run, whose repair holds that root beside: `w`'s
    level 2 node holds no partner but `v`'s, and both former roots read repaired.
    """
    cg, sv, unread = _two_rounds(gen_graph)
    own, other = int(cg.get_root(sv["m"])), int(cg.get_root(sv["w"]))
    runs = _rounds(monkeypatch, {1: unread})
    _split(cg, sv["m"], sv["m1"])
    assert [found.kind for found in met.findings] == [Damage.KEPT_PARTNER]
    first, second = runs[1:]
    assert first.repair.beside == [] and other not in first.locked
    assert second.repair.beside == [other] and other in second.locked
    assert partners(cg, cg.get_parent(sv["w"]), 2) == [cg.get_parent(sv["v"])]
    assert cg.get_root(sv["w"]) == cg.get_root(sv["v"]) != other
    repaired = _STATES.REPAIRED.value
    assert _flags(cg, [own, other]) == {own: repaired, other: repaired}


@pytest.mark.timeout(180)
@pytest.mark.parametrize(
    "cap, rounds", [(6, 2), (1, 1)], ids=["met before", "last round"]
)
def test_the_rounds_end(gen_graph, monkeypatch, cap, rounds):
    """
    Every round's run raises the same finding. The second raise holds no finding not
    met before, so it fails the edit in round 2; with one round, the first raise is the
    last round's and fails it, its finding new as it is. Nothing is written, and the
    edit's root reads repair attempted.
    """
    cg, sv, unread = _two_rounds(gen_graph)
    own = int(cg.get_root(sv["m"]))
    monkeypatch.setattr(operation, "_REPAIR_ROUNDS", cap)
    runs = _rounds(monkeypatch, dict.fromkeys(range(1, cap + 1), unread))
    with pytest.raises(RuntimeError, match="met by a repaired run"):
        _split(cg, sv["m"], sv["m1"])
    assert [_retried(run.repair) for run in runs] == [False] + [True] * rounds
    assert cg.get_root(sv["m"]) == cg.get_root(sv["m1"]) == own
    assert _flags(cg, [own]) == {own: _STATES.REPAIR_ATTEMPTED.value}


@pytest.mark.timeout(180)
def test_a_finding_no_sort_proves_ends_the_rounds(gen_graph, monkeypatch):
    """
    Round 1's run raises a new finding of a kind no sort proves, `DETACHED`: no round
    follows, and the edit fails on that raise, nothing written.
    """
    cg, sv, _ = _two_rounds(gen_graph)
    own = int(cg.get_root(sv["m"]))
    lost = Finding(Damage.DETACHED, 2, [int(cg.get_parent(sv["w"]))])
    runs = _rounds(monkeypatch, {1: lost})
    with pytest.raises(RuntimeError, match="met by a repaired run"):
        _split(cg, sv["m"], sv["m1"])
    assert [_retried(run.repair) for run in runs] == [False, True]
    assert cg.get_root(sv["m"]) == cg.get_root(sv["m1"]) == own
    assert _flags(cg, [own]) == {own: _STATES.REPAIR_ATTEMPTED.value}


@pytest.mark.timeout(180)
def test_an_unsure_finding_in_a_later_round_fails_the_edit(gen_graph, met, monkeypatch):
    """
    Round 1's run raises a parent whose children no proof sets apart, `GROUP_APART`
    on the layer 3 node over `t`: round 2's sort fails the edit before any run of its
    own, nothing is written, and the log row states that finding as what failed after
    round 1's repair.
    """
    cg, sv, _ = _two_rounds(gen_graph)
    own = int(cg.get_root(sv["m"]))
    grouped = Finding(Damage.GROUP_APART, 3, [above(cg, sv["t"])])
    runs = _rounds(monkeypatch, {1: grouped})
    with pytest.raises(RuntimeError, match="could not prove sure"):
        _split(cg, sv["m"], sv["m1"])
    assert [_retried(run.repair) for run in runs] == [False, True]
    assert cg.get_root(sv["m"]) == cg.get_root(sv["m1"]) == own
    assert _flags(cg, [own]) == {own: _STATES.REPAIR_ATTEMPTED.value}
    told = _failure_text(cg, met.operations[0]).split("\n")
    assert told[1].startswith("retry's repair repaired the damaged nodes")
    assert told[2:] == [
        "failed on DamagedHierarchy: "
        "damage the judging could not prove sure; no repair runs",
        state._stated([grouped]),
    ]


@pytest.mark.timeout(180)
@pytest.mark.parametrize("ends", ["written", "failed"])
def test_two_rounds_log_the_edit_and_mark_its_roots_once(gen_graph, monkeypatch, ends):
    """
    Two rounds, round 2's run written, or raising round 1's finding again: the first
    run's damage is dumped, then only the ending round's, the edit having one dump
    object; the log row is written once, and the roots marked invalid once, then repair
    attempted once when the edit fails.
    """
    cg, sv, unread = _two_rounds(gen_graph)
    forced = {1: unread} if ends == "written" else {1: unread, 2: unread}
    runs, marks, finals, statuses = (
        _rounds(monkeypatch, forced),
        _marks(monkeypatch),
        [],
        [],
    )
    dump = operation.GraphEditOperation._dump
    create = operation.SplitOperation._create_log_record

    def dumped(self, lock, err, final=True):
        finals.append(final)
        return dump(self, lock, err, final)

    def created(self, *, status=1, **logged):
        statuses.append(status)
        return create(self, status=status, **logged)

    monkeypatch.setattr(operation.GraphEditOperation, "_dump", dumped)
    monkeypatch.setattr(operation.SplitOperation, "_create_log_record", created)
    codes = attributes.OperationLogs.StatusCodes
    if ends == "written":
        _split(cg, sv["m"], sv["m1"])
        assert finals == [False]
        assert statuses.count(codes.SUCCESS.value) == 1
        assert codes.EXCEPTION.value not in statuses
        assert marks == [state.States.INVALID]
    else:
        with pytest.raises(RuntimeError, match="met by a repaired run"):
            _split(cg, sv["m"], sv["m1"])
        assert finals == [False, True]
        assert statuses.count(codes.EXCEPTION.value) == 1
        assert codes.SUCCESS.value not in statuses
        assert marks == [state.States.INVALID, state.States.REPAIR_ATTEMPTED]
    assert [_retried(run.repair) for run in runs] == [False, True, True]


@pytest.mark.timeout(180)
def test_the_rounds_end_on_stored_nodes_whatever_ids_a_run_made(gen_graph, monkeypatch):
    """
    Each round's run raises the same stored damage beside a node only that run made:
    round 2's raise holds no stored node not met before, so the rounds end there, not
    at the cap, though no two raises are equal.
    """
    cg, sv, unread = _two_rounds(gen_graph)
    # IDs of the level 2 chunk of the damaged node that no stored node has.
    made = {number: unread.nodes[0] + 1000 + number for number in range(1, 7)}
    forced = {
        number: Finding(
            unread.kind, unread.layer, [*unread.nodes, unread.nodes[0], new]
        )
        for number, new in made.items()
    }
    runs = _rounds(monkeypatch, forced, made={n: [new] for n, new in made.items()})
    with pytest.raises(RuntimeError, match="met by a repaired run"):
        _split(cg, sv["m"], sv["m1"])
    assert [_retried(run.repair) for run in runs] == [False, True, True]


@pytest.mark.timeout(180)
def test_a_raise_setting_no_made_holds_the_runs_new_ids(gen_graph, monkeypatch):
    """
    A check inside each round's run raises the same stored damage beside a node that
    run created, setting no `made`: the run's new IDs are stamped on the raise, so round
    2's holds no stored node not met before and the rounds end there.
    """
    cg, sv, unread = _two_rounds(gen_graph)
    runs = _scoped(monkeypatch)
    for kind in (operation.SplitOperation, operation.MulticutOperation):

        def raising(self, *, repair=None, _real=kind._apply, **kwargs):
            if repair is None:
                return _real(self, **kwargs)
            _real(self, repair=repair, **kwargs)
            created = int(cache.new_nodes(self.cg)[0])
            nodes = [*unread.nodes, unread.nodes[0], created]
            found = Finding(unread.kind, unread.layer, nodes)
            raise DamagedHierarchy("met inside a run", [found])

        monkeypatch.setattr(kind, "_apply", raising)
    with pytest.raises(RuntimeError, match="met inside a run"):
        _split(cg, sv["m"], sv["m1"])
    assert [run is not None for run in runs] == [False, True, True]


def test_the_whole_tree_is_not_read_in_stitch_mode():
    """Stitch mode runs its own checks alone; any other edit is followed by the check."""
    calls = []
    rebuilt = SimpleNamespace(
        stitch_mode=True,
        check_new_nodes=lambda: None,
        former_roots=lambda: types.empty_1d,
        _last_ts=None,
        _time_stamp=None,
        _stale_partners=SimpleNamespace(replaced=types.empty_1d),
        _removed=types.empty_2d,
        _before_run={},
        _repaired=False,
        _held=None,
        _evidence=None,
        _begun=None,
    )
    rebuilt.facts = lambda *args: edits.CreateParentNodes.facts(rebuilt, *args)
    noted = lambda *args: calls.append(args)
    edits._checked(None, rebuilt, [], check=noted)
    assert not calls
    rebuilt.stitch_mode = False
    edits._checked(None, rebuilt, [], check=noted)
    assert len(calls) == 1


def _three_in_a_row(gen_graph):
    """`c`-`a`-`b`, a chunk each: a split of `a` from `b` keeps the node of `c` and puts it
    under a new root. Returns the graph, a second one on it, and the nodes of `c`, `a`.
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels={"c": SV(), "a": SV(x=1), "b": SV(x=2)},
        edges=[("c", "a", 0.5), ("a", "b", 0.5)],
    )
    kept, replaced = (np.array([cg.get_parent(sv[at])]) for at in "ca")
    return cg, sv, copy.copy(cg), kept, replaced


def _held(cg, nodes) -> bool | str:
    """Whether a live tree holds the one node of `nodes`, or how asking failed."""

    def ask() -> np.ndarray:
        return check.live(cg, check.roots_of(cg, nodes, None), None)

    try:
        return check.settled(cg, nodes, ask, None).item()
    except LockingError as error:
        return str(error)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("replaced_told", [False, True])
def test_a_node_is_in_no_live_tree_once_no_edit_writes_its_object(
    gen_graph, monkeypatch, replaced_told
):
    """
    While an edit writes, a node it keeps climbs to a new root with no row. One it replaced
    climbs to the old root, held till the edit ends: that says which roots replaced it a
    moment before their own rows are there.
    """
    cg, sv, reader, kept, replaced = _three_in_a_row(gen_graph)
    told = []

    def ask():
        told.append((_held(reader, kept), _held(reader, replaced)))

    landed = [cg.get_root(sv["a"])] if replaced_told else []
    while_written(monkeypatch, cg.client, ask, landed)
    _split(cg, sv["a"], sv["b"])
    (of_kept, of_replaced), root = told[0], cg.get_root(sv["c"])
    assert of_kept == f"An edit has not finished writing [{root}]."
    if replaced_told:
        assert "not finished writing" in of_replaced
    else:
        assert of_replaced is True
    ask()
    assert told[1] == (True, False)


@pytest.mark.timeout(120)
def test_a_node_moved_between_two_reads_is_not_taken_for_one_of_a_dead_tree(gen_graph):
    """Its parents were read before an edit ended, and the root they lead to after."""
    cg, sv, reader, kept, _ = _three_in_a_row(gen_graph)
    with cache.request_scope(reader):
        reader.get_roots(kept)
        _split(cg, sv["a"], sv["b"])
        assert (
            _held(reader, kept) == "An edit of a tree beside ended while it was read."
        )
        assert _held(reader, kept) is True
