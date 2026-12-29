"""
What a repair judges: how far a round reads the stored trees the damage leads to, what it
takes from each run's raise, and what the rebuild is then held to.
"""

from dataclasses import replace

import numpy as np
import pytest

from ..helpers import SV, StorageReads, above, build_graph, edges, partners, spy
from ..helpers import last_operation, write_cell
from ...graph import attributes, cache, operation
from ...graph.edits import edits
from ...graph.edits.repair import check, gate, judging, rebuild
from ...graph.edits.repair.exceptions import DamagedHierarchy
from ...graph.edits.repair.records import Damage, Finding, Repair
from .test_check import _interior, _listed
from .test_repair import _PARENT, _assert_one_parent_each, _named, _runs, _split
from .test_repair import _failure_text, _flags, _two_objects
from .test_repair import applied, dumps


def _raised(*findings, level2=(), made=()) -> DamagedHierarchy:
    """What a run replacing the nodes `level2` raises, `made` its new IDs."""
    damaged = DamagedHierarchy("met", findings, made)
    damaged.level2 = np.array(level2, dtype=np.uint64)
    return damaged


def _judged(cg, supervoxel: int, *findings) -> judging.Scope:
    """What a round judges for an edit at `supervoxel` whose first run met `findings`."""
    met = judging.Met(cg, _raised(*findings, level2=[cg.get_parent(supervoxel)]), None)
    roots = np.array([cg.get_root(supervoxel)], dtype=np.uint64)
    return judging.judge_involved(cg, roots, None, met)


class TestMet:
    """What the rounds of a repair take from each raise."""

    @pytest.fixture
    def nodes(self, gen_graph):
        cg, sv = _two_objects(gen_graph)
        own, other = int(cg.get_parent(sv["r"])), int(cg.get_parent(sv["w"]))
        return cg, sv, own, other

    def test_what_the_first_run_met_is_sorted_but_what_is_on_its_own_ids(self, nodes):
        """One of a kind no sort proves judges that run's result alone: its stored node
        leads the judging, and it is no finding of storage."""
        cg, sv, own, other = nodes
        sure = Finding(Damage.PARTNER_ELSEWHERE, 2, [own, other])
        shown = Finding(Damage.CROSS_EDGES_NOT_LIFTED, 3, [above(cg, sv["u"]), 99])
        gone = Finding(Damage.LINEAGE, 4, [99])
        met = judging.Met(cg, _raised(sure, shown, gone, level2=[own], made=[99]), None)
        assert met.findings == (sure,)
        assert met.seeds.tolist() == sorted([own, above(cg, sv["u"])])

    def test_a_round_follows_new_findings_a_sort_can_prove_and_no_other(self, nodes):
        cg, _, own, other = nodes
        sure = Finding(Damage.PARTNER_ELSEWHERE, 2, [own, other])
        shown = Finding(Damage.DETACHED, 2, [other])
        met = judging.Met(cg, _raised(level2=[own]), None)
        assert met.raised(_raised(sure)) and not met.raised(_raised(sure))
        another = Finding(Damage.PARENT_LINK, 2, [other])
        assert not met.raised(_raised(another, shown))
        new = Finding(Damage.LINEAGE, 4, [99])
        assert not met.raised(_raised(new, made=[99]))
        assert not met.raised(_raised(Finding(Damage.PARENT_LINK, 2, [99]), made=[99]))

    def test_what_the_first_rebuild_refused_of_its_own_ids_is_kept(self, nodes):
        """It states no `made`: a repair makes those nodes again, without the edges."""
        cg, _, own, _ = nodes
        refused = Finding(Damage.NO_SUPERVOXEL_EDGE, 2, [98, 99])
        first = _raised(refused, level2=[own])
        first.created = frozenset([98, 99])
        met = judging.Met(cg, first, None)
        assert met.findings == (refused,) and met.seeds.tolist() == [own]
        assert not met.raised(first)

    def test_a_judging_that_finds_nothing_new_is_told(self, nodes):
        cg, _, own, other = nodes
        one, two = (Finding(Damage.PARENT_LINK, 2, [node]) for node in (own, other))
        met = judging.Met(cg, _raised(), None)
        scopes = [
            judging.Scope(None, list(found), np.array([own]), np.array([own]))
            for found in ([], [one], [one], [one, two], [two])
        ]
        assert [met.judged(scope) for scope in scopes] == [
            False,
            True,
            False,
            True,
            False,
        ]


@pytest.mark.timeout(180)
def test_a_round_reads_nothing_deep_off_its_path(gen_graph, applied, monkeypatch):
    """
    A split at one end of an object meets damage there. The round's judging reads the
    path, its children and one chain of first children under each, by which it is stale
    or not; of the rest of the far part they lead to it reads nothing, neither `c`'s level
    2 node nor what sits under the layer 3 node over `k1` and `k2`. The split lands with
    the damage repaired.
    """
    cg, sv, shut = _interior(gen_graph)
    node, false = int(cg.get_parent(sv["a"])), int(cg.get_parent(sv["w"]))
    _named(cg, node, 5, false)
    deep = {int(cg.get_parent(sv[name])) for name in ("c", "k1", "k2")}
    reads, judge = StorageReads(monkeypatch, cg.client), operation.judge_involved

    def judged(*args):
        reads.phase = "judging"
        try:
            return judge(*args)
        finally:
            reads.phase = None

    monkeypatch.setattr(operation, "judge_involved", judged)
    _split(cg, sv["a2"], sv["a1"])
    if _runs(applied) == ["strict"]:
        pytest.fail("the split met no damage")
    assert _runs(applied) == ["strict", "retry"]
    asked = reads.asked["judging"]
    assert asked and not asked & {shut, *deep}
    assert false not in partners(cg, cg.get_parent(sv["a"]), 5)
    assert cg.get_root(sv["k2"]) == cg.get_root(sv["a1"]) != cg.get_root(sv["a2"])
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
def test_a_later_round_reads_an_object_the_damage_led_to_as_the_first_did(
    gen_graph, monkeypatch
):
    """
    `w`'s level 2 node names `a`'s, of the other object, which the rules of a whole tree
    alone find. The second round begins from both objects' roots, with what the first read
    `a`'s for: with nothing to read it for, its far part would be read with it.
    """
    cg, sv, shut = _interior(gen_graph)
    holder, false = int(cg.get_parent(sv["w"])), int(cg.get_parent(sv["a"]))
    _named(cg, holder, 5, false)
    deep = {int(cg.get_parent(sv[name])) for name in ("c", "k1", "k2")}
    found = Finding(Damage.PARTNER_APART, 5, [holder, false])
    reads = StorageReads(monkeypatch, cg.client)
    met = judging.Met(cg, _raised(level2=[holder]), None)
    own, read = np.array([cg.get_root(sv["w"])], dtype=np.uint64), []
    for number in range(2):
        reads.phase = number
        scope = judging.judge_involved(cg, own, None, met)
        assert met.judged(scope) == (number == 0)
        assert scope.findings == [found]
        assert set(scope.roots) == {cg.get_root(sv["w"]), cg.get_root(sv["a"])}
        assert not reads.asked[number] & {shut, *deep}
        read.append(scope.tree.nodes.tolist())
    assert read[0] == read[1]


@pytest.mark.timeout(180)
def test_a_root_with_nothing_to_judge_under_it_is_not_read_whole(
    gen_graph, monkeypatch
):
    """Its children are, and what can spread to them; the far part stays shut."""
    cg, sv, shut = _interior(gen_graph)
    reads = StorageReads(monkeypatch, cg.client)
    root = np.array([cg.get_root(sv["a"])], dtype=np.uint64)
    met = judging.Met(cg, _raised(), None)
    scope = judging.judge_involved(cg, root, None, met)
    assert scope.findings == [] and root[0] in reads.asked[None]
    assert shut not in reads.asked[None]


def _dead_branch(cg, one: int, other: int, kept: int) -> tuple[int, set[int]]:
    """
    Damage the root over `kept`: it lists the layer 3 node over `one` and `other` that a
    split of them replaced, whose parent cell points back to it. Returns that node and the
    level 2 nodes under it, each supervoxel of which has another parent now.
    """
    dead = int(above(cg, one))
    under = {int(node) for node in cg.get_children(dead)}
    _split(cg, one, other)
    root = int(cg.get_root(kept))
    _listed(cg, root, dead)
    write_cell(cg, dead, _PARENT, root)
    return dead, under


@pytest.mark.timeout(180)
def test_a_stale_node_above_level_2_leads_to_the_level_2_nodes_it_is_stale_by(
    gen_graph,
):
    cg, sv = _two_objects(gen_graph)
    dead, under = _dead_branch(cg, sv["w"], sv["v"], sv["q"])
    scope = _judged(cg, sv["q"])
    stale = [found for found in scope.findings if found.kind is Damage.STALE_NODE]
    assert [set(found.nodes) for found in stale] == [under]
    assert all(found.layer == 2 for found in stale)
    tree = scope.tree
    assert tree.kind[tree.find([dead, *under])].tolist() == [check.PATH] * 3


@pytest.mark.timeout(180)
def test_a_split_leaving_a_dead_branch_alone_drops_it(gen_graph, applied):
    """
    The first run's new trees leave the dead branch a root of its own, over no new level
    2 ID, and only that run's own new root shows it: the retry finds the branch from the
    edit's own nodes, and no new tree holds it.
    """
    cg, sv = _two_objects(gen_graph)
    dead, _ = _dead_branch(cg, sv["w"], sv["v"], sv["q"])
    del applied[:]
    _split(cg, sv["m"], sv["m1"])
    assert _runs(applied) == ["strict", "retry"]
    assert cg.get_root(sv["m1"]) != cg.get_root(sv["m"]) == cg.get_root(sv["q"])
    assert len({int(cg.get_root(sv[name])) for name in ("w", "v", "q", "m1")}) == 4
    assert dead not in cg.get_children(cg.get_root(sv["q"]))
    _assert_one_parent_each(cg, sv.values())


@pytest.mark.timeout(180)
@pytest.mark.parametrize("cut, at", [(("a2", "a1"), "a"), (("k1", "k2"), "c")])
def test_what_a_repair_is_held_to_holds_every_level_2_node_of_the_trees_once(
    gen_graph, monkeypatch, cut, at
):
    """The cut below the path, as the gate gets it: each level 2 node of the object was
    one of it or under one, wherever along the object the path runs."""
    cg, sv, _ = _interior(gen_graph)
    root, lines = int(cg.get_root(sv["a"])), {}
    for name in ("a2", "a1", "a", "b", "c", "k1", "k2"):
        line = lines[name] = [int(cg.get_parent(sv[name]))]
        while line[-1] != root:
            line.append(int(cg.get_parent(line[-1])))
    _named(cg, cg.get_parent(sv[at]), 5, int(cg.get_parent(sv["w"])))
    runs = []
    spy(monkeypatch, gate, "check_edit", lambda cg, facts, judged: runs.append(facts))
    _split(cg, *(sv[end] for end in cut))
    (repaired,) = [facts for facts in runs if facts.repaired]
    held = {int(node) for node, top in repaired.held if top == root}
    for name, line in lines.items():
        assert len(held.intersection(line)) == 1, name


@pytest.mark.timeout(180)
def test_a_node_off_the_path_is_none_a_repair_decides_on(gen_graph):
    """A finding's node each tree read whole on its path, its children's parent cells
    with it; a judging that left one off fails the edit."""
    cg, sv, shut = _interior(gen_graph)
    found = Finding(Damage.PARENT_LINK, 3, [shut])
    tree = _judged(cg, sv["a"], found).tree
    assert tree.kind[tree.find([shut])].tolist() == [check.PATH]
    root = np.array([cg.get_root(sv["a"])], dtype=np.uint64)
    line = [cg.get_parent(sv["a"])]
    while line[-1] != root[0]:
        line.append(cg.get_parent(line[-1]))
    short = check.read_tree(cg, root, line)
    left = judging.Scope(short, [found], root, root)
    edit = {"operation_id": 1, "time_stamp": None, "check": gate.check_edit}
    cut = np.array([[sv["a2"], sv["a1"]]], dtype=np.uint64)
    with cache.edit_scope(cg), pytest.raises(AssertionError, match="not judged"):
        rebuild.repair_edit(cg, scope=left, repair=Repair(), removed=cut, **edit)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("held", ["a", "b", ""])
def test_children_an_edge_one_of_them_holds_joins_are_never_proved_apart(
    gen_graph, held
):
    """
    A parent said to hold two children nothing joins, one of which still holds the other:
    a repair would cut the object in two. With neither holding it, the supervoxel edge
    between them is one that only touches.
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=4,
        supervoxels={"a": SV(), "b": SV(x=1)},
        edges=[("a", "b", 0.5)],
    )
    parted = Finding(Damage.GROUP_APART, 3, [above(cg, sv["a"])])
    column, none = attributes.Connectivity.CrossChunkEdge[2], edges()
    for name in "ab":
        write_cell(cg, cg.get_parent(sv[name]), column, none)
    scope = replace(_judged(cg, sv["a"], parted), findings=[parted])
    if held:
        node, other = (cg.get_parent(sv[name]) for name in (held, "ab".strip(held)))
        write_cell(cg, node, column, edges([node, other]))
    told = ([], [parted]) if held else ([parted], [])
    assert judging.sort_findings(cg, scope, None) == told


@pytest.mark.timeout(120)
@pytest.mark.parametrize("held", ["ab", "cd"])
def test_a_finding_is_proved_by_the_children_of_its_own_parents(gen_graph, held):
    """
    Two layer 4 parents of one object, each over two layer 3 children whose own cells lost
    the edge between them, and under one of the two a level 2 node still holds it: that
    parent's children are not apart, the other's are, whichever finding comes first, and
    one of both parents is not sure.

        y=4   c━c1 ━━ d━d1
              ┃
        y=0   a━a1 ━━ b━b1
              x=0,1   x=2,3
    """
    places = {"a": SV(), "b": SV(x=2), "c": SV(y=4), "d": SV(x=2, y=4)}
    beside = {f"{name}1": at._replace(x=at.x + 1) for name, at in places.items()}
    cg, sv = build_graph(
        gen_graph,
        n_layers=6,
        supervoxels=places | beside,
        edges=[(name, f"{name}1", 0.5) for name in places]
        + [("a1", "b", 0.5), ("c1", "d", 0.5), ("a", "c", 0.5)],
    )
    parents, column = {}, attributes.Connectivity.CrossChunkEdge[3]
    for pair in ("ab", "cd"):
        children = [above(cg, sv[name]) for name in pair]
        parents[pair] = cg.get_parent(children[0])
        assert set(cg.get_children(parents[pair])) == set(children)
        below = [cg.get_parent(sv[name]) for name in (f"{pair[0]}1", pair[1])]
        for node in children + (below if pair != held else []):
            write_cell(cg, node, column, edges())
    joined = Finding(Damage.GROUP_APART, 4, [parents.pop(held)])
    (alone,) = parents.values()
    apart = Finding(Damage.GROUP_APART, 4, [alone])
    both = Finding(Damage.GROUP_APART, 4, [*joined.nodes, *apart.nodes])
    scope = _judged(cg, sv["a"], joined, apart)
    for found in ([joined, apart, both], [both, apart, joined]):
        scope = replace(scope, findings=found)
        left = [one for one in found if one is not apart]
        assert judging.sort_findings(cg, scope, None) == ([apart], left)


@pytest.mark.timeout(120)
def test_a_parent_whose_children_are_one_group_now_is_not_proved_apart(gen_graph):
    """As an edit that ended since the finding can leave it."""
    cg, sv = _two_objects(gen_graph)
    whole = Finding(Damage.GROUP_APART, 3, [above(cg, sv["u"])])
    scope = _judged(cg, sv["u"], whole)
    scope = replace(scope, findings=[whole])
    assert judging.sort_findings(cg, scope, None) == ([], [whole])


@pytest.mark.timeout(120)
def test_a_kind_that_judges_a_run_s_own_result_is_never_sure(gen_graph):
    """One node over two that nothing joins: said to hold them apart, it does, and the same
    node as a finding of a kind no reading of storage proves stays unproved."""
    cg, sv = build_graph(
        gen_graph, n_layers=4, supervoxels={"a": SV(), "b": SV(seg=1), "c": SV(seg=2)}
    )
    held = [cg.get_parent(sv["a"]), cg.get_parent(sv["b"])]
    over = cg.id_client.create_node_id(cg.get_parent_chunk_id(held[0], 3))
    for parent, children in ((over, held), (cg.get_root(sv["a"]), [over])):
        column, listed = attributes.Hierarchy.Child, np.array(children, dtype=np.uint64)
        write_cell(cg, parent, column, np.sort(listed))
        for child in children:
            write_cell(cg, child, _PARENT, parent)
    apart = Finding(Damage.GROUP_APART, 3, [over])
    shown = Finding(Damage.DETACHED, 3, [over])
    scope = _judged(cg, sv["a"], apart)
    scope = replace(scope, findings=[apart, shown])
    assert judging.sort_findings(cg, scope, None) == ([apart], [shown])


@pytest.mark.timeout(180)
def test_a_name_at_a_layer_no_child_has_an_edge_at_goes_with_a_repair(
    gen_graph, applied
):
    """
    The node over `c` names at layer 4 a node a split has replaced, though `c` has no edge
    there: a split at `a`, beside it under one parent, makes it anew without the name.
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=5,
        supervoxels={
            "a": SV(),
            "a1": SV(seg=1),
            "b": SV(x=1),
            "c": SV(x=2),
            "p": SV(x=4),
            "p1": SV(x=4, seg=1),
        },
        edges=[("a", "a1", 0.5), ("a", "b", 0.5), ("b", "c", 0.5), ("p", "p1", 0.5)],
    )
    gone, holder = cg.get_parent(sv["p"]), above(cg, sv["c"])
    assert cg.get_chunk_layer(holder) == 3
    _split(cg, sv["p"], sv["p1"])
    _named(cg, holder, 4, int(gone))
    del applied[:]
    _split(cg, sv["a"], sv["a1"])
    assert _runs(applied) == ["strict", "retry"]
    assert above(cg, sv["c"]) != holder and partners(cg, above(cg, sv["c"]), 4) == []
    held = np.array([sv[name] for name in "abc"], dtype=np.uint64)
    assert np.unique(cg.get_roots(held)).size == 1


@pytest.mark.timeout(120)
def test_a_new_node_that_fails_its_check_fails_the_edit_as_damage(
    gen_graph, monkeypatch
):
    """Nothing of it is written, its object is flagged, and its log row says what failed."""
    cg, sv = _two_objects(gen_graph)
    former = int(cg.get_root(sv["r"]))

    def unrooted(_):
        raise AssertionError("no root over it")

    monkeypatch.setattr(edits.CreateParentNodes, "check_new_nodes", unrooted)
    with pytest.raises(RuntimeError, match="could not prove sure"):
        _split(cg, sv["r"], sv["r1"])
    assert cg.get_root(sv["r"]) == cg.get_root(sv["r1"]) == former
    assert former in _flags(cg, [former])
    assert Damage.FAILED_CHECK.value in _failure_text(cg, last_operation(cg))
