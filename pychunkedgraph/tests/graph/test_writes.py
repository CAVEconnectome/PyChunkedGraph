"""
The checks of the rows `CreateParentNodes.run` writes: after the whole-tree check, every
cell it changed, or must write, is judged against storage and the request, and a breach
fails the edit as damage; a cell only the level 2 rebuild wrote before `run` is not.

Each rule's test injects into a real edit one fault no rule of the tree sees, and the edit
fails on that rule's kind; the cases of `replacement` an earlier check refuses are judged
by that function alone.
"""

import numpy as np
import pytest

from ..helpers import SV, above, build_graph, write_cell
from ...debug import utils as debug_utils
from ...graph import attributes, cache, get_valid_timestamp, types
from ...graph.edits import edits
from ...graph.edits.edits import EditFacts
from ...graph.edits.repair.records import Damage, Finding
from ...graph.edits.repair import check, writes
from .test_check import _Met, first_run_only, met, no_dumps
from .test_repair import _split

_PARENT = attributes.Hierarchy.Parent
LAYERS = 4

#: One object in one layer 3 chunk: `o1`-`o2` in one level 2 chunk, `p` beside `o1`, `q`
#: then `t` beside `o2`. `z` is another object, alone beside `o1` in its chunk.
SUPERVOXELS = {
    "o1": SV(),
    "o2": SV(seg=1),
    "z": SV(seg=2),
    "p": SV(x=1),
    "q": SV(y=1),
    "t": SV(x=1, y=1),
}
EDGES = [("o1", "o2", 0.5), ("o1", "p", 0.5), ("o2", "q", 0.5), ("q", "t", 0.5)]


@pytest.fixture(name="graph")
def _graph(gen_graph):
    """The object and its neighbour `z`, built at one time."""
    return build_graph(gen_graph, LAYERS, SUPERVOXELS, EDGES)


def _kinds(told: _Met) -> set[Damage]:
    """The kinds among the findings the strict runs met."""
    return {found.kind for found in told.findings}


def _unfiltered(monkeypatch) -> None:
    """Every level 2 step of a split keeps the removed edges, in-chunk and cross."""
    split = edits._split_l2_agglomeration

    def keeping(graph, operation_id, agg, removed_edges, parent_ts=None):
        return split(graph, operation_id, agg, removed_edges[:0], parent_ts)

    monkeypatch.setattr(edits, "_split_l2_agglomeration", keeping)


@pytest.mark.timeout(120)
def test_a_supervoxel_the_level_2_rebuild_lists_twice_is_not_judged(
    graph, met, monkeypatch
):
    """
    A split whose new level 2 ID over `o1` also lists `z`, a supervoxel its own level 2
    node holds: the level 2 rebuild writes that list and `z`'s parent cell before `run`,
    so no check here judges them, and the split lands with `z` under the new ID.
    """
    cg, sv = graph
    o1, z = sv["o1"], sv["z"]
    stated = edits.set_children

    def listing_z(graph_, node, children, *, time_stamp, stored=False):
        if not stored and graph_.get_chunk_layer(node) == 2 and o1 in children:
            children = np.append(children, z).astype(np.uint64)
        stated(graph_, node, children, time_stamp=time_stamp, stored=stored)

    monkeypatch.setattr(edits, "set_children", listing_z)
    _split(cg, o1, sv["o2"])
    assert not met.findings
    assert cg.get_parent(z) == cg.get_parent(o1)


def _replacement(
    cg, o1: int, listed: np.ndarray, chunk: int, also=(), parents=None, children=None
) -> list[Finding]:
    """
    The findings of `replacement` for an edit whose old IDs are the node over `o1`'s
    level 2 node and its root, and whose new ID of `chunk` lists `listed` under a new root
    with the root's other children; `also` holds more new roots, `parents` and
    `children` a repair's corrections of storage by node.
    """
    node, root = above(cg, o1), cg.get_root(o1)
    others = [child for child in cg.get_children(root) if child != node]
    new = cg.id_client.create_node_ids(chunk, size=1)[0]
    top = cg.get_chunk_id(layer=LAYERS, x=0, y=0, z=0)
    new_root = cg.id_client.create_node_ids(top, size=1)[0]
    time_stamp = get_valid_timestamp(None)
    with cache.edit_scope(cg):
        for node_, parent in (parents or {}).items():
            cache.correct_parent(cg, node_, parent)
        for node_, kept in (children or {}).items():
            cache.correct_children(cg, node_, kept)
        cache.set_children(cg, new, listed, time_stamp=time_stamp)
        under = np.array([new, *others], dtype=np.uint64)
        cache.set_children(cg, new_root, under, time_stamp=time_stamp)
        edit = EditFacts(
            parent_ts=None,
            time_stamp=time_stamp,
            joins_roots=False,
            replaced=np.array([node, root], dtype=np.uint64),
            new_roots=np.array([new_root, *also], dtype=np.uint64),
            former_roots=np.array([root], dtype=np.uint64),
            removed=types.empty_2d,
            before_run={},
        )
        before = writes.stored_before(cg, edit)
        rows = check.write_set(cg, edit.before_run)
        return writes.replacement(cg, edit, before, rows)


def test_replacement_finds_an_old_id_s_child_left_unlisted(graph):
    """
    A new ID leaving out one child of the old ID, which `PARTNER_ELSEWHERE` refuses
    first, since a listed node's cx edges hold the child.
    """
    cg, sv = graph
    children = np.sort(cg.get_children(above(cg, sv["o1"])))
    chunk = cg.get_chunk_id(layer=3, x=0, y=0, z=0)
    found = _replacement(cg, sv["o1"], children[:-1], chunk)
    assert found == [Finding(Damage.REPLACEMENT, 2, [children[-1]])]


def test_replacement_finds_a_new_id_listing_nothing(graph):
    """A new ID listing nothing is found beside the old ID's children it leaves out."""
    cg, sv = graph
    children = np.sort(cg.get_children(above(cg, sv["o1"])))
    chunk = cg.get_chunk_id(layer=3, x=0, y=0, z=0)
    found = _replacement(cg, sv["o1"], types.empty_1d, chunk)
    upper = [one for one in found if one.layer == 3]
    assert len(upper) == 1 and len(upper[0].nodes) == 1
    assert cg.get_chunk_ids_from_node_ids(upper[0].nodes)[0] == chunk
    assert Finding(Damage.REPLACEMENT, 2, children) in found


def test_replacement_finds_a_new_root_that_is_no_new_id(graph):
    """A new root that is a stored root, `z`'s: it is found, and nothing else is."""
    cg, sv = graph
    children = cg.get_children(above(cg, sv["o1"]))
    chunk = cg.get_chunk_id(layer=3, x=0, y=0, z=0)
    other = cg.get_root(sv["z"])
    found = _replacement(cg, sv["o1"], children, chunk, also=(other,))
    assert found == [Finding(Damage.REPLACEMENT, LAYERS, [other])]


def test_replacement_finds_a_child_listed_twice(graph):
    """A new ID listing a child of the old ID twice, which `LISTED_TWICE` refuses first."""
    cg, sv = graph
    children = cg.get_children(above(cg, sv["o1"]))
    listed = np.append(children, children[0]).astype(np.uint64)
    chunk = cg.get_chunk_id(layer=3, x=0, y=0, z=0)
    found = _replacement(cg, sv["o1"], listed, chunk)
    assert found == [Finding(Damage.REPLACEMENT, 2, [children[0]])]


def test_replacement_finds_children_outside_their_parent_s_chunk(graph):
    """
    A new ID minted in a chunk that does not hold its children, which `PLACEMENT`
    refuses first.
    """
    cg, sv = graph
    children = cg.get_children(above(cg, sv["o1"]))
    chunk = cg.get_chunk_id(layer=3, x=1, y=0, z=0)
    found = _replacement(cg, sv["o1"], children, chunk)
    assert found == [Finding(Damage.REPLACEMENT, 2, np.sort(children))]


def test_replacement_finds_a_child_another_parent_holds(graph):
    """
    A child the old ID still lists whose stored parent is another node, listed by the
    new ID: the `KEPT_SIBLING` assert refuses it first.
    """
    cg, sv = graph
    children = cg.get_children(above(cg, sv["o1"]))
    taken = cg.get_parent(sv["t"])
    write_cell(cg, taken, _PARENT, cg.get_root(sv["z"]))
    chunk = cg.get_chunk_id(layer=3, x=0, y=0, z=0)
    found = _replacement(cg, sv["o1"], children, chunk)
    assert found == [Finding(Damage.REPLACEMENT, 2, [taken])]


def test_replacement_owes_a_rehomed_child_to_its_live_lister(graph):
    """
    A child the old ID lists whose parent cell points to a node no tree holds: once a
    repair corrects its parent to the old ID, a new ID must list it, and may.
    """
    cg, sv = graph
    node = above(cg, sv["o1"])
    children = cg.get_children(node)
    child = cg.get_parent(sv["t"])
    chunk = cg.get_chunk_id(layer=3, x=0, y=0, z=0)
    write_cell(cg, child, _PARENT, cg.id_client.create_node_ids(chunk, size=1)[0])
    moved = {child: node}
    unowed = _replacement(cg, sv["o1"], children, chunk)
    assert unowed == [Finding(Damage.REPLACEMENT, 2, [child])]
    assert _replacement(cg, sv["o1"], children, chunk, parents=moved) == []
    kept = children[children != child]
    found = _replacement(cg, sv["o1"], kept, chunk, parents=moved)
    assert found == [Finding(Damage.REPLACEMENT, 2, [child])]


def test_replacement_owes_no_child_a_repair_dropped(graph):
    """
    A child a repair corrects out of the old ID's children is owed to no new ID; a
    correction of another old ID's children waives nothing, and another child left
    unlisted still fails.
    """
    cg, sv = graph
    node, root = above(cg, sv["o1"]), cg.get_root(sv["o1"])
    children = np.sort(cg.get_children(node))
    chunk = cg.get_chunk_id(layer=3, x=0, y=0, z=0)
    dropped = {node: children[:-1]}
    assert _replacement(cg, sv["o1"], children[:-1], chunk, children=dropped) == []
    elsewhere = {root: cg.get_children(root)[cg.get_children(root) != node]}
    found = _replacement(cg, sv["o1"], children[:-1], chunk, children=elsewhere)
    assert found == [Finding(Damage.REPLACEMENT, 2, [children[-1]])]
    found = _replacement(cg, sv["o1"], children[:-2], chunk, children=dropped)
    assert found == [Finding(Damage.REPLACEMENT, 2, [children[-2]])]


@pytest.mark.timeout(120)
def test_a_lineage_leaving_out_a_former_root_fails_root_lineage(
    graph, met, monkeypatch, first_run_only
):
    """A merge of two objects whose lineage has one of the two roots: `ROOT_LINEAGE`."""
    cg, sv = graph
    former = edits.CreateParentNodes.former_roots
    monkeypatch.setattr(
        edits.CreateParentNodes, "former_roots", lambda self: former(self)[1:]
    )
    with pytest.raises(RuntimeError, match=Damage.ROOT_LINEAGE.name):
        cg.add_edges("user", [sv["o1"], sv["z"]], affinities=[0.3])
    assert Damage.ROOT_LINEAGE in _kinds(met)
    assert cg.get_root(sv["o1"]) != cg.get_root(sv["z"])


@pytest.mark.timeout(120)
def test_a_written_cx_edge_naming_an_old_id_alone_fails_cross_edge_write(
    graph, met, monkeypatch, first_run_only
):
    """
    A split whose rewrite of `p`'s level 2 node, a partner, is set back to hold the
    old level 2 ID of `o1` in place of every new ID, so its cx edges hold the old ID
    alone: `CROSS_EDGE_WRITE`.
    """
    cg, sv = graph
    partner, o1 = int(cg.get_parent(sv["p"])), sv["o1"]
    old = int(cg.get_parent(o1))
    checked = edits._checked

    def named_old(graph_, create_parents, new_roots, *, check) -> None:
        cells = graph_.get_cross_chunk_edges([partner])[partner]
        edges = cells[2].copy()
        edges[np.isin(edges[:, 1], cache.new_nodes(graph_)), 1] = old
        edges = np.unique(edges, axis=0)
        # pylint: disable=protected-access
        time_stamp = create_parents._time_stamp
        cache.set_cross_edges(
            graph_, partner, {**cells, 2: edges}, time_stamp=time_stamp, layers={2}
        )
        checked(graph_, create_parents, new_roots, check=check)

    monkeypatch.setattr(edits, "_checked", named_old)
    with pytest.raises(RuntimeError, match=Damage.CROSS_EDGE_WRITE.name):
        _split(cg, o1, sv["o2"])
    assert Damage.CROSS_EDGE_WRITE in _kinds(met)


def _cx_edges_written(
    cg,
    node: int,
    partners: list[int],
    new_ids: list[int],
    old_ids: list[int],
    layer: int = 2,
    rebuilt: bool = False,
) -> list[Finding]:
    """
    The findings of `cx_edges_written` for an edit whose new IDs are `new_ids`, each
    listing nothing, and whose old IDs are `old_ids`, writing `node`'s cx edges of
    `layer` to `partners`; with `rebuilt`, written before `run`, as the level 2
    rebuild writes.
    """
    time_stamp = get_valid_timestamp(None)
    with cache.edit_scope(cg):
        for new_id in new_ids:
            cache.set_children(cg, new_id, types.empty_1d, time_stamp=time_stamp)
        held = np.array(partners, dtype=np.uint64)
        edges = np.column_stack([np.full(held.size, node, dtype=np.uint64), held])
        cache.set_cross_edges(
            cg, node, {layer: edges}, time_stamp=time_stamp, layers={layer}
        )
        edit = EditFacts(
            parent_ts=None,
            time_stamp=time_stamp,
            joins_roots=False,
            replaced=np.array(old_ids, dtype=np.uint64),
            new_roots=types.empty_1d,
            former_roots=types.empty_1d,
            removed=types.empty_2d,
            before_run=cache.written_rows(cg) if rebuilt else {},
        )
        return writes.cx_edges_written(cg, edit, check.write_set(cg, edit.before_run))


def test_cx_edges_written_finds_a_new_id_naming_an_old_id(graph):
    """A new ID above level 2 whose cx edges hold an old ID, beside another new ID."""
    cg, sv = graph
    chunk = cg.get_chunk_id(layer=3, x=0, y=0, z=0)
    node, new_id = cg.id_client.create_node_ids(chunk, size=2)
    old = int(above(cg, sv["z"]))
    found = _cx_edges_written(cg, node, [old, new_id], [node, new_id], [old], layer=3)
    assert found == [Finding(Damage.CROSS_EDGE_WRITE, 3, [node, old])]


def test_cx_edges_written_passes_a_new_level_2_id_s_cell_written_before_run(graph):
    """
    A new level 2 ID's cx edges holding an old ID beside another new ID, written before
    `run`, as the level 2 rebuild writes them, and left unchanged: no finding.
    """
    cg, sv = graph
    chunk = cg.get_chunk_id(layer=2, x=0, y=0, z=0)
    node, new_id = cg.id_client.create_node_ids(chunk, size=2)
    old = int(cg.get_parent(sv["p"]))
    found = _cx_edges_written(
        cg, node, [old, new_id], [node, new_id], [old], rebuilt=True
    )
    assert found == []


@pytest.mark.timeout(180)
def test_a_new_level_2_id_s_cx_edges_run_restates_are_judged(
    graph, met, monkeypatch, first_run_only
):
    """
    A merge of `p` with `z` whose `run` ends by restating the new level 2 ID over `p`, a
    cell the level 2 rebuild wrote, with `z`'s old level 2 ID in place of its new one:
    the cell is judged, `CROSS_EDGE_WRITE`.
    """
    cg, sv = graph
    p, z = sv["p"], sv["z"]
    old_z = int(cg.get_parent(z))
    run, set_back = edits.CreateParentNodes.run, []

    def set_back_z(self):
        new_roots = run(self)
        node = self.cg.get_parent(p)
        cells = self.cg.get_cross_chunk_edges([node])[node]
        layer_edges = cells[2].copy()
        layer_edges[layer_edges[:, 1] == self.cg.get_parent(z), 1] = old_z
        cells = {**cells, 2: layer_edges}
        edits.set_cross_edges(self.cg, node, cells, time_stamp=self._time_stamp)
        set_back.append(int(node))
        return new_roots

    monkeypatch.setattr(edits.CreateParentNodes, "run", set_back_z)
    with pytest.raises(RuntimeError, match=Damage.CROSS_EDGE_WRITE.name):
        cg.add_edges("user", [p, z], affinities=[0.3])
    assert set_back
    assert Finding(Damage.CROSS_EDGE_WRITE, 2, [set_back[0], old_z]) in met.findings
    assert cg.get_root(p) != cg.get_root(z)


def test_cx_edges_written_passes_a_partner_naming_an_old_id_beside_a_new_id(graph):
    """
    A partner's cx edges keep an old ID beside a new ID, as a partner may keep a
    stale cx partner until a later edit resolves it: no finding.
    """
    cg, sv = graph
    chunk = cg.get_chunk_id(layer=2, x=0, y=0, z=0)
    (new_id,) = cg.id_client.create_node_ids(chunk, size=1)
    partner, old = int(cg.get_parent(sv["q"])), int(cg.get_parent(sv["p"]))
    assert _cx_edges_written(cg, partner, [old, new_id], [new_id], [old]) == []


@pytest.mark.timeout(120)
def test_a_cx_edge_the_level_2_rebuild_keeps_for_a_removed_edge_is_dropped(
    gen_graph, met, monkeypatch
):
    """
    A split of `a` from `b`, a cross edge, whose level 2 step keeps the edge: the new
    level 2 IDs' cx edges rest on the removed edge alone, so the strict first run's
    layer 2 pass fails on them, and the retry's rebuild, which takes the removed pair
    out, lands the split with `a` and `b` under two roots.
    """
    supervoxels = {"a": SV(), "b": SV(x=1)}
    cg, sv = build_graph(gen_graph, LAYERS, supervoxels, [("a", "b", 0.5)])
    _unfiltered(monkeypatch)
    _split(cg, sv["a"], sv["b"])
    assert {found.kind for found in met.findings} == {Damage.NO_SUPERVOXEL_EDGE}
    assert cg.get_root(sv["a"]) != cg.get_root(sv["b"])


@pytest.mark.timeout(120)
def test_no_edit_calls_sanity_check(graph, monkeypatch):
    """A split and a merge, each passing, never call `sanity_check`."""
    cg, sv = graph
    called = []
    monkeypatch.setattr(debug_utils, "sanity_check", lambda *args: called.append(args))
    monkeypatch.setattr(
        edits, "sanity_check", lambda *args: called.append(args), raising=False
    )
    _split(cg, sv["o1"], sv["o2"])
    cg.add_edges("user", [sv["o1"], sv["z"]], affinities=[0.3])
    assert not called
    assert cg.get_root(sv["o1"]) == cg.get_root(sv["z"]) != cg.get_root(sv["o2"])
