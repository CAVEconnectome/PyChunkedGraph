"""
The level 2 nodes an edit publishes, `Result.new_lvl2_ids`, from which the mesh worker
climbs: every node the edit made that is meshed is one it passes, whether new level 2
nodes lie under it or only nodes the edit kept.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from ..helpers import SV, above, build_graph, edges, write_cell
from .test_repair import _kept_partner, _over_a_gap, _runs, _split
from .test_repair import applied, dumps  # pylint: disable=unused-import
from ...graph import attributes
from ...graph.cache import new_nodes
from ...graph.edits import edits
from ...meshing import remesh

_TOP = 3


@pytest.fixture
def made(monkeypatch) -> list[set[int]]:
    """The nodes each edit from now on creates, by the IDs it writes them under."""
    found, pending_rows = [], edits.pending_rows

    def noted(cg, *args):
        found.append(set(new_nodes(cg).tolist()))
        return pending_rows(cg, *args)

    monkeypatch.setattr(edits, "pending_rows", noted)
    return found


@pytest.fixture
def worker(monkeypatch, tmp_path) -> SimpleNamespace:
    """The mesh worker's remesh of an edit, the nodes it comes to noted and none meshed:
    `meshed(cg, level2, top)` are those up to layer `top`."""
    nodes = set()

    def read(_, asked) -> dict[np.uint64, remesh._Made]:
        nodes.update(map(int, asked))
        return {}

    monkeypatch.setattr(remesh, "_read", read)
    monkeypatch.setattr(remesh, "_by_edits", lambda *_: {})
    nothing = SimpleNamespace(edited=lambda _: {})
    monkeypatch.setattr(remesh, "NodeMeshReader", lambda _: nothing)
    monkeypatch.setattr(remesh, "_stitch", lambda *_: {})

    def meshed(cg, level2, top=_TOP) -> set[int]:
        nodes.clear()
        remesh.remeshing(cg, level2, tmp_path.as_uri(), stop_layer=top)
        return set(nodes)

    return SimpleNamespace(meshed=meshed)


@pytest.fixture
def with_mesh(monkeypatch):
    """Gives a graph a mesh up to layer `top`, for this test alone: graphs made in one
    process can share the dict their settings live in."""
    return lambda cg, top=_TOP: monkeypatch.setitem(
        cg.meta.custom_data, "mesh", {"max_layer": top}
    )


def _of_layer(cg, nodes: set[int], *layers: int) -> set[int]:
    return {node for node in nodes if cg.get_chunk_layer(np.uint64(node)) in layers}


@pytest.mark.timeout(180)
@pytest.mark.parametrize("mesh", [True, False], ids=["mesh", "no mesh"])
def test_a_repaired_edit_publishes_a_way_to_every_node_it_made(
    gen_graph, applied, made, worker, with_mesh, mesh
):
    """
    The retry replaces the layer 3 node over `a0` and `a`, and the one over `c` in the
    other object, over the level 2 nodes each keeps: no new level 2 node lies under
    either. On a graph with no mesh the new level 2 nodes are published alone.
    """
    cg, sv = _over_a_gap(gen_graph, wide="node")
    if mesh:
        with_mesh(cg)
    _kept_partner(cg, sv["a"], sv["c"])
    del applied[:], made[:]
    published = _split(cg, sv["b"], sv["b1"]).new_lvl2_ids.tolist()
    assert _runs(applied) == ["strict", "retry"]
    alone = {int(above(cg, sv["a"])), int(above(cg, sv["c"]))}
    fresh = _of_layer(cg, made[-1], 2)
    assert alone <= made[-1] and not alone & worker.meshed(cg, sorted(fresh))
    if mesh:
        assert len(published) == len(fresh) + len(alone)
        assert _of_layer(cg, made[-1], 2, _TOP) <= worker.meshed(cg, published)
    else:
        assert sorted(published) == sorted(fresh)


@pytest.mark.timeout(120)
@pytest.mark.parametrize("top", [3, 4], ids=["over level 2", "over layer 3"])
def test_an_edit_that_leaves_a_kept_child_alone_publishes_a_way_to_its_new_parent(
    gen_graph, made, worker, with_mesh, top
):
    """
    A stored node at layer `top` lists `a`'s node below it and `d`'s, which nothing joins
    there: a split inside `a`'s level 2 node leaves `d`'s, kept, alone under a new
    parent. With `top` 4 those two are at layer 3, each over two level 2 nodes.

        with `top` 4 alone
        a0 ───────────── a━a1 ┅┅┅┅┅┅ b
        d0 ───────────── d ┅┅┅┅┅┅┅┅┅ b
    """
    x = {3: 1, 4: 3}[top]
    supervoxels = {"a": SV(x=x), "a1": SV(x=x, seg=1), "d": SV(x=x, seg=2)}
    supervoxels["b"] = SV(x=x + 1)
    joined = [("a", "a1", 0.5), ("a", "b", 0.5), ("d", "b", 0.5)]
    if top == 4:
        supervoxels |= {"a0": SV(x=2), "d0": SV(x=2, seg=1)}
        joined += [("a0", "a", 0.5), ("d0", "d", 0.5)]
    cg, sv = build_graph(
        gen_graph, n_layers=top + 1, supervoxels=supervoxels, edges=joined
    )
    with_mesh(cg, top)

    def over(name, layer):
        return cg.get_root(sv[name], stop_layer=layer, ceil=False)

    parent, partner, root = over("a", top), over("b", top), cg.get_root(sv["a"])
    kept, level2 = over("d", top - 1), cg.get_parent(sv["b"])
    child, cx = attributes.Hierarchy.Child, attributes.Connectivity.CrossChunkEdge
    write_cell(cg, parent, child, np.array([over("a", top - 1), kept]))
    write_cell(cg, kept, attributes.Hierarchy.Parent, parent)
    write_cell(cg, root, child, np.array([parent, partner]))
    for node in (level2, partner):
        write_cell(cg, node, cx[top], edges([node, parent]))
    del made[:]
    published = _split(cg, sv["a"], sv["a1"]).new_lvl2_ids.tolist()
    alone = over("d", top)
    assert cg.get_chunk_layer(alone) == top and int(alone) in made[-1]
    assert cg.get_children(alone).tolist() == [kept]
    (way,) = set(published) - _of_layer(cg, made[-1], 2)
    assert cg.get_root(np.uint64(way), stop_layer=top - 1, ceil=False) == kept
    new = _of_layer(cg, made[-1], *range(2, top + 1))
    assert new <= worker.meshed(cg, published, top)


@pytest.mark.timeout(120)
def test_an_edit_over_new_level_2_nodes_alone_publishes_them(
    gen_graph, made, worker, with_mesh
):
    """A merge, then a split, of a graph that has a mesh: a kept level 2 node published
    beside the new ones, meshed again for nothing."""
    cg, sv = _over_a_gap(gen_graph, wide="node")
    with_mesh(cg)
    for edit in (
        lambda: cg.add_edges("user", [sv["a"], sv["d"]], affinities=[0.3]),
        lambda: _split(cg, sv["b"], sv["b1"]),
    ):
        del made[:]
        published = edit().new_lvl2_ids.tolist()
        assert set(published) == _of_layer(cg, made[-1], 2)
        assert _of_layer(cg, made[-1], 2, _TOP) <= worker.meshed(cg, published)


@pytest.mark.timeout(120)
def test_an_edit_that_makes_no_node_at_a_layer_publishes_its_level_2_nodes(
    gen_graph, made, with_mesh
):
    """
    A merge of two supervoxels whose chunks meet at the top alone, in a graph with a mesh
    up to layer 4: each new level 2 node's parent is at layer 4, and layer 3 gets none.
    """
    cg, sv = build_graph(
        gen_graph, n_layers=5, supervoxels={"a": SV(x=3), "b": SV(x=4)}
    )
    with_mesh(cg, 4)
    published = cg.add_edges("user", [sv["a"], sv["b"]], affinities=[0.3]).new_lvl2_ids
    layers = cg.get_chunk_layers(np.array(sorted(made[-1]), dtype=np.uint64))
    assert sorted(layers.tolist()) == [2, 2, 4, 4, 5]
    assert set(published.tolist()) == _of_layer(cg, made[-1], 2)
