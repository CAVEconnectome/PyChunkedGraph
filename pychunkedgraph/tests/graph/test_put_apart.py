"""
Where an edit's gate looks deep below the nodes the edit keeps: where the edit can leave
two of them further apart than it found them, as an edge there that no kept row holds is
then one between two objects. An edit that cuts can part any two; one that only joins
parts none, but where damage makes it. What goes against the tree below any others went
against the tree the edit found, and is left to the edit whose path meets it.
"""

import numpy as np
import pytest

from ..helpers import SV, above, build_graph, edges, partners, spy, write_cell
from ...graph import attributes
from ...graph.edits.repair import check
from ...graph.edits.repair.records import Damage, Finding
from .test_ahead import _merge
from .test_check import met
from .test_repair import _named, _split

pytestmark = [pytest.mark.usefixtures("no_dumps"), pytest.mark.timeout(180)]


def _two_arms(gen_graph, elsewhere: bool = False):
    """
    One object over level 2 chunks at z 15 of a seven layer graph, and `v` and `w`, two
    others:

               x=5    x=6    x=7  ║  x=8    x=9    x=10
        y=2    f1 ─── f2 ─── f    ║  g ──── g2 ─── g1
        y=3                  f0   ║  g0
        y=4           t ──── p ═══╬═ q
        y=6           v           ║  w

    `f`-`f0`, `f0`-`p`, `g`-`g0` and `g0`-`q` join too. Double lines cross at layer 5: a
    node of layer 5 holds each side, one of layer 6 both by `p`-`q` alone. The layer 4
    node over `f1` to `f0`, and the one over `g1` to `g0`, are kept by any edit at `p`,
    `q` or `t`, with the level 2 nodes of `f` and `g` two levels below them. With
    `elsewhere`, a row at z 16 joins `f1` and `g1` as well, at layer 6.
    """
    row = ["h5", "h6", "h7", "h8", "h9", "h10"] if elsewhere else []
    links = [*zip(row, row[1:]), *([("f1", "h5"), ("g1", "h10")] if row else [])]
    at = {
        "f1": (5, 2), "f2": (6, 2), "f": (7, 2), "f0": (7, 3), "p": (7, 4), "t": (6, 4),
        "g1": (10, 2), "g2": (9, 2), "g": (8, 2), "g0": (8, 3), "q": (8, 4),
        "v": (6, 6), "w": (8, 6),
    }  # fmt: skip
    pairs = [
        ("f1", "f2"), ("f2", "f"), ("f", "f0"), ("f0", "p"), ("p", "t"), ("p", "q"),
        ("g1", "g2"), ("g2", "g"), ("g", "g0"), ("g0", "q"),
    ]  # fmt: skip
    cg, sv = build_graph(
        gen_graph,
        n_layers=7,
        supervoxels={
            **{name: SV(x=x, y=y, z=15) for name, (x, y) in at.items()},
            **{name: SV(x=int(name[1:]), y=2, z=16) for name in row},
        },
        edges=[(one, other, 0.5) for one, other in [*pairs, *links]],
    )
    for name in ("f", "g"):
        kept = above(cg, sv[name])
        assert (
            cg.get_chunk_layer(kept) == 3
            and cg.get_chunk_layer(cg.get_parent(kept)) == 4
        )
    return cg, sv


def _forgotten(cg, sv) -> None:
    """Damage every node over the level 2 ones of `f0` and `p` that holds their edge, at
    layer 4: level 2 rows alone hold it, and nothing makes one parent of the two sides.
    """
    for name in ("f0", "p"):
        over = above(cg, sv[name])
        while cg.get_chunk_layer(over) < 5:
            assert partners(cg, over, 4)
            write_cell(cg, over, attributes.Connectivity.CrossChunkEdge[4], edges())
            over = cg.get_parent(over)


@pytest.mark.parametrize("elsewhere", [False, True], ids=["two objects", "one object"])
def test_an_edge_below_two_kept_nodes_a_split_parts_refuses_it(
    gen_graph, met, first_run_only, elsewhere
):
    """
    `f`'s level 2 node alone holds an edge to `g`'s, neither kept row above does: a split
    of `p` from `q` puts the two under two nodes at layer 6, of two objects or of one.
    """
    cg, sv = _two_arms(gen_graph, elsewhere)
    f, g = int(cg.get_parent(sv["f"])), int(cg.get_parent(sv["g"]))
    _named(cg, f, 5, g)
    with pytest.raises(RuntimeError, match="PARTNER_APART"):
        _split(cg, sv["p"], sv["q"])
    assert met.findings == [Finding(Damage.PARTNER_APART, 5, [f, g])]
    assert cg.get_root(sv["p"]) == cg.get_root(sv["q"])


def test_an_edge_below_two_kept_nodes_damage_makes_a_merge_part_refuses_it(
    gen_graph, met, first_run_only
):
    """
    A merge at `f1` keeps the nodes over `f0` and over `p`. As these have forgotten the
    edge between them, it leaves them under two nodes at layer 5, where one had both.
    """
    cg, sv = _two_arms(gen_graph, elsewhere=True)
    _forgotten(cg, sv)
    f0, p = int(cg.get_parent(sv["f0"])), int(cg.get_parent(sv["p"]))
    with pytest.raises(RuntimeError, match="PARTNER_APART"):
        _merge(cg, sv["f1"], sv["w"])
    ((kind, layer, nodes),) = [(one.kind, one.layer, one.nodes) for one in met.findings]
    assert (kind, layer) == (Damage.PARTNER_APART, 4)
    assert sorted(np.reshape(nodes, (-1, 2)).tolist()) == sorted([[f0, p], [p, f0]])
    assert cg.get_root(sv["f1"]) != cg.get_root(sv["w"])


def test_a_split_that_parts_two_kept_nodes_no_edge_joins_lands(gen_graph, met):
    cg, sv = _two_arms(gen_graph)
    _split(cg, sv["p"], sv["q"])
    assert met.findings == []
    assert cg.get_root(sv["f"]) == cg.get_root(sv["p"]) != cg.get_root(sv["q"])


def test_what_stood_so_before_is_left_to_the_edit_that_meets_it(
    gen_graph, met, first_run_only
):
    """`f`'s level 2 node holds an edge to `w`'s, of another object. A merge of `v` into
    `p` leaves both as they were; a split of `f0` from `p` makes the node over `f`'s anew.
    """
    cg, sv = _two_arms(gen_graph)
    f, w = int(cg.get_parent(sv["f"])), int(cg.get_parent(sv["w"]))
    _named(cg, f, 5, w)
    _merge(cg, sv["p"], sv["v"])
    assert met.findings == []
    assert cg.get_root(sv["v"]) == cg.get_root(sv["p"]) == cg.get_root(sv["f"])
    with pytest.raises(RuntimeError, match="have another parent"):
        _split(cg, sv["f0"], sv["p"])
    assert met.findings == [Finding(Damage.KEPT_PARTNER, 5, [w])]


@pytest.mark.parametrize(
    "edit, ends, damage, below",
    [
        (_merge, ("p", "w"), None, ""),
        (_merge, ("f1", "w"), None, "f2 f"),
        (_merge, ("f1", "w"), _forgotten, "f2 f g g2"),
        (_split, ("t", "p"), None, "f2 f g g2"),
        (_split, ("p", "q"), None, "f2 f g g2"),
    ],
    ids=[
        "a merge",
        "a merge beside them",
        "a merge damage makes part two",
        "a split at the end of an arm",
        "a split between the arms",
    ],
)
def test_the_gate_reads_deep_below_kept_nodes_where_the_edit_can_part_two(
    gen_graph, monkeypatch, edit, ends, damage, below
):
    """Of a level 2 node that no kept one lists it asks nothing in a merge, but where that
    parted two. The node over `f2` and `f` lists theirs, and a merge at `f1` keeps it.
    """
    cg, sv = _two_arms(gen_graph, elsewhere=damage is not None)
    if damage:
        damage(cg, sv)
    deep = {int(cg.get_parent(sv[name])): name for name in ("f2", "f", "g", "g2")}
    asked = set()
    spy(
        monkeypatch,
        check,
        "_read_level",
        lambda _, nodes, *__, **___: asked.update(nodes.tolist()),
    )
    try:
        edit(cg, *(sv[end] for end in ends))
    except RuntimeError:
        assert damage
    assert {deep[node] for node in asked & set(deep)} == set(below.split())
