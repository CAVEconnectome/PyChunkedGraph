"""What a build stores: each tree asked, its nodes, its edges across chunks, no more."""

from math import inf

import numpy as np
import pytest

from ..helpers import SV, build_graph, create_chunk, fake_timestamp, label, spy
from ...graph import serializers
from ...ingest.create import parent_layer
from ...ingest.create.parent_layer import add_parent_chunk


@pytest.mark.timeout(30)
@pytest.mark.parametrize(
    "n_layers, places, edges, level_2, others",
    [
        # ┌─────┐
        # │  a  │
        # └─────┘
        (2, {"a": SV()}, [], ["a"], 4),
        # ┌─────┐
        # │ a━A │
        # └─────┘
        (2, {"a": SV(), "A": SV(seg=1)}, [("a", "A", 0.5)], ["aA"], 4),
        # ┌─────┬─────┐
        # │  a━━┿━━b  │
        # └─────┴─────┘
        (3, {"a": SV(), "b": SV(x=1)}, [("a", "b", inf)], ["a", "b"], 7),
        # ┌─────┬─────┐
        # │ A━a━┿━━b  │
        # └─────┴─────┘
        (
            3,
            {"a": SV(), "A": SV(seg=1), "b": SV(x=1)},
            [("a", "A", 0.5), ("a", "b", inf)],
            ["aA", "b"],
            7,
        ),
    ],
)
def test_one_object_is_one_tree_and_nothing_else_is_stored(
    gen_graph, n_layers, places, edges, level_2, others
):
    """But `others`, the rows of counters, of the meta and of the version."""
    cg, sv = build_graph(gen_graph, n_layers, places, edges)
    crossing = [(sv[a], sv[b]) for a, b, affinity in edges if affinity == inf]
    crossing += [pair[::-1] for pair in crossing]
    nodes = [label(cg, SV(x=x, seg=1), layer=2) for x in range(len(level_2))]
    for node, names in zip(nodes, level_2):
        own = [sv[name] for name in names]
        assert cg.get_parents(own).tolist() == [node] * len(own)
        assert sorted(cg.get_children(node)) == sorted(own)
        held = cg.get_atomic_cross_edges([node])[node]
        stored = [tuple(pair) for pairs in held.values() for pair in pairs]
        assert stored == [pair for pair in crossing if pair[0] in own]
        assert set(held) <= {2}

    (root,) = set(cg.get_roots(list(sv.values())))
    assert cg.get_chunk_layer(root) == n_layers
    assert root in nodes or sorted(cg.get_children(root)) == nodes

    rows = cg.client.read_all_rows()
    rows.consume_all()
    stored = {key for key in rows.rows if key.isdigit()}
    every = {*sv.values(), *nodes, root}
    assert stored == {serializers.serialize_uint64(node) for node in every}
    assert len(rows.rows) == len(every) + others


@pytest.mark.timeout(120)
def test_two_far_ends_of_a_volume_are_two_roots_at_the_top(gen_graph):
    places = {"a": SV(), "z": SV(x=7, y=7, z=7)}
    cg, sv = build_graph(gen_graph, 5, places)
    roots = cg.get_roots(list(sv.values()))
    assert len(set(roots)) == 2 and cg.get_chunk_layers(roots).tolist() == [5, 5]


@pytest.mark.timeout(30)
def test_the_rows_of_a_chunk_of_many_nodes_go_out_in_several_writes(
    gen_graph, monkeypatch
):
    """Here once there is more than one: a node's own and its child's."""
    cg = gen_graph(n_layers=3)
    ts, svs = fake_timestamp(), [label(cg, SV(seg=at)) for at in (1, 2, 3)]
    create_chunk(cg, vertices=svs, timestamp=ts)
    monkeypatch.setattr(parent_layer, "ROWS_HELD", 1)
    written = []
    client = type(cg.client)
    spy(monkeypatch, client, "write", lambda _, rows, **__: written.append(len(rows)))
    add_parent_chunk(cg, 3, [0, 0, 0], time_stamp=ts, n_processes=1)
    assert written[:4] == [2, 2, 2, 0]
    assert len(set(cg.get_roots(svs))) == 3


@pytest.mark.timeout(30)
def test_a_parent_chunk_built_twice_leaves_one_tree_over_each_supervoxel(gen_graph):
    """
    None of the three is joined, so each has its root right over level 2, and the parent
    its level 2 node names is of the last build.

    ┌─────┬─────┐
    │ a A │  b  │
    └─────┴─────┘
    """
    cg = gen_graph(n_layers=4, atomic_chunk_bounds=np.array([4, 4, 4]))
    ts = fake_timestamp()
    a, other, b = (label(cg, one) for one in (SV(seg=1), SV(seg=2), SV(x=1, seg=1)))
    create_chunk(cg, vertices=[a, other], timestamp=ts)
    create_chunk(cg, vertices=[b], timestamp=ts)
    for layer in (3, 3, 4):
        add_parent_chunk(cg, layer, [0, 0, 0], time_stamp=ts, n_processes=1)

    chunks = [(2, 0), (2, 1), (3, 0), (4, 0)]
    chunks = [cg.get_chunk_id(layer=layer, x=x, y=0, z=0) for layer, x in chunks]
    assert [len(cg.range_read_chunk(chunk)) for chunk in chunks] == [2, 1, 0, 6]
    roots = cg.get_roots([a, other, b])
    assert len(set(roots)) == 3 and cg.get_chunk_layers(roots).tolist() == [4] * 3
    for sv, root in zip((a, other, b), roots):
        assert cg.get_children(root).tolist() == [cg.get_parent(sv)]
