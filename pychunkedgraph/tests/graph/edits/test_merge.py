from datetime import datetime, timezone
from math import inf
from warnings import warn

import numpy as np
import pytest

from ...helpers import SV, build_graph, assert_graph_unchanged, partners
from ....graph import attributes


class TestGraphMerge:
    @pytest.mark.timeout(30)
    def test_merge_pair_same_chunk(self, gen_graph):
        """
        Add edge between existing RG supervoxels 1 and 2 (same chunk)
        Expected: Same (new) parent for RG 1 and 2 on Layer two
        ┌─────┐      ┌─────┐
        │  A¹ │      │  A¹ │
        │ 1 2 │  =>  │ 1━2 │
        │     │      │     │
        └─────┘      └─────┘
        """

        cg, sv = build_graph(
            gen_graph,
            n_layers=2,
            atomic_chunk_bounds=np.array([1, 1, 1]),
            supervoxels={"a0": SV(), "a1": SV(seg=1)},
        )

        # Merge
        new_root_ids = cg.add_edges(
            "Jane Doe",
            [sv["a1"], sv["a0"]],
            affinities=[0.3],
        ).new_root_ids

        assert len(new_root_ids) == 1
        new_root_id = new_root_ids[0]

        # Check
        assert cg.get_parent(sv["a0"]) == new_root_id
        assert cg.get_parent(sv["a1"]) == new_root_id
        leaves = np.unique(cg.get_subgraph([new_root_id], leaves_only=True))
        assert len(leaves) == 2
        assert sv["a0"] in leaves
        assert sv["a1"] in leaves

    @pytest.mark.timeout(30)
    def test_two_pairs_of_one_chunk_are_both_kept_as_fake_edges(self, gen_graph):
        """A chunk keeps its fake edges in one cell, and an edit writes at one time: one
        of the two still joins the objects once the other is cut."""
        names = ("a0", "a1", "b0", "b1")
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={name: SV(seg=at) for at, name in enumerate(names)},
            edges=[("a0", "a1", 0.5), ("b0", "b1", 0.5)],
        )
        pairs = [[int(sv["a0"]), int(sv["b0"])], [int(sv["a1"]), int(sv["b1"])]]
        (root,) = cg.add_edges("Jane Doe", pairs, affinities=[0.3, 0.3]).new_root_ids
        stored = cg.client.read_nodes(
            node_ids=cg.get_chunk_ids_from_node_ids([cg.get_parent(sv["a0"])]),
            properties=attributes.Connectivity.FakeEdges,
            fake_edges=True,
        )
        ((newest, *_),) = stored.values()
        assert sorted(map(sorted, newest.value.tolist())) == sorted(map(sorted, pairs))
        assert set(cg.get_roots(list(sv.values()))) == {root}

    @pytest.mark.timeout(30)
    @pytest.mark.parametrize("far", ["a3", "b1"])
    def test_two_merges_of_one_time_both_keep_their_edge(
        self, gen_graph, monkeypatch, far
    ):
        """Edits of different objects can lock them in one millisecond, and storage keeps
        one cell a time: with its edge lost, a merge comes apart at the next cut there.
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={
                **{f"a{at}": SV(seg=at) for at in range(4)},
                **{f"b{at}": SV(x=1, seg=at) for at in range(2)},
            },
            edges=[("a0", "b0", 0.5)],
        )
        when = datetime.now(timezone.utc).replace(microsecond=0)
        with monkeypatch.context() as patch:
            asked = "get_consolidated_lock_timestamp"
            patch.setattr(type(cg.client), asked, lambda *_: when)
            for pair in (["a1", "a0"], ["a2", far]):
                cg.add_edges("Jane Doe", [sv[name] for name in pair], affinities=[0.3])
        stored = cg.get_edges_from_edits(
            np.unique(cg.get_chunk_ids_from_node_ids(cg.get_parents(list(sv.values()))))
        )
        held = [
            set(map(frozenset, edges.get_pairs().tolist())) for edges in stored.values()
        ]
        first, second = (
            frozenset([int(sv[a]), int(sv[b])]) for a, b in (("a0", "a1"), ("a2", far))
        )
        assert held == [{first, second}] + ([{second}] if far == "b1" else [])
        cg.remove_edges(
            "Jane Doe", source_ids=sv["a0"], sink_ids=sv["b0"], mincut=False
        )
        roots = cg.get_roots([sv[name] for name in ("a0", "a1", "b0")]).tolist()
        assert roots[0] == roots[1] != roots[2]

    @pytest.mark.timeout(30)
    def test_merge_pair_neighboring_chunks(self, gen_graph):
        """
        Add edge between existing RG supervoxels 1 and 2 (neighboring chunks)
        ┌─────┬─────┐      ┌─────┬─────┐
        │  A¹ │  B¹ │      │  A¹ │  B¹ │
        │  1  │  2  │  =>  │  1━━┿━━2  │
        │     │     │      │     │     │
        └─────┴─────┘      └─────┴─────┘
        """

        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a0": SV(), "b": SV(x=1)},
        )

        # Merge
        new_root_ids = cg.add_edges(
            "Jane Doe",
            [sv["b"], sv["a0"]],
            affinities=0.3,
        ).new_root_ids

        assert len(new_root_ids) == 1
        new_root_id = new_root_ids[0]

        # Check
        assert cg.get_root(sv["a0"]) == new_root_id
        assert cg.get_root(sv["b"]) == new_root_id
        leaves = np.unique(cg.get_subgraph([new_root_id], leaves_only=True))
        assert len(leaves) == 2
        assert sv["a0"] in leaves
        assert sv["b"] in leaves

    @pytest.mark.timeout(120)
    def test_merge_pair_disconnected_chunks(self, gen_graph):
        """
        Add edge between existing RG supervoxels 1 and 2 (disconnected chunks)
        ┌─────┐     ┌─────┐      ┌─────┐     ┌─────┐
        │  A¹ │ ... │  Z¹ │      │  A¹ │ ... │  Z¹ │
        │  1  │     │  2  │  =>  │  1━━┿━━━━━┿━━2  │
        │     │     │     │      │     │     │     │
        └─────┘     └─────┘      └─────┘     └─────┘
        """

        cg, sv = build_graph(
            gen_graph,
            n_layers=5,
            supervoxels={"a0": SV(), "z": SV(x=7, y=7, z=7)},
        )

        # Merge
        result = cg.add_edges(
            "Jane Doe",
            [sv["z"], sv["a0"]],
            affinities=[0.3],
        )
        new_root_ids, lvl2_node_ids = result.new_root_ids, result.new_lvl2_ids

        u_layers = np.unique(cg.get_chunk_layers(lvl2_node_ids))
        assert len(u_layers) == 1
        assert u_layers[0] == 2

        assert len(new_root_ids) == 1
        new_root_id = new_root_ids[0]

        # Check
        assert cg.get_root(sv["a0"]) == new_root_id
        assert cg.get_root(sv["z"]) == new_root_id
        leaves = np.unique(cg.get_subgraph(new_root_id, leaves_only=True))
        assert len(leaves) == 2
        assert sv["a0"] in leaves
        assert sv["z"] in leaves

    @pytest.mark.timeout(30)
    def test_merge_pair_already_connected(self, gen_graph):
        """
        Add edge between already connected RG supervoxels 1 and 2 (same chunk).
        Expected: No change
        ┌─────┐      ┌─────┐
        │  A¹ │      │  A¹ │
        │ 1━2 │  =>  │ 1━2 │
        │     │      │     │
        └─────┘      └─────┘
        """

        cg, sv = build_graph(
            gen_graph,
            n_layers=2,
            supervoxels={"a0": SV(), "a1": SV(seg=1)},
            edges=[("a0", "a1", 0.5)],
        )

        res_old = cg.client.read_all_rows()
        res_old.consume_all()

        # Merge
        with pytest.raises(Exception):
            cg.add_edges(
                "Jane Doe",
                [sv["a1"], sv["a0"]],
            )
        res_new = cg.client.read_all_rows()
        res_new.consume_all()
        # Beside its log row, below every node's, and the row that counted it.
        rows = {
            key: row
            for key, row in res_new.rows.items()
            if not key.startswith((attributes.OperationLogs.key, b"0000"))
        }

        # Check
        if res_old.rows != rows:
            warn(
                "Rows were modified when merging a pair of already connected supervoxels. "
                "While probably not an error, it is an unnecessary operation."
            )

    @pytest.mark.timeout(30)
    def test_merge_triple_chain_to_full_circle_same_chunk(self, gen_graph):
        """
        Add edge between indirectly connected RG supervoxels 1 and 2 (same chunk)
        ┌─────┐      ┌─────┐
        │  A¹ │      │  A¹ │
        │ 1 2 │  =>  │ 1━2 │
        │ ┗3┛ │      │ ┗3┛ │
        └─────┘      └─────┘
        """

        cg, sv = build_graph(
            gen_graph,
            n_layers=2,
            supervoxels={"a0": SV(), "a1": SV(seg=1), "a2": SV(seg=2)},
            edges=[
                ("a0", "a2", 0.5),
                ("a1", "a2", 0.5),
            ],
        )

        # Merge
        with pytest.raises(Exception):
            cg.add_edges(
                "Jane Doe",
                [sv["a1"], sv["a0"]],
                affinities=0.3,
            ).new_root_ids

    @pytest.mark.timeout(30)
    def test_merge_triple_chain_to_full_circle_neighboring_chunks(self, gen_graph):
        """
        Add edge between indirectly connected RG supervoxels 1 and 2 (neighboring chunks)
        ┌─────┬─────┐      ┌─────┬─────┐
        │  A¹ │  B¹ │      │  A¹ │  B¹ │
        │  1  │  2  │  =>  │  1━━┿━━2  │
        │  ┗3━┿━━┛  │      │  ┗3━┿━━┛  │
        └─────┴─────┘      └─────┴─────┘
        """

        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a0": SV(), "a1": SV(seg=1), "b": SV(x=1)},
            edges=[
                ("a0", "a1", 0.5),
                ("a1", "b", inf),
            ],
        )

        # Merge
        with pytest.raises(Exception):
            cg.add_edges(
                "Jane Doe",
                [sv["b"], sv["a0"]],
                affinities=1.0,
            ).new_root_ids

    @pytest.mark.timeout(120)
    def test_merge_triple_chain_to_full_circle_disconnected_chunks(self, gen_graph):
        """
        Add edge between indirectly connected RG supervoxels 1 and 2 (disconnected chunks)
        ┌─────┐     ┌─────┐      ┌─────┐     ┌─────┐
        │  A¹ │ ... │  Z¹ │      │  A¹ │ ... │  Z¹ │
        │  1  │     │  2  │  =>  │  1━━┿━━━━━┿━━2  │
        │  ┗3━┿━━━━━┿━━┛  │      │  ┗3━┿━━━━━┿━━┛  │
        └─────┘     └─────┘      └─────┘     └─────┘
        """

        cg, sv = build_graph(
            gen_graph,
            n_layers=5,
            supervoxels={"a0": SV(), "a1": SV(seg=1), "z": SV(x=7, y=7, z=7)},
            edges=[
                ("a0", "a1", 0.5),
                ("a1", "z", inf),
            ],
        )

        # Merge
        new_root_ids = cg.add_edges(
            "Jane Doe",
            [sv["z"], sv["a0"]],
            affinities=1.0,
        ).new_root_ids

        assert len(new_root_ids) == 1
        new_root_id = new_root_ids[0]

        # Check
        assert cg.get_root(sv["a0"]) == new_root_id
        assert cg.get_root(sv["a1"]) == new_root_id
        assert cg.get_root(sv["z"]) == new_root_id
        leaves = np.unique(cg.get_subgraph(new_root_id, leaves_only=True))
        assert len(leaves) == 3
        assert sv["a0"] in leaves
        assert sv["a1"] in leaves
        assert sv["z"] in leaves

    @pytest.mark.timeout(30)
    def test_merge_same_node(self, gen_graph):
        """
        Try to add loop edge between RG supervoxel 1 and itself
        ┌─────┐
        │  A¹ │
        │  1  │  =>  Reject
        │     │
        └─────┘
        """

        cg, sv = build_graph(
            gen_graph,
            n_layers=2,
            supervoxels={"a0": SV()},
        )

        # Merge
        with assert_graph_unchanged(cg):
            with pytest.raises(Exception):
                cg.add_edges(
                    "Jane Doe",
                    [sv["a0"], sv["a0"]],
                )

    @pytest.mark.timeout(30)
    def test_merge_pair_abstract_nodes(self, gen_graph):
        """
        Try to add edge between RG supervoxel 1 and abstract node "2"
        => Reject
        """

        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a0": SV(), "b": SV(x=1)},
        )

        # Merge
        with assert_graph_unchanged(cg):
            with pytest.raises(Exception):
                cg.add_edges(
                    "Jane Doe",
                    [sv["a0"], cg.get_node_id(np.uint64(1), layer=2, x=1, y=0, z=0)],
                )

    @pytest.mark.timeout(30)
    def test_diagonal_connections(self, gen_graph):
        """
        ┌─────┬─────┐
        │  A¹ │  B¹ │
        │ 2 1━┿━━3  │
        │  /  │     │
        ┌─────┬─────┐
        │  |  │     │
        │  4━━┿━━5  │
        │  C¹ │  D¹ │
        └─────┴─────┘
        """

        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={
                "a0": SV(),
                "a1": SV(seg=1),
                "b": SV(x=1),
                "c": SV(y=1),
                "d": SV(x=1, y=1),
            },
            edges=[
                ("a0", "b", inf),
                ("a0", "c", inf),
                ("c", "d", inf),
            ],
        )

        rr = cg.range_read_chunk(chunk_id=cg.get_chunk_id(layer=3, x=0, y=0, z=0))
        root_ids_t0 = list(rr.keys())

        assert len(root_ids_t0) == 2

        child_ids = []
        for root_id in root_ids_t0:
            child_ids.extend(cg.get_subgraph(root_id, leaves_only=True))

        new_roots = cg.add_edges(
            "Jane Doe",
            [sv["a0"], sv["a1"]],
            affinities=[0.5],
        ).new_root_ids

        root_ids = []
        for child_id in child_ids:
            root_ids.append(cg.get_root(child_id))

        assert len(np.unique(root_ids)) == 1

        root_id = root_ids[0]
        assert root_id == new_roots[0]

    @pytest.mark.timeout(240)
    def test_cross_edges(self, gen_graph):
        cg, sv = build_graph(
            gen_graph,
            n_layers=5,
            supervoxels={
                "a0": SV(),
                "a1": SV(seg=1),
                "b0": SV(x=1),
                "b1": SV(x=1, seg=1),
                "c": SV(x=2),
            },
            edges=[
                ("a1", "b0", inf),
                ("a0", "a1", inf),
                ("b0", "b1", inf),
            ],
        )

        new_roots = cg.add_edges(
            "Jane Doe",
            [sv["b0"], sv["c"]],
            affinities=0.9,
        ).new_root_ids

        assert len(new_roots) == 1


class TestGraphMergeSkipConnections:
    """Tests for skip connection behavior during merge operations."""

    @pytest.mark.timeout(120)
    def test_merge_creates_skip_connection(self, gen_graph):
        """
        Merge two isolated nodes in a 5-layer graph. After merge, each
        component that has no sibling at its layer should get a skip-connection
        parent at a higher layer.

        ┌─────┐     ┌─────┐
        │  A¹ │     │  Z¹ │
        │  1  │     │  2  │
        └─────┘     └─────┘
        After merge: 1 and 2 are connected, hierarchy should skip
        intermediate empty layers.
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=5,
            supervoxels={"a0": SV(), "z": SV(x=7, y=7, z=7)},
        )

        # Before merge: verify both nodes have root at layer 5
        root1_pre = cg.get_root(sv["a0"])
        root2_pre = cg.get_root(sv["z"])
        assert root1_pre != root2_pre
        assert cg.get_chunk_layer(root1_pre) == 5
        assert cg.get_chunk_layer(root2_pre) == 5

        # Merge
        result = cg.add_edges(
            "Jane Doe",
            [sv["a0"], sv["z"]],
            affinities=[0.5],
        )
        new_root_ids = result.new_root_ids
        assert len(new_root_ids) == 1

        # After merge: single root, both supervoxels reachable
        new_root = new_root_ids[0]
        assert cg.get_root(sv["a0"]) == new_root
        assert cg.get_root(sv["z"]) == new_root
        assert cg.get_chunk_layer(new_root) == 5

    @pytest.mark.timeout(120)
    def test_merge_multi_layer_hierarchy_correctness(self, gen_graph):
        """
        After a merge across chunks, verify the full parent chain from
        each supervoxel to root is valid — every node has a parent at
        a higher layer, and the root is reachable.
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=5,
            supervoxels={"a0": SV(), "z": SV(x=7, y=7, z=7)},
        )

        result = cg.add_edges(
            "Jane Doe",
            [sv["a0"], sv["z"]],
            affinities=[0.5],
        )

        # Verify parent chain for both supervoxels
        for node in [sv["a0"], sv["z"]]:
            parents = cg.get_root(node, get_all_parents=True)
            # Each parent should be at a strictly higher layer
            prev_layer = 1
            for p in parents:
                layer = cg.get_chunk_layer(p)
                assert (
                    layer > prev_layer
                ), f"Parent chain not monotonically increasing: {prev_layer} -> {layer}"
                prev_layer = layer
            # Last parent should be the root
            assert parents[-1] == result.new_root_ids[0]

    @pytest.mark.timeout(30)
    def test_merge_no_skip_when_siblings_exist(self, gen_graph):
        """
        When two nodes in neighboring chunks are merged, they should NOT
        create a skip connection — the parent should be at layer+1 since
        they are siblings in the same parent chunk.

        ┌─────┬─────┐
        │  A¹ │  B¹ │
        │  1  │  2  │
        └─────┴─────┘
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=3,
            supervoxels={"a0": SV(), "b": SV(x=1)},
        )

        # Merge
        result = cg.add_edges(
            "Jane Doe",
            [sv["a0"], sv["b"]],
            affinities=[0.5],
        )

        new_root = result.new_root_ids[0]
        # Root should be at layer 3 (the top layer), since the two L2 nodes
        # are siblings at layer 3
        assert cg.get_chunk_layer(new_root) == 3

    @pytest.mark.timeout(180)
    def test_merges_in_a_row_at_one_node_go_through(self, gen_graph, unrepaired):
        """
        Three objects of `a`'s chunk are merged with it one after another. Between `a` and
        `b` lies the edge of the highest layer, 6, and three nodes are stacked over `b`:

            x=14  x=15          x=16
            c━━━━━a ┅┅┅┅┅┅┅┅┅┅┅ b      z=3
                                ┃
                                f━━g   z=4, g at y=8

        The second merge leaves the nodes of layers 4 and 5 over `b` its new level 2 node
        for `a`'s side, where `b`'s own cell holds the layer 3 node over `c` and `a`. The
        third replaces both, the first of the two a layer before the other: until then the
        other stands for it, by storage's parents alone.
        """
        cg, sv = build_graph(
            gen_graph,
            n_layers=7,
            supervoxels={
                "c": SV(x=14, y=7, z=3),
                "a": SV(x=15, y=7, z=3),
                "b": SV(x=16, y=7, z=3),
                "f": SV(x=16, y=7, z=4),
                "g": SV(x=16, y=8, z=4),
                **{f"a{n}": SV(x=15, y=7, z=3, seg=n) for n in (1, 2, 3)},
            },
            edges=[(*pair, 0.5) for pair in ("ca", "ab", "bf", "fg")],
        )
        for name in ("a1", "a2", "a3"):
            stale = cg.get_parent(sv["a"])
            made = cg.add_edges("user", [sv["a"], sv[name]], affinities=[0.3])
            assert len(made.new_root_ids) == 1
        over = [cg.get_parent(sv["b"])]
        while len(over) < 4:
            over.append(cg.get_parent(over[-1]))
        assert [cg.get_chunk_layer(node) for node in over] == [2, 4, 5, 6]
        assert not any(stale in partners(cg, node, 6) for node in over)
        assert np.unique(cg.get_roots(list(sv.values()))).size == 1
