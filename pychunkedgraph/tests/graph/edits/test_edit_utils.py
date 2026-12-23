"""Tests for pychunkedgraph.graph.edits.utils"""

import numpy as np
import pytest

from pychunkedgraph.graph import basetypes, types
from pychunkedgraph.graph.edits.utils import _get_descendants_batch

from ...helpers import SV, build_graph, partners, to_label

LAYERS = 7


def _ids(nodes) -> np.ndarray:
    return np.array(sorted(nodes), dtype=basetypes.NODE_ID)


class _Tree:
    """
    A graph's own ids and chunks over children lists held here, with what is read of them:
    `read` holds each node asked for its children, in order.
    """

    def __init__(self, cg):
        self.cg, self.children, self.read = cg, {}, []
        self._made = 0

    def __getattr__(self, name):
        return getattr(self.cg, name)

    def node(self, layer, chunk, *children) -> int:
        """A new node of `layer` in `chunk`, listing `children`."""
        self._made += 1
        node = int(to_label(self.cg, layer, *chunk, self._made))
        self.children[node] = np.array(children, dtype=basetypes.NODE_ID)
        return node

    def get_children(self, nodes) -> dict[int, np.ndarray]:
        self.read.extend(int(node) for node in nodes)
        return {node: self.children.get(int(node), types.empty_1d) for node in nodes}

    def under(self, node: int) -> set[int]:
        """Every node under `node`, by the lists alone, whatever their chunks."""
        below = {int(child) for child in self.children.get(node, ())}
        return below.union(*(self.under(child) for child in below))


@pytest.fixture
def tree(gen_graph) -> _Tree:
    return _Tree(gen_graph(n_layers=LAYERS))


def _random_node(tree: _Tree, rng, layer: int, chunk: tuple[int, int, int]) -> int:
    """A node of `layer` in `chunk` over a random subtree inside it, some of its children
    layers below it, as a skip connection leaves them."""
    if layer == 2:
        return tree.node(2, chunk)
    children = []
    for _ in range(rng.integers(1, 4)):
        low = int(rng.integers(2, layer))
        span = 2 ** (layer - low)
        inside = tuple(int(c) * span + int(rng.integers(span)) for c in chunk)
        children.append(_random_node(tree, rng, low, inside))
    return tree.node(layer, chunk, *children)


class TestDescendantsAmongSought:
    @pytest.mark.parametrize("seed", range(12))
    def test_each_sought_node_is_found_under_the_nodes_that_hold_it(self, tree, seed):
        """Against the lists walked whole: sought nodes under each asked node, under a node
        beside it in its own chunk, in other chunks, and at or above its layer."""
        rng = np.random.default_rng(seed)
        layer = int(rng.integers(3, LAYERS))
        chunks = [(0, 0, 0), (0, 0, 0), (1, 0, 0), (0, 0, 0)]
        tops = [_random_node(tree, rng, layer, chunk) for chunk in chunks]
        asked, everywhere = tops[:3], _ids(tree.children)
        picked = rng.choice(
            everywhere, rng.integers(1, everywhere.size + 1), replace=False
        )
        found = _get_descendants_batch(tree, asked, _ids(picked))
        assert list(found) == asked
        for top in asked:
            assert sorted(found[top].tolist()) == sorted(
                tree.under(top) & set(picked.tolist())
            )
            assert found[top].dtype == basetypes.NODE_ID

    def test_only_nodes_whose_chunk_holds_a_sought_one_are_read(self, tree):
        """A sought node reached over a skipped layer: its siblings elsewhere stay unread."""
        sought = tree.node(2, (3, 0, 0))
        beside = tree.node(2, (3, 0, 0))
        near = tree.node(4, (0, 0, 0), sought, beside)
        far = tree.node(4, (1, 0, 0), tree.node(2, (4, 0, 0)))
        lower = tree.node(3, (0, 0, 0), tree.node(2, (0, 0, 0)))
        top = tree.node(5, (0, 0, 0), near, far, lower)
        other = tree.node(5, (1, 0, 0), tree.node(2, (8, 0, 0)))
        found = _get_descendants_batch(tree, [top, other], _ids([sought]))
        assert found[top].tolist() == [sought] and found[other].size == 0
        assert tree.read == [top, near]

    @pytest.mark.parametrize("held", ["nothing", "the node itself", "a node above it"])
    def test_with_nothing_sought_below_nothing_is_read(self, tree, held):
        top = tree.node(4, (0, 0, 0), tree.node(2, (0, 0, 0)))
        sought = {
            "nothing": [],
            "the node itself": [top],
            "a node above it": [tree.node(5, (0, 0, 0))],
        }[held]
        found = _get_descendants_batch(tree, [top], _ids(sought))
        assert found[top].size == 0 and tree.read == []

    def test_no_node_asked_gives_no_answer(self, tree):
        assert _get_descendants_batch(tree, [], _ids([])) == {}

    def test_a_node_two_asked_nodes_list_is_followed_for_the_last_alone(self, tree):
        """A damaged tree's: the node itself is found under both, what it lists under the
        one listing it last."""
        low = tree.node(2, (0, 0, 0))
        shared = tree.node(3, (0, 0, 0), low)
        first, second = (tree.node(4, (0, 0, 0), shared) for _ in range(2))
        for asked in ([first, second], [second, first]):
            found = _get_descendants_batch(tree, asked, _ids([low, shared]))
            assert found[asked[0]].tolist() == [shared]
            assert found[asked[1]].tolist() == [shared, low]


@pytest.mark.timeout(120)
def test_a_merge_gives_each_partner_the_node_the_new_one_sits_under(gen_graph):
    """
    `x` is joined to `p` over a face of its layer 4 chunk and to `r` over one of its layer
    5 chunk, so each one's level 2 node has its parent at that layer and keeps, in its cx
    edges there, the highest node over `x` below it. Merging `y` in gives `x` a new node
    at every layer between: each partner's cell takes them one after the other, and one
    missed leaves the node the next is over.
    """
    cg, sv = build_graph(
        gen_graph,
        n_layers=6,
        supervoxels={
            "x": SV(x=3, y=7),
            "y": SV(x=2, y=7),
            "p": SV(x=4, y=7),
            "r": SV(x=3, y=8),
        },
        edges=[("x", "p", 0.9), ("x", "r", 0.9)],
    )
    before = int(cg.get_parent(sv["x"]))
    held = {4: int(cg.get_parent(sv["p"])), 5: int(cg.get_parent(sv["r"]))}
    for layer, node in held.items():
        assert cg.get_chunk_layer(cg.get_parent(node)) == layer
    assert partners(cg, held[4], 4) == [before]
    result = cg.add_edges("test_user", [sv["x"], sv["y"]], affinities=[0.3])
    assert len(result.new_root_ids) == 1
    line = [int(cg.get_parent(sv["x"]))]
    while cg.get_chunk_layer(line[-1]) < cg.meta.layer_count:
        line.append(int(cg.get_parent(line[-1])))
    assert cg.get_chunk_layers(line).tolist() == [2, 3, 4, 5, 6]
    below = {layer: line[layer - 3] for layer in held}
    assert {layer: partners(cg, held[layer], layer) for layer in held} == {
        layer: [node] for layer, node in below.items()
    }
