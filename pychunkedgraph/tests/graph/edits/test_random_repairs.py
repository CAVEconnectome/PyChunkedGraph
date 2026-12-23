"""
Random merges and splits of objects whose stored trees an edit of the released code left
damaged: a node beside the one that took part of its children, or a replaced branch beside
its replacement. Each goes through, and does to the objects what it does with no damage.
"""

from collections import defaultdict

import numpy as np
import pytest

from ...helpers import write_cell
from ....graph import attributes, basetypes, get_valid_timestamp
from ....graph.edits import edits, err_dump
from ....graph.edits.repair.check import Asked, judge_stored
from .test_random_edits import _active, _one_of, _random_graph, _show_stored, _two_parts
from .test_random_edits import from_disk

_CHILD, _PARENT = attributes.Hierarchy.Child, attributes.Hierarchy.Parent
_CX = attributes.Connectivity.CrossChunkEdge
_EDITS = 6


class _Damage:
    """An edit of the released code as storage keeps it: every cell of one time."""

    def __init__(self, cg) -> None:
        self.cg, self.at = cg, get_valid_timestamp(None)

    def write(self, node, column, value) -> None:
        write_cell(self.cg, node, column, value, self.at)

    def cx(self, node) -> dict[int, np.ndarray]:
        """The cx partners of `node` by layer."""
        cells = self.cg.get_cross_chunk_edges([node])[node]
        return {layer: edges[:, 1] for layer, edges in cells.items() if len(edges)}

    def hold(self, node, layer: int, partners) -> None:
        partners = np.unique(np.asarray(partners, dtype=basetypes.NODE_ID))
        pairs = np.column_stack([np.full(partners.size, node), partners])
        self.write(node, _CX[layer], pairs.astype(basetypes.NODE_ID))

    def made(self, like, children) -> np.uint64:
        """A new node in `like`'s chunk over `children`, listed beside `like`."""
        cg, parent = self.cg, self.cg.get_parent(like)
        node = cg.id_client.create_node_id(cg.get_chunk_id(like))
        self.write(node, _CHILD, np.sort(np.asarray(children, dtype=np.uint64)))
        for child in children:
            self.write(child, _PARENT, node)
        self.write(node, _PARENT, parent)
        self.write(parent, _CHILD, np.append(cg.get_children(parent), node))
        return node

    def part(self, node, children) -> None:
        """Give `children`, some of `node`'s, a node of their own; `node` stays as it was
        in its parent's list and its partners' cells."""
        layer, held = self.cg.get_chunk_layer(node), defaultdict(list)
        for child in children:
            for at, partners in self.cx(child).items():
                if at >= layer:
                    tops = self.cg.get_roots(partners, stop_layer=layer, ceil=False)
                    held[at].extend(tops)
        new = self.made(node, children)
        for at, partners in held.items():
            self.hold(new, at, partners)
            for partner in np.unique(partners):
                self.hold(partner, at, [*self.cx(partner).get(at, ()), new])

    def renew(self, node) -> None:
        """Make `node`, a level 2 node alone under its parent, and that parent anew,
        both old ones left in the tree and in their partners' cells."""
        over = self.cg.get_parent(node)
        new_over = self.made(over, [node])
        new = self.cg.id_client.create_node_id(self.cg.get_chunk_id(node))
        supervoxels = self.cg.get_children(node)
        self.write(new, _CHILD, supervoxels)
        for one in supervoxels:
            self.write(one, _PARENT, new)
        self.write(new, _PARENT, new_over)
        self.write(node, _PARENT, over)
        self.write(new_over, _CHILD, np.array([new], dtype=np.uint64))
        for old, fresh in ((node, new), (over, new_over)):
            for at, partners in self.cx(old).items():
                self.hold(fresh, at, partners)
                for partner in partners:
                    names = self.cx(partner).get(at, np.zeros(0, dtype=np.uint64))
                    if old in names:
                        self.hold(partner, at, [*names, fresh])


def _leaves(cg, node) -> np.ndarray:
    """The supervoxels under `node` by child lists, which hold for a replaced node too."""
    while node.size and cg.get_chunk_layers(node).max() > 1:
        low = cg.get_chunk_layers(node) == 1
        node = np.append(node[low], cg.get_children(node[~low], flatten=True))
    return node


def _joined(cg, pairs: np.ndarray) -> np.ndarray:
    """
    A mask over `pairs`, active ones of a sound tree, true where the tree joins the two:
    in one level 2 node, or by a cx edge of the node over either end that leads to the
    other. A split keeps these; what else is active it keeps only where it reads it.
    """
    nodes = np.array(cg.get_parents(pairs.ravel())).reshape(-1, 2)
    layers = cg.get_cross_chunk_edges_layer(pairs)
    held = cg.get_cross_chunk_edges(np.unique(nodes))
    joined = nodes[:, 0] == nodes[:, 1]
    for one, other in ((0, 1), (1, 0)):
        for at in np.flatnonzero(~joined).tolist():
            cx = held[nodes[at, one]].get(int(layers[at]))
            joined[at] = cx is not None and pairs[at, other] in _leaves(cg, cx[:, 1])
    return joined


def _damaged(cg, roots) -> bool:
    """Whether a stored tree under `roots`, read whole, breaks any rule."""
    tree, found, stale = judge_stored(cg, roots, None, None, Asked(cg, None).stale)
    return tree.nodes.size > 0 and bool(found or stale.size)


def _damage(cg, rng, root) -> bool:
    """Damage the tree under `root` in one of the two ways; False with no place for it."""
    wide, alone, front = [], [], cg.get_children(root).tolist()
    while front:
        node = np.uint64(front.pop())
        children = cg.get_children(node)
        if cg.get_chunk_layer(node) > 2:
            front.extend(children.tolist())
            if len(children) > 1:
                wide.append(node)
        elif cg.get_parent(node) != root:
            if len(cg.get_children(cg.get_parent(node))) == 1:
                alone.append(node)
    ways = [way for way in (wide, alone) if way]
    if not ways:
        return False
    way = ways[rng.integers(len(ways))]
    node, damage = way[rng.integers(len(way))], _Damage(cg)
    if way is wide:
        children = cg.get_children(node)
        size = rng.integers(1, len(children))
        damage.part(node, rng.choice(children, size, replace=False))
    else:
        damage.renew(node)
    return True


# Each fails without any one of these in the repair: two nodes over the children of one
# put together, a replaced branch dropped, the children a replaced node keeps regrouped,
# and the nodes it drops counted among the replaced.
@pytest.mark.timeout(300)
@pytest.mark.parametrize("seed", [2, 15, 23])
def test_random_edits_of_damaged_objects_do_what_was_asked(
    gen_graph, monkeypatch, seed
):
    """
    A merge makes one object of its two. A split leaves no object over both of its sides,
    and whole each part of a side the tree joined before the damage.
    """
    monkeypatch.setattr(err_dump, "dump_err_artifact", lambda cg, op_id, payload: None)
    rng = np.random.default_rng(seed)
    cg, objects = _random_graph(gen_graph, rng)
    files, ids = cg.mock_edges, np.array(sorted(set.union(*objects)), dtype=np.uint64)
    for _ in range(_EDITS):
        old = [objects[rng.integers(len(objects))]]
        pairs = _active(cg, old[0])
        joined = pairs[_joined(cg, pairs)]
        root = cg.get_root(_one_of(rng, old[0]))
        if not any([_damage(cg, rng, root) for _ in range(rng.integers(1, 4))]):
            continue
        if len(objects) > 1 and (len(old[0]) < 2 or rng.random() < 0.5):
            others = [one for one in objects if one is not old[0]]
            old.append(others[rng.integers(len(others))])
            sides, ends = [set.union(*old)], [_one_of(rng, one) for one in old]
            whole = [np.array(sorted(sides[0]), dtype=basetypes.NODE_ID)]
            made = cg.add_edges("user", ends, affinities=[0.3])
            _show_stored(cg, files, ids)
        else:
            sides = _two_parts(rng, old[0], pairs)
            side = np.array(sorted(sides[0]), dtype=basetypes.NODE_ID)
            cut = np.isin(pairs, side)
            cut = pairs[cut[:, 0] != cut[:, 1]]
            kept = np.isin(joined, side)
            kept = joined[kept[:, 0] == kept[:, 1]]
            whole = edits.components(kept, np.array(sorted(old[0]), dtype=np.uint64))
            made = cg.remove_edges("user", atomic_edges=list(cut), mincut=False)
        objects = [one for one in objects if one not in old]
        for part in whole:
            assert np.unique(cg.get_roots(part)).size == 1
        for side in sides:
            by_root = defaultdict(set)
            for supervoxel in side:
                by_root[cg.get_root(np.uint64(supervoxel))].add(supervoxel)
            objects += by_root.values()
        roots = [np.unique(cg.get_roots(sorted(one))) for one in objects]
        assert [one.size for one in roots] == [1] * len(roots)
        assert np.unique(np.concatenate(roots)).size == len(objects)
        # Damage off an edit's path stays for the edit that meets it: with parents left
        # wrong, no pair's activity can be told, so the graph is done.
        if _damaged(cg, made.new_root_ids):
            break


@pytest.mark.timeout(300)
@pytest.mark.parametrize("seed", [2, 15])
def test_random_edits_of_damaged_objects_find_their_pairs_in_edge_files(
    gen_graph, monkeypatch, from_disk, seed
):
    """The same repairs through the reader production has: the supervoxel pairs that hold a
    rebuilt node together are in no row, only in the files."""
    grown = _random_graph

    def on_disk(gen_graph, rng):
        cg, objects = grown(gen_graph, rng)
        from_disk(cg)
        return cg, objects

    monkeypatch.setitem(globals(), "_random_graph", on_disk)
    test_random_edits_of_damaged_objects_do_what_was_asked(gen_graph, monkeypatch, seed)
