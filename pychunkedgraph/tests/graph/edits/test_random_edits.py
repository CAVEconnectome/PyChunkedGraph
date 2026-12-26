"""
Random merges and splits on random graphs, each held to what it was asked: the objects are
the parts the edits made, each edit passes its gate in its first run, the stored trees
under its new roots, read whole, break no rule, and storage holds what the edit last stated.
Each of them, run again as of its own time once all are done, builds what it built.
"""

import copy
from collections import defaultdict
from collections.abc import Callable, Iterator
from datetime import timedelta
from typing import NamedTuple

import numpy as np
import pytest

from ...helpers import SV, build_graph
from ....io import edge_cache
from ....io.edges import put_chunk_edges
from ....graph import basetypes, operation, types
from ....graph.cache import written_rows
from ....graph.edges import EDGE_TYPES, Edges
from ....graph.edges.utils import active_pairs, concatenate_edges
from ....graph.edits import edits
from ....graph.edits.dry_run import dry_run_scope
from ....graph.edits.repair.check import Asked, judge_stored, partners_apart
from ....graph.edits.repair.records import Finding
from ....graph.exceptions import PostconditionError, PreconditionError

#: The level 2 chunks the objects lie in, along x, y and z.
_SIDE = np.array([16, 4, 4])
_EDITS = 24


def _random_graph(gen_graph, rng) -> tuple[object, list[set[int]]]:
    """
    A six layer graph of a few objects, each grown a step at a time to a chunk at most one
    away, with more edges inside it, and edges between objects that join nothing. Returns
    it with the supervoxels of each object.
    """
    chunk, joined, grown = {}, [], []
    for number in range(rng.integers(3, 6)):
        names, at = [], rng.integers(0, _SIDE)
        for step in range(rng.integers(4, 13)):
            name = (number, step)
            if names:
                base = names[-1 if rng.random() < 0.7 else rng.integers(len(names))]
                at = np.clip(chunk[base] + rng.integers(-1, 2, 3), 0, _SIDE - 1)
                joined.append((base, name))
            chunk[name] = at
            names.append(name)
        grown.append(names)
    near = [
        (one, other)
        for one in chunk
        for other in chunk
        if one < other and np.abs(chunk[one] - chunk[other]).max() <= 1
    ]
    more = [pair for pair in near if pair not in joined and rng.random() < 0.25]
    apart = [(one, other) for one, other in more if one[0] != other[0]]
    joined += [(one, other) for one, other in more if one[0] == other[0]]
    held, places = defaultdict(int), {}
    for name, at in chunk.items():
        places[name] = SV(*map(int, at), seg=held[tuple(at)])
        held[tuple(at)] += 1
    edges = [(one, other, 0.5) for one, other in joined]
    cg, sv = build_graph(gen_graph, n_layers=6, supervoxels=places, edges=edges)
    for one, other in apart:
        ends = np.array([sv[one], sv[other]], dtype=basetypes.NODE_ID)
        cg.mock_edges += Edges(ends, ends[::-1])
    return cg, [{int(sv[name]) for name in names} for names in grown]


def _lay_files(cg, folder: str) -> None:
    """Write the stand-in edges of `cg` as ingest writes edge files: each edge in the file
    of either end's chunk, that end first."""
    held = cg.mock_edges
    pairs = np.concatenate([held.get_pairs(), held.get_pairs()[:, ::-1]])
    affinities = np.tile(held.affinities, 2)
    pairs, at = np.unique(pairs, axis=0, return_index=True)
    affinities = affinities[at]
    chunks = cg.get_chunk_ids_from_node_ids(cg.get_parents(pairs.ravel()))
    chunks = np.asarray(chunks).reshape(-1, 2)
    inside = chunks[:, 0] == chunks[:, 1]
    for chunk in np.unique(chunks[:, 0]):
        mine, none = chunks[:, 0] == chunk, np.zeros(len(pairs), dtype=bool)
        kinds = {EDGE_TYPES.in_chunk: inside, EDGE_TYPES.between_chunk: ~inside}
        filed = {}
        for kind in EDGE_TYPES:
            rows = mine & kinds.get(kind, none)
            filed[kind] = Edges(*pairs[rows].T, affinities=affinities[rows])
        coordinates = cg.get_chunk_coordinates(chunk)
        put_chunk_edges(folder, coordinates, filed, compression_level=3)


def _on_disk(reading: Callable[..., None]) -> Callable:
    """`_random_graph`, its edges read as `reading` has them, `from_disk`'s."""
    grown = _random_graph

    def built(gen_graph, rng):
        cg, objects = grown(gen_graph, rng)
        reading(cg)
        return cg, objects

    return built


@pytest.fixture
def from_disk(tmp_path, monkeypatch):
    """Has a graph's edits read their edge files from the disk, as production's do: those
    of the stand-in edges it holds as the first begins, which the tests go on asking."""
    monkeypatch.setenv(edge_cache.DIR_ENV, str(tmp_path / "kept"))

    def reading(cg) -> None:
        editor, folder = copy.copy(cg), tmp_path / "files"
        editor.mock_edges = None
        sources = cg.meta.data_source._replace(EDGES=f"file://{folder}")
        monkeypatch.setattr(cg.meta, "_data_source", sources)

        def through(edit):
            def run(*args, **named):
                if not folder.exists():
                    _lay_files(cg, sources.EDGES)
                return edit(*args, **named)

            return run

        cg.add_edges = through(editor.add_edges)
        cg.remove_edges = through(editor.remove_edges)

    return reading


def _one_of(rng, ids: set[int]) -> int:
    return sorted(ids)[rng.integers(len(ids))]


def _show_stored(cg, files: Edges, ids: np.ndarray) -> None:
    """Set beside the edges `files` those merges stored, as a merge finds them in the
    cloud: the stand-in for edge files alone hides them from it."""
    chunks = np.unique(cg.get_chunk_ids_from_node_ids(cg.get_parents(ids)))
    cg.mock_edges = concatenate_edges(
        [files, *cg.get_edges_from_edits(chunks).values()]
    )


def _active(cg, members: set[int]) -> np.ndarray:
    """Every edge active inside the object of `members`, its lower id first."""
    pairs = cg.mock_edges.get_pairs()
    ids = np.array(sorted(members), dtype=basetypes.NODE_ID)
    pairs = np.unique(np.sort(pairs[np.isin(pairs, ids).all(axis=1)], axis=1), axis=0)
    return pairs[active_pairs(cg, pairs, None)]


def _two_parts(rng, members: set[int], active: np.ndarray) -> list[set[int]]:
    """The object cut in two at random, each part joined by the edges `active`; often a
    part is one supervoxel."""
    beside = defaultdict(set)
    for one, other in active.tolist():
        beside[one].add(other)
        beside[other].add(one)

    def grown(start: int, among: set[int], size: int) -> set[int]:
        found, front = {start}, beside[start] & among
        while front and len(found) < size:
            node = _one_of(rng, front)
            found.add(node)
            front = (front | beside[node] & among) - found
        return found

    start, size = _one_of(rng, members), rng.integers(1, len(members))
    assert grown(start, members, len(members)) == members, "an object in two pieces"
    rest = members - grown(start, members, 1 if rng.random() < 0.4 else size)
    part = grown(_one_of(rng, rest), rest, len(rest))
    return [members - part, part]


def _breaches(cg, roots: np.ndarray) -> list[Finding]:
    """What breaks a rule in the stored trees under `roots`, read whole."""
    asked = Asked(cg, None)
    tree, found, stale = judge_stored(cg, roots, None, None, asked.stale)
    apart = partners_apart(asked.named_now(tree))
    assert stale.size == 0
    return found + apart + asked.unresolved


def _cx_edges(cg, nodes) -> dict[int, dict[int, list]]:
    """The cx edges of `nodes` by layer, as a reader of `cg` finds them now."""
    held = cg.get_cross_chunk_edges(np.array(sorted(nodes), dtype=basetypes.NODE_ID))
    return {
        int(node): {layer: edges.tolist() for layer, edges in by_layer.items()}
        for node, by_layer in held.items()
    }


@pytest.fixture
def last_stated(monkeypatch) -> dict[int, dict[int, list]]:
    """The cx edges of each node the last edit wrote, as its own readers ended."""
    stated, pending_rows = {}, edits.pending_rows

    def noted(cg, *args):
        stated.clear()
        stated.update(_cx_edges(cg, {node for node, _ in written_rows(cg)}))
        return pending_rows(cg, *args)

    monkeypatch.setattr(edits, "pending_rows", noted)
    return stated


class _Made(NamedTuple):
    """One edit done: what `add_edges` or `remove_edges` gave, the edges its graph object
    held for the edge files, the parts it was to make, and every object after it."""

    result: operation.GraphEditOperation.Result
    edges: Edges
    parts: list[set[int]]
    objects: list[set[int]]


def _random_edits(cg, rng, objects: list[set[int]]) -> Iterator[_Made]:
    """`_EDITS` random merges and splits of `objects`, one done at each step."""
    files, ids = cg.mock_edges, np.array(sorted(set.union(*objects)), dtype=np.uint64)
    for _ in range(_EDITS):
        found = cg.mock_edges
        large = [one for one in objects if len(one) > 1]
        if len(objects) > 1 and (not large or rng.random() < 0.45):
            old = [objects[at] for at in rng.choice(len(objects), 2, replace=False)]
            parts, ends = [set.union(*old)], [_one_of(rng, one) for one in old]
            made = cg.add_edges("user", ends, affinities=[0.3])
            _show_stored(cg, files, ids)
        else:
            old = [large[rng.integers(len(large))]]
            pairs = _active(cg, old[0])
            parts = _two_parts(rng, old[0], pairs)
            inside = np.isin(pairs, np.array(sorted(parts[0]), dtype=basetypes.NODE_ID))
            cut = pairs[inside[:, 0] != inside[:, 1]]
            made = cg.remove_edges("user", atomic_edges=list(cut), mincut=False)
        objects = [one for one in objects if one not in old] + parts
        yield _Made(made, found, parts, objects)


def _assert_each_sound(cg, made: Iterator[_Made], last_stated, seed: int) -> None:
    """Each edit of `made`, once done, leaves every object under one root of its own and
    the parts asked under its new ones, whose trees break no rule and are as it last
    stated them."""
    for number, edit in enumerate(made):
        roots = [np.unique(cg.get_roots(sorted(one))) for one in edit.objects]
        assert [one.size for one in roots] == [1] * len(roots), (seed, number)
        roots = np.concatenate([types.empty_1d, *roots])
        assert np.unique(roots).size == len(edit.objects), (seed, number)
        new = np.sort(roots[-len(edit.parts) :])
        assert new.tolist() == sorted(map(int, edit.result.new_root_ids)), (
            seed,
            number,
        )
        assert _breaches(cg, new) == [], (seed, number)
        assert _cx_edges(cg, last_stated) == last_stated, (seed, number)


# In 1 a merge's new level 2 node starts with a partner the merge replaces further up; in
# 20 a sibling's stale partner is resolved to one the edit replaces a layer later.
@pytest.mark.timeout(300)
@pytest.mark.parametrize("seed", [0, 1, 20])
def test_random_edits_make_the_objects_asked_in_sound_trees(
    gen_graph, unrepaired, last_stated, seed
):
    rng = np.random.default_rng(seed)
    cg, objects = _random_graph(gen_graph, rng)
    _assert_each_sound(cg, _random_edits(cg, rng, objects), last_stated, seed)


def _two_sides(gen_graph, rng) -> tuple[object, dict[str, int], str]:
    """
    `a` and `b`, joined across the middle of a seven layer graph, and four more of either
    one's chunk, objects of their own, `a-0` and on. The one named last lies mostly beside
    a supervoxel under its own layer 3 node, the other mostly beside two whose chunks part
    from its own at layers above: the parents over each pass over layers where the other
    has a node.
    """
    places, pairs, near = {}, [("a", "b")], "ab"[rng.integers(2)]
    up = rng.permutation([1, 3, 7])[:2]
    for name, x, inward in (("a", 15, -1), ("b", 16, 1)):
        chunk = np.array([x, *up])
        inside = [(0, inward), (1, -1), (2, -1)][rng.integers(3)]
        for key, (axis, step) in {"in": inside, "y": (1, 1), "z": (2, 1)}.items():
            if rng.random() < (0.75 if (key == "in") == (name == near) else 0.25):
                at = chunk.copy()
                at[axis] += step
                places[name + key] = SV(*map(int, at), seg=9)
                pairs.append((name, name + key))
        own = rng.integers(5)
        for seg in range(5):
            of_chunk = name if seg == own else f"{name}-{seg}"
            places[of_chunk] = SV(*map(int, chunk), seg=seg)
    joined = [(*pair, 0.5) for pair in pairs]
    cg, sv = build_graph(gen_graph, n_layers=7, supervoxels=places, edges=joined)
    return cg, {name: int(one) for name, one in sv.items()}, near


def _edits_in_a_row(cg, rng, sv: dict[str, int], side: str) -> Iterator[_Made]:
    """Four runs of three merges or three splits, the first at `side`, the next at the
    other and so on, one done at each step: with a lone supervoxel of its chunk, or from
    one it was merged with."""
    whole = {one for name, one in sv.items() if "-" not in name}
    lone, taken = {}, {"a": [], "b": []}
    for end in taken:
        lone[end] = [one for name, one in sv.items() if name.startswith(f"{end}-")]
    for _ in range(4):
        cut = len(taken[side]) > 1 and rng.random() < 0.5
        source, sink = (taken, lone) if cut else (lone, taken)
        for _ in range(min(3, len(source[side]))):
            one = source[side].pop(rng.integers(len(source[side])))
            sink[side].append(one)
            pair, found = [sv[side], one], cg.mock_edges
            if cut:
                parts = [whole - {one}, {one}]
                made = cg.remove_edges("user", atomic_edges=[pair], mincut=False)
            else:
                parts = [whole | {one}]
                made = cg.add_edges("user", pair, affinities=[0.3])
            whole = parts[0]
            left = [
                {other} for end in lone for other in lone[end] if {other} not in parts
            ]
            yield _Made(made, found, parts, left + parts)
        side = "ab".strip(side)


# In each a merge replaces a node that two nodes across hold, one over the other, while
# the node over it that stands for it there is still to be replaced.
@pytest.mark.timeout(300)
@pytest.mark.parametrize("seed", [24, 34])
def test_edits_in_a_row_at_one_node_stand_on_what_the_last_left_across(
    gen_graph, unrepaired, last_stated, seed
):
    rng = np.random.default_rng(seed)
    cg, sv, side = _two_sides(gen_graph, rng)
    _assert_each_sound(cg, _edits_in_a_row(cg, rng, sv, side), last_stated, seed)


@pytest.mark.timeout(300)
def test_random_edits_whose_edge_files_are_on_the_disk_make_the_objects_asked(
    gen_graph, unrepaired, last_stated, from_disk, monkeypatch
):
    """The same edits through the reader production has, its memo and its disk cache."""
    monkeypatch.setitem(globals(), "_random_graph", _on_disk(from_disk))
    test_random_edits_make_the_objects_asked_in_sound_trees(
        gen_graph, unrepaired, last_stated, 2
    )


@pytest.fixture
def built(monkeypatch) -> list[tuple[list[int], dict]]:
    """The new roots and every cell of each edit from now, on the placeholders of its new
    IDs, which are the same whenever an edit builds the same tree."""
    held, checked = [], edits._checked

    def noted(cg, create_parents, new_roots, *, check):
        cells = {
            (int(node), column): np.asarray(value).tolist()
            for (node, _), row in written_rows(cg).items()
            for column, value in row.items()
        }
        held.append((sorted(map(int, new_roots)), cells))
        return checked(cg, create_parents, new_roots, check=check)

    monkeypatch.setattr(edits, "_checked", noted)
    return held


def _assert_built_again(cg, done: list[tuple], built, seed: int) -> None:
    """Each of `done`, an edit's result, the edges its graph object held for the edge files
    and what its log does not keep of how it was asked, run again as of its own time once
    all are, builds what `built` holds of it."""
    first = built.copy()
    assert len(first) == len(done)
    for number, (made, found, asked) in enumerate(done):
        built.clear()
        cg.mock_edges = found
        op_id = made.operation_id
        again = operation.GraphEditOperation.from_operation_id(
            cg, op_id, multicut_as_split=False, privileged_mode=True
        )
        for name, value in asked.items():
            setattr(again, name, value)
        _, own = cg.client.read_log_entry(op_id)
        with dry_run_scope():
            before = own - timedelta(milliseconds=1)
            again.execute(operation_id=op_id, parent_ts=before, override_ts=own)
        assert built == [first[number]], (seed, number)


# In 1 and 3 a merge stores an edge inside an object an earlier edit splits.
@pytest.mark.timeout(300)
@pytest.mark.parametrize("seed", [1, 3, 20])
def test_an_edit_run_again_at_its_own_time_builds_what_it_built(
    gen_graph, unrepaired, built, seed
):
    """
    A retry at a past time that reads what a later edit stored, a cell or an edge, or
    misses a cell the later ones pushed out of a column's newest.
    """
    rng = np.random.default_rng(seed)
    cg, objects = _random_graph(gen_graph, rng)
    done = [(one.result, one.edges, {}) for one in _random_edits(cg, rng, objects)]
    _assert_built_again(cg, done, built, seed)


def _held_by_one_side(cg, objects: list[set[int]]) -> set[tuple[int, int, int]]:
    """
    A node, a layer and the live node across it does not hold there though it should: at
    each layer a cx edge joins the highest nodes at or below it on both sides, and is held
    by each of them and by every node between it and the level 2 nodes that hold it.
    """
    live, up = {}, {}
    front = {int(cg.get_root(next(iter(one)))) for one in objects}
    while front:
        node = front.pop()
        live[node] = int(cg.get_chunk_layer(np.uint64(node)))
        children = cg.get_children(np.uint64(node)).tolist()
        up.update(dict.fromkeys(children, node))
        if live[node] > 2:
            front.update(children)

    def top(node: int, layer: int) -> int:
        while node in up and live[up[node]] <= layer:
            node = up[node]
        return node

    def leaves(node: int) -> list[int]:
        if cg.get_chunk_layer(np.uint64(node)) == 1:
            return [node]
        return sum(map(leaves, cg.get_children(np.uint64(node)).tolist()), [])

    cells = cg.get_cross_chunk_edges(np.array(sorted(live), dtype=basetypes.NODE_ID))
    # A node replaced since stands for the live ones over its supervoxels.
    joined, maybe = set(), set()
    for node, by_layer in cells.items():
        for layer, edges in by_layer.items():
            for partner in edges[:, 1].tolist():
                into = maybe if partner not in live else joined
                ends = [partner] if partner in live else leaves(partner)
                into |= {(int(node), layer, top(end, layer)) for end in ends}
    owed = {(b, layer, top(a, layer)) for a, layer, b in joined}
    owed |= {(up[a], n, b) for a, n, b in joined if a in up and live[up[a]] <= n}
    return owed - joined - maybe


# In each a split takes up an active pair no merge read, so that no cx edge held it: in 3
# the nodes over its other end lack the edge, in 12 the other end itself, and in 30 a
# partner the edit replaced leads to such a pair.
@pytest.mark.timeout(300)
@pytest.mark.parametrize("seed", [3, 12, 30])
def test_random_multicuts_and_merges_at_coordinates_leave_sound_trees(
    gen_graph, unrepaired, last_stated, built, seed
):
    """What proofreaders do: the parts are those the multicut leaves, no source with a
    sink, every cx edge between live nodes is held from both its ends, and each edit run
    again as of its own time once all are done builds what it built."""
    rng = np.random.default_rng(1000 + seed)
    cg, objects = _random_graph(gen_graph, rng)
    cg.mock_edges.affinities = rng.uniform(0.05, 1, len(cg.mock_edges)).astype(
        np.float32
    )
    cg.meta.custom_data["split_bounding_offset"] = (10**6, 10**6, 10**6)
    files, ids = cg.mock_edges, np.array(sorted(set.union(*objects)), dtype=np.uint64)
    size = np.array(cg.meta.graph_config.CHUNK_SIZE)

    def at(nodes) -> list[list[int]]:
        chunks = [cg.get_chunk_coordinates(np.uint64(node)) for node in nodes]
        return [(chunk * size + size // 2).tolist() for chunk in chunks]

    done = []
    for number in range(_EDITS):
        found, asked = cg.mock_edges, {}
        large = [one for one in objects if len(one) > 1]
        if len(objects) > 1 and (not large or rng.random() < 0.45):
            old = rng.choice(len(objects), 2, replace=False)
            old = [objects[one] for one in old]
            ends = [_one_of(rng, one) for one in old]
            ends_at = at(ends)
            made = cg.add_edges(
                "user",
                ends,
                affinities=[0.3],
                source_coords=ends_at[:1],
                sink_coords=ends_at[1:],
            )
            _show_stored(cg, files, ids)
            parts = [set.union(*old)]
        else:
            old = [large[rng.integers(len(large))]]
            points = rng.permutation(sorted(old[0])).tolist()
            points = points[: rng.integers(2, min(len(points), 5) + 1)]
            first = rng.integers(1, len(points))
            asked = dict(
                path_augment=bool(rng.random() < 0.5), disallow_isolating_cut=False
            )
            try:
                made = cg.remove_edges(
                    "user",
                    source_ids=points[:first],
                    sink_ids=points[first:],
                    source_coords=at(points[:first]),
                    sink_coords=at(points[first:]),
                    **asked,
                )
            except (PreconditionError, PostconditionError):
                del built[len(done) :]
                continue
            members = sorted(old[0])
            root_of = dict(zip(members, cg.get_roots(members).tolist()))
            sides = [
                {root_of[one] for one in side}
                for side in (points[:first], points[first:])
            ]
            assert not sides[0] & sides[1], (seed, number)
            roots = sorted(set(root_of.values()))
            parts = [{one for one in members if root_of[one] == root} for root in roots]
        done.append((made, found, asked))
        objects = [one for one in objects if one not in old] + parts
        roots = [np.unique(cg.get_roots(sorted(one))) for one in objects]
        assert [one.size for one in roots] == [1] * len(objects), (seed, number)
        roots = np.concatenate(roots)
        assert np.unique(roots).size == len(objects), (seed, number)
        assert _breaches(cg, np.sort(roots)) == [], (seed, number)
        assert _held_by_one_side(cg, objects) == set(), (seed, number)
        assert _cx_edges(cg, last_stated) == last_stated, (seed, number)
    _assert_built_again(cg, done, built, seed)
