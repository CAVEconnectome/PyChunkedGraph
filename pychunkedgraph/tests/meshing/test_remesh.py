"""What the remesh of an edit leaves in the mesh dir, of small graphs with real voxels."""

import copy
import time
import weakref
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, UTC
from functools import partial
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from cloudfiles import CloudFiles
from cloudvolume.mesh import Mesh

from ..helpers import SV, build_graph, mock_ws_info, spy, while_written
from ...meshing import meshgen, meshgen_utils, remesh
from ...meshing.manifest import dynamic, utils as manifest

#: The scale meshed, and what it is coarser by than the base scale.
MIP, FACTOR = 4, np.array([16, 16, 1])
#: The size of a voxel of that scale.
RESOLUTION = FACTOR * 4


class _Volume:
    """
    Supervoxels at the scale meshed: each a bar through its chunk along x, so that those
    of a row touch end to end; `seg` tells how far across it lies. `read` holds a weak
    reference to the voxels of each chunk read so far.
    """

    def __init__(self, cg, sv: dict[str, int], at: dict[str, SV]) -> None:
        self.block = np.array(cg.meta.graph_config.CHUNK_SIZE) // FACTOR
        self.read: list[weakref.ref] = []
        wide = max(one.x for one in at.values()) + 1
        self.voxels = np.zeros(self.block * [wide, 1, 1], dtype=np.uint64)
        for name, one in at.items():
            x, y = one.x * self.block[0], 4 + 8 * one.seg
            self.voxels[x : x + self.block[0], y : y + 8, 16:48] = sv[name]

    def of_chunk(self, cg, chunk_id, mip: int, overlap_vx: int = 1) -> np.ndarray:
        assert mip == MIP
        start = np.array(cg.get_chunk_coordinates(chunk_id)) * self.block
        end = start + self.block + overlap_vx
        voxels = self.voxels[tuple(map(slice, start, end))].copy()
        self.read.append(weakref.ref(voxels))
        return voxels


class _Shards:
    """The shards the first meshing left, its mesh of each node in `meshes`: the reader of
    every layer, and the source that holds them. `indices` are the shards whose index was
    read, each time it was."""

    def __init__(self) -> None:
        self.meshes: dict[int, bytes] = {}
        self.indices: list[str] = []
        self.readers = defaultdict(lambda: self)
        self.meta = SimpleNamespace(mesh_path="mesh", sharded_mesh_dir="initial")
        self.meta.join = lambda *parts: "/".join(parts)

    def compute_shard_location(self, node: int) -> tuple[str, int]:
        return f"{node % 2}.shard", node % 3

    def get_indices(self, names: list[str], path: str) -> None:
        self.indices += [f"{path}/{name}" for name in names]

    def get_data(self, nodes: list[int], path: str) -> dict[int, bytes | None]:
        """With no index yet it would read that of a shard once for each part of it."""
        shards = {f"{path}/{self.compute_shard_location(node)[0]}" for node in nodes}
        assert path.startswith("mesh/initial/") and shards <= set(self.indices)
        return {node: self.meshes.get(node) for node in nodes}


class _AtOnce:
    """A pool that has done a task by the time it is asked for."""

    def submit(self, task, *args, **named) -> Future:
        done = Future()
        done.set_result(task(*args, **named))
        return done

    def map(self, task, *each) -> list[object]:
        return [task(*one) for one in zip(*each)]


@pytest.fixture
def scene(gen_graph, monkeypatch, tmp_path):
    """
    Builds a graph with voxels, by `build_graph`. `remesh(nodes)` is the job of an edit
    that names them; `files()` is every mesh jobs left, by name, `put(files)` puts such,
    `clear()` takes all away; and `first_meshed()` makes the nodes there are and their
    meshes the first meshing's, until `mesh`, the graph's mesh settings, says otherwise.
    """

    def built(at: dict[str, SV], pairs: list[tuple[str, str]]) -> SimpleNamespace:
        cg, sv = build_graph(gen_graph, 4, at, [(*pair, 0.5) for pair in pairs])
        volume, shards = _Volume(cg, sv, at), _Shards()
        sizes = [FACTOR.tolist() if mip else [1, 1, 1] for mip in range(MIP + 1)]
        scales = [mock_ws_info(one)["scales"][0] for one in sizes]
        cg.meta._ws_info_d = {"scales": scales}
        cg.meta._ws_cv = SimpleNamespace(
            mip=0,
            mip_resolution=lambda mip: RESOLUTION,
            mip_voxel_offset=lambda mip: np.zeros(3, dtype=int),
        )
        path = tmp_path.as_uri()
        mesh = {"dir": "mesh", "dynamic_mesh_dir": path, "initial_ts": 0}
        monkeypatch.setitem(cg.meta.custom_data, "mesh", mesh)
        meshgen_utils.get_segmentation_info.cache_clear()
        monkeypatch.setattr(manifest, "shard_mesh_source", lambda _: shards)
        monkeypatch.setattr(meshgen_utils, "get_ws_seg_for_chunk", volume.of_chunk)

        def files() -> dict[str, bytes]:
            return {one.name: one.read_bytes() for one in Path(tmp_path).iterdir()}

        def put(some: dict[str, bytes]) -> None:
            for name, content in some.items():
                (tmp_path / name).write_bytes(content)

        def clear() -> None:
            for one in Path(tmp_path).iterdir():
                one.unlink()

        def first_meshed() -> None:
            shards.meshes.update({_node(name): one for name, one in files().items()})
            clear()
            mesh["initial_ts"] = datetime.now(UTC).timestamp()

        return SimpleNamespace(
            cg=cg,
            sv=sv,
            volume=volume,
            shards=shards,
            mesh=mesh,
            files=files,
            put=put,
            clear=clear,
            first_meshed=first_meshed,
            remesh=partial(remesh.remeshing, cg, cv_unsharded_mesh_path=path, mip=MIP),
        )

    return built


@pytest.fixture
def row(scene) -> SimpleNamespace:
    """
    `a━b━c━d`, a chunk each, and a supervoxel beside each: `merge(name)` is an edit that
    joins one of the row to the one beside it, and gives the nodes its message names;
    `over(name, layer)` is the node over a supervoxel now, and `built` those over the row.
    `shown()` is each mesh jobs left of the nodes over them all now.
    """
    at = {name: SV(x=x) for x, name in enumerate("abcd")}
    at |= {f"{name}1": SV(x=x, seg=1) for x, name in enumerate("abcd")}
    row = scene(at, ["ab", "bc", "cd"])

    def merge(name: str) -> np.ndarray:
        pair = [row.sv[name], row.sv[f"{name}1"]]
        return row.cg.add_edges("user", pair, affinities=[0.3]).new_lvl2_ids

    row.merge = merge
    row.over = lambda name, layer: int(row.cg.get_root(row.sv[name], stop_layer=layer))
    row.built = np.array([row.over(name, 2) for name in "abcd"], dtype=np.uint64)

    def shown() -> dict[str, bytes]:
        now = {row.over(name, layer) for name in "abcd" for layer in (2, 3, 4)}
        return {name: one for name, one in row.files().items() if _node(name) in now}

    row.shown = shown
    return row


@pytest.fixture
def shared(row) -> SimpleNamespace:
    """
    Two edits of the row, whose jobs share the node over `c` and `d` and the root over it:
    `job` are the nodes of both, `whole` the meshes of a job of both, and `lesser(node)`
    puts the mesh a job of the first alone leaves of a node.
    """
    row.remesh(row.built)
    before, mine, theirs = row.files(), row.merge("c"), row.merge("d")
    row.remesh(mine)
    alone, piece, root = row.shown(), row.over("c", 3), row.over("c", 4)
    row.clear()
    row.put(before)
    job = np.concatenate([mine, theirs])
    row.remesh(job)
    whole = row.shown()
    row.clear()
    row.put(before)

    def lesser(node: int) -> None:
        row.put({name: one for name, one in alone.items() if _node(name) == node})

    short = {_node(name) for name in alone if alone[name] != whole[name]}
    assert short == {piece, root}
    return SimpleNamespace(job=job, whole=whole, lesser=lesser, piece=piece, root=root)


@pytest.fixture(params=["together", "alone"])
def alone(request, monkeypatch) -> bool:
    """Whether each node is stitched in a round of its own, as one that takes long is."""
    if request.param == "alone":
        monkeypatch.setattr(remesh, "_STITCHED_ALONE", 0)
    return request.param == "alone"


def _node(name: str) -> int:
    return int(name.split(":")[0])


def _nodes(files: dict[str, bytes]) -> set[int]:
    return set(map(_node, files))


def _open_at(mesh: Mesh) -> set[float]:
    """Where along x a mesh is not closed: a side of a triangle there is none other's."""
    points, at = np.unique(mesh.vertices, axis=0, return_inverse=True)
    faces = at.reshape(-1)[mesh.faces]
    sides = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    sides, times = np.unique(np.sort(sides, axis=1), axis=0, return_counts=True)
    return set(points[sides[times % 2 == 1]][..., 0].ravel().tolist())


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "pairs",
    [["ab", "bc", "cd"], ["ab", ("b1", "c1"), ("b", "c1"), ("c1", "d1")]],
    ids=["one node a chunk", "two nodes of a chunk"],
)
def test_the_pieces_of_an_object_meet_where_its_chunks_do(scene, monkeypatch, pairs):
    """
    An object from one end of the volume to the other, open there alone. In the second,
    `b` and `b1` are two nodes of a chunk with one ancestor, and what lies beyond its far
    side, `c1`, touches the later of them.

        a ━ b     d1
            ┃     ┃
            ┗━━━ c1 ━ b1
    """
    at = {name: SV(x=x) for x, name in enumerate("abcd")}
    # A gap lies between: side by side, two objects have a notch at a border between them.
    at |= {f"{name}1": SV(x=x, seg=2) for x, name in enumerate("abcd")}
    made, puts = scene(at, pairs), []
    # It begins inside its chunk: a mesh is left open at a near side no neighbour meets.
    begins = made.volume.voxels[: made.volume.block[0] + 4]
    begins[begins == made.sv["b1"]] = 0
    spy(monkeypatch, CloudFiles, "put", lambda _, name, *__, **___: puts.append(name))
    cg, names = made.cg, sorted(set().union(*pairs))
    level2 = np.unique(cg.get_parents([made.sv[name] for name in names]))
    made.remesh(level2)
    expected, front = set(level2.tolist()), level2
    while front.size:
        front = np.array([p for p in cg.get_parents(front) if p], dtype=np.uint64)
        front = np.unique(front)
        expected |= {int(node) for node in front if cg.get_children(node).size > 1}
        front = front[cg.get_chunk_layers(front) < 4]
    files = made.files()
    assert _nodes(files) == expected and sorted(puts) == sorted(files)
    root = int(cg.get_root(made.sv["a"]))
    (whole,) = [one for name, one in files.items() if _node(name) == root]
    whole, wide = Mesh.from_draco(whole), 4 * made.volume.block[0] * RESOLUTION[0]
    assert _open_at(whole) == {0, wide - RESOLUTION[0]}


@pytest.mark.timeout(120)
def test_a_level_2_node_s_mesh_is_the_same_however_late_its_job_runs(row):
    """By then a split has parted `c` from it, which its mesh is open to."""
    made = row.merge("b")
    row.remesh(made)
    timely = row.files()
    row.cg.remove_edges("user", atomic_edges=[[row.sv["b"], row.sv["c"]]], mincut=False)
    row.clear()
    row.remesh(made)
    (name,) = [name for name in timely if _node(name) == made[0]]
    assert row.files()[name] == timely[name]


@pytest.mark.timeout(120)
def test_a_node_of_the_first_meshing_is_only_a_way_up(row):
    """Neither it nor one over it is made again, and the nodes over them are stitched of
    their meshes in the shards as they are of files."""
    row.remesh(row.built)
    before = row.files()
    row.first_meshed()
    named = [*row.merge("b"), row.built[0], row.built[-1]]
    row.volume.read.clear()
    row.remesh(named)
    found = row.files()
    assert _nodes(found) == {row.over("b", layer) for layer in (2, 3, 4)}
    assert len(row.volume.read) == 1
    assert row.shards.indices and len(set(row.shards.indices)) == len(
        row.shards.indices
    )
    row.mesh["initial_ts"] = 0
    row.put(before)
    row.remesh(named)
    assert row.files() == {**before, **found}


@pytest.mark.timeout(120)
def test_what_is_over_a_kept_node_an_edit_names_is_stitched(row):
    """An edit can name a node it kept, and have made only nodes over others above it."""
    row.remesh(row.built)
    row.first_meshed()
    named = row.merge("d")
    row.remesh(named)
    whole = row.shown()
    row.clear()
    row.put(
        {name: one for name, one in whole.items() if _node(name) != row.over("a", 4)}
    )
    row.remesh([row.over("a", 2)])
    assert row.shown() == whole


@pytest.mark.timeout(120)
def test_no_node_over_the_last_layer_asked_for_is_stitched(row):
    row.remesh(row.built, stop_layer=3)
    over = {row.over(name, 3) for name in "ac"}
    assert _nodes(row.files()) == {*row.built.tolist(), *over}


@pytest.mark.timeout(120)
def test_a_job_that_names_no_node_leaves_nothing(row):
    """None given, or one that is none: a bad message."""
    row.remesh(np.array([], dtype=np.uint64))
    row.remesh(row.built[:1] + np.uint64(77))
    assert not row.files() and not row.volume.read


@pytest.mark.timeout(120)
@pytest.mark.parametrize("bare", ["b", "ab"], ids=["one", "all under a node"])
def test_a_level_2_node_with_no_voxels_is_left_out_of_what_is_over_it(row, bare):
    """Where none under a node has any, that one has no mesh, nor has any over it."""
    none = [row.sv[name] for name in (*bare, "b1")]
    row.volume.voxels[np.isin(row.volume.voxels, none)] = 0
    row.remesh(row.built)
    before = _nodes(row.files())
    row.remesh(row.merge("b"))
    over = {row.over("b", 3), row.over("b", 4)}
    assert _nodes(row.files()) - before == (over if bare == "b" else set())


@pytest.mark.timeout(120)
def test_a_node_over_one_whose_mesh_no_job_left_has_none(row):
    """The merge at `d` made the node over `c` and `d`, and its job is lost: the object is
    shown by the pieces under its root, which stitched without that one would miss it.
    """
    row.remesh(row.built)
    row.merge("d")
    row.remesh(row.merge("b"))
    nodes = _nodes(row.files())
    assert row.over("b", 3) in nodes
    assert not {row.over("d", 3), row.over("b", 4)} & nodes


@pytest.mark.timeout(120)
@pytest.mark.parametrize("own", ["bc", "b"], ids=["next chunk", "next layer"])
def test_a_mesh_another_job_leaves_meanwhile_is_in_what_is_stitched_after(
    row, monkeypatch, alone, own
):
    """The job of the merge at `d` leaves its files once this one has stitched its first
    node: what is over `d` after that is the same as had they been there before."""
    row.remesh(row.built)
    theirs, mine = row.merge("d"), np.concatenate([row.merge(name) for name in own])
    row.remesh(theirs)
    timely = row.files()
    row.remesh(mine)
    expected, stitched, stitch = row.files(), [], remesh.stitch_one
    row.clear()
    row.put({name: one for name, one in timely.items() if _node(name) in row.built})

    def then_theirs(*args):
        made = stitch(*args)
        if not stitched:
            row.put(timely)
        stitched.append(made)
        return made

    monkeypatch.setattr(remesh, "stitch_one", then_theirs)
    row.remesh(mine)
    assert stitched and row.files() == expected


@pytest.mark.timeout(120)
def test_a_fuller_mesh_another_job_leaves_of_a_shared_node_is_in_what_is_over_it(
    row, monkeypatch, alone
):
    """The jobs of the merges at `c` and at `d` both stitch the node over the two. This
    one's lacks the other's piece, and the other's job runs whole right after it is put.
    """
    row.remesh(row.built)
    before, mine, theirs = row.files(), row.merge("c"), row.merge("d")
    row.remesh(np.concatenate([mine, theirs]))
    both, shared, put = row.files(), row.over("c", 3), CloudFiles.put
    row.clear()
    row.put(before)

    def then_theirs(files, name, *args, **named):
        put(files, name, *args, **named)
        if _node(name) == shared:
            row.put(both)

    monkeypatch.setattr(CloudFiles, "put", then_theirs)
    row.remesh(mine)
    assert row.files() == both


@pytest.mark.timeout(120)
@pytest.mark.parametrize("mine, theirs", [("c", "d"), ("a", "bd")])
@pytest.mark.parametrize("on_its_way", [False, True], ids=["stitched", "on its way"])
def test_whichever_job_puts_a_shared_node_last_leaves_it_whole(
    row, monkeypatch, alone, on_its_way, mine, theirs
):
    """Each of the others' jobs runs whole once this one has stitched the node over its
    own, before that has left or before it is in: the second once this one has stitched it
    anew, with the piece of the first. One that takes long and has not left, this one
    leaves to the first."""
    row.remesh(row.built)
    before, jobs = row.files(), [row.merge(name) for name in (mine, *theirs)]
    row.remesh(np.concatenate(jobs))
    whole, within, left = row.shown(), [], jobs[1:]
    shared, stitch, put = row.over(mine, 3), remesh.stitch_one, CloudFiles.put
    row.clear()
    row.put(before)

    def theirs_now(node: int) -> None:
        if node == shared and left and not within:
            within.append(True)
            row.remesh(left.pop(0))
            within.clear()

    def stitched(*args):
        made = stitch(*args)
        if not on_its_way:
            theirs_now(args[3])
        return made

    def putting(files, name, *args, **named):
        if on_its_way:
            theirs_now(_node(name))
        return put(files, name, *args, **named)

    monkeypatch.setattr(remesh, "stitch_one", stitched)
    monkeypatch.setattr(CloudFiles, "put", putting)
    row.remesh(jobs[0])
    assert len(left) == (alone and not on_its_way and len(theirs) > 1)
    for one in left:
        row.remesh(one)
    assert row.shown() == whole


@pytest.mark.timeout(120)
def test_a_node_another_job_put_as_it_was_without_a_piece_is_put_again(
    row, shared, monkeypatch
):
    """The root goes out beside the piece it was stitched of, and is in first. Another job
    then puts it, stitched of what was there of the piece before."""
    put, root_in = CloudFiles.put, Event()

    def last(files, name, *args, **named):
        if _node(name) == shared.piece:
            root_in.wait(60)
            shared.lesser(shared.root)
        put(files, name, *args, **named)
        if _node(name) == shared.root:
            root_in.set()

    monkeypatch.setattr(CloudFiles, "put", last)
    row.remesh(shared.job)
    assert root_in.is_set() and row.shown() == shared.whole


@pytest.mark.timeout(120)
def test_what_is_over_a_node_put_again_is_looked_at_again(row, shared, monkeypatch):
    """Another job puts a piece of the root as it was without this one's, and then the
    root stitched of that. This one sees the first and puts it right; the second comes in
    only once it has seen its own root there."""
    put, seen = CloudFiles.put, []

    def beside_another(files, name, *args, **named):
        node = _node(name)
        if node == shared.piece and node in seen:
            shared.lesser(shared.root)
        put(files, name, *args, **named)
        seen.append(node)
        if seen.count(shared.piece) == seen.count(shared.root) == 1:
            shared.lesser(shared.piece)

    monkeypatch.setattr(CloudFiles, "put", beside_another)
    row.remesh(shared.job)
    assert seen.count(shared.piece) == 2 and row.shown() == shared.whole


@pytest.mark.timeout(120)
def test_a_job_ends_though_it_never_finds_what_it_put(row, shared, monkeypatch):
    """As beside a worker whose meshes differ and that puts one after each of these."""
    put, look, looks = CloudFiles.put, remesh._Tree.look, []

    def replaced(files, name, *args, **named):
        put(files, name, *args, **named)
        if _node(name) in (shared.piece, shared.root):
            shared.lesser(_node(name))

    def counted(tree, came):
        looks.append(came)
        assert len(looks) < 10
        return look(tree, came)

    monkeypatch.setattr(CloudFiles, "put", replaced)
    monkeypatch.setattr(remesh._Tree, "look", counted)
    row.remesh(shared.job)


@pytest.mark.timeout(120)
def test_a_job_leaves_what_edits_make_once_its_files_are_in_to_their_jobs(
    row, monkeypatch
):
    """So it ends, however long edits of its object go on: each is made here, and its job
    runs whole, right before this one looks again."""
    row.remesh(row.built)
    mine, later, within, look = row.merge("a"), ["b", "c", "d"], [], remesh._Tree.look

    def after_an_edit(tree, came):
        # The first look runs beside the meshing, the second before the files are in.
        within.append(tree)
        if tree is within[0] and within.count(tree) > 2 and later:
            row.remesh(row.merge(later.pop()))
        return look(tree, came)

    monkeypatch.setattr(remesh._Tree, "look", after_an_edit)
    row.remesh(mine)
    assert later == ["b"]
    left = row.shown()
    later.clear()
    row.remesh([row.over(name, 2) for name in "abcd"])
    assert left == row.shown()


@pytest.mark.timeout(120)
def test_a_node_of_an_edit_with_no_job_is_shown_by_the_files_below_it(row, monkeypatch):
    """One asked for without a remesh. It is made here before this job's last look: what
    it puts over the job's nodes is left to it, and lacks nothing but its own piece."""
    row.remesh(row.built)
    mine, looks, look = row.merge("a"), [], remesh._Tree.look

    def after_an_edit(tree, came):
        looks.append(tree)
        if looks.count(looks[0]) == 3 and tree is looks[0]:
            row.remesh(row.merge("d"))
        elif looks.count(looks[0]) == 4 and tree is looks[0]:
            row.merge("c")
        return look(tree, came)

    monkeypatch.setattr(remesh._Tree, "look", after_an_edit)
    row.remesh(mine)
    root = np.array([row.over("a", 4)], dtype=np.uint64)
    assert looks.count(looks[0]) == 4 and root[0] not in _nodes(row.files())
    shown = manifest.get_mesh_paths(row.cg, root)
    assert set(map(int, shown)) == {row.over("a", 3), row.over("d", 2)}


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "mine, theirs, step",
    [("c", "d", (meshgen.ChunkMesher, "encoded")), ("a", "d", (remesh, "stitch_one"))],
    ids=["a piece not in yet", "a stitched one not in yet"],
)
def test_what_a_later_edit_makes_over_a_job_s_nodes_meanwhile_holds_their_meshes(
    row, monkeypatch, alone, mine, theirs, step
):
    """The edit is made, and its job runs whole, before this one's first mesh of a kind is
    in: it leaves that out of the node over it, or finds no mesh to stitch that node of.
    """
    row.remesh(row.built)
    before, jobs = row.files(), [row.merge(mine)]

    def another(*_):
        if len(jobs) == 1:
            # What is over this job's nodes is found out by now.
            remesh._beside.submit(int).result()
            jobs.append(row.merge(theirs))
            row.remesh(jobs[1])

    spy(monkeypatch, *step, another)
    row.remesh(jobs[0])
    left = row.shown()
    row.clear()
    row.put(before)
    row.remesh(np.concatenate(jobs))
    assert len(jobs) == 2 and left == row.shown()


@pytest.mark.timeout(120)
def test_a_node_a_later_edit_has_replaced_is_not_stitched(row, monkeypatch):
    """The edit is made while this one's node is meshed: what was over it is no more."""
    row.remesh(row.built)
    made = row.merge("a")
    replaced = {row.over("a", 3), row.over("a", 4)}
    spy(monkeypatch, meshgen.ChunkMesher, "encoded", lambda *_: row.merge("b"))
    row.remesh(made)
    monkeypatch.undo()
    assert not replaced & _nodes(row.files())
    assert {row.over("a", 3), row.over("a", 4)} <= _nodes(row.files())


@pytest.mark.timeout(120)
@pytest.mark.parametrize("late", [3, 2], ids=["its own", "one below it"])
def test_a_node_a_job_saw_before_it_had_a_row_holds_the_job_s_meshes(
    row, monkeypatch, alone, late
):
    """A later edit is half written as the job looks what is over its node: that node has
    its new parent, and the parent no row, or the other node below it none. The edit's job
    is done before this one's mesh is in."""
    row.remesh(row.built)
    chunk = row.cg.get_chunk_id(np.uint64(row.over("d", late)))
    before, mine, meshes, go_on = row.files(), row.merge("c"), Event(), Event()
    remeshed, row.cg = row.remesh, copy.copy(row.cg)

    def first_waits(*_):
        if not meshes.is_set():
            meshes.set()
            go_on.wait(60)

    def begins() -> None:
        jobs.append(pool.submit(remeshed, mine))
        meshes.wait(60)
        remesh._beside.submit(int).result()

    def but_one(rows: list[object]) -> tuple[list[object], list[object]]:
        parted = [], []
        for one in rows:
            node = np.uint64(one.row_key) if one.row_key.isdigit() else np.uint64(0)
            its = row.cg.get_chunk_layer(node) == late
            its = its and row.cg.get_chunk_id(node) == chunk
            parted[int(its)].append(one)
        return parted

    spy(monkeypatch, meshgen.ChunkMesher, "encoded", first_waits)
    with ThreadPoolExecutor(1) as pool:
        jobs = []
        while_written(monkeypatch, row.cg.client, begins, some=but_one)
        theirs = row.merge("d")
        remeshed(theirs)
        go_on.set()
        jobs[0].result()
    left = row.shown()
    row.clear()
    row.put(before)
    remeshed(np.concatenate([mine, theirs]))
    assert left == row.shown()


@pytest.mark.timeout(120)
def test_the_level_2_files_are_in_before_the_first_stitch(row, monkeypatch, alone):
    """From then on the object can be shown whole. Each file is on its way here until a
    stitch begins, or for a second."""
    row.remesh(row.built)
    named, put, begun, seen = row.merge("b"), CloudFiles.put, Event(), []

    def late(*args, **how):
        begun.wait(1)
        return put(*args, **how)

    def stitching(*_):
        seen.append(_nodes(row.files()))
        begun.set()

    monkeypatch.setattr(CloudFiles, "put", late)
    spy(monkeypatch, remesh, "stitch_one", stitching)
    row.remesh(named)
    assert row.over("b", 2) in seen[0]


@pytest.mark.timeout(120)
def test_a_job_s_own_files_are_in_before_it_looks_for_another_s(
    row, monkeypatch, alone
):
    """So of two jobs side by side that share an ancestor, one finds the other's piece."""
    row.remesh(row.built)
    row.remesh(row.merge("d"))
    named, seen, put = row.merge("b"), [], CloudFiles.put

    def slowly(*args, **named):
        time.sleep(0.3)
        return put(*args, **named)

    monkeypatch.setattr(CloudFiles, "put", slowly)
    looks = lambda *_: seen.append(_nodes(row.files()))
    spy(monkeypatch, remesh.NodeMeshReader, "edited", looks)
    row.remesh(named)
    assert {row.over("b", layer) for layer in (2, 3, 4)} <= seen[-1]


@pytest.mark.timeout(120)
def test_the_small_pieces_are_in_before_a_large_one_is_begun(row, monkeypatch):
    """However the job's message names them, and whatever chunk each is of."""
    monkeypatch.setattr(remesh, "_TAKES_LONG", 1)
    named, put, seen = [*row.merge("a"), *row.built[1:]], CloudFiles.put, {}

    def slowly(*args, **how):
        time.sleep(0.3)
        return put(*args, **how)

    monkeypatch.setattr(CloudFiles, "put", slowly)
    begins = lambda _, node: seen.setdefault(node, _nodes(row.files()))
    spy(monkeypatch, meshgen.ChunkMesher, "encoded", begins)
    row.remesh(named)
    assert seen[int(named[0])] == set(row.built[1:].tolist())


@pytest.mark.timeout(120)
@pytest.mark.parametrize("layer", [2, 4], ids=["meshed", "stitched"])
def test_a_job_that_cannot_put_a_file_fails(row, monkeypatch, layer):
    """Its message is not told done, and comes again."""
    put = CloudFiles.put

    def full(files, name, *args, **named):
        if row.cg.get_chunk_layer(np.uint64(_node(name))) == layer:
            raise OSError("no room")
        return put(files, name, *args, **named)

    monkeypatch.setattr(CloudFiles, "put", full)
    with pytest.raises(OSError, match="no room"):
        row.remesh(row.built)


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "ahead, expected, begun",
    [(1e9, [0, 1, 1, 1], [2, 3, 4, 4]), (0, [0] * 4, [1, 2, 3, 4])],
)
def test_the_voxels_of_two_chunks_at_most_are_held(
    row, monkeypatch, ahead, expected, begun
):
    """Those of the one that is meshed, and of the next, but of large ones one's alone."""
    monkeypatch.setattr(remesh, "_READ_AHEAD", ahead)
    monkeypatch.setattr(remesh, "bucket_pool", _AtOnce())
    read, held, meshed = row.volume.read, [], []
    alive = lambda *_: held.append(sum(one() is not None for one in read))
    spy(monkeypatch, meshgen_utils, "get_ws_seg_for_chunk", alive)
    spy(monkeypatch, meshgen, "ChunkMesher", lambda *_: meshed.append(len(read)))
    row.remesh(row.built)
    assert held == expected and meshed == begun


@pytest.mark.timeout(60)
def test_no_request_of_a_job_waits_for_another(row, monkeypatch):
    """One thread for them all is enough for it to end."""
    row.remesh(row.built)
    expected = row.files()
    row.clear()
    with ThreadPoolExecutor(1) as alone:
        for module in (dynamic, manifest, remesh):
            monkeypatch.setattr(module, "bucket_pool", alone)
        row.remesh(row.built)
    assert row.files() == expected
