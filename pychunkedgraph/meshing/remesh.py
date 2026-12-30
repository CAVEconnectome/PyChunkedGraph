"""
The remesh of an edit: a mesh for each level 2 node it made, and for each node over them
of more than one child, up to a layer, one stitched of the pieces right below it. What
is over the nodes is found out ahead, beside the meshing; what the job makes is handed on
in memory and put beside the rest.

Edits in a burst share nodes, and their jobs run side by side. So a node is a job's to
stitch from when a file of the job came in below it until the job, with the node's own
file in, has looked again and found nothing new below. And whenever a file of the job came
in below a node it has put, the job sees to it that its own is in the node's place. So the
last file of a node holds all its pieces: the job of the last file below it comes after.
"""

# pylint: disable=no-member

from collections import ChainMap, defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timedelta
from functools import partial
from itertools import islice
from typing import Iterable, NamedTuple, Sequence

import fastremap
import numpy as np
from cloudfiles import CloudFiles
from kvdbclient.id_arrays import isin, setdiff1d, unique

from . import meshgen, meshgen_utils
from .manifest.cache import ManifestCache
from .manifest.dynamic import bucket_pool
from .manifest.utils import NodeMeshReader, segregate_node_ids
from .stitch import utils as su
from .stitch.worker import stitch_one
from ..fork.guard import refuse_on_fork
from ..graph import attributes
from ..graph.basetypes import NODE_ID
from ..graph.chunks.hierarchy import get_chunk_coords_over
from ..graph.edges.stale import get_ancestors
from ..graph.edges.utils import flat
from ..profiler import get_profiler

#: Voxels read beyond a chunk's far sides, so that its meshes meet those of the next one.
_PADDING = 1
#: A level 2 node of more supervoxels takes a second or more to mesh, as measured, and no
#: thread puts a file meanwhile: the mesher keeps the interpreter to itself.
_TAKES_LONG = 100
#: Pieces of more bytes take a quarter of a second or more to stitch, as measured, up to
#: ten seconds.
_STITCHED_ALONE = 500_000
#: Where a chunk's voxels take more bytes, the next one's are not read beside them.
_READ_AHEAD = 200_000_000

#: What a job finds out of the graph beside the meshing, which waits for tasks of the
#: `bucket_pool`: a thread of its own, so that no number of jobs fills that with waiting.
_beside = ThreadPoolExecutor(1, thread_name_prefix="remesh-beside")


class _Made(NamedTuple):
    """What a node was made of, and when."""

    children: np.ndarray
    at: datetime


class _Tree:
    """
    What is over the level 2 nodes of a job, up to the layer `top`. `pieces` holds what
    each node to stitch is made of: those an edit made, of more than one child. `mine` are
    the nodes whose meshes this job makes, `unsure` those over a file of its own that came
    in since the job last saw what is in their place. `initial` holds the meshes the first
    meshing made of pieces; those of all other pieces are other jobs'.
    """

    def __init__(
        self, cg, reader: Future, nodes: np.ndarray, top: int, time_stamp
    ) -> None:
        self.pieces: dict[int, list[int]] = {}
        self.initial: dict[int, bytes] = {}
        self.mine: set[int] = set(nodes.tolist())
        self.unsure: set[int] = set()
        self._edited: set[int] = set()
        self._cg, self._reader, self._top, self._at = cg, reader, top, time_stamp
        self.nodes = self._known = nodes
        self.look(())
        # All there is over them as the job begins: what the edit made is among it, over a
        # node it kept too.
        self.mine.update(self.pieces)

    def look(self, came: Iterable[int]) -> list[int]:
        """
        The nodes over the job's own now that are for it to stitch, the lowest first.
        Those over any of `came`, whose files came in since the last look, are from now
        on, and `unsure`. Any other made since is of a later edit, whose job begins with
        all other files of this one in, and is left to that. One read of the graph tells
        it where all are known.
        """
        while True:
            over = self._cg.get_parents(
                self._known, time_stamp=self._at, fail_to_zero=True
            )
            if not self._learn(setdiff1d(over, self._known)):
                break
        parent = dict(zip(self._known.tolist(), over.tolist()))
        now, front = set(), set(self.nodes.tolist())
        while front:
            front = {parent[node] for node in front if node in parent}
            now |= front
        now, fresh = sorted(now.intersection(self.pieces), key=self._place), set(came)
        for node in now:
            if not fresh.isdisjoint(self.pieces[node]):
                fresh.add(node)
                self.unsure.add(node)
        self.mine |= fresh
        return [node for node in now if node in self.mine]

    def by_others(self, nodes: Iterable[int]) -> set[int]:
        """The pieces of `nodes` whose meshes other jobs make."""
        pieces = {piece for node in nodes for piece in self.pieces[node]}
        return (pieces & self._edited) - self.mine

    def _place(self, node: int) -> tuple[int, np.uint64, int]:
        node = np.uint64(node)
        return self._cg.get_chunk_layer(node), self._cg.get_chunk_id(node), int(node)

    def _learn(self, parents: np.ndarray) -> bool:
        """
        Find out what `parents` and those over them are made of; whether there was any.
        One with no row yet, its own or one below it, of an edit half written, stays
        unknown: that edit's job begins later, and finds all that this one has made.
        """
        cg = self._cg
        parents = parents[parents != 0]
        parents = parents[cg.get_chunk_layers(parents) <= self._top]
        over = get_ancestors(cg, parents, self._top, self._at)
        over = setdiff1d(np.concatenate([parents, over]), self._known)
        found = _read(cg, over)
        several = {
            int(node): one.children
            for node, one in _by_edits(cg, found).items()
            if len(one.children) > 1
        }
        half = self._take(several) if several else set()
        whole = np.array([one for one in found if int(one) not in half], dtype=NODE_ID)
        self._known = np.concatenate([self._known, whole])
        return whole.size > 0

    def _take(self, several: dict[int, np.ndarray]) -> set[int]:
        """Have each node of `several`, given with its children, stitched, but for those
        over a node with no row yet, which are returned."""
        cg = self._cg
        pieces = meshgen_utils.get_downstream_multi_child_nodes(
            cg, np.concatenate(list(several.values()))
        )
        parts = np.split(pieces, np.cumsum([len(one) for one in several.values()])[:-1])
        self._edited.update(several)
        held = np.array([*self._edited, *self.initial], dtype=NODE_ID)
        new = setdiff1d(pieces, held)
        made = _read(cg, new)
        edited = _by_edits(cg, made)
        self._edited.update(map(int, edited))
        initial = np.array([node for node in made if node not in edited], NODE_ID)
        self.initial.update(self._reader.result().initial(initial))
        # A piece over level 2 has several children, unless its row came in just now.
        late = {
            int(node)
            for node, layer in zip(new, cg.get_chunk_layers(new))
            if node not in made or (layer > 2 and len(made[node].children) == 1)
        }
        made_of = dict(zip(several, (part.tolist() for part in parts)))
        half = {node for node, part in made_of.items() if not late.isdisjoint(part)}
        self.pieces.update((n, part) for n, part in made_of.items() if n not in half)
        return half


class _Files:
    """The meshes one job made, kept for the stitches over them, each put into its file by
    a task of its own."""

    def __init__(self, cg, path: str) -> None:
        self.meshes: dict[int, bytes] = {}
        self._cg, self._asked = cg, []
        bucket = CloudFiles(path)
        self._put = partial(bucket.put, compress=False, cache_control="public")

    def put(self, node: int, mesh: bytes, content_type: str | None = None) -> str:
        """Have `mesh` put under the name of `node`, which is returned."""
        self.meshes[node] = mesh
        name = meshgen_utils.get_mesh_name(self._cg, np.uint64(node))
        self._asked.append(bucket_pool.submit(self._put, name, mesh, content_type))
        return name

    def wait(self) -> None:
        """Return once every file so far is in, or raise what kept one out."""
        for asked in self._asked:
            asked.result()
        self._asked.clear()


def remeshing(
    cg,
    l2_node_ids: Sequence[np.uint64],
    cv_unsharded_mesh_path: str,
    stop_layer: int | None = None,
    mip: int = 2,
    max_err: int = 40,
    time_stamp: datetime | None = None,
) -> None:
    """
    Mesh the nodes of `l2_node_ids` an edit made, at `mip`, and stitch the nodes over all
    of them up to `stop_layer`, by default the top: a file each in the directory
    `cv_unsharded_mesh_path`. The parents are those as of `time_stamp`, by default those
    there are once the job's files are in.
    """
    refuse_on_fork(cg, "remeshing")
    nodes = unique(np.asarray(l2_node_ids, dtype=NODE_ID))
    if nodes.size == 0:
        return
    reader = bucket_pool.submit(NodeMeshReader, cg)
    top = stop_layer or cg.meta.layer_count
    tree = _beside.submit(_Tree, cg, reader, nodes, top, time_stamp)
    files = _Files(cg, cv_unsharded_mesh_path)
    _mesh(cg, _by_edits(cg, _read(cg, nodes)), files, mip, max_err)
    names = _stitch(cg, reader.result(), tree.result(), files, mip)
    ManifestCache(cg.graph_id, initial=False).set_fragments(names)


def _read(cg, nodes: np.ndarray) -> dict[np.uint64, _Made]:
    """What each of `nodes` was made of; one with no row is no node, or not yet."""
    if nodes.size == 0:
        return {}
    rows = cg.client.read_nodes(node_ids=nodes, properties=attributes.Hierarchy.Child)
    return {node: _Made(one.value, one.timestamp) for node, (one, *_) in rows.items()}


def _by_edits(cg, made: dict[np.uint64, _Made]) -> dict[np.uint64, _Made]:
    """Those of `made` an edit made. One of the first meshing is only on the way to them,
    as its mesh is in the shards."""
    created = np.array([one.at for one in made.values()], "datetime64")
    _, edited = segregate_node_ids(cg, np.array(list(made), dtype=NODE_ID), created)
    return {node: made[node] for node in edited}


def _mesh(
    cg, made: dict[np.uint64, _Made], files: _Files, mip: int, max_err: int
) -> None:
    """
    Put the mesh of each level 2 node of `made` into `files`, chunk by chunk, the one with
    the largest node last. The voxels of the next chunk are read while one is meshed, and
    no more; those of a large one only once the mesher has let go of the ones before.
    """

    def size(node: int) -> int:
        return made[np.uint64(node)].children.size

    def ask(chunk_id: np.uint64) -> Future:
        read = meshgen_utils.get_ws_seg_for_chunk
        return bucket_pool.submit(read, cg, chunk_id, mip, _PADDING)

    chunks = defaultdict(dict)
    for node in sorted(made, key=size, reverse=True):
        chunks[cg.get_chunk_id(node)][node] = made[node]
    left = map(ask, reversed(chunks))
    asked = deque(islice(left, 1))
    for chunk_id, nodes in reversed(chunks.items()):
        # The next only now: asked for with these, they would hold them up.
        beside = asked[0].result().nbytes <= _READ_AHEAD
        asked.extend(islice(left, int(beside)))
        # Under no name here, so that the voxels are let go of once the mesher has them.
        mesher = meshgen.ChunkMesher(
            cg,
            chunk_id,
            _by_node(cg, chunk_id, nodes, asked.popleft().result()),
            mip,
            max_err,
        )
        asked.extend(islice(left, int(not beside)))
        for node in mesher.ids():
            if size(node) > _TAKES_LONG:
                files.wait()
            mesh = mesher.encoded(node)
            if mesh is not None:
                files.put(node, mesh)


def _by_node(
    cg, chunk_id: np.uint64, nodes: dict[np.uint64, _Made], seg: np.ndarray
) -> np.ndarray:
    """
    `seg`, the voxels of a chunk and `_PADDING` more on its far sides, each supervoxel's
    by the ID of the one of `nodes` over it, any other's 0. One beyond the far sides goes
    by the node of the chunk it is one object with as of that node's time, so that the
    mesh is open there and meets the next chunk's.
    """
    ids = np.array(list(nodes), dtype=NODE_ID)
    supervoxels, owners = flat([nodes[node].children for node in ids], ids)
    at = max(one.at for one in nodes.values()) + timedelta(milliseconds=1)
    into, unsure = _across(cg, chunk_id, seg, supervoxels, owners, at)
    into.update(zip(supervoxels, owners))
    fastremap.mask_except(seg, list(into), in_place=True)
    fastremap.remap(seg, into, preserve_missing_labels=True, in_place=True)
    return meshgen.remap_seg_using_unsafe_dict(seg, unsure)


def _across(
    cg,
    chunk_id: np.uint64,
    seg: np.ndarray,
    supervoxels: np.ndarray,
    owners: np.ndarray,
    at: datetime,
) -> tuple[dict[np.uint64, np.uint64], dict[np.uint64, list[np.uint64]]]:
    """
    The supervoxels beyond the chunk's far sides, each with the node, one of `owners` of
    `supervoxels`, that shares an ancestor with it at the layer of the first chunk over
    both. Where the chunk has more nodes under that ancestor, the supervoxel goes by the
    ancestor's ID, and that one's nodes are the second answer: the voxels tell which.
    """
    last, beyond = _on_far_sides(seg, -1 - _PADDING), _on_far_sides(seg, -1)
    facing, beyond = unique(owners[isin(supervoxels, last)]), beyond[beyond != 0]
    if facing.size == 0 or beyond.size == 0:
        return {}, {}
    layer, _ = meshgen.calculate_stop_layer(cg, chunk_id)
    ends = np.concatenate([facing, beyond])
    tops = cg.get_roots(ends, stop_layer=layer, time_stamp=at, fail_to_zero=True)
    over_facing, over_beyond = np.split(tops, [facing.size])
    # A node with no ancestor as of its time is one object with nothing across.
    shared = (over_facing != 0) & isin(over_facing, over_beyond)
    several = _over_several(cg, chunk_id, unique(over_facing[shared]))
    into, unsure = {}, defaultdict(list)
    for node, over in zip(facing[shared], over_facing[shared]):
        if over in several:
            unsure[over].append(node)
        name = over if over in several else node
        into.update(dict.fromkeys(beyond[over_beyond == over], name))
    return into, unsure


def _on_far_sides(seg: np.ndarray, plane: int) -> np.ndarray:
    """The IDs in the voxels of the plane `plane`, from the end, along each axis."""
    sides = seg[plane, :, :], seg[:, plane, :], seg[:, :, plane]
    return unique(np.concatenate([side.ravel() for side in sides]))


def _over_several(cg, chunk_id: np.uint64, tops: np.ndarray) -> set[np.uint64]:
    """Those of `tops` over more than one level 2 node of the chunk: their child lists
    read down, a layer a read, into the chunks over it alone."""
    here = np.array([cg.get_chunk_coordinates(chunk_id)])
    count, nodes, under = dict.fromkeys(tops, 0), tops, tops
    while nodes.size:
        low = cg.get_chunk_layers(nodes) == 2
        for top in under[low]:
            count[top] += 1
        nodes, under = nodes[~low], under[~low]
        listed = cg.get_children(nodes)
        nodes, under = flat([listed[node] for node in nodes], under)
        layers, at = cg.get_chunk_layers_and_coordinates(nodes)
        rows = np.repeat(here, nodes.size, axis=0)
        over = get_chunk_coords_over(cg.meta, rows, np.full(nodes.size, 2), layers)
        near = (over == at).all(axis=1)
        nodes, under = nodes[near], under[near]
    return {top for top, number in count.items() if number > 1}


def _stitch(
    cg, reader: NodeMeshReader, tree: _Tree, files: _Files, mip: int
) -> dict[int, str]:
    """
    Put the mesh of each node over the job's own into `files`; their names, by node.

    In rounds, from the lowest layer up: each looks what is over the job's nodes and reads
    what other jobs have made, and stitches the nodes that are of other pieces than they
    last were. The first looks while the level 2 files are on their way, and stitches once
    they are in, as from then on the object can be shown whole.

    A node goes out beside its pieces, so another job can still put it as it was without
    them. So where a file of this job came in below a node, the round after puts the node
    once more if another file is in its place; as that begins a layer higher, it ends.

    A node that takes long is stitched in a round with nothing else on its way. A file
    that came in below it meanwhile is of a job that comes to the node after that: it is
    left to that one, which finds all there is of this one's.
    """
    info = su.MipInfo.from_meta(cg.meta, mip)
    last, names, came = {}, {}, set(tree.nodes.tolist())
    put = came

    def there(nodes: Iterable[int]) -> dict[int, bytes]:
        """The files there are of `nodes` now."""
        return reader.edited(np.array(sorted(nodes), dtype=NODE_ID))

    while True:
        now = tree.look(came)
        others, own = tree.by_others(now), tree.unsure & last.keys() & set(now)
        found = there(others | own)
        theirs = {one: found[one] for one in others if one in found}
        known = ChainMap(theirs, files.meshes, tree.initial)
        files.wait()
        for node in now:
            held = {one: known[one] for one in tree.pieces[node] if one in known}
            long = sum(map(len, held.values())) > _STITCHED_ALONE
            mesh, anew = files.meshes.get(node), held != last.get(node)
            if anew and long and put:
                break
            tree.unsure.discard(node)
            if anew:
                mesh = _stitched(cg, node, tree.pieces[node], held, info)
                if mesh is None:
                    continue
                if long:
                    after = there(tree.by_others([node]))
                    if any(known.get(one) != file for one, file in after.items()):
                        tree.mine.remove(node)
                        break
                last[node] = held
            elif node not in own or found.get(node) == mesh:
                tree.mine.remove(node)
                continue
            names[node] = files.put(node, mesh, "application/octet-stream")
            put.add(node)
            if long:
                break
        else:
            if not put:
                return names
        files.wait()
        came, put = put, set()


def _stitched(
    cg, node: int, pieces: list[int], held: dict[int, bytes], info: su.MipInfo
) -> bytes | None:
    """
    The mesh of `node`, stitched of those of its `pieces`, which `held` has. None where a
    piece above level 2 is missing. A level 2 node has none where it has no voxel at the
    mip, or its own edit's job has not made it yet.
    """
    lost = np.array([one for one in pieces if one not in held], dtype=NODE_ID)
    if not held or np.any(cg.get_chunk_layers(lost) > 2):
        return None
    node = np.uint64(node)
    chunk_id, layer = cg.get_chunk_id(node), cg.get_chunk_layer(node)
    boundary = su.compute_merge_boundary(cg.meta, chunk_id, info, _PADDING)
    args = get_profiler(), cg.meta, dict(held), node, pieces, boundary, layer, info
    return stitch_one(*args)[1]
