# pylint: disable=invalid-name, missing-docstring, import-outside-toplevel

from collections import defaultdict
from datetime import datetime
from typing import List
from typing import Dict
from typing import Optional
from typing import Tuple
from typing import Sequence

import numpy as np
from cloudvolume import CloudVolume
from cloudvolume import Mesh

from .cache import ManifestCache
from .dynamic import bucket_pool
from .dynamic import dynamic_row
from .dynamic import probe_exists
from .dynamic import probe_read
from .dynamic import search_dynamic
from ..meshgen_utils import get_json_info
from ..mesh_meta import MeshMeta
from ...graph import ChunkedGraph
from ...graph.types import empty_1d
from ...graph.basetypes import NODE_ID
from ...graph import utils as misc_utils


def _del_none_keys(d: dict):
    none_keys = []
    d_new = dict(d)
    for k, v in d.items():
        if v:
            continue
        none_keys.append(k)
        del d_new[k]
    return d_new, none_keys


def _get_children(cg, node_ids: Sequence[np.uint64], children_cache: Dict):
    """
    Helper function that makes use of cache.
    `_check_skips` also needs to know about children so cache is shared between them.
    """

    if len(node_ids) == 0:
        return empty_1d.copy()
    node_ids = np.array(node_ids, dtype=NODE_ID)
    mask = np.isin(node_ids, np.fromiter(children_cache.keys(), dtype=NODE_ID))
    children_d = cg.get_children(node_ids[~mask])
    children_cache.update(children_d)

    children = [empty_1d]
    for id_ in node_ids:
        children.append(children_cache[id_])
    return np.concatenate(children)


def _get_initial_meshes(
    cg,
    shard_readers,
    node_ids: Sequence[np.uint64],
    stop_layer: int = 2,
) -> Dict:
    children_cache = {}
    result = {}
    if len(node_ids) == 0:
        return result

    manifest_cache = ManifestCache(cg.graph_id, initial=True)
    node_layers = cg.get_chunk_layers(node_ids)
    stop_layer_ids = [node_ids[node_layers == stop_layer]]

    while np.any(node_layers > stop_layer):
        stop_layer_ids.append(node_ids[node_layers == stop_layer])
        ids_ = node_ids[node_layers > stop_layer]
        ids_, skips = check_skips(cg, ids_, children_cache=children_cache)

        _result, _not_cached, _not_existing = manifest_cache.get_fragments(ids_)
        result.update(_result)

        result_ = shard_readers.initial_exists(_not_cached, return_byte_range=True)
        result_, not_existing_ = _del_none_keys(result_)

        manifest_cache.set_fragments(result_, not_existing_)
        result.update(result_)

        node_ids = _get_children(cg, _not_existing + not_existing_, children_cache)
        node_ids = np.concatenate([node_ids, skips])
        node_layers = cg.get_chunk_layers(node_ids)

    # remainder ids
    stop_layer_ids = np.concatenate(
        [*stop_layer_ids, node_ids[node_layers == stop_layer]]
    )

    _result, _not_cached, _ = manifest_cache.get_fragments(stop_layer_ids)
    result.update(_result)

    result_ = shard_readers.initial_exists(_not_cached, return_byte_range=True)
    result_, not_existing_ = _del_none_keys(result_)
    manifest_cache.set_fragments(result_, not_existing_)

    result.update(result_)
    return result


def _get_dynamic_meshes(cg, node_ids: Sequence[np.uint64]) -> Tuple[Dict, List]:
    result = {}
    not_existing = []
    if len(node_ids) == 0:
        return result, not_existing

    manifest_cache = ManifestCache(cg.graph_id, initial=False)

    result_, not_cached, not_existing_ = manifest_cache.get_fragments(node_ids)
    not_existing.extend(not_existing_)
    result.update(result_)

    own = MeshMeta(cg).dynamic_path
    found = search_dynamic(cg, not_cached, probe_exists)
    result_ = {}
    for node_id in not_cached:
        hit = found.get(int(node_id))
        if hit is None:
            not_existing.append(node_id)
            continue
        result_[node_id] = dynamic_row(own, hit.path, hit.name)

    manifest_cache.set_fragments(result_)
    result.update(result_)
    return result, np.array(not_existing, dtype=NODE_ID)


def _get_initial_and_dynamic_meshes(
    cg,
    shard_readers: Dict,
    node_ids: Sequence[np.uint64],
) -> Tuple[Dict, Dict, List]:
    if len(node_ids) == 0:
        return {}, {}, []

    node_ids = np.array(node_ids, dtype=NODE_ID)
    initial_ids, new_ids = segregate_node_ids(cg, node_ids)
    print("new_ids, initial_ids", new_ids.size, initial_ids.size)

    initial_meshes_d = _get_initial_meshes(cg, shard_readers, initial_ids)
    new_meshes_d, missing_ids = _get_dynamic_meshes(cg, new_ids)
    return initial_meshes_d, new_meshes_d, missing_ids


def check_skips(
    cg, node_ids: Sequence[np.uint64], children_cache: Optional[Dict] = None
):
    """
    If a node ID has a single child, it is considered a skip.
    Such IDs won't have meshes because the child mesh will be identical.
    """

    if children_cache is None:
        children_cache = {}

    layers = cg.get_chunk_layers(node_ids)
    skips = []
    result = [empty_1d, node_ids[layers == 2]]
    children_d = cg.get_children(node_ids[layers > 2])
    for p, c in children_d.items():
        if c.size > 1:
            result.append([p])
            children_cache[p] = c
            continue
        assert c.size == 1, f"{p} does not seem to have children."
        skips.append(c[0])

    return np.concatenate(result), np.array(skips, dtype=np.uint64)


def segregate_node_ids(cg, node_ids, node_ids_ts=None):
    """
    Group node IDs based on timestamp
    initial = created at the time of ingest
    new = created by proofreading edit operations
    `node_ids_ts` are the times they were created, read when not given.
    """

    initial_ts = MeshMeta(cg).initial_ts
    initial_mesh_dt = np.datetime64(datetime.fromtimestamp(initial_ts))
    if node_ids_ts is None:
        node_ids_ts = cg.get_node_timestamps(node_ids)
    initial_mesh_mask = node_ids_ts < initial_mesh_dt
    initial_ids = node_ids[initial_mesh_mask]
    new_ids = node_ids[~initial_mesh_mask]
    return initial_ids, new_ids


def shard_mesh_source(cg):
    """A cloud-volume mesh source whose shard readers read this table's ``initial_path``."""
    # cloud-volume resolves shards at join(info["data_dir"], info["mesh"], "initial"), so
    # reader_anchor splits initial_path into that (data_dir, mesh) pair, a migrated bucket too.
    info = get_json_info(cg)
    data_dir, mesh_dir = MeshMeta(cg).reader_anchor
    info["data_dir"] = data_dir
    info["mesh"] = mesh_dir
    return CloudVolume(  # pylint: disable=no-member
        "graphene://https://localhost/segmentation/table/dummy",
        mesh_dir=mesh_dir,
        info=info,
    ).mesh


class NodeMeshReader:
    """Reads node meshes from the dirs holding them, a copy's inherited dirs included.

    Built once per task so the shard readers keep their index caches across reads.
    """

    def __init__(self, cg):
        self._cg = cg
        self._source = shard_mesh_source(cg)

    def get(self, node_ids: Sequence[np.uint64]) -> Dict[int, Mesh]:
        """Each node's draco mesh; a node with none is absent.

        Split by ``initial_ts`` as the manifest does, so a node is read only from the
        store that holds it: new ones as files, initial ones from their shards.
        """
        node_ids = np.asarray(node_ids, dtype=NODE_ID)
        if node_ids.size == 0:
            return {}
        initial_ids, new_ids = segregate_node_ids(self._cg, node_ids)
        found = {**self.edited(new_ids), **self.initial(initial_ids)}
        return {node: Mesh.from_draco(one, segid=node) for node, one in found.items()}

    def edited(self, new_ids: np.ndarray) -> Dict[int, bytes]:
        """The mesh file of each of ``new_ids``, made by edits; one with none is absent."""
        found = search_dynamic(self._cg, new_ids, probe_read)
        return {node_id: hit.value for node_id, hit in found.items()}

    def initial(self, initial_ids: np.ndarray) -> Dict[int, bytes]:
        """The mesh of each of ``initial_ids``, nodes of the first meshing, as its shard
        holds it; one with none is absent."""
        layers = self._cg.get_chunk_layers(initial_ids).tolist()
        parts = defaultdict(list)
        for layer, node in zip(layers, initial_ids.tolist()):
            name, part = self._source.readers[layer].compute_shard_location(node)
            parts[layer, name, part].append(node)
        # A shard's index first, which its reader keeps: once for all its parts.
        for _ in bucket_pool.map(self._index, {place[:2] for place in parts}):
            pass
        found = {}
        for one in bucket_pool.map(self._part, parts, parts.values()):
            found.update(one)
        return found

    def _index(self, shard: Tuple[int, str]) -> None:
        layer, name = shard
        self._source.readers[layer].get_indices([name], path=self._shards_of(layer))

    def _part(self, place: Tuple[int, str, int], nodes: List[int]) -> Dict[int, bytes]:
        layer, *_ = place
        found = self._source.readers[layer].get_data(nodes, path=self._shards_of(layer))
        return {node: one for node, one in found.items() if one is not None}

    def _shards_of(self, layer: int) -> str:
        meta = self._source.meta
        return meta.join(meta.mesh_path, meta.sharded_mesh_dir, str(layer))


def get_mesh_paths(
    cg,
    node_ids: Sequence[np.uint64],
    stop_layer: int = 2,
) -> Dict[np.uint64, object]:
    shard_readers = shard_mesh_source(cg)

    result = {}
    node_layers = cg.get_chunk_layers(node_ids)
    while np.any(node_layers > stop_layer):
        node_ids = node_ids[node_layers > 1]
        resp = _get_initial_and_dynamic_meshes(cg, shard_readers, node_ids)
        initial_meshes_d, new_meshes_d, missing_ids = resp
        result.update(initial_meshes_d)
        result.update(new_meshes_d)
        node_ids = cg.get_children(missing_ids, flatten=True)
        node_layers = cg.get_chunk_layers(node_ids)

    # check for left over level 2 IDs
    node_ids = node_ids[node_layers > 1]
    resp = _get_initial_and_dynamic_meshes(cg, shard_readers, node_ids)
    initial_meshes_d, new_meshes_d, _ = resp
    result.update(initial_meshes_d)
    result.update(new_meshes_d)
    return result


def get_children_before_start_layer(
    cg: ChunkedGraph, node_id: np.uint64, start_layer: int, bounding_box=None
):
    if cg.get_chunk_layer(node_id) == 2:
        return np.array([node_id], dtype=NODE_ID)
    result = [empty_1d]
    parents = np.array([node_id], dtype=np.uint64)
    while parents.size:
        children = cg.get_children(parents, flatten=True)
        bound_mask = misc_utils.mask_nodes_by_bounding_box(
            cg.meta, children, bounding_box=bounding_box
        )
        layers = cg.get_chunk_layers(children)
        result.append(children[(layers <= start_layer) & bound_mask])
        parents = children[(layers > start_layer) & bound_mask]
    return np.concatenate(result)
