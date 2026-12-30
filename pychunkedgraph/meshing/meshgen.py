# pylint: disable=invalid-name, missing-docstring, too-many-lines, wrong-import-order, import-outside-toplevel, no-member, c-extension-no-member

from typing import List, Optional
import os
import numpy as np
import collections
from functools import lru_cache
import datetime
import pytz
from scipy import ndimage

from concurrent.futures import ThreadPoolExecutor
from cloudfiles import CloudFiles
from cloudvolume import CloudVolume
from cloudvolume.datasource.precomputed.sharding import ShardingSpecification
import DracoPy
import zmesh
import fastremap

from pychunkedgraph.graph.chunkedgraph import ChunkedGraph  # noqa
from pychunkedgraph.graph import attributes  # noqa
from pychunkedgraph.meshing import meshgen_utils  # noqa

UTC = pytz.UTC

# Change below to true if debugging and want to see results in stdout
PRINT_FOR_DEBUGGING = False
# Change below to false if debugging and do not need to write to cloud (warning: do not deploy w/ below set to false)
WRITING_TO_CLOUD = True

REDIS_HOST = os.environ.get("REDIS_SERVICE_HOST", "localhost")
REDIS_PORT = os.environ.get("REDIS_SERVICE_PORT", "6379")
REDIS_PASSWORD = os.environ.get("REDIS_PASSWORD", "dev")
REDIS_URL = f"redis://:{REDIS_PASSWORD}@{REDIS_HOST}:{REDIS_PORT}/0"


def decode_draco_mesh_buffer(fragment):
    try:
        mesh_object = DracoPy.decode_buffer_to_mesh(fragment)
        # asarray, not array: points/faces are already ndarrays, so this is
        # zero-copy and aliases mesh_object's buffers. Callers mutate
        # "vertices" in place (transform_draco_vertices) but never read
        # mesh_object.points again, and each decode allocates its own buffer,
        # so the alias is safe.
        vertices = np.asarray(mesh_object.points)
        faces = np.asarray(mesh_object.faces)
    except ValueError as exc:
        raise ValueError("Not a valid draco mesh") from exc

    num_vertices = len(vertices)

    # For now, just return this dict until we figure out
    # how exactly to deal with Draco's lossiness/duplicate vertices
    return {
        "num_vertices": num_vertices,
        "vertices": vertices,
        "faces": faces,
        "encoding_options": mesh_object.encoding_options,
        "encoding_type": "draco",
    }


def remap_seg_using_unsafe_dict(seg, unsafe_dict):
    for unsafe_root_id in unsafe_dict.keys():
        bin_seg = seg == unsafe_root_id

        if np.sum(bin_seg) == 0:
            continue

        cc_seg, n_cc = ndimage.label(bin_seg)
        for i_cc in range(1, n_cc + 1):
            bin_cc_seg = cc_seg == i_cc

            overlaps = []
            overlaps.extend(np.unique(seg[-2, :, :][bin_cc_seg[-1, :, :]]))
            overlaps.extend(np.unique(seg[:, -2, :][bin_cc_seg[:, -1, :]]))
            overlaps.extend(np.unique(seg[:, :, -2][bin_cc_seg[:, :, -1]]))
            overlaps = np.unique(overlaps)

            linked_l2_ids = overlaps[np.isin(overlaps, unsafe_dict[unsafe_root_id])]

            if len(linked_l2_ids) == 0:
                seg[bin_cc_seg] = 0
            else:
                seg[bin_cc_seg] = linked_l2_ids[0]

    return seg


def get_remapped_segmentation(
    cg, chunk_id, mip=2, overlap_vx=1, time_stamp=None, n_threads=1
):
    """Downloads + remaps ws segmentation + resolve unclear cases

    :param cg: chunkedgraph object
    :param chunk_id: np.uint64
    :param mip: int
    :param overlap_vx: int
    :param time_stamp:
    :return: remapped segmentation
    """
    assert mip >= cg.meta.cv.mip

    sv_remapping, unsafe_dict = get_lx_overlapping_remappings(
        cg, chunk_id, time_stamp=time_stamp, n_threads=n_threads
    )

    ws_seg = meshgen_utils.get_ws_seg_for_chunk(cg, chunk_id, mip, overlap_vx)
    seg = fastremap.mask_except(ws_seg, list(sv_remapping.keys()), in_place=False)
    fastremap.remap(seg, sv_remapping, preserve_missing_labels=True, in_place=True)

    return remap_seg_using_unsafe_dict(seg, unsafe_dict)


@lru_cache(maxsize=None)
def get_higher_to_lower_remapping(cg, chunk_id, time_stamp):
    """Retrieves lx node id to sv id mappping

    :param cg: chunkedgraph object
    :param chunk_id: np.uint64
    :param time_stamp: datetime object
    :return: dictionary
    """

    def _lower_remaps(ks):
        return np.concatenate([lower_remaps[k] for k in ks])

    assert cg.get_chunk_layer(chunk_id) >= 2
    assert cg.get_chunk_layer(chunk_id) <= cg.meta.layer_count

    print(f"\n{chunk_id} ----------------\n")

    lower_remaps = {}
    if cg.get_chunk_layer(chunk_id) > 2:
        for lower_chunk_id in cg.get_chunk_child_ids(chunk_id):
            # TODO speedup
            lower_remaps.update(
                get_higher_to_lower_remapping(cg, lower_chunk_id, time_stamp=time_stamp)
            )

    rr_chunk = cg.range_read_chunk(
        chunk_id=chunk_id, properties=attributes.Hierarchy.Child, time_stamp=time_stamp
    )

    # This for-loop ensures that only the latest lx_ids are considered
    # The order by id guarantees the time order (only true for same neurons
    # but that is the case here).
    lx_remapping = {}
    all_lower_ids = set()
    for k in sorted(rr_chunk.keys(), reverse=True):
        this_child_ids = rr_chunk[k][0].value
        if this_child_ids[0] in all_lower_ids:
            continue

        all_lower_ids = all_lower_ids.union(set(list(this_child_ids)))

        if cg.get_chunk_layer(chunk_id) > 2:
            try:
                lx_remapping[k] = _lower_remaps(this_child_ids)
            except KeyError:
                # KeyErrors indicate that this id is deprecated given the
                # time_stamp
                continue
        else:
            lx_remapping[k] = this_child_ids

    return lx_remapping


@lru_cache(maxsize=None)
def get_root_lx_remapping(cg, chunk_id, stop_layer, time_stamp, n_threads=1):
    """Retrieves root to l2 node id mapping

    :param cg: chunkedgraph object
    :param chunk_id: np.uint64
    :param stop_layer: int
    :param time_stamp: datetime object
    :return: multiples
    """

    def _get_root_ids(args):
        start_id, end_id = args
        root_ids[start_id:end_id] = cg.get_roots(
            lx_ids[start_id:end_id],
            stop_layer=stop_layer,
            fail_to_zero=True,
        )

    lx_id_remap = get_higher_to_lower_remapping(cg, chunk_id, time_stamp=time_stamp)

    lx_ids = np.array(list(lx_id_remap.keys()))

    root_ids = np.zeros(len(lx_ids), dtype=np.uint64)
    n_jobs = np.min([n_threads, len(lx_ids)])
    multi_args = []
    start_ids = np.linspace(0, len(lx_ids), n_jobs + 1).astype(int)
    for i_block in range(n_jobs):
        multi_args.append([start_ids[i_block], start_ids[i_block + 1]])

    if n_jobs > 0:
        if n_threads == 1:
            for args in multi_args:
                _get_root_ids(args)
        else:
            with ThreadPoolExecutor(max_workers=n_threads) as executor:
                list(executor.map(_get_root_ids, multi_args))

    return lx_ids, np.array(root_ids), lx_id_remap


def calculate_stop_layer(cg, chunk_id):
    chunk_coords = cg.get_chunk_coordinates(chunk_id)
    chunk_layer = cg.get_chunk_layer(chunk_id)

    neigh_chunk_ids = []
    neigh_parent_chunk_ids = []

    # Collect neighboring chunks and their parent chunk ids
    # We only need to know about the parent chunk ids to figure the lowest
    # common chunk
    # Notice that the first neigh_chunk_id is equal to `chunk_id`.
    for x in range(chunk_coords[0], chunk_coords[0] + 2):
        for y in range(chunk_coords[1], chunk_coords[1] + 2):
            for z in range(chunk_coords[2], chunk_coords[2] + 2):
                # Chunk id
                try:
                    neigh_chunk_id = cg.get_chunk_id(x=x, y=y, z=z, layer=chunk_layer)
                    # Get parent chunk ids
                    parent_chunk_ids = cg.get_parent_chunk_ids(neigh_chunk_id)
                    neigh_chunk_ids.append(neigh_chunk_id)
                    neigh_parent_chunk_ids.append(parent_chunk_ids)
                except:
                    # cg.get_parent_chunk_id can fail if neigh_chunk_id is outside the dataset
                    # (only happens when cg.meta.bitmasks[chunk_layer+1] == log(max(x,y,z)),
                    # so only for specific datasets in which the # of chunks in the widest dimension
                    # just happens to be a power of two)
                    pass

    # Find lowest common chunk
    neigh_parent_chunk_ids = np.array(neigh_parent_chunk_ids)
    if chunk_layer + 1 == cg.meta.layer_count:
        stop_layer = cg.meta.layer_count
    else:
        layer_agreement = np.all(
            (neigh_parent_chunk_ids - neigh_parent_chunk_ids[0]) == 0, axis=0
        )
        stop_layer = np.where(layer_agreement)[0][0] + chunk_layer

    return stop_layer, neigh_chunk_ids


# @lru_cache(maxsize=None)
def get_lx_overlapping_remappings(cg, chunk_id, time_stamp=None, n_threads=1):
    """Retrieves sv id to layer mapping for chunk with overlap in positive
        direction (one chunk)

    :param cg: chunkedgraph object
    :param chunk_id: np.uint64
    :param time_stamp: datetime object
    :return: multiples
    """
    if time_stamp is None:
        time_stamp = datetime.datetime.now(datetime.timezone.utc)
    if time_stamp.tzinfo is None:
        time_stamp = UTC.localize(time_stamp)

    stop_layer, neigh_chunk_ids = calculate_stop_layer(cg, chunk_id)
    if PRINT_FOR_DEBUGGING:
        print(f"Stop layer: {stop_layer}")

    # Find the parent in the lowest common chunk for each l2 id. These parent
    # ids are referred to as root ids even though they are not necessarily the
    # root id.
    neigh_lx_ids = []
    neigh_lx_id_remap = {}
    neigh_root_ids = []

    safe_lx_ids = []
    unsafe_lx_ids = []
    unsafe_root_ids = []

    # This loop is the main bottleneck
    for neigh_chunk_id in neigh_chunk_ids:
        if PRINT_FOR_DEBUGGING:
            print(f"Neigh: {neigh_chunk_id} --------------")

        lx_ids, root_ids, lx_id_remap = get_root_lx_remapping(
            cg, neigh_chunk_id, stop_layer, time_stamp=time_stamp, n_threads=n_threads
        )
        neigh_lx_ids.extend(lx_ids)
        neigh_lx_id_remap.update(lx_id_remap)
        neigh_root_ids.extend(root_ids)

        if neigh_chunk_id == chunk_id:
            # The first neigh_chunk_id is the one we are interested in. All lx
            # ids that share no root id with any other lx id are "safe", meaning
            # that we can easily obtain the complete remapping (including
            # overlap) for these. All other ones have to be resolved using the
            # segmentation.
            _, u_idx, c_root_ids = np.unique(
                neigh_root_ids, return_counts=True, return_index=True
            )

            safe_lx_ids = lx_ids[u_idx[c_root_ids == 1]]
            unsafe_lx_ids = lx_ids[~np.isin(lx_ids, safe_lx_ids)]
            unsafe_root_ids = np.unique(root_ids[u_idx[c_root_ids != 1]])

    lx_root_dict = dict(zip(neigh_lx_ids, neigh_root_ids))
    root_lx_dict = collections.defaultdict(list)

    # Future sv id -> lx mapping
    sv_ids = []
    lx_ids_flat = []

    for i_root_id in range(len(neigh_root_ids)):
        root_lx_dict[neigh_root_ids[i_root_id]].append(neigh_lx_ids[i_root_id])

    # Do safe ones first
    for lx_id in safe_lx_ids:
        root_id = lx_root_dict[lx_id]
        for neigh_lx_id in root_lx_dict[root_id]:
            lx_sv_ids = neigh_lx_id_remap[neigh_lx_id]
            sv_ids.extend(lx_sv_ids)
            lx_ids_flat.extend([lx_id] * len(neigh_lx_id_remap[neigh_lx_id]))

    # For the unsafe ones we can only do the in chunk svs
    # But we will map the out of chunk svs to the root id and store the
    # hierarchical information in a dictionary
    for lx_id in unsafe_lx_ids:
        sv_ids.extend(neigh_lx_id_remap[lx_id])
        lx_ids_flat.extend([lx_id] * len(neigh_lx_id_remap[lx_id]))

    unsafe_dict = collections.defaultdict(list)
    for root_id in unsafe_root_ids:
        if np.sum(~np.isin(root_lx_dict[root_id], unsafe_lx_ids)) == 0:
            continue

        for neigh_lx_id in root_lx_dict[root_id]:
            unsafe_dict[root_id].append(neigh_lx_id)

            if neigh_lx_id in unsafe_lx_ids:
                continue

            sv_ids.extend(neigh_lx_id_remap[neigh_lx_id])
            lx_ids_flat.extend([root_id] * len(neigh_lx_id_remap[neigh_lx_id]))

    # Combine the lists for a (chunk-) global remapping
    sv_remapping = dict(zip(sv_ids, lx_ids_flat))

    return sv_remapping, unsafe_dict


def get_meshing_necessities_from_graph(cg, chunk_id: np.uint64, mip: int):
    """Given a chunkedgraph, chunk_id, and mip level, return the voxel dimensions of the chunk to be meshed (mesh_block_shape)
    and the chunk origin in the dataset in nm.

    :param cg: chunkedgraph instance
    :param chunk_id: uint64
    :param mip: int
    """
    layer = cg.get_chunk_layer(chunk_id)
    cx, cy, cz = cg.get_chunk_coordinates(chunk_id)
    mesh_block_shape = meshgen_utils.get_mesh_block_shape_for_mip(cg, layer, mip)
    voxel_resolution = cg.meta.cv.mip_resolution(mip)
    chunk_offset = (
        (cx, cy, cz) * mesh_block_shape + cg.meta.cv.mip_voxel_offset(mip)
    ) * voxel_resolution
    return layer, mesh_block_shape, chunk_offset


def calculate_quantization_bits_and_range(
    min_quantization_range, max_draco_bin_size, draco_quantization_bits=None
):
    if draco_quantization_bits is None:
        draco_quantization_bits = np.ceil(
            np.log2(min_quantization_range / max_draco_bin_size + 1)
        )
    num_draco_bins = 2**draco_quantization_bits - 1
    draco_bin_size = np.ceil(min_quantization_range / num_draco_bins)
    draco_quantization_range = draco_bin_size * num_draco_bins
    if draco_quantization_range < min_quantization_range + draco_bin_size:
        if draco_bin_size == max_draco_bin_size:
            return calculate_quantization_bits_and_range(
                min_quantization_range, max_draco_bin_size, draco_quantization_bits + 1
            )
        else:
            draco_bin_size = draco_bin_size + 1
            draco_quantization_range = draco_quantization_range + num_draco_bins
    return draco_quantization_bits, draco_quantization_range, draco_bin_size


def get_draco_encoding_settings_for_chunk(
    cg, chunk_id: np.uint64, mip: int = 2, high_padding: int = 1
):
    """Calculate the proper draco encoding settings for a chunk to ensure proper stitching is possible
    on the layer above. For details about how and why we do this, please see the meshing Readme

    :param cg: chunkedgraph instance
    :param chunk_id: uint64
    :param mip: int
    :param high_padding: int
    """
    _, mesh_block_shape, chunk_offset = get_meshing_necessities_from_graph(
        cg, chunk_id, mip
    )
    segmentation_resolution = cg.meta.cv.mip_resolution(mip)
    min_quantization_range = max(
        (mesh_block_shape + high_padding) * segmentation_resolution
    )
    max_draco_bin_size = np.floor(min(segmentation_resolution) / np.sqrt(2))
    (
        draco_quantization_bits,
        draco_quantization_range,
        draco_bin_size,
    ) = calculate_quantization_bits_and_range(
        min_quantization_range, max_draco_bin_size
    )
    draco_quantization_origin = chunk_offset - (chunk_offset % draco_bin_size)
    return {
        "quantization_bits": draco_quantization_bits,
        "compression_level": 1,
        "quantization_range": draco_quantization_range,
        "quantization_origin": draco_quantization_origin,
        "create_metadata": True,
    }


def transform_draco_vertices(mesh, encoding_settings):
    vertices = np.reshape(mesh["vertices"], (mesh["num_vertices"] * 3,))
    max_quantized_value = 2 ** encoding_settings["quantization_bits"] - 1
    draco_bin_size = encoding_settings["quantization_range"] / max_quantized_value
    assert np.equal(np.mod(draco_bin_size, 1), 0)
    assert np.equal(np.mod(encoding_settings["quantization_range"], 1), 0)
    assert np.equal(np.mod(encoding_settings["quantization_origin"], 1), 0).all()
    for coord in range(3):
        vertices[coord::3] -= encoding_settings["quantization_origin"][coord]
    vertices /= draco_bin_size
    vertices += 0.5
    np.floor(vertices, out=vertices)
    vertices *= draco_bin_size
    for coord in range(3):
        vertices[coord::3] += encoding_settings["quantization_origin"][coord]


def black_out_dust_from_segmentation(seg, dust_threshold):
    """Black out (set to 0) IDs in segmentation not on the segmentation
    border that have less voxels than dust_threshold

    :param seg: 3D segmentation (usually uint64)
    :param dust_threshold: int
    :return:
    """
    seg_ids, voxel_count = np.unique(seg, return_counts=True)
    boundary = np.concatenate(
        (
            seg[-2, :, :],
            seg[-1, :, :],
            seg[:, -2, :],
            seg[:, -1, :],
            seg[:, :, -2],
            seg[:, :, -1],
        ),
        axis=None,
    )
    seg_ids_on_boundary = np.unique(boundary)
    dust_segids = [
        sid
        for sid, ct in zip(seg_ids, voxel_count)
        if ct < int(dust_threshold) and np.isin(sid, seg_ids_on_boundary, invert=True)
    ]
    seg = fastremap.mask(seg, dust_segids, in_place=True)


class ChunkMesher:
    """The meshes of the IDs in `seg`, the voxels of a level 2 chunk and `high_padding`
    more on its far sides, each made as it is asked for. zmesh's simplifier keeps something
    from one to the next, so which points one is left with depends on those before it: only
    asked for in the order of `ids` do the same voxels give the same meshes."""

    def __init__(
        self,
        cg,
        chunk_id: np.uint64,
        seg: np.ndarray,
        mip: int,
        max_err: int,
        high_padding: int = 1,
    ) -> None:
        _, _, self._offset = get_meshing_necessities_from_graph(cg, chunk_id, mip)
        how = cg, chunk_id, mip, high_padding
        self._settings = get_draco_encoding_settings_for_chunk(*how)
        self._max_err = max_err
        self._mesher = zmesh.Mesher(cg.meta.cv.mip_resolution(mip))
        self._mesher.mesh(seg)

    def ids(self) -> List[int]:
        return self._mesher.ids()

    def encoded(self, obj_id: int) -> Optional[bytes]:
        """
        The mesh of one ID, simplified by `max_err` nm at most and encoded on the grid of
        its layer; None for one that cannot be encoded, such as one with no face left.
        Asked for once: the mesher lets go of it.
        """
        mesh = self._mesher.get(obj_id, reduction_factor=100, max_error=self._max_err)
        self._mesher.erase(obj_id)
        mesh.vertices[:] += self._offset
        vertices, faces = mesh.vertices.flatten("C"), mesh.faces.flatten("C")
        try:
            return DracoPy.encode_mesh_to_buffer(vertices, faces, **self._settings)
        except Exception:  # pylint: disable=broad-except
            return None


def chunk_initial_mesh_task(
    cg_name,
    chunk_id,
    mip=2,
    max_err=40,
    time_stamp=None,
    dust_threshold=None,
    return_frag_count=False,
    cg=None,
    cache=True,
):
    """The first meshing of a level 2 chunk: the meshes of all its nodes, in one shard."""
    if cg is None:
        cg = ChunkedGraph(graph_id=cg_name)
    result = []

    layer = cg.get_chunk_layer(chunk_id)
    cx, cy, cz = cg.get_chunk_coordinates(chunk_id)
    high_padding = 1
    assert layer == 2
    assert mip >= cg.meta.cv.mip

    cv = CloudVolume(
        f"graphene://https://localhost/segmentation/table/dummy",
        info=meshgen_utils.get_json_info(cg),
    )
    sharding_info = cv.mesh.meta.info["sharding"]["2"]
    sharding_spec = ShardingSpecification.from_dict(sharding_info)
    mesh_dst = os.path.join(cv.cloudpath, cv.mesh.meta.mesh_path, "initial", str(layer))

    result.append((chunk_id, layer, cx, cy, cz))
    if PRINT_FOR_DEBUGGING:
        print(
            "Retrieving remap table for chunk %s -- (%s, %s, %s, %s)"
            % (chunk_id, layer, cx, cy, cz)
        )
    seg = get_remapped_segmentation(
        cg, chunk_id, mip, overlap_vx=high_padding, time_stamp=time_stamp
    )
    if dust_threshold:
        black_out_dust_from_segmentation(seg, dust_threshold)
    if return_frag_count:
        return np.unique(seg).shape[0]
    mesher = ChunkMesher(cg, chunk_id, seg, mip, max_err, high_padding)
    del seg
    merged_meshes = {}
    for obj_id in mesher.ids():
        encoded = mesher.encoded(obj_id)
        if encoded is None:
            result.append(f"{obj_id} failed")
        else:
            merged_meshes[obj_id] = encoded
    result.append(len(merged_meshes))
    if WRITING_TO_CLOUD:
        shard_binary = sharding_spec.synthesize_shard(merged_meshes)
        shard_filename = cv.mesh.readers[layer].get_filename(chunk_id)
        CloudFiles(mesh_dst).put(
            shard_filename,
            shard_binary,
            content_type="application/octet-stream",
            compress=False,
            cache_control="public" if cache else "no-cache",
        )
    if PRINT_FOR_DEBUGGING:
        print("cv path", mesh_dst)
        print(", ".join(str(x) for x in result))
    return result


def get_multi_child_nodes(cg, chunk_id):
    range_read = cg.range_read_chunk(chunk_id, properties=attributes.Hierarchy.Child)

    node_ids = np.array(list(range_read.keys()))
    node_rows = np.array(list(range_read.values()))
    child_fragments = np.array(
        [
            fragment.value
            for child_fragments_for_node in node_rows
            for fragment in child_fragments_for_node
        ],
        dtype=object,
    )
    # Filter out node ids that do not have roots (caused by failed ingest tasks)
    root_ids = cg.get_roots(node_ids, fail_to_zero=True)
    # Only keep nodes with more than one child
    multi_child_mask = np.array(
        [len(fragments) > 1 for fragments in child_fragments], dtype=bool
    )
    root_id_mask = np.array([root_id != 0 for root_id in root_ids], dtype=bool)
    multi_child_node_ids = node_ids[multi_child_mask & root_id_mask]
    multi_child_children_ids = child_fragments[multi_child_mask & root_id_mask]
    # Store how many children each node has, because we will retrieve all children at once
    multi_child_num_children = [len(children) for children in multi_child_children_ids]
    child_fragments_flat = np.array(
        [
            frag
            for children_of_node in multi_child_children_ids
            for frag in children_of_node
        ]
    )
    multi_child_descendants = meshgen_utils.get_downstream_multi_child_nodes(
        cg, child_fragments_flat
    )
    start_index = 0
    multi_child_nodes = {}
    for i in range(len(multi_child_node_ids)):
        end_index = start_index + multi_child_num_children[i]
        descendents_for_current_node = multi_child_descendants[start_index:end_index]
        multi_child_nodes[multi_child_node_ids[i]] = descendents_for_current_node
        start_index = end_index

    return multi_child_nodes, multi_child_descendants
