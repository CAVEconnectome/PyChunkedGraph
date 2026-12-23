# pylint: disable=invalid-name, missing-docstring, too-many-locals, c-extension-no-member

from __future__ import annotations

import datetime, random
from dataclasses import dataclass
from typing import Callable
from typing import Dict
from typing import List
from typing import Tuple
from typing import Iterable
from typing import Set
from collections import defaultdict

import fastremap
import numpy as np
from kvdbclient.overlap import Begun

from ... import get_logger
from ...profiler import HierarchicalProfiler, get_profiler

from .. import types
from .. import attributes
from ..cache import Rows, beside, id_maker, new_nodes, pending_rows, set_children
from ..cache import set_cross_edges, state_added, state_level2, swap_ids
from ..cache import take, written_rows
from ..edges import (
    Staleness,
    get_ancestors,
    get_latest_edges_wrapper,
)
from ...debug.utils import sanity_check_single
from ..edges import get_new_nodes, resolve_names
from ..edges.stale import _lines, left_out
from ..edges.utils import active_pairs, concatenate_cross_edge_dicts
from ..edges.utils import cx_columns, cx_rows, in2d_either_way, listing_index
from ..edges.utils import merge_cross_edge_dicts
from .. import basetypes
from ..utils import find_sorted, flatgraph, unique
from .. import serializers
from .dry_run import is_dry_run
from .repair.exceptions import DamagedHierarchy
from .repair.proof import Evidence, refuse_left_out, unbacked, unresolved_damage
from .repair.records import Damage, Finding, integrity_cell
from .utils import _analyze_affected_edges, _changed_sources, _get_descendants_batch
from .utils import _init_old_hierarchy, flip_ids

logger = get_logger(__name__)


def _checked(
    cg,
    create_parents: "CreateParentNodes",
    new_roots: Iterable[int],
    *,
    check: Callable[..., None],
) -> None:
    """
    The checks after a rebuild, each raising what it finds as damage: of its new nodes,
    then, but in stitch mode, `check`, the gate, on the edit's facts and its own
    `Staleness`.
    """
    # pylint: disable=protected-access
    facts = create_parents.facts(new_roots)
    try:
        create_parents.check_new_nodes()
    except (AssertionError, RuntimeError) as err:
        found = Finding(Damage.FAILED_CHECK, cg.meta.layer_count, new_roots)
        raise DamagedHierarchy(str(err), [found]) from err
    if create_parents.stitch_mode:
        return
    check(cg, facts, create_parents._stale_partners)


def _get_relevant_components(edges: np.ndarray, svs: np.ndarray) -> Tuple:
    edges = np.concatenate([edges, np.vstack([svs, svs]).T]).astype(basetypes.NODE_ID)
    graph, _, _, graph_ids = flatgraph.build_gt_graph(edges, make_directed=True)
    ccs = flatgraph.connected_components(graph)
    relevant_ccs = []
    # remove if connected component contains no sources or no sinks
    # when merging, there must be only two components
    for cc_idx in ccs:
        cc = graph_ids[cc_idx]
        if np.any(np.isin(svs, cc)):
            relevant_ccs.append(cc)
    assert len(relevant_ccs) == 2, "must be 2 components"
    return relevant_ccs


def merge_preprocess(
    cg,
    *,
    subgraph_edges: np.ndarray,
    supervoxels: np.ndarray,
    parent_ts: datetime.datetime = None,
) -> np.ndarray:
    """
    Check and return inactive edges in the subgraph.
    """
    subgraph_edges = np.asarray(subgraph_edges, dtype=basetypes.NODE_ID).reshape(-1, 2)
    active = active_pairs(cg, subgraph_edges, parent_ts)
    active_edges, inactive_edges = subgraph_edges[active], subgraph_edges[~active]
    relevant_ccs = _get_relevant_components(active_edges, supervoxels)
    _inactive = [types.empty_2d]
    # source to sink edges
    source_mask = np.isin(inactive_edges[:, 0], relevant_ccs[0])
    sink_mask = np.isin(inactive_edges[:, 1], relevant_ccs[1])
    _inactive.append(inactive_edges[source_mask & sink_mask])

    # sink to source edges
    sink_mask = np.isin(inactive_edges[:, 1], relevant_ccs[0])
    source_mask = np.isin(inactive_edges[:, 0], relevant_ccs[1])
    _inactive.append(inactive_edges[source_mask & sink_mask])
    _inactive = np.concatenate(_inactive).astype(basetypes.NODE_ID)
    return np.unique(_inactive, axis=0) if _inactive.size else types.empty_2d


def check_fake_edges(
    cg,
    *,
    atomic_edges: Iterable[np.ndarray],
    inactive_edges: Iterable[np.ndarray],
    time_stamp: datetime.datetime,
    parent_ts: datetime.datetime = None,
) -> Tuple[Iterable[np.ndarray], Iterable]:
    """if no inactive edges found, add user input as fake edge."""
    if inactive_edges.size:
        roots = np.unique(
            cg.get_roots(
                np.unique(inactive_edges),
                assert_roots=True,
                time_stamp=parent_ts,
            )
        )
        assert len(roots) == 2, (
            f"edges must be from 2 roots; got {len(roots)} "
            f"({roots.tolist()}); inactive_edge_count={len(inactive_edges)}"
        )
        return inactive_edges, []

    rows = []
    supervoxels = atomic_edges.ravel()
    # fake edges are stored with l2 chunks
    chunk_ids = cg.get_chunk_ids_from_node_ids(
        cg.get_parents(supervoxels, time_stamp=parent_ts)
    )
    sv_l2chunk_id_d = dict(zip(supervoxels.tolist(), chunk_ids))
    for edge in atomic_edges:
        id1, id2 = sv_l2chunk_id_d[edge[0]], sv_l2chunk_id_d[edge[1]]
        val_dict = {}
        val_dict[attributes.Connectivity.FakeEdges] = np.array(
            [[edge]], dtype=basetypes.NODE_ID
        )
        id1 = serializers.serialize_uint64(id1, fake_edges=True)
        rows.append(
            cg.client.mutate_row(
                id1,
                val_dict,
                time_stamp=time_stamp,
            )
        )
        val_dict = {}
        val_dict[attributes.Connectivity.FakeEdges] = np.array(
            [edge[::-1]], dtype=basetypes.NODE_ID
        )
        id2 = serializers.serialize_uint64(id2, fake_edges=True)
        rows.append(
            cg.client.mutate_row(
                id2,
                val_dict,
                time_stamp=time_stamp,
            )
        )
    return atomic_edges, rows


def components(pairs: Iterable, ids: np.ndarray) -> list[np.ndarray]:
    """The groups `pairs` join, each of `ids` in one, alone in its own when unpaired."""
    pairs = np.asarray(pairs, dtype=basetypes.NODE_ID).reshape(-1, 2)
    ids = np.asarray(ids, dtype=basetypes.NODE_ID)
    edges = np.concatenate([pairs, np.column_stack([ids, ids])])
    graph, _, _, graph_ids = flatgraph.build_gt_graph(edges, make_directed=True)
    return [graph_ids[one] for one in flatgraph.connected_components(graph)]


def new_ids_by_chunk(cg, chunks: Iterable[int]) -> dict[int, list]:
    """
    Placeholder IDs in each chunk of `chunks`, as many as it is listed there, from the
    maker of the edit open on `cg`; a writing `finish` makes them real. The chunks are
    asked in a random order.
    """
    chunks = np.asarray(chunks, dtype=basetypes.NODE_ID)
    unique, counts = np.unique(chunks, return_counts=True)
    asked = list(zip(unique.tolist(), counts.tolist()))
    random.shuffle(asked)
    return {chunk: list(take(cg, chunk, count)) for chunk, count in asked}


def add_edges(
    cg,
    *,
    atomic_edges: Iterable[np.ndarray],
    operation_id: np.uint64 = None,
    time_stamp: datetime.datetime = None,
    parent_ts: datetime.datetime = None,
    allow_same_segment_merge=False,
    stitch_mode: bool = False,
    check: Callable[..., None],
    ahead: Callable[..., Begun | None] | None = None,
):
    """
    The edit joining the supervoxel pairs `atomic_edges`. `check`, the gate, judges what
    it made; `ahead`, the gate's too, begins beside the build what of that needs nothing
    the build makes.
    """
    state_added(cg, atomic_edges)
    edges, l2_cross_edges_d = _analyze_affected_edges(
        cg, atomic_edges, parent_ts=parent_ts
    )
    l2ids = np.unique(edges)
    state_level2(cg, l2ids)
    if not allow_same_segment_merge and not stitch_mode:
        roots = cg.get_roots(l2ids, assert_roots=True, time_stamp=parent_ts)
        assert np.unique(roots).size >= 2, (
            f"L2 IDs must belong to different roots; "
            f"l2ids={l2ids.tolist()} all share root={np.unique(roots).tolist()}; "
            f"parent_ts={parent_ts} op={operation_id}"
        )

    new_old_id_d = defaultdict(set)
    old_new_id_d = defaultdict(set)
    old_hierarchy_d = _init_old_hierarchy(cg, l2ids, parent_ts=parent_ts)
    atomic_children_d = cg.get_children(l2ids)
    cross_edges_d = merge_cross_edge_dicts(
        cg.get_cross_chunk_edges(l2ids, time_stamp=parent_ts), l2_cross_edges_d
    )
    groups = components(edges, l2ids)
    chunks = [int(cg.get_chunk_id(l2ids_[0])) for l2ids_ in groups]
    chunk_new_ids_map = new_ids_by_chunk(cg, chunks)

    new_l2_ids = []
    for l2ids_, chunk in zip(groups, chunks):
        new_id = chunk_new_ids_map[chunk].pop()
        new_l2_ids.append(new_id)
        new_old_id_d[new_id].update(l2ids_)
        for id_ in l2ids_:
            old_new_id_d[id_].add(new_id)

        merged_children = [atomic_children_d[l2id] for l2id in l2ids_]
        merged_children = np.concatenate(merged_children).astype(basetypes.NODE_ID)
        set_children(cg, new_id, merged_children, time_stamp=time_stamp)

    # update cross chunk edges by replacing old_ids with new
    # this can be done only after all new IDs have been created
    for new_id, l2ids_ in zip(new_l2_ids, groups):
        new_cx_edges_d = {}
        cx_edges = [cross_edges_d[l2id] for l2id in l2ids_]
        cx_edges_d = concatenate_cross_edge_dicts(cx_edges, unique=True)
        temp_map = {k: next(iter(v)) for k, v in old_new_id_d.items()}
        for layer, edges in cx_edges_d.items():
            edges = fastremap.remap(edges, temp_map, preserve_missing_labels=True)
            new_cx_edges_d[layer] = edges
            assert np.all(edges[:, 0] == new_id), (
                f"layer {layer} cross-edges[:, 0] must equal new_id={new_id}; "
                f"got unique values {np.unique(edges[:, 0]).tolist()}"
            )
        set_cross_edges(cg, new_id, new_cx_edges_d, time_stamp=time_stamp)

    profiler = get_profiler()
    profiler.reset()
    with profiler.profile("run"):
        create_parents = CreateParentNodes(
            cg,
            new_l2_ids=new_l2_ids,
            old_hierarchy_d=old_hierarchy_d,
            new_old_id_d=new_old_id_d,
            old_new_id_d=old_new_id_d,
            operation_id=operation_id,
            time_stamp=time_stamp,
            parent_ts=parent_ts,
            stitch_mode=stitch_mode,
            profiler=profiler,
            ahead=ahead,
        )
        new_roots = create_parents.run()

    new_roots, new_l2_ids, rows = create_parents.finish(new_roots, check)
    return new_roots, new_l2_ids, rows


def _split_l2_agglomeration(
    cg,
    operation_id: int,
    agg: types.Agglomeration,
    removed_edges: np.ndarray,
    parent_ts: datetime.datetime = None,
):
    """
    For a given L2 id, remove given edges; calculate new connected components.
    """
    chunk_edges = agg.in_edges.get_pairs()
    chunk_edges = chunk_edges[~in2d_either_way(chunk_edges, removed_edges)]

    cross_edges = agg.cross_edges.get_pairs()
    # stored reads only: the segment's state before the edit began
    parents = cg.get_parents(cross_edges[:, 0], time_stamp=parent_ts, stored=True)

    # if there are cross edges, there must be a single parent.
    # if there aren't any, there must be no parents. XOR these 2 conditions.
    err = (
        f"got cross edges from more than one l2 node; op {operation_id}; "
        f"unique_parents={np.unique(parents).tolist()} "
        f"cross_edges_count={cross_edges.shape[0]}"
    )
    assert (np.unique(parents).size == 1) != (cross_edges.size == 0), err

    if cross_edges.size:
        # inactive edges must be filtered out: the parent climbs with its partners,
        # its root first
        roots = cg.get_roots(
            np.concatenate([parents[:1], cross_edges[:, 1]]),
            stored=True,
            time_stamp=parent_ts,
        )
        active_mask = roots[1:] == roots[0]
        cross_edges = cross_edges[active_mask]
        cross_edges = cross_edges[~in2d_either_way(cross_edges, removed_edges)]
    return components(chunk_edges, agg.supervoxels), cross_edges


def _refuse_dropped(
    cg,
    stored: Dict[int, Dict[int, np.ndarray]],
    aggs: Dict[int, types.Agglomeration],
    operation_id,
    parent_ts,
) -> None:
    """
    Fail a split, before it makes any new ID, on a cx edge of `stored`, those of the level
    2 nodes it replaces, that no active pair of theirs, in `aggs` by node, leads to. The
    new nodes' cx edges come from the active pairs alone, so that one would go with none
    of its pairs cut: it is false, or a wrong parent over one of its ends hides them. For
    a stale cx partner each node now in its place is asked.
    """
    evidence = Evidence(cg, parent_ts, types.empty_2d)
    evidence.given({node: agg.cross_edges.get_pairs() for node, agg in aggs.items()})
    cells = ((n, at, e[:, 1]) for n, held in stored.items() for at, e in held.items())
    nodes, layers, partners = cx_columns(cells)
    found = unbacked(cg, nodes, layers, partners, evidence)
    if not found:
        return
    unled = np.unique(np.concatenate([one.ids[1:] for one in found]))
    judged = Staleness(cg, parent_ts)
    # A pair's climb ended at each of the others, so none of them is stale.
    judged.current(np.setdiff1d(partners, unled))
    stale = judged.among(unled)
    left = [(one, one.ids[1:][~np.isin(one.ids[1:], stale)]) for one in found]
    left = [Finding(f.kind, f.layer, [f.nodes[0], *ids]) for f, ids in left if ids.size]
    if not left:
        now, _ = get_latest_edges_wrapper(
            cg,
            concatenate_cross_edge_dicts(stored.values()),
            parent_ts=parent_ts,
            judged=judged,
            unresolved=unresolved_damage(cg, parent_ts),
        )
        # One node over all a stale partner held takes its place with no pair asked.
        layers = np.repeat(list(now), [len(edges) for edges in now.values()])
        nodes, partners = np.concatenate(list(now.values())).T
        left = unbacked(cg, nodes, layers, partners, evidence)
    if left:
        raise DamagedHierarchy.of(
            f"OP {operation_id}: the split's level 2 nodes hold cx edges no active"
            f" supervoxel edge backs at layers {sorted({f.layer for f in left})}",
            left,
        )


def _filter_component_cross_edges(
    component_ids: np.ndarray, cross_edges: np.ndarray, cross_edge_layers: np.ndarray
) -> Dict[int, np.ndarray]:
    """
    Filters cross edges for a connected component `cc_ids`
    from `cross_edges` of the complete chunk.
    """
    mask = np.isin(cross_edges[:, 0], component_ids)
    cross_edges_ = cross_edges[mask]
    cross_edge_layers_ = cross_edge_layers[mask]
    edges_d = {}
    for layer in np.unique(cross_edge_layers_):
        edge_m = cross_edge_layers_ == layer
        _cross_edges = cross_edges_[edge_m]
        if _cross_edges.size:
            edges_d[layer] = _cross_edges
    return edges_d


def remove_edges(
    cg,
    *,
    atomic_edges: Iterable[np.ndarray],
    operation_id: basetypes.OPERATION_ID = None,  # type: ignore
    time_stamp: datetime.datetime = None,
    parent_ts: datetime.datetime = None,
    check: Callable[..., None],
    ahead: Callable[..., Begun | None] | None = None,
):
    """The edit cutting the supervoxel pairs `atomic_edges`; `check` and `ahead` as
    `add_edges` takes them."""
    edges, _ = _analyze_affected_edges(cg, atomic_edges, parent_ts=parent_ts)
    l2ids = unique(edges)
    state_level2(cg, l2ids)
    roots = cg.get_roots(l2ids, assert_roots=True, time_stamp=parent_ts)
    unique_roots, counts = unique(roots, return_counts=True)
    assert unique_roots.size == 1, (
        f"L2 IDs must belong to same root; got root→l2_count="
        f"{dict(zip(unique_roots.tolist(), counts.tolist()))}; "
        f"parent_ts={parent_ts} op={operation_id}"
    )

    stored = beside(cg, lambda: cg.get_cross_chunk_edges(l2ids, time_stamp=parent_ts))
    l2id_agglomeration_d, _ = cg.get_l2_agglomerations(
        l2ids, active=True, time_stamp=parent_ts
    )
    removed_edges = np.asarray(atomic_edges).astype(basetypes.NODE_ID)
    off = [agg.inactive_cross_edges for agg in l2id_agglomeration_d.values()]
    off = np.concatenate(off)
    off = off[~in2d_either_way(off, removed_edges)]
    missed = beside(cg, lambda: left_out(cg, off, parent_ts))
    stored = stored.result()
    _refuse_dropped(cg, stored, l2id_agglomeration_d, operation_id, parent_ts)
    new_old_id_d = defaultdict(set)
    old_new_id_d = defaultdict(set)
    old_hierarchy_d = _init_old_hierarchy(cg, l2ids, parent_ts=parent_ts)
    chunk_id_map = dict(zip(l2ids.tolist(), cg.get_chunk_ids_from_node_ids(l2ids)))

    new_l2_ids = []
    atomic_cx_edges_d = {}
    for id_ in l2ids:
        agg = l2id_agglomeration_d[id_]
        ccs, cross_edges = _split_l2_agglomeration(
            cg, operation_id, agg, removed_edges, parent_ts
        )
        new_parents = take(cg, chunk_id_map[agg.node_id], len(ccs))

        cross_edge_layers = cg.get_cross_chunk_edges_layer(cross_edges)
        for i_cc, cc in enumerate(ccs):
            new_id = new_parents[i_cc]
            new_l2_ids.append(new_id)
            new_old_id_d[new_id].add(id_)
            old_new_id_d[id_].add(new_id)
            set_children(cg, new_id, cc, time_stamp=time_stamp)
            atomic_cx_edges_d[new_id] = _filter_component_cross_edges(
                cc, cross_edges, cross_edge_layers
            )

    # lift supervoxel cross edges to L2
    # this can be done only after all new IDs have their children
    for new_id in new_l2_ids:
        new_cx_edges_d = {}
        for layer, edges in atomic_cx_edges_d[new_id].items():
            svs = unique(edges)
            parents = cg.get_parents(svs, time_stamp=parent_ts)
            temp_map = dict(zip(svs, parents))

            edges = fastremap.remap(edges, temp_map, preserve_missing_labels=True)
            edges = np.unique(edges, axis=0)
            new_cx_edges_d[layer] = edges
            assert np.all(edges[:, 0] == new_id), (
                f"layer {layer} cross-edges[:, 0] must equal new_id={new_id}; "
                f"got unique values {np.unique(edges[:, 0]).tolist()}"
            )
        set_cross_edges(cg, new_id, new_cx_edges_d, time_stamp=time_stamp)

    create_parents = CreateParentNodes(
        cg,
        new_l2_ids=new_l2_ids,
        old_hierarchy_d=old_hierarchy_d,
        new_old_id_d=new_old_id_d,
        old_new_id_d=old_new_id_d,
        operation_id=operation_id,
        time_stamp=time_stamp,
        parent_ts=parent_ts,
        l2_edges_from_supervoxels=True,
        removed=atomic_edges,
        ahead=ahead,
    )
    new_roots = create_parents.run()
    refuse_left_out(missed.result(), parent_ts)
    return create_parents.finish(new_roots, check)


def _get_partners(
    cg, node_id: int, cx_edges_d: dict[int, np.ndarray]
) -> Tuple[List[int], Dict[int, int]]:
    """
    Extract partners and their corresponding layers from cross chunk edges.
    Returns (partners list, partner_layers dict).
    """
    node_layer = cg.get_chunk_layer(node_id)
    partners = []
    partner_layers = {}
    for layer in range(node_layer, cg.meta.layer_count):
        layer_edges = cx_edges_d.get(layer, types.empty_2d)
        if layer_edges.size == 0:
            continue
        partners.extend(layer_edges[:, 1])
        layers_d = dict(zip(layer_edges[:, 1], [layer] * len(layer_edges[:, 1])))
        partner_layers.update(layers_d)
    return partners, partner_layers


def _update_neighbor_cx_edges_single(
    cg,
    new_id: int,
    own_old_ids: dict[int, int],
    partner_layers: dict[int, int],
    all_partners_cx_edges_d: dict[int, dict[int, np.ndarray]],
    descendants_d: dict[int, np.ndarray],
) -> dict[int, dict[int, np.ndarray]]:
    """
    For each partner of new_id, its cross chunk edges at the layers new_id changes:
    the IDs new_id replaces, per `own_old_ids`, become new_id, and no other ID changes;
    at the layer new_id holds the partner, in `partner_layers`, it is held back, whether
    or not the partner held any there. Returns `{partner: {layer: edges}}`.
    The cell form: `ChunkedGraph.get_cross_chunk_edges`.
    """
    node_layer = cg.get_chunk_layer(new_id)
    updated_partners = {}
    descendants = None
    for partner, partner_layer in partner_layers.items():
        edges_d = all_partners_cx_edges_d.get(partner, {})
        updated_edges_d = {}
        for layer in range(node_layer, cg.meta.layer_count):
            edges = edges_d.get(layer, types.empty_2d)
            held_back = layer == partner_layer
            if edges.size == 0 and not held_back:
                continue
            assert np.all(edges[:, 0] == partner), (
                f"layer {layer} cross-edges[:, 0] must equal partner={partner}; "
                f"got unique values {np.unique(edges[:, 0]).tolist()}"
            )
            if held_back and descendants is None:
                # Sorted once for every partner of this node: a membership test
                # against the unsorted list sorts the whole of it on each call.
                descendants = unique(descendants_d[new_id])
            below = descendants if held_back else None
            if partner in own_old_ids:
                updated_edges_d[layer] = _replaced_rows(
                    edges, own_old_ids, partner, new_id, below
                )
                continue
            partners = _renamed_names(edges[:, 1], own_old_ids, new_id, below)
            updated_edges_d[layer] = cx_rows(partner, partners)
        if updated_edges_d:
            updated_partners[partner] = updated_edges_d
    return updated_partners


def _renamed_names(
    partners: np.ndarray,
    own_old_ids: dict[int, int],
    new_id: int,
    descendants: np.ndarray | None,
) -> np.ndarray:
    """
    The IDs a partner's cx edges hold after a new node: the IDs it replaces
    renamed to it and, when `descendants` is given, the node held back and its descendants
    renamed to it. Sorted, each once; `descendants` is sorted and holds no node twice.
    """
    replaced = [own_old_ids.get(name, name) for name in partners.tolist()]
    if descendants is not None:
        replaced = np.array(replaced + [new_id], dtype=basetypes.NODE_ID)
        replaced[find_sorted(descendants, replaced) >= 0] = new_id
    return np.unique(np.asarray(replaced, dtype=basetypes.NODE_ID))


def _replaced_rows(
    edges: np.ndarray,
    own_old_ids: dict[int, int],
    partner: int,
    new_id: int,
    descendants: np.ndarray | None,
) -> np.ndarray:
    """
    `_renamed_names` for a partner the new node itself replaces: the replacing changes
    the source column too, so whole rows are replaced and the back edge keeps the old
    source.
    """
    edges = fastremap.remap(edges, own_old_ids, preserve_missing_labels=True)
    if descendants is not None:
        flip_edge = np.array([partner, new_id], dtype=basetypes.NODE_ID)
        edges = np.concatenate([edges, [flip_edge]]).astype(basetypes.NODE_ID)
        edges[find_sorted(descendants, edges[:, 1]) >= 0, 1] = new_id
    return np.unique(edges, axis=0)


def _resolve_replaced_names(
    cg,
    cx_edges_d: dict[int, dict[int, np.ndarray]],
    changed_layers: dict[int, set[int]],
    parent_ts,
    judged: Staleness,
) -> dict[int, set[int]]:
    """
    In each partner's rewritten cx edges, an ID the edit replaced that no new ID took
    the place of is replaced as a stale one is, from the cx edges below, and the edit fails
    when nothing takes its place. Its replacement by lineage may hold no such edge.
    Returns the layers of each partner whose cx edges this changed.
    """
    cells, gone, changed = {}, [types.empty_1d], defaultdict(set)
    for partner, layers in changed_layers.items():
        for layer in layers:
            partners = np.unique(cx_edges_d[partner][layer][:, 1])
            replaced = partners[
                judged.replaces(partners) & judged.known_stale(partners, True)
            ]
            if replaced.size:
                cells[(partner, layer)] = partners
                gone.append(replaced)
    gone = np.unique(np.concatenate(gone))
    for (partner, layer), partners in resolve_names(
        cg,
        cells,
        gone,
        parent_ts,
        judged,
        unresolved=unresolved_damage(cg, parent_ts),
    ).items():
        cx_edges_d[partner][layer] = cx_rows(partner, partners)
        changed[partner].add(layer)
    return changed


def _held_above(
    cg, gained: list[tuple[int, int, int]], parent_ts, judged: Staleness
) -> dict[tuple[int, int], list[int]]:
    """
    The nodes over each partner of `gained`, a partner, a layer and the new ID it holds
    there from now on, up to that layer, by node and layer with the new IDs: every node
    from a cx edge's level 2 node up to its layer holds the edge. Only those the edit
    keeps: a new node's cx edges are lifted from its children's.
    """
    held = defaultdict(list)
    if not gained:
        return held
    partners, layers, new_ids = zip(*gained)
    made = new_nodes(cg)
    for line in _lines(cg, partners, layers, parent_ts)[1:]:
        kept = (line != 0) & ~judged.replaces(line) & ~np.isin(line, made)
        for place in np.flatnonzero(kept):
            held[(line[place], layers[place])].append(new_ids[place])
    return held


def _keep_passed_over(
    cx_edges_d: dict[int, dict[int, np.ndarray]],
    before: dict[int, dict[int, np.ndarray]],
    changed_layers: dict[int, set[int]],
    passed_over: dict[int, int],
    judged: Staleness,
) -> None:
    """
    Put back beside the new ID that took its place, in the cx edges of each partner the
    edit keeps, an old ID of `passed_over` its cell held `before`, at the layers a part of
    the old ID with no node at its layer has cx edges: resolved from the cx edges below,
    it gives that part's node too, which the new ID does not lie over.
    """
    partners = np.array(list(changed_layers), dtype=basetypes.NODE_ID)
    for partner in partners[~judged.replaces(partners)].tolist():
        for layer in changed_layers[partner]:
            held = before.get(partner, {}).get(layer, types.empty_2d)[:, 1].tolist()
            left = [old for old in held if passed_over.get(old, layer + 1) <= layer]
            if left:
                now = [*cx_edges_d[partner][layer][:, 1].tolist(), *left]
                now = np.unique(np.array(now, dtype=basetypes.NODE_ID))
                cx_edges_d[partner][layer] = cx_rows(partner, now)


def _update_neighbor_cx_edges(
    cg,
    new_ids: List[int],
    new_old_id: dict,
    *,
    time_stamp,
    parent_ts,
    judged: Staleness,
    passed_over: dict[int, int],
) -> dict[int, set[int]]:
    """
    For each new_id, get partners and update their cross chunk edges, each new
    ID working on the edges the ones before it left; an edge new to a partner is given
    to the nodes over it too, `_held_above`. Each partner is stated
    once, written at every layer any new ID changed. Returns, by partner, the layers
    whose written cell still holds an ID the edit replaces, for `run`'s last pass.
    A partner the edit does not replace that `judged` finds stale is left out, with
    its layers: no live tree holds its row. `passed_over` is `_pass_over`'s record.
    """
    newid_cx_edges_d = cg.get_cross_chunk_edges(new_ids, time_stamp=parent_ts)
    all_partners = set()
    newid_partner_info = {}
    for _id in new_ids:
        partners, partner_layers = _get_partners(cg, _id, newid_cx_edges_d[_id])
        all_partners.update(partners)
        newid_partner_info[_id] = partner_layers
    # `among` reads only a partner the edit never judged, which the build leaves none of.
    held = np.array(list(all_partners), dtype=basetypes.NODE_ID)
    stale = set(judged.among(held[~judged.replaces(held)]))
    if stale:
        all_partners -= stale
        for _id, partner_layers in newid_partner_info.items():
            newid_partner_info[_id] = {
                partner: layer
                for partner, layer in partner_layers.items()
                if partner not in stale
            }

    cx_edges_d = cg.get_cross_chunk_edges(list(all_partners), time_stamp=parent_ts)
    # The nodes the rewrite looks for under a new ID: those each partner's cx edges hold
    # at the layer it is that ID's partner at.
    sought = [
        cx_edges_d.get(partner, {}).get(layer, types.empty_2d)[:, 1]
        for partner_layers in newid_partner_info.values()
        for partner, layer in partner_layers.items()
    ]
    sought = np.unique(np.concatenate([types.empty_1d, *sought]))
    descendants_d = _get_descendants_batch(cg, new_ids, sought)
    changed_layers, gained, before = defaultdict(set), [], dict(cx_edges_d)
    for new_id in new_ids:
        own_old_ids = {old_id: new_id for old_id in flip_ids(new_old_id, [new_id])}
        partner_layers = newid_partner_info[new_id]
        own = {new_id, *own_old_ids, *descendants_d[new_id].tolist()}
        for partner, layer in partner_layers.items():
            edges = before[partner].get(layer, types.empty_2d)
            if own.isdisjoint(edges[:, 1].tolist()):
                gained.append((partner, layer, new_id))
        updated_partners = _update_neighbor_cx_edges_single(
            cg, new_id, own_old_ids, partner_layers, cx_edges_d, descendants_d
        )
        for partner, updated_edges_d in updated_partners.items():
            cx_edges_d[partner] = {**cx_edges_d[partner], **updated_edges_d}
            changed_layers[partner].update(updated_edges_d)
    above = _held_above(cg, gained, parent_ts, judged)
    unread = {node for node, _ in above} - cx_edges_d.keys()
    if unread:
        unread = cg.get_cross_chunk_edges(list(unread), time_stamp=parent_ts)
        cx_edges_d.update(unread)
    for (node, layer), names in above.items():
        edges = cx_edges_d[node].get(layer, types.empty_2d)
        partners = np.union1d(edges[:, 1], names).astype(basetypes.NODE_ID)
        cx_edges_d[node] = {**cx_edges_d[node], layer: cx_rows(node, partners)}
        changed_layers[node].add(layer)
    if passed_over:
        _keep_passed_over(cx_edges_d, before, changed_layers, passed_over, judged)
    _resolve_replaced_names(cg, cx_edges_d, changed_layers, parent_ts, judged)
    left = defaultdict(set)
    for partner, layers in changed_layers.items():
        set_cross_edges(
            cg,
            partner,
            cx_edges_d[partner],
            time_stamp=time_stamp,
            layers=layers,
        )
        for layer in layers:
            if judged.replaces(cx_edges_d[partner][layer][:, 1]).any():
                left[partner].add(layer)
    return left


@dataclass(frozen=True)
class EditFacts:
    """The gate's one record of the edit it judges, built once before any check."""

    #: The time the edit reads its parents at, None for the newest.
    parent_ts: datetime | None
    #: The time the edit writes at.
    time_stamp: datetime
    #: Whether the edit replaces several roots, as a merge of two objects does.
    joins_roots: bool
    #: Every old ID of the edit, each once: the old hierarchy of the edit's level 2
    #: nodes, from each up to its old root.
    replaced: np.ndarray
    #: The edit's new roots.
    new_roots: np.ndarray
    #: The roots the new roots replace, as the lineage records them.
    former_roots: np.ndarray
    #: The supervoxel pairs the edit cuts, none for a merge.
    removed: np.ndarray
    #: The edit's cells as `CreateParentNodes.run` started, `written_rows` then: the
    #: level 2 rebuild's, against which `write_set` finds the cells `run` changed.
    before_run: Rows
    #: Whether the run is a repair's retry, which may make several roots of several.
    repaired: bool = False
    #: What the build and the gate count as supervoxel edges, each node's worked out once;
    #: None for the gate to work out its own.
    evidence: Evidence | None = None
    #: What the gate began beside the build, its own to take; None for nothing.
    ahead: Begun | None = None
    #: A repair's rows of each level 2 node the judging read and the root it was under;
    #: None for a plain edit, which reads no old tree.
    held: np.ndarray | None = None


class CreateParentNodes:
    def __init__(
        self,
        cg,
        *,
        new_l2_ids: Iterable,
        operation_id: basetypes.OPERATION_ID,  # type: ignore
        time_stamp: datetime.datetime,
        new_old_id_d: Dict[np.uint64, Set[np.uint64]] = None,
        old_new_id_d: Dict[np.uint64, Set[np.uint64]] = None,
        old_hierarchy_d: Dict[np.uint64, Dict[int, np.uint64]] = None,
        parent_ts: datetime.datetime = None,
        stitch_mode: bool = False,
        profiler: HierarchicalProfiler = None,
        l2_edges_from_supervoxels: bool = False,
        removed: np.ndarray = types.empty_2d,
        repaired: bool = False,
        dropped: np.ndarray = types.empty_1d,
        held: np.ndarray | None = None,
        ahead: Callable[..., Begun | None] | None = None,
    ):
        self.cg = cg
        # A repair's retry: several new roots may replace several old ones, and a node it
        # replaces may have no new node below, only children it keeps.
        self._repaired = repaired
        # A repair's rows of each level 2 node the judging read and its root; None for a
        # plain edit.
        self._held = held
        # Node IDs are held as NODE_ID arrays: Python ints would make int64 arrays, and
        # numpy mixes int64 with NODE_ID as float64, which rounds the IDs.
        # The supervoxel pairs the edit cuts, none for a merge.
        self._removed = np.asarray(removed, dtype=basetypes.NODE_ID).reshape(-1, 2)
        self._new_l2_ids = np.asarray(new_l2_ids, dtype=basetypes.NODE_ID)
        self._old_hierarchy_d = old_hierarchy_d
        self._new_old_id_d = new_old_id_d
        self._old_new_id_d = old_new_id_d
        self._new_ids_d = defaultdict(list)
        # Each partner the neighbour rewrite wrote, across every layer, with the layers
        # of its cx edges it wrote: the cells the last pass of `run` reads again.
        self._rewritten = defaultdict(set)
        # Old IDs a part of which has no new node at their layer: `_pass_over`'s record.
        self._passed_over: dict[int, int] = {}
        # The children a repair has put under a new parent.
        self._homed: set[int] = set()
        self._opid = operation_id
        self._time_stamp = time_stamp
        self._last_ts = parent_ts
        self._evidence = Evidence(cg, parent_ts, self._removed)
        # Begins the gate's work beside the build, and what it began: nothing in stitch
        # mode, which no gate judges.
        self._ahead, self._begun = None if stitch_mode else ahead, None
        self.stitch_mode = stitch_mode
        self._profiler = profiler if profiler else get_profiler()
        # The cells `write_set` leaves out, the level 2 step's: `run` takes them as it
        # starts.
        self._before_run = None
        # The edit's record of the cx partners it judged. It holds every node of the old
        # hierarchy, each of which the edit replaces, those a repair drops with nothing
        # in their place, and the new L2 IDs when their cross edges were read from the
        # supervoxel edges.
        replaced = {n for h in (old_hierarchy_d or {}).values() for n in h.values()}
        replaced.update(dropped)
        fresh = self._new_l2_ids if l2_edges_from_supervoxels else ()
        self._stale_partners = Staleness(cg, parent_ts, replaced, fresh)

    def _judge_names_once(self):
        """
        Judge, in one pass before any layer is built, every cx partner the build reads:
        those in the cross edges of the new level 2 IDs and of each child of a node
        this edit replaces, and the ancestors the build lifts each of them to. Judged
        layer by layer, each pass costs a walk down to a supervoxel and back up.
        """
        replaced = self._stale_partners.replaced
        parents = replaced[self.cg.get_chunk_layers(replaced) > 2]
        listed = self.cg.get_children(parents)
        siblings = [types.empty_1d, *(listed[parent] for parent in parents)]
        over = self.cg.get_chunk_layers(parents)
        over = np.repeat(over, [len(listed[parent]) for parent in parents])
        siblings = np.concatenate(siblings).astype(basetypes.NODE_ID)
        kept = ~self._stale_partners.replaces(siblings)
        siblings, over = siblings[kept], over[kept]
        nodes = np.unique(np.concatenate([siblings, self._new_l2_ids]))
        cells = self.cg.get_cross_chunk_edges(nodes, time_stamp=self._last_ts)
        holders, layers, partners = cx_columns(
            (node, layer, edges[:, 1])
            for node, held in cells.items()
            for layer, edges in held.items()
        )
        if self._ahead is not None:
            self._begun = self._ahead(
                self.cg,
                siblings=siblings,
                rewritten=self._rewritten_level2(
                    siblings, over, (holders, layers, partners)
                ),
                evidence=self._evidence,
                judged=self._stale_partners,
                parent_ts=self._last_ts,
            )
        # A cx partner at a cx edge layer is lifted, as the build climbs, to its
        # ancestors up to that layer: they are read here, and judged with it.
        lifts = get_ancestors(self.cg, partners, layers, self._last_ts)
        lifts = lifts[~self._stale_partners.replaces(lifts)]
        self._stale_partners.among(np.concatenate([nodes, partners, lifts]))

    def _rewritten_level2(
        self,
        siblings: np.ndarray,
        over: np.ndarray,
        cx: Tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> np.ndarray:
        """
        The level 2 nodes the neighbour rewrite can write a cx edge cell of: the cx
        partners of the new level 2 IDs, and those of each of `siblings` from its old
        parent's layer in `over` up, where a node that replaces the parent takes them on.
        `cx` holds the cx edges of both, each a node, a layer and a partner, in step.
        """
        holders, layers, partners = cx
        order = np.argsort(siblings)
        at = find_sorted(siblings[order], holders)
        floors = np.full(holders.size, 2)
        floors[at >= 0] = over[order][at[at >= 0]]
        nodes = np.unique(partners[layers >= floors])
        nodes = nodes[self.cg.get_chunk_layers(nodes) == 2]
        return nodes[~self._stale_partners.replaces(nodes)]

    def _update_id_lineage(
        self,
        parent: basetypes.NODE_ID,  # type: ignore
        children: np.ndarray,
        layer: int,
        parent_layer: int,
    ):
        # A new child carries old identities up, and in a repair a kept one that of the
        # node it was under, which may have no new child.
        mask = np.isin(children, self._new_ids_d[layer])
        carried = [self._new_old_id_d[child_id] for child_id in children[mask]]
        if self._repaired:
            kept = children[~np.isin(children, new_nodes(self.cg))]
            carried.append(self._stored_parents(kept).tolist())
        for child_old_ids in carried:
            for id_ in child_old_ids:
                old_id = self._old_hierarchy_d[id_].get(parent_layer, id_)
                self._new_old_id_d[parent].add(old_id)
                self._old_new_id_d[old_id].add(parent)

    def _pass_over(self, child: int, layer: int, parent_layer: int) -> None:
        """
        Record each old ID over `child`, at `layer`, that its new parent, at
        `parent_layer`, sits above, with that layer: no new node at the old ID's own layer
        stands for `child`'s part of it, whose cx edges start at the parent's layer.
        """
        old_ids = self._new_old_id_d.get(child)
        if not old_ids:
            old_ids = self._stored_parents(np.array([child], dtype=basetypes.NODE_ID))
        for old_id in old_ids:
            for at, old in self._old_hierarchy_d.get(old_id, {}).items():
                if layer < at < parent_layer:
                    lowest = self._passed_over.get(old, parent_layer)
                    self._passed_over[old] = min(lowest, parent_layer)

    def _stored_parents(self, nodes: np.ndarray) -> np.ndarray:
        """The parents storage holds of `nodes`, as a repair corrected it."""
        if nodes.size == 0:
            return nodes
        parents = self.cg.get_parents(nodes, time_stamp=self._last_ts, stored=True)
        return np.unique(np.asarray(parents, dtype=basetypes.NODE_ID))

    def _left_children(self, layer: int) -> np.ndarray:
        """
        In a repair, the children of the nodes it replaces right above `layer` that it
        keeps and has put under no new parent yet, whatever their own layer: a node it
        replaces may have no new node below to bring them in as siblings. None in any
        other edit, whose changed pairs have an end below each node it replaces.
        """
        if not self._repaired:
            return types.empty_1d
        over = self._stale_partners.replaced
        over = over[self.cg.get_chunk_layers(over) == layer + 1]
        children = self.cg.get_children(over, flatten=True) if over.size else over
        children = np.asarray(children, dtype=basetypes.NODE_ID)
        children = children[~self._stale_partners.replaces(children)]
        return np.setdiff1d(children, np.array(list(self._homed), basetypes.NODE_ID))

    def _get_connected_components(
        self, node_ids: np.ndarray, layer: int, cx_edges: np.ndarray
    ):
        """
        Components of `node_ids` under `cx_edges`: their cross chunk edges at `layer`,
        stale partners already replaced by the latest. A node those edges bring in
        from outside `node_ids` adds its own cross edges at `layer`, and so does each
        node these bring: a group holds every cross edge of every node in it.
        """
        cx_edges = np.array(cx_edges, dtype=basetypes.NODE_ID).reshape(-1, 2)
        # Lift held nodes first; the cell form: `ChunkedGraph.get_cross_chunk_edges`.
        low = self.cg.get_chunk_layers(cx_edges[:, 1]) < layer
        if low.any():
            cx_edges[low, 1] = get_new_nodes(
                self.cg, cx_edges[low, 1], layer, self._last_ts
            )
        members = np.asarray(node_ids, dtype=basetypes.NODE_ID)
        grouped = []
        while cx_edges.size:
            replaced = self._replaced_partners(cx_edges[:, 1], members, layer)
            cx_edges = cx_edges[~np.isin(cx_edges[:, 1], replaced)]
            grouped.append(cx_edges)
            joining = np.setdiff1d(cx_edges[:, 1], members)
            if joining.size == 0:
                break
            members = np.concatenate([members, joining])
            cx_edges = self._joining_edges(joining, layer)
        cx_edges = [*grouped, np.vstack([node_ids, node_ids]).T]
        cx_edges = np.concatenate(cx_edges).astype(basetypes.NODE_ID)
        graph, _, _, graph_ids = flatgraph.build_gt_graph(cx_edges, make_directed=True)
        components = flatgraph.connected_components(graph)
        return components, graph_ids

    def _joining_edges(self, nodes: np.ndarray, layer: int) -> np.ndarray:
        """
        The cross chunk edges at `layer` of `nodes`, which join a group from outside
        its node set: stale partners replaced by the latest, each partner lifted to
        `layer`, since a lower node's cx edges hold cx partners at its own level.
        """
        cx_edges_d, _ = self._latest_cross_edges(nodes)
        edges = np.array(cx_edges_d.get(layer, types.empty_2d), dtype=basetypes.NODE_ID)
        edges = edges.reshape(-1, 2)
        if edges.size:
            edges[:, 1] = get_new_nodes(self.cg, edges[:, 1], layer, self._last_ts)
        return edges

    def _kept_by_another_parent(self, nodes: np.ndarray) -> np.ndarray:
        """
        Those of `nodes` whose parent in storage is a node this edit does not replace.
        Such a node is not this edit's to re-home: grouping it would give it a second
        parent, or take it from the one it has.
        """
        if nodes.size == 0:
            return nodes
        parents = self.cg.get_parents(
            nodes, time_stamp=self._last_ts, stored=True, fail_to_zero=True
        )
        return nodes[(parents != 0) & ~self._stale_partners.replaces(parents)]

    def _outside_partners(
        self, partners: np.ndarray, node_ids: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Those of `partners` outside `node_ids`, the nodes being grouped, sorted into those
        this edit replaces and, of the rest, those a parent outside this edit keeps.
        """
        outside = np.unique(partners[~np.isin(partners, node_ids)])
        replaced = self._stale_partners.replaces(outside)
        return outside[replaced], self._kept_by_another_parent(outside[~replaced])

    def _replaced_partners(
        self, partners: np.ndarray, node_ids: np.ndarray, layer: int
    ) -> np.ndarray:
        """
        Those of `partners`, outside the nodes being grouped, that this edit replaces:
        their successors are grouped in their place. Any other partner must be free to
        join the group, so one a parent outside this edit keeps fails the edit.
        """
        replaced, kept = self._outside_partners(partners, node_ids)
        self._claimed(kept, layer, Damage.KEPT_PARTNER)
        return replaced

    def _claimed(self, kept: np.ndarray, layer: int, kind: Damage) -> None:
        """
        Fail the edit on `kept`, nodes a parent this edit does not replace keeps, `kind`
        saying who else holds them. No stored fact says which parent is right, so every
        run fails on them.
        """
        if kept.size:
            raise DamagedHierarchy(
                f"OP {self._opid}: inconsistent hierarchy at layer {layer}:"
                f" {kept.tolist()} {kind.value}",
                [Finding(kind, layer, kept)],
            )

    def _refuse_unbacked(self, level2: Iterable) -> None:
        """
        Ask `unbacked` of each current cx partner of `level2`, the new level 2 IDs,
        before any parent lifts their cx edges; a stale one is the stale step's. The run
        fails on the partners no active supervoxel edge leads to, `NO_SUPERVOXEL_EDGE` at
        their layer. A partner this edit replaces is stale for the proof, as it is once
        built: one held above level 2, on a chain the edit replaces, keeps its place
        through `add_edges`' remap, and its first supervoxel can lie under a child the
        edit leaves alone, so it is the stale step's, never judged current by that.
        """
        level2 = np.asarray(level2, dtype=basetypes.NODE_ID)
        stored = self.cg.get_cross_chunk_edges(level2, time_stamp=self._last_ts)
        nodes, layers, partners = cx_columns(
            (node, layer, edges[:, 1])
            for node, held in stored.items()
            for layer, edges in held.items()
        )
        if partners.size == 0:
            return
        current = ~self._stale_partners.replaces(partners)
        stale = self._stale_partners.among(partners[current])
        current[current] = ~np.isin(partners[current], stale)
        found = unbacked(
            self.cg,
            nodes[current],
            layers[current],
            partners[current],
            self._evidence,
        )
        if found:
            raise DamagedHierarchy.of(
                f"OP {self._opid}: new level 2 IDs hold cx edges no supervoxel edge"
                f" backs at layers {sorted({f.layer for f in found})}",
                found,
            )

    def _get_layer_node_ids(
        self, new_ids: np.ndarray, layer: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        # get old identities of new IDs
        old_ids = flip_ids(self._new_old_id_d, new_ids)
        # get their parents, then children of those parents
        old_parents = self.cg.get_parents(old_ids, time_stamp=self._last_ts)
        siblings = self.cg.get_children(np.unique(old_parents), flatten=True)
        # An old node the edit replaces is no sibling: new IDs stand for it here, or none
        # does, when the new parents of all its children are above this layer.
        siblings = siblings[~self._stale_partners.replaces(siblings)]
        siblings = siblings[self.cg.get_chunk_layers(siblings) == layer]
        kept = self._kept_by_another_parent(siblings)
        self._claimed(np.unique(kept), layer, Damage.KEPT_SIBLING)
        node_ids = [flip_ids(self._old_new_id_d, old_ids), siblings, new_ids]
        node_ids = np.concatenate(node_ids).astype(basetypes.NODE_ID)
        node_ids = np.unique(node_ids)
        layer_mask = self.cg.get_chunk_layers(node_ids) == layer
        return np.union1d(node_ids[layer_mask], self._left_children(layer))

    def _latest_cross_edges(self, node_ids: np.ndarray) -> tuple[dict, np.ndarray]:
        """
        Cross chunk edges of `node_ids` by layer, stale partners replaced by the
        latest, and the nodes those edges hold. A node whose partners changed has its
        cross edges stated at the edit's time, as every cell of an edit is: storage keeps
        a cell's latest time, so with one time it keeps what the edit stated last.
        """
        stored = self.cg.get_cross_chunk_edges(node_ids, time_stamp=self._last_ts)
        combined_cx_edges = concatenate_cross_edge_dicts(stored.values())
        if not combined_cx_edges:
            return combined_cx_edges, types.empty_1d
        with self._profiler.profile("latest"):
            updated_cx_edges, edge_nodes = get_latest_edges_wrapper(
                self.cg,
                combined_cx_edges,
                parent_ts=self._last_ts,
                judged=self._stale_partners,
                unresolved=unresolved_damage(self.cg, self._last_ts),
            )
        if updated_cx_edges is combined_cx_edges:
            return updated_cx_edges, edge_nodes

        for node in _changed_sources(combined_cx_edges, updated_cx_edges):
            latest = {}
            for lyr in stored[node]:
                layer_edges = updated_cx_edges.get(lyr, types.empty_2d)
                # A replaced partner can be one the cell kept: each row once, as every
                # other cx writer writes it.
                own = layer_edges[layer_edges[:, 0] == node].reshape(-1, 2)
                latest[lyr] = np.unique(own, axis=0)
            set_cross_edges(self.cg, node, latest, time_stamp=self._time_stamp)
        return updated_cx_edges, edge_nodes

    def _update_cross_edges_batched(self, new_ids: list[int]):
        """
        State cross chunk edges of all new IDs at a layer: their children's, with
        stale partners replaced by the latest, lifted to the layer.
        """
        parent_layer = self.cg.get_chunk_layer(new_ids[0])
        if parent_layer == 2:
            # L2 cross edges have already been updated
            return

        all_children_d = self.cg.get_children(new_ids)
        all_children = np.concatenate(list(all_children_d.values()))
        updated_cx_edges, edge_nodes = self._latest_cross_edges(all_children)

        # Distribute results back to each parent
        # Key insight: edges[:, 0] are children, map them to their parent
        edge_parents = get_new_nodes(self.cg, edge_nodes, parent_layer, self._last_ts)
        edge_parents_d = dict(zip(edge_nodes, edge_parents))
        for new_id in new_ids:
            children_set = set(all_children_d[new_id])
            parent_cx_edges_d = {}
            for layer in range(parent_layer, self.cg.meta.layer_count):
                edges = updated_cx_edges.get(layer, types.empty_2d)
                if len(edges) == 0:
                    continue
                # Filter to edges whose source is one of this parent's children
                mask = np.isin(edges[:, 0], list(children_set))
                if not np.any(mask):
                    continue

                pedges = edges[mask].copy()
                pedges = fastremap.remap(
                    pedges, edge_parents_d, preserve_missing_labels=True
                )
                parent_cx_edges_d[layer] = np.unique(pedges, axis=0)
                assert np.all(
                    pedges[:, 0] == new_id
                ), f"OP {self._opid}: mismatch {new_id} != {np.unique(pedges[:, 0])}"
            set_cross_edges(
                self.cg, new_id, parent_cx_edges_d, time_stamp=self._time_stamp
            )

    def _get_new_ids(self, chunk_id, count):
        """
        `count` placeholder IDs in the chunk, in the order handed out: a writing
        `finish` makes them real, the root chunk's from its sharded counter.
        """
        return list(take(self.cg, chunk_id, count))

    def _get_new_parents(self, layer, ccs, graph_ids) -> tuple[dict, dict]:
        cc_layer_chunk_map = {}
        size_map = defaultdict(int)
        for i, cc_idx in enumerate(ccs):
            parent_layer = layer + 1  # must be reset for each connected component
            cc_ids = graph_ids[cc_idx]
            if len(cc_ids) == 1:
                # skip connection
                parent_layer = self.cg.meta.layer_count
                cx_edges_d = self.cg.get_cross_chunk_edges(
                    [cc_ids[0]], time_stamp=self._last_ts
                )
                for l in range(layer + 1, self.cg.meta.layer_count):
                    if len(cx_edges_d[cc_ids[0]].get(l, types.empty_2d)) > 0:
                        parent_layer = l
                        break
            chunk_id = self.cg.get_parent_chunk_id(cc_ids[0], parent_layer)
            cc_layer_chunk_map[i] = (parent_layer, chunk_id)
            size_map[chunk_id] += 1

        chunk_ids = list(size_map.keys())
        random.shuffle(chunk_ids)
        chunk_new_ids_map = {}
        for c in chunk_ids:
            chunk_new_ids_map[c] = self._get_new_ids(c, size_map[c])
        return chunk_new_ids_map, cc_layer_chunk_map

    def _create_new_parents(self, layer: int):
        """
        keep track of old IDs
        merge - one new ID has 2 old IDs
        split - two/more new IDs have the same old ID
        get parents of old IDs, their children are the siblings
        those siblings include old IDs, replace with new
        get cross edges of all, find connected components
        update parent old IDs
        """
        new_ids = self._new_ids_d[layer]
        layer_node_ids = self._get_layer_node_ids(new_ids, layer)
        # A stale partner grouped here would become a child of the new parent.
        cx_edges_d, _ = self._latest_cross_edges(layer_node_ids)
        ccs, _ids = self._get_connected_components(
            layer_node_ids, layer, cx_edges_d.get(layer, types.empty_2d)
        )
        new_parents_map, cc_layer_chunk_map = self._get_new_parents(layer, ccs, _ids)

        for i, cc_indices in enumerate(ccs):
            cc_ids = _ids[cc_indices]
            parent_layer, chunk_id = cc_layer_chunk_map[i]
            parent = new_parents_map[chunk_id].pop()

            self._new_ids_d[parent_layer].append(parent)
            self._update_id_lineage(parent, cc_ids, layer, parent_layer)
            if layer + 1 < parent_layer < self.cg.meta.layer_count:
                self._pass_over(cc_ids[0], layer, parent_layer)
            set_children(self.cg, parent, cc_ids, time_stamp=self._time_stamp)
            if self._repaired:
                self._homed.update(cc_ids.tolist())
            # No gate judges a stitch-mode edit: this is its one check of shared children.
            if not self.stitch_mode:
                continue

            try:
                sanity_check_single(self.cg, parent, self._opid)
            except AssertionError:
                pairs = [
                    (a, b) for idx, a in enumerate(cc_ids) for b in cc_ids[idx + 1 :]
                ]
                for c1, c2 in pairs:
                    l2c1 = self.cg.get_l2children([c1])
                    l2c2 = self.cg.get_l2children([c2])
                    if np.intersect1d(l2c1, l2c2).size:
                        c = np.intersect1d(l2c1, l2c2)
                        msg = f"{self._opid}: {layer} {c1} {c2} common children {c}"
                        raise ValueError(msg)

    def run(self) -> Iterable:
        """
        After new level 2 IDs are created, create parents in higher layers.
        Cross edges are used to determine existing siblings. The layer 2 pass first
        tests the new level 2 IDs' current cx partners for a supervoxel edge behind each,
        but in stitch mode, which runs no gate. Once every layer is built, the last pass
        resolves the old IDs left in the new nodes' cross edges and in the partners' cells
        the neighbour rewrite wrote.
        """
        self._before_run = written_rows(self.cg)
        self._new_ids_d[2] = list(self._new_l2_ids)
        if not self.stitch_mode:
            # The layer 2 pass asks it, once the partners are judged.
            self._evidence.begin(self._new_l2_ids)
        self._judge_names_once()
        for layer in range(2, self.cg.meta.layer_count):
            new_nodes = self._new_ids_d[layer]
            if len(new_nodes) == 0:
                if self._left_children(layer).size:
                    self._stale_partners.built(layer)
                    self._create_new_parents(layer)
                continue
            # all new IDs in this layer have been created
            # update their cross chunk edges and their neighbors'
            self._stale_partners.built(layer)
            if layer == 2 and not self.stitch_mode:
                self._refuse_unbacked(new_nodes)
            with self._profiler.profile(f"l{layer}_update_cx_cache"):
                self._update_cross_edges_batched(new_nodes)

            with self._profiler.profile(f"l{layer}_update_neighbor_cx"):
                rewritten = _update_neighbor_cx_edges(
                    self.cg,
                    new_nodes,
                    self._new_old_id_d,
                    time_stamp=self._time_stamp,
                    parent_ts=self._last_ts,
                    judged=self._stale_partners,
                    passed_over=self._passed_over,
                )
            for partner, layers in rewritten.items():
                self._rewritten[partner].update(layers)
            with self._profiler.profile(f"l{layer}_create_new_parents"):
                self._create_new_parents(layer)
        self._resolve_rewritten()
        return self._new_ids_d[self.cg.meta.layer_count]

    def _resolve_rewritten(self) -> None:
        """
        The last pass: every new ID now exists, so every ID the edit replaced is stale.
        The cx edges of each new node, and each partner cell the neighbour rewrite wrote,
        are read as the edit states them, and an old ID left there, one a layer not yet
        built held when the cell was stated, is resolved by the resolution the step of
        each layer runs; only the cells that change are written.
        """
        self._stale_partners.built(self.cg.meta.layer_count)
        new_ids = {int(node) for ids in self._new_ids_d.values() for node in ids}
        cx_edges_d = self.cg.get_cross_chunk_edges(
            [*new_ids, *(self._rewritten.keys() - new_ids)], time_stamp=self._last_ts
        )
        nodes, layers, partners = cx_columns(
            (node, layer, edges[:, 1])
            for node, held in cx_edges_d.items()
            for layer, edges in held.items()
            if node in new_ids or layer in self._rewritten[node]
        )
        left, cells = self._stale_partners.replaces(partners), defaultdict(set)
        for node, layer in zip(nodes[left], layers[left].tolist()):
            cells[node].add(layer)
        if not cells:
            return
        changed = _resolve_replaced_names(
            self.cg, cx_edges_d, cells, self._last_ts, self._stale_partners
        )
        for partner, layers in changed.items():
            set_cross_edges(
                self.cg,
                partner,
                cx_edges_d[partner],
                time_stamp=self._time_stamp,
                layers=layers,
            )

    def finish(
        self, new_roots: Iterable[int], check: Callable[..., None]
    ) -> tuple[list, np.ndarray, list[object]]:
        """
        The edit's new roots, the level 2 IDs to mesh from, `_to_mesh`, and its rows once
        `run` made `new_roots` and the checks after it, `check` the gate, found no damage:
        the rows it stated, its lineage rows and its stale mark.

        An edit that writes makes its placeholders real here, before any row is built,
        and every holder the rows or a caller read is swapped; a placeholder left in one
        fails the edit. A dry run keeps its placeholders, which exist nowhere, and calls
        no counter.
        """
        _checked(self.cg, self, new_roots, check=check)
        refuse = None
        if not is_dry_run():
            new_roots, refuse = self._made_real(new_roots)
        rows = pending_rows(self.cg, refuse) + self.root_lineage_rows()
        return new_roots, self._to_mesh(), rows + self.stale_log_rows()

    def _to_mesh(self) -> np.ndarray:
        """
        The level 2 IDs whose climb passes every node this edit made that is meshed: its
        new ones and, for each node above them it made over kept children alone, one under
        that node. No node above the mesh's top layer is meshed, and none of a graph that
        has no mesh.
        """
        top = self.cg.meta.custom_data.get("mesh", {}).get("max_layer", 2)
        # A layer with no new node holds an empty list, which numpy reads as floats.
        upper = [
            np.asarray(ids, dtype=basetypes.NODE_ID)
            for layer, ids in self._new_ids_d.items()
            if 2 < layer <= top
        ]
        upper = np.concatenate([types.empty_1d, *upper])
        if upper.size == 0:
            return self._new_l2_ids
        listed, holders = listing_index(self.cg.get_children(upper))
        new = np.concatenate([self._new_l2_ids, upper])
        nodes, found = np.setdiff1d(upper, holders[np.isin(listed, new)]), []
        while nodes.size:
            children = self.cg.get_children(nodes)
            nodes = np.array([children[n][0] for n in nodes], dtype=basetypes.NODE_ID)
            low = self.cg.get_chunk_layers(nodes) == 2
            found.append(nodes[low])
            nodes = nodes[~low]
        return np.concatenate([self._new_l2_ids, *found])

    def _made_real(self, new_roots: Iterable[int]) -> tuple[list, Callable]:
        """
        `new_roots` made real, beside the new IDs this build holds for its lineage rows
        and its caller and the edit's stated cells, in one remap; then the guard, which
        raises on a placeholder any of them still holds, and is returned for the rows.
        """
        maker = id_maker(self.cg)
        real = maker.real_ids(self.cg)
        layers = list(self._new_ids_d)
        held = [np.asarray(new_roots, dtype=basetypes.NODE_ID), self._new_l2_ids]
        held += [
            np.asarray(self._new_ids_d[layer], dtype=basetypes.NODE_ID)
            for layer in layers
        ]
        roots, self._new_l2_ids, *by_layer = swap_ids(self.cg, real, held)
        for layer, ids in zip(layers, by_layer):
            self._new_ids_d[layer] = list(ids)
        get = real.get
        self._new_old_id_d = defaultdict(
            set, {get(new, new): olds for new, olds in self._new_old_id_d.items()}
        )
        self._old_new_id_d = defaultdict(
            set,
            {
                old: {get(new, new) for new in news}
                for old, news in self._old_new_id_d.items()
            },
        )
        lineage = [*self._new_old_id_d]
        lineage += [new for news in self._old_new_id_d.values() for new in news]
        lineage = np.array(lineage, dtype=basetypes.NODE_ID)
        maker.refuse_left(np.concatenate([roots, self._new_l2_ids, *by_layer, lineage]))
        return list(roots), maker.refuse_left

    def stale_log_rows(self) -> list[object]:
        """
        The operation's log row marked as having read a stale cx partner, when the edit
        met a node an earlier edit replaced; none otherwise, and none in stitch mode.
        The mark carries the edit's time, as the log's first record does.
        """
        if self.stitch_mode or not self._stale_partners.met:
            return []
        return [
            self.cg.client.mutate_row(
                serializers.serialize_uint64(self._opid),
                {attributes.OperationLogs.StaleCrossEdges: True},
                time_stamp=self._time_stamp,
            )
        ]

    def former_roots(self) -> np.ndarray:
        """The roots the new roots replace, each once."""
        new_roots = self._new_ids_d[self.cg.meta.layer_count]
        return np.unique(flip_ids(self._new_old_id_d, new_roots))

    def facts(self, new_roots: Iterable[int]) -> EditFacts:
        """
        The gate's record of this edit, whose new roots are `new_roots`: its times, the
        old IDs `Staleness` holds, the roots it replaces, the supervoxel pairs it cuts,
        its cells as `run` started, and a repaired run's level 2 nodes held.
        """
        former_roots = self.former_roots()
        return EditFacts(
            parent_ts=self._last_ts,
            time_stamp=self._time_stamp,
            joins_roots=len(former_roots) > 1,
            replaced=self._stale_partners.replaced,
            new_roots=np.asarray(new_roots, dtype=basetypes.NODE_ID),
            former_roots=former_roots,
            removed=self._removed,
            before_run=self._before_run,
            evidence=self._evidence,
            ahead=self._begun,
            repaired=self._repaired,
            held=self._held,
        )

    def root_lineage_rows(self) -> list[object]:
        """Rows linking the new roots and the roots they replace; none in stitch mode."""
        if self.stitch_mode:
            return []
        new_roots = self._new_ids_d[self.cg.meta.layer_count]
        if self._repaired:
            return self._repaired_lineage_rows(new_roots)
        former_roots = self.former_roots()

        err = f"new roots are inconsistent; op {self._opid}"
        assert len(former_roots) < 2 or len(new_roots) < 2, err
        return self._lineage_rows({root: former_roots for root in new_roots}, {})

    def _repaired_lineage_rows(self, new_roots: Iterable[int]) -> list[object]:
        """
        A repair's lineage rows: each new root lists as former the roots above its old
        nodes, and each of those lists the new roots made from it, marked repaired; a
        repair may make several roots of several.
        """
        formers = {
            int(root): np.unique(flip_ids(self._new_old_id_d, [root]))
            for root in new_roots
        }
        repaired = attributes.Hierarchy.IntegrityStates.REPAIRED
        return self._lineage_rows(formers, integrity_cell(repaired))

    def _lineage_rows(
        self,
        formers: dict[int, np.ndarray],
        extra_cells: dict[attributes._Attribute, object],
    ) -> list[object]:
        """
        Lineage rows: each new root of `formers` lists its former roots, and each former
        root lists the new roots made from it, `extra_cells` beside.
        """
        rows = []
        for root, former in formers.items():
            val_dict = {
                attributes.Hierarchy.FormerParent: former,
                attributes.OperationLogs.OperationID: self._opid,
            }
            rows.append(
                self.cg.client.mutate_row(
                    serializers.serialize_uint64(root),
                    val_dict,
                    time_stamp=self._time_stamp,
                )
            )
        for old in np.unique(np.concatenate([types.empty_1d, *formers.values()])):
            made = [root for root, former in formers.items() if old in former]
            val_dict = {
                attributes.Hierarchy.NewParent: np.array(made, dtype=basetypes.NODE_ID),
                attributes.OperationLogs.OperationID: self._opid,
                **extra_cells,
            }
            rows.append(
                self.cg.client.mutate_row(
                    serializers.serialize_uint64(old),
                    val_dict,
                    time_stamp=self._time_stamp,
                )
            )
        return rows

    def check_new_nodes(self):
        """
        Every new ID has children below its own layer, reaches a root and is a child of
        its parent.
        """
        max_layer = self.cg.meta.layer_count
        for layer in range(2, max_layer + 1):
            new_ids = self._new_ids_d[layer]
            for id_ in new_ids:
                root_layer = self.cg.get_chunk_layer(self.cg.get_root(id_))
                assert root_layer == max_layer, (id_, self.cg.get_root(id_))

                if layer < max_layer:
                    _parent = self.cg.get_parent(id_)
                    _children = self.cg.get_children(_parent)
                    assert id_ in _children, (layer, id_, _parent, _children)

                children = self.cg.get_children(id_)
                err = f"parent layer less than children; op {self._opid}"
                assert np.max(
                    self.cg.get_chunk_layers(children)
                ) < self.cg.get_chunk_layer(id_), err
