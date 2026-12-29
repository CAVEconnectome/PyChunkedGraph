# pylint: disable=invalid-name, missing-docstring, too-many-lines, import-outside-toplevel, unsupported-binary-operation

import time
import typing
import datetime

import numpy as np
from kvdbclient.id_arrays import isin, union1d, unique
from pychunkedgraph import __version__

from . import types
from . import operation
from . import waiting_edits
from pychunkedgraph.graph import attributes
from . import exceptions
from pychunkedgraph.graph import client_base as base
from pychunkedgraph.graph import BackendClientInfo
from pychunkedgraph.graph import ClientType
from pychunkedgraph.graph import get_client_class
from pychunkedgraph.graph import get_default_client_info
from .cache import edge_files
from .cache import forget
from .cache import newest_cells
from .meta import ChunkedGraphMeta
from pychunkedgraph.graph import basetypes
from .sv_lookup import utils as sv_lookup_utils
from .utils import id_helpers
from pychunkedgraph.graph import serializers
from pychunkedgraph.graph import get_valid_timestamp
from .edges import EDGE_TYPES
from .edges import Edges
from .edges import utils as edge_utils
from .edges.stale import get_ancestors
from .edits.unfinished import are_open
from .edits.unfinished import are_whole
from .chunks import utils as chunk_utils
from .chunks import hierarchy as chunk_hierarchy
from .subgraph import get_subgraph_nodes
from .subgraph import get_subgraph_edges_and_leaves

#: Before any edit.
_NEVER = datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)


def _parent_history(cells: list[object]) -> list[tuple]:
    """A node's parent `cells` as `(parent, time stamp)` pairs, newest first."""
    return [(cell.value, cell.timestamp) for cell in cells]


class ChunkedGraph:
    #: `publish_finished(user_id, result)` sends the message of an edit that died and that
    #: an edit on this graph object finished; with None, none is finished.
    publish_finished = None

    def __init__(
        self,
        *,
        graph_id: str = None,
        meta: ChunkedGraphMeta = None,
        client_info: BackendClientInfo = get_default_client_info(),
    ):
        """Open a chunked graph: `meta` for a new graph (then `.create()`), else `graph_id`
        (+ `client_info` for other projects/clients). A graph_id for a table copied from
        another graph gets its graph-id-bearing meta (id, mesh dirs) rewritten here."""
        ClientClass = get_client_class(client_info.TYPE)

        if meta:
            graph_id = meta.graph_config.ID
            _client = ClientClass(
                graph_id,
                config=client_info.CONFIG,
                table_meta=meta,
                lock_expiry=meta.graph_config.ROOT_LOCK_EXPIRY,
            )
            self._meta = meta
        else:
            # A fork's meta read attaches the chain of tables it reads through.
            _client = ClientClass(graph_id, config=client_info.CONFIG)
            self._meta = _client.read_table_meta()
            _client._lock_expiry = self._meta.graph_config.ROOT_LOCK_EXPIRY

        _client.sharded_operation_ids = self._meta.sharded_operation_ids
        self._client = _client
        self._id_client = _client
        self.mock_edges = None  # hack for unit tests

        # A copied/restored table carries the source's graph-id-bearing meta;
        # on first access under a new id, rewrite + persist it once (later
        # instantiations match this id and no-op).
        if graph_id != self.graph_id:
            self.update_meta(self.meta.for_copied_graph(graph_id), overwrite=True)

    @property
    def meta(self) -> ChunkedGraphMeta:
        return self._meta

    @property
    def graph_id(self) -> str:
        return self.meta.graph_config.ID

    @property
    def version(self) -> str:
        return self.client.read_table_version()

    @property
    def client(self) -> ClientType:
        return self._client

    @client.setter
    def client(self, client: ClientType) -> None:
        """Set on this graph object alone; copies sharing a client set their own."""
        self._client = client

    @property
    def id_client(self) -> base.ClientWithIDGen:
        return self._id_client

    @property
    def segmentation_resolution(self) -> np.ndarray:
        return self.meta.resolution

    def create(self):
        """Creates the graph in storage client and stores meta."""
        self._client.create_table(self._meta, version=__version__)

    def update_meta(self, meta: ChunkedGraphMeta, overwrite: bool):
        """Update meta of an already existing graph."""
        self.client.update_table_meta(meta, overwrite=overwrite)

    def range_read_chunk(
        self,
        chunk_id: basetypes.CHUNK_ID,
        properties: typing.Optional[
            typing.Union[typing.Iterable[attributes._Attribute], attributes._Attribute]
        ] = None,
        time_stamp: typing.Optional[datetime.datetime] = None,
    ) -> typing.Dict:
        """Read all nodes in a chunk."""
        layer = self.get_chunk_layer(chunk_id)
        root_chunk = layer == self.meta.layer_count
        first_id, last_id = id_helpers.chunk_id_range(self.meta, chunk_id)
        max_id = self.id_client.get_max_node_id(
            chunk_id=chunk_id, root_chunk=root_chunk
        )
        if layer == 1:
            max_id = last_id

        return self.client.read_nodes(
            start_id=first_id,
            end_id=max_id,
            end_id_inclusive=True,
            properties=properties,
            end_time=time_stamp,
            end_time_inclusive=True,
        )

    def get_atomic_id_from_coord(
        self,
        x: int,
        y: int,
        z: int,
        parent_id: np.uint64,
        n_tries: int = 5,
        time_stamp: typing.Optional[datetime.datetime] = None,
    ) -> np.uint64:
        """Determines atomic id given a coordinate."""
        if self.get_chunk_layer(parent_id) == 1:
            return parent_id
        return sv_lookup_utils.get_atomic_id_from_coord(
            self.meta,
            self.get_root,
            x,
            y,
            z,
            parent_id,
            n_tries=n_tries,
            time_stamp=time_stamp,
        )

    def get_atomic_ids_from_coords(
        self,
        coordinates: typing.Sequence[typing.Sequence[int]],
        parent_id: np.uint64,
        max_dist_nm: int = 150,
        blocks=None,
    ) -> typing.Sequence[np.uint64]:
        """Retrieves supervoxel ids for multiple coords.

        :param coordinates: n x 3 np.ndarray of locations in voxel space
        :param parent_id: parent id common to all coordinates at any layer
        :param max_dist_nm: max distance explored
        :param blocks: segmentation read around the coords at a radius at least
            `max_dist_nm`, by `segmentation_blocks`; None reads it
        :return: supervoxel ids; returns None if no solution was found
        """
        if self.get_chunk_layer(parent_id) == 1 and not self.meta.ocdbt_seg:
            return np.array([parent_id] * len(coordinates), dtype=np.uint64)

        layer = self.get_chunk_layer(parent_id)
        # L1 nodes don't have children, skip timestamp lookup
        parent_ts = (
            None
            if layer == 1
            else self.get_node_timestamps([parent_id], return_numpy=False)[0]
        )
        return sv_lookup_utils.get_atomic_ids_from_coords(
            self.meta,
            coordinates,
            parent_id,
            layer,
            parent_ts,
            self.get_roots,
            max_dist_nm,
            blocks=blocks,
        )

    def get_parents(
        self,
        node_ids: typing.Sequence[np.uint64],
        *,
        stored: bool = False,
        current: bool = True,
        fail_to_zero: bool = False,
        time_stamp: typing.Optional[datetime.datetime] = None,
    ):
        """
        If current=True returns only the latest parents.
        Else all parents along with timestamps, as storage holds them.
        `stored=True` leaves out what an open edit has stated and not written.
        """
        time_stamp = get_valid_timestamp(time_stamp)
        if current:
            return self._newest_parents(node_ids, stored, fail_to_zero, time_stamp)
        parents_d = self._read_parent_cells(node_ids, time_stamp)
        if not parents_d and not fail_to_zero:
            return types.empty_1d

        parents = []
        for id_ in node_ids:
            try:
                parents.append(_parent_history(parents_d[id_]))
            except KeyError as exc:
                if fail_to_zero:
                    parents.append([(0, datetime.datetime.fromtimestamp(0))])
                else:
                    raise KeyError from exc
        return parents

    def _newest_parents(
        self, node_ids, stored: bool, fail_to_zero: bool, time_stamp
    ) -> np.ndarray:
        """`get_parents`' answer of the latest parents, of nodes in any sized collection."""
        if not isinstance(node_ids, np.ndarray):
            node_ids = list(node_ids)
        node_ids = np.asarray(node_ids, dtype=basetypes.NODE_ID)
        cells = newest_cells(
            self,
            node_ids,
            (attributes.Hierarchy.Parent,),
            time_stamp=time_stamp,
            stored=stored,
        )
        parents = np.zeros(node_ids.size, dtype=basetypes.NODE_ID)
        parents[cells.row] = cells.values
        if fail_to_zero or cells.row.size == node_ids.size:
            return parents
        if cells.row.size == 0:
            return types.empty_1d
        missing = KeyError(np.delete(node_ids, cells.row)[0])
        missing.add_note(f"timestamp: {time_stamp}")
        raise KeyError from missing

    def get_parent(
        self,
        node_id: np.uint64,
        *,
        stored: bool = False,
        latest: bool = True,
        time_stamp: typing.Optional[datetime.datetime] = None,
    ) -> typing.Union[typing.List[typing.Tuple], np.uint64]:
        """
        The latest parent, or with latest=False every parent with its timestamp,
        as storage holds them. None for a node with no parent.
        """
        time_stamp = get_valid_timestamp(time_stamp)
        if latest:
            columns = (attributes.Hierarchy.Parent,)
            cells = newest_cells(
                self, [node_id], columns, time_stamp=time_stamp, stored=stored
            )
            return cells.values[0] if cells.values.size else None
        parents = self._read_parent_cells(node_id, time_stamp).get(node_id)
        if not parents:
            return None
        return _parent_history(parents)

    def get_children(
        self,
        node_id_or_ids: typing.Union[typing.Iterable[np.uint64], np.uint64],
        *,
        stored: bool = False,
        flatten: bool = False,
    ) -> typing.Union[typing.Dict, np.ndarray]:
        """
        Children for the specified NodeID or NodeIDs.
        If flatten == True, an array is returned, else a dict {node_id: children}.
        """
        if np.isscalar(node_id_or_ids):
            children = self._get_children_multiple([node_id_or_ids], stored=stored)
            return children[node_id_or_ids]
        node_children_d = self._get_children_multiple(node_id_or_ids, stored=stored)
        if flatten:
            if not node_children_d:
                return types.empty_1d.copy()
            return np.concatenate(list(node_children_d.values()))
        return node_children_d

    def _get_children_multiple(
        self, node_ids: typing.Iterable[np.uint64], *, stored: bool = False
    ) -> typing.Dict:
        # A child cell holds at every time, so the newest is read whatever the edit's.
        node_ids = list(node_ids)
        columns = (attributes.Hierarchy.Child,)
        cells = newest_cells(self, node_ids, columns, stored=stored)
        children = {x: types.empty_1d.copy() for x in node_ids}
        for at, listed in zip(cells.row.tolist(), cells.each()):
            children[node_ids[at]] = listed
        return children

    def _read_parent_cells(self, node_ids, time_stamp) -> dict[int, list[object]]:
        """Storage's parent cells up to `time_stamp`, newest first, of each node with any;
        one bare node's by the single-row request."""
        options = {
            "properties": attributes.Hierarchy.Parent,
            "end_time": time_stamp,
            "end_time_inclusive": True,
        }
        if np.isscalar(node_ids):
            cells = self.client.read_node(node_ids, **options)
            return {node_ids: cells} if cells else {}
        return self.client.read_nodes(node_ids=node_ids, **options)

    def get_atomic_cross_edges(self, l2_ids: typing.Iterable) -> typing.Dict:
        """
        Returns atomic cross edges for level 2 IDs.
        A dict of the form `{l2id: {layer: atomic_cross_edges}}`.
        """
        node_edges_d_d = self.client.read_nodes(
            node_ids=l2_ids,
            properties=[
                attributes.Connectivity.AtomicCrossChunkEdge[l]
                for l in self.meta.cross_edge_layers
            ],
        )
        result = {}
        for id_ in l2_ids:
            try:
                result[id_] = {
                    prop.index: val[0].value.copy()
                    for prop, val in node_edges_d_d[id_].items()
                }
            except KeyError:
                result[id_] = {}
        return result

    def get_cross_chunk_edges(
        self,
        node_ids: typing.Iterable,
        *,
        stored: bool = False,
        all_layers=True,
        time_stamp: typing.Optional[datetime.datetime] = None,
    ) -> typing.Dict:
        """
        Returns cross edges for `node_ids`.
        A dict of the form `{node_id: {layer: cross_edges}}`.
        `stored=True` leaves out what an open edit has stated and not written.

        A cell at layer L may hold, for each true cx partner, any node of that partner's
        chain below L. Ingest holds each partner lifted to the holder's own layer; an
        edit's partner update holds the new node itself, which can sit above that layer
        where the chain skips layers. Two held nodes of one chain are one partner, so a
        reader lifts held nodes before it compares them, never by raw ID alone.
        """
        time_stamp = get_valid_timestamp(time_stamp)
        node_ids = np.array(node_ids, dtype=basetypes.NODE_ID)
        result = {id_: {} for id_ in node_ids}
        if node_ids.size == 0:
            return result
        cells = newest_cells(
            self,
            node_ids,
            (attributes.Connectivity.CrossChunkEdge,),
            time_stamp=time_stamp,
            stored=stored,
        )
        layers = self.get_chunk_layers(node_ids)
        for at, layer, edges in zip(cells.row, cells.column.tolist(), cells.each()):
            # A node's own cx edges are at its layer and above.
            if layer == layers[at] or (all_layers and layer > layers[at]):
                result[node_ids[at]][layer] = edges.reshape(-1, 2).copy()
        return result

    def get_roots(
        self,
        node_ids: typing.Sequence[np.uint64],
        *,
        assert_roots: bool = False,
        time_stamp: typing.Optional[datetime.datetime] = None,
        stop_layer: int = None,
        ceil: bool = True,
        fail_to_zero: bool = False,
        stored: bool = False,
        n_tries: int = 1,
    ) -> typing.Union[np.ndarray, typing.Dict[int, np.ndarray]]:
        """
        Returns node IDs at the root_layer/ <= stop_layer.
        `stop_layer` is one layer for all of `node_ids`, or one for each, in their
        order: each node climbs to its own, all of them together, a level a read.
        Use `assert_roots=True` to ensure returned IDs are at root level.
        When `assert_roots=False`, returns highest available IDs and
        cases where there are no root IDs are silently ignored.
        """
        time_stamp = get_valid_timestamp(time_stamp)
        if np.ndim(stop_layer) == 0:
            stop_layer = self.meta.layer_count if not stop_layer else stop_layer
        stop_layers = np.broadcast_to(np.asarray(stop_layer), (len(node_ids),))
        assert np.all(stop_layers <= self.meta.layer_count)
        layer_mask = np.ones(len(node_ids), dtype=bool)

        for _ in range(n_tries):
            chunk_layers = self.get_chunk_layers(node_ids)
            layer_mask[chunk_layers >= stop_layers] = False
            layer_mask[node_ids == 0] = False

            parent_ids = np.array(node_ids, dtype=basetypes.NODE_ID)
            for _ in range(int(np.max(stop_layer, initial=0) + 1)):
                filtered_ids = parent_ids[layer_mask]
                filtered_stops = stop_layers[layer_mask]
                unique_ids, inverse = unique(filtered_ids, return_inverse=True)
                temp_ids = self.get_parents(
                    unique_ids,
                    time_stamp=time_stamp,
                    fail_to_zero=fail_to_zero,
                    stored=stored,
                )
                if not temp_ids.size:
                    break
                else:
                    temp_ids_i = temp_ids[inverse]
                    temp_layers = self.get_chunk_layers(temp_ids_i)
                    new_layer_mask = layer_mask.copy()
                    new_layer_mask[new_layer_mask] = temp_layers < filtered_stops
                    if not ceil:
                        rev_m = temp_layers > filtered_stops
                        temp_ids_i[rev_m] = filtered_ids[rev_m]

                    parent_ids[layer_mask] = temp_ids_i
                    layer_mask = new_layer_mask

                    if np.all(~layer_mask):
                        if assert_roots:
                            assert not np.any(
                                self.get_chunk_layers(parent_ids)
                                < self.meta.layer_count
                            ), "roots not found for some IDs"
                        return parent_ids

            if not ceil and np.all(
                self.get_chunk_layers(parent_ids[parent_ids != 0])
                >= stop_layers[parent_ids != 0]
            ):
                if assert_roots:
                    assert not np.any(
                        self.get_chunk_layers(parent_ids) < self.meta.layer_count
                    ), "roots not found for some IDs"
                return parent_ids
            elif ceil:
                if assert_roots:
                    assert not np.any(
                        self.get_chunk_layers(parent_ids) < self.meta.layer_count
                    ), "roots not found for some IDs"
                return parent_ids
            else:
                time.sleep(0.5)
        if assert_roots:
            assert not np.any(
                self.get_chunk_layers(parent_ids) < self.meta.layer_count
            ), "roots not found for some IDs"
        return parent_ids

    def get_root(
        self,
        node_id: np.uint64,
        *,
        time_stamp: typing.Optional[datetime.datetime] = None,
        get_all_parents: bool = False,
        stop_layer: int = None,
        ceil: bool = True,
        stored: bool = False,
        n_tries: int = 1,
    ) -> typing.Union[typing.List[np.uint64], np.uint64]:
        """Takes a node id and returns the associated agglomeration ids."""
        time_stamp = get_valid_timestamp(time_stamp)
        parent_id = node_id
        all_parent_ids = []
        stop_layer = self.meta.layer_count if not stop_layer else stop_layer
        if self.get_chunk_layer(parent_id) == stop_layer:
            return (
                np.array([node_id], dtype=basetypes.NODE_ID)
                if get_all_parents
                else node_id
            )

        for _ in range(n_tries):
            parent_id = node_id
            for _ in range(self.get_chunk_layer(node_id), int(stop_layer + 1)):
                temp_parent_id = self.get_parent(
                    parent_id, time_stamp=time_stamp, stored=stored
                )
                if temp_parent_id is None:
                    break
                else:
                    parent_id = temp_parent_id

                    if self.get_chunk_layer(parent_id) >= stop_layer:
                        if self.get_chunk_layer(parent_id) == stop_layer:
                            all_parent_ids.append(parent_id)
                        elif ceil:
                            all_parent_ids.append(parent_id)
                        break
                    else:
                        all_parent_ids.append(parent_id)

            if self.get_chunk_layer(parent_id) >= stop_layer:
                break
            else:
                time.sleep(0.5)

        if ceil and self.get_chunk_layer(parent_id) < stop_layer:
            raise exceptions.ChunkedGraphError(
                f"Cannot find root id {node_id}, {stop_layer}, {time_stamp}"
            )

        if get_all_parents:
            return np.array(all_parent_ids, dtype=basetypes.NODE_ID)
        else:
            if len(all_parent_ids) == 0:
                return node_id
            else:
                return all_parent_ids[-1]

    def get_whole_roots(
        self,
        node_ids: typing.Sequence[np.uint64],
        time_stamp: typing.Optional[datetime.datetime] = None,
    ) -> np.ndarray:
        """
        The root of each of `node_ids` in the newest tree over it that is whole, 0 where
        none is. Where a climb ends under no root, or at one whose edit has not ended, that
        edit is still writing, or its process died: the climb is made again as of just
        before it, as it left the tree it replaces as it was.
        """
        return self._last_whole(node_ids, get_valid_timestamp(time_stamp))[0]

    def _last_whole(
        self, node_ids, time_stamp: datetime.datetime, stored: bool = False
    ) -> typing.Tuple[np.ndarray, np.ndarray]:
        """`get_whole_roots`, and as of when each of those trees is read."""
        node_ids = np.asarray(node_ids, dtype=basetypes.NODE_ID)
        climb = dict(time_stamp=time_stamp, fail_to_zero=True, stored=stored)
        roots = self.get_roots(node_ids, **climb)
        times = np.full(node_ids.size, time_stamp)
        found, at = unique(roots, return_inverse=True)
        # A root asked for itself is its own answer, as `get_roots` gives it.
        broken = np.flatnonzero(~are_whole(self, found)[at] & (roots != node_ids))
        if broken.size == 0:
            return roots, times
        roots[broken] = 0
        moved = self._last_moved(node_ids[broken], time_stamp)
        for stamp in unique(moved[moved > _NEVER]):
            those = broken[moved == stamp]
            before = stamp - datetime.timedelta(milliseconds=1)
            its = self._last_whole(node_ids[those], before, stored)
            roots[those], times[those] = its
        return roots, times

    def get_live_roots(
        self,
        node_ids: typing.Sequence[np.uint64],
        time_stamp: typing.Optional[datetime.datetime] = None,
        *,
        stored: bool = False,
    ) -> np.ndarray:
        """
        The root of the object each of `node_ids` is in, 0 for one in none, as an edit
        replaced the last root over it and left it out. While an edit writes, or after one
        died doing so, that is the object it replaces, as `get_whole_roots` has it.
        """
        node_ids = np.asarray(node_ids, dtype=basetypes.NODE_ID)
        time_stamp = get_valid_timestamp(time_stamp)

        def live(roots: np.ndarray, when: datetime.datetime) -> np.ndarray:
            asked = unique(roots[roots != 0])
            latest = asked[self.is_latest_roots(asked, when)] if asked.size else asked
            return np.where(isin(roots, latest), roots, 0)

        climb = dict(time_stamp=time_stamp, fail_to_zero=True, stored=stored)
        roots = live(self.get_roots(node_ids, **climb), time_stamp)
        left = np.flatnonzero(roots == 0)
        if left.size:
            whole, times = self._last_whole(node_ids[left], time_stamp, stored)
            for when in unique(times):
                roots[left[times == when]] = live(whole[times == when], when)
        return roots

    def get_roots_beside_writes(
        self,
        node_ids: typing.Sequence[np.uint64],
        *,
        stop_layer: int = None,
        time_stamp: typing.Optional[datetime.datetime] = None,
        stored: bool = False,
    ) -> np.ndarray:
        """
        `get_roots` for an edit that meets nodes of other objects than its own. A climb
        that breaks in an object another edit is writing, or died writing, is made as of
        just before that edit, which leaves what it replaces as it was. Whatever else
        breaks one is `get_roots`'s to answer.
        """
        node_ids = np.asarray(node_ids, dtype=basetypes.NODE_ID)
        time_stamp = get_valid_timestamp(time_stamp)
        top = self.meta.layer_count if stop_layer is None else stop_layer
        tops = np.broadcast_to(np.asarray(top), node_ids.shape)

        def climb(at: np.ndarray, when: datetime.datetime, to_zero: bool) -> np.ndarray:
            named = dict(stop_layer=tops[at], stored=stored, fail_to_zero=to_zero)
            return self.get_roots(node_ids[at], time_stamp=when, **named)

        roots, seen = climb(np.arange(node_ids.size), time_stamp, True), None
        beside = np.zeros(node_ids.size, dtype=bool)
        while (left := np.flatnonzero((roots == 0) & (node_ids != 0))).size:
            whole, times = self._last_whole(node_ids[left], time_stamp, stored)
            held = are_open(self, whole, times, time_stamp)
            for before in unique(times[held]):
                those = left[held & (times == before)]
                roots[those], beside[those] = climb(those, before, True), True
            if held.all():
                break
            # Of a write that ended between two reads, or of damage: read anew.
            left, found = left[~held], (whole[~held].tolist(), times[~held].tolist())
            over = get_ancestors(
                self, node_ids[left], self.meta.layer_count, time_stamp
            )
            forget(self, union1d(node_ids[left], over))
            if found == seen:
                # No write ended there since the last look.
                rest = np.flatnonzero(~beside)
                roots[rest] = climb(rest, time_stamp, False)
                break
            roots[left], seen = climb(left, time_stamp, True), found
        return roots

    def _last_moved(self, node_ids: np.ndarray, time_stamp) -> np.ndarray:
        """The time of the newest `Parent` cell each of `node_ids` meets climbing as of
        `time_stamp`, that of the last edit to move it or a node over it; `_NEVER` for
        one with no parent."""
        moved, nodes = np.full(node_ids.size, _NEVER), node_ids.copy()
        climbing = np.arange(node_ids.size)
        while climbing.size:
            asked, at = unique(nodes[climbing], return_inverse=True)
            cells = self._read_parent_cells(asked, time_stamp)
            newest = [cells[one][0] if cells.get(one) else None for one in asked]
            stamps = [_NEVER if cell is None else cell.timestamp for cell in newest]
            moved[climbing] = np.maximum(moved[climbing], np.array(stamps)[at])
            parents = [0 if cell is None else cell.value for cell in newest]
            nodes[climbing] = np.array(parents, dtype=basetypes.NODE_ID)[at]
            climbing = climbing[nodes[climbing] != 0]
        return moved

    def is_latest_roots(
        self,
        root_ids: typing.Iterable,
        time_stamp: typing.Optional[datetime.datetime] = None,
    ) -> typing.Iterable:
        """Determines whether root ids are superseded."""
        time_stamp = get_valid_timestamp(time_stamp)

        row_dict = self.client.read_nodes(
            node_ids=root_ids,
            properties=[attributes.Hierarchy.Child, attributes.Hierarchy.NewParent],
            end_time=time_stamp,
        )

        if len(row_dict) == 0:
            return np.zeros(len(root_ids), dtype=bool)

        latest_roots = [
            k for k, v in row_dict.items() if not attributes.Hierarchy.NewParent in v
        ]
        return isin(root_ids, latest_roots)

    def get_all_parents_dict(
        self,
        node_id: basetypes.NODE_ID,
        *,
        time_stamp: typing.Optional[datetime.datetime] = None,
    ) -> typing.Dict:
        """Takes a node id and returns all parents up to root."""
        parent_ids = self.get_root(
            node_id=node_id, time_stamp=time_stamp, get_all_parents=True
        )
        return dict(zip(self.get_chunk_layers(parent_ids), parent_ids))

    def get_all_parents_dict_multiple(self, node_ids, *, time_stamp=None):
        """Batch fetch all parent hierarchies layer by layer."""
        result = {node: {} for node in node_ids}
        nodes = np.array(node_ids, dtype=basetypes.NODE_ID)
        layers_map = {}
        child_parent_map = {}

        while nodes.size > 0:
            parents = self.get_parents(nodes, time_stamp=time_stamp)
            parent_layers = self.get_chunk_layers(parents)
            for node, parent, layer in zip(nodes, parents, parent_layers):
                layers_map[parent] = layer
                child_parent_map[node] = parent
            nodes = parents[parent_layers < self.meta.layer_count]

        for node in node_ids:
            current = node
            node_result = {}
            while True:
                try:
                    parent = child_parent_map[current]
                except KeyError:
                    break
                parent_layer = layers_map[parent]
                node_result[parent_layer] = parent
                current = parent
            result[node] = node_result
        return result

    def get_subgraph(
        self,
        node_id_or_ids: typing.Union[np.uint64, typing.Iterable],
        bbox: typing.Optional[typing.Sequence[typing.Sequence[int]]] = None,
        bbox_is_coordinate: bool = False,
        return_layers: typing.List = None,
        nodes_only: bool = False,
        edges_only: bool = False,
        leaves_only: bool = False,
        return_flattened: bool = False,
        time_stamp: typing.Optional[datetime.datetime] = None,
    ) -> typing.Tuple[typing.Dict, typing.Tuple[Edges]]:
        """
        Generic subgraph method. The edges merges stored are those up to `time_stamp`,
        every one when None; a node's subtree is the same at every time.
        """

        if return_layers is None:
            return_layers = [2]

        if nodes_only:
            return get_subgraph_nodes(
                self,
                node_id_or_ids,
                bbox,
                bbox_is_coordinate,
                return_layers,
                return_flattened=return_flattened,
            )
        return get_subgraph_edges_and_leaves(
            self,
            node_id_or_ids,
            bbox,
            bbox_is_coordinate,
            edges_only,
            leaves_only,
            time_stamp,
        )

    def get_subgraph_nodes(
        self,
        node_id_or_ids: typing.Union[np.uint64, typing.Iterable],
        bbox: typing.Optional[typing.Sequence[typing.Sequence[int]]] = None,
        bbox_is_coordinate: bool = False,
        return_layers: typing.List = None,
        serializable: bool = False,
        return_flattened: bool = False,
    ) -> typing.Tuple[typing.Dict, typing.Dict, Edges]:
        """
        Get the children of `node_ids` that are at each of
        return_layers within the specified bounding box.
        """
        if return_layers is None:
            return_layers = [2]

        return get_subgraph_nodes(
            self,
            node_id_or_ids,
            bbox,
            bbox_is_coordinate,
            return_layers,
            serializable=serializable,
            return_flattened=return_flattened,
        )

    def get_subgraph_edges(
        self,
        node_id_or_ids: typing.Union[np.uint64, typing.Iterable],
        bbox: typing.Optional[typing.Sequence[typing.Sequence[int]]] = None,
        bbox_is_coordinate: bool = False,
    ):
        """
        Get the atomic edges of the `node_ids` within the specified bounding box.
        """
        return get_subgraph_edges_and_leaves(
            self, node_id_or_ids, bbox, bbox_is_coordinate, True, False
        )

    def get_subgraph_leaves(
        self,
        node_id_or_ids: typing.Union[np.uint64, typing.Iterable],
        bbox: typing.Optional[typing.Sequence[typing.Sequence[int]]] = None,
        bbox_is_coordinate: bool = False,
    ):
        """
        Get the supervoxels of the `node_ids` within the specified bounding box.
        """
        return get_subgraph_edges_and_leaves(
            self, node_id_or_ids, bbox, bbox_is_coordinate, False, True
        )

    def get_edges_from_edits(
        self, chunk_ids: np.ndarray, time_stamp: datetime.datetime = None
    ) -> typing.Dict:
        """
        Edges stored within a pcg that were created as a result of edits.
        Either 'fake' edges that were adding for a merge edit, those of the merges up to
        `time_stamp`, of every one when None;
        Or 'split' edges resulting from a supervoxel split, the current ones whatever
        `time_stamp` is: a split puts the supervoxels it makes in place of the one it
        replaces in the rows of every time before it, so the tree lists them at any time.

        SplitEdges accumulate across operations (append-only, preserves history).
        CompactedSplitEdges is a single cell per chunk with only currently-valid
        edges — updated by add_new_edges on each SV split (reads existing, filters
        out edges referencing replaced SVs, merges with new edges, overwrites).
        """
        use_compacted = self.meta.ocdbt_seg
        upto = None if time_stamp is None else get_valid_timestamp(time_stamp)
        if use_compacted:
            properties = [
                attributes.Connectivity.FakeEdges,
                attributes.Connectivity.CompactedSplitEdges,
                attributes.Connectivity.CompactedAffinity,
                attributes.Connectivity.CompactedArea,
            ]
        else:
            properties = [
                attributes.Connectivity.FakeEdges,
                attributes.Connectivity.SplitEdges,
                attributes.Connectivity.Affinity,
                attributes.Connectivity.Area,
            ]
        result = {}
        _edges_d = self.client.read_nodes(
            node_ids=chunk_ids,
            properties=properties,
            end_time_inclusive=True,
            fake_edges=True,
        )
        for id_, val in _edges_d.items():
            edges = val.get(attributes.Connectivity.FakeEdges, [])
            edges = [e.value for e in edges if upto is None or e.timestamp <= upto]
            edges = np.concatenate([types.empty_2d, *edges])
            fake_edges_ = Edges(edges[:, 0], edges[:, 1])

            if use_compacted:
                se = val.get(attributes.Connectivity.CompactedSplitEdges, [])
                af = val.get(attributes.Connectivity.CompactedAffinity, [])
                ar = val.get(attributes.Connectivity.CompactedArea, [])
            else:
                se = val.get(attributes.Connectivity.SplitEdges, [])
                af = val.get(attributes.Connectivity.Affinity, [])
                ar = val.get(attributes.Connectivity.Area, [])

            edges = np.concatenate([types.empty_2d, *[e.value for e in se]])
            aff = np.concatenate([types.empty_affinities, *[e.value for e in af]])
            areas = np.concatenate([types.empty_areas, *[e.value for e in ar]])
            split_edges_ = Edges(edges[:, 0], edges[:, 1], affinities=aff, areas=areas)

            result[id_] = fake_edges_ + split_edges_
        return result

    def copy_fake_edges(self, chunk_id: np.uint64) -> None:
        _edges = self.client.read_node(
            node_id=chunk_id,
            properties=attributes.Connectivity.FakeEdgesCF3,
            end_time_inclusive=True,
            fake_edges=True,
        )
        mutations = []
        _id = serializers.serialize_uint64(chunk_id, fake_edges=True)
        for e in _edges:
            val_dict = {attributes.Connectivity.FakeEdges: e.value}
            row = self.client.mutate_row(_id, val_dict, time_stamp=e.timestamp)
            mutations.append(row)
        self.client.write(mutations)

    def get_l2_agglomerations(
        self,
        level2_ids: np.ndarray,
        edges_only: bool = False,
        active: bool = False,
        time_stamp: typing.Optional[datetime.datetime] = None,
    ) -> typing.Tuple[typing.Dict[int, types.Agglomeration], typing.Tuple[Edges]]:
        """
        Children of Level 2 Node IDs and edges.
        Edges are read from cloud storage, and those edits stored from the table, by
        `get_edges_from_edits` at `time_stamp`; with `active`, those active then, and of
        a chunk's own those within a node alone. Raises
        `ListedTwice` when two of `level2_ids` list one supervoxel, but for `edges_only`.
        """
        from .misc import get_agglomerations

        chunk_ids = unique(self.get_chunk_ids_from_node_ids(level2_ids))
        self.read_chunk_edges_ahead(chunk_ids)
        l2id_children_d = self.get_children(level2_ids)
        listed = np.concatenate([types.empty_1d, *l2id_children_d.values()])
        supervoxels = unique(listed).astype(basetypes.NODE_ID)
        # An edge that starts at none of them is in no agglomeration and joins no two.
        all_chunk_edges = self.chunk_edge_parts(
            chunk_ids, of=supervoxels, time_stamp=time_stamp
        )
        all_chunk_edges = edge_utils.concatenate_edges(all_chunk_edges)

        if edges_only:
            pairs = all_chunk_edges.get_pairs()
            return pairs[isin(pairs[:, 1], supervoxels)]

        index = edge_utils.listing_index(l2id_children_d)
        twice = edge_utils.sharing(index)
        if twice.size:
            raise exceptions.ListedTwice(twice)
        sv_parent_d = {}
        for l2id, svs in l2id_children_d.items():
            sv_parent_d.update(dict(zip(svs.tolist(), [l2id] * len(svs))))

        all_chunk_edges = self.without_replaced_svs(all_chunk_edges, listed)
        inactive = types.empty_2d
        if active:
            all_chunk_edges, inactive = edge_utils.filter_inactive_cross_edges(
                self, all_chunk_edges, index, time_stamp=time_stamp
            )

        in_edges, out_edges, cross_edges = edge_utils.categorize_edges(
            self.meta, all_chunk_edges, sv_parent_d
        )

        agglomeration_d = get_agglomerations(
            l2id_children_d, in_edges, out_edges, cross_edges, sv_parent_d, inactive
        )
        return (
            agglomeration_d,
            (
                (self.mock_edges,)
                if self.mock_edges is not None
                else (in_edges, out_edges, cross_edges)
            ),
        )

    def without_replaced_svs(self, edges: Edges, listed: np.ndarray) -> Edges:
        """Filter edges referencing SVs replaced by prior SV splits.

        Stale SVs have NewIdentity set (replaced by split fragments) but are
        not in `listed`, the SVs of live nodes. Cross-root SVs also aren't in
        it but don't have NewIdentity — those edges are legitimate and kept.
        Only applies to ocdbt_seg graphs (SV splitting is not possible otherwise).
        """
        if not self.meta.ocdbt_seg or len(edges) == 0:
            return edges
        all_svs = unique(np.concatenate([edges.node_ids1, edges.node_ids2]))
        unknown_svs = all_svs[~isin(all_svs, listed)]
        if len(unknown_svs) == 0:
            return edges
        new_id_cells = self.client.read_nodes(
            node_ids=unknown_svs,
            properties=attributes.Hierarchy.NewIdentity,
        )
        stale_svs = set(int(sv) for sv in unknown_svs if new_id_cells.get(sv))
        if not stale_svs:
            return edges
        stale_arr = np.array(list(stale_svs), dtype=np.uint64)
        keep_m = ~isin(edges.node_ids1, stale_arr) & ~isin(edges.node_ids2, stale_arr)
        return edges[keep_m]

    def get_node_timestamps(
        self, node_ids: typing.Sequence[np.uint64], return_numpy=True, normalize=False
    ) -> typing.Iterable:
        """
        The timestamp of the children column can be assumed
        to be the timestamp at which the node ID was created.
        """
        children = self.client.read_nodes(
            node_ids=node_ids, properties=attributes.Hierarchy.Child
        )

        if not children:
            if return_numpy:
                return np.array([], dtype=np.datetime64)
            return []
        result = []
        earliest_ts = self.get_earliest_timestamp() if normalize else None
        for n in node_ids:
            try:
                ts = children[n][0].timestamp
            except KeyError:
                ts = datetime.datetime.now(datetime.timezone.utc)
            if normalize:
                ts = earliest_ts if ts < earliest_ts else ts
            result.append(ts)
        if return_numpy:
            return np.array(result, dtype=np.datetime64)
        return result

    # OPERATIONS
    def add_edges(
        self,
        user_id: str,
        atomic_edges: typing.Sequence[typing.Sequence[np.uint64]],
        *,
        affinities: typing.Sequence[np.float32] = None,
        source_coords: typing.Sequence[int] = None,
        sink_coords: typing.Sequence[int] = None,
        allow_same_segment_merge: typing.Optional[bool] = False,
        stitch_mode: typing.Optional[bool] = False,
        alone: bool = False,
    ) -> operation.GraphEditOperation.Result:
        """
        Adds an edge to the chunkedgraph
        Multi-user safe through locking of the root node
        This function acquires a lock and ensures that it still owns the
        lock before executing the write.
        :param alone: never made as one edit with merges that wait for the same objects
        :return: GraphEditOperation.Result
        """
        edit = operation.MergeOperation(
            self,
            user_id=user_id,
            added_edges=atomic_edges,
            affinities=affinities,
            source_coords=source_coords,
            sink_coords=sink_coords,
            allow_same_segment_merge=allow_same_segment_merge,
            stitch_mode=stitch_mode,
        )
        return waiting_edits.execute(edit, alone)

    def remove_edges(
        self,
        user_id: str,
        *,
        atomic_edges: typing.Sequence[typing.Tuple[np.uint64, np.uint64]] = None,
        source_ids: typing.Sequence[np.uint64] = None,
        sink_ids: typing.Sequence[np.uint64] = None,
        source_coords: typing.Sequence[typing.Sequence[int]] = None,
        sink_coords: typing.Sequence[typing.Sequence[int]] = None,
        mincut: bool = True,
        path_augment: bool = True,
        disallow_isolating_cut: bool = True,
        bb_offset: typing.Tuple[int, int, int] = (240, 240, 24),
    ) -> operation.GraphEditOperation.Result:
        """
        Removes edges - either directly or after applying a mincut
        Multi-user safe through locking of the root node
        This function acquires a lock and ensures that it still owns the
        lock before executing the write.
        :param atomic_edges: list of 2 uint64
        :param bb_offset: list of 3 ints
            [x, y, z] bounding box padding beyond box spanned by coordinates
        :return: GraphEditOperation.Result
        """
        source_ids = [source_ids] if np.isscalar(source_ids) else source_ids
        sink_ids = [sink_ids] if np.isscalar(sink_ids) else sink_ids
        if mincut:
            edit = operation.MulticutOperation(
                self,
                user_id=user_id,
                source_ids=source_ids,
                sink_ids=sink_ids,
                source_coords=source_coords,
                sink_coords=sink_coords,
                bbox_offset=bb_offset,
                path_augment=path_augment,
                disallow_isolating_cut=disallow_isolating_cut,
            )
            return waiting_edits.execute(edit)

        if not atomic_edges:
            # Shim - can remove this check once all functions call the split properly/directly
            if len(source_ids) != len(sink_ids):
                raise exceptions.PreconditionError(
                    "Split operation require the same number of source and sink IDs"
                )
            atomic_edges = np.array(
                [source_ids, sink_ids], dtype=basetypes.NODE_ID
            ).transpose()
        edit = operation.SplitOperation(
            self,
            user_id=user_id,
            removed_edges=atomic_edges,
            source_coords=source_coords,
            sink_coords=sink_coords,
        )
        return waiting_edits.execute(edit)

    def undo_operation(
        self, user_id: str, operation_id: np.uint64
    ) -> operation.GraphEditOperation.Result:
        """Applies the inverse of a previous GraphEditOperation
        :param user_id: str
        :param operation_id: operation_id to be inverted
        :return: GraphEditOperation.Result
        """
        edit = operation.GraphEditOperation.undo_operation(
            self,
            user_id=user_id,
            operation_id=operation_id,
            multicut_as_split=True,
        )
        return waiting_edits.execute(edit)

    def redo_operation(
        self, user_id: str, operation_id: np.uint64
    ) -> operation.GraphEditOperation.Result:
        """Re-applies a previous GraphEditOperation
        :param user_id: str
        :param operation_id: operation_id to be repeated
        :return: GraphEditOperation.Result
        """
        edit = operation.GraphEditOperation.redo_operation(
            self,
            user_id=user_id,
            operation_id=operation_id,
            multicut_as_split=True,
        )
        return waiting_edits.execute(edit)

    # HELPERS / WRAPPERS
    def is_root(self, node_id: basetypes.NODE_ID) -> bool:
        return self.get_chunk_layer(node_id) == self.meta.layer_count

    def get_serialized_info(self):
        return {"graph_id": self.graph_id}

    def get_node_id(
        self,
        segment_id: np.uint64,
        chunk_id: typing.Optional[np.uint64] = None,
        layer: typing.Optional[int] = None,
        x: typing.Optional[int] = None,
        y: typing.Optional[int] = None,
        z: typing.Optional[int] = None,
    ) -> np.uint64:
        return id_helpers.get_node_id(
            self.meta, segment_id, chunk_id=chunk_id, layer=layer, x=x, y=y, z=z
        )

    def get_segment_id(self, node_id: basetypes.NODE_ID):
        return id_helpers.get_segment_id(self.meta, node_id)

    def get_segment_id_limit(self, node_or_chunk_id: basetypes.NODE_ID):
        return id_helpers.get_segment_id_limit(self.meta, node_or_chunk_id)

    def get_chunk_layer(self, node_or_chunk_id: basetypes.NODE_ID):
        return chunk_utils.get_chunk_layer(self.meta, node_or_chunk_id)

    def get_chunk_layers(self, node_or_chunk_ids: typing.Sequence):
        return chunk_utils.get_chunk_layers(self.meta, node_or_chunk_ids)

    def get_chunk_coordinates(self, node_or_chunk_id: basetypes.NODE_ID):
        return chunk_utils.get_chunk_coordinates(self.meta, node_or_chunk_id)

    def get_chunk_coordinates_multiple(self, node_or_chunk_ids: typing.Sequence):
        node_or_chunk_ids = np.asarray(node_or_chunk_ids, dtype=basetypes.NODE_ID)
        layers = self.get_chunk_layers(node_or_chunk_ids)
        assert len(layers) == 0 or np.all(layers == layers[0]), "must be same layer."
        return chunk_utils.get_chunk_coordinates_multiple(self.meta, node_or_chunk_ids)

    def get_chunk_center_voxel(self, node_or_chunk_id: basetypes.NODE_ID) -> np.ndarray:
        """Approximate base-resolution voxel coord at the chunk's center.

        Useful for debugging: feed the returned ``[x, y, z]`` to NGL's
        position bar to navigate to where a chunk lives in the volume.
        Layer L chunk side = ``CHUNK_SIZE * 2 ** (L - 2)`` base voxels.
        """
        layer = int(self.get_chunk_layer(node_or_chunk_id))
        cx, cy, cz = self.get_chunk_coordinates(node_or_chunk_id)
        chunk_size = np.asarray(self.meta.graph_config.CHUNK_SIZE, dtype=int) * (
            2 ** (layer - 2)
        )
        origin = self.meta.voxel_bounds[:, 0] + np.array([cx, cy, cz]) * chunk_size
        return (origin + chunk_size // 2).astype(int)

    def get_chunk_id(
        self,
        node_id: basetypes.NODE_ID = None,
        layer: typing.Optional[int] = None,
        x: typing.Optional[int] = 0,
        y: typing.Optional[int] = 0,
        z: typing.Optional[int] = 0,
    ):
        return chunk_utils.get_chunk_id(
            self.meta, node_id=node_id, layer=layer, x=x, y=y, z=z
        )

    def get_chunk_ids_from_node_ids(self, node_ids: typing.Sequence):
        return chunk_utils.get_chunk_ids_from_node_ids(self.meta, node_ids)

    def get_children_chunk_ids(self, node_or_chunk_id: basetypes.NODE_ID):
        return chunk_hierarchy.get_children_chunk_ids(self.meta, node_or_chunk_id)

    def get_parent_chunk_id(
        self, node_or_chunk_id: basetypes.NODE_ID, parent_layer: int = None
    ):
        if not parent_layer:
            parent_layer = self.get_chunk_layer(node_or_chunk_id) + 1
        return chunk_hierarchy.get_parent_chunk_id(
            self.meta, node_or_chunk_id, parent_layer
        )

    def get_parent_chunk_id_multiple(self, node_or_chunk_ids: typing.Sequence):
        return chunk_hierarchy.get_parent_chunk_id_multiple(
            self.meta, node_or_chunk_ids
        )

    def get_parent_chunk_ids(self, node_or_chunk_id: basetypes.NODE_ID):
        return chunk_hierarchy.get_parent_chunk_ids(self.meta, node_or_chunk_id)

    def get_parent_chunk_id_dict(self, node_or_chunk_id: basetypes.NODE_ID):
        return chunk_hierarchy.get_parent_chunk_id_dict(self.meta, node_or_chunk_id)

    def get_cross_chunk_edges_layer(self, cross_edges: typing.Iterable):
        return edge_utils.get_cross_chunk_edges_layer(self.meta, cross_edges)

    def read_chunk_edges(
        self,
        chunk_ids: typing.Iterable,
        edge_types: typing.Iterable[str] = EDGE_TYPES,
        of: typing.Optional[np.ndarray] = None,
    ) -> typing.Dict[str, Edges]:
        """The chunks' edges of `edge_types`, by type, from their files, with `of`,
        supervoxels sorted, those alone whose first end is one of them; a request
        fetches a file once."""
        from ..io.edges import ChunkEdgesMemo, get_chunk_edges

        edges_dir = self.meta.data_source.EDGES
        coordinates = self.get_chunk_coordinates_multiple(chunk_ids)
        kept = edge_files(self, lambda: ChunkEdgesMemo(edges_dir))
        if kept is None:
            return get_chunk_edges(edges_dir, coordinates, edge_types, of)
        return kept.get(coordinates, edge_types, of)

    def read_chunk_edges_ahead(self, chunk_ids: typing.Iterable) -> None:
        """Start reading the chunks' edge files, which a later `read_chunk_edges` of the
        request waits for; nothing with no request open."""
        from ..io.edges import ChunkEdgesMemo

        if self.mock_edges is not None:
            return
        edges_dir = self.meta.data_source.EDGES
        kept = edge_files(self, lambda: ChunkEdgesMemo(edges_dir))
        if kept is not None:
            kept.ahead(self.get_chunk_coordinates_multiple(chunk_ids))

    def chunk_edge_parts(
        self,
        chunk_ids: typing.Iterable,
        edge_types: typing.Iterable[str] = EDGE_TYPES,
        *,
        of: np.ndarray,
        time_stamp: typing.Optional[datetime.datetime],
    ) -> list[Edges]:
        """The chunks' edges whose first end is one of `of`, supervoxels sorted, in parts:
        their files' of `edge_types`, a part a type, then those edits stored, by
        `get_edges_from_edits` at `time_stamp`, a part a chunk. An edge is in the file of
        each of its ends' chunks, that end first."""
        edited = self.get_edges_from_edits(chunk_ids, time_stamp).values()
        edited = [edge_utils.starting_in(edges, of) for edges in edited]
        # google does not provide a storage emulator at the moment
        # this is an ugly hack to avoid permission issues in tests
        # find a better way to test
        if self.mock_edges is not None:
            return [*edited, edge_utils.starting_in(self.mock_edges, of)]
        return [*self.read_chunk_edges(chunk_ids, edge_types, of).values(), *edited]

    def get_proofread_root_ids(
        self,
        start_time: typing.Optional[datetime.datetime] = None,
        end_time: typing.Optional[datetime.datetime] = None,
    ):
        from .misc import get_proofread_root_ids

        return get_proofread_root_ids(self, start_time, end_time)

    def get_earliest_timestamp(self):
        """
        A time after the whole ingest and before every edit: the end of the ingest, which
        the settings hold. Of a graph whose settings hold none, half a second before its
        first edit; the epoch, of one with no edit either.
        """
        stamped = self.meta.custom_data.get("earliest_ts")
        if stamped is not None:
            return datetime.datetime.fromisoformat(stamped)
        first = self._first_edit_time()
        if first is None:
            return datetime.datetime.fromtimestamp(0, tz=datetime.timezone.utc)
        return first - datetime.timedelta(milliseconds=500)

    def _first_edit_time(self) -> datetime.datetime | None:
        """
        When the first edit was made, looked for among the first 100 operations of the
        counter row whose edits are the oldest and, where it has none, of every other row.
        The first by time, not by number: an edit that waited for its turn is made after
        others asked later. And by its first try, the last cell of a row: one finished
        after its process died logs a later time beside its own.
        """
        logs, (oldest, *others) = attributes.OperationLogs, base.OPERATION_ROWS
        for counters in ([oldest], others):
            rows = self.client.read_nodes(
                node_ids=np.concatenate([row.ids(1, 100) for row in counters]),
                properties=[logs.OperationTimeStamp, logs.RootID],
            )
            if rows:
                return min(
                    (
                        row[logs.OperationTimeStamp][-1].value
                        if logs.OperationTimeStamp in row
                        else row[logs.RootID][-1].timestamp
                    )
                    for row in rows.values()
                )
        return None

    def get_operation_ids(self, node_ids: typing.Sequence):
        response = self.client.read_nodes(node_ids=node_ids)
        result = {}
        for node in node_ids:
            try:
                operations = response[node][attributes.OperationLogs.OperationID]
                result[node] = [(x.value, x.timestamp) for x in operations]
            except KeyError:
                ...
        return result

    def get_single_leaf_multiple(self, node_ids):
        """Returns the first supervoxel found for each node_id."""
        result = {}
        node_ids_copy = np.copy(node_ids)
        children = np.copy(node_ids)
        children_d = self.get_children(node_ids)
        while True:
            children = [children_d[k][0] for k in children]
            children = np.array(children, dtype=basetypes.NODE_ID)
            mask = self.get_chunk_layers(children) == 1
            result.update(
                [(node, sv) for node, sv in zip(node_ids[mask], children[mask])]
            )
            node_ids = node_ids[~mask]
            children = children[~mask]
            if children.size == 0:
                break
            children_d = self.get_children(children)
        return np.array([result[k] for k in node_ids_copy], dtype=basetypes.NODE_ID)

    def get_chunk_layers_and_coordinates(self, node_or_chunk_ids: typing.Sequence):
        """
        Helper function that wraps get chunk layer and coordinates for nodes at any layer.
        """
        node_or_chunk_ids = np.array(node_or_chunk_ids, dtype=basetypes.NODE_ID)
        layers = self.get_chunk_layers(node_or_chunk_ids)
        chunk_coords = np.zeros(shape=(len(node_or_chunk_ids), 3), dtype=int)
        for _layer in unique(layers):
            mask = layers == _layer
            _nodes = node_or_chunk_ids[mask]
            chunk_coords[mask] = chunk_utils.get_chunk_coordinates_multiple(
                self.meta, _nodes
            )
        return layers, chunk_coords

    def get_l2children(self, node_ids, *, include_level2: bool = False) -> np.ndarray:
        """
        Get L2 children of all node_ids, returns a flat array; with `include_level2`,
        those of `node_ids` at level 2 as well, in place of their children.
        """
        node_ids = np.asarray(node_ids, dtype=basetypes.NODE_ID)
        layers = self.get_chunk_layers(node_ids)
        assert np.all(layers >= 2), "nodes must be at layers >= 2"
        l2children = [types.empty_1d]
        if include_level2:
            l2children.append(node_ids[layers == 2])
            node_ids = node_ids[layers > 2]
        while node_ids.size:
            children = self.get_children(node_ids, flatten=True)
            layers = self.get_chunk_layers(children)
            l2children.append(children[layers == 2])
            node_ids = children[layers > 2]
        return np.concatenate(l2children)
