"""Tests for pychunkedgraph.ingest.ran_agglomeration, over sharded files held in memory."""

from binascii import crc32
from types import SimpleNamespace

import numpy as np
import pytest

from pychunkedgraph.graph import basetypes
from pychunkedgraph.graph.chunks.utils import get_chunk_id
from pychunkedgraph.graph.edges import EDGE_TYPES, Edges
from pychunkedgraph.graph.meta import ChunkedGraphMeta, DataSource, GraphConfig
from pychunkedgraph.ingest import ran_agglomeration as reader

_INF = float("inf")
#: Edges by the two supervoxels each joins, with its affinity and its area.
Read = dict[tuple[int, int], tuple[float, float]]


def _sealed(data: np.ndarray) -> bytes:
    """`data` as a file holds it, its checksum last."""
    content = data.tobytes()
    return content + np.array([crc32(content)], dtype=np.uint32).tobytes()


def _file(chunks: dict, pairs: bool = False) -> bytes:
    """A sharded file as the module says one is laid out: the data of each chunk, by its
    ID, or by the IDs of two chunks with `pairs`, then their index."""
    body, index, at = b"", [], reader.HEADER_LEN
    for chunk, data in chunks.items():
        sealed = _sealed(data)
        index.append((chunk, at, len(sealed)))
        body, at = body + sealed, at + len(sealed)
    chunk_type = "2u8" if pairs else "u8"
    columns = [("chunkid", chunk_type), ("offset", "u8"), ("size", "u8")]
    index = _sealed(np.array(index, dtype=columns))
    header = b"SO01" + np.array([at, len(index)], dtype=np.uint64).tobytes()
    return header + body + index


class Bucket:
    """CloudFiles over `files`, by name, in whatever folder; `lasts` calls to `get` find
    them, and none after."""

    def __init__(self, files: dict[str, bytes], lasts: int = 1000) -> None:
        self.files, self.left = files, lasts

    def __call__(self, folder: str) -> "Bucket":
        return self

    def get(self, asked, raw: bool) -> list[dict[str, object]]:
        self.left -= 1
        held = self.files if self.left >= 0 else {}
        return [
            {
                "path": one["path"],
                "content": (
                    held[one["path"]][int(one["start"]) : int(one["end"])]
                    if one["path"] in held
                    else None
                ),
            }
            for one in asked
        ]


class Dataset:
    """A dataset of data version 4, its raw files in `files`, and what was stored of it."""

    def __init__(self, monkeypatch, edges="gs://e", components="gs://c") -> None:
        source = DataSource(EDGES=edges, COMPONENTS=components, DATA_VERSION=4)
        meta = ChunkedGraphMeta(GraphConfig(ID="g", CHUNK_SIZE=[64, 64, 64]), source)
        meta.layer_count = 4
        meta._ws_info_d = {"scales": [{"resolution": [1, 1, 1]}]}
        config = SimpleNamespace(AGGLOMERATION="gs://raw")
        self.manager = SimpleNamespace(cg_meta=meta, config=config)
        self.files: dict[str, bytes] = {}
        self.stored: list[tuple] = []
        monkeypatch.setattr(reader, "CloudFiles", Bucket(self.files))
        for name in ("put_chunk_edges", "put_chunk_components"):
            monkeypatch.setattr(reader, name, lambda *args: self.stored.append(args))

    def chunk(self, *coord: int) -> int:
        x, y, z = coord
        return int(get_chunk_id(self.manager.cg_meta, layer=1, x=x, y=y, z=z))

    def rows(self, *edges: tuple[int, int, float, int]) -> np.ndarray:
        """Edges as a file tells them, whose affinity and area lie along x alone."""
        rows = [edge + (0, 0, 0, 0) for edge in edges]
        return np.array(rows, dtype=self.manager.cg_meta.edge_dtype)


@pytest.fixture
def dataset(monkeypatch) -> Dataset:
    return Dataset(monkeypatch)


def _read(edges: Edges) -> Read:
    columns = (edges.affinities, edges.areas)
    values = zip(*(column.tolist() for column in columns))
    return dict(zip(map(tuple, edges.get_pairs().tolist()), values))


def test_data_whose_checksum_is_another_s_raises(dataset):
    rows = dataset.rows((1, 2, 0.5, 10))
    whole, kind = _sealed(rows), rows.dtype
    (found,) = reader._parse_edge_payloads([{"content": whole}], kind)
    assert found.tolist() == rows.tolist()
    with pytest.raises(AssertionError):
        reader._parse_edge_payloads([{"content": whole[:-1] + b"\0"}], kind)


class TestRawEdges:
    """`read_raw_edge_data`: a chunk's edges, from the files of every chunk about it."""

    @pytest.fixture
    def filled(self, dataset) -> Dataset:
        """Edges of chunk (1, 0, 0), some of them in two files, or told by the chunk
        across; and one of another chunk in each."""
        own, before, after = (dataset.chunk(x, 0, 0) for x in (1, 0, 2))
        rows = dataset.rows
        dataset.files.update(
            {
                "in_chunk_0_0_0_0.data": _file(
                    {own: rows((1, 2, 0.5, 10)), before: rows((90, 91, 1, 1))}
                ),
                "in_chunk_0_1_0_0.data": _file(
                    {
                        after: rows((92, 93, 1, 1)),
                        own: rows((1, 2, 0.25, 5), (3, 4, 1, 1)),
                    }
                ),
                "between_chunks_0_0_0_0.data": _file(
                    {
                        (own, before): rows((1, 11, 0.5, 2)),
                        (before, own): rows((12, 2, 0.25, 3)),
                        (before, after): rows((94, 95, 1, 1)),
                    },
                    pairs=True,
                ),
                "between_chunks_0_1_0_0.data": _file(
                    {(own, after): rows((3, 21, 0.75, 4))}, pairs=True
                ),
                "fake_0_1_0_0.data": _file(
                    {(after, own): rows((22, 4, 0.1, 7))}, pairs=True
                ),
            }
        )
        return dataset

    def test_each_kind_its_own_end_first_and_what_two_files_tell_summed(self, filled):
        """One a cut supervoxel left has no affinity a cut could take, and is stored."""
        found = reader.read_raw_edge_data(filled.manager, [1, 0, 0])
        assert {kind: _read(edges) for kind, edges in found.items()} == {
            EDGE_TYPES.in_chunk: {(1, 2): (0.75, 15), (3, 4): (1, 1)},
            EDGE_TYPES.between_chunk: {
                (1, 11): (0.5, 2),
                (2, 12): (0.25, 3),
                (3, 21): (0.75, 4),
            },
            EDGE_TYPES.cross_chunk: {(4, 22): (_INF, 1)},
        }
        ((folder, coord, edges, _),) = filled.stored
        assert (folder, coord) == ("gs://e", [1, 0, 0]) and edges is found

    def test_a_dataset_with_no_place_for_edges_stores_none(self, filled):
        source = filled.manager.cg_meta.data_source._replace(EDGES=None)
        filled.manager.cg_meta._data_source = source
        found = reader.read_raw_edge_data(filled.manager, [1, 0, 0])
        assert len(found[EDGE_TYPES.in_chunk]) == 2 and not filled.stored

    @pytest.mark.parametrize("lasts", [0, 2])
    def test_a_chunk_with_no_file_has_no_edge(self, filled, monkeypatch, lasts):
        """Nor has one whose file is gone once its index was read."""
        for name in list(filled.files):
            if not name.startswith("in_chunk"):
                del filled.files[name]
        monkeypatch.setattr(reader, "CloudFiles", Bucket(filled.files, lasts))
        found = reader.read_raw_edge_data(filled.manager, [1, 0, 0])
        assert [len(edges) for edges in found.values()] == [0, 0, 0]
        assert not filled.stored


@pytest.mark.parametrize(
    "one, other, found",
    [
        ((1, 0, 0), (0, 0, 0), {(0, 0, 0)}),
        ((1, 1, 1), (0, 1, 1), {(0, y, z) for y in (0, 1) for z in (0, 1)}),
        ((1, 1, 1), (1, 1, 2), {(x, y, 1) for x in (0, 1) for y in (0, 1)}),
    ],
)
def test_the_files_two_chunks_share_are_of_the_chunks_below_their_face(
    dataset, one, other, found
):
    """Whichever is named first, and none past the volume's start."""
    for pair in ((one, other), (other, one)):
        chunks = reader._get_cont_chunk_coords(dataset.manager, *map(np.array, pair))
        assert {tuple(coord.tolist()) for coord in chunks} == found


def test_two_chunks_that_share_no_face_have_no_such_files(dataset):
    apart = np.array([1, 1, 0]), np.array([0, 0, 0])
    with pytest.raises(AssertionError):
        reader._get_cont_chunk_coords(dataset.manager, *apart)


class TestRawAgglomeration:
    """`read_raw_agglomeration_data`: which supervoxels about a chunk are one object."""

    @pytest.fixture
    def filled(self, dataset) -> Dataset:
        """Of chunk (1, 1, 1): pairs joined in it, in its parent, and in the next one."""
        pairs = lambda *rows: np.array(rows, dtype=basetypes.NODE_ID)
        own, beside = dataset.chunk(1, 1, 1), dataset.chunk(2, 1, 1)
        dataset.files.update(
            {
                "done_0_1_1_1.data": _file({own: pairs((1, 2), (5, 6))}),
                "done_1_0_0_0.data": _file(
                    {beside: pairs((90, 91)), own: pairs((2, 3))}
                ),
                "done_0_2_1_1.data": _file({beside: pairs((3, 4))}),
            }
        )
        return dataset

    def test_what_any_file_joins_is_one(self, filled):
        found = reader.read_raw_agglomeration_data(filled.manager, np.array([1, 1, 1]))
        assert set(found) == {1, 2, 3, 4, 5, 6}
        assert found[1] == found[2] == found[3] == found[4] != found[5] == found[6]
        ((folder, components, coord),) = filled.stored
        assert folder == "gs://c" and coord.tolist() == [1, 1, 1]
        assert sorted(map(sorted, components)) == [[1, 2, 3, 4], [5, 6]]

    def test_a_dataset_with_no_place_for_components_stores_none(self, filled):
        source = filled.manager.cg_meta.data_source._replace(COMPONENTS=None)
        filled.manager.cg_meta._data_source = source
        assert reader.read_raw_agglomeration_data(filled.manager, np.array([1, 1, 1]))
        assert not filled.stored

    @pytest.mark.parametrize("lasts", [0, 2])
    def test_no_file_joins_nothing(self, filled, monkeypatch, lasts):
        monkeypatch.setattr(reader, "CloudFiles", Bucket(filled.files, lasts))
        coord = np.array([1, 1, 1])
        assert reader.read_raw_agglomeration_data(filled.manager, coord) == {}
        assert not filled.stored


def _edges(**pairs) -> dict[str, Edges]:
    """Edges of each kind, by the pairs each joins."""
    found = {}
    for name, kind in EDGE_TYPES._asdict().items():
        ends = np.array(pairs.get(name, []), dtype=basetypes.NODE_ID).reshape(-1, 2)
        found[kind] = Edges(ends[:, 0], ends[:, 1])
    return found


class TestActiveEdges:
    @pytest.mark.parametrize(
        "objects, active, alone",
        [
            ({1: 0, 2: 0, 3: 0, 4: 1}, [True, False], []),
            ({1: 0, 3: 0}, [False, False], [2, 4]),
            ({}, [False, False], [1, 2, 3, 4]),
        ],
    )
    def test_an_edge_is_active_inside_one_object(self, objects, active, alone):
        """A supervoxel of the chunk that no object names is alone."""
        flags, isolated = reader.define_active_edges(
            _edges(in_chunk=[(1, 2), (3, 4)]), objects
        )
        assert flags[EDGE_TYPES.in_chunk].tolist() == active
        assert flags[EDGE_TYPES.between_chunk].size == 0 and isolated.tolist() == alone

    def test_one_a_cut_supervoxel_left_is_active_whatever_the_objects(self):
        """And every supervoxel of the chunk is told, so each lands in some object."""
        edges = _edges(
            in_chunk=[(1, 2)], between_chunk=[(3, 13), (4, 14)], cross_chunk=[(5, 15)]
        )
        kept, svs = reader.get_active_edges(edges, {1: 0, 2: 1, 3: 0, 13: 0, 4: 0})
        pairs = {kind: held.get_pairs().tolist() for kind, held in kept.items()}
        assert pairs == {
            EDGE_TYPES.in_chunk: [],
            EDGE_TYPES.between_chunk: [[3, 13]],
            EDGE_TYPES.cross_chunk: [[5, 15]],
        }
        assert svs.tolist() == [1, 2, 3, 4, 5]
