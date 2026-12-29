"""Tests for pychunkedgraph.graph.edits.ids: each states the defect it alone would catch."""

from types import SimpleNamespace

import numpy as np
import pytest

from pychunkedgraph.graph import basetypes
from pychunkedgraph.graph.cache import (
    edit_scope,
    id_maker,
    pending_rows,
    set_children,
    take,
)
from pychunkedgraph.graph.edits.ids import IdMaker

from ...helpers import SV, build_graph
from ..test_cache import T1, _Client, ids

_LAYER_SHIFT = np.uint64(56)
_SEGMENTS = 2**40 - 1


def _chunk(layer: int, x: int = 0) -> int:
    """A chunk of the counted graph: its layer in the top byte, `x` below it."""
    return (layer << 56) | (x << 40)


class _Counted:
    """
    A graph object with per chunk counters: `asked` holds each counter call as (chunk,
    size, root), `read` each read of new IDs, and `stored` the IDs storage holds.
    """

    def __init__(self, stored=()):
        self.meta = SimpleNamespace(layer_count=4)
        self.stored = {int(node) for node in stored}
        self.counters, self.asked, self.read = {}, [], []
        self.id_client = SimpleNamespace(
            create_node_ids=self._create, takes_turns=False
        )
        self.client = _Client()
        self.client.read_nodes = self._read_nodes

    def get_segment_id_limit(self, node):
        return np.uint64(_SEGMENTS)

    def get_chunk_layer(self, node):
        return int(np.uint64(node) >> _LAYER_SHIFT)

    def _create(self, chunk, size, root_chunk=False):
        chunk = int(chunk)
        self.asked.append((chunk, size, root_chunk))
        low = self.counters.get(chunk, 0) + 1
        self.counters[chunk] = low + size - 1
        return np.arange(low, low + size, dtype=basetypes.NODE_ID) | np.uint64(chunk)

    def _read_nodes(self, node_ids):
        self.read.append(sorted(int(node) for node in node_ids))
        return {node: {} for node in node_ids if int(node) in self.stored}


class TestIdMaker:
    """The placeholders an operation's edits take, and the real IDs they become."""

    def test_a_placeholder_decodes_to_its_chunk_and_layer(self, gen_graph):
        """
        i.4: a placeholder carrying another chunk's bits, or another layer's, which
        the build's chunk and layer reads would place wrongly.
        """
        cg, sv = build_graph(gen_graph, n_layers=4, supervoxels={"a": SV()})
        l2 = cg.get_parent(sv["a"])
        chunks = [cg.get_chunk_id(l2)]
        chunks += [cg.get_chunk_id(layer=layer) for layer in (3, cg.meta.layer_count)]
        with edit_scope(cg, ids=IdMaker()):
            for chunk in chunks:
                made = take(cg, chunk, 3)
                floor = int(cg.get_segment_id_limit(chunk)) - IdMaker.RESERVED
                assert made.dtype == basetypes.NODE_ID
                assert made.tolist() == sorted(made.tolist())
                for node in made:
                    assert cg.get_chunk_id(node) == chunk
                    assert cg.get_chunk_layer(node) == cg.get_chunk_layer(chunk)
                    assert int(node) ^ int(chunk) > floor
                assert not cg.client.read_nodes(node_ids=made)

    def test_rounds_hand_out_distinct_placeholders_and_only_the_last_is_made_real(
        self,
    ):
        """
        i.5: a round handing out a placeholder an earlier one did, or an earlier
        round's placeholders made real, burning IDs on a run that never writes.
        """
        cg, maker = _Counted(), IdMaker()
        chunk, other = _chunk(2), _chunk(3, x=1)
        with edit_scope(cg, ids=maker):
            first = take(cg, chunk, 2)
        with edit_scope(cg, ids=maker):
            assert id_maker(cg) is maker
            second = np.concatenate([take(cg, chunk, 2), take(cg, other, 1)])
        assert not np.isin(first, second).any()
        assert len(maker.rounds) == 2 and not cg.asked
        real = maker.real_ids(cg)
        assert sorted(real) == sorted(second.tolist())
        assert sorted(cg.asked) == sorted([(chunk, 2, False), (other, 1, False)])
        assert len(cg.read) == 1

    def test_a_taken_id_is_skipped_and_the_counter_asked_again_doubling(self):
        """
        i.2: a real ID a stored row holds handed to a placeholder, or the edit
        failing on it; and a chunk asked again for no more than it lacks doubling.
        """
        chunk, top = _chunk(2), _chunk(4)
        cg = _Counted(stored=[chunk | 1, chunk | 2, chunk | 3])
        maker = IdMaker()
        with edit_scope(cg, ids=maker):
            placeholders = take(cg, chunk, 2)
            root = take(cg, top, 1)
        real = maker.real_ids(cg)
        assert [real[int(p)] for p in placeholders] == [chunk | 4, chunk | 5]
        assert real[int(root[0])] == top | 1
        assert [ask for ask in cg.asked if ask[0] == chunk] == [
            (chunk, 2, False),
            (chunk, 4, False),
        ]
        assert (top, 1, True) in cg.asked
        assert len(cg.read) == 2

    def test_a_placeholder_left_in_a_row_fails_before_any_row_is_built(self):
        """
        i.1: a holder the swap missed reaching storage: the rows' guard raises on
        it before any row is built.
        """
        cg = _Counted()
        cg.client.mutate_row = lambda *args, **kwargs: pytest.fail("a row was built")
        with edit_scope(cg, ids=IdMaker()):
            (placeholder,) = take(cg, _chunk(2), 1)
            set_children(cg, placeholder, ids(5), time_stamp=T1)
            maker = id_maker(cg)
            with pytest.raises(RuntimeError, match="placeholder IDs left"):
                pending_rows(cg, maker.refuse_left)
            maker.refuse_left(ids(5, 6))

    def test_an_edit_that_opened_no_round_has_one(self):
        maker = IdMaker()
        made = maker.take(_Counted(), _chunk(2), 2)
        assert maker.handed().tolist() == made.tolist()

    def test_a_chunk_with_no_room_for_placeholders_is_refused(self, monkeypatch):
        """i.4: a placeholder past its chunk's last segment is another chunk's ID."""
        cg = _Counted()
        monkeypatch.setattr(IdMaker, "RESERVED", 10)
        maker = IdMaker()
        maker.take(cg, _chunk(2), 10)
        with pytest.raises(RuntimeError, match="ran out of placeholders"):
            maker.take(cg, _chunk(2), 1)
        cg.get_segment_id_limit = lambda node: np.uint64(10)
        with pytest.raises(RuntimeError, match="no room for placeholders"):
            maker.take(cg, _chunk(3), 1)

    def test_a_counter_that_reached_the_placeholders_is_refused(self, monkeypatch):
        """i.2: a real ID that is one of the placeholders of another edit."""
        cg, chunk = _Counted(), _chunk(2)
        monkeypatch.setattr(IdMaker, "RESERVED", 10)
        maker = IdMaker()
        maker.take(cg, chunk, 1)
        cg.counters[chunk] = _SEGMENTS - 10
        with pytest.raises(RuntimeError, match="counter reached its placeholders"):
            maker.real_ids(cg)
