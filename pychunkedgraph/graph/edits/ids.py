"""
The new node IDs of one operation: the placeholders its edits build on, and the real
IDs a writing `finish` makes of the last round's, with one counter call per chunk and
one read. Each edit scope the operation opens holds a reference to its maker.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from kvdbclient.id_arrays import isin

from .. import basetypes
from .. import types


# TODO: move placeholder IDs, this maker and `swap_ids` of `cache.py`, to a common place
# for edits and ingest: `ingest/create` asks the counters for real IDs as it builds.
class IdMaker:
    """
    The new node IDs of one operation, made real once, at its end. The build takes
    placeholders: a chunk's bits joined with a segment from the top `RESERVED` of the
    chunk's segment space, which no counter reaches, so a placeholder decodes to the
    chunk and layer its real ID will have. Each edit scope opens a round, and every
    chunk's sequence runs on across rounds, so no two rounds of an operation hand out
    one placeholder; only the last round's are made real, by `real_ids`.
    """

    #: The segments held for placeholders at the top of each chunk's segment space.
    RESERVED = 1_000_000
    #: The most IDs one counter call asks for once a chunk asks again.
    MOST = 2**16
    #: The most counter calls made side by side.
    SIDE_BY_SIDE = 32

    def __init__(self):
        # chunk -> the segment its next placeholder takes, run on across rounds.
        self._next = {}
        # chunk -> (the highest segment a counter may hand out, whether it is the root
        # chunk, whose counter is sharded).
        self._chunks = {}
        # Each round's placeholders: chunk -> arrays, in the order handed out.
        self.rounds: list[dict[int, list[np.ndarray]]] = []

    def open_round(self) -> None:
        """Start a round: the placeholders taken from now on are those made real."""
        self.rounds.append({})

    def take(self, cg, chunk, count: int) -> np.ndarray:
        """`count` placeholders in `chunk`, the next in its sequence, ascending."""
        chunk = int(chunk)
        if chunk not in self._chunks:
            limit = int(cg.get_segment_id_limit(np.uint64(chunk)))
            if limit <= self.RESERVED:
                raise RuntimeError(f"chunk {chunk} has no room for placeholders")
            root = cg.get_chunk_layer(np.uint64(chunk)) == cg.meta.layer_count
            self._chunks[chunk] = (limit - self.RESERVED, bool(root))
            self._next[chunk] = limit - self.RESERVED + 1
        first = self._next[chunk]
        end = first + int(count)
        if end - 1 > self._chunks[chunk][0] + self.RESERVED:
            raise RuntimeError(f"chunk {chunk} ran out of placeholders")
        self._next[chunk] = end
        made = np.arange(first, end, dtype=basetypes.NODE_ID) | np.uint64(chunk)
        if not self.rounds:
            self.open_round()
        self.rounds[-1].setdefault(chunk, []).append(made)
        return made

    def handed(self) -> np.ndarray:
        """Every placeholder of every round."""
        held = [ids for one in self.rounds for kept in one.values() for ids in kept]
        return np.concatenate([types.empty_1d, *held]).astype(basetypes.NODE_ID)

    def refuse_left(self, ids: np.ndarray) -> None:
        """Raise when `ids` hold a placeholder this maker handed out: a holder the swap
        missed, which would reach storage or a caller."""
        ids = np.asarray(ids, dtype=basetypes.NODE_ID)
        left = ids[isin(ids, self.handed())]
        if left.size:
            shown = sorted(set(left.tolist()))[:20]
            raise RuntimeError(
                f"placeholder IDs left after the swap, nothing written: {shown}"
            )

    def real_ids(self, cg) -> dict[int, np.uint64]:
        """
        The real ID of each placeholder of the last round. One counter call per chunk,
        all side by side, the root chunk's from its shards, then one read of every
        candidate; a chunk a stored row took an ID of asks its counter again, doubling,
        until its count is free. A chunk's placeholders take its free IDs in the order
        handed out.
        """
        last = self.rounds[-1] if self.rounds else {}
        wanted = {chunk: np.concatenate(kept) for chunk, kept in last.items()}
        wanted = {chunk: ids for chunk, ids in wanted.items() if ids.size}
        free = {chunk: [] for chunk in wanted}
        short = {chunk: ids.size for chunk, ids in wanted.items()}
        size = dict(short)
        while short:
            drawn = self._drawn(cg, {chunk: size[chunk] for chunk in short})
            stored = cg.client.read_nodes(node_ids=np.concatenate(list(drawn.values())))
            taken = np.fromiter(stored, dtype=basetypes.NODE_ID, count=len(stored))
            for chunk, ids in drawn.items():
                ids = np.asarray(ids, dtype=basetypes.NODE_ID)
                ids = ids[~isin(ids, taken)]
                free[chunk].append(ids)
                short[chunk] -= ids.size
            short = {chunk: count for chunk, count in short.items() if count > 0}
            size = {chunk: min(size[chunk] * 2, self.MOST) for chunk in short}
        real = {}
        for chunk, ids in wanted.items():
            made = np.concatenate(free[chunk])[: ids.size]
            if np.any((made ^ np.uint64(chunk)) > self._chunks[chunk][0]):
                raise RuntimeError(f"chunk {chunk}'s counter reached its placeholders")
            real.update(zip(ids.tolist(), made))
        return real

    def _drawn(self, cg, sizes: dict[int, int]) -> dict[int, np.ndarray]:
        """
        Each chunk's next `sizes[chunk]` IDs from its counter, the calls side by side.
        """

        def draw(chunk):
            return cg.id_client.create_node_ids(
                np.uint64(chunk), size=sizes[chunk], root_chunk=self._chunks[chunk][1]
            )

        chunks = list(sizes)
        if len(chunks) == 1:
            return {chunks[0]: draw(chunks[0])}
        workers = min(len(chunks), self.SIDE_BY_SIDE)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return dict(zip(chunks, pool.map(draw, chunks)))
