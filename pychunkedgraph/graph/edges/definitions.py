"""
Edge data structures and type definitions.
"""

from collections import namedtuple
from typing import Optional

import numpy as np

from pychunkedgraph.graph import basetypes

_edge_type_fileds = ("in_chunk", "between_chunk", "cross_chunk")
_edge_type_defaults = ("in", "between", "cross")

EdgeTypes = namedtuple("EdgeTypes", _edge_type_fileds, defaults=_edge_type_defaults)
EDGE_TYPES = EdgeTypes()

DEFAULT_AFFINITY = np.finfo(np.float32).tiny
DEFAULT_AREA = np.finfo(np.float32).tiny
ADJACENCY_DTYPE = np.dtype(
    [
        ("node", basetypes.NODE_ID),
        ("aff", basetypes.EDGE_AFFINITY),
        ("area", basetypes.EDGE_AREA),
    ]
)
ZSTD_EDGE_COMPRESSION = 17


def _weights(values: Optional[np.ndarray], size: int, default) -> np.ndarray:
    """A column of `size` weights: `values`, or `default` throughout for no value."""
    if values is None or len(values) == 0:
        return np.full(size, default)
    assert len(values) == size
    return values


class Edges:
    def __init__(
        self,
        node_ids1: np.ndarray,
        node_ids2: np.ndarray,
        *,
        affinities: Optional[np.ndarray] = None,
        areas: Optional[np.ndarray] = None,
    ):
        if affinities is not None:
            affinities = np.array(affinities, dtype=basetypes.EDGE_AFFINITY)
        if areas is not None:
            areas = np.array(areas, dtype=basetypes.EDGE_AREA)
        self._hold(
            np.array(node_ids1, dtype=basetypes.NODE_ID),
            np.array(node_ids2, dtype=basetypes.NODE_ID),
            affinities,
            areas,
        )

    @classmethod
    def over(
        cls,
        node_ids1: np.ndarray,
        node_ids2: np.ndarray,
        affinities: np.ndarray,
        areas: np.ndarray,
    ) -> "Edges":
        """
        The edges of these columns, each of its own type already, held as they are and
        not copied as the constructor copies them.
        """
        edges = cls.__new__(cls)
        edges._hold(node_ids1, node_ids2, affinities, areas)
        return edges

    def _hold(self, node_ids1, node_ids2, affinities, areas) -> None:
        assert node_ids1.size == node_ids2.size
        self.node_ids1, self.node_ids2 = node_ids1, node_ids2
        self._as_pairs = None
        self._affinities = _weights(affinities, node_ids1.size, DEFAULT_AFFINITY)
        self._areas = _weights(areas, node_ids1.size, DEFAULT_AREA)

    @property
    def affinities(self) -> np.ndarray:
        return self._affinities

    @affinities.setter
    def affinities(self, affinities):
        self._affinities = affinities

    @property
    def areas(self) -> np.ndarray:
        return self._areas

    @areas.setter
    def areas(self, areas):
        self._areas = areas

    @classmethod
    def concatenate(cls, parts: list["Edges"]) -> "Edges":
        """
        The edges of `parts` laid end to end in their order, by one concatenation of each
        column; no parts give no edges.
        """
        if not parts:
            return cls([], [])
        columns = {
            "node_ids1": basetypes.NODE_ID,
            "node_ids2": basetypes.NODE_ID,
            "affinities": basetypes.EDGE_AFFINITY,
            "areas": basetypes.EDGE_AREA,
        }
        # Each is new memory, whatever its parts lie over.
        return cls.over(
            *(
                np.concatenate(
                    [getattr(part, name) for part in parts],
                    dtype=dtype,
                    casting="unsafe",
                )
                for name, dtype in columns.items()
            )
        )

    def __add__(self, other):
        """add two Edges instances"""
        return Edges.concatenate([self, other])

    def __iadd__(self, other):
        joined = Edges.concatenate([self, other])
        self.node_ids1, self.node_ids2 = joined.node_ids1, joined.node_ids2
        self.affinities, self.areas = joined.affinities, joined.areas
        return self

    def __len__(self):
        return self.node_ids1.size

    def __getitem__(self, key):
        """`key` must be a boolean numpy array."""
        try:
            return Edges(
                self.node_ids1[key],
                self.node_ids2[key],
                affinities=self.affinities[key],
                areas=self.areas[key],
            )
        except Exception as err:
            raise (err)

    def get_pairs(self) -> np.ndarray:
        """
        return numpy array of edge pairs [[sv1, sv2] ... ]
        """
        if not self._as_pairs is None:
            return self._as_pairs
        self._as_pairs = np.column_stack((self.node_ids1, self.node_ids2))
        return self._as_pairs
