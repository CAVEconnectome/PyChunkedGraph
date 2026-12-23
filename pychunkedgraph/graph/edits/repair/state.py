"""
The integrity of a root's tree as edits found it, and the text a failed edit leaves.

A root's row holds an `Integrity` cell only once an edit met damage under it. Nothing
is scanned to write one, so a root with no such cell is valid as far as any edit saw.
"""

from datetime import datetime
from typing import Iterable, Sequence

import numpy as np

from ... import attributes
from ... import basetypes
from ... import serializers
from ...utils.id_helpers import chunk_id_range

from .check import roots_of
from .exceptions import DamagedHierarchy
from .records import Finding, Repair, integrity_cell

INTEGRITY = attributes.Hierarchy.Integrity
States = attributes.Hierarchy.IntegrityStates
# The most ids a log text lists of one finding, or of one thing a repair did.
_IDS_SHOWN = 10
# The most characters a log text holds of a failure's own message.
_MESSAGE_SHOWN = 300


def mark(cg, roots: Iterable[int], state: States, time: datetime) -> list[object]:
    """Rows stating `state` on each of `roots` at `time`; none holds a hierarchy cell."""
    return [
        cg.client.mutate_row(
            serializers.serialize_uint64(root),
            integrity_cell(state),
            time_stamp=time,
        )
        for root in roots
    ]


def roots_in_state(cg, state: States) -> np.ndarray:
    """
    The roots whose newest `Integrity` cell holds `state`, sorted. Storage filters on
    the value, so a root in another state, or in none, is never returned.
    """
    first, last = chunk_id_range(cg.meta, cg.get_chunk_id(layer=cg.meta.layer_count))
    return cg.client.read_node_ids_holding(first, last, INTEGRITY, state.value)


def repair_text(found: DamagedHierarchy, repair: Repair) -> str:
    """
    What an edit's first run met and what the retry's `repair` rebuilt, for the edit's
    log row: the row of an edit a retry let through holds this text alone.
    """
    return _text(found, repair)


def failure_text(
    cg,
    roots: Iterable[int],
    found: DamagedHierarchy,
    repair: Repair | None,
    last: BaseException,
) -> str:
    """
    The text of an edit's log row once damage failed it for good: what its first run
    met, what the retry's `repair` did when a retry ran, and what failed last; nothing
    of the edit is written. Each part lists ten ids at most beside their
    count, so it is bounded.
    """
    lines = [_text(found, repair)]
    lines.append(f"failed on {type(last).__name__}: {str(last)[:_MESSAGE_SHOWN]}")
    for finding in getattr(last, "findings", ()):
        lines.append(_stated([finding]))
        lines.extend(_under_other_roots(cg, finding.nodes[:_IDS_SHOWN], roots))
    return "\n".join(lines)


def _text(found: DamagedHierarchy, repair: Repair | None) -> str:
    """
    What the first run met: the findings `found` holds, or else its message; then what
    the retry's `repair` did, and "repair not run" when no retry ran.
    """
    done = "repair not run"
    if repair is not None:
        done = f"retry's repair {_did(repair)}"
    met = _stated(found.findings) if found.findings else str(found)
    return f"damaged hierarchy, {met}\n{done}"


def _did(repair: Repair) -> str:
    """The roots `repair`'s rebuild made."""
    return f"repaired the damaged nodes, making roots {_listed(sorted(set(repair.rebuilt)))}"


def _listed(nodes: Sequence[int]) -> str:
    """`nodes` as the first ten of them and their count."""
    shown = ", ".join(str(node) for node in nodes[:_IDS_SHOWN])
    return f"[{shown}] ({len(nodes)} in all)"


def _stated(findings: Iterable[Finding]) -> str:
    """Each finding as its layer, its nodes and what its kind says of them."""
    return "; ".join(
        f"layer {finding.layer}: {_listed(finding.nodes)} {finding.kind.value}"
        for finding in findings
    )


def _under_other_roots(cg, nodes: Sequence[int], roots: Iterable[int]) -> list[str]:
    """One line for each of `nodes` that sits under a root that is none of `roots`."""
    nodes = np.array(nodes, dtype=basetypes.NODE_ID)
    try:
        tops = roots_of(cg, nodes, None)
    except Exception:  # pylint: disable=broad-exception-caught
        # Describing a failure never replaces it: a root that cannot be read is left out.
        return []
    roots = np.array(list(roots), dtype=basetypes.NODE_ID)
    other = (tops != 0) & (tops != nodes)
    other &= ~np.isin(tops, roots)
    return [
        f"{node} is under root {top}, not a root of this edit"
        for node, top in zip(nodes[other].tolist(), tops[other].tolist())
    ]
