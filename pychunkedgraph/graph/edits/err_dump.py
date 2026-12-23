"""Best-effort error artifact dumps for edit operations.

Writes a JSON blob per failed operation to the diagnostics store, as
`graphene_diagnostics/{cg.graph_id}/errors/{op_id}.json` beside the graph's
mesh dir, so logs stay concise while the full payload (ids, edges,
traceback) survives for later inspection. `read_err_artifact(cg, op_id)`
reads it back.
"""

import traceback
from datetime import datetime

import numpy as np

from pychunkedgraph.profiler import store as diagnostics

# The diagnostics store's kind for a failed operation's dump.
ERRORS = "errors"

_DUMP_ATTRS = (
    "source_ids",
    "sink_ids",
    "source_coords",
    "sink_coords",
    "added_edges",
    "removed_edges",
    "atomic_edges",
    "affinities",
    "bbox_offset",
)


def _json_safe(obj):
    """Recursively coerce numpy + datetime into JSON-serializable types."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, datetime):
        return obj.isoformat()
    return obj


@diagnostics.best_effort(str)
def payload_summary(op) -> str:
    """One-line operation source/sink summary for diagnostic log lines; never raises."""
    src = getattr(op, "source_ids", None)
    snk = getattr(op, "sink_ids", None)
    if src is None and snk is None:
        return ""
    return (
        f" source_ids={src.tolist() if src is not None else None}"
        f" sink_ids={snk.tolist() if snk is not None else None}"
    )


@diagnostics.best_effort(dict)
def build_err_payload(op, op_id, err) -> dict[str, object]:
    """Structured operation snapshot capturing inputs + traceback for replay. Never
    raises: it runs inside the handler of the error it describes."""
    payload = {
        "op_type": type(op).__name__,
        "op_id": int(op_id),
        "exception_class": type(err).__name__,
        "exception_message": str(err),
        "traceback": traceback.format_exc(),
        "user_id": getattr(op, "user_id", None),
        "parent_ts": getattr(op, "parent_ts", None),
    }
    for attr in _DUMP_ATTRS:
        val = getattr(op, attr, None)
        if val is not None:
            payload[attr] = val
    return payload


@diagnostics.best_effort(lambda: None)
def dump_err_artifact(cg, op_id, payload):
    """Write the operation's `errors` artifact. Returns URL or None; never raises."""
    return diagnostics.put_json(cg, ERRORS, f"{op_id}.json", _json_safe(payload))


def read_err_artifact(cg, op_id):
    """Return the artifact dict for this `op_id`, or None if missing."""
    return diagnostics.get_json(cg, ERRORS, f"{op_id}.json")
