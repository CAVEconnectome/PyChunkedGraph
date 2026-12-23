"""Re-runnable dry-run profile harness for SV splits.

Drives an SV-split operation end-to-end under ``PCG_DRY_RUN=1`` so no
BT or OCDBT state is mutated, captures per-stage timing + memory + IO
metrics into a ``HierarchicalProfiler`` (one ``BlockMetrics`` row per
stage), and snapshots each stage's intermediate result into a
``RunRecord`` dataclass that's persisted alongside the profiler.

The persisted run lets the user iterate on a single heavy stage in
isolation (e.g. profile just ``split_supervoxels`` after editing it)
without re-running the prior stages.
"""

import hashlib
import json
import pickle
import shutil
import sys
import tempfile
import traceback
from contextlib import contextmanager, nullcontext, redirect_stdout
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .... import NOTICE, VERBOSE, configure_logging
from ....app.segmentation.common import _get_sources_and_sinks
from ....profiler import HierarchicalProfiler, get_profiler
from . import edits
from ..dry_run import dry_run_scope
from ...operation import Cut, MulticutOperation, SvSplitRequired
from ...utils import generic as _generic

_CACHE_ROOT = Path(tempfile.gettempdir()) / "pcg_split_profile"


@dataclass
class RunRecord:
    """Per-stage record/outputs captured during a ``run_split_profile`` run.

    Persisted to disk alongside the profiler so single-stage replays
    can reuse the record without re-running prior stages. Every field
    matches the exact value at the corresponding call site in
    ``MulticutOperation._apply``.
    """

    operation_id: Optional[int] = None
    timestamp: Any = None
    source_ids_pre: Optional[np.ndarray] = None
    sink_ids_pre: Optional[np.ndarray] = None
    source_coords: Optional[np.ndarray] = None
    sink_coords: Optional[np.ndarray] = None
    sv_remapping: Optional[dict] = None
    plan_tasks: Any = None
    plan_chunk_ids: Any = None
    sv_result: Any = None
    cut: Any = None
    result: Any = None


def _payload_canonical(payload: dict) -> str:
    """Canonical JSON encoding used for hashing and collision detection."""
    return json.dumps(payload, sort_keys=True)


def _payload_sha(payload: dict) -> str:
    """First 8 hex chars of sha256 over the canonical-JSON payload."""
    return hashlib.sha256(_payload_canonical(payload).encode()).hexdigest()[:8]


def run_dir(cg, payload: dict) -> Path:
    """Cache directory for ``(cg.graph_id, payload)`` under system tmp."""
    return _CACHE_ROOT / cg.graph_id / _payload_sha(payload)


@contextmanager
def count_io(cg):
    """Count BT row reads + OCDBT bytes read for the wrapped block.

    Wraps ``cg.client.read_nodes`` and ``cg.client.read_log_entries``
    (BT reads), plus the segmentation store every segmentation read
    goes through (OCDBT reads), whichever module reads. All originals
    are restored on exit.
    """
    counters: Dict[str, int] = {
        "bt_row_reads": 0,
        "bt_log_reads": 0,
        "ocdbt_reads": 0,
        "ocdbt_bytes": 0,
    }

    orig_read_nodes = cg.client.read_nodes

    def wrap_read_nodes(*a, **k):
        result = orig_read_nodes(*a, **k)
        counters["bt_row_reads"] += len(result) if result is not None else 0
        return result

    orig_read_log = cg.client.read_log_entries

    def wrap_read_log(*a, **k):
        result = orig_read_log(*a, **k)
        counters["bt_log_reads"] += len(result) if result is not None else 0
        return result

    cg.client.read_nodes = wrap_read_nodes
    cg.client.read_log_entries = wrap_read_log

    # Every segmentation read takes its store from `_segmentation_store`, so counting
    # the reads of the store it returns counts each once, whichever module reads.
    orig_store = _generic._segmentation_store

    def counted_store(meta, mip=0):
        return _CountedStore(orig_store(meta, mip), counters)

    _generic._segmentation_store = counted_store

    try:
        yield counters
    finally:
        cg.client.read_nodes = orig_read_nodes
        cg.client.read_log_entries = orig_read_log
        _generic._segmentation_store = orig_store


class _CountedStore:
    """A segmentation store whose box reads add their count and bytes to `counters`."""

    def __init__(self, store, counters: Dict[str, int]) -> None:
        self._store = store
        self._counters = counters

    def __getattr__(self, name: str):
        return getattr(self._store, name)

    def __getitem__(self, key) -> "_CountedBox":
        return _CountedBox(self._store[key], self._counters)


class _CountedBox:
    """One box of a counted store, counted when its read's result is taken."""

    def __init__(self, box, counters: Dict[str, int]) -> None:
        self._box = box
        self._counters = counters

    def read(self) -> "_CountedBox":
        self._pending = self._box.read()
        return self

    def result(self) -> np.ndarray:
        array = self._pending.result()
        self._counters["ocdbt_reads"] += 1
        self._counters["ocdbt_bytes"] += int(np.asarray(array).nbytes)
        return array


def build_op(
    cg,
    payload: dict,
    *,
    user_id: str = "dry_run_profile",
    bbox_offset: Tuple[int, int, int] = (240, 240, 24),
) -> MulticutOperation:
    """Decode a /split JSON payload and instantiate ``MulticutOperation``.

    Mirrors ``ChunkedGraph.remove_edges`` direct instantiation pattern.
    The caller drives ``op.execute()``.
    """
    source_ids, sink_ids, source_coords, sink_coords = _get_sources_and_sinks(
        cg, payload
    )
    op = MulticutOperation(
        cg,
        user_id=user_id,
        source_ids=source_ids,
        sink_ids=sink_ids,
        source_coords=source_coords,
        sink_coords=sink_coords,
        bbox_offset=bbox_offset,
    )
    return op


def _save_run(
    cg,
    payload: dict,
    profiler: HierarchicalProfiler,
    record: RunRecord,
) -> Path:
    """Write run artifacts under ``run_dir``; raise on payload-hash collision."""
    target = run_dir(cg, payload)
    payload_path = target / "payload.json"
    incoming = _payload_canonical(payload)
    if payload_path.exists():
        existing = payload_path.read_text()
        if existing != incoming:
            raise RuntimeError(
                f"payload-hash collision at {target}: "
                "existing payload != incoming payload"
            )
    target.mkdir(parents=True, exist_ok=True)
    with open(target / "record.pkl", "wb") as f:
        pickle.dump(record, f)
    with open(target / "profiler.pkl", "wb") as f:
        pickle.dump(profiler, f)
    buf = StringIO()
    with redirect_stdout(buf):
        profiler.metrics_report()
    (target / "metrics.txt").write_text(buf.getvalue())
    payload_path.write_text(incoming)
    return target


def load_run(cg, payload: dict) -> Tuple[HierarchicalProfiler, RunRecord]:
    """Restore a prior ``run_split_profile`` result from disk."""
    target = run_dir(cg, payload)
    with open(target / "profiler.pkl", "rb") as f:
        profiler = pickle.load(f)
    with open(target / "record.pkl", "rb") as f:
        record = pickle.load(f)
    return profiler, record


def _clean_traceback(tb_text: str) -> str:
    """Strip caret-pointer lines (e.g. ``    ^^^^``) and blank lines."""
    lines = []
    for line in tb_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if set(stripped) <= {"^"}:
            continue
        lines.append(line)
    return "\n".join(lines)


def load_traceback(cg, payload: dict) -> Optional[str]:
    """Return the saved traceback for a run (cleaned), or ``None`` if it succeeded.

    ``run_split_profile`` writes ``traceback.txt`` only when
    ``op.execute()`` raised; its absence means the run completed.
    """
    tb_path = run_dir(cg, payload) / "traceback.txt"
    return _clean_traceback(tb_path.read_text()) if tb_path.exists() else None


def run_split_profile(
    cg,
    payload: dict,
    *,
    overwrite: bool = False,
    dry_run: bool = True,
    verbose: bool = True,
) -> Tuple[HierarchicalProfiler, RunRecord]:
    """Drive an SV split with per-stage metrics captured.

    Returns ``(profiler, record)``. Uses the global profiler so inline
    ``get_profiler().profile()`` blocks inside the SV-split call path
    are captured automatically. ``record`` holds each stage's
    intermediate values for standalone replay.

    ``dry_run=True`` (default) wraps the op in ``dry_run_scope`` +
    ``edge_writeback_overlay`` so persistence is intercepted while the
    retry multicut still sees post-split topology in memory.
    ``dry_run=False`` lets every write land normally and skips the
    in-memory overlay.

    ``overwrite=True`` wipes any existing cached run for this payload
    before starting.

    Always writes a cache (profiler + record + metrics.txt) to
    ``run_dir(cg, payload)`` on completion — even when ``op.execute()``
    raises — and prints the cache path.
    """
    configure_logging(level=VERBOSE if verbose else NOTICE)

    target_dir = run_dir(cg, payload)
    if target_dir.exists():
        if overwrite:
            shutil.rmtree(target_dir)
        else:
            raise FileExistsError(
                f"cached run already exists at {target_dir}; "
                "pass overwrite=True to wipe and re-run, or "
                "load_run(cg, payload) to read it"
            )

    profiler = get_profiler()
    profiler.reset()
    profiler.enabled = True
    record = RunRecord()

    op = build_op(cg, payload)
    record.source_ids_pre = op.source_ids.copy()
    record.sink_ids_pre = op.sink_ids.copy()
    record.source_coords = op.source_coords
    record.sink_coords = op.sink_coords

    dry_ctx = dry_run_scope() if dry_run else nullcontext()
    with dry_ctx, count_io(cg) as counters:
        profiler.default_counters = counters

        # Capture-only wrappers for RunRecord replay — no profile()
        # blocks. The real per-step metrics come from inline profile()
        # blocks inside the called functions.
        orig_run_multicut = MulticutOperation._run_multicut
        orig_plan_sv_splits = edits.plan_sv_splits
        orig_split_supervoxels = edits.split_supervoxels

        mincut_call_count = [0]

        def wrap_run_multicut(self_op, operation_id):
            result, twice = orig_run_multicut(self_op, operation_id)
            mincut_call_count[0] += 1
            if mincut_call_count[0] == 1 and isinstance(result, SvSplitRequired):
                record.sv_remapping = result.sv_remapping
            elif isinstance(result, Cut):
                record.cut = result
            return result, twice

        def wrap_plan_sv_splits(*a, **k):
            result = orig_plan_sv_splits(*a, **k)
            record.plan_tasks, record.plan_chunk_ids = result
            return result

        def wrap_split_supervoxels(*a, **k):
            if "operation_id" in k:
                record.operation_id = k["operation_id"]
            if "timestamp" in k:
                record.timestamp = k["timestamp"]
            result = orig_split_supervoxels(*a, **k)
            record.sv_result = result
            return result

        MulticutOperation._run_multicut = wrap_run_multicut
        edits.plan_sv_splits = wrap_plan_sv_splits
        edits.split_supervoxels = wrap_split_supervoxels

        tb_text = None
        try:
            record.result = op.execute()
        except Exception:
            tb_text = traceback.format_exc()
        finally:
            MulticutOperation._run_multicut = orig_run_multicut
            edits.plan_sv_splits = orig_plan_sv_splits
            edits.split_supervoxels = orig_split_supervoxels
            profiler.default_counters = None

    try:
        target = _save_run(cg, payload, profiler, record)
        if tb_text is not None:
            (target / "traceback.txt").write_text(tb_text)
        artifact = target / ("traceback.txt" if tb_text else "metrics.txt")
        print(f"[split_profile] run cached at {artifact}")
    except Exception as save_err:
        print(f"[split_profile] cache save failed: {save_err}", file=sys.stderr)

    if tb_text:
        print("result:", _clean_traceback(tb_text).splitlines()[-1])
    else:
        print("result:", record.result)

    # Disable so the global profiler is a no-op for callers outside
    # this harness (production code paths included).
    profiler.enabled = False
    return profiler, record
