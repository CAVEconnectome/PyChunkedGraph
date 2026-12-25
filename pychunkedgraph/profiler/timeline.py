"""One timeline per edit request: its spans from the request's arrival to its answer.

`init_app` is the only call the app makes. `PCG_PROFILER_ENABLED`, read once as
`main.TIMELINES`, is on unless set to `0` or `false`, and off installs nothing. On, it
wraps the functions `spans.SPANS` lists, opens a profiler scope around each edit request,
and queues the blocks of one slower than `SLOW_S` for the one thread that writes them,
gzipped, to the diagnostics store, so no answer waits on the bucket. An edit that only
waited at its root locks leaves none, refused them or made by another's process: a
timeline is there to find what is slow.

All of it is light by construction: a scope never traces allocations, starts one RSS
sampler thread per request and none per span, and outside an edit request a wrapped
call only reads one context variable. Thread tallies assume the process serves one
request at a time, as uWSGI's process workers do.

Outside the app, `stored` reads a day's timelines back from that store and `report`
prints their percentiles, one table per endpoint and status.
"""

import functools
import os
import queue
import threading
from collections import defaultdict
from collections.abc import Iterable
from contextlib import AbstractContextManager
from datetime import datetime, timezone
from typing import Callable, NamedTuple, Optional

from flask import current_app, g, request

from pychunkedgraph import __version__, get_logger

from . import main, spans, store
from .hierarchical import BlockMetrics, HierarchicalProfiler

logger = get_logger(__name__)

# The views whose requests are edits, by the last part of their endpoint's name.
EDIT_VIEWS = frozenset(
    {
        "handle_merge",
        "handle_merge_admin",
        "handle_split",
        "handle_undo",
        "handle_redo",
        "handle_rollback",
    }
)
ROOT_BLOCK = "request"
# The diagnostics store's kind for an edit's timeline.
KIND = "timing"
VERSION = 1
# The seconds an edit request must pass for its timeline to be written.
SLOW_S = 3.0
# What a tally's row starts with in a report: a root of its own, since a pool thread's
# calls sit under no block, and a name no block's path can equal.
TALLY_ROOT = "thread:"


class Block(NamedTuple):
    """One block of a timeline, as stored; RSS is 0 where the block read none."""

    path: str
    elapsed_s: float
    calls: int
    end_s: float
    rss_start_bytes: int
    rss_peak_bytes: int

    @classmethod
    def of(cls, block: BlockMetrics) -> "Block":
        return cls(
            block.path,
            round(block.elapsed_s, 6),
            block.call_count,
            round(block.wall_end_s, 6),
            block.rss_start_bytes,
            block.rss_peak_bytes,
        )

    def metrics(self, pid: int) -> BlockMetrics:
        """This block as the profiler's reports read one, recorded by process `pid`."""
        return BlockMetrics(
            path=self.path,
            elapsed_s=self.elapsed_s,
            call_count=self.calls,
            rss_start_bytes=self.rss_start_bytes,
            rss_peak_bytes=self.rss_peak_bytes,
            wall_end_s=self.end_s,
            pid=pid,
        )


def _one_part(name: str) -> str:
    """A span name as one part of a block's path, its dots written `_`."""
    return name.replace(".", "_")


def _rooted(paths: Iterable[str]) -> dict[str, str]:
    """Each block path, rewritten so that its parent's path is another block's.

    The reports reach a block only through its parent's path. A span name holding a dot
    reads as a parent no block has, so it is folded to one part under its real parent.
    """
    present = set(paths)
    rooted: dict[str, str] = {}
    for path in sorted(present, key=len):
        parent = path.rpartition(".")[0]
        while parent and parent not in present:
            parent = parent.rpartition(".")[0]
        name = _one_part(path[len(parent) + 1 :] if parent else path)
        rooted[path] = f"{rooted[parent]}.{name}" if parent else name
    return rooted


class Timeline(NamedTuple):
    """One edit request's record, as the diagnostics store holds it."""

    started: datetime
    graph_id: Optional[str]
    endpoint: str
    status: int
    operation_id: Optional[int]
    user_id: str
    # The process that served the request, and the version of the code it ran.
    pid: int
    pcg_version: str
    blocks: tuple[Block, ...]
    tallies: tuple[main.Tally, ...]
    # False when another scope overlapped this one, so a pool thread's calls may be
    # missing from `tallies`.
    tallies_complete: bool

    @property
    def name(self) -> str:
        """The record's place in the store: its day, then its operation id, or its
        time and process when the request set none."""
        day = self.started.strftime("%Y-%m-%d")
        if self.operation_id is not None:
            return f"{day}/{self.operation_id}.json"
        return f"{day}/{self.started.strftime('%H%M%S%f')}_{self.pid}.json"

    @property
    def total_s(self) -> float:
        """The request's seconds, from its arrival to its answer: its root block's."""
        return next((b.elapsed_s for b in self.blocks if b.path == ROOT_BLOCK), 0.0)

    @property
    def locked_out(self) -> bool:
        """Whether its edit got no further than its root locks, none of its work begun."""
        met = {block.path.rpartition(".")[2] for block in self.blocks}
        return "lock" in met and "apply" not in met

    def payload(self) -> dict[str, object]:
        """The record as JSON-ready values."""
        return {
            "version": VERSION,
            "started": self.started.isoformat(),
            "graph_id": self.graph_id,
            "endpoint": self.endpoint,
            "status": self.status,
            "operation_id": self.operation_id,
            "user_id": self.user_id,
            "total_s": self.total_s,
            "pid": self.pid,
            "pcg_version": self.pcg_version,
            "blocks": [block._asdict() for block in self.blocks],
            "tallies": [
                {"name": t.name, "calls": t.calls, "elapsed_s": round(t.elapsed_s, 6)}
                for t in self.tallies
            ],
            "tallies_complete": self.tallies_complete,
        }

    @classmethod
    def of(
        cls,
        *,
        version: int,
        started: str,
        blocks: Iterable[dict[str, object]],
        tallies: Iterable[dict[str, object]],
        **rest: object,
    ) -> "Timeline":
        """The record a stored payload holds, `payload`'s inverse, its keys as arguments.

        A key `payload` derives from the fields, as it does `total_s`, is left out.
        """
        if version != VERSION:
            raise ValueError(f"timeline version {version}, not {VERSION}")
        fields = {key: value for key, value in rest.items() if key in cls._fields}
        return cls(
            started=datetime.fromisoformat(started),
            blocks=tuple(Block(**block) for block in blocks),
            tallies=tuple(main.Tally(**tally) for tally in tallies),
            **fields,
        )

    def metrics(self) -> list[BlockMetrics]:
        """The record as the profiler's reports read it: each block, under a path whose
        parent is a block too, then each tally as a root of its own under `TALLY_ROOT`.
        """
        paths = _rooted(block.path for block in self.blocks)
        blocks = (
            block._replace(path=paths[block.path]).metrics(self.pid)
            for block in self.blocks
        )
        tallied = (
            BlockMetrics(
                f"{TALLY_ROOT}{_one_part(t.name)}", t.elapsed_s, t.calls, pid=self.pid
            )
            for t in self.tallies
        )
        return [*blocks, *tallied]


class _Open(NamedTuple):
    """An edit request in flight: its profiler, its scope and its entered root block."""

    profiler: main.ScopeProfiler
    scope: main.Scope
    root: AbstractContextManager
    started: datetime


def _begin() -> None:
    """Open a scope when the request is an edit; any other request is left alone, as is
    an `OPTIONS` one, which Flask answers itself without running the edit's view."""
    if request.method == "OPTIONS":
        return
    if (request.endpoint or "").rpartition(".")[2] not in EDIT_VIEWS:
        return
    profiler = main.ScopeProfiler()
    # The root block is entered before the scope opens: a failure here leaves none open.
    root = profiler.profile(ROOT_BLOCK, with_rss=True)
    root.__enter__()
    scope = main.open_scope(profiler)
    g.pcg_timeline = _Open(profiler, scope, root, datetime.now(timezone.utc))


def _close(status: int) -> Optional[Timeline]:
    """End the request's scope, if it has one open, and return its timeline."""
    opened: Optional[_Open] = g.pop("pcg_timeline", None)
    if opened is None:
        return None
    try:
        opened.root.__exit__(None, None, None)
    finally:
        exclusive = main.close_scope(opened.scope)
    operation_id = opened.profiler.operation_id
    if operation_id is None:
        # Set by the merge and split handlers alone, and only once their edit is done.
        operation_id = getattr(current_app, "operation_id", None)
    return Timeline(
        started=opened.started,
        graph_id=getattr(current_app, "table_id", None),
        endpoint=request.endpoint or "",
        status=status,
        operation_id=None if operation_id is None else int(operation_id),
        user_id=str(getattr(current_app, "user_id", "")),
        pid=os.getpid(),
        pcg_version=__version__,
        blocks=tuple(Block.of(block) for block in opened.profiler.blocks),
        tallies=opened.profiler.tallies,
        tallies_complete=exclusive,
    )


def _dump(timeline: Timeline, graph_of: Callable) -> None:
    """Write a timeline, gzipped, beside its graph's meshes; with no such graph open in
    this process there is no store to write to."""
    cg = graph_of(timeline.graph_id)
    if cg is None:
        logger.warning(f"timeline dropped: no graph open for {timeline.graph_id}")
        return
    store.put_json(cg, KIND, timeline.name, timeline.payload(), compress=True)


def _safely(hook: Callable) -> Callable:
    """`hook`, unable to fail its request: a raise inside it is logged and swallowed,
    and its first argument, a response when it has one, is returned."""

    @functools.wraps(hook)
    def safe(*args):
        try:
            return hook(*args)
        except Exception as err:  # pylint: disable=broad-exception-caught
            logger.warning(f"timeline hook {hook.__name__} failed: {err}")
            return args[0] if args else None

    return safe


# Timelines waiting for the store. A request only queues its timeline; the one thread
# a process keeps for it does the write, so no answer waits on the bucket.
_pending: queue.Queue = queue.Queue()
_writer: Optional[threading.Thread] = None
_writer_lock = threading.Lock()


def _write_pending() -> None:
    """Write queued timelines for as long as the process lives."""
    while True:
        timeline, graph_of = _pending.get()
        try:
            _safely(_dump)(timeline, graph_of)
        finally:
            _pending.task_done()


def _queue(timeline: Timeline, graph_of: Callable) -> None:
    """Hand a timeline to the writer thread, starting it when this process has none: a
    forked worker inherits no thread."""
    global _writer
    with _writer_lock:
        if _writer is None or not _writer.is_alive():
            _writer = threading.Thread(
                target=_write_pending, name="pcg-timeline-writer", daemon=True
            )
            _writer.start()
    _pending.put((timeline, graph_of))


def _finish(status: int, graph_of: Callable) -> None:
    """End the request's scope, if it has one open, and queue its timeline when the
    request took longer than `SLOW_S` and its edit got its locks."""
    timeline = _close(status)
    if timeline is not None and timeline.total_s > SLOW_S and not timeline.locked_out:
        _queue(timeline, graph_of)


def init_app(app, graph_of: Callable) -> bool:
    """Time every edit request `app` serves, unless the profiler's switch is off.

    `graph_of` returns the graph this process holds open for a table id, or None.
    Returns whether the hooks were installed.
    """
    if not main.TIMELINES:
        return False

    def end(response):
        """Close an edit's scope and queue its timeline when it was slow."""
        _finish(response.status_code, graph_of)
        return response

    def teardown(_error):
        """Close a scope `end` never reached, which an unhandled raise leaves open."""
        _finish(500, graph_of)

    try:
        spans.install()
    except Exception as err:  # pylint: disable=broad-exception-caught
        spans.uninstall()
        logger.error(f"edit timelines stay off: the span table did not install: {err}")
        return False
    app.before_request(_safely(_begin))
    app.after_request(_safely(end))
    app.teardown_request(_safely(teardown))
    return True


def stored(cg, day: str) -> list[Timeline]:
    """The timelines `cg`'s store holds for `day`, a UTC date written `YYYY-MM-DD`.

    A record this code cannot read, of another version or malformed, is left out, and
    one warning counts those and identifies the first.
    """
    rows = store.get_jsons(cg, KIND, f"{day}/")
    read: list[Timeline] = []
    unread: list[str] = []
    for name, row in rows.items():
        try:
            read.append(Timeline.of(**row))
        except (TypeError, ValueError) as err:
            unread.append(f"{name}: {err}")
    if unread:
        left_out = f"{len(unread)} of {len(rows)} timelines of {day} left out"
        logger.warning(f"{left_out}, the first {unread[0]}")
    return read


def report(timelines: Iterable[Timeline]) -> None:
    """Print one percentile table per endpoint and status over `timelines`, so a failed
    edit never enters a successful one's percentiles."""
    groups: dict[tuple[str, int], list[Timeline]] = defaultdict(list)
    for timeline in timelines:
        groups[timeline.endpoint, timeline.status].append(timeline)
    for (endpoint, status), group in sorted(groups.items()):
        versions = ", ".join(sorted({timeline.pcg_version for timeline in group}))
        partial = sum(not timeline.tallies_complete for timeline in group)
        head = f"{endpoint} {status}: n={len(group)}, pcg {versions}"
        print(f"\n{head}, thread calls missed in {partial}")
        HierarchicalProfiler.percentile_report(
            [block for timeline in group for block in timeline.metrics()]
        )
