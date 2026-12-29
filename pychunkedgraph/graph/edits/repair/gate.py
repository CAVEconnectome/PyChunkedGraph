"""
The gate an edit runs after its parent step and its own checks, but in stitch mode: the
check of the tree along the edit's path, then the checks of the rows the edit writes. The
edit functions take it as their `check`; `operation.py` hands it to them, so the edit code
imports nothing here. What it judges that the parent step cannot change, `ahead` works out
beside that step. The gate mends nothing: a finding fails the edit.

`PCG_EDIT_GATE_ENABLED`, on unless set off, runs the gate and the repair together.
"""

import time
from contextlib import suppress

import numpy as np
from kvdbclient.overlap import Begun

from .... import switches
from ...cache import add_gate_time, beside, new_nodes
from ...edges.stale import Staleness

from ..edits import EditFacts
from .check import damaged, judge, partners_elsewhere, read_tree
from .check import walk_ahead, write_set
from .proof import Evidence
from .writes import check_writes

# Whether edits are gated and repaired: read once, as this module is imported.
GATED = switches.on("PCG_EDIT_GATE_ENABLED")


def ahead(
    cg,
    *,
    siblings: np.ndarray,
    rewritten: np.ndarray,
    evidence: Evidence,
    judged: Staleness,
    parent_ts,
) -> Begun | None:
    """Begin `_work_ahead` beside the edit open on `cg`, for `gate` to take; None, with
    nothing begun, with `GATED` off."""
    if not GATED:
        return None
    asked = (siblings, rewritten, evidence, judged, parent_ts)
    return beside(cg, lambda: _work_ahead(cg, *asked))


def _work_ahead(
    cg,
    siblings: np.ndarray,
    rewritten: np.ndarray,
    evidence: Evidence,
    judged: Staleness,
    parent_ts,
):
    """
    What the gate judges that nothing the build makes can change: the walk below
    `siblings`, the nodes the new ones will list, which it returns, with `judged` asked
    of the cx partners outside it; and beside that the edges `evidence` counts for
    `rewritten`, the level 2 nodes the build can write cx edges on.
    """
    counted = evidence.begin(rewritten)
    walk = walk_ahead(cg, siblings, parent_ts, _joining(evidence, judged))
    # Its findings are the whole tree's to give: asked here, `judged` has its answers.
    partners_elsewhere(cg, walk.tree(), judged)
    if counted is not None:
        # What it raises is raised again to whoever asks one of its nodes.
        with suppress(Exception):
            counted.result()
    return walk


def _joining(edit: EditFacts | Evidence, judged: Staleness) -> Staleness | None:
    """`judged`, by which the gate leaves out what an edit that only joins cannot have got
    wrong; None where `edit` cuts, as that can part any two nodes it keeps and which is
    told too late to read beside the build, and in a repair, which mends any damage."""
    return None if edit.repaired or edit.removed.size else judged


def gate(cg, facts: EditFacts, judged: Staleness) -> None:
    """The `check` of an edit's first run: `check_edit`, its seconds and those of what
    `ahead` began, added to the edit open on `cg` whether it passes or raises; nothing
    with `GATED` off. A repair's own run takes `check_edit` itself.
    """
    if not GATED:
        return
    before = 0.0 if facts.ahead is None else facts.ahead.seconds
    started = time.monotonic()
    try:
        check_edit(cg, facts, judged)
    finally:
        add_gate_time(cg, before + time.monotonic() - started)


def check_edit(cg, edit: EditFacts, judged: Staleness) -> None:
    """
    The check of the tree the edit `edit` states along its path, seeded with its new
    nodes, whose ancestors are new too, every cx cell it wrote kept whatever its node's
    class; then `check_writes` on the rows it writes. One `write_set` feeds the read,
    the rules and `check_writes`. Each raises every finding it meets, the first with
    the run's new IDs. What the edit does not state is read through the client's read
    cache; `judged` is the edit's own `Staleness`.
    """
    writes = write_set(cg, edit.before_run)
    walk = None
    if edit.ahead is not None:
        # What it raised is raised again by the read that meets it.
        with suppress(Exception):
            walk = edit.ahead.result()
    path = new_nodes(cg)
    how = dict(ahead=walk, judged=_joining(edit, judged))
    tree = read_tree(cg, edit.new_roots, path, edit.parent_ts, writes, **how)
    found = judge(cg, tree, edit, judged, writes)
    if found:
        raise damaged(tree, found, new_nodes(cg))
    check_writes(cg, edit, writes)
