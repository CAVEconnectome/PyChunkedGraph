# Edits that wait: the details

[How to use this file](#how-to-use-this-file) · [What keeps each rule](#what-keeps-each-rule) · [Where does each part live](#where-does-each-part-live) · [How does an edit that waits run](#how-does-an-edit-that-waits-run) · [What does a merge's log row tell](#what-does-a-merges-log-row-tell) · [What must a change here keep](#what-must-a-change-here-keep) · [What is never assumed](#what-is-never-assumed) · [How are the tests run](#how-are-the-tests-run)

### How to use this file
- `README.md` beside it is for people: what a person sees, and how merges that overlap are handled. A change to either is made in both, in the same change.
- This file holds the order things happen in and what rests on it. Read it whole before changing `waiting.py` or `locked.py`.
- `../edits/README.md` and `../edits/CLAUDE.md` hold how one edit runs, is judged, written and finished; this file does not repeat them.

### What keeps each rule
| the README's rule | kept by |
|---|---|
| a merge is made once at most, whichever servers see it wait and whichever die | the claim on its log row, which only one can take, `locked.py` |
| whoever makes a merge holds both its objects, from before it decides to until the merge is written | `waiting.py` |
| nobody is told that their merge failed while another edit makes it | `waiting.py` |
| servers share storage and nothing else | each look reads the log and the objects again |
| nothing is read from the order of operation IDs, or from the clock of a server | the claims and the locks, which storage itself checks |
| an edit that meets nobody asks storage for nothing more than it would without this | `execute` in `waiting.py` |
| the code of edits knows nothing of waiting | `pychunkedgraph/tests/graph/test_imports.py` |

### Where does each part live
| part | where |
|---|---|
| the entry, `execute`; the switch `WAITS`; the times `LOOK_S` and `WAIT_S` | `waiting.py` |
| one edit that waits, `_Waiting`: a look `_look`, its own run `_go_alone`, the lead of a set `_lead`, whom it takes `_take_along`, the end of its wait `_withdraw` | `waiting.py` |
| which merges link up, `_linked`; which edits go with others, `_goes_with_others` | `waiting.py` |
| what a root's or a log row's cells tell, `Row` and `rows_of` | `locked.py` |
| the merges that wait, by the locks on their log rows, `Waiters` | `locked.py` |
| the lock a combined operation runs under, `Taken` | `locked.py` |
| the combined operation, `CombinedMergeOperation`, and one merge of it read from the log for its undo, `MergeOfCombined` | `combined.py` |
| the edges each merge makes active, `activated_in_order` | `activated.py` |
| the log merge by merge, `individual`, `with_roots`, `by_merge` | `log.py` |
| the write that locks for good only what is still held, `IndefiniteRootLock` | `../edits/locks.py` |
| the finishing of an operation whose process died, `finish`, and the table that maps a log row to its kind, `by_column` | `../operation.py` |
| the filter `Waiters.found` asks for, a range of rows by column and time | `kvdbclient` |

### How does an edit that waits run
1. `execute` lets the edit ask for its locks once. Whatever it raises before its log row is written, a refused lock or half a tree read, starts a `_Waiting`; anything later is the edit's own answer.
2. A merge that can go with others takes the operation ID its refused try asked for its locks by, writes its log row, then locks that row by that ID. In that order: a merge found by its lock has a row to read.
3. A look reads the merge's own row and those of its roots in one read, `_seen`. A replaced root sends it up from its supervoxels again, `_climb`, twice at most a look.
   - It goes by the roots of trees that are whole. While another edit writes one, or after one died writing it, that is the root that edit holds: the new one's ID can be read before its row is there, and such a root has nothing on it that says who writes it.
4. When every root is free, `Waiters.found` gives the merges that wait. With none it goes alone; else it leads, under another operation ID:
   1. `Taken.hold_free` locks its own roots, then reads them, and gives up the lead when it did not get them all; its next lead goes by the same ID.
   2. `_take_along` climbs from every supervoxel of those merges at once, keeps those that link up, `_linked`, locks their other roots, and drops each merge a root of which it did not get.
   3. It claims the log row of its own merge and of each left, `Waiters.claim`; it keeps those it got and that still link up, and lets go of every other claim and root.
   4. `CombinedMergeOperation.execute` runs as any edit, under the locks held; `Taken.renewed` keeps them from running out, and what was read before it entered them is dropped, as under any edit's lock.
   5. The leader sends the one message and returns its own ID with no level 2 node, so its handler sends none.
5. Each merge taken along sees the claim at its next look. Once its row names the combined operation and that has ended, the root logged there is its answer.
6. An edit that goes alone locks its roots, checks that none is replaced, then claims its own log row, `_own_lock`: who holds the objects decides.
   - What it raises before it holds them is its answer only when they are still free and none is replaced, `_still_free`. Else another took them as it looked them up, and it looks again.
7. At the end of its time `_withdraw` claims the row and marks it failed. Where another has the claim, that one's fate decides, `_is_left_by`.

### What does a merge's log row tell
| on the row | says |
|---|---|
| `Lock`, not run out | its process lives and waits |
| `IndefiniteLock`, a claim | which operation decides of the merge: a combined one, or its own |
| `CombinedOperationID` | the combined operation it is made in; written with the trees' rows, before that one's last row |
| `Status` | what became of the merge alone: `CREATED` while it waits, `SUCCESS` once made, `EXCEPTION` when given up or failed |
| `OperationTimeStamp` | the time of the edit that made it; none before that |

- The claim of whoever made the merge or gave it up is never removed: with it, a server whose clock is behind cannot take the merge along again.
- The claim of a combined operation that let go of the merge is removed, by it or by the merge's own process.

### What must a change here keep
- Whoever makes a merge holds both its objects, from before it decides to until the merge is written.
- One operation at a time decides of a merge that waits, by the claim. So it is made at most once, and nobody is told that theirs failed while it is made.
- An operation writes only while it was the last to lock each object, checked in the call that locks for good. A process that stood still past its lock's time writes nothing.
- A root is read after it is locked: the lock on a replaced root is not refused by every storage.
- `_is_left_by` reads the objects first and the merge's own row last: whoever let go of the objects had named itself by then, or never will.
- An operation ID that claimed a merge leads no second time: `_is_left_by` tells by it alone whether that claim's maker can still write.
- The counter of operation IDs is asked for one only when no unused one is at hand, `_unused_id`: a first try's stays unused only when it was refused its locks.
- An error before an edit's log row is told to its person only once `_withdraw` made sure that nobody makes the merge.
- An edit that meets nobody runs nothing of this package but `execute`, and reads and writes nothing more than without it.
- No module of `../edits/` nor `../operation.py` imports this package, and `combined.py`, `activated.py` and `log.py` import neither `waiting.py` nor `locked.py`; `test_imports.py` holds both.
- With `PCG_WAITING_EDITS_ENABLED` off no edit waits, and what combined operations stored is still read, undone and finished.
- An undo and a redo wait as a split does. What an undo of a merge made with others needs is in `combined.py`, and changes nothing for merges and splits.

### What is never assumed
- An order of operation IDs: the leader's merge counts first, then the others as the log gives them, and any scheme of IDs works that keeps them below every node's, which `Waiters.checked` checks.
- The clock of a server: it only decides how early a run-out lock is noticed. The claim and the lock for good decide who writes.
- How many servers run, how many merges wait, how long an edit takes, or that merges come in bulks.
- That a merge was not made because its request got no answer.

### How are the tests run
- `python -m pytest -q pychunkedgraph/tests/graph/waiting_edits`: `test_waiting.py` drives each order of two servers' steps, a look at a time; `test_combined.py` holds the trees, the log, the history and the undo.
- `row` in `conftest.py` there is six objects in a row, each touching the next; `row.waiting("ab")` is a merge that waits and has not looked yet, and `look(one)` one look of it.
- `PCG_TEST_BACKENDS=bigtable,hbase` runs each on both storages: the order of a lock and a read differs between them.
