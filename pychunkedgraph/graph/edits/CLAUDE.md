# Edits package: the details

[How to use this file](#how-to-use-this-file) · [What lives here](#what-lives-here) · [Where does each part live](#where-does-each-part-live) · [What lives elsewhere](#what-lives-elsewhere) · [How does an edit run](#how-does-an-edit-run) · [How is a dead edit finished](#how-is-a-dead-edit-finished) · [What keeps each rule](#what-keeps-each-rule) · [What must a change here keep](#what-must-a-change-here-keep) · [Which module may import which](#which-module-may-import-which) · [Where are the tests](#where-are-the-tests)

### How to use this file
- `README.md` beside it tells people how edits work, in no code's terms, and `CUTTING.md` how a split finds its cut; this file holds what a change here needs. A change to how edits work is made in both.
- `repair/CLAUDE.md` and `sv_split/CLAUDE.md` hold their own parts' details; this file does not repeat them.

### What lives here
| module | holds |
|---|---|
| `edits.py` | a merge's and a split's level 2 step, `add_edges` and `remove_edges`; the parents' rebuild, `CreateParentNodes`, and its record of the edit, `EditFacts`; the partner update and the lineage rows |
| `ids.py` | an operation's new node IDs, `IdMaker`: the placeholders its edits build on, and the real IDs a writing edit makes of them at its end |
| `cutting.py` | the edges a cut between points chooses from, `local_graph`, and the multicut that finds those a split removes, `run_multicut` |
| `sv_split/` | the supervoxel split a multicut may need first |
| `repair/` | the gate that judges every edit before it writes, the repair of a damaged tree an edit meets, and the damage they report: `records.py`, `exceptions.py` and `proof.py` |
| `utils.py` | helpers the edit's steps share: `flip_ids`, `_init_old_hierarchy`, `_analyze_affected_edges`, `_get_descendants_batch`, `_changed_sources` |
| `locks.py` | the locks an edit takes: `RootLock` and `IndefiniteRootLock` on its roots, `L2ChunkLock` and `IndefiniteL2ChunkLock` on a supervoxel split's chunks, `DownsampleBlockLock` on a downsample block |
| `unfinished.py` | edits whose write has not ended: whether a tree is whole, `are_whole`, which dead edits hold an object, `dead_holders`, and the claim that lets one process finish one |
| `dry_run.py` | the switch under which an edit runs and writes nothing, `is_dry_run` and `dry_run_scope` |
| `err_dump.py` | a failed edit's dump: `build_err_payload`, `dump_err_artifact`, `read_err_artifact` and the log's `payload_summary` |

### Where does each part live
| part | where |
|---|---|
| `add_edges`, `remove_edges`, `merge_preprocess`, `inactive_between`, `check_fake_edges`, `CreateParentNodes`, `_checked` | `edits.py` |
| `local_graph`, `run_multicut`, `Cut`, `SvSplitRequired`, `LocalMincutGraph` | `cutting.py` |
| the supervoxel split's plan and writes | `sv_split/edits.py`, `sv_split/edges.py` |
| the gate's entry `gate`, its switch `GATED`, the checks, the root flag and the log texts | `repair/gate.py`, `repair/check.py`, `repair/writes.py`, `repair/state.py` |
| `Damage`, `Finding`, `Repair` | `repair/records.py` |
| `DamagedHierarchy` | `repair/exceptions.py` |
| `unbacked`, `_unjoined`, `_apart`, `unresolved_damage` | `repair/proof.py` |
| `execute`, `_rerun` and the write | `../operation.py` |

### What lives elsewhere
| what | where | why |
|---|---|---|
| the operations, their write and the finishing of a dead one | `../operation.py` | every caller's entry point |
| the wait of an edit that meets a busy object, and merges made as one edit, their log rows, undo and history | `../waiting_edits/` | it can be switched off, and no edit depends on it |
| the resolution of stale cx edges | `../edges/stale.py` | it is about edges |
| the layer test `active_pairs` that resolution runs on | `../edges/utils.py` | it is about edges |
| the open edit's cells | `../cache.py` | reads consult it too |
| the coarser mips a supervoxel split leaves to a worker | `../ocdbt/downsample.py` | it writes the segmentation's pyramid |

### How does an edit run
1. `../operation.py` takes the request, a merge, a split, an undo or a redo, each through `GraphEditOperation.execute`.
2. It looks up the roots of its supervoxels, locks them, then runs the edit once, strict: damage that run meets fails it.
   - A merge whose supervoxels lie under one root, whole, is refused before the lock, `MergeOperation._refuse_ahead`; one that waited, or whose object is being written, under it.
   - What the request read before is dropped once the lock finds the trees whole, `RootLock._await_whole`: the edit before could have had half its rows in then.
   - The nodes over the edit's supervoxels, which its run climbs first, are read again by one read beside the lock, `GraphEditOperation._read_ahead`; where supervoxels can be split all is dropped again after the lock, and nothing is begun.
3. A split between points reads its box, `cutting.local_graph`, begun while the lock is taken, `MulticutOperation._read_ahead`, and asks `cutting.run_multicut` for the edges to remove, and `sv_split` first when a supervoxel must be split.
4. The level 2 step makes the new level 2 nodes; `CreateParentNodes.run` rebuilds every parent above them and updates their cx partners.
5. The gate, `repair.gate.gate`, judges what the run would write, unless `PCG_EDIT_GATE_ENABLED` is off; any finding fails the run.
6. An edit whose run met damage, when it can run again, is retried in rounds that repair it; the first one the gate passes is written.
7. `operation.py` writes the rows under an indefinite root lock: first every row but the roots' own, then those with the last log row, which ends the edit. No edit locks a new root before that.

- An object is busy while another edit holds its root locked, or has not ended writing it. `../waiting_edits/` has the edit wait for its turn; no code here knows of it, and an edit that meets nobody runs nothing of it.
- With `PCG_WAITING_EDITS_ENABLED` off a lock asks seven times, half a second apart, and the edit is refused.

### How is a dead edit finished
- An edit whose process died in its write left its objects locked for good under its operation ID, with some of its rows in, in any order when an earlier version made it.
- A lookup of a supervoxel's root gives that of the last whole tree over it, `ChunkedGraph.get_whole_roots`.
- An edit of an object that touches one of them goes on. It asks of supervoxel edges between the two whether they are active, `active_pairs`, and a supervoxel split asks whose object each partner is in; where the climb from the other end meets a parent with no row, it is made as of just before the dead edit, `ChunkedGraph.get_roots_beside_writes`, as beside an edit that still writes. The lock for good and the log row prove whose that parent is; any other parent with no row fails the edit.
  - Read as of a time gone by, as finishing an edit or undoing one does, an edit that was open then counts as open though it has ended since: its root got its successors later than that time, `unfinished.are_open`.
- The next edit on one of the objects finishes the dead one, then goes on, `GraphEditOperation.execute_past_dead`:
  1. The lock must be older than `unfinished.DEAD_AFTER`, the longest the server lets a request run, or its process may live.
  2. `unfinished.claim` locks the dead edit's log row for good, so one process tries it at a time.
  3. `GraphEditOperation.finish` runs it again as of just before it, through the gate and the repair, writes at the present time, and sends its message before the log row that opens its objects.
- A combined operation is finished as one edit, with every merge its log row lists.
- When that try fails or dies too, an edit on the objects is refused with `unfinished.told`, and the first one `DEAD_AFTER` later tries again. What failed is in the server's log alone.

| never finished by the next edit | why |
|---|---|
| an edit that ever began to split supervoxels | [what that wrote to the segmentation](sv_split/CLAUDE.md#7-worker-crash-mid-write) would have to be taken back first, which nothing does |
| any, with `PCG_EDIT_GATE_ENABLED` off | nothing would judge what is written |
| any, by an edit of a script | it has no `publish_finished`, so nobody would mesh what it made |

### What keeps each rule
| the README's rule | kept by |
|---|---|
| parts nothing it was not asked to cut, joins nothing it was not asked to join | the level 2 steps, `add_edges` and `remove_edges` |
| writes what it changes and nothing else: its new nodes, the parent of each child they take and the edges of the nodes they touch | `CreateParentNodes` in `edits.py` |
| is checked before any of it is written | the gate, `repair/` |
| mends a contradiction or fails | the gate and the repair |
| goes by its objects as they are once whole and held, never by what was read while another edit wrote them | `RootLock._await_whole` in `locks.py`, and `Taken` in `../waiting_edits/locked.py` for merges made as one |
| two edits never write one object: the lock that runs out by itself is taken again, for good, just before the write | `RootLock` and `IndefiniteRootLock` in `locks.py` |
| what shows it is written last: its roots' rows, with the log row that ends it | `GraphEditOperation._write` in `../operation.py` |
| what one edit writes, the next one can build on | tests that make edits one on another, some of them at random, `tests/graph/edits/` |
| an undo or a redo runs as a merge or a split | `../operation.py` |

### What must a change here keep
- Merges and splits drive the design: what an undo or a redo needs is built in it alone, and never changes how they work.
- Each definition lives with the concept it models: damage and repair records in `repair/`, the edit's own record in `edits.py`, shared functions in `utils.py`, never a class.
- Imports within `pychunkedgraph` are relative: `.utils` is `edits/utils.py`, `..utils` the graph's own utils; `__init__.py` imports nothing.
- A move and a body change never ride in one change.

### Which module may import which
- Outside `repair/`, a module here imports from it only `records.py`, `exceptions.py` and `proof.py`, which import nothing else of repair but `history.py`.
  - In the rest of the graph package only `operation.py` imports repair, handing `gate` to `add_edges` and `remove_edges` as their required `check`, and `check_edit` to the repair's own run.
- Nothing here, nor `operation.py`, imports `waiting_edits/`.
- `edges/` imports nothing from this package: stale resolution calls back the `unresolved` function its caller passes, and `proof.unresolved_damage` builds the edit's.
- `tests/graph/test_imports.py` holds these rules.

### Where are the tests
| module | tests, under `pychunkedgraph/tests` |
|---|---|
| `edits.py` | `graph/edits/`, `graph/test_stale_edges.py` |
| `ids.py` | `graph/edits/test_ids.py` |
| `cutting.py` | `graph/test_cutting.py`, `graph/edits/test_multicut.py` |
| `sv_split/` | `graph/edits/test_edits_sv.py`, `graph/test_edges_sv.py`, `graph/test_coords_sv.py` |
| `repair/` | `graph/test_check.py`, `graph/test_judging.py`, `graph/test_still_edges.py`, `graph/test_rebuild.py`, `graph/test_rejoin.py`, `graph/test_repair.py`, `graph/test_writes.py`, `graph/test_lone_edges.py`, `graph/test_left_out.py`, `graph/edits/test_random_repairs.py` |
| `locks.py` | `graph/test_locks.py`, `graph/test_root_lock.py` |
| an edit whose process dies in its write | `graph/edits/test_dead_edits.py` |
| `err_dump.py` | `graph/edits/test_operation.py` |
| the import rules | `graph/test_imports.py` |

- From the repo root, `python -m pytest -q` and a file of the table; the tests start the Bigtable emulator themselves. `pychunkedgraph/tests/README.md` says how the whole suite is run.
