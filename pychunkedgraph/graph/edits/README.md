# Edits

[What lives here](#what-lives-here) · [How does an edit run](#how-does-an-edit-run) · [What does an edit do that meets a busy object](#what-does-an-edit-do-that-meets-a-busy-object) · [What becomes of an edit whose process dies in its write](#what-becomes-of-an-edit-whose-process-dies-in-its-write) · [What keeps the graph valid](#what-keeps-the-graph-valid) · [What always holds](#what-always-holds) · [Which module may import which](#which-module-may-import-which) · [What lives elsewhere](#what-lives-elsewhere) · [Where are the tests](#where-are-the-tests)

### What lives here
| module | holds |
|---|---|
| `edits.py` | a merge's and a split's level 2 step, `add_edges` and `remove_edges`; the parents' rebuild, `CreateParentNodes`, and its record of the edit, `EditFacts`; the partner update and the lineage rows |
| `ids.py` | an operation's new node IDs, `IdMaker`: the placeholders its edits build on, and the real IDs a writing edit makes of them at its end |
| `cutting.py` | the edges a cut between points chooses from, `local_graph`, and the multicut that finds those a split removes, `run_multicut` |
| `sv_split/` | the supervoxel split a multicut may need first; its own [README](sv_split/README.md) |
| `repair/` | the gate that judges every edit before it writes, the repair of a damaged tree an edit meets, and the damage they report: `records.py`, `exceptions.py` and `proof.py`; its own [README](repair/README.md) and [CLAUDE.md](repair/CLAUDE.md) |
| `utils.py` | helpers the edit's steps share: `flip_ids`, `_init_old_hierarchy`, `_analyze_affected_edges`, `_get_descendants_batch`, `_changed_sources` |
| `locks.py` | the locks an edit takes: `RootLock` and `IndefiniteRootLock` on its roots, `L2ChunkLock` and `IndefiniteL2ChunkLock` on a supervoxel split's chunks, `DownsampleBlockLock` on a downsample block |
| `unfinished.py` | edits whose write has not ended: whether a tree is whole, `are_whole`, which dead edits hold an object, `dead_holders`, and the claim that lets one process finish one |
| `dry_run.py` | the switch under which an edit runs and writes nothing, `is_dry_run` and `dry_run_scope` |
| `err_dump.py` | a failed edit's dump: `build_err_payload`, `dump_err_artifact`, `read_err_artifact` and the log's `payload_summary` |

### How does an edit run
1. [`operation.py`](../operation.py) takes the request, a merge, a split, an undo or a redo, each through `GraphEditOperation.execute`.
2. It locks the roots, then runs the edit once, strict: damage that run meets fails it.
3. A split between points reads its box, `cutting.local_graph`, and asks `cutting.run_multicut` for the edges to remove, and `sv_split` first when a supervoxel must be split.
4. The level 2 step makes the new level 2 nodes; `CreateParentNodes.run` rebuilds every parent above them and updates their cx partners.
5. The gate, `repair.gate.gate`, judges what the run would write, unless `PCG_EDIT_GATE_ENABLED` is off; any finding fails the run.
6. An edit whose run met damage, when it can run again, is retried in rounds that repair it; the first one the gate passes is written.
7. `operation.py` writes the rows under an indefinite root lock: first every row but the roots' own, then those with the last log row, which ends the edit. No edit locks a new root before that.

### What does an edit do that meets a busy object
- An object is busy while another edit holds its root locked, or has not ended writing it.
- [`waiting_edits/`](../waiting_edits/README.md) has the edit wait for its turn, and makes merges that wait for objects that link up as one edit, a combined operation. No code here knows of either, and an edit that meets nobody runs nothing of them.
- With `PCG_WAITING_EDITS_ENABLED` off no edit waits so: its lock asks seven times, half a second apart, and it is refused.

### What becomes of an edit whose process dies in its write
- Its objects stay locked for good under its operation ID, with some of its rows in, in any order when an earlier version made it.
- A lookup of a supervoxel's root gives that of the last whole tree over it, `ChunkedGraph.get_whole_roots`: the object as it was before that edit.
- The next edit on one of the objects finishes the dead one, then goes on, `GraphEditOperation.execute_past_dead`:
  1. The lock must be older than `unfinished.DEAD_AFTER`, the longest the server lets a request run, or its process may live.
  2. `unfinished.claim` locks the dead edit's log row for good, so one process tries it at a time.
  3. `GraphEditOperation.finish` runs it again as of just before it, through the gate and the repair, writes at the present time, and sends its message before the log row that opens its objects.
- A combined operation is finished as one edit, with every merge its log row lists.
- When that try fails or dies too, an edit on the objects is refused with `unfinished.told`, and the first one `DEAD_AFTER` later tries again. What failed is in the server's log alone.

| never finished by the next edit | why |
|---|---|
| an edit that ever began to split supervoxels | [what that wrote to the segmentation](sv_split/README.md#7-worker-crash-mid-write) would have to be taken back first, which nothing does |
| any, with `PCG_EDIT_GATE_ENABLED` off | nothing would judge what is written |
| any, by an edit of a script | it has no `publish_finished`, so nobody would mesh what it made |

### What keeps the graph valid
- Three parts, each in this package:
  1. An edit makes no corrupt tree: the level 2 steps and the rebuild write only what supervoxel edges back.
  2. The gate stops a damaged tree from spreading: no edit writes over an inconsistency it sees.
  3. The repair mends a damaged tree the edit meets, so editing on or near it can go on; [its README](repair/README.md) says what it mends and what it leaves.
- Nothing scans for damage: an edit that meets it is the detector.

### What always holds
| what always holds | why | kept by |
|---|---|---|
| an edit parts no pair it was not asked to cut, and joins none it was not asked to join | people say what belongs together, and the tree only follows | the level 2 steps, `add_edges` and `remove_edges` |
| an edit writes its new nodes, the parent of each child they take and the edges of the nodes they touch; nothing else of a tree changes | an edit costs what it changes, not what its object holds, and the old tree stays to be read | `CreateParentNodes` in `edits.py` |
| an edit judges what it builds before it writes any of it | what is written cannot be taken back | the gate, [`repair/`](repair/README.md) |
| an edit that meets a contradiction mends it or fails, and never goes on with a warning | nobody reads a warning, and a wrong tree spreads with every edit built on it | the gate and the repair |
| two edits never write one object: the lock that runs out by itself is taken again, for good, just before the write | a process can stand still for longer than its lock lasts | `RootLock` and `IndefiniteRootLock` in `locks.py` |
| the rows that show an edit are written last: its roots', with the log row that ends it | a process that dies before them leaves every object as it was | `GraphEditOperation._write` in `operation.py` |
| what one edit writes the next one reads | two edits that are each right alone can still go wrong in a row | tests that make edits one on another, [some of them at random](../../tests/graph/edits/README.md) |
| merges and splits decide how edits work; an undo or a redo runs as one of them | an undo or a redo is rare, and what it needs is built in it alone | `operation.py` |

### Which module may import which
- Outside `repair/`, a module here imports from it only `records.py`, `exceptions.py` and `proof.py`, which import nothing else of repair but `history.py`.
  - In the rest of the graph package only `operation.py` imports repair, handing `gate` to `add_edges` and `remove_edges` as their required `check`, and `check_edit` to the repair's own run.
- Nothing here, nor `operation.py`, imports `waiting_edits/`.
- `edges/` imports nothing from this package: stale resolution calls back the `unresolved` function its caller passes, and `proof.unresolved_damage` builds the edit's.
- A module here imports within `pychunkedgraph` by relative path: its neighbours as `.utils`, the rest of the graph as `..cache`.
- `tests/graph/test_imports.py` holds these rules.

### What lives elsewhere
| what | where | why |
|---|---|---|
| the operations, their write and the finishing of a dead one | `pychunkedgraph/graph/operation.py` | every caller's entry point |
| the wait of an edit that meets a busy object, and merges made as one edit, their log rows, undo and history | `pychunkedgraph/graph/waiting_edits/` | it can be switched off, and no edit depends on it |
| the resolution of stale cx edges | `pychunkedgraph/graph/edges/stale.py` | it is about edges |
| the layer test `active_pairs` that resolution runs on | `pychunkedgraph/graph/edges/utils.py` | it is about edges |
| the open edit's cells | `pychunkedgraph/graph/cache.py` | reads consult it too |
| the coarser mips a supervoxel split leaves to a worker | `pychunkedgraph/graph/ocdbt/downsample.py` | it writes the segmentation's pyramid |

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
