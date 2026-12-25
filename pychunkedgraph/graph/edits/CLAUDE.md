# Edits package: the details

[How to use this file](#how-to-use-this-file) · [Where does each part live](#where-does-each-part-live) · [What must a change here keep](#what-must-a-change-here-keep) · [How are the tests run](#how-are-the-tests-run)

### How to use this file
- `README.md` beside it is for people and stays high level; this file holds what a change here needs.
- `repair/CLAUDE.md` and `sv_split/README.md` hold their own parts' details; this file does not repeat them.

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
| `EditFacts` | `edits.py` |
| `IdMaker`, an operation's placeholders and the real IDs made of them | `ids.py` |
| the steps' shared helpers | `utils.py` |
| the root, chunk and block locks | `locks.py` |
| `is_dry_run`, `dry_run_scope` | `dry_run.py` |
| a failed edit's dump and its reader | `err_dump.py` |
| `execute`, `_rerun` and the write | `../operation.py` |

### What must a change here keep
- Merges and splits drive the design: what an undo or a redo needs is built in it alone, and never changes how they work.
- Each definition lives with the concept it models: damage and repair records in `repair/`, the edit's own record in `edits.py`, shared functions in `utils.py`, never a class.
- Imports within `pychunkedgraph` are relative: `.utils` is `edits/utils.py`, `..utils` the graph's own utils; `__init__.py` imports nothing.
- Edit code imports from `repair/` only `records.py`, `exceptions.py` and `proof.py`, and `edges/` nothing from here; `test_imports.py` fails on either.
- A move and a body change never ride in one change.

### How are the tests run
- From the repo root, a module's tests as `README.md`'s table lists them, for example `python -m pytest -q pychunkedgraph/tests/graph/test_imports.py`.
- The whole suite is `python -m pytest -q pychunkedgraph/tests`; the tests start the Bigtable emulator themselves.
