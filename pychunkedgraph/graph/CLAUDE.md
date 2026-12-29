# The graph package: the details

[How to use this file](#how-to-use-this-file) · [What lives here](#what-lives-here) · [What keeps each rule](#what-keeps-each-rule)

### How to use this file
- `README.md` beside it tells people what the graph is and how it works; this file holds where each part is and what keeps each rule. A change to a rule is made in both.
- `edges/`, `edits/`, `edits/repair/`, `edits/sv_split/`, `sv_lookup/` and `waiting_edits/` each have a `CLAUDE.md` of their own.

### What lives here
| module | holds |
|---|---|
| `chunkedgraph.py` | `ChunkedGraph`: every read of the graph, and the entry of every edit |
| `operation.py` | one edit, a merge, a split, an undo or a redo, from its call to its log row |
| `meta.py` | the graph's settings: its chunks, its layers and where its files are |
| `chunks/` | the layer and the chunk an ID names, and a chunk's parent and children |
| `cache.py` | what an edit has stated and not written, and what a request has read |
| `new_ids.py` | new node IDs from the counters of their chunks, for edits and for the ingest |
| `edges/` | edges between nodes, and what becomes of one when an edit replaces a node |
| `edits/` | the steps of an edit, the gate and the repair |
| `waiting_edits/` | edits that wait for a busy object, and merges made together |
| `sv_lookup/` | the supervoxel at a point |
| `ocdbt/` | the segmentation of a graph whose supervoxels can be split |
| `subgraph.py`, `analysis/` | parts of an object: its nodes and edges in a box, a path along it |
| `lineage.py`, `segmenthistory.py` | what an object came from and became, and its change log |

### What keeps each rule
| rule | kept by |
|---|---|
| a node's layer and chunk are read from its ID alone, and no node moves to another chunk | `chunks/utils.py` |
| a chunk's parent is worked out from its coordinates, up to the one chunk of the root layer | `chunks/hierarchy.py` |
| a node that no edge joins to another in the next layer has its parent at the first layer where it has such an edge, or at the root; the layers between have no row for it | `ingest/create/parent_layer.py`, `CreateParentNodes` in `edits/edits.py` |
| an edit reads no order and no time from an ID: two counters of one chunk can hand out the same one | an edit looks every new ID up in storage before it uses it, `IdMaker.real_ids` in `edits/ids.py` |
| operations are told in the order they were made, which their IDs do not give | the times in their log rows, `in_time_order` in `segmenthistory.py` |
| the time before which nobody edited is the end of the ingest, in the graph's settings; only a graph with none there has its log looked through | `get_earliest_timestamp` in `chunkedgraph.py` |
| an edit asks the counters for IDs once, at its end, and only for nodes it writes: every edit meets at the counters, and a run made again builds nodes nobody will see | `IdMaker` in `edits/ids.py` |
| the number of layers and the bounds of the chunks are worked out from the size of the segmentation and of a chunk | `ChunkedGraphMeta` in `meta.py` |
| the children a node lists never change, but where a supervoxel is split | an edit writes a child list only for a node it makes, `set_children` in `cache.py` |
| a read at a time gives the newest value up to then | the time each read of `chunkedgraph.py` takes |
| all cells of an edit hold one time, taken from the storage server | the lock's own time, `GraphEditOperation.execute` in `operation.py` |
| while an edit writes, or after one died doing so, a lookup gives the last whole tree, and an edit of an object beside it reads that one | `get_whole_roots` and `get_roots_beside_writes` in `chunkedgraph.py` |
| what an edit has stated and not written is kept in one place, and a read answers from it before it asks storage | `newest_cells` in `cache.py` |
| a child's parent is stated with the whole list of its node's children, and written with it: thousands of supervoxels share one | `set_children` and `_Parents` in `cache.py` |
| a read with `stored=True` leaves out what the edit stated: a check of the tree as it was must not see the new one | `newest_cells` in `cache.py` |
| everything an edit reads of the graph is of one time, just before its own | `parent_ts`, which `operation.py` hands to every step |
| a graph object holds one edit at a time, and a server gives each edit a copy of its own | `edit_scope` in `cache.py`, `get_edit_cg` in `app/app_utils.py` |
| what a request has read is kept for that request alone | `request_scope` in `cache.py` |
| what is read of an object while its lock is taken is used under it only if no row was forgotten since | `read_ahead` and `taken_ahead` in `cache.py` |
| graphs of one segmentation share it, and what an edit changes in it is kept with the graph | `ocdbt/main.py` |
| an edit writes voxels only to split a supervoxel | `edits/sv_split/`, the one caller of `write_seg_chunks` |
