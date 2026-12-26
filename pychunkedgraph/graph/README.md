# The graph

[What is this](#what-is-this) · [What lives here](#what-lives-here) · [What always holds of nodes and IDs](#what-always-holds-of-nodes-and-ids) · [What always holds of time](#what-always-holds-of-time) · [What always holds inside an edit](#what-always-holds-inside-an-edit) · [What always holds of the segmentation](#what-always-holds-of-the-segmentation) · [Where is the rest](#where-is-the-rest)

### What is this
- An object of a segmentation is a tree of nodes, and the ID of the tree's root is the ID of the object.
- Layer 1 holds the supervoxels. Layer 2 holds the parts of objects inside one chunk. Each layer above joins the parts under it over larger chunks, up to the root.
- An edit makes new nodes from the parts it changes up to new roots. The tree it replaces stays, so the graph can be read as it was at any time.

### What lives here
| module | holds |
|---|---|
| `chunkedgraph.py` | `ChunkedGraph`: every read of the graph, and the entry of every edit |
| `operation.py` | one edit, a merge, a split, an undo or a redo, from its call to its log row |
| `meta.py` | the graph's settings: its chunks, its layers and where its files are |
| `chunks/` | the layer and the chunk an ID names, and a chunk's parent and children |
| `cache.py` | what an edit has stated and not written, and what a request has read |
| `edges/` | edges between nodes, and what becomes of one when an edit replaces a node; its own [README](edges/README.md) |
| `edits/` | the steps of an edit, the gate and the repair; its own [README](edits/README.md) |
| `waiting_edits/` | edits that wait for a busy object, and merges made together; its own [README](waiting_edits/README.md) |
| `sv_lookup/` | the supervoxel at a point; its own [README](sv_lookup/README.md) |
| `ocdbt/` | the segmentation of a graph whose supervoxels can be split |
| `subgraph.py`, `analysis/` | parts of an object: its nodes and edges in a box, a path along it |
| `lineage.py`, `segmenthistory.py` | what an object came from and became, and its change log |

### What always holds of nodes and IDs
| what always holds | why | kept by |
|---|---|---|
| a node's layer and chunk are read from its ID alone, and no node moves to another chunk | a node's place is found without a read, and the nodes of a chunk are one range of rows, read in one scan | `chunks/utils.py` |
| a chunk's parent is worked out from its coordinates, up to the one chunk of the root layer | there is one way up from every chunk, and nothing looks it up | `chunks/hierarchy.py` |
| a node that no edge joins to another in the next layer has its parent at the first layer where it has such an edge, or at the root; the layers between have no row for it | most parts stay alone for many layers, and a row in each would multiply what is stored | `ingest/create/parent_layer.py`, `CreateParentNodes` in `edits/edits.py` |
| an edit reads no order and no time from an ID | how IDs are handed out can change, and two counters of one chunk can hand out the same one | an edit looks every new ID up in storage before it uses it, `IdMaker.real_ids` in `edits/ids.py` |
| an edit asks the counters for IDs once, at its end, and only for nodes it writes | every edit meets at the counters, and a run that is made again builds nodes nobody will see | `IdMaker` in `edits/ids.py` |
| the number of layers and the bounds of the chunks are worked out from the size of the segmentation and of a chunk, and stored nowhere else | a second copy could differ from the first | `ChunkedGraphMeta` in `meta.py` |

### What always holds of time
| what always holds | why | kept by |
|---|---|---|
| the children a node lists never change, but where a supervoxel is split: its parts then take its place | every tree of the past stands as it was | an edit writes a child list only for a node it makes, `set_children` in `cache.py` |
| a cell keeps every value written to it with its time, and a read at a time gives the newest one up to then | one table holds the graph of now and of every time before | the time each read of `chunkedgraph.py` takes |
| all cells of an edit hold one time, taken from the storage server | a reader sees a whole edit or nothing of it, and the clocks of servers differ | the lock's own time, `GraphEditOperation.execute` in `operation.py` |
| while an edit writes, or after one died doing so, a lookup gives the last whole tree | nobody is handed half an edit | `get_whole_roots` in `chunkedgraph.py` |

### What always holds inside an edit
| what always holds | why | kept by |
|---|---|---|
| what an edit has stated and not written is kept in one place, and a read answers from it before it asks storage | the edit reads its own new tree, and no caller looks after a cache | `newest_cells` in `cache.py` |
| a read with `stored=True` leaves out what the edit stated | a check of the tree as it was must not see the new one | `newest_cells` in `cache.py` |
| everything an edit reads of the graph is of one time, just before its own | what it builds on does not change while it runs | `parent_ts`, which `operation.py` hands to every step |
| a graph object holds one edit at a time, and a server gives each edit a copy of its own | two edits would read each other's unwritten nodes | `edit_scope` in `cache.py`, `get_edit_cg` in `app/app_utils.py` |
| what a request has read is kept for that request alone | a row is read once, and a later request is never given an old answer | `request_scope` in `cache.py` |

### What always holds of the segmentation
| what always holds | why | kept by |
|---|---|---|
| graphs of one segmentation share it, and what an edit changes in it is kept with the graph | a copy for every graph would store the whole volume again | `ocdbt/main.py` |
| an edit writes voxels only to split a supervoxel | every other edit changes what belongs together, never what is in the image | `edits/sv_split/`, the one caller of `write_seg_chunks` |

### Where is the rest
- [The files of edges](../io/README.md) between supervoxels, which the graph reads and never changes.
- [How a graph is built](../ingest/README.md) before its first edit.
- [How edits are timed](../profiler/README.md).
