# Building a graph

[What is this](#what-is-this) · [What lives here](#what-lives-here) · [What always holds of the build](#what-always-holds-of-the-build) · [What always holds of the nodes it makes](#what-always-holds-of-the-nodes-it-makes)

### What is this
- A graph is built from a segmentation and its agglomeration, one layer at a time, before anyone edits it.
- Layer 2 is made of the supervoxels and the pairs that join them; each layer above is made of the one under it, chunk by chunk.
- [`pipeline/`](../pipeline/README.md) says how the jobs of a layer run; this says what a built graph holds.

### What lives here
| module | holds |
|---|---|
| `create/` | the building of one chunk: `atomic_layer.py` layer 2, `parent_layer.py` every layer above, `cross_edges.py` the edges between a chunk's children |
| `ran_agglomeration.py` | the reading of an agglomeration as it was delivered, and the writing of the [edge files](../io/README.md) |
| `ocdbt.py` | the segmentation of a graph whose supervoxels can be split |
| `simple_tests.py` | the checks a finished build has to pass |
| `upgrade/` | a graph of version 2 made one of version 3 |
| `cluster.py`, `manager.py`, `cli.py`, `rq_cli.py`, `cli_upgrade.py` | the build and the upgrade run as jobs of a Redis queue |

### What always holds of the build
| what always holds | why | kept by |
|---|---|---|
| a layer is built only once the one under it is finished | a node is made of all its children, and one that came later would have no place | a person starts the jobs of each layer |
| the chunks of a layer are built in any order, by any number of workers | a layer can have ten million chunks | a chunk reads the layers under it alone |
| one worker builds a chunk at a time, and the chunk counts as done only when its build has ended well | a worker can stop at any moment, and a chunk built by two would have every node twice | the chunk's lock, `pipeline/ingest/worker.py` |
| what a build that stopped halfway left in the table is never taken for a node | the next try makes new nodes, and nothing takes the first ones out | of the nodes that list the same highest child, the one with the highest ID is read, `filter_failed_node_ids` in `graph/utils/generic.py` |
| a graph's settings hold a time just above that of the last roots built | an object no one has edited is told from an edited one by it | `earliest_ts`, which `add_parent_chunk` writes with the root layer |

### What always holds of the nodes it makes
| what always holds | why | kept by |
|---|---|---|
| a node of layer 2 is one group of supervoxels that active pairs of its chunk join | what is joined only through another chunk is joined higher up | `add_atomic_chunk` in `create/atomic_layer.py` |
| a node above is one group of children that cross edges at the layer under it join | every object comes out as one tree | `add_parent_chunk` in `create/parent_layer.py` |
| a node holds its cross edges for each layer from its own up | an edit finds a node's neighbours at any layer in one row | `create/parent_layer.py` |
| the edges inside a chunk are in no row of the table | the edge files hold them once, and nothing above layer 2 needs them | `create/atomic_layer.py` |
| the build and the edits make trees of one shape | an edit works the same on a node of either | the rules for [nodes](../graph/README.md#what-always-holds-of-nodes-and-ids) and for [edges](../graph/edges/README.md) |
