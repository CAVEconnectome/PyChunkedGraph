# Ingest package: the details

[How to use this file](#how-to-use-this-file) · [What lives here](#what-lives-here) · [What keeps each rule of the build](#what-keeps-each-rule-of-the-build) · [What keeps each rule of the nodes](#what-keeps-each-rule-of-the-nodes)

### How to use this file
- `README.md` beside it tells people how a graph is built; this file holds where each part is and what keeps each rule. A change to a rule is made in both.
- `upgrade/CLAUDE.md` holds the upgrade of a version 2 graph.

### What lives here
| module | holds |
|---|---|
| `create/` | the building of one chunk: `atomic_layer.py` layer 2, `parent_layer.py` every layer above, `cross_edges.py` the edges between a chunk's children |
| `ran_agglomeration.py` | the reading of an agglomeration as it was delivered, and the writing of the edge files |
| `ocdbt.py` | the segmentation of a graph whose supervoxels can be split |
| `simple_tests.py` | the checks a finished build has to pass |
| `upgrade/` | a graph of version 2 made one of version 3 |
| `cluster.py`, `manager.py`, `cli.py`, `rq_cli.py`, `cli_upgrade.py` | the build and the upgrade run as jobs of a Redis queue |

### What keeps each rule of the build
| rule | kept by |
|---|---|
| a layer is built only once the one under it is finished | a person starts the jobs of each layer |
| the chunks of a layer are built in any order, by any number of workers: a layer can have ten million chunks | a chunk reads the layers under it alone |
| one worker builds a chunk at a time, and the chunk counts as done only when its build has ended well | the chunk's lock, `pipeline/ingest/worker.py` |
| a chunk's build asks each counter once, before its tasks start, for all the nodes it makes there | `_new_nodes` in `create/parent_layer.py`, by `draw` in `graph/new_ids.py`, which edits use as well |
| what a build that stopped halfway left in the table is never taken for a node | of the nodes that list the same highest child, the one with the highest ID is read, `filter_failed_node_ids` in `graph/utils/generic.py` |
| a graph's settings hold a time just above that of the last roots built, which tells an object no one has edited from an edited one | `earliest_ts`, which `add_parent_chunk` writes with the root layer |

### What keeps each rule of the nodes
| rule | kept by |
|---|---|
| a node of layer 2 is one group of supervoxels that active pairs of its chunk join; what is joined only through another chunk is joined higher up | `add_atomic_chunk` in `create/atomic_layer.py` |
| a node above is one group of children that cross edges at the layer under it join | `add_parent_chunk` in `create/parent_layer.py` |
| a node holds its cross edges for each layer from its own up | `create/parent_layer.py` |
| the edges inside a chunk are in no row of the table | `create/atomic_layer.py` |
| the build and the edits make trees of one shape | the rules for nodes in `../graph/CLAUDE.md`, and for edges in `../graph/edges/CLAUDE.md` |
