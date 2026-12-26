# Edges

[What is this](#what-is-this) · [What lives here](#what-lives-here) · [What always holds](#what-always-holds) · [What happens to an edge when a node is replaced](#what-happens-to-an-edge-when-a-node-is-replaced)

### What is this
- Two supervoxels that touch are a pair. A pair that is active holds the two in one object; one that was cut, or never joined, does not.
- A cross edge says the same of two nodes higher up: it joins two parts of one object across the border of their chunks, and an active pair stands behind it.
- Each node keeps its own cross edges, by the layer they cross at, so an edit finds a node's neighbours without going down to its supervoxels.

### What lives here
| module | holds |
|---|---|
| `definitions.py` | `Edges`, the arrays a list of pairs is kept in, and the three kinds: inside a chunk, between two, and between the parts of one supervoxel a border cuts |
| `utils.py` | which pairs are active, `active_pairs`, and the joining, sorting and comparing of edge lists |
| `stale.py` | the finding of cross edges to a node an edit has replaced, and of the nodes that took its place |

### What always holds
| what always holds | why | kept by |
|---|---|---|
| the active pairs are the truth, and a cross edge only repeats what the pairs under it say | whatever is wrong above can be worked out again from below | every new cross edge is made from the edges of the children, down to active pairs |
| a pair is active when its two ends have one node over them one layer above the pair's own | the files list every pair that touches, and only the tree says which belong together | `active_pairs` in `utils.py` |
| both ends of a cross edge hold it | an edit makes one end anew and tells the other from the edge it holds | the partner update and the gate, in [`edits/`](../edits/README.md) |
| a cell can hold any node of its partner's line of parents below the edge's layer | edits in a row each write the node they found | a reader lifts what a cell holds before it compares, `get_cross_chunk_edges` in `chunkedgraph.py` |
| where a tree is damaged, the parents over a pair say nothing of whether it is active | a wrong parent is what damage is | `still_edges`, in [the repair](../edits/repair/README.md) |

### What happens to an edge when a node is replaced
| what always holds | why | kept by |
|---|---|---|
| an edit writes the ID of a new node into the nodes that touch it and those over them, and leaves the old ID in the nodes below | to write every node along the contact would make a small edit as large as its object | the partner update in `edits/edits.py` |
| the next edit that reads an old ID puts the new nodes in its place, found through the edges of the children, down to active pairs | the replaced node may have been split between several, and only the pairs say which | `stale.py` |
| an edit that finds no node to take an old ID's place fails | an edge to a node that is gone would go into every later node | the function a caller hands `stale.py` for such an ID |
