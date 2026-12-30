# Edges package: the details

[How to use this file](#how-to-use-this-file) · [What lives here](#what-lives-here) · [What keeps each rule](#what-keeps-each-rule)

### How to use this file
- `README.md` beside it tells people what an edge is and what becomes of it; this file holds where each part is and what keeps each rule. A change to a rule is made in both.

### What lives here
| module | holds |
|---|---|
| `definitions.py` | `Edges`, the arrays a list of pairs is kept in, and the three kinds: inside a chunk, between two, and between the parts of one supervoxel a border cuts |
| `utils.py` | which pairs are active, `active_pairs`, and the joining, sorting and comparing of edge lists |
| `stale.py` | the finding of cross edges to a node an edit has replaced, and of the nodes that took its place |

- This package imports nothing from `../edits/`: `stale.py` calls back the `unresolved` function its caller passes, for an old ID nothing took the place of.

### What keeps each rule
| rule | kept by |
|---|---|
| a cross edge only repeats what the active pairs under it say | every new cross edge is made from the edges of the children, down to active pairs |
| a pair is active when its two ends have one node over them one layer above the pair's own | `active_pairs` in `utils.py` |
| both ends of a cross edge hold it | the partner update in `../edits/edits.py`, and the gate |
| a cell can hold any node of its partner's line of parents below the edge's layer | a reader lifts what a cell holds before it compares, `get_cross_chunk_edges` in `../chunkedgraph.py` |
| where a tree is damaged, the parents over a pair say nothing of whether it is active | `still_edges` in `../edits/repair/history.py` |
| an edit writes the ID of a new node into the nodes that touch it and those over them, and leaves the old ID in the nodes below | the partner update in `../edits/edits.py` |
| the next edit that reads an old ID puts the new nodes in its place, found through the edges of the children, down to active pairs | `stale.py` |
| an edit leaves no ID it replaced itself in a cell it writes, nor in one of a child it keeps under a new node, and puts right the older stale IDs of such a cell with it, as two of them can stand for one place | the last pass of the rebuild, `CreateParentNodes._resolve_rewritten`, in `../edits/edits.py` |
| an edit that finds no node to take an old ID's place fails; an older one that an earlier edit replaced stays in its cell | the function a caller hands `stale.py` for such an ID, and `_resolve_old_names` in `../edits/edits.py` |
