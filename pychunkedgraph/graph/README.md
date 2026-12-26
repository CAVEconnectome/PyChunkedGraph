# The graph

[What is this for](#what-is-this-for) · [Which words mean what](#which-words-mean-what) · [How is an object kept](#how-is-an-object-kept) · [How is the object at a point found](#how-is-the-object-at-a-point-found) · [What does an edit do to it](#what-does-an-edit-do-to-it) · [How can the past be read](#how-can-the-past-be-read) · [How is it asked from Python](#how-is-it-asked-from-python) · [What always holds](#what-always-holds) · [What to read next](#what-to-read-next)

### What is this for
- A segmentation cuts an image volume into supervoxels, small pieces that are nearly always right. The graph says which of them belong together, as one object, and lets people correct that.
- It answers three questions, for a volume of any size: which object is at a point, what an object is made of, and what either was at any time in the past.
- It is built once from a segmentation, and after that only people's edits change it.

### Which words mean what
| word | meaning |
|---|---|
| supervoxel | the smallest piece of the segmentation; the graph never looks inside one |
| object | supervoxels that belong together, such as those of one cell |
| chunk | a box of the volume, all of one size; a supervoxel that crosses a border is kept as one piece in each chunk |
| layer | a level of the tree: chunks at the lowest, larger boxes above, the whole volume at the top |
| node | the part of an object inside one box of one layer |
| root | an object's top node; its ID is the ID of the object |
| edge | two supervoxels that touch, or two nodes that do; an active one joins them |

### How is an object kept
As a tree. This one lies in three chunks:

```
layer 4                 R                  the whole volume; R is the object's ID
                     /     \
layer 3            P         Q             boxes of 2 × 2 × 2 chunks
                 /   \        \
layer 2        a       b       c           the object's part in each chunk
             / | \    / \     / | \
layer 1     .  .  .  .   .   .  .  .       supervoxels
```

- To look an object up is to climb one step a layer, about ten for a large volume, whatever the size of the object.
- To change a small place is to make one path of nodes anew, from the chunk up to the root.
- A part that touches nothing of its object in the next larger box is not repeated there. Its parent is in the first layer where it meets another part.

### How is the object at a point found
1. The segmentation gives [the supervoxel at the point](sv_lookup/README.md).
2. Its row names its parent, that one's row the next, and so on up to the root.
3. The root's ID is the answer.

- With a time given, each step takes the parent the node had at that time, and the answer is the object as it was then.

### What does an edit do to it
- [A merge or a split](edits/README.md) makes new nodes for the parts it changes, up to one new root or several. An object that changes gets a new ID.
- Nothing is deleted. The nodes that were replaced stay, with the time they stopped being used.
- Two people can edit two objects at the same moment. On one object, the second [waits for its turn](waiting_edits/README.md).

### How can the past be read
- Every value is kept with the time it was written, and a read at a time gives the newest one up to then. So one table holds the graph of now and of every time before.
- An object's history is kept too: which objects it came from, which it became, and who made each edit.

### How is it asked from Python
```python
from pychunkedgraph.graph import ChunkedGraph

cg = ChunkedGraph(graph_id="my_table")
cg.get_root(supervoxel_id)                     # the object it is in now
cg.get_root(supervoxel_id, time_stamp=then)    # the object it was in then
cg.get_children(node_id)                       # the nodes one step down
cg.get_subgraph_leaves(root_id)                # the object's supervoxels
```

- A viewer asks the same over HTTP: the server's routes are in `pychunkedgraph/app`.

### What always holds
| of | what always holds | why |
|---|---|---|
| nodes | a node's layer and place are read from its ID alone, and no node moves | a node is found without a search, and the nodes of a chunk lie together in storage |
| nodes | the way up from each chunk is worked out from its place | there is one way only, and nothing has to be looked up |
| nodes | the number of layers follows from the size of the volume and of a chunk, and is stored nowhere else | a second copy could differ from the first |
| nodes | nothing is read from the order of IDs, or from a time in them | how IDs are handed out can change |
| time | the children of a node never change, but where a supervoxel is split and its parts take its place | every tree of the past stands as it was |
| time | everything an edit writes has one time, taken from the storage server | a reader sees a whole edit or nothing of it, and the clocks of servers differ |
| time | while an edit writes, a lookup gives the object as it was before | nobody is handed half an edit |
| edits | everything an edit reads is of one time, just before its own | what it builds on does not change while it runs |
| edits | an edit sees its own new nodes before they are written, and nobody else does | it builds each layer on the one below |
| segmentation | graphs of one segmentation share it, and what an edit changes in it is kept with the graph | a copy for each graph would store the whole volume again |
| segmentation | only a cut inside a supervoxel writes voxels | every other edit changes what belongs together, never what is in the image |

### What to read next
- [Edits](edits/README.md), [edits that wait](waiting_edits/README.md) and [the gate and the repair](edits/repair/README.md): how the graph is changed.
- [Edges](edges/README.md) and [the files they are kept in](../io/README.md): what joins two supervoxels.
- [How a graph is built](../ingest/README.md), and [how meshes are made](../meshing/README.md).
- [`CLAUDE.md`](CLAUDE.md): for a change to this code, where each part is and what keeps each rule.
