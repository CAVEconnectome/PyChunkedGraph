# Edits

[What is this for](#what-is-this-for) · [Which words mean what](#which-words-mean-what) · [What can a person ask for](#what-can-a-person-ask-for) · [What happens in an edit](#what-happens-in-an-edit) · [What does an edit change](#what-does-an-edit-change) · [How does a split find its cut](#how-does-a-split-find-its-cut) · [How does the graph stay right](#how-does-the-graph-stay-right) · [What if something goes wrong](#what-if-something-goes-wrong) · [What always holds](#what-always-holds) · [What can be turned off](#what-can-be-turned-off) · [What to read next](#what-to-read-next)

### What is this for
- A segmentation made by a computer has mistakes: two cells joined in one object, or one cell in several. People correct them, and each correction is an edit.
- A merge joins two objects, and a split parts one. An undo takes an edit back, and a redo makes it again.
- An object can hold millions of supervoxels. An edit makes anew only the few nodes above the place it changes, so it takes seconds however large the object is.
- Many people edit at once, and everyone sees an edit as soon as it is made.

### Which words mean what
| word | meaning |
|---|---|
| supervoxel | the smallest piece of the segmentation, which an edit joins or parts as a whole |
| object | what a person sees as one thing: a tree of nodes, whose top node, the root, gives the object its ID |
| node | a part of an object inside one box of the volume; the boxes grow from layer to layer, up to the whole volume |
| edge | two supervoxels that touch; it joins them while it is active, and a cut turns it off |
| affinity | how sure the segmentation was that the two ends of an edge belong together |
| locked | an object that one edit holds, so that no other can change it |

### What can a person ask for
| edit | the person gives | what is changed | what comes out |
|---|---|---|---|
| merge | a point on each of two objects | the two supervoxels at the points are joined by an edge | one object |
| split | two groups of points on one object | the weakest edges between the two groups are cut | two objects or more; still one, when edges further away hold it together |
| undo | an edit made before | what it joined is cut, or what it cut is joined | the objects without that edit |
| redo | an edit that was undone | the same edit is made again | the objects with it |

- The objects that come out have new IDs. The old ones stay in the graph's past, which can be looked at as it was at any time.

### What happens in an edit
1. **Find the objects.** The points give supervoxels, and each supervoxel the object it is in now.
2. **Lock them.** Nobody else can change these objects until the edit ends. When somebody else is changing one, the edit [waits for its turn](../waiting_edits/README.md).
3. **Work out what to change.** A merge has its one edge. A split looks for its cut.
4. **Build the new tree.** From the changed edges up, each part that changed gets a new node, up to a new root. All other nodes are taken over as they are.
5. **Tell the neighbours.** A node that touches a replaced one gets the ID of the node that took its place.
6. **Check it.** The new tree is checked before any of it is written. Where an earlier edit left the tree damaged, the damage is [mended](repair/README.md) and the new tree built again.
7. **Write it.** What makes the edit visible is written last, in one step: a reader sees all of the edit or nothing of it.
8. **Answer.** The person gets the new IDs, and a worker makes the meshes of the new nodes.

### What does an edit change
A merge that joins `b` and `c`, parts of two objects in neighbouring chunks:

```
              before                                 after

layer 4       R1             R2                          R3
            /    \         /    \                 /    /    \    \
layer 3    P      Q       S      T               P    Q'     S'   T
           |      |       |      |               |    |      |    |
layer 2    a      b       c      d               a    b' ─── c'   d
```

- New are `b'`, `c'`, the nodes above them, `Q'` and `S'`, and the root `R3`.
- `a`, `d`, `P` and `T` are the old nodes. Only the parent of `P` and `T` changes.
- `R1`, `R2`, `Q`, `S`, `b` and `c` are kept: the graph as it was before the merge is made of them.
- A split goes the other way: one root gives way to two.

### How does a split find its cut
- It looks at the supervoxels in a box around the points, not at the whole object.
- The cut is the set of edges with the least affinity in all that parts one group from the other: where the segmentation was least sure, it is most likely wrong.
- The points of one group are first tied together, so the cut never runs between them.
- When both groups have a point in one supervoxel, there is no edge between them to cut. The supervoxel itself is [cut in two](sv_split/README.md) first.
- Edges outside the box can still hold the two sides together. The object then stays one, and a further split where they meet parts it.
- [How a split finds its cut](CUTTING.md) goes through it step by step.

### How does the graph stay right
1. An edit joins and parts only what it was asked to, and builds each new node from edges between supervoxels.
2. The gate, a check of every edit before it is written, stops an edit that would contradict what is stored.
3. The repair mends damage that an edit meets, so people can go on editing there.

- Nothing goes through the graph looking for damage. The edit that meets it finds it.

### What if something goes wrong
| what | then |
|---|---|
| somebody else is editing one of the objects | the edit waits, for 10 seconds at most |
| both points of a merge lie in one object | it is refused at once, whoever else edits that object: there is nothing to join |
| the two groups of a split cannot be parted, or are not connected near the points | it is refused, and the message says why |
| the edit meets damage that cannot be mended for sure | it fails, and nothing of it is written |
| the server stops before it writes | nothing was changed, and the objects are free again after 3 minutes |
| the server stops while it writes | the objects stay locked, and everyone sees them as they were before; the next edit on one of them finishes the first, then goes on |
| an object that touches yours is being written by another edit, or its server stopped doing so | the edit goes on: it reads that object as it was before |

- Some edits are not finished so, and their objects stay locked until somebody looks into it: a split that had begun to cut supervoxels, any edit while the gate is off, and one that only scripts come across.

### What always holds
| what always holds | why |
|---|---|
| an edit parts nothing it was not asked to cut, and joins nothing it was not asked to join | people say what belongs together, and the tree only follows |
| an edit goes by its objects as they are once nobody else writes them, never by what it saw before | what is seen while another edit is still writing can be half of that edit, and to build on it would take back what somebody just did |
| an edit writes what it changes and nothing else of its objects | it costs what it changes, not what its objects hold, and the old tree stays to be read |
| an edit is checked before any of it is written | what is written cannot be taken back |
| an edit that meets a contradiction mends it or fails, and never goes on with a warning | nobody reads a warning, and a wrong tree spreads with every edit built on it |
| two edits never write one object: an edit makes sure of its locks once more just before it writes | a server can stand still for longer than its locks last |
| what shows an edit is written last | a server that stops before that leaves every object as it was |
| what one edit writes, the next one can build on | two edits that are each right alone can still go wrong in a row |
| merges and splits decide how edits work, and an undo or a redo runs as one of them | an undo or a redo is rare, so what it needs never changes how the others work |

### What can be turned off
| setting on the server | without it |
|---|---|
| `PCG_EDIT_GATE_ENABLED=0` | no edit is checked or mended before it is written |
| `PCG_WAITING_EDITS_ENABLED=0` | an edit on an object somebody else is changing is refused after 3.5 seconds |
| `PCG_PROFILER_ENABLED=0` | a slow edit leaves no record of where its time went |

- Each is on unless set so.

### What to read next
- [Edits that wait](../waiting_edits/README.md): two people editing one object at once.
- [The gate and the repair](repair/README.md): what damage is, and how an edit mends it.
- [Splitting a supervoxel](sv_split/README.md): a cut inside the smallest piece.
- [Edges](../edges/README.md): what joins two supervoxels, and what becomes of an edge when a node is replaced.
- [`CLAUDE.md`](CLAUDE.md): for a change to this code, where each part is and what it must keep.
