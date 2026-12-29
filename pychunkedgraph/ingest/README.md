# Building a graph

[What is this for](#what-is-this-for) · [What does it start from](#what-does-it-start-from) · [How is a graph built](#how-is-a-graph-built) · [What does a built graph hold](#what-does-a-built-graph-hold) · [What if something goes wrong](#what-if-something-goes-wrong) · [What always holds](#what-always-holds) · [What to read next](#what-to-read-next)

### What is this for
- Before people can edit a segmentation, it has to become [a graph](../graph/README.md): a tree for each object, from its supervoxels up to one root.
- That is done once, for the whole volume, by many machines at the same time. After it, only edits change the graph.

### What does it start from
| input | what it says |
|---|---|
| a segmentation | which supervoxel each voxel belongs to |
| the edges between supervoxels | which ones touch, how much, and how sure the segmentation was that they belong together |
| an agglomeration | which of them it joined into objects; the people's edits start from there |

### How is a graph built
One layer after another, from the bottom:

```
layer 4            R                one box: the whole volume, R is the object
                 /   \
layer 3        P       Q            each box joins the 2 × 2 × 2 boxes below it
              / \       \
layer 2      a   b       c          each chunk: which of its supervoxels hang together
```

1. **The lowest layer.** Each chunk is looked at alone. Its supervoxels that are joined inside the chunk become one node, and its edges are written to [a file](../io/README.md).
2. **Each layer above.** A box takes the nodes of the boxes below it. Those that touch across a border become one node.
3. **The top.** The last box is the whole volume, and each of its nodes is the root of an object.
4. **A check.** Before anyone edits, the finished graph is tried for the mistakes a build can make.

- A node that touches nothing in its larger box is not repeated there. Its parent is in the first layer where it meets another part.
- The boxes of one layer do not need each other, so any number of machines share them, in any order. The next layer starts when the last box is done.
- [Building and meshing a graph on Kubernetes](../pipeline/README.md) says how to run it.

### What does a built graph hold
- For each node: its children, its parent, and its edges to the nodes it touches, at every layer from its own up.
- Not the edges inside a chunk. The files hold those, and nothing above the lowest layer needs them.
- The time just after the last root was made: an object with that time or an older one has never been edited.

### What if something goes wrong
| what | then |
|---|---|
| a machine stops in the middle of a chunk | the chunk is not marked as done, and another machine builds it again |
| both tries left nodes behind | the later ones count, and those of the first try are never read |
| two machines take the same chunk | one waits, as each chunk is locked while it is built |
| the finished graph fails its check | nobody should edit it; the check alone can be run again |

### What always holds
| what always holds | why |
|---|---|
| a layer is built only when the one under it is finished | a node is made of all its children, and one that came later would have no place |
| one machine builds a chunk at a time, and the chunk is done only when its build ended well | a chunk built by two would have every node twice |
| a chunk's build asks each counter of IDs once, for all the nodes it makes there | the many builds under one large box all make nodes in it, and would wait at its one counter |
| the build and the edits make trees of one shape | an edit works the same on a node of either |
| an edge above the lowest layer stands for an edge between two supervoxels under it | whatever is wrong above can be worked out again from below |

### What to read next
- [The graph](../graph/README.md) and [its edges](../graph/edges/README.md): what is built here.
- [Preparing a segmentation](../../docs/segmentation_preprocessing.md): the form the input has to have.
- [`CLAUDE.md`](CLAUDE.md): for a change to this code, where each part is and what keeps each rule.
