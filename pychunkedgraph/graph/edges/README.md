# Edges

[What is this for](#what-is-this-for) · [Which words mean what](#which-words-mean-what) · [Where do edges come from](#where-do-edges-come-from) · [How is an active edge told](#how-is-an-active-edge-told) · [Why do nodes have edges too](#why-do-nodes-have-edges-too) · [What happens to an edge when a node is replaced](#what-happens-to-an-edge-when-a-node-is-replaced) · [What always holds](#what-always-holds) · [What to read next](#what-to-read-next)

### What is this for
- Two supervoxels that touch may belong to one object or to two. The graph knows every pair that touches, and an edge says whether the pair is joined.
- To cut an object is to stop edges from joining, and to merge two is to join them by one edge more.

### Which words mean what
| word | meaning |
|---|---|
| edge, pair | two supervoxels that touch |
| active | said of an edge that joins its two ends in one object |
| affinity | how sure the segmentation was that the two belong together; a split cuts where it is low |
| area | how much of their surfaces touch |
| cross edge | the same between two nodes: two parts of one object, in neighbouring boxes, that touch |

### Where do edges come from
| from | what | where it is kept |
|---|---|---|
| the segmentation | every pair of supervoxels that touch, with affinity and area | [files](../../io/README.md), written when the graph is built and never changed |
| a merge | the pair a person joined, when the two do not touch | the graph's table |
| the cut of a supervoxel | the edges of its parts | the graph's table |

- A supervoxel that crosses a chunk border is kept as one piece on each side. The edge between the pieces cannot be cut: they are one thing.

### How is an active edge told
- Nothing on the edge says it. The tree does: an edge is active when both its ends lie under one node, one layer above the layer they meet at.

```
layer 3         P                    layer 3       P       Q
              /   \                                |       |
layer 2      a     b                 layer 2       a'      b'
             |     |                               |       |
supervoxels  1 ─── 2                 supervoxels   1       2

  1 and 2 are joined                   after a cut between them
```

- So a cut changes no edge. It changes which nodes lie above the two ends.

### Why do nodes have edges too
- An edit that makes a node anew must find what the node touches. Asking all its supervoxels would take longer the larger the object is.
- So each node keeps its own cross edges, for every layer from its own up. One row tells what it touches at each size of box.
- Behind every cross edge stands an active edge between two supervoxels, one under each end.

### What happens to an edge when a node is replaced
An edit replaces node `b` by `b'`, and node `c` in the next chunk touches it:

1. The edit gives `b'` its edges, worked out from what lies below it.
2. It writes `b'` in place of `b` into `c`, and into the nodes above `c` that hold `b` too.
3. It leaves `b` where it stands in nodes further down, which it does not read. To write them all would make a small edit as large as its object.
4. The next edit that comes across an old `b` there looks up who took its place, by the supervoxels that touch, and goes on with that. `b` may have been split, and only the supervoxels say which part is meant.

- So a node can hold two names for one place: an old `b`, and beside it the `b'` a later edit wrote. An edit that brings one of the two up to date does so with both. Else the old one, taken for a neighbour of today, would hide who took the place of the other.
- When nobody took the place of a node the edit itself replaced, it does not go on: an edge to a node that is gone would be copied into every later node.

### What always holds
| what always holds | why |
|---|---|
| the active edges between supervoxels are the truth, and a cross edge only repeats what they say | whatever is wrong above can be worked out again from below |
| both ends of a cross edge hold it | an edit makes one end anew, and tells the other by the edge it holds |
| an edge may name a node that was replaced since, or one that stands lower | edits in a row each write the node they found; a reader brings it up to date before it compares |
| where a tree is damaged, the nodes above an edge say nothing of whether it is active | a wrong parent is what damage is; [the repair](../edits/repair/README.md) asks who joined or cut the pair |

### What to read next
- [Edits](../edits/README.md): how edges are cut and joined.
- [Files of edges](../../io/README.md), and [their format](../../../docs/edges.md).
- [`CLAUDE.md`](CLAUDE.md): for a change to this code, where each part is and what keeps each rule.
