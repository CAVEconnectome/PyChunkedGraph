# Splitting a supervoxel

[What is this for](#what-is-this-for) · [Which words mean what](#which-words-mean-what) · [What happens in such a split](#what-happens-in-such-a-split) · [Where does the cut run](#where-does-the-cut-run) · [What becomes of the edges](#what-becomes-of-the-edges) · [What if something goes wrong](#what-if-something-goes-wrong) · [What always holds](#what-always-holds) · [Which graphs can do it](#which-graphs-can-do-it) · [What to read next](#what-to-read-next)

### What is this for
- [A split](../README.md#how-does-a-split-find-its-cut) cuts between supervoxels. When the two places a person wants apart lie in one supervoxel, there is nothing between them to cut.
- Then the supervoxel itself is cut: its voxels are shared between two sides, each side gets IDs of its own, and the split goes on between them as any other.
- The person notices nothing of it but that the split takes longer.

### Which words mean what
| word | meaning |
|---|---|
| voxel | one point of the image volume |
| supervoxel | the smallest piece the graph knows; all its voxels carry its ID in the segmentation |
| piece | the part of a supervoxel inside one chunk; a supervoxel that crosses chunk borders has one in each |
| colour | the two sides of a split: the person puts points of one colour on what should stay together |

### What happens in such a split
1. The split looks for its cut, and finds that points of both colours lie in pieces of one supervoxel.
2. It locks the chunks around them, so nobody else changes the segmentation there.
3. It reads the voxels in a box around the points, and shares them between the two colours.
4. In each chunk where both colours have voxels, each side gets a new ID. A chunk with one side only keeps its old one, and nothing is written there.
5. The edges of the old supervoxel go to its new parts, and weak edges are laid between the parts themselves.
6. The new IDs are written into the segmentation, and the edges into the graph's table.
7. The split looks for its cut once more. Now it runs through the weak edges, and the split ends as any other does.
8. Afterwards a worker brings the coarser copies of the segmentation up to date, those a viewer shows when zoomed out, and another makes the meshes.

### Where does the cut run
Through the thinnest place between the two colours:

```
        before                               after

   ●●●●●●          ●●●●●●             ▒▒▒▒▒▒          ▓▓▓▓▓▓
  ●●●●●●●●●●●●●●●●●●●●●●●●           ▒▒▒▒▒▒▒▒▒▒▒▒ ▓▓▓▓▓▓▓▓▓▓▓▓
   ●●●●●●          ●●●●●●             ▒▒▒▒▒▒          ▓▓▓▓▓▓
     red             blue
```

- Each voxel goes to the colour whose points it reaches first, walking inside the supervoxel. To walk through a thin place is slow, through a thick one quick, so the two sides meet where it is thinnest.
- The voxels of an image are often longer in one direction than in the others, and distances are counted in real size.
- A bit of one side that is cut off from its points goes to the side it lies in. When that does not settle it, it becomes a part of its own, and the second search for a cut puts it where it hangs together best.

### What becomes of the edges
| an edge of the old supervoxel to | goes to |
|---|---|
| a neighbour of another object | every new part, as it was; should they be merged one day, all is there |
| a neighbour of the same object that touches it | the new parts that lie close to it |
| the next piece of the same supervoxel, cut too | the part of the same side there |
| the next piece of the same supervoxel, not cut | the part nearest to it, and that one alone |

- An edge between two pieces of one supervoxel cannot be cut, as they are one thing. If such a piece hung on both sides, no cut could part them, so it is given to one.

### What if something goes wrong
| what | then |
|---|---|
| the points lie in two objects | the split is refused: there is nothing to part |
| the cut would have to run through a neighbouring piece that is not cut | it is refused, and nothing was written; points on that piece, or away from it, help |
| the two sides still hang together after the supervoxel was cut | it is refused, with the advice to place the colours further apart; the supervoxel stays cut |
| no seed can be placed inside the supervoxel | it is refused, and nothing was written |
| the server stops while it writes the segmentation | the chunks stay locked, and no edit there goes through until somebody looks into it |
| the server stops later, while it writes the split itself | the object stays locked, and no later edit finishes it, as other edits are: a second run would cut the supervoxel again |

### What always holds
| what always holds | why |
|---|---|
| the cut of the supervoxel and the split it is for are one edit, under one lock | nobody may see the one without the other |
| the segmentation and the graph name the same supervoxels at every voxel | a click there must find what the graph knows |
| only chunks whose voxels change are written | the segmentation keeps every version, and a chunk written again for nothing would only take room |
| each new part is in one piece within its chunk | two bits under one ID would hang together where nothing joins them |
| two splits of supervoxels in one place wait for each other | each reads voxels the other might be changing |

### Which graphs can do it
- Those whose segmentation can be written: it is kept in a format called OCDBT, where each graph has its own changes over the shared volume.
- On any other graph the split is refused, and the message says so.
- `PYCG_GEODESIC_BACKEND=mcp` on the server takes a slower way of measuring distances that is more exact where voxels are much longer in one direction; `dj3d`, the quicker one, is used unless set so.

### What to read next
- [Edits](../README.md): the split this is a part of.
- [`CLAUDE.md`](CLAUDE.md): for a change to this code, every step in detail, the edges' rules, the locks and the rows.
- [`NOTES.md`](NOTES.md): what is known to go wrong, and what could be made better.
