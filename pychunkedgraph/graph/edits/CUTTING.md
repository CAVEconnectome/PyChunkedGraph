# How a split finds its cut

[What is this for](#what-is-this-for) · [Which words mean what](#which-words-mean-what) · [What happens](#what-happens) · [How are the points of one colour tied together](#how-are-the-points-of-one-colour-tied-together) · [How is the cheapest cut found](#how-is-the-cheapest-cut-found) · [Which cases does a person meet](#which-cases-does-a-person-meet) · [What always holds](#what-always-holds) · [What can be set](#what-can-be-set) · [What to read next](#what-to-read-next)

### What is this for
- A person who splits an object puts points of two colours on it: red on what belongs to one side, blue on what belongs to the other. Nobody says which edges to cut.
- This finds them: the edges that part red from blue at the least cost, close to the points.
- It only finds them. [The edit](README.md) takes them out, builds the new trees and writes them.

### Which words mean what
| word | meaning |
|---|---|
| supervoxel | the smallest piece of the segmentation; one that crosses the borders of chunks has a piece in each |
| edge | two supervoxels that touch |
| affinity | how sure the segmentation was that the two ends of an edge belong together; the higher it is, the more it costs to cut the edge |
| region | the object's supervoxels in a box around the points, and every edge between two of them |
| path | a way from one supervoxel to another, over edges |

### What happens
1. **Draw a box.** It holds all the points, with a margin around them. Nothing outside it is looked at.
2. **Read the region.** That is every edge between two of the object's supervoxels in the box: those the segmentation found, and those that people added by merges. Reading begins while the object is still being locked, as each of the two takes a while.
3. **Make supervoxels whole.** The pieces of one supervoxel count as one from here on, so no cut runs through it.
4. **Tie each colour together.** The strongest paths between the points of one colour can no longer be cut.
5. **Find the cheapest cut** that parts the two colours.
6. **Check it.** All red points have to be on one side and all blue ones on the other, and more has to come off than the points themselves.
7. **Hand it on.** Each edge of the cut is told by the pieces of supervoxels it joins.

One red point, one blue point, and three supervoxels between them; each number is an affinity:

```
            0.9           0.2           0.8
     red ━━━━━━━━━ a ─────────── b ━━━━━━━━━ blue
                   ┃             │
               0.9 ┃             │ 0.1
                   ┃             │
                   c ────────────┘
```

- The cut is `a`–`b` and `c`–`b`, which cost 0.3 together. To cut at the red point would cost 0.9, and at the blue one 0.8.
- `c` stays with red, as it hangs on `a` more than on `b`.

### How are the points of one colour tied together
A cut that parts red from blue could also part one red point from another. So the paths between the points of a colour are made uncuttable first.

- Each edge has a length: one over its affinity. The strongest path is the shortest, so three edges of affinity 0.9 make a stronger path than one edge of 0.2.
- One search from a point finds its paths to all other points of its colour. It goes out from there in order of length, so a path it has found is never replaced by a later one.
- No path goes through a point of the other colour.
- A colour with one point has nothing to tie.

Where a red path and a blue one pass through the same supervoxel, only one of them can have it:

1. The colour whose paths are shorter keeps them, and the other looks for ways around.
2. When it finds none, it is tried the other way round.
3. When there is none either, the split is refused.

### How is the cheapest cut found
- Take each edge for a pipe, as wide as its affinity, and let as much water as possible run from red to blue. Where the pipes run full is the narrowest place on the way, and the edges there are the cheapest cut.
- The edges that tie a colour together are pipes without a limit, so that place is never among them.
- What counts is the sum: many weak edges can cost more than one strong edge.

### Which cases does a person meet
| what | what comes of it |
|---|---|
| a red and a blue point lie in one supervoxel | there is nothing between them to cut. Where the graph allows it, [the supervoxel is cut in two](sv_split/README.md) and the cut looked for once more; elsewhere the split is refused |
| no red point is on an object with a blue one, as when a split is sent twice | it is refused, saying that they are on separate objects already |
| the object is still one after the split | edges outside the box hold both sides together, which is as intended; another split where they meet parts it |
| the points of one colour can only be joined past a point of the other | the split is refused: one of the points may have the wrong colour, or they stand too close |
| the points of one colour are on pieces of the object that do not join in the box | it is refused: split off one piece at a time |
| the paths of the two colours cannot do without the same supervoxel | it is refused, with the advice to split in several steps |
| only the points themselves would come off, though more hangs on them | it is refused, with the advice to add more points |
| the box holds no way from red to blue | it is refused: there is nothing to cut, and the points belong closer to where the two parts join |
| a person asks for a preview | the cut is looked for in the same way and its parts are shown; nothing is locked or written |

### What always holds
| what always holds | why |
|---|---|
| only the box is looked at | an object can hold millions of supervoxels, and a split should cost what its place holds |
| two supervoxels of the object that touch in the box count as joined, whoever joined them | a proper cut needs every edge: one left out would be a way from red to blue that nobody cut |
| the cut is made in the object as it is once locked | what was read before that is read again when another edit came first |
| no cut runs through a supervoxel | the graph knows nothing smaller |
| the points of one colour stay on one side | the person who put them there said so |
| the same points on the same object give the same cut, also where two cuts cost the same | an edit that has to be made again must end as it would have the first time |

### What can be set
- The margin of the box, for each graph, in voxels along x, y and z: `split_bounding_offset` in the graph's `custom_data`, 240, 240 and 24 unless set. A wider one finds more of what holds the two sides together, and more has to be read.
- A preview always takes 240, 240 and 24.

### What to read next
- [Edits](README.md): what is done with the cut.
- [Splitting a supervoxel](sv_split/README.md): a cut inside the smallest piece.
- [Edges](../edges/README.md): what joins two supervoxels, and where edges are kept.
