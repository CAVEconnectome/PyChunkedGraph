# How a split finds its cut

[What is this for](#what-is-this-for) · [Which words mean what](#which-words-mean-what) · [What happens](#what-happens) · [How are the points of one group tied together](#how-are-the-points-of-one-group-tied-together) · [How is the cheapest cut found](#how-is-the-cheapest-cut-found) · [Which cases does a person meet](#which-cases-does-a-person-meet) · [What always holds](#what-always-holds) · [What can be set](#what-can-be-set) · [What to read next](#what-to-read-next)

### What is this for
- A person who splits an object puts two groups of points on it: one on what belongs to one side, one on what belongs to the other. Nobody says which edges to cut.
- This finds them: the edges that part the two groups at the least cost, close to the points.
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
4. **Tie each group together.** The strongest paths between the points of one group can no longer be cut.
5. **Find the cheapest cut** that parts the two groups.
6. **Check it.** Each group has to be whole, on a side of its own, and a group of two or more points has to take more with it than the supervoxels at and between them.
7. **Hand it on.** Each edge of the cut is told by the pieces of supervoxels it joins.

A point of each group, `p` and `q`, and three supervoxels between them; each number is an affinity:

```
            0.9           0.2           0.8
       p ━━━━━━━━━ a ─────────── b ━━━━━━━━━ q
                   ┃             │
               0.9 ┃             │ 0.1
                   ┃             │
                   c ────────────┘
```

- The cut is `a`–`b` and `c`–`b`, which cost 0.3 together. To cut at `p` would cost 0.9, and at `q` 0.8.
- `c` stays with `p`, as it hangs on `a` more than on `b`.

### How are the points of one group tied together
A cut that parts the two groups could also part two points of one. So the paths between the points of a group are made uncuttable first.

- Each edge has a length: one over its affinity. The strongest path is the shortest, so three edges of affinity 0.9 make a stronger path than one edge of 0.2.
- One search from a point finds its paths to all other points of its group. It goes out from there in order of length, so a path it has found is never replaced by a later one.
- No path goes through a point of the other group.
- A group of one point has nothing to tie.

Where paths of both groups pass through the same supervoxel, only one group can have it:

1. The group whose paths are shorter keeps them, and the other looks for ways around.
2. When it finds none, it is tried the other way round.
3. When there is none either, the split is refused.

### How is the cheapest cut found
- Take each edge for a pipe, as wide as its affinity, and let as much water as possible run from one group to the other. Where the pipes run full is the narrowest place on the way, and the edges there are the cheapest cut.
- The edges that tie a group together are pipes without a limit, so that place is never among them.
- What counts is the sum: many weak edges can cost more than one strong edge.

### Which cases does a person meet
| what | what comes of it |
|---|---|
| both groups have a point in one supervoxel | there is nothing between them to cut. Where the graph allows it, [the supervoxel is cut in two](sv_split/README.md) and the cut looked for once more; elsewhere the split is refused |
| no object holds points of both groups, as when a split is sent twice | it is refused, saying that they are on separate objects already |
| the object is still one after the split | edges outside the box hold both sides together, which is as intended; another split where they meet parts it |
| one group lies between the points of the other | it is refused: split off one side at a time, or take out a point that is in the wrong group |
| the points of one group are on pieces of the object that do not join in the box | it is refused: split off one piece at a time |
| the paths of the two groups cannot do without the same supervoxel | it is refused, with the advice to split in several steps |
| only the supervoxels at and between the points of one group, two or more, would be split off, and one of them touches a supervoxel with no point | it is refused, with the advice to add more points to that group |
| the box holds no way from one group to the other | it is refused: there is nothing to cut, and the points belong closer to where the two parts join |
| a person asks for a preview | the cut is looked for in the same way and its parts are shown; nothing is locked or written |

### What always holds
| what always holds | why |
|---|---|
| only the box is looked at | an object can hold millions of supervoxels, and a split should cost what its place holds |
| two supervoxels of the object that touch in the box count as joined, whoever joined them | a proper cut needs every edge: one left out would be a way between the groups that nobody cut |
| the cut is made in the object as it is once locked | what was read before that is read again when another edit came first |
| no cut runs through a supervoxel | the graph knows nothing smaller |
| the points of one group stay on one side | the person who put them there said so |
| the same points on the same object give the same cut, also where two cuts cost the same | an edit that has to be made again must end as it would have the first time |

### What can be set
- The margin of the box, for each graph, in voxels along x, y and z: `split_bounding_offset` in the graph's `custom_data`, 240, 240 and 24 unless set. A wider one finds more of what holds the two sides together, and more has to be read.
- A preview always takes 240, 240 and 24.

### What to read next
- [Edits](README.md): what is done with the cut.
- [Splitting a supervoxel](sv_split/README.md): a cut inside the smallest piece.
- [Edges](../edges/README.md): what joins two supervoxels, and where edges are kept.
