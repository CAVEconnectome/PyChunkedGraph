# The files edges are kept in

[What is this for](#what-is-this-for) · [What does a file hold](#what-does-a-file-hold) · [Who reads them, and when](#who-reads-them-and-when) · [What about the edges people add](#what-about-the-edges-people-add) · [What is kept on the server's disk](#what-is-kept-on-the-servers-disk) · [What always holds](#what-always-holds) · [What to read next](#what-to-read-next)

### What is this for
- Every pair of supervoxels that touch is an [edge](../graph/edges/README.md) the graph has to know. They are most of a graph's data, billions of them for a large volume.
- They are kept in files in a bucket, beside the segmentation: a table that answers in milliseconds costs far more, and most edges are read rarely.

### What does a file hold
- One file is one chunk of the volume: all its edges, those inside it and those to the chunks around it.
- With each edge stand its affinity, how sure the segmentation was that the two belong together, and its area, how much of them touches.
- Whether an edge joins its two ends is not in the file. [The tree says that](../graph/edges/README.md#how-is-an-active-edge-told).

### Who reads them, and when
| who | what for |
|---|---|
| the build | writes them, and makes the lowest layer of nodes from them |
| a merge | the chunks at its two points |
| a split | the chunks in the box around its points, where it looks for its cut |
| [a repair](../graph/edits/repair/README.md) | the chunks where two parts touch, to prove whether anything joins them |
| a reader of an object's edges, such as a path between two points | the chunks it goes through |

- To fetch a file from the bucket is the longest wait of many edits, so an edit fetches each file once.
- A split with its points far apart needs hundreds of files. They are fetched side by side, and of each only the edges of the object are taken.

### What about the edges people add
- A merge can join two supervoxels that do not touch, across a gap in the image. No file has that edge.
- It is written to the graph's table, under both its chunks. A reader puts the two together.

### What is kept on the server's disk
- A file an edit has fetched is kept on the server's disk, and the next edit there reads it without the bucket.
- It takes 2 GB at most, and drops what was not read for the longest time.

| setting | meaning |
|---|---|
| `PCG_EDGE_CACHE_GB` | how much it may take; `0` turns it off |
| `PCG_EDGE_CACHE_DIR` | the folder it is kept in |

### What always holds
| what always holds | why |
|---|---|
| a file is written when the graph is built, and no edit changes it | a copy of it is right for good, and two edits never meet in a file |
| an edge is never taken out of a file | that two supervoxels touch is a fact of the image; that they belong together is what people decide |
| all edges of a chunk are in one file | one read gives an edit all it needs of the chunk |
| no edit fails because of the disk | what is kept there only saves time; at its first error it is turned off |

### What to read next
- [The format of the files](../../docs/edges.md), and how to read one from Python.
- [Edges](../graph/edges/README.md): what they mean in the graph.
- [`CLAUDE.md`](CLAUDE.md): for a change to this code, where each part is and what keeps each rule.
