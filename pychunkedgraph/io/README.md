# Files of edges

[What is this](#what-is-this) · [What lives here](#what-lives-here) · [What always holds](#what-always-holds)

### What is this
- The pairs of supervoxels that touch are kept in files beside the segmentation, one file for each chunk of the lowest layer.
- They are most of a graph's data, and a table would cost far more to keep them in.
- [The format, and the cache on a server's disk](../../docs/edges.md) are described with the other docs.

### What lives here
| module | holds |
|---|---|
| `edges.py` | the writing and the reading of edge files, and `ChunkEdgesMemo`, a request's own reader |
| `edge_cache.py` | the cache of edge files on a server's disk |
| `components.py` | the files that say which supervoxels the segmentation's agglomeration joined |
| `store.py` | the one connection a process keeps to each folder |

### What always holds
| what always holds | why | kept by |
|---|---|---|
| an edge file is written when the graph is built, and no edit changes it | a copy of one is right for good, and two edits never meet in a file | `put_chunk_edges` in `edges.py`, which the build alone calls |
| a pair is never taken out of a file: a cut changes which nodes lie over its two ends | that two supervoxels touch is a fact of the image; that they belong together is a fact of the tree | [`graph/edges/`](../graph/edges/README.md) |
| a pair a merge adds, which no file has, is a cell of the table, under the chunks of both its ends | a reader of either chunk finds it, and the file stays as it is | `check_fake_edges` in `graph/edits/edits.py` |
| one file holds all pairs of a chunk, of every kind, with their affinity and area | one read gives an edit all it needs of a chunk | `edges.py` |
| an edit fetches a file from the bucket at most once | the fetch is the longest read of an edit | `ChunkEdgesMemo`, which the request keeps |
| no edit fails because of the disk cache | the cache only saves time | its first error turns it off for the process, `edge_cache.py` |
| a process forked after its parent read a file raises at its own first read | the storage library would end it with no message | `store.py` |
