# IO package: the details

[How to use this file](#how-to-use-this-file) · [What lives here](#what-lives-here) · [What keeps each rule](#what-keeps-each-rule)

### How to use this file
- `README.md` beside it tells people what the files of edges are for; this file holds where each part is and what keeps each rule. A change to a rule is made in both.
- `docs/edges.md` holds the files' format and the cache's settings in full.

### What lives here
| module | holds |
|---|---|
| `edges.py` | the writing and the reading of edge files, and `ChunkEdgesMemo`, a request's own reader |
| `edge_cache.py` | the cache of edge files on a server's disk |
| `components.py` | the files that say which supervoxels the segmentation's agglomeration joined |
| `store.py` | the one store a process keeps for each folder, which reads over many connections at once |
| `bucket.py` | an edit's reads of a few files of a Google bucket, over the thread's connections that also ask the table |

### What keeps each rule
| rule | kept by |
|---|---|
| an edge file is written when the graph is built, and no edit changes it | `put_chunk_edges` in `edges.py`, which the build alone calls |
| a pair a merge adds, which no file has, is a cell of the table, under the chunks of both its ends | `check_fake_edges` in `graph/edits/edits.py` |
| one file holds all pairs of a chunk, of every kind, with their affinity and area | `edges.py` |
| an edit fetches a file from the bucket at most once | `ChunkEdgesMemo`, which the request keeps: a file is put in it as it is asked for, before anyone waits |
| a read of hundreds of files fills no server's memory | of more than `HELD` chunks the files are held compressed; each is decoded by itself, the edges of the supervoxels asked for are kept, and the rest is let go of: `_Compressed` in `edges.py` |
| no file is decoded twice for edges a read had of it | `_Taken` in `edges.py`: a read is served by what an earlier one took where that one asked for every supervoxel this one asks for between the lowest and the highest that an edge of the file starts at |
| no read hangs on its own threads | a task waits for none of its own pool: a second pool, `_bringers` in `edges.py`, brings the files that are held compressed |
| no edit fails because of the disk cache | its first error turns it off for the process, `edge_cache.py` |
| a file that `bucket.py` cannot bring is read by `store.py`, whose error is then the edit's | `_content` in `edges.py` |
| a process forked after its parent read a file raises at its own first read, as the storage library would end it with no message | `store.py` |
