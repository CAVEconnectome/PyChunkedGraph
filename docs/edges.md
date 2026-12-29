## Serialization

PyChunkedgraph uses protobuf for serialization and zstandard for compression.

Edges and connected components per chunk are stored using the protobuf definitions in [`pychunkedgraph.io.protobuf`](https://github.com/CAVEconnectome/PyChunkedGraph/pychunkedgraph/io/protobuf/chunkEdges.proto).
This format is a result of performance tests.
It provided the best tradeoff between deserialzation speed and storage size.

To read and write edges in this format, the functions `get_chunk_edges` and `put_chunk_edges`
in the module `pychunkedgraph.io.edges` may be used.

Edge and component files are written and read through [TensorStore](https://google.github.io/tensorstore/)'s key-value store, one store per folder and process.
A process forked after its parent read or wrote through that store cannot use TensorStore: an io call in it raises `RuntimeError`, so start such workers by `spawn` or `forkserver`.
An edit alone reads the files of a Google bucket another way first: over `kvdbclient`'s own connections, where that package has them, beside its calls to the table. A file they do not bring is read through TensorStore.

### Edge file cache

An edit reads its edge files through `ChunkEdgesMemo`, which keeps each file it fetches on the pod's disk and reads it from there on later edits.
`get_chunk_edges`, the read of ingest and repair, never reads or writes this cache.

- It is on by default, in `pcg-edge-files` under the system's temporary directory, capped at 2 GB (10^9 bytes each).
- `PCG_EDGE_CACHE_DIR` sets its folder and `PCG_EDGE_CACHE_GB` its cap; a deployment's values take precedence over the defaults, and `PCG_EDGE_CACHE_GB=0` turns it off.
- Each file is kept as the folder holds it, zstd-compressed, written under a temporary name and renamed into place.
- Files are kept one subfolder deep, so the cache's folder holds at most 256 subfolders.
- No file is added while the filesystem has under 25% free.
- A put trims the cache when the folder's `.trimmed` stamp of the last trim is over 60 s old, whichever processes made the puts since; one process trims at a time, to 90% of the cap, least recently used files first.
- A trim also removes temporaries over an hour old, left by a process that died mid-put.
- An error on its disk is logged once and turns the cache off for the process; the read still answers from the folder.

### Edges

Edges in chunkedgraph refer to edges between supervoxels (group of voxels).
These supervoxels are the atomic nodes in the graph, they cannot be split.

There are three types of edges in a chunk:
1. `in` edge between supervoxels within chunk boundary
2. `between` edge between supervoxels in adjacent chunks
3. `cross` a faux edge between parts of the same supervoxel that has been split across chunk boundary

### Components

A component is simply a mapping of supervoxel to it's connected component.
Components within a single chunk are stored as a numpy array.
```
[
  component1_size,
  supervoxel_a,
  supervoxel_b,
  supervoxel_c,
  component2_size,
  supervoxel_x,
  supervoxel_y,
  ...
]
```

Components include supervoxels from negihboring chunks, this is required to figure out active/inactive edges.
For instance, in the following image (courtsey of Eric Perlman), components from `Chunk A` would look like so:

```
components_A = [3, SV_a2, Sv_a3, SV_b2, 3, SV_a1, SV_b1, SV_b3]
```

![Chunks](images/chunks.png)

### Example usage

```
import numpy as np

from pychunkedgraph.io.edges import get_chunk_edges
from pychunkedgraph.io.edges import put_chunk_edges
from pychunkedgraph.graph.edges import Edges
from pychunkedgraph.graph.edges import EDGE_TYPES

in_chunk = np.array([[1,2],[2,3],[0,2],[2,4]], dtype=np.uint64)
between_chunk = np.array([[1,5]], dtype=np.uint64)
cross_chunk = np.array([[3,6]], dtype=np.uint64)

in_chunk_edges = Edges(in_chunk[:,0], in_chunk[:,1])
between_chunk_edges = Edges(between_chunk[:,0], between_chunk[:,1])
cross_chunk_edges = Edges(cross_chunk[:,0], cross_chunk[:,1])

edges_path = "<path_to_bucket>"
chunk_coordinates = np.array([0,0,0])

edges_d = {
  EDGE_TYPES.in_chunk: in_chunk_edges,
  EDGE_TYPES.between_chunk: between_chunk_edges,
  EDGE_TYPES.cross_chunk: cross_chunk_edges
}

put_chunk_edges(edges_path, chunk_coordinates, edges_d, compression_level=22)
# file will be located at <path_to_bucket>/edges_0_0_0.proto.zst

# reading the file will simply return the previous dictionary
edges_d = get_chunk_edges(edges_path, [chunk_coordinates])

# notice the difference between chunk_coordinates parameter
# put_chunk_edges takes in coordinates for a single chunk
# get_chunk_edges takes in a list of chunk coordinates
```
