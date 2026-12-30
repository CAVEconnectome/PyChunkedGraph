# Meshing package: the details

[How to use this file](#how-to-use-this-file) · [What lives here](#what-lives-here) · [Where is the grid worked out](#where-is-the-grid-worked-out) · [What must a change here keep](#what-must-a-change-here-keep) · [What must a remesh keep](#what-must-a-remesh-keep)

### How to use this file
- `README.md` beside it tells people how meshes are made and why the pieces fit; this file holds where each part is. A change to how meshes are made is made in both.
- `mesh_meta/CLAUDE.md` and `stitch/CLAUDE.md` hold their own parts' details.

### What lives here
| module | holds |
|---|---|
| `meshgen.py` | the first meshing of one chunk, `chunk_initial_mesh_task`, and what a remesh shares with it: the meshes of a chunk's voxels, `ChunkMesher`, and the Draco settings |
| `remesh.py` | the job after an edit, `remeshing`: the level 2 nodes it made are meshed, those over them stitched. `workers/mesh_worker.py` calls it for each message of an edit |
| `meshgen_utils.py` | the box and the mesh name of a node, and the segmentation's info |
| `stitch/` | the stitching of one box of the first meshing, in many processes |
| `mesh_meta/` | where a table's meshes are, and its mesh settings: `MeshMeta` |
| `manifest/` | the manifest of an object: `utils.py` and `sharded.py` find its pieces, `dynamic.py` those made after edits, `v2.py` the form of version 2, `cache.py` keeps what was found |
| `setup.py`, `meta.py` | the one-time setup of a table's meshes, and `MeshConfig`, its settings from the dataset's YAML |
| `meshing_sqs.py`, `mesh_worker.py`, `meshing_batch.py` | the first meshing as tasks of a queue |
| `mesh_analysis.py` | the centroids of level 2 nodes' meshes |
| `mesh_io.py`, `meshengine.py`, `meshlabserver.py` | older tools for downloading and refining meshes by hand; nothing else imports them |

### Where is the grid worked out
- `get_draco_encoding_settings_for_chunk` gives a chunk's settings, by `calculate_quantization_bits_and_range`: the bits, the range and the bin size. The origin is the chunk's offset, lowered to a multiple of the bin size, which puts all chunks of a layer on one grid.
- `get_next_layer_draco_encoding_settings_pure`, in `stitch/utils.py`, gives those of the layer above from those of the layer below, for stitching.
- With `n` bits Draco has `2^n - 1` steps over the range, so the range is that many times a whole bin size.

### What must a change here keep
- Correctness comes before speed. A change that is to make meshes faster leaves the same files, byte for byte, as the code before it, for recorded edits remeshed one at a time; and jobs side by side leave each node with the mesh they would leave one after the other.
- The points on a border come out the same from both sides: the origin of every chunk's grid is a multiple of the bin size, and neighbouring chunks of a layer have one bin size.
- `high_padding` voxels are read beyond the far sides, so that two pieces share their border.

### What must a remesh keep
| what always holds | why |
|---|---|
| only what can no longer change is read ahead, a node's children and the shards of the first meshing, and beside it the parents, which are looked at again | edits in a burst share ancestors, and their jobs run side by side: the file of a node another edit made can come in at any time, and a later edit can take a node's parent |
| a node is a job's to stitch from when a file of the job came in below it, until the job has looked again with the node's own file in, and found the pieces it was made of | the job of the last file below a node comes to it after that one, and finds every piece; a lesser mesh put after it is of a job that looks once more |
| where a file of the job came in below a node it has put, however far below, the look after reads what is in the node's place, and the node is put once more where that is another's; at no other look | a node goes out beside its pieces, so another job can have put it meanwhile as it was without them. At every look, two workers whose meshes differ would put their own in turn for ever |
| a node first seen by a later look is the job's only over a file that came in since the look before | any other is of an edit whose job begins with all this one's files in; without this a job would go on as long as a burst of edits does |
| what an edit asked for without a remesh makes over the nodes of a job gets no file | that edit has no job; the manifest shows a node with no file by the files below it |
| a node with no row yet, or over one with none, stays unknown to the job | an edit's rows go in in any order, and a piece would be taken for another; that edit's job begins once they are all there |
| a node that takes long is stitched with nothing else of the job on its way, its pieces are read again before it is put, and where one came in it is not put | that one's job comes to the node after, so of several jobs side by side each stitches it once |
| a request to a bucket is for one file, a task of `bucket_pool` | cloud-files looks only each tenth of a second whether a request for several is done |
| the level 2 files are in before the first stitch, and the small ones before a large node is meshed | from then on the manifest finds the object whole, in smaller pieces; no file goes out while the mesher or Draco work, as neither gives up the interpreter |
| a job ends once every file is in, or raises | its message is told done as it ends, and nothing else would make the file |
| a node of the first meshing is never meshed again | the manifest and the stitch read it from the shards alone |
| a node with a piece above level 2 missing is not stitched | the viewer would get that mesh in place of the pieces under it, and see a hole |
| no task of `bucket_pool` waits for another | with every thread waiting the job would never end; what waits runs in the job itself or in `_beside` |
| the voxels of two chunks at most are in memory, the next chunk's asked for once the first's are in, and those of large chunks one at a time | each chunk's take 136 MB where a chunk has 256 voxels a side, and four times that on a graph of larger ones; two read at once hold each other up |
