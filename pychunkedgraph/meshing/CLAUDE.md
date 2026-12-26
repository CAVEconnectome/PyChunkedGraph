# Meshing package: the details

[How to use this file](#how-to-use-this-file) · [What lives here](#what-lives-here) · [Where is the grid worked out](#where-is-the-grid-worked-out) · [What must a change here keep](#what-must-a-change-here-keep)

### How to use this file
- `README.md` beside it tells people how meshes are made and why the pieces fit; this file holds where each part is. A change to how meshes are made is made in both.
- `mesh_meta/CLAUDE.md` and `stitch/CLAUDE.md` hold their own parts' details.

### What lives here
| module | holds |
|---|---|
| `meshgen.py` | the meshing of one chunk, `chunk_initial_mesh_task`; after an edit `remeshing`, which meshes the new level 2 nodes and stitches above them by `chunk_stitch_remeshing_task`; the Draco settings; `chunk_initial_sharded_stitching_task`, deprecated for `stitch/` |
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
- `get_next_layer_draco_encoding_settings` gives those of the layer above from those of the layer below, for stitching.
- With `n` bits Draco has `2^n - 1` steps over the range, so the range is that many times a whole bin size.

### What must a change here keep
- The points on a border come out the same from both sides: the origin of every chunk's grid is a multiple of the bin size, and neighbouring chunks of a layer have one bin size.
- `high_padding` voxels are read beyond the far sides, so that two pieces share their border.
