# mesh_meta: the details

[How to use this file](#how-to-use-this-file) · [What does it read](#what-does-it-read) · [What does it offer](#what-does-it-offer) · [What must a change here keep](#what-must-a-change-here-keep)

### How to use this file
- `README.md` beside it tells people where a graph's meshes are kept and why so; this file holds what the code reads and offers. A change to a setting is made in both.
- `MeshMeta` is the one home of graphene mesh metadata; metadata of meshes in several resolutions belongs here too, once there is any.

### What does it read
All of it from `custom_data["mesh"]`, the single source of truth:

| key | meaning |
|---|---|
| `dir` | the mesh root under the watershed. No default: setup always writes it, and a table without it has no meshes, so reading it raises `KeyError` |
| `initial_mesh_dir` | the initial location, default `initial`. Shared, never named by a graph ID |
| `dynamic_mesh_dir` | the dynamic location, default `dynamic`; setup fills `dynamic_<graph_id>` |
| `inherited_dynamic` | a copy's sources' dynamic dirs, oldest first, each `{"path", "until"}`: an absolute dir, and the Unix second of the copy's first open, before which its source made a node. Only a copy's first open writes it, storing `copied_block` through `ChunkedGraphMeta.for_copied_graph`; any other table has none and reads as before |
| `max_layer`, `mip`, `max_error` | the start layer of manifests, and the mip and the largest error of remeshing |
| `uniform_draco_grid_size` | the Draco grid clients deduplicate on, written by setup. Deprecated shim: a table whose block lacks it, or `max_meshed_layer` or `draco_grid_sizes`, gets the watershed info's value in `client_metadata` until its block is rewritten. Nothing else reads the watershed info for meshes |
| `initial_ts` | the time of the ingest that parts initial, sharded node IDs from those of edits |

- A location with a cloud scheme, `gs://`, `s3://` and the like, is an absolute bucket and used as it is; any other is joined under `<watershed>/<dir>`.
- The module reads the block and the watershed's path alone, both the same on the lines of version 2 and 3, so it can be cherry-picked between them. How the block is filled, `MeshConfig` from the dataset's YAML, belongs to each line.

### What does it offer
`MeshMeta(cg)`, or `MeshMeta(meta)` for a graph's meta alone:

| property or method | gives |
|---|---|
| `initial_path`, `dynamic_path` | the absolute dirs of the initial and the dynamic meshes |
| `inherited` | a copy's inherited dynamic dirs as `Layer(path, until)`, oldest first; empty for any other table |
| `dynamic_stack` | every dynamic dir a node's mesh may be in: the table's own, then inherited ones, newest first, the order a missed lookup searches |
| `by_dynamic_dir(node_ids, created)` | new node IDs grouped by the dir their creation times hint at. `manifest/dynamic.py` checks each hint with a probe and, on a miss, searches the hint's `fallback_dirs` |
| `fallback_dirs(hint)` | the dirs a node hinted at `hint` may also be in: the table's own, then inherited dirs newer than `hint`. An older dir's source never had the node, and its counter may have given that ID to a node of its own |
| `spec_dir` | the dir of the shard spec `info`, the parent of `initial_path` |
| `dir`, `dynamic_mesh_dir` | the mesh dir's name, and the dynamic dir as configured, a name or a URL |
| `client_metadata` | the graphene info's `mesh_metadata` for this table |
| `pinned_block` | the block with both dirs absolute and its grid keys written in, so it reads the same under any watershed; `ChunkedGraphMeta.repoint_watershed` stores it |
| `copied_block(graph_id)` | the pinned block a copy stores: its own dynamic dir, and this table's appended to `inherited_dynamic`; `ChunkedGraphMeta.for_copied_graph` stores it |
| `max_layer`, `mip`, `max_error`, `initial_ts` | the mesh settings |
| `needs_v2` | whether a location lies outside the watershed's dir, or the table inherits dynamic dirs: clients of version 1 compose paths under the watershed, so the server refuses them |
| `reader_anchor` | the `(data_dir, mesh)` pair for a CloudVolume mesh reader, which appends `initial/` itself, so it is anchored at the parent of the initial dir |

- `dynamic_dir_name(graph_id)`, a function of the module, gives `dynamic_<graph_id>`: setup's default, and a copy's.

### What must a change here keep
- No other module composes a mesh path or reads the mesh block: it asks `MeshMeta`.
- An inherited dir older than a hint is never searched, whatever else misses.
