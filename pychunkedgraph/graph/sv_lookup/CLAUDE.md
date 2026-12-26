# Supervoxel lookup: the details

[How to use this file](#how-to-use-this-file) · [What lives here](#what-lives-here) · [What is the contract](#what-is-the-contract) · [What may a lookup cost](#what-may-a-lookup-cost) · [Who calls what](#who-calls-what) · [Where are the tests](#where-are-the-tests)

### How to use this file
- `README.md` beside it tells people how a click becomes a supervoxel; this file holds the contract the code keeps. A change to it is made in both.

### What lives here
| function | does |
|---|---|
| `main.resolve_supervoxels_at_coords(cg, coordinates, node_ids, max_dist_steps=None)` | the public entry point; returns `(N,) uint64`; raises `cg_exceptions.BadRequest` on invalid input or coordinates it cannot resolve |
| `utils.lookup_svs_from_seg(meta, coordinates)` | one batched segmentation read over the coordinates' box; the supervoxel at each |
| `utils.get_atomic_ids_from_coords(meta, coordinates, parent_id, parent_id_layer, parent_ts, get_roots, max_dist_nm)` | the search for the nearest supervoxel of one object: reads one box around the coordinates, maps every voxel to its root by `get_roots`, and picks for each the voxel nearest in nm whose root is `parent_id`; `None` when none lies within `max_dist_nm` |
| `utils.get_atomic_id_from_coord(...)` | the same for one coordinate, kept for the method of that name on `ChunkedGraph` |

- `__init__.py` re-exports the public API.
- The segmentation is read by `graph.utils.generic.get_local_segmentation`, from OCDBT or a precomputed volume, whichever the graph has.

### What is the contract
- `node_ids` are read as a layer hint alone, to tell a click on a slice from one on a mesh. No supervoxel, root or other value from the client is taken as the answer.

| input layer | click | behaviour |
|---|---|---|
| 1 | on a slice: the viewer attaches the supervoxel of its slice view | the supervoxel in the segmentation at that voxel; no constraint, no search; a stale ID from the viewer is ignored |
| 2 or above | on a mesh: the viewer attaches the root that was clicked | the supervoxel at the voxel, when its present root is the root supplied; otherwise a search for the nearest supervoxel of that root, at growing radii |

### What may a lookup cost
| case | segmentation reads | `get_roots` | `get_atomic_ids_from_coords` |
|---|---|---|---|
| all coordinates are on slices | 1 | 0 | 0 |
| all are on meshes and inside their object | 1 | 1 | 0 |
| some need a search, all of one root | 1 | 1 | at most `len(max_dist_steps)` |
| some need a search, of `k` roots | 1 | 1 | one row of growing radii for each root |

- The radii default to `np.array([4, 8, 14, 28]) * mean(meta.resolution)` nm; the loop ends at the first that gives a result for a root.

### Who calls what
```
app.app_utils.handle_supervoxel_id_lookup            # thin wrapper of the Flask layer
        └── sv_lookup.resolve_supervoxels_at_coords  # the contract above
                ├── sv_lookup.utils.lookup_svs_from_seg
                ├── cg.get_chunk_layers
                ├── cg.get_roots
                └── cg.get_atomic_ids_from_coords    # only when a search is needed
                        └── sv_lookup.utils.get_atomic_ids_from_coords
```

- `cg.get_atomic_ids_from_coords` wraps the function of `utils`: it takes `parent_ts` from the parent's time and answers `[parent_id] * N` for a parent of layer 1. The entry point calls it with a root alone, so that shortcut never runs from here.

### Where are the tests
- `tests/graph/test_sv_lookup_main.py`: the entry point on a real graph, with a small segmentation in memory in place of its volume. Clicks on slices, inside an object, on background, a search that finds nothing, one that ends early, clicks of several objects in one call, and the costs above.
- `tests/graph/test_sv_lookup_utils.py`: the lookups of `utils.py`.
