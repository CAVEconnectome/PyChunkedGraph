# Stitch package: the details

[How to use this file](#how-to-use-this-file) · [What lives here](#what-lives-here) · [What do the design decisions rest on](#what-do-the-design-decisions-rest-on) · [What did the profile say](#what-did-the-profile-say) · [Which steps can be batched](#which-steps-can-be-batched) · [Which optimizations are in](#which-optimizations-are-in) · [How is it verified](#how-is-it-verified) · [What sets the number of processes](#what-sets-the-number-of-processes)

### How to use this file
- `README.md` beside it tells people how a box is stitched and why so; this file holds what a change here needs, and `NOTES.md` known issues and a large chunk to test on. A change to the scheduler, the profiler's use or the path the bytes take is made in all that name it.

### What lives here
- The stitching of one chunk of the first meshing, layer 3 and above, in many processes. Its output is mesh-equivalent to the shard one process makes, by crc32c or by each label's decoded mesh. Correctness is the hard constraint.
- Both drivers call it: `meshing_sqs.MeshTask` and `pipeline.meshing.worker`.
- The remesh of an edit, `../remesh.py`, stitches each of its nodes by `worker.stitch_one` too, in its own process.

| file | role |
|---|---|
| `task.py` | the parent process: scan of the whole chunk, LPT batches, fork pool, collect, synthesize, upload. Public: `chunk_initial_sharded_stitching_task_mp` |
| `worker.py` | the work of one process: rebuilds its own `cg` and `cv`, resolves descendants, fetches fragments by byte range, stitches; `stitch_one` makes one node's mesh of the bytes of its pieces |
| `utils.py` | geometry, transform and merge helpers without a `cg`, `MipInfo`, `derive_batch_size`, `sample_debug` |
| `profile.py` | a harness for a notebook: a run, its comparison with production, and a report. It never writes to production |
| `_forkdiag.py` | a one-off diagnostic of fork safety |

- The balancing is `lpt_partition` in `pychunkedgraph/scheduling`.

### What do the design decisions rest on
| decision | detail |
|---|---|
| fork safety | workers never receive a live `cg` or `cv`: they rebuild both from `cg.get_serialized_info()` and the graphene `info`. `mp.Pool` forks before the parent touches the network, plain `fork`, no spawn. tensorstore aborts a forked child that touches it; `_forkdiag.py` finds where |
| memory | byte ranges of the labels needed, `readers[layer].get_data`, never whole shards, no cache |
| scheduling | `_make_batches` uses `lpt_partition`, heaviest first by immediate child count into the least loaded bin; the bins come heaviest first |
| read beside compute | each batch is split in two; the second half is fetched on a `ThreadPoolExecutor` of one thread while the first is stitched, so at most two halves are in memory |
| upload | the part size is derived from the shard, so the number of parts stays within what one `compose` joins; small shards go up as one PUT. cloudfiles uses one value as the trigger and as the part size, and composes without `if_generation_match`, which turns off the storage client's conditional retry: one 429 would lose the chunk |
| profiling | all of it in `HierarchicalProfiler`; call sites are `with prof.profile("name")` alone. RSS once a batch, hot stages by time only, blocks folded on record. With the environment unset it does nothing |

### What did the profile say
- A full run, 16 workers, LPT, `MESH-EQUIVALENT` to production; shares are of the workers' CPU time together.

| stage | share | nature |
|---|---|---|
| encode | about 47% | one `DracoPy.encode_mesh_to_buffer` for each parent, in C |
| decode | about 29% | one `DracoPy.decode_buffer_to_mesh` for each descendant fragment, in C |
| read | about 14% | byte ranges from the bucket, overlapped |
| merge | about 4% | numpy concatenation and dedup for each parent |
| transform | about 2% | numpy affine for each fragment |
| graph | under 1% | descendants from the table |

- The wall is the giant's encode, a double-digit percentage of the total by itself. LPT isolates it, but one mesh's encode cannot be cut: DracoPy has no batch or streaming encode, and the fragment cannot be split without changing the bytes.
- Encode, decode and merge are about 80%: the cores are saturated, and what is left is this tail.

### Which steps can be batched
| stage | can it be batched | same bytes | what it would bring | verdict |
|---|---|---|---|---|
| decode | yes, a `decode_many` loop in DracoPy's C++, without the GIL | yes, results in input order | nothing in the common case; only the giant's fragments decode beside 15 idle cores | for the giant alone, likely not worth it |
| encode | no, the giant is one mesh | — | nothing | no |
| transform | in part, grouped by source layer | yes, element by element | about 1% at most | not worth it |
| merge | already one call a parent | yes | less CPU and fewer allocations on big parents | done, below |

- A batch API in DracoPy would only share out again what the pool shares out already.

### Which optimizations are in
In `utils.merge_draco_meshes_across_boundaries_pure`, each verified as mesh-equivalent:

1. The indices are remapped through a dense table, `lut = np.empty(N, uint32)` and `new_faces = lut[faces]`, in place of a dict for each vertex and `fastremap.remap`.
2. Vertices are deduplicated as float32, the index carried beside them as `uint32` and not stacked onto them, which would make them float64 and double the working set of `np.unique`.
3. `meshgen.decode_draco_mesh_buffer` uses `np.asarray`, a view of the buffer with no copy.
4. Descendants and the layers they lie in are asked for once a call, `get_downstream_multi_child_nodes` and `get_chunk_layers`.

### How is it verified
Without a live graph:

1. the LPT shares: `pychunkedgraph/tests/scheduling/test_partition.py`;
2. `_make_batches`: the set of parents and their child lists kept, the giant alone;
3. `sample_debug`: from medium to tiny;
4. the two halves, `_split_in_two` and `_group_labels`: each parent stitched once with its own labels, at most two halves in memory;
5. the profiler: nothing when off, no sampling thread for a stage, folding on record.

On a live graph, from a notebook:

```python
profile.run_parallel(cg, chunk_id, mip=0, out_subdir="test_par")
profile.compare_against_production(cg, chunk_id, "test_par")   # must say MESH-EQUIVALENT
```

- crc32c first, else each label's decoded mesh. It stops at the first label that differs; `fail_fast=False` goes through all and counts them.
- `max_parents=` gives a quick preview, `out_subdir="test_debug"`, compared with `subset=True`: `SUBSET-EQUIVALENT`.

### What sets the number of processes
- The argument `n_processes`, else `PCG_N_PROCESSES`, the one setting every worker reads. Never `cpu_count()`: a container reads the node's cores, and would be throttled.
- The harness turns the report on by `get_profiler().enabled`; `PCG_PROFILER_ENABLED` times edit requests alone.
