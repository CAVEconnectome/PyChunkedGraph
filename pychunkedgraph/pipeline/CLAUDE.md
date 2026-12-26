# Pipeline package: the details

[How to use this file](#how-to-use-this-file) · [What lives here](#what-lives-here) · [What is the contract of a pod](#what-is-the-contract-of-a-pod) · [How does the chunk lock work](#how-does-the-chunk-lock-work) · [Where are the tests](#where-are-the-tests)

### How to use this file
- `README.md` beside it tells people how a graph is built and meshed on Kubernetes; this file holds where each part is and what a change must keep. A change to a setting or to what a failure does is made in both.

### What lives here
- The core that knows no workload, the scatter of the grid, the chunk lock, the exit codes, the worker harness and `run_and_exit`, is the `distribution` package of `cave-pipeline`, a pinned dependency every other worker shares. This package holds the workloads and the glue alone.

| path | holds |
|---|---|
| `__init__.py` | the glue handed to the shared core: a ChunkedGraph `context_factory` and the `bounds_fn` of a layer |
| `ingest/` | `dispatch`, layer 2 from atomic edges and those above from the layer below; `setup`, the table and its meta; `worker`, the lock and its heartbeat around `dispatch` |
| `meshing/` | `meta`, `MeshConfig`; `setup`, the mesh metadata, `setup_mesh_meta`; `worker`, marching cubes at layer 2 and sharded stitching above, idempotent, with no lock |
| `migrate/` | the upgrade of a chunk in place, and the clean-up pass of `--clean`; idempotent, with no lock |

- The ingest setup folds the agglomeration's source into `meta.custom_data["agg"]`; after it, workers read everything from the table. `--raw` starts from an agglomeration as it was delivered.

### What is the contract of a pod
- The completion index of the Job is the unit of work, a batch of `B` chunks, so `completions = ceil(N / B)` and `parallelism` is the number of pods. That keeps a layer of ten million chunks within the limits of Kubernetes.
- `process_one` answers `ok`, `done`, `transient` or `fatal` for a chunk. A batch does all its chunks before it chooses its exit code; 42 fails its index at once.
- Meshing tells a bug or a bad input by the type of the exception, so one fault that stays cannot use up every retry an index has.
- After the root chunk is built the pod runs the checks of `ingest.simple_tests`. A failed check fails the pod without opening the chunk again, so starting the root layer once more runs the check alone.
- `earliest_ts`, by which meshing tells roots of the build from edited ones, is written with the root layer, while its roots are in memory.

### How does the chunk lock work
- A chunk's lock row holds one of three states: absent, claimed with a token and an expiry, or done.
- To acquire succeeds unless the chunk is done or freshly claimed by another; an expired claim is taken over. A live worker renews its claim in the background.
- To mark as done and to release both ask for the claim's token, so a worker that was cut off cannot write over the new owner.

### Where are the tests
- The shuffle and the harness are tested in `cave-pipeline`.
- The lock and the workers were tried against the Bigtable emulator outside the committed suite, so the package stays importable on branches without that fixture.
