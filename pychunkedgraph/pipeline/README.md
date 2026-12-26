# Building and meshing a graph on Kubernetes

[What is this for](#what-is-this-for) · [How does one layer run](#how-does-one-layer-run) · [How is it started](#how-is-it-started) · [What can be set](#what-can-be-set) · [What if something goes wrong](#what-if-something-goes-wrong) · [What always holds](#what-always-holds) · [What to read next](#what-to-read-next)

### What is this for
- To [build a graph](../ingest/README.md), to [mesh it](../meshing/README.md), or to move it to a new version is the same work on every chunk of a volume, up to ten million of them.
- This runs that work on a Kubernetes cluster, on as many machines as there are. It needs no queue and no server of its own: Kubernetes itself hands out the chunks.

### How does one layer run
Each layer of the graph is one Job of Kubernetes:

```
a layer of N chunks
  └─ one Job, its chunks in batches of B
       └─ a pod takes one batch by its number
            └─ and does its chunks one after another
```

1. The chunks of the layer are shuffled, in an order every pod works out for itself from one number, the seed. So neighbouring chunks, which are equally heavy, do not end up in one batch.
2. Kubernetes starts pods, each with the number of a batch.
3. A pod does its chunks, and ends. Kubernetes starts one for the next batch, until all are done.
4. A person looks at the layer, and starts the next one.

- Nothing starts the next layer by itself: the higher a layer, the fewer and larger its pieces, and the pods mostly need other sizes.

### How is it started
Once for each graph, before any Job, with the same image and the dataset's YAML file mounted:

```
python -m pychunkedgraph.pipeline.ingest.setup <graph_id>     # makes the table and its settings
python -m pychunkedgraph.pipeline.meshing.setup <graph_id>    # says where meshes go, once the graph is built
```

Then one Job for each layer, whose pods run one of these:

```
python -m pychunkedgraph.pipeline.ingest      # builds chunks
python -m pychunkedgraph.pipeline.meshing     # meshes them
python -m pychunkedgraph.pipeline.migrate     # moves them to a new version
```

- The setup of the meshes reads the `mesh_config:` part of the YAML file.
- On Google Cloud the setup is best run as a Job too, with the rights the pods have.
- [CAVEpipelines](https://github.com/seung-lab/CAVEpipelines) writes these Jobs and watches them.

### What can be set
Each pod takes its settings from its environment:

| variable | meaning |
|---|---|
| `PCG_GRAPH_ID` | the graph; everything else about it is read from its table |
| `PCG_LAYER` | the layer that is done |
| `PCG_BATCH_SIZE` | how many chunks a pod takes |
| `PCG_PERM_SEED` | the seed of the shuffle: the same for all pods of a run and all their retries |
| `PCG_N_PROCESSES` | how many processes a pod may use, which is the CPU it was given; 1 unless set |
| `JOB_COMPLETION_INDEX` | the number of the batch; Kubernetes sets it |
| `PCG_LOCK_EXPIRY_SCALE` | building only: stretches the time after which a chunk nobody works on is free again |
| `PCG_LOCK_POLL_SEC`, `PCG_HELD_MAX_WAIT_SEC` | building only: how often a pod asks for a chunk another one holds, and how long it does before it leaves it for later |
| `PCG_MESH_CACHE` | meshing only: `0` turns off the cache of what was read from the bucket |

### What if something goes wrong
| what | then |
|---|---|
| a pod loses its machine, as cheap machines can be taken away at any time | its batch is started again, and that is not counted against it |
| a pod fails for a reason that can pass, such as a storage that did not answer | its batch is tried again, a limited number of times |
| a pod fails for a reason that stays, such as a fault in the code or in the data | its batch is not tried again, and stands out in the Job |
| a batch is started again | chunks that are built already are left out; meshes are made again, and come out the same |
| the finished graph fails its check | the top layer's Job can be started again: it runs the check alone |

### What always holds
| what always holds | why |
|---|---|
| a layer starts when the one below it is done | it is made of that one |
| one pod builds a chunk at a time: it holds the chunk locked, and keeps saying that it lives | a chunk built by two would have every node twice |
| a pod that was thought dead cannot end a chunk another one has taken over | the lock carries the mark of the one who holds it |
| meshing needs no lock | a chunk meshed twice gives the same files |

### What to read next
- [Building a graph](../ingest/README.md) and [meshes](../meshing/README.md): what a pod does with a chunk.
- [`CLAUDE.md`](CLAUDE.md): for a change to this code, where each part is.
