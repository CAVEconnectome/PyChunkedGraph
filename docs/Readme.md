# Docs

[Where to start](#where-to-start) · [What is in this folder](#what-is-in-this-folder)

### Where to start
| to learn | read |
|---|---|
| what PyChunkedGraph is, and how to run it | [the README of the repository](../README.md) |
| how a graph is kept, and how it is asked from Python | [the graph](../pychunkedgraph/graph/README.md) |
| how people change it | [edits](../pychunkedgraph/graph/edits/README.md), and [two people at one object](../pychunkedgraph/graph/waiting_edits/README.md) |
| how a graph is built from a segmentation | [building a graph](../pychunkedgraph/ingest/README.md), and [running that on Kubernetes](../pychunkedgraph/pipeline/README.md) |
| how objects get their surfaces | [meshes](../pychunkedgraph/meshing/README.md) |

### What is in this folder
| page | what it tells |
|---|---|
| [Preparing a segmentation](segmentation_preprocessing.md) | the form voxels, edges and their affinities have to have before a graph is built from them |
| [Files of edges](edges.md) | the format they are kept in, how to read one from Python, and the cache on a server's disk |
| [Edges and components](edges_and_components.md) | an earlier description of the same files, with an example |
| [Precomputed and OCDBT together](precomputed_ocdbt_hybrid.md) | a proposal, not built: to store only what edits change of a segmentation |
