# Where a graph's meshes are kept

[What is this for](#what-is-this-for) · [Which kinds of meshes are there](#which-kinds-of-meshes-are-there) · [What happens when a graph is copied](#what-happens-when-a-graph-is-copied) · [How does a viewer learn where they are](#how-does-a-viewer-learn-where-they-are) · [What can be set](#what-can-be-set) · [What always holds](#what-always-holds) · [What to read next](#what-to-read-next)

### What is this for
- [Meshes](../README.md) are files in a bucket. Workers write them, the server lists them, and viewers fetch them, and all must agree on where they are.
- It is not always beside the segmentation. The segmentation can move to another bucket, one that is cheaper to read from, while the meshes stay where they are.
- So each graph has the places of its meshes written down in its settings, and everyone asks there.

### Which kinds of meshes are there
| kind | made | kept | belongs to |
|---|---|---|---|
| initial | once, after the graph was built | many in one file, as there are so many | every graph of that segmentation |
| dynamic | after each edit, for its new nodes | one file for each node | one graph alone |

- Two graphs of one segmentation start from the same objects, so they share the initial meshes. Their edits differ, and so do their dynamic meshes: each writes to a folder with its own name, `dynamic_<graph ID>`.

### What happens when a graph is copied
- A copy has all the edits its source had by then, and needs their meshes. They are not copied. The copy remembers the source's folder and reads from it.
- From then on both are edited, each into its own folder:

```
source   ──edit──edit──edit──●──edit──edit        writes dynamic_source
                             │ copied here
copy                         └────edit──edit      writes dynamic_copy,
                                                  reads both
```

- The copy takes from the source's folder only nodes made before the copying. A node made there later can have the same ID as one of the copy's own, and is another one.

### How does a viewer learn where they are
| the meshes are | a viewer that knows version 2 of the manifest | an older one |
|---|---|---|
| in the usual folder beside the segmentation | gets full addresses | gets names, and finds them there |
| anywhere else, or in more than one folder | gets full addresses | is refused, as it would look in the wrong place |

- A viewer asks for version 2 by the header `Accept: application/x.cave;manifest_version=2`.

### What can be set
In the graph's settings, under `mesh`:

| setting | meaning |
|---|---|
| `dir` | the folder for meshes, beside the segmentation; a graph without it has none |
| `initial_mesh_dir` | where the initial meshes are; `initial` unless set |
| `dynamic_mesh_dir` | where the dynamic ones are |
| `max_layer` | the highest layer that has pieces of its own |
| `mip`, `max_error` | how fine the voxels are that a mesh is made from, and how much it may be simplified |

- `initial_mesh_dir` and `dynamic_mesh_dir` are a name, for a folder within `dir`, or a full address such as `gs://bucket/folder`, for any other place.
- [The setup of a graph's meshes](../../pipeline/README.md#how-is-it-started) writes them. It can be run again: settings it does not make itself stay as they are.

### What always holds
| what always holds | why |
|---|---|
| the settings of the graph are the only place that says where its meshes are | a second one could say otherwise |
| no graph writes into another's folder | two graphs can give one ID to two nodes |
| when the segmentation moves, the meshes' places are first written down in full | a name alone would then mean another folder |
| a viewer that cannot reach the meshes is refused | an object without its mesh looks like an object that is not there |

### What to read next
- [Meshes](../README.md): how they are made.
- [`CLAUDE.md`](CLAUDE.md): for a change to this code, what it offers and every setting in full.
