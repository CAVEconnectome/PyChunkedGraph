# PyChunkedGraph

[![Tests](https://github.com/CAVEconnectome/PyChunkedGraph/actions/workflows/main.yml/badge.svg?branch=pcgv3)](https://github.com/CAVEconnectome/PyChunkedGraph/actions/workflows/main.yml)
[![codecov](https://codecov.io/gh/CAVEconnectome/PyChunkedGraph/branch/pcgv3/graph/badge.svg)](https://codecov.io/gh/CAVEconnectome/PyChunkedGraph)

PyChunkedGraph lets many people correct one segmentation of a large image volume at the same time. It is the server behind FlyWire and other places where the wiring of brains is proofread.

[What does it do](#what-does-it-do) · [How does it work](#how-does-it-work) · [Which version is this](#which-version-is-this) · [How is it started](#how-is-it-started) · [How is it used](#how-is-it-used) · [How is a version released](#how-is-a-version-released) · [Where to get help](#where-to-get-help) · [How is it cited](#how-is-it-cited)

### What does it do
- A computer cuts an image of brain tissue into cells, and makes mistakes: two cells joined, or one in several parts. PyChunkedGraph keeps the result in a form people can correct.
- A person clicks two points and joins what lies there, or parts it. Everyone else sees the correction as soon as it is made, about a second later, also in a cell with millions of parts.
- Nothing is lost: the segmentation can be looked at as it was at any time, and every correction can be taken back.

### How does it work
- The volume is divided into boxes, the chunks. Each object is a tree: the parts of it in each chunk at the bottom, joined into larger parts over larger boxes, up to one root that stands for the whole object.
- A correction changes one path of that tree, from the place of the click to the root. That is why it is quick however large the object is.
- The trees are kept in a table of Google Bigtable or HBase, the segmentation and the meshes in a bucket.

| to learn more about | read |
|---|---|
| the graph | [pychunkedgraph/graph](pychunkedgraph/graph/README.md) |
| corrections, step by step | [pychunkedgraph/graph/edits](pychunkedgraph/graph/edits/README.md) |
| two people at one object | [pychunkedgraph/graph/waiting_edits](pychunkedgraph/graph/waiting_edits/README.md) |
| how a graph is built | [pychunkedgraph/ingest](pychunkedgraph/ingest/README.md) |
| meshes | [pychunkedgraph/meshing](pychunkedgraph/meshing/README.md) |
| everything else | [docs](docs/Readme.md) |

### Which version is this
| version | branch | what for |
|---|---|---|
| 3 | `pcgv3`, this one | new graphs, on Bigtable or HBase; supervoxels can be cut, and graphs forked |
| 2 | `main` | graphs built by version 2 |
| 1 | `pcgv1` | the first one, described in the FlyWire paper |

- A graph remembers the version it was built with, and a server only opens graphs of its own major version.

### How is it started
It needs a table to keep graphs in, and reads where that is from the environment:

| variable | meaning |
|---|---|
| `BIGTABLE_PROJECT`, `BIGTABLE_INSTANCE` | the Google Cloud project and the Bigtable instance |
| `GOOGLE_APPLICATION_CREDENTIALS` | the file with the key to them |
| `PCG_BACKEND_TYPE=hbase`, `HBASE_REST_URL` | for HBase in place of Bigtable |

On your own machine, with [conda](https://conda-forge.org/download/), as one of its libraries is not on PyPI:

```
conda env create -f requirements.yml
conda activate pychunkedgraph
python run_dev.py 4000 http
```

- On a cluster it runs as the image `caveconnectome/pychunkedgraph` from Docker Hub, by the [Helm charts of CAVE](https://github.com/CAVEconnectome/cave-helm-charts).
- To build a graph, see [building and meshing a graph on Kubernetes](pychunkedgraph/pipeline/README.md).

### How is it used
- **In a viewer.** [Neuroglancer](https://github.com/google/neuroglancer) shows a graph and edits it, by a source that starts with `graphene://`.
- **From Python**, over the network with [CAVEclient](https://github.com/CAVEconnectome/CAVEclient) or [CloudVolume](https://github.com/seung-lab/cloud-volume), or beside the table:

```python
from pychunkedgraph.graph import ChunkedGraph

cg = ChunkedGraph(graph_id="my_table")
cg.get_root(supervoxel_id)
```

### How is a version released
- On GitHub: Actions → **publish release** → **Run workflow**, from the branch of the version, with the part of the number to raise. [The workflows](.github/workflows/README.md) says what it does, and how to try it without writing anything.
- Every tag builds an image.

### Where to get help
- Ask in an [issue](https://github.com/CAVEconnectome/PyChunkedGraph/issues). The project is kept up by the people of [CAVE](https://github.com/CAVEconnectome).
- To change something, open a pull request into the branch of the version. [The tests](pychunkedgraph/tests/README.md) says how they are run.

### How is it cited
Please cite the FlyWire paper, [FlyWire: Online community for whole-brain connectomics](https://www.nature.com/articles/s41592-021-01330-0), which describes version 1:

```
@article{FlyWire2021,
  doi = {10.1038/s41592-021-01330-0},
  url = {https://doi.org/10.1038/s41592-021-01330-0},
  year = {2021},
  month = dec,
  publisher = {Springer Science and Business Media {LLC}},
  volume = {19},
  number = {1},
  pages = {119--128},
  author = {Sven Dorkenwald and Claire E. McKellar and Thomas Macrina and Nico Kemnitz and Kisuk Lee and Ran Lu and Jingpeng Wu and Sergiy Popovych and Eric Mitchell and Barak Nehoran and Zhen Jia and J. Alexander Bae and Shang Mu and Dodam Ih and Manuel Castro and Oluwaseun Ogedengbe and Akhilesh Halageri and Kai Kuehner and Amy R. Sterling and Zoe Ashwood and Jonathan Zung and Derrick Brittain and Forrest Collman and Casey Schneider-Mizell and Chris Jordan and William Silversmith and Christa Baker and David Deutsch and Lucas Encarnacion-Rivera and Sandeep Kumar and Austin Burke and Doug Bland and Jay Gager and James Hebditch and Selden Koolman and Merlin Moore and Sarah Morejohn and Ben Silverman and Kyle Willie and Ryan Willie and Szi-chieh Yu and Mala Murthy and H. Sebastian Seung},
  title = {{FlyWire}: online community for whole-brain connectomics},
  journal = {Nature Methods}
}
```
