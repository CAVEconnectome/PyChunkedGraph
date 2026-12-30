# Meshes

[What is this for](#what-is-this-for) · [Which words mean what](#which-words-mean-what) · [How is a mesh made](#how-is-a-mesh-made) · [What happens after an edit](#what-happens-after-an-edit) · [What does a viewer fetch](#what-does-a-viewer-fetch) · [Why can two pieces not simply be joined](#why-can-two-pieces-not-simply-be-joined) · [How does one grid for all solve it](#how-does-one-grid-for-all-solve-it) · [How are the grid's numbers chosen](#how-are-the-grids-numbers-chosen) · [What always holds](#what-always-holds) · [What to read next](#what-to-read-next)

### What is this for
- A viewer shows an object as a surface in 3D, its mesh. Objects are large, and every edit changes some.
- So no mesh is made of a whole object. Each [node of its tree](../graph/README.md#how-is-an-object-kept) has a piece of its own, and an object's mesh is a set of pieces.
- After an edit only the new nodes need pieces. All others are used as they are.

### Which words mean what
| word | meaning |
|---|---|
| mesh | a surface made of triangles: a list of points, and which three make a triangle |
| piece | the mesh of one node: the part of an object's surface inside one box |
| to stitch | to join the pieces of neighbouring boxes into one, where they meet |
| manifest | the list of files a viewer has to fetch for one object |
| Draco | the compressed form a piece is stored in |

### How is a mesh made
1. The voxels of a chunk are read, and one row more on each far side, so that the pieces of two chunks meet.
2. Between the voxels of an object and the rest a surface is laid, by a method called marching cubes. The library [zmesh](https://github.com/seung-lab/zmesh) does it, and makes the surface simpler where that changes little.
3. The piece is compressed and stored under the ID of its node.
4. One layer up, the pieces of a node's children are stitched into one, and so on for as many layers as the graph is set to.

![Two adjacent chunks](meshing_diagrams/TwoAdjacentChunks.png)

- `ABFE` and `EFGH` are two chunks. `EFCD` is the row of voxels both use: for the first chunk, all of `ABCD` is meshed.

| when | what is meshed |
|---|---|
| once, after [the graph is built](../ingest/README.md) | every chunk, then every layer above |
| after an edit | the new nodes, by a worker that gets a message from the edit |

### What happens after an edit
1. The edit is answered, and sends a message that names its new nodes at the lowest layer.
2. A worker takes the message, meshes these nodes and stores their pieces. From here on a viewer can show the whole object, in many small pieces.
3. Layer by layer it stitches the nodes above them. The pieces the first meshing or another edit has made are fetched.

- Edits in quick succession are worked on side by side, by several workers, and more are started when messages pile up.
- So two workers can stitch the same node, each without the other's piece. Once its files are stored, a worker looks again: where a piece has come meanwhile it stitches what is above anew. The worker of the last piece comes after it, and finds everything.

### What does a viewer fetch
1. It asks the server for an object's manifest.
2. The server looks for the largest pieces there are. Where a node has none, it takes those of its children.
3. The viewer fetches the files of the list and draws them.

- Just after an edit the largest pieces are not made yet, so the object comes in more and smaller ones, and a place can be missing until the worker is done.

### Why can two pieces not simply be joined
- Draco makes a piece small by moving each of its points to the nearest point of a grid. The grid lies in a cube around the chunk, and has a set number of points on each side.
- A chunk is seldom a cube. So the border between two chunks mostly does not lie on the grid, and the points on it are moved.
- Two neighbouring chunks have two grids. The same point of the border is moved to one place by the first and to another by the second, and the two pieces no longer fit.

![Unstable chunk boundary](meshing_diagrams/UnstableChunkBoundary.png)

- `ABFE` and `EFGH` are the chunks, `ABIJ` and `EFKL` the cubes around them. The border `EF` does not lie on the grid of `ABIJ`, and so ends up elsewhere than in `EFKL`.

### How does one grid for all solve it
- The points on a border are moved in any case. It is enough that both sides move them to the same place.
- So there is one grid over the whole volume for each layer, and the cube of every chunk starts on one of its points. Wherever two cubes meet, their grids are the same.

![Stable chunk boundary](meshing_diagrams/StableChunkBoundary.png)

- The side of a cube is 7 here and not 6. Draco divides it by a power of two, both ends counted: 8 points leave 7 steps, and with a side of 7 each step is a whole number.

### How are the grid's numbers chosen
1. The cube has to be at least as long as the longest side of a chunk of that layer.
2. A step has to be smaller than the shortest side of a voxel divided by the square root of 2, so that no detail of the surface is lost.
3. The number of steps is the smallest power of two, less one, that does both.
4. The cube is then made a little larger, until a step is a whole number of nanometres.

### What always holds
| what always holds | why |
|---|---|
| a mesh shows all of its object and nothing else, whatever it takes to make it so: right comes before fast | people decide by what they see, and a part that is missing looks like a hole or a cut |
| neighbouring pieces have the same points on their common border | otherwise the object has cracks, and nothing can be stitched |
| a node's piece, once it is whole, never changes | a node never changes; an edit makes new ones |
| a piece is found by the ID of its node | a viewer keeps the pieces it has fetched, and after an edit fetches only the new ones |

### What to read next
- [Where a graph's meshes are kept](mesh_meta/README.md), and how they stay in place when the segmentation moves.
- [Stitching meshes](stitch/README.md): how a box with giants in it is done by many processes.
- [Meshing a graph on Kubernetes](../pipeline/README.md): how it is run for a whole volume.
- [`CLAUDE.md`](CLAUDE.md): for a change to this code, where each part is; [the names in a manifest](manifest/sharded_format.md).
