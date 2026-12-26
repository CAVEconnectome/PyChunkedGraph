# Stitching meshes

[What is this for](#what-is-this-for) · [How is a box stitched](#how-is-a-box-stitched) · [Why is it built this way](#why-is-it-built-this-way) · [Where does the time go](#where-does-the-time-go) · [How much memory does it take](#how-much-memory-does-it-take) · [What can be set](#what-can-be-set) · [What always holds](#what-always-holds) · [What to read next](#what-to-read-next)

### What is this for
- [Meshes](../README.md) are made chunk by chunk. For each larger box above, the pieces of an object that meet there are joined into one, so a viewer has fewer files to fetch.
- A box near the top of a large volume holds tens of thousands of objects, and a few of them are giants. This stitches one such box with many processes at once.
- It gives the same meshes one process alone would give. That comes first, and speed second.

### How is a box stitched
1. The objects that have more than one piece in the box are listed.
2. They are [shared out by size](../../scheduling/README.md), so that no process sits on a giant while the others wait. The largest one is started first, and goes alone.
3. Each process fetches the pieces of its objects, and only those, straight out of the large files they lie in.
4. It brings the pieces to one grid, joins them where they meet, and compresses the result.
5. All results are put into one file for the box, and that is uploaded.

- A process fetches the pieces of its next objects while it stitches the present ones: one waits for the network, the other for the processor.

### Why is it built this way
| choice | why |
|---|---|
| objects are shared out by size, not by number | a giant costs thousands of times what a small object does |
| a process fetches single pieces, never whole files | whole files would take many times the memory |
| each process opens its own connections to storage | one opened before the process was split off cannot be used after, and would end it |
| the file is uploaded in parts so large that one last call joins them | storage refuses that call when many machines make it at once, and each refusal would lose the box |

### Where does the time go
Measured on a full box, with 16 processes:

| step | share of the work |
|---|---|
| compressing the results | 47% |
| unpacking the pieces | 29% |
| fetching them | 14% |
| joining them | 4% |
| bringing them to one grid | 2% |

- The processors are busy nearly all the time. What is left at the end is the one giant, whose mesh is compressed as a whole and cannot be shared out.

### How much memory does it take
- Up to about 40 GB at the worst, on a box with an object of 83 million points and 24 processes: every finished mesh is held until the file is put together.
- On a machine with less, fewer processes are the remedy.

### What can be set
- `PCG_N_PROCESSES`: how many processes it uses. [The pipeline](../../pipeline/README.md) sets it to the CPU a pod was given; a pod asked for its CPUs would name those of the whole machine.

### What always holds
| what always holds | why |
|---|---|
| the result is the mesh one process would give | what a viewer shows must not depend on how it was made |
| each object is stitched once, by one process, from all its pieces | half a mesh looks like a mistake in the segmentation |
| a box can be stitched again at any time | a machine can stop halfway, and the new file takes the old one's place |

### What to read next
- [Meshes](../README.md): how the pieces are made, and why they fit.
- [`CLAUDE.md`](CLAUDE.md) and [`NOTES.md`](NOTES.md): for a change to this code, its measurements, and what is known to be hard.
