# The tests of edits: the details

[How to use this file](#how-to-use-this-file) · [What is covered](#what-is-covered) · [What is not covered yet](#what-is-not-covered-yet)

### How to use this file
- `README.md` beside it tells people what these tests prove; this file holds which case is covered where. A test that adds a case adds it here.
- Graphs are built by `build_graph`, or chunk by chunk where the rows a build writes are themselves the subject.
- That a refused edit leaves every stored row untouched is asserted by the context manager `assert_graph_unchanged`, for the refused merges, splits and mincuts below.

### What is covered
| operation | arrangements | accepted | refused, the graph unchanged |
|---|---|---|---|
| merge, `add_edges` | same chunk, neighbouring chunks, disconnected chunks, skip connection across layers | new shared parent; cross-chunk edge re-mapping; a hierarchy of several layers | already connected pair; self-loop; a node that is no supervoxel; indirect cycle |
| split, `remove_edges` | same chunk, neighbouring, disconnected; full circle and triple chain; components with skip connections | the components part; the state before is still readable at its time | an edge that does not exist; an edge across layers or to a node that is no supervoxel |
| mincut | regular link, no link, link removed before, link that cannot be cut (`inf`) | source and sink parted by affinities | source and sink not connected; a cut that isolates; a cut against source and sink |
| multicut | cut with augmented paths over real supervoxel data | several sources and sinks | a supervoxel split that is needed is signalled |
| undo, redo | a split and a merge taken back | the state restored; chains resolved; leaves kept; edges checked again on undo | — |
| supervoxel split | over real watershed data | the split applied | — |
| merges and splits in a row at one node, `test_merge.py`, `test_random_edits.py` | nodes stacked over the one across, at layers where the edited side has none; random lines of parents over seven layers | each stands on what the last left in the cells across | — |
| any, of objects damage mixed up, `test_random_repairs.py` | random graphs: a part of one object taken by another, still listed by its own or not; a pair a split cut held across again | every object keeps the supervoxels it had, but for what was asked | — |
| merges made as one edit, `../waiting_edits/test_combined.py` | random graphs; a row of touching objects; one chunk | each activates what it does made after those before it; each keeps its log row, its place in the history and its undo; undone and redone whole; finished whole after its process died | damage met; its locks lost before its write |
| any, its process dying in its write, `test_dead_edits.py` | an object over four chunks; random graphs, sound and damaged | finished by the next edit after any number of its rows landed, also after a try at it that died too | while its process may live; with the gate off; one that ever split supervoxels; once an edit changed a half that opened alone |

### What is not covered yet
- That no refused edit writes a log row that reads as a success: two refusals warn, in place of an assertion that the graph is unchanged.
- Edits on a graph whose segmentation is in OCDBT, but for the supervoxel split itself.
- One multicut scenario skips itself on a graph that is too small.
