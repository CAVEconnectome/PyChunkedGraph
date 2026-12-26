# The tests of edits

[What do they prove](#what-do-they-prove) · [Which kinds are there](#which-kinds-are-there) · [What do the random ones do](#what-do-the-random-ones-do) · [How is a failed random test run again](#how-is-a-failed-random-test-run-again) · [What to read next](#what-to-read-next)

### What do they prove
- That [an edit](../../../graph/edits/README.md) does what it was asked and nothing else: a merge joins two objects, a split parts one, and an undo or a redo gives back what was there.
- That it leaves a tree without contradictions, however the objects lie in the volume.
- That an edit which is refused leaves every stored row as it was.
- That an edit whose server stopped is finished by the next one, whatever it had written by then.

### Which kinds are there
| kind | what it does |
|---|---|
| a small graph, one edit | two to six supervoxels in a chosen arrangement; every row that comes of the edit is known beforehand |
| edits in a row at one place | what one edit writes, the next has to read; a pair of edits can fail where each alone does not |
| random edits | graphs, merges and splits drawn at random, a few on a damaged graph |
| an edit that dies | the write is cut off after each of its rows in turn, and the next edit has to finish it |

### What do the random ones do
1. They draw a graph: which supervoxels there are, where they lie, and which are joined.
2. They make one edit after another on it, and keep a list of their own of which supervoxels belong together, by what each edit was asked.
3. After each edit they compare: the objects of the graph have to be those of the list, and every tree sound.

- The list is kept without the graph's own code, so a mistake there cannot hide itself.

### How is a failed random test run again
- The number in its name is the seed everything was drawn from. The same test draws the same graph and the same edits every time:

```
pytest "pychunkedgraph/tests/graph/edits/test_random_edits.py" -k "bigtable-12"
```

### What to read next
- [The tests](../../README.md): how all of them are run, and how one is written.
- [`CLAUDE.md`](CLAUDE.md): which case is covered where, and which is not yet.
