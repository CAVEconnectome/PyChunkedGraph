# The tests

[What are they for](#what-are-they-for) · [How are they run](#how-are-they-run) · [How is a test written](#how-is-a-test-written) · [What runs on GitHub](#what-runs-on-github) · [What always holds](#what-always-holds) · [What to read next](#what-to-read-next)

### What are they for
- A mistake in an edit damages a graph that people have worked on for years, and is found much later. So most tests make edits, on small graphs, and look at every row that comes of them.
- Nothing has to be set up: the tests start the storage they need themselves, an emulator of Bigtable or HBase on the same machine.

### How are they run
| command | what it runs |
|---|---|
| `pytest -n auto --dist worksteal` | every test, on Bigtable; about 4 minutes on eight processors |
| `PCG_TEST_BACKENDS=all pytest -n auto --dist worksteal` | every test, on each storage a graph can be kept in |
| `pytest pychunkedgraph/tests/graph/edits` | the tests in one folder; a file works the same |
| `pytest --testmon -n auto --dist worksteal` | the first time every test; after it those that a change since the last run can affect, and those that failed |

- `--testmon` needs `pip install pytest-testmon`. It does not see a change to a file that is no code; after one, run every test.

### How is a test written
```python
def test_a_merge_joins_two_objects(gen_graph):
    cg, sv = build_graph(
        gen_graph,
        n_layers=3,
        supervoxels={"a": SV(), "b": SV(x=1)},
        edges=[],
    )
    cg.add_edges("a user", [sv["a"], sv["b"]], affinities=[0.5])
    assert cg.get_root(sv["a"]) == cg.get_root(sv["b"])
```

- `supervoxels` names each supervoxel and says which chunk it lies in, and `edges` which of them are joined. The graph is built by the code that builds real ones.
- Ask for the same graph again and it is copied, so describe it afresh in each test.

### What runs on GitHub
- Every test, on each storage, at each push to a pull request into `main` or `pcgv3`, in about 5 minutes.
- Four jobs share them side by side, two for each storage. `PCG_TEST_PART=1/2` is what gives a job the first of every two tests.

### What always holds
| what always holds | why |
|---|---|
| no test reaches a network | a call that leaves the machine is slow, and slower still when it is refused |
| a graph a test asks for again is copied, not built again | many tests start from the same few graphs, and building one takes longer than most tests |
| every run builds each of its graphs once, by the code that builds real ones | that code is under test too, and a stored graph could be older than it |
| each test has a table of its own, deleted after it | no test meets what another left |
| a test over many cases is several tests, each of some of them | the workers of a run share it |

### What to read next
- [The tests of edits](graph/edits/README.md): what they prove, and how a random one is run again.
- [`CLAUDE.md`](CLAUDE.md): for a change to the tests' own helpers, what keeps each rule.
