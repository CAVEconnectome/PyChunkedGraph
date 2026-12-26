# Tests

[How are they run](#how-are-they-run) · [What always holds](#what-always-holds)

### How are they run
| command | what it runs |
|---|---|
| `pytest -n auto --dist worksteal` | every test, on an emulator of Bigtable |
| `PCG_TEST_BACKENDS=all pytest -n auto --dist worksteal` | every test, on each storage `kvdbclient` has |
| `pytest --testmon -n auto --dist worksteal` | the first time every test; after it those that a change since the last run can affect, and those that failed |

- CI runs every test on every storage: `PCG_TEST_PART=1/2` takes the first of every two tests, and each storage has a job for either half, all side by side.
- `--testmon` is of a package this one does not ask for, `pip install pytest-testmon`. It keeps what each test ran in `.testmondata`, and does not see a change to a file that is no code: after one, run every test.

### What always holds
| what always holds | why | kept by |
|---|---|---|
| no test reaches a network | a call that leaves the machine is slow, and slower still when it is refused | `data_folder` in `conftest.py`, the run's own folder for every file of a graph; CI's container, which has no network |
| a graph a test asks for again is copied, not built again | many tests start from the same few graphs, and building one takes longer than most tests | `build_graph` in `helpers.py`, which keeps the rows its first build wrote |
| every run builds each of its graphs once, by the code of the ingest | that code is under test too, and a stored graph could be older than it | the same |
| each test has a table of its own, deleted after it | no test meets what another left | `gen_graph` in `conftest.py` |
| a sweep over many cases is several tests, each of some of them | the workers of a run share it | `SHARES` in `graph/edits/test_dead_edits.py` |
