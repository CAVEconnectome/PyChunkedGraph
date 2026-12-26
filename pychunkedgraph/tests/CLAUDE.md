# The tests: the details

[How to use this file](#how-to-use-this-file) · [What keeps each rule](#what-keeps-each-rule) · [What must a new test keep](#what-must-a-new-test-keep)

### How to use this file
- `README.md` beside it tells people how the tests are run and written; this file holds what keeps their rules. A change to a rule is made in both.

### What keeps each rule
| rule | kept by |
|---|---|
| no test reaches a network | `data_folder` in `conftest.py`, the run's own folder for every file of a graph; the container of the GitHub jobs, which has no network |
| a graph a test asks for again is copied, not built again | `build_graph` in `helpers.py`, which keeps the rows its first build wrote; `test_helpers.py` compares a copy with a build, cell by cell |
| every run builds each of its graphs once, by the code of the ingest | the same |
| each test has a table of its own, deleted after it | `gen_graph` in `conftest.py` |
| a sweep over many cases is several tests, each of some of them | `SHARES` in `graph/edits/test_dead_edits.py` |
| the parts GitHub runs are every test, once, on every storage | `part_of` in `conftest.py`, held by `test_backend_selection.py` |

### What must a new test keep
- A whole run is judged by its time as well as its result: whoever adds tests says how long the run took before and after.
- A lock lasts in the tests as long as on a server. A test of a lock that runs out asks for a short one, `lease` in `graph/waiting_edits/helpers.py`.
- A test that looks for threads or processes looks only for those it started: others run beside it.
