# Profiler package: the details

[How to use this file](#how-to-use-this-file) · [What lives here](#what-lives-here) · [What keeps each rule](#what-keeps-each-rule)

### How to use this file
- `README.md` beside it tells people what a timeline is and how it is read; this file holds where each part is and what keeps each rule. A change to a rule is made in both.
- A function that `SPANS` names and that moves or is renamed is renamed there in the same change.

### What lives here
| module | holds |
|---|---|
| `spans.py` | `SPANS`, the one table of what is timed and under which name |
| `timeline.py` | an edit's timeline, from the request that opens it to the file it is kept in, and the reports made of many |
| `main.py`, `hierarchical.py` | the nested timing of blocks, for an edit and for any other code |
| `store.py` | the folder, beside the graph's meshes, that keeps timelines and the dumps of failed edits |

### What keeps each rule
| rule | kept by |
|---|---|
| no answer waits for its timeline | a request hands it to the one thread that writes them, `timeline.py` |
| only an edit slower than 3 seconds leaves one, and none that was refused its locks | `SLOW_S` and `locked_out` in `timeline.py` |
| the code that is timed says nothing of it | `SPANS` in `spans.py`, which wraps each function from outside |
| a row of the table that names no function turns timelines off for the server, with one error in its log | `init_app` in `timeline.py` |
| timing changes and fails nothing: a span that breaks is left out, with a warning | `timed` in `spans.py` |
| a file that cannot be written or read is a warning and no error | `best_effort` in `store.py` |
