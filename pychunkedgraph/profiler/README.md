# Timing edits

[What is this](#what-is-this) · [What lives here](#what-lives-here) · [What always holds](#what-always-holds) · [How is it read](#how-is-it-read)

### What is this
- A slow edit leaves a timeline: what it did from the request's arrival to its answer, and how long each step took.
- It is there to find what makes edits slow, so an edit that is quick leaves nothing.
- `PCG_PROFILER_ENABLED=0` on the server turns it off; it is on unless set so.

### What lives here
| module | holds |
|---|---|
| `spans.py` | `SPANS`, the one table of what is timed and under which name |
| `timeline.py` | an edit's timeline, from the request that opens it to the file it is kept in, and the reports made of many |
| `main.py`, `hierarchical.py` | the nested timing of blocks, for an edit and for any other code |
| `store.py` | the folder, beside the graph's meshes, that keeps timelines and the dumps of failed edits |

### What always holds
| what always holds | why | kept by |
|---|---|---|
| no answer waits for its timeline | the person who edits gets nothing from it | a request hands it to the one thread that writes them, `timeline.py` |
| only an edit slower than 3 seconds leaves one, and none that was slow for its locks alone | one that was only kept waiting says nothing of what is slow | `SLOW_S` and `locked_out` in `timeline.py` |
| the code that is timed says nothing of it | what is timed changes without a change to that code | `SPANS` in `spans.py`, which wraps each function from outside |
| a row of the table that names no function turns timelines off for the server, with one error in its log | sums with a step missing would point at the wrong one | `init_app` in `timeline.py` |
| timing changes and fails nothing: a span that breaks is left out, with a warning | an edit matters more than its times | `timed` in `spans.py` |
| a file that cannot be written or read is a warning and no error | nothing kept here is needed to serve a graph | `best_effort` in `store.py` |

### How is it read
- `timeline.stored(cg, "2026-01-31")` reads the timelines of a day, and `timeline.report(...)` prints their percentiles, for each kind of edit.
