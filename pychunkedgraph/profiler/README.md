# Why was an edit slow

[What is this for](#what-is-this-for) · [Which edits leave a timeline](#which-edits-leave-a-timeline) · [What does a timeline say](#what-does-a-timeline-say) · [How is it read](#how-is-it-read) · [What always holds](#what-always-holds) · [How is it turned off](#how-is-it-turned-off) · [What to read next](#what-to-read-next)

### What is this for
- Most edits are quick, and a few take many seconds. To make those faster, somebody has to know where their time went.
- So a slow edit leaves a timeline: every step it took, from the moment the request arrived to its answer, and how long each lasted.

### Which edits leave a timeline
| edit | leaves one |
|---|---|
| one that took more than 3 seconds | yes, whether it was made or failed |
| a quicker one | no: there is nothing to find in it |
| one refused because somebody else held its object | no: it only waited |

### What does a timeline say
- Steps lie within steps: the edit holds its check, the check holds its reads. So a slow step can be followed down to what made it slow.
- For each step, how often it ran, how long it took in all, and for the larger ones how much memory.

| the edit's time goes to | the names of its steps |
|---|---|
| finding the supervoxels and the objects | `sv_lookup`, `root_ids` |
| locking the objects, or waiting for them | `lock`, `wait` |
| finding a split's cut | `multicut` |
| building the new tree | `l2_add`, `l2_remove`, `rebuild` |
| checking it | `gate` |
| mending damage | `repair` |
| writing it | `write` |

### How is it read
Timelines are kept by day, in a folder beside the graph's meshes. From Python:

```python
from pychunkedgraph.graph import ChunkedGraph
from pychunkedgraph.profiler import timeline

cg = ChunkedGraph(graph_id="my_table")
timeline.report(timeline.stored(cg, "2026-01-31"))
```

- That prints one table for merges, one for splits, and so on, with how long each step took in the middle case and in the slowest ones. Edits that failed have tables of their own.

### What always holds
| what always holds | why |
|---|---|
| no answer waits for its timeline | the person who edits gets nothing from it |
| timing changes nothing and fails nothing: a step that cannot be timed is left out | an edit matters more than its times |
| the code that is timed knows nothing of it | what is timed can change without a change to that code |
| when one step on the list no longer exists, no timeline is kept at all, and the server's log says so | sums with a step missing would point at the wrong one |

### How is it turned off
- `PCG_PROFILER_ENABLED=0` on the server. It is on unless set so.

### What to read next
- [Edits](../graph/edits/README.md): what the steps are for.
- [`CLAUDE.md`](CLAUDE.md): for a change to this code or to what is timed.
