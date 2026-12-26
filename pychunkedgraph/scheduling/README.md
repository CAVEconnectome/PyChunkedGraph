# Sharing work out evenly

[What is this for](#what-is-this-for) · [How is work shared out](#how-is-work-shared-out) · [How is it used](#how-is-it-used) · [What to read next](#what-to-read-next)

### What is this for
- Much of a graph's work comes in pieces of very different size. Most objects are small, and a few are thousands of times larger.
- Shared out by number, one worker gets a giant and the others finish early and wait for it. Shared out by cost, all end at about the same time.
- It only decides which pieces go together. Starting workers, handing out the shares and collecting what comes back differ from use to use, and are up to whoever uses it.

### How is work shared out
1. Each piece is given a weight, a cheap guess of what it costs, such as how many parts an object has.
2. The pieces are sorted, the heaviest first.
3. Each goes to the share that is lightest so far.

```
weights 9 3 3 2 2 1, in two shares

by number     9 3 3 = 15      2 2 1 = 5       the first worker decides when all are done
by weight     9 1   = 10      3 3 2 2 = 10    both are done together
```

- A piece larger than all others gets a share of its own, and that share is handed out first.
- The longest share is at most a third longer than the best possible one, and in practice much closer.

### How is it used
```python
from pychunkedgraph.scheduling import WorkItem, lpt_partition, n_bins_for

items = [WorkItem(payload=obj, weight=cost(obj)) for obj in work]
for share in lpt_partition(items, n_bins_for(len(items), target_per_bin=32)):
    dispatch([item.payload for item in share])
```

- `payload` is anything; it is handed back as it came. `weight` is only compared.

### What to read next
- [Stitching meshes](../meshing/stitch/README.md) shares its objects out this way.
