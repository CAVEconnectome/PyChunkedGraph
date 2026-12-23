# Upgrade module: the details

[What does the upgrade do](#what-does-the-upgrade-do) · [Why did version 2 need a search](#why-did-version-2-need-a-search) · [How is a replaced partner found now](#how-is-a-replaced-partner-found-now) · [What is still open](#what-is-still-open)

### What does the upgrade do
- It converts a graph stored in version 2's layout to version 3's, writing into the same table.
- Version 3 stores each node's cx edges in its own row, per layer, at each time they changed; version 2 stores supervoxel pairs only on level 2 nodes.
- `atomic_layer.py` writes each level 2 node's cx edges at every past time stamp from the supervoxel pairs stored with it.
- `parent_layer.py` then works up a layer at a time: `update_cross_edges` takes a node's cx edges at each time stamp and swaps each partner a later edit replaced for its replacement at that time.

### Why did version 2 need a search
- Version 2 computes a node's cx edges above level 2 on each read, lifting the supervoxel pairs of its level 2 descendants, in `ChunkedGraph.get_cross_chunk_edges`.
- For speed it reads only the descendants in chunks along the node's chunk faces, in its own `_get_bounding_l2_children`, which this version has not, taking every other descendant's edges as inside the chunk.
- That holds for real edges, which join touching supervoxels.
- A fake edge a user's merge adds can join supervoxels several level 2 chunks apart, so its end can lie off those faces: both level 2 nodes store it, and no layer above reads it.
- So the upgrade's old stale step searched the chunks near a replaced partner, widened up to 3 chunks, and last read the stored supervoxel pairs.
- This miss is the main reason version 3 stores each node's own cx edges.

### How is a replaced partner found now
- From the cx edges of the node's children at that time stamp, which the layer below wrote earlier in the same upgrade.
- For a level 2 partner, from the supervoxel pairs stored with the node: `update_cross_edges` passes `atomic_cross_edges_stored=True`, one read.
- Neither depends on chunk distance, so a fake edge any number of chunks away is found with no search.
- A partner nothing replaces logs `Edge not found`, and the node is written without it; the old search's `assert` stopped the task there.
- A node none of whose children holds an edge at that layer still stops the task.

### What is still open
- This code has run only in unit tests, in `tests/graph/test_stale_edges.py`; no real version 2 graph has been upgraded with it.
- A version 2 edit grouped parents through the same shortcut, so a version 2 tree may never have joined two sides a fake edge joins.
  - The upgrade keeps that hierarchy and writes cx edges from the pairs, so such a tree would hold a cx edge its parents do not reflect.
  - Unchecked: whether such trees exist; version 3's gate would judge one damaged at its next edit.
- Whether a partner nothing replaces should stop the task, as before, or be logged and left out, as now.
