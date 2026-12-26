# Repairing a damaged tree

[What is this](#what-is-this) · [Which words mean what](#which-words-mean-what) · [What always holds](#what-always-holds) · [What does the gate check](#what-does-the-gate-check) · [Why must the gate be fast](#why-must-the-gate-be-fast) · [What can the gate still miss](#what-can-the-gate-still-miss) · [When does repair run](#when-does-repair-run) · [What does repair rest on](#what-does-repair-rest-on) · [Which cases are repaired](#which-cases-are-repaired) · [What is never repaired](#what-is-never-repaired) · [What does a root's flag say](#what-does-a-roots-flag-say) · [What does the log row say](#what-does-the-log-row-say) · [How long do they take](#how-long-do-they-take) · [What does turning them off do](#what-does-turning-them-off-do) · [Where are the details](#where-are-the-details)

### What is this
- An edit can meet a tree that was damaged before it: a link in the hierarchy that should not be there, or one that is missing.
- An edit's first run is strict: damage it meets fails that run, and nothing of it is written.
- An edit that can run again then judges the trees involved along its own path, and runs once more, the retry, which repairs the damage with the edit applied. Damage elsewhere in the object stays for the edit that meets it.
- The retry repairs in rounds, six at most: a repaired run that meets damage no round met yet is judged and repaired again, writing nothing in between.
- The retry is written once, after the round whose result the gate passes; any other outcome fails the edit, nothing of it written.
- Repair acts only on damage stored rows prove. One finding it cannot prove fails the edit with no repair, and the log row says what was found.
- Nothing scans for damage: an edit that fails is the detector, and a tree nobody edits stays as it is.
- One setting, `PCG_EDIT_GATE_ENABLED`, runs the gate and the repair, on unless set off; this page describes both with it on, but for [what turning them off does](#what-does-turning-them-off-do).

### Which words mean what
| word | meaning |
|---|---|
| new ID | a node the edit creates, one of `CreateParentNodes._new_ids_d` |
| old ID | a node a new ID replaces, a key of `CreateParentNodes._old_new_id_d`; the edit's old IDs run from each edited node up to its old root |
| new root, former root | a new ID at the top layer, and an old root it replaces, as the columns `FormerParent` and `NewParent` record |
| cx edge | one row of a node's `CrossChunkEdge` column at a layer: the node and one cx partner |
| partner, cx partner | the node at the other end of a cx edge; the neighbour rewrite, `_update_neighbor_cx_edges`, points a new ID's partners' own cx edges at the new ID |
| removed edges | the supervoxel pairs a split cuts |
| stale node | a node an earlier edit replaced, as `get_stale_nodes` finds it; a cx edge or child list may still name it until a later edit resolves it |
| stored parent | the node a node's own `Parent` cell holds |
| active pair | a supervoxel pair whose two ends share the node one layer above the pair's layer, as `active_pairs` reads it; what joins an object, wherever its parents are right |
| true pair | what joins an object where its parents can be wrong, as `still_edges` reads it: a supervoxel pair the ingest or a merge joined and no edit was asked to cut since, which the level 2 node over one of its ends holds in its cx edges yet |
| roots involved | the roots the edit locked, and the live root each finding's node climbs to, until no new root appears |
| sure finding | a finding that two stored rows contradicting each other, or a proof over supervoxel edges, makes certain |
| damaged node | a node of a sure finding inside the trees judged, which the retry replaces at its own layer |

### What always holds
| what always holds | why | kept by |
|---|---|---|
| what one object is, is told by the supervoxel pairs the ingest and merges joined and no edit was asked to cut since, never by the parents over them | a parent is what damage gets wrong, and nothing stored says which of two that contradict each other is the wrong one | `still_edges` in `history.py` |
| a repair acts on what stored rows or a proof make certain, and anything less ends the edit | a guess would add damage nobody sees | `sort_findings` in `judging.py` |
| each object keeps every part it had, but for what the edit was asked: no part stands alone after a repair, and none is left in another object | a tree can be sound and still hold the wrong parts | `_parted` in `rejoin.py`, and `false_joins` in `check.py` |
| a repair mends along the edit's own path alone | the edit pays for what it changes, and the next edit elsewhere finds the rest | `judge_involved` in `judging.py` |
| a repair writes over no tree it does not hold locked | another edit may be writing it | `GraphEditOperation._rerun` in `../../operation.py` |
| the gate asks nothing that no edit could get wrong | every check costs every edit | `check.py` and `writes.py` |
| an edit that meets no damage writes what it would without any of this | most edits meet none | its first run repairs nothing |

### What does the gate check
- Every edit but one in stitch mode passes a gate after its rebuild and before anything is written.
- The gate judges each edit as if it ran alone: two edits at once, a lost lock and a half-done write are the root lock's concern, not the gate's.
- It judges what `CreateParentNodes.run` does; the level 2 rebuild before `run` is not its to judge.
- The rows it judges are the cells `run` changed: each cell the edit holds that it did not hold, or held at another value, when `run` started.
- The gate reads storage as the edit first read it, through the edit's read cache, and as a retry's repair corrected it, and over it the edit's own cells.
- First the check of the tree under the new roots: the nodes on the edit's path and beside it whole, and of the rest the nodes near their chunk's faces, through which damage can reach the new nodes.
- Then the checks of the rows the edit writes, or should write, against storage and what the user asked:
  - the new IDs above level 2 list exactly the children the old IDs held, once each;
  - the former roots the lineage is written from are exactly the old roots the old IDs climb to;
  - a new ID's cx edges that `run` writes name no old ID, a new level 2 ID's included, and a partner's name an old ID only beside a new ID.
- In a retry those checks read storage as the repair corrected it, so they count a child the repair keeps with its live listing parent as that parent's, and owe a child it drops to no node that drops it.
- A retry passes two more checks: no level 2 node a replaced tree held is left in no live tree, and true pairs hold together the children of each node it made.
- A failure of either check sends the edit to the repair below. A finding of the checks of the rows judges that run's own result, so no repair acts on it: the stored nodes it holds lead the judging to the damage behind it.

### Why must the gate be fast
- The gate runs inside every edit request but stitch mode, so its time adds to every edit's time.
- Correctness comes first: it reads every row a check needs, and no check is skipped to save time; a row deep inside a chunk, which no edge carries to the new nodes, is not read.
- Speed comes second: its reads are batched, and its cost grows with the size of the objects an edit touches.
- `CLAUDE.md` holds what each part reads and the measured cost.

### What can the gate still miss
- Anything outside one edit's own rows: stitch mode, objects no edit touches, and cells written outside the edit's rows.
- A fault of the level 2 rebuild, which runs before `run`, in a cell `run` leaves as the rebuild wrote it; but a cx edge of a new level 2 node with no supervoxel edge behind it, which the rebuild itself refuses.
- A false cx edge between two nodes a plain edit keeps under one new parent: only a retry proves what holds those together.
- Facts storage never records: which edit wrote a cell.
- A partner's cx edges, which it checks less closely than a new ID's.
- A plain edit that leaves a level 2 node in no live tree: that check reads only a retry's record.
- The edge files, which every check takes as true.
- `CLAUDE.md` lists each case with the reason it passes.

### When does repair run
1. An edit's first run is strict. A first run that meets no damage is written, as always.
2. A first run that meets damage, where a split between points reads its box, in its rebuild, its own checks or the gate, fails, and nothing of it is written. The roots it locked are flagged invalid.
3. An edit that cannot run again fails there, with no retry: a dry run, which holds no lock, stitch mode, a multicut whose first run wrote its supervoxel split, and any edit with the gate and the repair off.
4. Otherwise the root locks are renewed, and the retry runs in rounds, six at most. Each round judges every tree involved along the edit's own nodes, the damage met so far, and whatever that leads to.
5. If any finding is not sure, or no finding is, the edit fails with no further repair, sure findings beside an unsure one included. What the first run's gate says of that run's own new nodes is no such finding: it goes with the run, and the gate judges the repaired one afresh.
6. Every root involved that the edit does not hold yet is locked in one acquisition, and one refused fails the edit. The trees are then judged again from storage, until each one judged is held: what was read before a lock can be half of another edit's write. A tree changed after the edit began fails it too, since its newer cells would hide the repair's; asked again, the edit can pass.
7. The round's run replaces each damaged node and rebuilds their ancestors with the edit applied, and the gate judges the result; the run writes nothing.
8. A run the gate passes is written as the edit.
9. A run that meets damage holding a stored node no earlier damage of its kind and layer held starts the next round with that damage added, when stored rows can prove that damage; damage only a run's result shows, such as a lost level 2 node, ends the rounds.
10. Any other failure, or one in the sixth round, writes nothing, and the edit's roots are flagged repair attempted.

### What does repair rest on
- Repair acts only on a sure finding: two stored rows contradict each other, or a proof over supervoxel edges settles it.
- Two stored rows contradict each other when:
  - a parent lists a node whose own parent cell holds another, or two parents list one node;
  - a child sits at or above its parent's layer, or outside its chunk;
  - a tree lists a level 2 node an edit has replaced;
  - a cx edge's two ends share no node one layer above its layer, so the edge or a parent over it is wrong;
  - a level 2 node's cx edge leads to a partner none of its own active supervoxel edges reaches.
- A cross chunk (cx) edge between two nodes stands for a supervoxel edge between the two parts of the object under them.
- When no supervoxel edge at all joins the two parts, the cx edge stands for nothing: the proof repair needs for a stale partner nothing replaces.
- A parent whose children's cx edges split them into groups is repaired only when no supervoxel edge joins any group to the rest.
  - One whose children are a single group once two nodes over the children of one are put together, and a replaced branch is dropped, is no finding: what parts them is, the cx edge, the child the two share or the replaced node.
- When any supervoxel edge joins them, or a read settles nothing, the finding is not sure and the edit fails with no repair.
- What belongs together is told by true pairs, never by the parents over their ends: a parent is what damage gets wrong, and which of two contradicting ones is the wrong one no row says.
  - The last word on a pair says whether it is an edge: the ingest's or a merge's, which joined it, or that of a split or an undo asked to cut it. Each is read where that one wrote it, in its cells or in the operation log, so no later damage changes it.
  - What a split gives a node it makes anew is no word: it gives each pair that reads active, by parents that can be wrong.
  - One end is enough to hold a pair, by the level 2 node over the other, one replaced since or a node above: a fault can lose the other half.
  - A pair both ends lost is not put back, as nothing says whether a fault lost it or a repair took it out.
  - When no record tells what an edit that changed a pair was asked, a cut and a loss look the same, and the edit fails with no repair.
- So a cx edge a true pair stands behind puts its two ends under one parent, in one object or in two: an old merge or split took a part of one object into another, and no one asked for it.
- Supervoxel edges are counted from the edge files, from earlier merges, and from the edit itself.
- A proof reads the edge files only where the two parts touch: an edge in an edge file always joins neighbouring chunks.
- Edges that earlier merges added can join parts far apart, so those are read for the whole part.
- A part of any size can be proved: nothing caps how much a proof reads, so a proof that meets a very large object can take long.
- A slow repair never writes over another edit: what it builds on is read with every root involved locked, and a tree another edit changed after this one began fails it, nothing written.

### Which cases are repaired
| case | what the edit meets | what repair does |
|---|---|---|
| a false cx edge | a cx edge to a node in another tree, to one its tree keeps under another node, to one another parent keeps, or that no active supervoxel edge backs | replaces each node the finding names; their new cx edges stand on true pairs alone |
| a stale partner nothing replaces | a cx edge to a node an edit replaced, with no successor, and no supervoxel edge joins the two | the same, once proved |
| a false cx edge the far side does not hold | the edit makes the node at the edge's far end anew, and that node is given an edge none of its own children holds | replaces the lowest node the edge stands on: at level 2 once no supervoxel edge of its leads there, above once no true pair joins the two sides |
| a false cx edge between two nodes the edit keeps | the two are children of one node the repair made, and nothing else joins them | the same: each comes out under a parent of its own |
| a stale level 2 node | a tree still lists a level 2 node an edit replaced, beside those now over its supervoxels; a split between points works its cut out past it | drops it, with any node above it left with no child, when live trees hold all its supervoxels under other nodes; else replaces it over those no live tree holds |
| two nodes over the children of one | an edit made a node over some of another's children and left the other in its tree, or gave some of them to another object, so a true cx edge joins children two parents hold | the one with more children takes the other's, and so do the nodes the two hang from, up to the root, a lower parent taking the child of a higher; the emptied one is dropped, and a cx edge holding it is resolved as one to any replaced node |
| an edge an earlier edit left out | a level 2 node the edit makes anew lost an edge that the node across still holds, by the node it took the place of | the parents over the two ends are put together as above, and both ends hold the edge again |
| a child two parents list | a node a parent lists while its own parent cell holds another | a true cx edge says whose it is, as above; with none, when its stored parent sits under a live root, the listing parent is replaced without it; otherwise it stays with its one live listing parent |
| a sibling another parent keeps | the edit's grouping meets a child of an old ID that another parent holds | as a child two parents list |
| a misplaced child | a child at or above its parent's layer, or outside its chunk | each node listing it is replaced without it |
| a parent whose children fall apart | a parent whose children's cx edges make several groups, no supervoxel edge joining them | its children are replaced in its place, and the rebuild regroups them |

- Each damaged level 2 node gets a new ID over its supervoxels. A damaged node above gives way to the new nodes its cx edges group the children it keeps into, as the edit's own old nodes do.
  - A new node over kept children alone has no new level 2 node under it, so the edit's `new_lvl2_ids` also holds one it kept there: the mesh worker climbs from that list alone.
- The edit's own rebuild rebuilds only the damaged nodes and their ancestors; every other node keeps its ID.
- A new level 2 node's cx edges come from its supervoxels' true pairs and the edit's added ones, less those it cuts, so a pair an earlier split cut stays cut.
  - A node the repair keeps goes on holding what it held. That can be a pair cut in an object that stayed whole, whose ends share their parents still, as after any edit; it holds no two parts of a new node together.
  - One whose other end is in no live object joins nothing: that end's own cells keep it for the edit that finds where it belongs.
- A node left with no child is dropped from each node listing it.
- A repaired split cuts its pairs and asks no more, as any split does: its object stays whole while other edges join the two sides.
- A repair may make several roots of several, or one of several, and the lineage holds each new root's former roots: those that listed what is under it now.
  - A repaired merge gives its own object's root first, since a viewer shows the first alone.

### What is never repaired
| case | why |
|---|---|
| a stale partner a supervoxel edge still joins, or one a read cannot settle | the edge may be real, and nothing stored says it is false |
| a parent whose children's groups a supervoxel edge joins | the groups may belong together |
| a child two live parents list while its own parent cell holds a node under no live root | nothing stored says which live tree holds it |
| a repair that would leave a root with no child | nothing stored says the object ends |
| what the checks of the rows find, a failed check of the new nodes, cx edges a new node does not lift, and a new node or root the lineage misses | each judges the run's own result, which goes with the run; the stored damage behind it is repaired when the judging finds it and is sure |
| a lost level 2 node | it judges the retry's own result, which then fails |
| a node of an object another edit is writing, or finished writing while the repair read it, that the repair would take for one of no live tree | storage does not say yet which object holds it; the edit fails, and asked again it can pass |
| a split between points that only another object's supervoxels join in its box | its object has nothing there to cut |
| any sure finding beside one not sure | one unsure finding fails the whole edit |
| anything in stitch mode, a dry run, or a multicut whose split is written | the edit cannot run again |
| the finishing of an edit whose process died in its write, on a tree that write did not leave locked | another edit may be on it: the finishing holds only what the dead edit's write locked for good |

### What does a root's flag say
| flag | meaning |
|---|---|
| none | no edit ever met damage under this root |
| 1, invalid | an edit's first run met damage under it, and no retry ran: the edit could not run again, a finding was not sure, a lock could not be renewed or taken, or the request stopped before its end |
| 2, repaired | a retry was written and replaced this root |
| 3, repair attempted | the retry ran, in one round or more, and failed: nothing of it is written, and the damage stands |

### What does the log row say
- After a retry that passed: what the first run met, and the roots the last round's repair made.
- After an edit that failed with no retry: what the first run met, that no repair ran, and the failure.
- After a retry that failed: what the first run met, the roots the last round's repair had made, none of them written, and the failure.
- After a failure: each finding of the failure, and each of its nodes under a root that is not the edit's.
- Each list shows ten ids at most beside their count.

### How long do they take
- An edit's log row holds the time of each beside the edit's own, `duration_ms`, in whole milliseconds, whether the edit succeeded or its row reads as failed:

| cell | attribute | what it times | when the row has it |
|---|---|---|---|
| `gate_ms` | `OperationLogs.GateDuration` | the gate of the first run, whether it passed or found damage, with what of it ran beside the rebuild | the first run reached its gate |
| `repair_ms` | `OperationLogs.RepairDuration` | the repair, from the first run's damage to the last round's end or the failure: the marks, the judging, the locks, and each round with its own gate | the edit met damage and could run again |

- The two never overlap: the gate of a round counts in `repair_ms` alone.
- An edit whose repair starts and then finds the damage not sure has a `repair_ms` too, the time that judging took.
- A log query over these cells gives their percentiles over all edits.
- An edit request slower than 3 s, unless it was refused its locks, also keeps a timeline, which splits both: `gate` into `gate_tree`, `gate_judge` and `gate_writes`, with what ran beside the rebuild in `gate_ahead`, under it; and `repair` into `repair_judge` and `repair_rebuild`, a round's `gate` under its rebuild.

### What does turning them off do
- `PCG_EDIT_GATE_ENABLED` set to `0`, `false`, `no` or `off` turns off both; unset, empty, or any other value leaves both on, and a value it does not know warns.
- It is read once, as a process starts, so a change needs a restart.
- Off, an edit is written with no gate, and no damaged edit is repaired.
- Damage the edit's own rebuild meets still fails the edit and flags its roots invalid, with no retry.
- What it gives up: damage only the gate sees, in the tree along the edit's path or in the rows the edit writes, is written, and later edits build on it.
- Off, no log row has `gate_ms` or `repair_ms`.

### Where are the details
- `CLAUDE.md` beside this file holds the mechanics: the functions, the gate's reads and cost, the proof step by step, each finding kind and when it is sure, the known causes of damage, and what was tried and removed.
