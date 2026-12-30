# Repair module: the details

[How to use this file](#how-to-use-this-file) · [Which words mean what](#which-words-mean-what) · [What keeps each rule](#what-keeps-each-rule) · [What does repair rest on](#what-does-repair-rest-on) · [Which cases are repaired](#which-cases-are-repaired) · [What is never repaired](#what-is-never-repaired) · [What do the flag, the log and the times say](#what-do-the-flag-the-log-and-the-times-say) · [What does turning them off do](#what-does-turning-them-off-do) · [Where does each part live](#where-does-each-part-live) · [How does an edit reach a repair run](#how-does-an-edit-reach-a-repair-run) · [What does the gate hold](#what-does-the-gate-hold) · [What does the gate cost](#what-does-the-gate-cost) · [What can the gate still miss](#what-can-the-gate-still-miss) · [How does the proof work](#how-does-the-proof-work) · [How does each repair work](#how-does-each-repair-work) · [What does each finding kind mean](#what-does-each-finding-kind-mean) · [What does a tree hold](#what-does-a-tree-hold) · [What does an edit meet](#what-does-an-edit-meet) · [Which causes are verified](#which-causes-are-verified) · [What was checked and is no cause](#what-was-checked-and-is-no-cause) · [How is a suspected cause verified](#how-is-a-suspected-cause-verified) · [What was tried and removed](#what-was-tried-and-removed) · [Which rules bind a change here](#which-rules-bind-a-change-here)

### How to use this file
- `README.md` beside it tells people what damage is and how an edit mends it, in no code's terms: every function, mechanism and number belongs here.
- A change to a repair updates both files in the same change.
- To look into a failed edit, start from [what an object's flag, the log and the times say](#what-do-the-flag-the-log-and-the-times-say).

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

### What keeps each rule
| the README's rule | kept by |
|---|---|
| what one object is, is told by the supervoxel pairs the ingest and merges joined and no edit was asked to cut since, never by the parents over them | `still_edges` in `history.py` |
| a repair acts on what stored rows or a proof make certain, and anything less ends the edit | `sort_findings` in `judging.py` |
| each object keeps every part it had, but for what the edit was asked: no part stands alone after a repair, and none is left in another object | `_parted` in `rejoin.py`, and `false_joins` in `check.py` |
| a repair mends along the edit's own path alone | `judge_involved` in `judging.py` |
| a repair writes over no tree it does not hold locked | `GraphEditOperation._rerun` in `../../operation.py` |
| the gate asks nothing that no edit could get wrong: every check costs every edit | `check.py` and `writes.py` |
| an edit that meets no damage writes what it would without any of this | its first run repairs nothing |

### What does repair rest on
- Repair acts only on a sure finding: two stored rows contradict each other, or a proof over supervoxel edges settles it.
- Two stored rows contradict each other when:
  - a parent lists a node whose own parent cell holds another, or two parents list one node;
  - a child sits at or above its parent's layer, or outside its chunk;
  - a tree lists a level 2 node an edit has replaced;
  - a cx edge's two ends share no node one layer above its layer, so the edge or a parent over it is wrong;
  - a level 2 node's cx edge leads to a partner none of its own active supervoxel edges reaches.
- A cx edge between two nodes stands for a supervoxel edge between the two parts of the object under them. When no supervoxel edge at all joins the two parts, the cx edge stands for nothing: the proof repair needs for a stale partner nothing replaces.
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
  - One that only a node above level 2 still names, to a node an edit replaced and with nothing in its place, is told so too: by the pairs between what is under the two, whichever object holds them.
- Supervoxel edges are counted from the edge files, from earlier merges, and from the edit itself.
- A proof reads the edge files only where the two parts touch: an edge in an edge file always joins neighbouring chunks. Edges that earlier merges added can join parts far apart, so those are read for the whole part.
- A part of any size can be proved: nothing caps how much a proof reads, so a proof that meets a very large object can take long.
- A slow repair never writes over another edit: what it builds on is read with every root involved locked, and a tree another edit changed after this one began fails it, nothing written.

### Which cases are repaired
| case | what the edit meets | what repair does |
|---|---|---|
| a false cx edge | a cx edge to a node in another tree, to one its tree keeps under another node, to one another parent keeps, or that no active supervoxel edge backs | replaces each node the finding names; their new cx edges stand on true pairs alone |
| a stale partner nothing replaces | a cx edge to a node an edit replaced, and no child of its node leads to what took that one's place | where true pairs join the two sides, the level 2 nodes over their ends are found apart, and come under one parent; where none does, once proved, the same as a false one |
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
| a stale partner nothing replaces, where a read of the pairs behind it settles nothing, or an end of any of them lies in no live object | the edge may be real, and nothing stored says to what all of it leads |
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

### What do the flag, the log and the times say
| a root's flag | meaning |
|---|---|
| none | no edit ever met damage under this root |
| 1, invalid | an edit's first run met damage under it, and no retry ran: the edit could not run again, a finding was not sure, a lock could not be renewed or taken, or the request stopped before its end |
| 2, repaired | a retry was written and replaced this root |
| 3, repair attempted | the retry ran, in one round or more, and failed: nothing of it is written, and the damage stands |

- The log row says, each list with ten IDs at most beside their count:
  - after a retry that passed, what the first run met, and the roots the last round's repair made;
  - after an edit that failed with no retry, what the first run met, that no repair ran, and the failure;
  - after a retry that failed, what the first run met, the roots the last round's repair had made, none of them written, and the failure;
  - after a failure, each finding of it, and each of its nodes under a root that is not the edit's.

| cell of the log row | attribute | what it times, in whole milliseconds | when the row has it |
|---|---|---|---|
| `duration_ms` | `OperationLogs.Duration` | the edit | it succeeded |
| `gate_ms` | `OperationLogs.GateDuration` | the gate of the first run, whether it passed or found damage, with what of it ran beside the rebuild | the first run reached its gate |
| `repair_ms` | `OperationLogs.RepairDuration` | the repair, from the first run's damage to the last round's end or the failure: the marks, the judging, the locks, and each round with its own gate | the edit met damage and could run again |

- `gate_ms` and `repair_ms` never overlap: the gate of a round counts in `repair_ms` alone. An edit whose repair starts and then finds the damage not sure has a `repair_ms` too, the time that judging took.
- An edit request slower than 3 s, unless it was refused its locks, also keeps a timeline, which splits both: `gate` into `gate_tree`, `gate_judge` and `gate_writes`, with what ran beside the rebuild in `gate_ahead`, under it; and `repair` into `repair_judge` and `repair_rebuild`, a round's `gate` under its rebuild.

### What does turning them off do
- `PCG_EDIT_GATE_ENABLED` set to `0`, `false`, `no` or `off` turns off both; unset, empty, or any other value leaves both on, and a value it does not know warns. It is read once, as a process starts.
- Off, an edit is written with no gate, no damaged edit is repaired, and no log row has `gate_ms` or `repair_ms`.
- Damage the edit's own rebuild meets still fails the edit and flags its roots invalid, with no retry.
- What it gives up: damage only the gate sees, in the tree along the edit's path or in the rows the edit writes, is written, and later edits build on it.

### Where does each part live
| part | where |
|---|---|
| the switch `GATED`; what the gate works out beside the build, `ahead`; the first run's entry `gate`, which times both; the gate itself, `check_edit` | `gate.py` |
| the check of the tree along the edit's path, `read_tree` and `judge`, and its rules, `lineage`, `detached` and `false_joins` among them; the stored nodes behind a cx edge only a new node holds, `lone_holders`; the judging of stored trees along a path, `judge_stored`, and what a repair's rounds ask once, `Asked`; the damage behind a supervoxel two level 2 nodes list, `listed_twice_damage` | `check.py` |
| the checks of the rows an edit writes, and their entry `check_writes` | `writes.py` |
| what a repair's rounds have met, `Met`; the judging of every tree involved, `judge_involved`, and how far it reads, `_Reach`; the sort `sort_findings` and its sets `_SURE_AS_READ` and `_SURE_ON_UNJOINED` | `judging.py` |
| which supervoxel pairs are edges of an object still, `still_edges` | `history.py` |
| the damaged nodes, `_damaged`; their corrections of storage, `_correct`; the retry's rebuild, `repair_edit` | `rebuild.py` |
| where the trees' own rows say a parent is wrong, `rejoined`, and which replaced level 2 nodes to drop, `held_elsewhere` | `rejoin.py` |
| the root flag, the log texts | `state.py` |
| the proof `_unjoined` and `_apart`, `joining`, every true pair behind a cx edge, and `backed`, whether one stands behind it, the false-edge test `unbacked` and the supervoxel edges it counts, `Evidence`, the edit's `unresolved` for stale resolution, `unresolved_damage`, and `refuse_left_out` | `proof.py` |
| the resolution of stale cx edges | `../../edges/stale.py` |
| the layer test `active_pairs` | `../../edges/utils.py` |
| the rebuild's grouping, its layer 2 pass's `_refuse_unbacked`, `_checked`, `CreateParentNodes.facts`, and what a repair has of the rebuild: `held`, `dropped`, the kept children `_left_children` brings in, the roots each new one replaces, `_formers`, and `_repaired_lineage`; a split's check of the cx edges it would drop, `_refuse_dropped` | `../edits.py` |
| the strict first run, the judging and the retry: `execute`, `_repeatable`, `_apply_scoped`, `_rerun`, `_judge_held`, `_build`, `_fail_damaged`; the log row's times, `_timing_row`; the `gate` and `ahead` it hands the edit functions, and `check_edit` a repair's run | `../../operation.py` |
| the pairs the open edit adds: `state_added`, `added_pairs`; a repair's corrections of storage, which every read of the edit answers at the edit's read time or later, `correct_parent` and `correct_children`; `Rows` | `../../cache.py` |
| `Damage`, `Finding`, `Repair` | `records.py` |
| `DamagedHierarchy` | `exceptions.py` |
| `ListedTwice`, which a reader of level 2 nodes raises on a supervoxel two of them list | `../../exceptions.py`, raised in `../../edges/utils.py` and `../../chunkedgraph.py` |
| the edges a multicut chooses from, past such nodes, `local_graph` | `../cutting.py` |
| `EditFacts` | `../edits.py` |

- `../edits.py` imports only `records.py`, `exceptions.py` and `proof.py` from here, which import of repair only one another and `history.py`, which imports none of it, and `../../edges/stale.py` nothing: `add_edges` and `remove_edges` take the gate as `check`, a required keyword, and `operation.py` passes them `gate`.
- `gate.py` imports `check.py` and `writes.py`, and neither imports it.
- `rebuild.py` imports `CreateParentNodes` from `../edits.py`, `Scope` from `judging.py` and `rejoin.py`, none of which imports it; `operation.py` imports it and `judging.py`, and `gate.py`.
- `Repair.scope` holds the `judging.Scope` opaque, so `records.py` imports nothing else of repair.

### How does an edit reach a repair run
1. `execute` runs the edit's first run through `_apply_scoped` with no `Repair`: strict, it raises on any damage, inside an edit scope, so nothing of it is written.
2. Inside the edit the rebuild runs. Beside it, in turns with its reads, `gate.ahead` begins what the gate judges that nothing the rebuild makes can change: the walk below the old path's children, `walk_ahead`, and the evidence of the partners the rebuild can write. The rebuild's layer 2 pass first asks `unbacked`, through `_refuse_unbacked`, of every current cx partner of the new level 2 IDs, then `_checked`: `check_new_nodes`, whose failure is a `FAILED_CHECK` finding, then the edit function's `check`, `gate`, which does nothing with `GATED` off and else runs and times `check_edit`: `read_tree` along the path of the edit's new nodes and `judge` on that tree, then `check_writes` on the rows the edit writes.
3. A first run that raises nothing returns and is written.
4. A `DamagedHierarchy` goes to `_rerun`, which marks the locked roots `INVALID` and dumps it; an edit `_repeatable` refuses, any with `GATED` off, a dry run, stitch mode or one that wrote a supervoxel split, fails there.
5. Otherwise `_rerun` renews the locks, or when it finishes a dead edit, `privileged_mode`, asks `RootLock.hold` whether its operation's write left the roots locked for good, drops every row the request kept, `forget`, and repairs in rounds, `_REPAIR_ROUNDS`, 6, at most. Each round's judging is `_judge_held`: its `judge_involved` judges every tree under the roots judged so far, at first the locked roots, along a path: the level 2 nodes the edit replaces, the nodes of what the runs met, `Met`, and each node these lead to, a finding's, a lister of one or a stale node, with the live root of each finding's node, until none is new; a later round goes on from where the last one's judging ended. Damage off it is left to the edit that meets it.
6. `sort_findings` splits the findings into sure and unsure; any unsure one, or no sure one, fails the edit with no further repair, in any round.
7. `RootLock.hold` locks the roots involved it does not hold in one `lock_roots` call; one refused raises `LockingError`. With any newly held, `_judge_held` drops the kept rows and what `Met.asked` holds, and judges and sorts again, until none is left. A path node, `Scope.path`, whose newest children cell is of the edit's time or later then raises `LockingError`. The roots newly held join those of earlier rounds.
8. The round runs `_apply_scoped` with `Repair(retry=True)` holding the scope, its findings the sure ones, and in `beside` every root locked beyond the edit's own so far; each operation's `_apply` then calls `_build`, which runs `repair_edit` in place of `add_edges` or `remove_edges`.
9. A round's run the gate passes is written: its log row holds `repair_text`, and `_repaired_lineage` marks each root it replaced `REPAIRED`.
10. A round's run raising `DamagedHierarchy` starts the next round when `records.unmet` keeps a finding of it, one holding a node outside the run's new IDs that no met finding of its kind and layer holds, and each kept finding is of a kind in `judging.PROVABLE`; the kept findings join those met, whole. A new finding of any other kind, such as `DETACHED`, ends the rounds on that raise, since no sort proves it. `_apply_scoped` lets that raise out undumped; a round another follows dumps nothing, and `_rerun` dumps and logs the ending round's raise once, an operation having one dump object.
11. Each failure from step 4 on goes to `_fail_damaged`: a raise with no finding not met before, any other raise, and the last round's among them. The log row holds `failure_text` of the last round's `Repair`, and the edit's own roots read `REPAIR_ATTEMPTED` once a round's `Repair` exists.

- The first run never repairs: `_apply_scoped` tells the retry from it by `Repair.retry`.
- `DamagedHierarchy.made` holds the raising run's new IDs, which `check_edit` states; `stored_findings()` leaves out a finding holding only those, so a first run's `LINEAGE` on its own nodes blocks no repair, and `DamagedHierarchy.level2`, the stored level 2 nodes the run was replacing, leads the judging to what is behind it.
- A `ListedTwice` any run raises becomes a `DamagedHierarchy` in `_apply_scoped`, once the edit's scope has ended: `listed_twice_damage` asks storage which of its nodes an edit replaced, but of none the run made, which has no row there, and makes one `STALE_NODE` finding of them. With none replaced it goes on as an error, and no repair runs.
- A multicut meets one before its first run checks anything, where `local_graph` reads its box. That run works its cut out on the level 2 nodes the supervoxels' own parent cells name, states those the cut touches by `state_level2`, so the judging reads along them, and raises it; a retry makes the same cut. With a supervoxel split still to make it raises first, since no retry can repeat that write.
- `DamagedHierarchy.created` holds every ID the raising run created, which `_apply_scoped` records on any damage raise; only `_rerun` reads it, through `records.unmet`, to tell a stored node from a discarded run's.
- `Met.judged` is asked of a round's last judging alone, so judging again for a lock is not taken for a round that found nothing new.
- Stitch mode runs `check_new_nodes` alone: no tree check, no `check_writes` and no retry.
- No edit calls `sanity_check`; it stays in `debug/utils.py` for debugging, and `LISTED_TWICE` finds what it found.

### What does the gate hold
| part | what it judges | how it reads |
|---|---|---|
| `check_new_nodes` and the rebuild's asserts | the states they name | the graph's readers, inside the edit |
| `judge`, the check along the edit's path | the tree under the new roots, each node classed by the path of the edit's new nodes: path, a new node or an ancestor of one; frontier, a child a path node lists; deep, the rest. Path and frontier nodes by every rule of `check.py`; `listed_twice` on each child listed twice that a path or frontier node lists, whatever its own class; a deep node by `partners_apart` and `partners_elsewhere` alone, in its cx rows at or above its frontier layer, `spread_from`, the rows through which its damage can spread into a new node; `groups_apart` on path and frontier parents, a frontier parent's deep children joined by their rows one layer below it, which `needed` keeps; `no_supervoxel_edge` on each level 2 node with a cx edge cell in the write set: the partners `run` rewrites and the new level 2 IDs its layer 2 pass restates, active edges only, its removed edges left out; in a retry, `detached` on what the replaced trees held below the path they were judged along | `read_tree`: one read a level, of every column; a deep node's parent cell and each of its rows below its `needed` dropped before any rule, but every cx cell the edit wrote, `write_set`'s, kept whatever its node's class; the newest cells, the edit's laid over storage by `newest_cells`, for the columns asked alone |
| `check_writes` | every cell `CreateParentNodes.run` changed, or owes, against storage and `EditFacts` | `write_set` for the cells `run` changed; the old IDs' stored rows with `stored=True`, which in a retry answer the repair's corrections |

- The gate judges what `CreateParentNodes.run` does, its layer 2 pass included.
  - The level 2 rebuild before `run` is not its to judge: a cell only it wrote, a new level 2 ID's children, its supervoxels' parent cells or its cx edges, is no finding.
  - `run`'s layer 2 pass tests a new level 2 ID's current cx edges itself, by `unbacked`, before any parent lifts them: `_refuse_unbacked` fails the run on a partner no active supervoxel edge leads to.
  - A split's new level 2 IDs hold only what its active pairs give them, so its level 2 step asks the same of the old ones, before it makes a node: `_refuse_dropped` fails the run on a cx edge the split would leave out with none of its pairs cut, a stale partner's read as one to each node now in its place.
    - Such a one is false, or a wrong parent over one of its ends makes its pairs read inactive; left out in silence, it would leave in two an object the split did not cut there.
  - Each step of a stale resolution tells all it finds nothing to replace in one call, and `unresolved_damage` raises them as one failure: a repair that learned of one a round would run out of rounds where many nodes name one replaced node.
  - Stale resolution tells the nodes of its object a stale partner stood for whose supervoxel edge reads inactive, `Unresolved.APART`: `unresolved_damage` fails the run on them as `PARTNER_APART`, which else would go without a word.
    - `_left_apart` says which those are: the level 2 node in storage over the near end holds that partner, the one over the far end at the partner's own time held the node back, and one of the two words was a level 2 node. One above level 2 also lies over nodes that only touch, and two such words can meet over a pair that never was an edge.
    - It asks the node in storage, never one the open edit made of several: that one holds what any of them held, beside the pairs an earlier edit cut from another.
  - Where an edit made a level 2 node anew while a true pair read inactive, neither end holds the edge but the node across, by the node replaced. So a split's level 2 step, and a repair's, ask it of the nodes across each inactive pair of the nodes they make anew: `refuse_left_out` fails the run on what `left_out` finds.
  - In a retry `run` starts from `before_run`, the `written_rows` taken once the level 2 nodes are remade, so the nodes above them the repair makes are judged as `run`'s.
- A stale node a tree lists is told by `stale_nodes`, by the edit's own record, `Staleness`, never by a cell that holds it: the last pass of `run` takes a stale ID out of each cell it puts right.
- The write set, `write_set`, is the cells `run` changed, found by when they were written, never by their node's kind.
  - `CreateParentNodes.run` takes `written_rows` before its first statement and keeps it, `_before_run`: the level 2 rebuild's cells.
  - `write_set` keeps a cell of `written_rows` only when that snapshot holds no cell at its node, time stamp and column, or holds another value there, arrays compared by value.
  - A cell `run` restates is judged whole, a name the rebuild copied into it included; a new level 2 ID's cx edges at a layer are judged exactly when `run` restated them there.
  - `check_edit` computes it once and hands it to `read_tree`, `judge`, which passes it to `no_supervoxel_edge`, and `check_writes`.
- `EditFacts` is the gate's one record of the edit, built once at the start of `_checked` by `CreateParentNodes.facts`: `parent_ts`, `time_stamp`, `joins_roots`, `replaced`, `new_roots`, `former_roots`, `removed`, `before_run`, and in a retry `repaired` and `held`.
  - `replaced` holds every old ID, from each edited level 2 node up to its old root: the set `CreateParentNodes.__init__` builds from `_old_hierarchy_d` for `Staleness`.
  - `held` holds the cut of the judged trees below their path, each path node at level 2 and each other child a path node lists, with the root it was under; a plain edit holds none.
- `check_edit` reads through the edit's read cache: a row the run read whole is not read again.
  - A row the cache lacks is storage's, read whole and kept.
  - The edit record answers the cells the edit states and those a retry's repair corrected: the gate sees storage, as the run first read it and that repair corrected it, overlaid by the write.
- A finding of `check_writes` fails the run like any other, and `sort_findings` counts its kind unsure, so the edit fails with no repair.

| rule | kind | holds the edit to |
|---|---|---|
| `replacement` | `REPLACEMENT` | the new IDs above level 2 list, once each and in their parent's chunk, the stored children of the old IDs above level 2, less the old IDs, whose stored parent is that old ID and that it does not drop, and the new IDs below the new roots; every such new ID lists a child; each new root is a new ID at the top layer |
| `root_lineage` | `ROOT_LINEAGE` | the former roots the lineage is written from, `EditFacts.former_roots`, are exactly the old roots the old IDs climb to; `root_lineage` writes the lineage cells outside the edit's rows, so none is read back |
| `cx_edges_written` | `CROSS_EDGE_WRITE` | cx edges in the write set on a new ID, a new level 2 ID's included, name no old ID; those on any other node, a partner, name an old ID only beside a new ID |
| `lineage` | `LINEAGE` | every new level 2 ID climbs to a new root and every new root has one under it; in a retry it also starts at each new node listing no new node, roots included |
| `detached` | `DETACHED` | in a retry, each node a replaced tree held, per `held`, sits in the new trees, is replaced, or climbs to a live root the edit leaves alone, each Parent step confirmed by the parent's Child cell |

- On a partner, a cx edge resting on removed edges alone is `NO_SUPERVOXEL_EDGE`: `no_supervoxel_edge` leaves the removed edges out of its evidence.
  - In a repair the evidence is each pair's history. A split can cut a pair and leave its object whole: its ends share their parents still, and the nodes over them go on holding each other, as after any edit. So on a node the edit keeps an edge the parents call one is no finding either. What such an edge holds together under a new parent is `false_joins`' to judge.
  - On a new level 2 ID the layer 2 pass meets such a cx edge first, in `_refuse_unbacked`: `unbacked` leaves them out for both.
- A node listed twice, a child outside its chunk and a child another parent holds are refused first by `LISTED_TWICE`, `PLACEMENT` and `KEPT_SIBLING`; `replacement` holds them too.

### What does the gate cost
| part | what it reads | in which edits |
|---|---|---|
| `read_tree` | one keyed read a level of the tree under the new roots: parent, children and every cx edge column of its nodes, newest cells only; a deep node only within `SHELL` level 2 chunks of a face of its frontier chunk, or listed by a path or frontier node, or under no frontier node, the rest entered unread; then the fill, a request a pass, reads the Child cell alone of each unread node whose region holds a partner a kept row names. In an edit that only joins no node is read for lying in the shell, and only the partners the edit's record does not call stale are sought, `_Walk.placed`: by the parents stored over each, whose rows then hold the lists down to it. A row the client's read cache keeps is cut from it, so a row the edit read before is not read again. What lies below the path was read beside the rebuild: `_Walk.takes` tells whether that walk is this one, any node met twice making it read all itself, and `join` reads again only what the edit states, those nodes' parents and its cx cells | every edit but stitch mode |
| `no_supervoxel_edge` | through `unbacked`, the pairs `Evidence` counts for every level 2 node with a cx edge cell in the write set, each node's worked out once an edit, beside the rebuild: one read of its chunk's edge file, all but the in-chunk edges, and a root read one layer above for each edge's ends; then one climb of every active edge's far end to the highest cx partner, by `_led_to`. The two climbs are first of one edge behind each cx edge, `Evidence.met`, whose far end the partner lists, or of `_FIRST_EDGES` whose far ends lie in the chunk of a partner above level 2, chosen beside the rebuild by the cx edges the nodes hold then, `_foresee`; every edge of a node is asked only for a cx edge none of these proves. In a repair every edge counts at once, by `still_edges` for the nodes it makes, and for one it keeps by their parents, then by `still_edges` for the edges those leave with none | every edit but stitch mode |
| `_refuse_unbacked` | the new level 2 IDs' stored cx edges, the stale judgement of their partners that `_judge_names_once` already made, then `unbacked` on the current ones as above | every edit but stitch mode |
| `_refuse_dropped` | the old level 2 IDs' stored cx edges, begun beside the read of their chunks' edges; `unbacked` on the active pairs that read gave; only for a partner no pair leads to, whether it is stale, its resolution, and `unbacked` again on what that gave | every split's first run |
| `refuse_left_out` | the inactive cross pairs that read gave, and the cx cells of the nodes across, whose rows the activity test read; then the children, a read a level, of the cx partners those hold in a chunk over the near end and not over it now; only for one that did lie over it, the root of both ends and what `_left_apart` reads | every split, and each round of a repair |
| `partners_elsewhere` | the children of the cx partners outside the tree, in one read, then the edit's `Staleness` for them | every edit but stitch mode |
| `replacement`, `root_lineage` | the stored children of the old IDs above level 2, then the stored parents of those children and of every old ID; before this scoping, over 1,911 stored edits, a median of 10 rows, 76 at the 90th percentile, 1,450 at most | every edit but stitch mode |
| `cx_edges_written` | nothing: the write set comes from `written_rows`, and `run` holds one more `written_rows` build in memory, over the level 2 rebuild's cells, from its start | every edit but stitch mode |
| `detached` | nothing for a plain edit; membership tests over the tree read, then, for the held nodes the new trees do not hold, a climb of at most `layer_count` rounds, each one `get_parents` and one `get_children` | a retry |

- The gate runs inside the edit's request, so its time adds to every edit's: correctness first, then speed.
  - No rule is dropped: every finding on the edit's path or its frontier still refuses, and every deep one the edit made or made worse; stored damage deep off the path, which cannot spread, is not the edit's to refuse. Each read is batched.
  - What an edit writes is lifted from the rows of the nodes its new ones list, and judged on the new nodes, so damage deeper down has one way into an edit: a cx edge no frontier row holds, between nodes below two frontier nodes that one old node was over and the edit left under two. A contradiction between any other two went against the tree the edit found in the same way.
  - A cut parts the frontier nodes on its two sides, and which they are is known only once the new nodes are: a read then is a wait, one for each level below them, so the shell of every one is read beside the rebuild.
  - An edit that only joins parts none, unless a frontier row has lost the edge that held it to the others: `_put_apart` tells by the two trees alone, with no row read for it, and the shell is then read after all.
  - `_read_classes` reads a level at once, by `newest_cells`, which gives every node's cells as arrays. The walk waits once a level: a read of its own for each class of node, cut to the columns it is judged by, saves bytes and costs the edit a wait. The rows are kept, as the rules and a repair ask many of them again.
  - `no_supervoxel_edge` climbs once for every level 2 node and layer it judges together, however many an edit writes cx edges on.
- Measured, for the whole-tree gate before the path, by replaying stored edits of a production graph on the gate's build against the build before it:
  - 1,895 edits: 0.10 s added at the median, 0.35 s at the 90th percentile, 4.1 s at most.
  - The path's saving is not yet measured.
- The cost grows with the objects under the new roots, and in an edit that only joins with the nodes its path lists alone; a deep node costs its row, and one deeper inside its frontier chunk than `SHELL` costs nothing: an edge file joins supervoxels at most one chunk apart, and a farther fake edge is held, lifted, by the frontier row the fill follows.
- The tree is read along the edit's path on every edit, chosen over the whole-tree read, 63% of edit time on a replay, and over a mark on each root whose tree passed, which reads less but trusts every writer of the table.
- The repair's `judge_stored` reads its trees along a path as the gate of a cut does, and as that of a repair's own run, which looks for what is wrong whoever made it. It keeps the deep rows, since the path grows as it judges and the tree is read again: the path and its children alone first, `near`, then the tree, then its stale cx partners.
  - From then on the tree holds a cx row each way between a node and each node now in its stale partner's place, `Asked.named_now`, so `partners_apart` and `rejoined` read an edge to a replaced node, in the tree or out of it, as one both ends hold to the node now there.
  - It then judges every row its trees keep by `partners_apart`, those of a frontier node's children one layer below it too: they say whether two kept siblings the rebuild regroups are one node.

### What can the gate still miss
- Out of scope, and never listed here: two edits on one object at once, a lost lock, a write that stops halfway; the gate judges each edit as if it ran alone, and the root lock guards the rest. What keeps a half-written tree from every edit is outside the gate too: `GraphEditOperation._write` lands the roots' own rows last, `RootLock` waits for a root that has none, and a repair that would take a node of one for a node of no live tree fails, `check.settled`.

| case | why it passes |
|---|---|
| an edit in stitch mode | `_checked` runs `check_new_nodes` alone |
| damage in an object no edit touches, or in a part no node of the edited tree holds | nothing scans |
| stored damage deep in the edited tree that cannot spread into a new node: a deep node's parent cell, placement or cx rows below its frontier layer, a node only deep parents list twice, a deep parent's split group | the gate refuses what the edit writes or spreads; a later edit whose path meets the damage refuses on it and repairs it. `groups_apart` leaves deep parents on the assumption that an edit cannot write their split, which no rule checks |
| a cx edge two levels or more below a node a merge keeps that leads to another object, to a part the tree already held apart from it when the merge began, or to a node replaced since that a parent down there still lists | the merge neither lifts it nor made it wrong, and it stays as it was. A split beside it, or an edit whose path meets it, refuses on it and repairs it |
| an edge an earlier edit left out at a level 2 node this edit keeps, when a split parts that node, with others, from the node across | the edit writes no cx edge of the node and reads none of its pairs; one it makes anew is asked by `refuse_left_out` |
| an edge an earlier edit left out that both its ends hold by nodes above level 2, or that neither holds | two such words can meet over a pair that only touches, and with none nothing stored says there was an edge |
| a fault of the level 2 rebuild in a cell `run` leaves unchanged: a new level 2 ID's children, its supervoxels' parent cells, its own cx edges but one to a current partner no supervoxel edge backs, which `_refuse_unbacked` refuses | that rebuild runs before `run`, outside the gate's scope, and the write set holds only the cells `run` changed |
| a cell `run` restates to the very value the rebuild wrote, at the same time stamp | it is no change, so out of the write set; storage gets the rebuild's value, which `run` did not change |
| a partner's cx edge holding an old ID beside a new ID that does not replace it | `cx_edges_written` asks only that some new ID stands beside the old ID |
| above level 2, a partner's cx edges that its children's cx edges do not hold, or one of theirs that its own lack | `cx_edges_not_lifted` runs on new IDs alone; `partners_apart`, `partners_elsewhere` and `groups_apart` judge only where the IDs its cx edges name sit |
| a cell written at a wrong time stamp, or a wrong older cell | `write_set` reads each cell's time stamp only to compare it with the snapshot `run` took, and the rules see none; `read_tree` reads the newest cell |
| the lineage cells, the operation log row and the `Integrity` flag | they are written outside the edit's rows; `root_lineage` checks the former roots the lineage is written from |
| a plain edit that leaves a level 2 node in no live tree | `detached` reads only a retry's `held`, and a plain edit holds none |
| a wrong edge file | edge files are the ground truth every rule rests on |
| the rows of a supervoxel split | the gate was neither designed nor tested for them |

- Passes by design, and is no damage: a partner the neighbour rewrite left holding an old ID.
  - `partners_elsewhere` leaves a cx partner the edit's `Staleness` calls stale, and a later edit resolves it.
- A split that removes an edge closing a loop passes with its object whole, repaired or not: a split asks for no separation.

### How does the proof work
- The one proof: no supervoxel edge joins a supervoxel under one side to one under the other.
- The proofs run in `sort_findings`, before any lock or build, on the findings whose kind needs one:
  - `NO_REPLACEMENT` and `NO_CHILD_EDGE` are sure once `_unjoined` proves false the edge to every partner the finding reports;
    - before the sort `Asked.by_pairs` takes out of such a finding each partner some pair joins its node to, `joining` giving all of them: the level 2 nodes now over a pair's ends are found `PARTNER_APART` in its place, and are read as each other's cx partners from then on.
    - it is asked of the runs' findings before the first judging, so the trees at both ends are read, and of each the judging meets.
  - `GROUP_APART` is sure once the parent's children make two groups at least by their cx edges, and `_apart` holds for each group against the rest.
    - `_but_parted` takes out, before the sort, a parent whose children `rejoined` puts in one group, a child left holding nothing, or nothing but what `held_elsewhere` drops, in none, and one `rejoined` empties, when the node that takes its children has them in one group: what parts them, a `PARTNER_APART`, a `LISTED_TWICE` or a `STALE_NODE`, is a finding of its own.
- `lone_holders` finds the cause of a `CROSS_EDGES_NOT_LIFTED`, a cx edge a new node holds and no child of it does. An edit lifts a kept node's cx edges into its new parent and gives each edge back to the node across; where that one is new too, its own children say the edge is false.
  - From the kept nodes under the partner whose cx edges lead to the new node it goes down by stored child lists, each node's stale partners replaced as the edit replaces them, to the lowest that still lead there: a node over one of those is made anew with it.
  - It tells one only with the proof done: at level 2 no active supervoxel edge of the node leads there, so the finding is `NO_SUPERVOXEL_EDGE`; above, where no child holds the edge, `_unjoined` proves the edge to every partner false, so it is `NO_CHILD_EDGE`. An edge either cannot disprove may be true and the other half lost: nothing is told, and the run fails as it did.
  - It names stored partners alone: a node the failed run made has no rows, and would be proved apart from anything.
- `_unjoined(cg, edges, parent_ts)` says of each cx edge, a row of a node and a partner of it, whether no supervoxel edge joins the two.
- `_apart(cg, sides, parent_ts)` says of each two sets of live nodes whether none joins them. `_proved_apart` in `judging.py` asks it of the groups of every parent found `GROUP_APART` in one call.
- `_none_joined` makes every proof asked for together: each is a `_Sides`, and all share each read. A proof alone costs about fifteen reads one after another, and a repair can ask a hundred, so a caller gives `_unjoined` every edge it asks of in one call.
- `_level2_under` lists every level 2 node under a side, by the children each node lists, a level a pass, with no cap.
- Both sides are walked whole, and the side with fewer level 2 nodes is read: `node`'s, or `nodes`, on a tie.
- Only the edges of the read side that can reach the other side are read, near ends first.
  - `_near` picks the side's slab: its level 2 nodes in a chunk within one, on every axis, of a chunk of the other side's level 2 nodes.
  - `_near` rests on one fact: every edge of a chunk's edge file joins supervoxels of one chunk or of two that share a face.
  - A slab node is read in full through `_edge_pairs`: its chunk's supervoxel cross edges, active or not, then the pairs the open edit adds, from `added_pairs`.
  - The rest of the side is read through `_edge_pairs` too, for the nodes `_edited` names: those in a chunk whose row holds a fake edge or an end of a pair the open edit adds, so one reader decides every node's cross edges.
  - With an empty slab only the nodes `_edited` names are read; with none, no edge file is read, and two sides that touch nowhere are proved apart.
  - `add_edges` states the open edit's pairs on entry; storage holds them only once the edit is written.
- They are read a batch at a time, in the order `_batches` gives the side.
  - The slab goes first, by whole chunks: those in a chunk of the other side, then those beside one, as `_near` orders them.
  - Its first read takes `_FIRST_BATCH`, 16, chunks, and each read after it twice as many; the nodes `_edited` names come last.
  - A batch holds whole chunks, so a supervoxel two level 2 nodes list raises its `ValueError` in one batch, as in a whole read. When the nodes of several proofs raise it together, `_joining` reads those of each alone, since two proofs can hold the two nodes.
- Of those, an edge joins when `_leading` places its far end under the other side and `_counted` says it is one: true by `still_edges`, or one the open edit adds, and none it cuts.
- A proof stops at its first joining edge: one already means not apart, and later batches can only add more.
  - A reader `ValueError` in any batch makes the proof undecided.
- `_leading` tests each far end against the other side, in two climbs at most for every proof.
  - A stored partner, stale or live, is read by the parents of its own creation time, where its subtree is whole, `lay_under`.
  - The node itself is live, and is read by the parents of the edit's read time.
  - A new ID of the open edit has no stored time and is read through the parents the edit stated.
- Undecided, never proved: any edge found, or a reader `ValueError`, raised for a supervoxel two level 2 nodes list.
- Nothing bounds a proof's time but what it reads: a slab is as wide as the two sides' contact.
  - A side costs its subtree's rows: at most 1.8 s for the largest root measured, 14,281 level 2 nodes.
  - The root lock keeps a long run safe: the write's lock for good needs only that the newest lock on the root is the edit's, run out or not, and that the root has no `NewParent`.
  - Once another edit has taken the root after the lock's 3 minutes, that lock is refused with `LockingError`, and nothing is written.
- `_reads` owns which side a proof reads: the one with fewer level 2 nodes, the first on a tie.
- Its limit: the other side's chunks are those of the level 2 nodes its walk lists.
  - A supervoxel whose parent cells climb under that side through a node it does not list can sit in a chunk the slab leaves out.
  - That takes a parent cell holding a node that does not list the child, which no verified cause writes; the read side's unlisted nodes go unread too.
- A supervoxel edge alone never proves a cx edge true: the edge files list each pair that touches, cut ones and ones never joined among them.
- `still_edges(cg, pairs, parent_ts)` in `history.py` says which are edges, in a repair alone; a plain edit asks `active_pairs`, which is right wherever the parents are.
  - All it reads is as storage holds it, whatever an open repair stated or corrected: a node above that a cell holds lies over what it was made over, not over what the repair keeps of it. So a request works each pair out once, `worked_out` in `../../cache.py`.
  - It asks no parent above level 2. A pair is an edge when a level 2 node over one of its ends holds the other yet, `_held`, and the last word on it is a join, `_joined`.
  - Pairs are told by kind, `_kinds`: a layer and the lives of the two ends, every level 2 node ever over each with its time. What those nodes say of one pair they say of all of its kind; whether a split was asked to cut it is asked by its own name, and what an edit no record tells of did to it by its own supervoxels. At a place edited fifty times three thousand pairs are a few hundred kinds.
  - `_held`: the cell of the node over one end holds the level 2 node over the other, one replaced since, or a node above, which an edit higher up leaves in its place. One end is enough, as a fault can lose the other half. A pair both ends lost is not put back: the cells do not say whether a fault lost it or a repair took it out.
  - `_joined` goes through the edits that made a level 2 node over either end, newest first, `_taken`, for one of three words:
    - A split's, that it was asked to cut the pair. It makes the node over each end anew, and its log row has the pair in `RemovedEdge`, `_cuts`. The edit is told by the root first over either node, whose `OperationID` cell is of the node's own time.
    - A merge's, that it joined the pair: a node it made holds, as of its time, a level 2 node over the other end, and the one it replaced held none until then, nor a node above one, `_put_in`. A merge of other pairs keeps what the replaced one held.
    - The ingest's, that it joined the pair: a level 2 node of its own held it from its beginning, `_ingested`. The ingest writes a node's cx edges with its first parent, in one row at one time, `_begun`, so no time of the whole graph is asked. Where a node's cells are all later, a migration wrote them, and the repair ends.
    - What a split gives the nodes it makes is no word: it gives each pair that reads active, by parents that can be wrong, one cut before or one that only touches among them.
    - A node with no edit, as no root names one, is of a chunk ingest built twice, or damage. Since the last word on a pair, one that lost it with a node over the other end can be a cut, and one that took it in can be a join. Where the word is a join, the first ends the edit with no repair, `DamagedHierarchy`; where it is none, the second does. Any other counts for nothing.
    - An edit finished after its process died has a node of each try, the first under no root: its log row's `OperationTimeStamp` cells hold the time of each.
    - An undo or a redo that cuts names its pairs in its own row, as a split does, `_asked_to_cut`: the undo of a merge every pair that merge made active. One that joins, the undo of a split or the redo of a merge, is a merge.
    - No root and no upper parent is asked whether a pair was joined again: at a damaged place one can be missing or wrong. A cell read as of an edit's time shows no later damage.
    - `_split_from` asks the same of what a supervoxel was split from, `FormerIdentity`: a cut of the whole is one of each part.
- `backed` says whether a true pair stands behind each cx edge it is given, all in the same reads.
  - `_met_below` meets most of the true ones: down one chain of children whose own cx edges lead across, to level 2. There an edge of the ingest between two nodes no edit made anew is one still, `untouched_joins`, since an edit makes the node at each end of a pair it cuts anew. No edge file is read for it, and a tree is mostly such edges.
    - A node is one no edit made when none of its supervoxels was ever under another. Its first supervoxel tells most that an edit did make, and only a node that one leaves is asked for every other: a node edited often lists thousands, each with a parent of every edit.
    - Of the pairs behind any other edge one is asked before the rest: nearly any of a true edge's tells it.
  - `_unjoined` tells the rest.
- `_parted` in `rejoin.py` takes a cx edge for true when it is `backed`, whichever end's cell holds it, and whether its ends climb to one root or to two.
  - The two ends' chunks must part at the edge's own layer, `_part_at`: one held at another layer stands for no pair there, whatever pair joins the two at theirs.
- `false_joins` in `check.py` asks the same of what holds together the children of each node a repair made, since an edge between two kept ones is in no cell the edit wrote. It proves as many edges as the groups need, `_still_needed`, by `backed`. A false one is told of the stored node it stands on, as `lone_holders` tells one, and where none can be told the new parent is `GROUP_APART`, which ends the edit.
- Cross edges alone are read, because an in-chunk edge never joins two level 2 nodes.
  - An edit that joins two level 2 nodes of one chunk makes them one node; one that cuts between them leaves the cut edge in the file between two nodes.
- No edge now means no edge when the faulty tree was made: edge files never change, and every fake edge ever stored is read.
- Fake edges, the edges merges add, are in `FakeEdges`, column family 4, which never expires.
  - Version 2 of the graph kept them in family 3, `FakeEdgesCF3`, which did not expire there; its migration copies every cell to family 4 at its own time stamp.
  - This version's family 3 expires and holds only a level 2 node's own supervoxel cross edges; no proof reads it.
- The strict run's resolution of a level 2 node's stale cx partner reads `edge_file_pairs` in `../../edges/utils.py`, the chunk's pairs alone, with no pair the open edit adds; those of the level 2 nodes the edit replaces in a read of their own, since the nodes it made list their supervoxels too.

### How does each repair work
| what the judging found | what the retry does | where it is decided |
|---|---|---|
| a node a sure finding names, inside the trees read | replaces it: a level 2 one over its supervoxels, one above by regrouping the children it keeps | `_damaged_in`, `_remade`, `CreateParentNodes._left_children` |
| a `STALE_NODE` each of whose supervoxels a live tree holds under another node, by the climb in which each parent lists its child, `listed_root` | drops it from each node listing it | `held_elsewhere`, `_damaged_in` |
| children two parents hold, of one object or of two, though a cx edge `_parted` takes for true joins them | the lower of the two parents keeps its child and takes the other's; two of one layer are one node, the one with more children taking the other's; a lower one hangs from a higher it would pass over; and so with the nodes each hung from, up to the first over both or the two roots, which are one node then; again until `_parted` finds none, since a child that goes under a lower parent can part from another partner | `rejoined`, `_Parents` |
| a `GROUP_APART` parent | replaces its children in its place, so the parent step regroups them | `_damaged_in` |
| a `NO_CHILD_EDGE` | replaces the node, and no partner for that finding alone, which says nothing against it | `_damaged` |
| a child a node lists whose stored parent is another node under a live root | the listing parent drops it and is replaced without it | `_damaged_in`, `_kept` |
| the same child whose stored parent sits under no live root, or that has none, one live node listing it | keeps it with that listing parent: `_correct` corrects its parent cell to the listing parent, by `correct_parent`, before any old row is read | `_moved_children`, `_correct`, `repair_edit` |
| a misplaced child, `PLACEMENT` | each node listing it drops it and is replaced without it | `_damaged_in`, `_kept` |
| a seed above level 2 keeping no child | each node listing it drops it and becomes a seed, until no seed is empty; the empty one's own row is not corrected, since what it held says what a cx edge holding it stood for | `_kept` |

- A seed keeps a child only when the child's stored parent is that seed and the seed does not drop it; a moved child counts as the parent's it goes to.
- Corrections hold from the edit's read time on: stale resolution reads a replaced node at its own time stamp, where its subtree is whole, and there storage answers as it was.
- What the repair drops with none in its place, `Seeds.gone`, counts among the nodes the edit replaces, `CreateParentNodes`' `dropped`, so a cx edge holding one is resolved from below as one holding any replaced node.
- `repair_edit` remakes the level 2 seeds and the level 2 parents of the edit's own supervoxels together.
  - `_listing` takes their supervoxels; one two of them list goes to its stored parent, else to the first.
  - `_touching_pairs` reads the pairs with an end among them from the edge files and fake edges of their chunks, `_CHUNKS_A_READ`, 64, chunks a read, past the open edit's memo.
  - A pair across chunks is kept when `still_edges` says it is one, one inside a chunk when both its ends lie in one old node, and each the edit adds; one the edit cuts is dropped, and one with an end in no live object.
  - `_remade` groups the supervoxels by the kept pairs inside one old node, and by the edit's added pairs inside one chunk; each group is a new level 2 ID.
  - `_cx` states each new level 2 ID's cx edges at every layer from the kept cross-chunk pairs, so no stored cx edge survives.
- `CreateParentNodes` then starts from the new level 2 IDs and rebuilds their ancestors as an edit does. Every upper seed and its ancestors are old IDs of it.
  - At each layer it also brings in the children the old IDs one layer up keep, `_left_children`, those no layer below has put under a new parent: an old ID may have no new node below it, when only kept children are left or its successor below skips above it.
  - So no node above level 2 is made over a fixed list, and children no cx edge joins come out under nodes of their own.
  - A new node over kept children alone carries the old identity of the node they were under, for the lineage.
  - Its siblings are each old parent's children as `_correct` corrected them, by `correct_children`, so a child a listing parent drops is no sibling.
  - `_kept_by_another_parent` reads a moved child's parent as corrected, its live listing parent, an old ID the edit replaces, so the sibling check does not count the child kept by another parent.
  - `_repaired_lineage` lets several new roots replace several old ones: each new root's lineage holds as former the roots that listed what is under it now, `_formers`, from `held`. One whose children another took has no node of its own among the new ones.
- `_checked` then runs the gate on the result; the rows are built only after it returns, so a retry that fails writes nothing.
- `repair_edit` gives the new root over the edit's added pairs first: a merge answers with all its new roots, and a viewer takes the first for the merged object.
- The retry refuses, nothing written:
  - a child two live nodes list while its stored parent sits under no live root, `LISTED_TWICE`;
  - a root that would keep no child;
  - any finding of the gate on the result, `DETACHED` among them.
- The judging reads the trees along its path, `read_tree`, again each time the path grows, its rows kept by the request; `get_stale_nodes` once for each path or frontier node; and stale resolution for the cx edges leaving the trees, once each.
- `_damaged` reads the roots of the stored parents of children another node lists once, through `check.roots_of` and `check.live`.
- Where that says no live tree holds a child, or `held_elsewhere` that none holds a supervoxel, `check.settled` reads the rows over it again, once: a row missing among them, or another answer, raises `LockingError`. No lock covers such a node, since the root to lock is not known.
- `Repair` records the live roots beside the edit's own that the rounds so far locked, `beside`, and the roots its round made, `rebuilt`, which the log texts read.

### What does each finding kind mean
| kind | raised by | repaired |
|---|---|---|
| `NO_REPLACEMENT` | the stale resolution above level 2, in the edit and in `judge_stored` | when sure: once `_unjoined` proves every partner it reports unjoined; a partner some pair joins is told as `PARTNER_APART` |
| `NO_SUPERVOXEL_EDGE` | the level 2 stale resolution, in the edit and in `judge_stored`; `_refuse_unbacked` on the new level 2 IDs; `_refuse_dropped` on a split's old ones; `no_supervoxel_edge` on the level 2 nodes with a cx edge cell in the write set; `lone_holders` | sure as read |
| `NO_CHILD_EDGE` | the stale resolution from a node's children; `lone_holders` | as `NO_REPLACEMENT` |
| `KEPT_PARTNER`, `KEPT_SIBLING` | the grouping | sure as read |
| `STALE_NODE` | `judge_stored`, on path and frontier nodes at level 2; a stale one above leads the path down to it; the path check, on each level 2 node of the tree the edit's record holds as stale | sure as read |
| `STALE_ABOVE` | the path check, on each node above level 2 of the tree the edit's record holds as stale | sure as read; the judging along it tells what is wrong under it |
| `FAILED_CHECK` | `_checked`, when `check_new_nodes` fails | never |
| `PARENT_LINK`, `LISTED_TWICE`, `PLACEMENT` | the path check, on path and frontier nodes, `LISTED_TWICE` on a child one of them lists, and `judge_stored`, likewise; `LISTED_TWICE` also `_moved_children` | sure as read; the one `_moved_children` raises fails the retry |
| `GROUP_APART` | the path check, on path and frontier parents, and `judge_stored`, likewise; a parent sharing a child with another by its own whole list, `own_groups` | when sure: once `_apart` proves its groups apart |
| `PARTNER_APART`, `PARTNER_ELSEWHERE` | the path check, on path and frontier nodes and a deep node's rows from its frontier layer up, and `judge_stored`, likewise; `PARTNER_APART` also the level 2 stale resolution, `refuse_left_out`, and `by_pairs` | sure as read |
| `CROSS_EDGES_NOT_LIFTED` | the path check, on new IDs | never; of the first run it is left out of the sort, as every kind no sort proves, and its stored nodes lead the judging; `lone_holders` tells the stored nodes behind it |
| `LINEAGE` | the path check | never; left out of the sort when it names only the first run's new IDs |
| `DETACHED` | the path check, in a retry | never: it fails the retry |
| `REPLACEMENT`, `ROOT_LINEAGE`, `CROSS_EDGE_WRITE` | `check_writes` | never |

- Sure as read: two stored rows contradict each other; a cx partner in another tree, kept apart, or kept by another parent shares no node one layer above the edge's layer with its node, so the edge or a parent over it is wrong. Both nodes are made anew, and true pairs say which.
- One unsure finding fails the whole edit, sure ones beside it included.

### What does a tree hold
- Two kinds of fact: a node's cx edges at each layer, and a parent link, kept in the child's parent cell and in the parent's child cell.
- A node's cx edges at a layer hold its cx partners there; a cx edge is a node and one cx partner.
- The grouping follows from the cx edges: the nodes a layer's cx edges connect share a parent.
- A wrong tree holds a wrong cx edge, a wrong link, or a grouping its cx edges do not give.

### What does an edit meet
| state | the edit fails with |
|---|---|
| a node's cx edges hold a cx partner it has no edge to | "Edge not found" |
| a node is listed by two parents | "inconsistent hierarchy": a partner has another parent |
| a child's parent cell holds a stale node | the same |
| two nodes hold each other as cx partners under different parents | the same |
| an object holds supervoxels no edge joins to it, or lacks ones an edge does | nothing: its shape is valid |

- A repair works on the state, since several causes write one state.
- "Edge not found" is repaired when no active supervoxel edge of a level 2 node backs the cx edge, or when `_unjoined` proves the edge to the partner false.
- A node two parents list, and a child whose parent cell holds a stale node, go with the stored parent when it sits under a live root, else with the one live listing parent.
- Two nodes under different parents, one holding the other as a cx partner, are taken as `_parted` finds them: with a true pair behind the cx edge their parents are one node; else both are replaced without it.
- The last is beyond a repair until an edit meets one of its cx edges.
- A branch left under a stale root is rejoined where a live node lists it or true pairs join its supervoxels to one: under no live object a pair joins nothing.

### Which causes are verified
| cause | what it writes | where |
|---|---|---|
| the stale search answers a stale cx partner with a node that has no edge to the searching node, and the write-back stores it | a cx edge with no supervoxel edge behind it | `graph/edges/stale.py` |
| the neighbour rewrite renames an old ID to a new ID by lineage, whichever new ID holds the edge | a cx edge with no supervoxel edge, carried onto a live node | `edits._update_neighbor_cx_edges_single` |
| the grouping reads no cx edge of a node it brings in from outside its node set | a child left under a stale parent; a merge that ends with two roots | `edits.CreateParentNodes._get_connected_components` |
| the neighbour rewrite puts the one new ID of an old ID's layer in its place, though another part of it has a parent that passes over that layer | a cx edge held from one side alone: the partner loses that part | `edits._keep_passed_over` |

- Each was shown by one logged edit replayed read-only on two code trees that differ by that cause alone.
- Each is fixed in this code; a tree written before the fixes can still hold what they wrote.
- A grouping that takes a node another parent holds follows from the first cause.
- Each rebuild above a wrong cx edge copies it upward.

### What was checked and is no cause
| suspect | what its check on a production graph found |
|---|---|
| workers' clocks out of step | no root replaced at a time not after its creation |
| two edits on one root at once | no root with two successors |
| rows left by an earlier build of a chunk | common; an edit reads the latest parent and never the older one |
| a migration from version 2 | none of its marks on stale nodes |
| a supervoxel split inside an edit | none can run where the graph has no OCDBT segmentation |

### How is a suspected cause verified
- A fault read in the code is a suspect until one logged edit shows it.
- That edit is replayed read-only, on the table's rows as they stood at its time, on two code trees that differ by the suspect alone.
- It is a cause when the edit writes a wrong tree on one and a right one on the other.
- A replay stands for production only when it rebuilds the nodes, cx edges and roots production stored for that edit.
- A merge's log holds the pair the user gave and not the edges the merge added, so a merge's replay is exact only when the two agree.

### What was tried and removed
- Adopting a child another live parent holds: no stored fact proves it, and the parent step refuses it as `KEPT_SIBLING` or `KEPT_PARTNER`.
- Repairing inside the edit's first run: that run raises at the first damage it meets, so it saw only part of what the trees hold.
- Rebuilding every locked tree whole: it read the edge file of every chunk under every tree.
- Making a damaged node above level 2 anew over the list of children it keeps: the grouping claims the same children through the cx edges of a node beside it, and the clash holds no stored damage to repair in another round.
- A guard on the older column family of fake edges: version 2 never expired it and the migration copies it, so no edge is missing.
- Telling an edge by the parents over its ends, in the proofs and in the rebuild: at a damaged place they are the damage. Of 328 repaired edits of a production graph 104 left parts of one object apart; asked for the nodes made anew alone, they joined in 29 of 332 parts nothing joins.
- Taking a pair the level 2 cells hold for an edge with no word of the log: pairs a proofreader had cut at one spot, up to six times, were held again.
- Telling a cut pair joined again by the roots since, each named in place of those it replaced: a parent that walk needs can be the one that is missing, and 35 of 338 stored damaged edits failed in it.
- Telling it by any later merge whose node holds the pair: a merge elsewhere in the node keeps what a split gave back.
- Taking what a split gave for an edge: on a tree damage mixed up it gives pairs that only touch, and the repair then joins two objects by them.
- Asking both ends for a pair a node above level 2 holds: an edit can leave a true edge in one end's cell alone, by such a node, and the repair parted what it joined.
- Telling the edit that made a node by the log rows of the node's time, where no root names it: the log has no order of times, so storage goes through every row, more than a minute on a production graph.
- Reading what a node a cell holds lies over by its list as the repair has corrected it: an edge held by such a node alone was lost once the repair took a child from it, and a merge left the parts it joined apart.
- Proving each edge alone, and each with the edge files at both its ends: a hundred proofs one after another took up to 16 s of a repair, and the files of a large object's edges 2 GB of memory.
- Judging by history every edge of the nodes a repair keeps: a pair cut in an object that stayed whole was a finding there, and each such node a round of its own, up to five where one does. Two sound trees of one object differed by it alone.
- Telling each pair's history alone: at a place edited fifty times every pair went through fifty edits, and a repair there took over two minutes.
- Rejoining a left-behind branch by a merge: its nodes no longer fit the live tree, and the checks refuse most such merges.
- Failing a repaired split whose cut pairs still share a root: a split cuts edges near its points, and an object other edges hold together stays whole, so the rule refused repairs whose trees were sound.
- Reading a large side's edge files whole: such a proof costs minutes inside one request.
- A cap on the level 2 nodes of a side: a side past it was never decided, whatever its contact.

### Which rules bind a change here
- A first run never repairs: it carries no `Repair`, and its only act on damage is to raise.
- A run that meets no damage writes what it would with no repair: the retry runs only after a raise, `detached` and `_left_children` act only in a retry, a plain edit states no correction, so its reads are unchanged, and `REPAIRED` goes on the retry's rows alone.
- A round's run starts only when every finding is sure and every root involved is locked.
- No earlier check's condition or message changes without the owner's word.
- A repair acts only on sure findings, records what it made in `Repair`, and its result passes the gate.
- A kind added to a sure set needs tests: the retry written when it is sure, the edit failed with no repair when it is not, and failed when an unsure finding stands beside it.
- A test helper takes the ids it needs, never the fixture's supervoxel mapping.
