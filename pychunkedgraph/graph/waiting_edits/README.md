# Edits that wait

[What is this for](#what-is-this-for) · [Which words mean what](#which-words-mean-what) · [What happens to an edit on a busy object](#what-happens-to-an-edit-on-a-busy-object) · [Which edits go together](#which-edits-go-together) · [What if merges overlap](#what-if-merges-overlap) · [What does each person get back](#what-does-each-person-get-back) · [What if there are many servers](#what-if-there-are-many-servers) · [What if something fails](#what-if-something-fails) · [What always holds](#what-always-holds) · [What does the log hold](#what-does-the-log-hold) · [How is it turned off](#how-is-it-turned-off) · [Where does each part live](#where-does-each-part-live)

### What is this for
- Only one edit at a time can change an object, so two people who edit one object at once meet.
- Without this, the second edit is refused after 3.5 seconds, even when the object came free by then.
- With this, the second edit waits for its turn, and merges that wait for the same objects are made in one go.
- Twenty real merges sent at once were all made in 3.4 seconds. Before, 12 of them were made, in 11.3.
- An edit that meets nobody runs as it always did: nothing here is read or written for it.

### Which words mean what
| word | meaning |
|---|---|
| busy object | one that another edit holds locked, or has not finished writing |
| to wait | to look again every 0.2 seconds until the object is free, for 10 seconds at most |
| to link up | two merges link up when they share an object, or when other waiting merges connect them |
| a set | all the waiting merges that link up with one another |
| combined operation | the one edit that makes the merges of a set |

### What happens to an edit on a busy object
1. The edit asks for its objects and is refused, because another edit holds one of them.
2. It waits, and looks at its objects every 0.2 seconds. When the other edit replaces an object, it follows the new one.
3. As soon as its objects are free, it goes. A merge first looks for other merges that wait, and takes along those of its set.
4. After 10 seconds without a turn it gives up, with the error of an edit whose object is locked. The time stands still while another edit makes it.

- Nobody hands out turns: whichever edit first sees its objects free goes next.

### Which edits go together
| edit | goes | why |
|---|---|---|
| a merge of two objects by one pair of points | with the others of its set | what it asks holds whatever was merged before it |
| a split, an undo, a redo | alone, at its turn | what it cuts or joins is worked out on the object as it is then |
| a merge asked with `remesh` or `priority` off | alone | merges made together send one message, which asks the same for all |
| a merge from a script | alone | a script sends no such message |
| a merge whose set failed as one edit | alone | what failed can concern one of them only |

- Merges made together activate the edges they would one after another, in the order the combined operation lists them.
- The object that comes out is the same as if they were made one by one.

### What if merges overlap
Six objects, `A` to `F`, all busy, and five merges that wait for them:

```
A ── B ── C          D ── E ── F
 AB    BC              DE   EF           then CD arrives
```

| case | what happens |
|---|---|
| `AB` and `BC` share `B` | they are one set, made as one edit |
| `AB` and `DE` share nothing, and nothing connects them | they are two sets, made at the same time, each as one edit |
| `CD` waits before either set went | it connects them: all five are one set, made as one edit |
| `CD` arrives while both sets are being made | it waits for both, then joins what they made |
| more merges arrive while a set is being made | they wait for the object it makes, and the first to find it free takes the others along |
| `AB` and `CD` start at the same moment, while `BC` waits | each goes alone, on its own two objects, and `BC` then joins what they made |
| `AC` waits beside `AB` and `BC` | two of the three make one object of them all; the third is told that its two points are in one object |
| a split of `B` waits among them | it goes alone, before or after them; the merges then act on the objects it left |

- There is no list of sets and none is made ahead: a set is worked out at the moment one of its merges goes.
- A merge is never made twice, and never told that it failed while another edit makes it.

### What does each person get back
- Each request is answered on its own, with its own operation ID, by the server it was sent to.
- Merges made together get the same new root, that of the one object they made.
- Every merge keeps its own place in the change log, with the person who asked for it, and can be undone alone.
- Merges made together share one root and one time, so no state between two of them can be looked at.

### What if there are many servers
- Servers share no memory, none is in charge, and any number of them can run.
- A merge that waits marks its own row of the operation log, so any server finds it there.
- Whoever goes first locks the objects, finds the marked merges and claims each it takes along. Two servers can never claim the same merge.
- The server a merge was sent to sees on that row that it is being made, waits for the end, and answers its person.

### What if something fails
| what | then |
|---|---|
| the combined operation fails, as on a damaged object | nothing of it is written, and each merge goes alone, with a repair of its own |
| the server of a merge that waits dies | another edit can take the merge along for 3 minutes more, until its mark runs out; after that nobody makes it |
| the server that makes a set dies before it writes | its locks run out after 3 minutes, and the merges it took along go by themselves |
| the server that makes a set dies while it writes | the next edit on those objects finishes the whole set, as it does any edit that died so |
| an edit gets no turn in 10 seconds | its person sees the error of a locked object, and nothing was changed |

### What always holds
| what always holds | why | kept by |
|---|---|---|
| a merge is made once at most, whichever servers see it wait and whichever die | every server can see the same merge wait | the claim on its log row, which only one can take, `locked.py` |
| whoever makes a merge holds both its objects, from before it decides to until the merge is written | another edit can change them between a look and a lock | `waiting.py` |
| nobody is told that their merge failed while another edit makes it | they would ask for it again | `waiting.py` |
| servers share storage and nothing else: there is no list of who waits, no order and no server in charge | any of them can stop at any moment | each look reads the log and the objects again |
| nothing is read from the order of operation IDs, or from the clock of a server | how IDs are handed out can change, and clocks differ | the claims and the locks, which storage itself checks |
| an edit that meets nobody asks storage for nothing more than it would without this | most edits meet nobody | `execute` in `waiting.py` |
| the code of edits knows nothing of waiting | it can be turned off, and no fault in it reaches an edit that goes alone | `pychunkedgraph/tests/graph/test_imports.py` |

### What does the log hold
| row | holds |
|---|---|
| of a merge | who asked, what was asked and, once it is made, the ID of the combined operation it was made in |
| of the combined operation | the IDs of its merges, in order, the new root, the time and any failure; no person's name |

- So the row of a merge tells why, and the row of the combined operation tells what came of it.
- A version of the server from before this one cannot read a combined operation: after going back to one, the change log of an object with such a merge does not open.

### How is it turned off
- `PCG_WAITING_EDITS_ENABLED=0` on the server; `false`, `no` and `off` do the same. It is on unless set so.
- Then no edit waits: each asks for its object seven times, half a second apart, and is refused.
- Combined operations made before stay in the log, and are read, undone and finished all the same.

### Where does each part live
| part | file |
|---|---|
| the wait of one edit, and who goes when | `waiting.py` |
| the locks that say who waits and who holds what | `locked.py` |
| several merges made as one edit, and their undo | `combined.py` |
| which edges each of those merges makes active | `activated.py` |
| the log read merge by merge, for the change log | `log.py` |

- [`CLAUDE.md`](CLAUDE.md) holds what a change to this code must keep, in detail.
- [The edits package](../edits/README.md) says how one edit runs, and what becomes of one whose process died.
- The tests are in `pychunkedgraph/tests/graph/waiting_edits/`.
