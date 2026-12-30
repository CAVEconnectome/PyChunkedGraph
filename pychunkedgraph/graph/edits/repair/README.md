# The gate and the repair

[What is this for](#what-is-this-for) · [Which words mean what](#which-words-mean-what) · [What does damage look like](#what-does-damage-look-like) · [What happens in an edit](#what-happens-in-an-edit) · [What does the gate check](#what-does-the-gate-check) · [How is it known what belongs together](#how-is-it-known-what-belongs-together) · [What is not repaired](#what-is-not-repaired) · [What does a person see](#what-does-a-person-see) · [What always holds](#what-always-holds) · [How is it turned off](#how-is-it-turned-off) · [What to read next](#what-to-read-next)

### What is this for
- A graph takes a great many edits over the years. Some of them, made by an older version of the code or by a server that stopped halfway, left a place where the graph contradicts itself. Such a place is damage.
- Damage spreads: an edit that builds on it writes new nodes that are wrong too.
- The gate checks every edit before it is written, and stops one that would write damage or build on it.
- The repair mends the damage an edit meets, as part of that edit, so that people can go on working there.
- Nothing searches a graph for damage. A damaged place that nobody edits stays as it is.

### Which words mean what
| word | meaning |
|---|---|
| tree | how an object is kept: its parts, larger and larger ones, up to the whole object; [the graph](../../README.md#how-is-an-object-kept) shows one |
| parent | the next larger part that a part belongs to |
| damage | two stored facts that cannot both be true |
| sure | said of damage that the stored facts prove; what is not sure is never acted on |
| pair | two supervoxels that touch; it holds when the build or a merge joined it and nobody asked to cut it since |

### What does damage look like
```
      P           Q          P lists b as a part of it,
    /   \       /   \        and so does Q:
   a     b     b     c       b can be in one object only
```

| damage | what comes of it | what the repair does |
|---|---|---|
| a part that two parents list | it is in two objects at once | gives it to the one it belongs to |
| a part that another object took along | one object lacks it, and the other has too much | gives it back |
| an edge to a node that is gone | edits near it are refused | leads the edge to what took the node's place, or drops it when nothing joins the two |
| an edge between two parts that nothing joins | two things hang together as one object | drops the edge |
| an edge that one of its two sides has lost | the object comes apart at a later edit | gives it back to that side |
| parts of one object that nothing holds together | two things are one object | makes each an object of its own |
| a part that was replaced, listed beside what took its place | the same supervoxels are there twice | drops the old one |

### What happens in an edit
1. The edit builds its new tree, and the gate checks it. Nearly always nothing is wrong, and the edit is written.
2. When it meets damage, nothing is written. The repair goes through the trees along the edit's path and lists what contradicts.
3. If one thing on that list is not sure, the edit fails. To refuse an edit is better than to guess.
4. The repair locks every object the damage leads to, so nobody changes them in the meantime, and looks at them once more.
5. It builds the tree again with the edit in it, and where the damage was it goes by the pairs of supervoxels alone.
6. The gate checks this tree as it does any other. When that meets damage further on, steps 2 to 5 run again, in six rounds at most.
7. Then all of it is written at once, the edit and the repair as one. Any other end writes nothing.

### What does the gate check
- The new nodes hold every part of the nodes they replace, each once, and no part is left without an object.
- Behind each edge of a new node stand two supervoxels that touch, and both sides of the edge know of it.
- No new node leads to one that the edit has just replaced.
- The new tree lists no part that an edit replaced earlier: its supervoxels would be in the object twice. The edit comes to know such parts as it looks up [old names](../../edges/README.md#what-happens-to-an-edge-when-a-node-is-replaced), and the gate goes by what it found.
- The new objects name all the objects they came from.
- The tree around the changed place does not contradict itself.

- It looks at what an edit writes and at what lies next to it.
- A split can take two parts from each other that an edge deeper down still joins, so there it looks below the parts next to the changed place as well. A merge takes none from each other but where damage makes it, and there it looks too.
- It looks at nothing else: every check costs every edit.
- So it does not see damage elsewhere in the object, nor what no stored fact tells.

### How is it known what belongs together
- Not by the parents. A wrong parent is what damage is, and of two facts that contradict, neither says which one is wrong.
- By the pairs of supervoxels. The build and every merge wrote down the pairs they joined, and the log of edits says what each split was asked to cut. The last word on a pair counts.
- So a repair gives back what damage took, and leaves cut what a person cut.
- A node that still names an old neighbour was joined to it once, so a pair that touches there and reads as cut can be an edge the tree has lost. That holds for this node alone: a merge makes one node of two, which then names the neighbours of both, and what a person cut from the one stays cut.
- When nothing tells whether a person or a fault parted a pair, the edit fails.

### What is not repaired
| what | why |
|---|---|
| damage where nothing stored says what is right | a guess would add damage that nobody sees |
| sure damage beside some that is not sure | what is not sure could change what the rest means |
| an object somebody else is editing just now | what is stored of it can be half an edit; asked again, the edit can pass |
| a split that has cut a supervoxel already | it cannot be made a second time |
| damage off the edit's path | the edit pays for what it changes, and the next edit there finds the rest |

### What does a person see
- An edit that repairs takes longer. Of 328 such edits of one large graph, half were done within about 5 seconds, and 99 of 100 within 16.
- One object can come out as several, and a part can move from one object to another. The history of each new object names those it came from.
- An edit that cannot be repaired is refused, and nothing was changed.
- The log of edits keeps, for each edit, what was found, what was mended, and how long the gate and the repair took.

### What always holds
| what always holds | why |
|---|---|
| what one object is, is told by the pairs people and the build joined, never by the parents over them | a parent is what damage gets wrong |
| a repair acts on what is proved, and anything less ends the edit | a guess would add damage |
| each object keeps every part it had, but for what the edit was asked | a tree can be free of contradictions and still hold the wrong parts |
| a repair writes over no object it does not hold locked | another edit may be writing it |
| a repair passes the same gate as any edit | it can be wrong too |
| an edit that meets no damage writes what it would without any of this | most edits meet none |

### How is it turned off
- `PCG_EDIT_GATE_ENABLED=0` on the server; `false`, `no` and `off` do the same. It is on unless set so, and read when the server starts.
- Then no edit is checked and none repaired. One that stumbles on damage while it builds its tree still fails; any other builds on it.

### What to read next
- [Edits](../README.md): what an edit is, step by step.
- [Edges](../../edges/README.md): what joins two supervoxels.
- [`CLAUDE.md`](CLAUDE.md): for a change to this code or a look into a failed edit, every kind of damage, what proves it, and what the log and an object's flag say.
