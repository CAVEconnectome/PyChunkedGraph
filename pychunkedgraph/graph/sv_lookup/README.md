# Which supervoxel did a person click

[What is this for](#what-is-this-for) · [Where can a person click](#where-can-a-person-click) · [How is the supervoxel found](#how-is-the-supervoxel-found) · [What if nothing is found](#what-if-nothing-is-found) · [What always holds](#what-always-holds) · [What to read next](#what-to-read-next)

### What is this for
- A merge or a split starts with a click. The viewer sends the place of the click, and the edit needs the supervoxel there.
- The viewer sends an ID too: for a click on a slice the supervoxel the person saw there, and for one in 3D the object.
- Where [supervoxels can be split](../edits/sv_split/README.md), the one the person saw can be out of date: the picture can be minutes old, and an edit since then may have cut it. There the answer is read anew from the segmentation, at the place of the click.

### Where can a person click
| click | what it hits |
|---|---|
| on a flat slice of the image | exactly one voxel, and so one supervoxel |
| on an object's surface in 3D | a point of the mesh, which is smoothed and can lie a little outside the object |

```
      image slice                       3D surface

   ┌───────────────┐                 ____
   │   ███████     │               /      \  ×  the click, just outside
   │   ███×███     │              |  object |
   │   ███████     │               \ ____ /
   └───────────────┘
   × is in the object              the nearest voxel of the object is meant
```

### How is the supervoxel found
1. For a click on a slice, the supervoxel the person saw is the answer. Zoomed out, the picture is coarser than the segmentation, which can have a neighbour at that very place.
2. Where supervoxels can be split, the answer is the one the segmentation has at the place.
3. For a click in 3D, the supervoxel at the place is the answer when it belongs to the object that was clicked.
4. When it does not, the voxels around the point are searched, first close by, then further, in four steps. The nearest one that belongs to the object gives the answer.

- The object that was clicked only says what to search for. It is never taken as the answer.
- Where the segmentation is needed, it is read at all points in one read.

### What if nothing is found
- When no voxel of the object lies near a 3D click, the edit is refused, and the person clicks again. The furthest step is about 28 voxels.

### What always holds
| what always holds | why |
|---|---|
| a supervoxel the viewer sends is the answer only where none can be split | the viewer's picture may be older than the last edit |
| nothing is searched for around a click on a slice | it lies on what is meant, not beside it |
| the search ends at the first step that finds something | a near voxel is meant, and a wider read costs time |
| all points are looked up together | an edit with many points must not read once for each |

### What to read next
- [Edits](../edits/README.md): what happens with the supervoxel then.
- [`CLAUDE.md`](CLAUDE.md): for a change to this code, what each part does and what a lookup may cost.
