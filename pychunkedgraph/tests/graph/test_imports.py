"""
Which module may import which: the edit code takes from the repair package only its three
leaves, the records, the exception and the proof; `operation.py` alone wires in the gate;
the edges package knows nothing of the edits package; and no edit code knows of the edits
that wait or of the combined operation.
"""

import ast
from pathlib import Path

import numpy as np
import pytest

from ...graph.edits import edits

_GRAPH = Path(edits.__file__).resolve().parent.parent
_EDITS = "pychunkedgraph.graph.edits"
_REPAIR = f"{_EDITS}.repair"
#: What edit code takes from repair, and with it all these import from repair.
_TAKEN = tuple(f"{_REPAIR}.{one}" for one in ("exceptions", "records", "proof"))
_LEAVES = (*_TAKEN, f"{_REPAIR}.history")
_WAITING = "pychunkedgraph.graph.waiting_edits"


def _module(path: Path) -> str:
    """The dotted name of the module at `path`, a file under the graph package."""
    parts = path.relative_to(_GRAPH.parent.parent).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _imported(path: Path) -> set[str]:
    """Every module the file at `path` imports, by its dotted name, each once."""
    package = _module(path)
    if path.name != "__init__.py":
        package = package.rpartition(".")[0]
    names = set()
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                up = package.split(".")[: len(package.split(".")) - node.level + 1]
                base = ".".join([*up, *([base] if base else [])])
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names)
    return names


def _under(name: str, packages: tuple[str, ...]) -> bool:
    """Whether the dotted `name` is one of `packages` or inside one."""
    return any(name == one or name.startswith(f"{one}.") for one in packages)


def _repair_taken(path: Path) -> set[str]:
    """The dotted repair imports of the file at `path`, less the package itself."""
    return {n for n in _imported(path) if _under(n, (_REPAIR,)) and n != _REPAIR}


def test_edit_code_imports_only_the_repair_packages_leaves():
    """`edits.py`, `cutting.py`, `utils.py` and `sv_split` take records, exception, proof."""
    found = {}
    for path in sorted((_GRAPH / "edits").rglob("*.py")):
        if _under(_module(path), (_REPAIR,)):
            continue
        beyond = sorted(n for n in _repair_taken(path) if not _under(n, _TAKEN))
        if beyond:
            found[_module(path)] = beyond
    assert found == {}


def test_no_graph_module_outside_the_edits_package_but_operation_imports_repair():
    """`operation.py` wires the gate into the edit; no other graph module reaches repair."""
    found = []
    for path in sorted(_GRAPH.rglob("*.py")):
        module = _module(path)
        if _under(module, (_EDITS,)) or module == "pychunkedgraph.graph.operation":
            continue
        if any(_under(n, (_REPAIR,)) for n in _imported(path)):
            found.append(module)
    assert found == []


def test_the_edit_code_knows_nothing_of_edits_that_wait_or_are_combined():
    """An edit runs without either as it is: only the graph object, which starts each
    edit, and the reader of an object's history name the package."""
    found = {
        _module(path)
        for path in _GRAPH.rglob("*.py")
        if any(_under(name, (_WAITING,)) for name in _imported(path))
    }
    outside = {module for module in found if not _under(module, (_WAITING,))}
    graph = "pychunkedgraph.graph"
    assert outside == {f"{graph}.chunkedgraph", f"{graph}.segmenthistory"}


def test_the_combined_operation_and_its_log_know_nothing_of_a_wait():
    """Whoever puts merges together can have them made as one edit."""
    waits = tuple(f"{_WAITING}.{one}" for one in ("waiting", "locked"))
    for one in ("combined", "activated", "log"):
        taken = _imported(_GRAPH / "waiting_edits" / f"{one}.py")
        assert not any(_under(name, waits) for name in taken)


def test_the_reader_of_imports_sees_operation_import_the_repair_package():
    """The reader finds the importer the rules allow, so it reads what it should."""
    assert any(
        name.startswith(f"{_REPAIR}.") for name in _imported(_GRAPH / "operation.py")
    )


def test_repairs_leaves_import_nothing_else_of_repair():
    """The records, the exception, the history and the proof import from repair each
    other alone."""
    found = {}
    for leaf in _LEAVES:
        path = _GRAPH / "edits" / "repair" / f"{leaf.rpartition('.')[2]}.py"
        beyond = sorted(n for n in _repair_taken(path) if not _under(n, _LEAVES))
        if beyond:
            found[leaf] = beyond
    assert found == {}


def test_the_edges_package_imports_nothing_from_the_edits_package():
    """Stale resolution and the other edge modules know nothing of edits or repair."""
    found = {}
    for path in sorted((_GRAPH / "edges").rglob("*.py")):
        taken = sorted(n for n in _imported(path) if _under(n, (_EDITS,)))
        if taken:
            found[_module(path)] = taken
    assert found == {}
    assert _imported(_GRAPH / "edits" / "__init__.py") == set()


@pytest.mark.parametrize("edit", [edits.add_edges, edits.remove_edges])
def test_an_edit_function_called_with_no_check_raises(edit):
    """`check` is a required keyword: no caller can leave the gate out."""
    with pytest.raises(TypeError, match="check"):
        edit(None, atomic_edges=np.empty((0, 2), dtype=np.uint64))
