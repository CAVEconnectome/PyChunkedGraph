"""Tests for pychunkedgraph.io.store: one tensorstore store per folder and process."""

import os
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from pychunkedgraph.io import store as io_store


class TestKeptStore:
    def test_a_folder_s_store_is_opened_once_and_kept(self, tmp_path):
        folder = f"file://{tmp_path}"
        kept = io_store.kept_store(folder)
        kept.write("one", b"1").result()
        assert io_store.kept_store(folder) is kept
        assert (tmp_path / "one").read_bytes() == b"1"


def _forked(child) -> int:
    """Fork, run `child` in the child, and answer the child's wait status; the child
    exits with what `child` answers, or 4 when it raises anything else."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        pid = os.fork()
    if pid == 0:
        code = 4
        try:
            code = child()
        finally:
            os._exit(code)  # pylint: disable=protected-access
    _, status = os.waitpid(pid, 0)
    return status


class TestForkedChild:
    @pytest.mark.parametrize("folder", ["the parent's", "a new one"])
    def test_a_child_forked_after_a_read_raises_and_is_not_aborted(
        self, tmp_path, folder
    ):
        parent_s = f"file://{tmp_path}/parent"
        io_store.kept_store(parent_s).write("x", b"parent").result()
        assert io_store.kept_store(parent_s).read("x").result().value == b"parent"
        child_s = parent_s if folder == "the parent's" else f"file://{tmp_path}/child"

        def child() -> int:
            try:
                io_store.kept_store(child_s).read("x").result()
            except RuntimeError as err:
                return 0 if "forked" in str(err) else 2
            return 3

        status = _forked(child)
        assert os.WIFEXITED(status), f"the child died of signal {os.WTERMSIG(status)}"
        assert os.WEXITSTATUS(status) == 0
        assert io_store.kept_store(parent_s).read("x").result().value == b"parent"


# A work-horse's life: a parent imports io and reads nothing, then forks a child that
# writes and reads edges and components through its own store. Exits 0 when the child
# exited 0.
FORKED_AFTER_THE_IMPORT_ALONE = """
import os, sys, traceback, warnings
import numpy as np
from pychunkedgraph.graph.edges import EDGE_TYPES, Edges
from pychunkedgraph.io import components, edges
folder = sys.argv[1]
with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    pid = os.fork()
if pid == 0:
    code = 1
    try:
        xyz = np.array([1, 2, 3])
        edges_d = {t: Edges([1], [2], affinities=[0.5], areas=[7]) for t in EDGE_TYPES}
        edges.put_chunk_edges(folder, xyz, edges_d, 3)
        read = edges.get_chunk_edges(folder, [xyz])[EDGE_TYPES.in_chunk]
        components.put_chunk_components(folder, [{np.uint64(3), np.uint64(4)}], xyz)
        mapping = components.get_chunk_components(folder, xyz)
        same = read.get_pairs().tolist() == [[1, 2]] and set(mapping) == {3, 4}
        code = 0 if same else 2
    except BaseException:
        traceback.print_exc()
    finally:
        os._exit(code)
_, status = os.waitpid(pid, 0)
print(status)
sys.exit(0 if os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0 else 1)
"""


class TestWorkHorse:
    def test_a_child_forked_after_the_import_alone_reads_and_writes(self, tmp_path):
        root = Path(io_store.__file__).resolve().parents[2]
        path = os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))
        done = subprocess.run(
            [sys.executable, "-c", FORKED_AFTER_THE_IMPORT_ALONE, f"file://{tmp_path}"],
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": path},
            cwd=root,
            timeout=300,
            check=False,
        )
        assert done.returncode == 0, (done.stdout, done.stderr)
        assert (tmp_path / "edges_1_2_3.proto.zst").exists()
        assert (tmp_path / "components_1_2_3.proto").exists()


def test_a_process_other_than_the_store_s_is_refused(tmp_path, monkeypatch):
    """What a forked child meets, seen from inside the process coverage measures."""
    io_store.kept_store(f"file://{tmp_path}")
    child = os.getpid() + 1
    monkeypatch.setattr(os, "getpid", lambda: child)
    with pytest.raises(RuntimeError, match="was forked after process"):
        io_store.kept_store(f"file://{tmp_path}")
