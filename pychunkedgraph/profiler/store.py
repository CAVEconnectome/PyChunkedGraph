"""One store for the artifacts that help debug a graph or make it faster.

Each kind of artifact lives under
`{parent of the mesh dir}/graphene_diagnostics/{graph_id}/{kind}`, a sibling of the
mesh dir: remeshing writes there, so it is the one location a server is sure to write,
which a watershed path repointed elsewhere need not be.

The store is best effort: nothing in it is critical, so no function here raises. A
failure logs one warning and reads as no store or no object.
"""

import functools
from typing import Callable, Optional

from pychunkedgraph import get_logger

logger = get_logger(__name__)

ROOT = "graphene_diagnostics"


def best_effort(on_failure: Callable[[], object]) -> Callable[[Callable], Callable]:
    """Make a diagnostics operation unable to raise: a failure logs one warning, and the
    call answers `on_failure()`, what the operation answers with nothing to give."""

    def guard(operation: Callable) -> Callable:
        @functools.wraps(operation)
        def guarded(*args, **kwargs):
            try:
                return operation(*args, **kwargs)
            except Exception as err:  # pylint: disable=broad-exception-caught
                logger.warning(f"diagnostics {operation.__name__} failed: {err}")
                return on_failure()

        return guarded

    return guard


def _mesh_parent(cg) -> Optional[str]:
    """The path holding the graph's mesh dir; None when it cannot be told.

    A mesh dir stored as a full path stands as it is; a bare name sits under the
    watershed path.
    """
    mesh_dir = str(cg.meta.custom_data.get("mesh", {}).get("dir") or "").rstrip("/")
    if "://" in mesh_dir:
        return mesh_dir.rsplit("/", 1)[0]
    watershed = getattr(cg.meta.data_source, "WATERSHED", None)
    if not watershed:
        return None
    return "/".join([watershed.rstrip("/"), *mesh_dir.split("/")[:-1]])


@best_effort(lambda: None)
def store_dir(cg, kind: str) -> Optional[str]:
    """The directory of one kind of artifact for this graph; None with no mesh parent."""
    parent = _mesh_parent(cg)
    if parent is None:
        return None
    return f"{parent}/{ROOT}/{cg.graph_id}/{kind}"


@best_effort(lambda: None)
def put_json(
    cg, kind: str, name: str, payload: dict[str, object], compress: bool = False
) -> Optional[str]:
    """Write one JSON object into the store, gzipped at the fastest level with
    `compress`; the readers here take either. Returns its URL, or None when it fails."""
    base = store_dir(cg, kind)
    if base is None:
        return None
    from cloudfiles import CloudFiles

    encoding = {"compress": "gzip", "compression_level": 1} if compress else {}
    CloudFiles(base).put_json(name, payload, **encoding)
    return f"{base}/{name}"


@best_effort(lambda: None)
def get_json(cg, kind: str, name: str) -> Optional[dict[str, object]]:
    """Read one JSON object from the store; None when missing or unreadable."""
    base = store_dir(cg, kind)
    if base is None:
        return None
    from cloudfiles import CloudFiles

    return CloudFiles(base).get_json(name)


@best_effort(dict)
def get_jsons(cg, kind: str, prefix: str = "") -> dict[str, dict[str, object]]:
    """Every JSON object of one kind whose name starts with `prefix`, by its name; none
    when the graph has no store or the store cannot be read."""
    base = store_dir(cg, kind)
    if base is None:
        return {}
    from cloudfiles import CloudFiles

    files = CloudFiles(base)
    names = list(files.list(prefix=prefix))
    # An object removed between the listing and the read comes back as None.
    return {
        name: row for name, row in zip(names, files.get_json(names)) if row is not None
    }
