"""
A cache of edge files on the pod's disk, kept across edits within a cap.

Edge files are written once, by ingest, so a file kept here stays what its folder holds.
Each is kept as the folder holds it, zstd-compressed. An edit never fails on the cache:
the first `OSError` is logged and turns it off for the process.
"""

import fcntl
import functools
import hashlib
import logging
import os
import tempfile
import time
from typing import Dict, Iterator, List, Optional, Tuple

logger = logging.getLogger(__name__)

#: The cache's folder, set by a deployment; unset, `pcg-edge-files` in the system's
#: temporary directory.
DIR_ENV = "PCG_EDGE_CACHE_DIR"
#: The cache's cap in GB of 10^9 bytes, set by a deployment; unset, `DEFAULT_GB`; 0 turns
#: the cache off.
GB_ENV = "PCG_EDGE_CACHE_GB"
DEFAULT_DIR_NAME = "pcg-edge-files"
DEFAULT_GB = 2.0
GB = 10**9

#: No file is added while the filesystem has less than this share free.
FREE_FLOOR = 0.25
#: A put trims once the root's last trim, by any process, ended this many seconds ago.
TRIM_AFTER = 60
#: The share of the cap a trim leaves at most.
TRIM_TO = 0.9
#: The file in the root a trim holds locked, so one process trims at a time.
LOCK_NAME = ".lock"
#: The file in the root whose modification time is the end of its last trim.
STAMP_NAME = ".trimmed"
#: The prefix of a file being put, in the root until it is renamed into place.
PUT_PREFIX = ".put-"
#: A trim removes a file being put that is this many seconds old, left by a process
#: that died mid-put.
PUT_STALE_AFTER = 3600


class EdgeFileCache:
    """Edge files kept under `root`, by folder and name, within `cap_bytes`.

    A file's key is the SHA-256 of its folder and name, kept one subfolder deep, its
    first two hex digits, so the root holds at most 256 subfolders. A file's
    modification time is its last use, the order a trim removes files in.
    """

    def __init__(self, root: str, cap_bytes: int):
        self.root = root
        self.cap_bytes = cap_bytes
        # Set by the first OSError: the cache answers nothing and keeps nothing after.
        self._off = False

    def holds(self, folder: str, name: str) -> bool:
        """Whether the file is kept now; a trim can take it before it is read."""
        return not self._off and os.path.exists(self._path(folder, name))

    def get(self, folder: str, name: str) -> Optional[bytes]:
        """The file's bytes, its use recorded in its modification time; None for a file
        not kept."""
        if self._off:
            return None
        path = self._path(folder, name)
        try:
            with open(path, "rb") as kept:
                content = kept.read()
        except FileNotFoundError:
            return None
        except OSError as err:
            self._turn_off(err)
            return None
        try:
            os.utime(path)
        except FileNotFoundError:
            pass  # trimmed by another process since it was read
        except OSError as err:
            self._turn_off(err)
        return content

    def put(self, folder: str, name: str, content: bytes) -> None:
        """Keep the file, unless the filesystem has under `FREE_FLOOR` free.

        It is written under a temporary name in the root and renamed into place, so a
        reader sees a whole file or none. The put trims the cache when its last trim
        ended over `TRIM_AFTER` seconds ago, whatever processes made the puts since.
        """
        if self._off:
            return
        path = self._path(folder, name)
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if not self._has_room():
                return
            handle, temporary = tempfile.mkstemp(prefix=PUT_PREFIX, dir=self.root)
            try:
                with os.fdopen(handle, "wb") as out:
                    out.write(content)
                os.replace(temporary, path)
            except BaseException:
                _remove(temporary)
                raise
            if self._trim_due():
                self._trim()
        except OSError as err:
            self._turn_off(err)

    def _path(self, folder: str, name: str) -> str:
        key = f"{folder.rstrip('/')}/{name}".encode()
        digest = hashlib.sha256(key).hexdigest()
        return os.path.join(self.root, digest[:2], digest)

    def _has_room(self) -> bool:
        disk = os.statvfs(self.root)
        return disk.f_bavail >= FREE_FLOOR * disk.f_blocks

    def _trim_due(self) -> bool:
        """Whether the root's last trim ended over `TRIM_AFTER` seconds ago, or never
        ran."""
        try:
            trimmed = os.stat(os.path.join(self.root, STAMP_NAME)).st_mtime
        except FileNotFoundError:
            return True
        return trimmed < time.time() - TRIM_AFTER

    def _trim(self) -> None:
        """Remove the least recently used files until the cache holds at most `TRIM_TO`
        of its cap, and the root's files being put since `PUT_STALE_AFTER`, then stamp
        the root; a process that finds another trimming, or the trim done since it
        looked, leaves it."""
        with open(os.path.join(self.root, LOCK_NAME), "ab") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            if not self._trim_due():
                return
            top = _entries(self.root)
            _remove_stale_puts(top)
            files = sorted(_files(top))
            held = sum(size for _, size, _ in files)
            for _, size, path in files:
                if held <= TRIM_TO * self.cap_bytes:
                    break
                _remove(path)
                held -= size
            _touch(os.path.join(self.root, STAMP_NAME))

    def _turn_off(self, err: OSError) -> None:
        if not self._off:
            self._off = True
            logger.warning(
                "the edge file cache in %s is off for process %d: %s",
                self.root,
                os.getpid(),
                err,
            )


def _entries(folder: str) -> List[os.DirEntry]:
    with os.scandir(folder) as entries:
        return list(entries)


def _files(top: List[os.DirEntry]) -> Iterator[Tuple[int, int, str]]:
    """Each kept file's modification time in ns, size and path, from the root's
    entries `top`."""
    for folder in top:
        if not folder.is_dir():
            continue
        for entry in _entries(folder.path):
            try:
                if entry.is_file():
                    stat = entry.stat()
                    yield stat.st_mtime_ns, stat.st_size, entry.path
            except FileNotFoundError:
                continue


def _remove_stale_puts(top: List[os.DirEntry]) -> None:
    """Remove each file being put, among the root's entries `top`, that is over
    `PUT_STALE_AFTER` seconds old."""
    stale = time.time() - PUT_STALE_AFTER
    for entry in top:
        if not entry.name.startswith(PUT_PREFIX):
            continue
        try:
            if entry.stat().st_mtime < stale:
                _remove(entry.path)
        except FileNotFoundError:
            continue


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


def _touch(path: str) -> None:
    """Set the file's modification time to now, making it if missing."""
    with open(path, "ab"):
        pass
    os.utime(path)


# (root, cap) -> its cache, made on first use and kept for the process, so a cache
# turned off stays off.
_caches: Dict[Tuple[str, int], EdgeFileCache] = {}


@functools.lru_cache(maxsize=None)
def _gigabytes(value: str) -> float:
    """The cap in GB that `value` names; an unreadable one is logged once and is 0."""
    try:
        return float(value)
    except ValueError:
        logger.warning(
            "%s=%r is not a number: the edge file cache is off", GB_ENV, value
        )
        return 0.0


def from_environment() -> Optional[EdgeFileCache]:
    """The process's cache by `DIR_ENV` and `GB_ENV` as they are now, a deployment's
    over the default of `DEFAULT_GB` in `DEFAULT_DIR_NAME` under the system's temporary
    directory; None when the cap is 0."""
    root = os.environ.get(DIR_ENV) or os.path.join(
        tempfile.gettempdir(), DEFAULT_DIR_NAME
    )
    cap_bytes = int(_gigabytes(os.environ.get(GB_ENV, str(DEFAULT_GB))) * GB)
    if cap_bytes <= 0:
        return None
    cache = _caches.get((root, cap_bytes))
    if cache is None:
        cache = _caches.setdefault((root, cap_bytes), EdgeFileCache(root, cap_bytes))
    return cache
