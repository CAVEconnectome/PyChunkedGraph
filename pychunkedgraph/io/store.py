"""
The one tensorstore store per folder and process that every read and write of
`pychunkedgraph.io` goes through.
"""

import os

import tensorstore as ts

# folder -> its tensorstore store, opened on first use and kept for the process.
_kept_stores = {}

# The process that opened the first kept store, None until one is opened. tensorstore
# aborts a forked child that uses it after its parent read through it, so no store
# serves another process.
_kept_pid = None


def kept_store(folder: str) -> ts.KvStore:
    """The folder's kept store, opened on first use, in the process that opened the
    first store.

    In any other process, a child forked after its parent opened a store, it raises
    `RuntimeError` before tensorstore is touched, where tensorstore would abort the
    child.
    """
    global _kept_pid  # pylint: disable=global-statement
    pid = os.getpid()
    if _kept_pid not in (None, pid):
        raise RuntimeError(
            f"pychunkedgraph.io: process {pid} was forked after process {_kept_pid} "
            "read through tensorstore, which aborts a forked child that uses it; start "
            "the child by spawn or forkserver, or fork before the parent's first io call"
        )
    store = _kept_stores.get(folder)
    if store is None:
        _kept_pid = pid
        store = ts.KvStore.open(folder.rstrip("/") + "/").result()
        store = _kept_stores.setdefault(folder, store)
    return store
