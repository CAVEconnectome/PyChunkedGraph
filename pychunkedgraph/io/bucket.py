"""
Files of a Google bucket, read over the calling thread's lane, beside its calls to storage.

A lane reads a file in one way alone: whole, with this process's own credentials. What it
cannot read so is the caller's to read by `store.kept_store`.
"""

import os
from typing import Iterable
from urllib.parse import quote

import google.auth
from google.auth import environment_vars, exceptions
from google.auth.transport import requests as auth_requests
from google.oauth2 import service_account
from kvdbclient import lanes

_ORIGIN = "https://storage.googleapis.com"
_SCOPES = ["https://www.googleapis.com/auth/devstorage.read_only"]
#: The most seconds a file is waited for.
_FILE_S = 60.0
#: The most files asked for at once here. They share one connection, which brings some
#: 150 MB a second: more come sooner over the many a folder's kept store opens.
_MOST = 12


class Unread(Exception):
    """A file that a lane could not tell the content of, nor that there is none."""


class _Signer:
    """What proves to every bucket who asks: the process's own credentials."""

    def __init__(self) -> None:
        self._credentials = None
        #: Whether the process was found to have none.
        self._none = False

    def find(self):
        """The credentials, kept once found; None where there are none now. Those of a key
        file sign each token themselves, as Bigtable's client has them do, so no host is
        asked for one."""
        if self._credentials is None and not self._none:
            try:
                found, _ = google.auth.default(scopes=_SCOPES)
            except exceptions.DefaultCredentialsError:
                self._none = True
                return None
            except exceptions.GoogleAuthError:
                return None
            if isinstance(found, service_account.Credentials):
                found = found.with_always_use_jwt_access(True)
            self._credentials = found
        return self._credentials

    def headers(self) -> tuple[tuple[str, str], ...] | None:
        """The headers that prove it, asked of the credentials each time, whose it is to
        say whether a token is still good; None where nothing can now."""
        credentials, headers = self.find(), {}
        if credentials is None:
            return None
        try:
            request = auth_requests.Request()
            credentials.before_request(request, "GET", _ORIGIN, headers)
        except exceptions.GoogleAuthError:
            return None
        return tuple(headers.items())


_SIGNER = _Signer()


def read_key() -> None:
    """Read the key file this process is given, if any, before a file is asked for: those
    it forks later have it too. With none given, credentials are looked for on hosts that
    may not answer, which waits for the first file."""
    if os.environ.get(environment_vars.CREDENTIALS):
        _SIGNER.find()


def ask(folder: str, names: Iterable[str]) -> list[lanes.Answer] | None:
    """Each file of `names` in `folder`, asked for at once, what comes of it told by
    `content`; None where a lane can read none of them: another kind of folder, no lanes,
    or no credentials; and where they are more than `_MOST`."""
    names = list(names)
    if not folder.startswith("gs://") or len(names) > _MOST or not lanes.usable():
        return None
    headers = _SIGNER.headers()
    if headers is None:
        return None
    path = "/" + folder.removeprefix("gs://").rstrip("/") + "/"
    return lanes.get(_ORIGIN, [quote(path + name) for name in names], headers, _FILE_S)


def content(asked: lanes.Answer) -> memoryview | None:
    """The bytes of a file `ask` asked for, waited for, or None where there is no such
    file. Raises `Unread` for any other answer."""
    try:
        status, given = asked.result()
    except OSError as error:
        raise Unread(str(error)) from error
    if status not in (200, 404):
        raise Unread(f"HTTP status {status}")
    return given if status == 200 else None
