"""Tests for pychunkedgraph.io.bucket: files over a lane, each told by a stand-in for it."""

import pytest
from google.auth import exceptions
from kvdbclient import lanes

from pychunkedgraph.io import bucket

FOLDER = "gs://a-bucket/edges of/it"


class _Answer(lanes.Answer):
    """An answer that has come, `status` and `content`, or one that was lost."""

    def __init__(self, status: int, content: bytes = b"", lost: str = ""):
        self._told, self._lost = (status, memoryview(content)), lost

    def result(self):
        if self._lost:
            raise OSError(self._lost)
        return self._told


class _Host:
    """What `lanes.get` asks, with the files of `paths`: each `get`, as it was called."""

    def __init__(self, paths: dict[str, _Answer]):
        self.paths, self.asked = paths, []

    def get(self, origin, paths, headers, seconds):
        self.asked.append((origin, list(paths), headers, seconds))
        none = _Answer(404, b"<html>")
        return [self.paths.get(path, none) for path in self.asked[-1][1]]


class _Credentials:
    """Credentials that count how often they sign, and fail with `error` while it is set."""

    def __init__(self):
        self.signed, self.error = 0, None

    def before_request(self, request, method, url, headers):
        if self.error is not None:
            raise self.error
        self.signed += 1
        headers.update(authorization=f"Bearer {self.signed}")


@pytest.fixture
def credentials(monkeypatch) -> _Credentials:
    """This process's, as they are found from here on."""
    found = _Credentials()
    monkeypatch.setattr(bucket.google.auth, "default", lambda scopes: (found, "p"))
    monkeypatch.setattr(bucket, "_SIGNER", bucket._Signer())
    return found


@pytest.fixture
def host(monkeypatch, credentials) -> _Host:
    """What the lanes ask from here on, which holds one file of `FOLDER`."""
    held = _Host({"/a-bucket/edges%20of/it/one": _Answer(200, b"content")})
    monkeypatch.setattr(lanes, "usable", lambda: True)
    monkeypatch.setattr(lanes, "get", held.get)
    return held


def test_files_are_asked_for_at_once_as_who_the_process_is(host):
    one, none = bucket.ask(FOLDER + "/", ["one", "none"])
    assert (bucket.content(one), bucket.content(none)) == (b"content", None)
    paths = ["/a-bucket/edges%20of/it/one", "/a-bucket/edges%20of/it/none"]
    headers = (("authorization", "Bearer 1"),)
    origin = "https://storage.googleapis.com"
    assert host.asked == [(origin, paths, headers, bucket._FILE_S)]


@pytest.mark.parametrize(
    "answer",
    [
        _Answer(403, b"part"),
        _Answer(500, b"part"),
        _Answer(206, b"part"),
        _Answer(200, b"part", lost="reset"),
    ],
)
def test_any_answer_but_a_file_or_none_tells_of_neither(host, answer):
    """An error's own text is never taken for a file, nor half of one."""
    host.paths["/a-bucket/edges%20of/it/one"] = answer
    (asked,) = bucket.ask(FOLDER, ["one"])
    with pytest.raises(bucket.Unread):
        bucket.content(asked)


def test_what_a_lane_can_read_none_of(host, monkeypatch):
    for folder in ("file:///a/b", "s3://a/b", "memory://a"):
        assert bucket.ask(folder, ["one"]) is None
    monkeypatch.setattr(lanes, "usable", lambda: False)
    assert bucket.ask(FOLDER, ["one"]) is None
    assert not host.asked


class TestSigning:
    def test_who_asks_is_proved_anew_for_files_asked_anew(self, host):
        """So a token its maker has replaced is never sent again."""
        for signed in (1, 2):
            bucket.ask(FOLDER, ["one", "two"])
            assert host.asked[-1][2] == (("authorization", f"Bearer {signed}"),)

    def test_a_process_with_no_credentials_looks_for_them_once(self, host, monkeypatch):
        looked = []

        def default(scopes):
            looked.append(scopes)
            raise exceptions.DefaultCredentialsError("none")

        monkeypatch.setattr(bucket.google.auth, "default", default)
        assert bucket.ask(FOLDER, ["one"]) is bucket.ask(FOLDER, ["one"]) is None
        assert len(looked) == 1 and not host.asked

    def test_one_failure_to_sign_is_not_for_good(self, host, credentials):
        credentials.error = exceptions.RefreshError("not now")
        assert bucket.ask(FOLDER, ["one"]) is None
        credentials.error = None
        assert bucket.content(*bucket.ask(FOLDER, ["one"])) == b"content"
