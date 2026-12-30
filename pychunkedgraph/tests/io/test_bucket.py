"""Tests for pychunkedgraph.io.bucket: files over a lane, each told by a stand-in for it."""

import json

import google.auth
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from google.auth import environment_vars, exceptions, jwt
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


@pytest.fixture
def key_file(tmp_path, monkeypatch, credentials) -> str:
    """Whose key file this process is given from here on, in place of `credentials`."""
    whose, form = "someone@a-project.iam", serialization.PrivateFormat.PKCS8
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    none = serialization.NoEncryption()
    key = key.private_bytes(serialization.Encoding.PEM, form, none).decode()
    told = {"type": "service_account", "client_email": whose, "private_key": key}
    told |= {"token_uri": "https://oauth2.a-host/token", "project_id": "a-project"}
    (tmp_path / "key.json").write_text(json.dumps(told))
    monkeypatch.setenv(environment_vars.CREDENTIALS, str(tmp_path / "key.json"))
    monkeypatch.setattr(bucket.google.auth, "default", google.auth._default.default)
    return whose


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


def test_more_files_than_one_connection_is_quick_for_are_left_to_the_store(host):
    names = [str(at) for at in range(bucket._MOST + 1)]
    assert bucket.ask(FOLDER, names) is None and not host.asked
    assert len(bucket.ask(FOLDER, iter(names[1:]))) == bucket._MOST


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

    def test_one_failure_to_sign_is_not_for_good(self, host, credentials, monkeypatch):
        credentials.error = exceptions.RefreshError("not now")
        assert bucket.ask(FOLDER, ["one"]) is None
        credentials.error = None

        def default(scopes):
            raise exceptions.TransportError("no host answers now")

        with monkeypatch.context() as patch:
            patch.setattr(bucket, "_SIGNER", bucket._Signer())
            patch.setattr(bucket.google.auth, "default", default)
            assert bucket.ask(FOLDER, ["one"]) is None
            patch.setattr(
                bucket.google.auth, "default", lambda scopes: (credentials, "")
            )
            assert bucket.content(*bucket.ask(FOLDER, ["one"])) == b"content"

    def test_a_key_file_signs_and_asks_no_host_for_a_token(
        self, host, key_file, monkeypatch
    ):
        """Who the key is of, and that it is for reading files alone."""

        def asked(*args, **kwargs):
            raise AssertionError("a host was asked for a token")

        monkeypatch.setattr(bucket.auth_requests, "Request", lambda: asked)
        assert bucket.content(*bucket.ask(FOLDER, ["one"])) == b"content"
        signed = dict(host.asked[-1][2])["authorization"].removeprefix("Bearer ")
        told = jwt.decode(signed, verify=False)
        assert (told["iss"], told["scope"]) == (key_file, *bucket._SCOPES)

    def test_a_key_is_read_ahead_where_one_is_given(
        self, host, credentials, monkeypatch
    ):
        """With none given it is not looked for, as hosts that never answer are asked."""
        looked = []

        def default(scopes):
            looked.append(scopes)
            return credentials, "p"

        monkeypatch.setattr(bucket.google.auth, "default", default)
        monkeypatch.delenv(environment_vars.CREDENTIALS, raising=False)
        bucket.read_key()
        assert not looked
        monkeypatch.setenv(environment_vars.CREDENTIALS, "a key file")
        bucket.read_key()
        assert len(looked) == 1 and credentials.signed == 0
        assert bucket.content(*bucket.ask(FOLDER, ["one"])) == b"content"
        assert len(looked) == 1
