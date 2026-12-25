"""Tests for pychunkedgraph.switches: how each on-or-off setting reads."""

import os
import subprocess
import sys
import warnings

import pytest

from pychunkedgraph import switches

# Each setting, with the module and the name that hold what it was read as.
SETTINGS = {
    "PCG_PROFILER_ENABLED": ("pychunkedgraph.profiler.main", "TIMELINES"),
    "PCG_EDIT_GATE_ENABLED": ("pychunkedgraph.graph.edits.repair.gate", "GATED"),
    "PCG_WAITING_EDITS_ENABLED": (
        "pychunkedgraph.graph.waiting_edits.waiting",
        "WAITS",
    ),
}


@pytest.fixture(params=list(SETTINGS))
def setting(request) -> str:
    return request.param


@pytest.mark.parametrize(
    "value, on",
    [
        (None, True),
        ("", True),
        ("1", True),
        (" TRUE ", True),
        ("yes", True),
        ("on", True),
        ("0", False),
        ("off", False),
        ("no", False),
        ("False", False),
    ],
)
def test_each_value_reads_on_or_off(monkeypatch, setting, value, on):
    if value is None:
        monkeypatch.delenv(setting, raising=False)
    else:
        monkeypatch.setenv(setting, value)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert switches.on(setting) is on


def test_an_unknown_value_warns_by_its_setting_and_reads_on(monkeypatch, setting):
    monkeypatch.setenv(setting, "maybe")
    with pytest.warns(UserWarning, match=f"{setting}='maybe'"):
        assert switches.on(setting) is True


@pytest.mark.parametrize("value, on", [(None, True), ("true", True), ("0", False)])
def test_a_setting_in_the_environment_reaches_what_it_switches(setting, value, on):
    # A fresh interpreter, since each setting is read once, as its module is imported.
    env = {key: val for key, val in os.environ.items() if key != setting}
    if value is not None:
        env[setting] = value
    env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
    module, name = SETTINGS[setting]
    code = f"from {module} import {name}; print({name})"
    run = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert run.stdout.strip() == str(on)
