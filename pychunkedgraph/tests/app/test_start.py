"""What a server loads as it starts, before it forks the processes that serve requests."""

import runpy
import sys
from pathlib import Path

import pytest

from ... import app
from ...graph.utils import flatgraph
from ...io import bucket

RUN = Path(__file__).parents[3] / "run.py"


def test_what_a_first_edit_would_load_is_loaded_ahead(monkeypatch):
    name, read = f"{flatgraph.__package__}._graph_tool", []
    monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(bucket, "read_key", lambda: read.append(True))
    app.load_ahead()
    assert name in sys.modules and read == [True]


@pytest.mark.parametrize("served_by, loads", [("uwsgi", True), (None, False)])
def test_only_a_server_loads_ahead(monkeypatch, served_by, loads):
    """A command loads the same file, and would start later for nothing."""
    loaded = []
    monkeypatch.delitem(sys.modules, "uwsgi", raising=False)
    if served_by:
        monkeypatch.setitem(sys.modules, served_by, object())
    monkeypatch.setattr(app, "create_app", lambda: "the app")
    monkeypatch.setattr(app, "load_ahead", lambda: loaded.append(True))
    assert runpy.run_path(str(RUN))["application"] == "the app"
    assert loaded == [True] * loads
