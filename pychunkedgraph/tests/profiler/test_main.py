"""Tests for pychunkedgraph.profiler.main: what runs unasked, and what is kept."""

from pychunkedgraph.profiler import main, timeline


def test_the_process_profiler_starts_off(monkeypatch):
    monkeypatch.setattr(main, "_profiler", None)
    assert main.get_profiler().enabled is False


def test_an_edit_request_slower_than_3_s_keeps_its_timeline():
    # The user's threshold: a change to it is a change of what this module promises.
    assert timeline.SLOW_S == 3.0
