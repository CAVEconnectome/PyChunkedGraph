"""The storage backends a test run exercises, as `PCG_TEST_BACKENDS` selects them."""

import re
from pathlib import Path

import pytest
from kvdbclient import available_backends

from .conftest import DEFAULT_BACKEND, part_of, running_instance, selected_harnesses


class _Harness:
    """A stand-in backend harness: selection reads only the name it is filed under."""

    def __init__(self, name: str) -> None:
        self.name = name


def _harnesses(*names: str) -> dict[str, _Harness]:
    return {name: _Harness(name) for name in names}


@pytest.mark.parametrize("wanted", [None, ""])
def test_an_unset_selection_tests_the_default_backend_alone(wanted):
    selected = selected_harnesses(_harnesses("other", DEFAULT_BACKEND), wanted)
    assert list(selected) == [DEFAULT_BACKEND]


def test_all_tests_every_discovered_backend_in_discovery_order():
    harnesses = _harnesses("other", DEFAULT_BACKEND, "third")
    selected = selected_harnesses(harnesses, "all")
    assert selected == harnesses
    assert list(selected) == ["other", DEFAULT_BACKEND, "third"]


def test_a_name_list_tests_exactly_the_named_backends():
    harnesses = _harnesses(DEFAULT_BACKEND, "other", "third")
    selected = selected_harnesses(harnesses, "third, other")
    assert list(selected) == ["third", "other"]
    assert selected["third"] is harnesses["third"]


def test_a_name_no_backend_has_is_a_usage_error():
    with pytest.raises(pytest.UsageError, match="nosuch"):
        selected_harnesses(_harnesses(DEFAULT_BACKEND), f"{DEFAULT_BACKEND},nosuch")


def test_a_selected_backend_with_no_local_instance_fails_its_test():
    with pytest.raises(pytest.fail.Exception, match="other"):
        running_instance("other", {DEFAULT_BACKEND: object()})


def _ci_runs(key: str) -> list[str]:
    """The values of `key` that CI has a job for."""
    workflow = Path(__file__).parents[2] / ".github" / "workflows" / "main.yml"
    (named,) = re.findall(rf"^ +{key}: \[(.*)\]$", workflow.read_text(), re.MULTILINE)
    return named.split(", ")


def test_ci_has_a_job_for_every_backend():
    """They are named there, where a run of `all` finds a new one by itself."""
    assert sorted(_ci_runs("backend")) == sorted(available_backends())


def test_the_parts_ci_runs_are_every_test_once():
    """Shared one by one, so that a long test's cases do not all go to one."""
    tests = list(range(11))
    parts = [part_of(tests, part) for part in _ci_runs("part")]
    assert sorted(sum(parts, [])) == tests
    assert max(map(len, parts)) - min(map(len, parts)) <= 1
    assert part_of(tests, None) == part_of(tests, "") == tests
    with pytest.raises(pytest.UsageError, match="no part"):
        part_of(tests, "3/2")


def test_a_selected_backend_gets_its_own_local_instance():
    instance = object()
    assert running_instance("other", {"other": instance}) is instance
