"""The ingest's command modules, which a worker's shell loads by name."""

import importlib

import pytest

from pychunkedgraph.ingest import manager


@pytest.mark.parametrize(
    "module, group",
    [("cli", "ingest_cli"), ("cli_upgrade", "upgrade_cli"), ("rq_cli", "rq_cli")],
)
def test_a_command_module_loads_with_its_group(module, group):
    loaded = importlib.import_module(f"pychunkedgraph.ingest.{module}")
    assert getattr(loaded, group).commands


def test_a_queue_is_the_one_of_its_name():
    assert manager.get_rq_queue("l2").name == "l2"
