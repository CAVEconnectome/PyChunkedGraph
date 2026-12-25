"""The objects the tests of edits that wait start from."""

import pytest

from .helpers import Objects


@pytest.fixture
def row(gen_graph) -> Objects:
    """Six objects of one supervoxel each in a row, each touching the next."""
    return Objects(gen_graph)
