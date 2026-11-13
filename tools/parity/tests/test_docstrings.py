"""Every `>>>` example in the tool's docstrings runs and prints what it shows."""

import doctest
from types import ModuleType

import pytest

import parity
import parity.__main__ as parity_main
from parity import digest, files, v73


@pytest.mark.parametrize('module', [parity, digest, v73, files, parity_main])
def test_every_example_in_the_tool_runs(module: ModuleType) -> None:
    """The `>>>` examples in the tool's docstrings run and print what they show (file-reading ones are skipped)."""
    results = doctest.testmod(module, optionflags=doctest.ELLIPSIS)

    assert results.failed == 0
    assert results.attempted > 0
