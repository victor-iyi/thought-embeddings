"""Importing the workspace's own support packages from a tool, without leaving them behind in `sys.modules`."""

import contextlib
import importlib
import pathlib
import sys
from collections.abc import Iterator
from types import ModuleType
from typing import Final

SUPPORT_PACKAGES: Final = frozenset({'the_colab', 'the_notebook'})
"""The top-level packages of `notebooks/support`."""


class SupportUnavailable(Exception):  # noqa: N818 - a status to report, not a failure to raise upward
    """A support module could not be imported; the message says why."""


@contextlib.contextmanager
def support(root: pathlib.Path) -> Iterator[None]:
    """Put `root`'s `notebooks/support` first on the path; on exit, restore the path and the support modules."""
    folder = str(root / 'notebooks' / 'support')
    saved = {name: module for name, module in sys.modules.items() if name.split('.')[0] in SUPPORT_PACKAGES}
    for name in saved:
        del sys.modules[name]

    sys.path.insert(0, folder)
    try:
        yield
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(folder)

        for name in [name for name in sys.modules if name.split('.')[0] in SUPPORT_PACKAGES]:
            del sys.modules[name]

        sys.modules.update(saved)


def import_support(module: str) -> ModuleType:
    """Import `module` inside a `support` block; raise `SupportUnavailable` with the reason when it will not load."""
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as error:
        raise SupportUnavailable(f'{module} is not there yet ({error})') from error
    except Exception as error:  # noqa: BLE001 - whatever a support module raises on import is the reason to report
        raise SupportUnavailable(f'{module} did not import: {type(error).__name__}: {error}') from error
