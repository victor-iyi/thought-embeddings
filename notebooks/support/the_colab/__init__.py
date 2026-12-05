"""The notebooks' host package: runs in the runtime's own Python (3.12+), standard library, IPython and jupyter_client.

`setup` readies a notebook (runtime card, products, the 3.14 child kernel), `stop` ends "Run all" with one plain
line, and `end` stops the session and unmounts Drive. `rust` hands a Rust notebook's cells to the Rust kernel.
Nothing heavy is imported until it is used.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from the_colab.session import Session, Stop, end, setup, stop

__all__ = ['Session', 'Stop', 'end', 'setup', 'stop']

# `end` is here so an "end session" cell names `the_colab.` and therefore stays on the host.
_SESSION_NAMES = frozenset({'Session', 'Stop', 'end', 'setup', 'stop'})

_MODULES = frozenset({'session', 'workspace', 'runtime', 'drive', 'products', 'env', 'sampler', 'bridge', 'rust'})


def __getattr__(name: str) -> object:
    """Load the session names and the submodules on first use, so a sampler process imports little."""
    if name in _SESSION_NAMES:
        return getattr(importlib.import_module('the_colab.session'), name)

    if name in _MODULES:
        return importlib.import_module(f'the_colab.{name}')

    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
