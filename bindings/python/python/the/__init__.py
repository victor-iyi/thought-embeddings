"""the: the `thought_embeddings` package under its short name, so Python reads like the `the` command line.

`import the` gives the `thought_embeddings` package itself, and every `the.<module>` is the very same module object as
`thought_embeddings.<module>`, never a second copy: `the.Store is thought_embeddings.Store`, and a class, an error or a
cache seen through one name is the one seen through the other.

Note:
    The files beside this one are typing shells for type checkers; Python never runs them, because every name below is
    already in `sys.modules` when an import of `the.<module>` looks for it.

Example:
    >>> import the
    >>> import thought_embeddings
    >>> the is thought_embeddings
    True
    >>> from the.ingest import build
    >>> build is thought_embeddings.ingest.build
    True
"""

import sys
from typing import Final

import thought_embeddings

ALIAS: Final[str] = 'the'
"""The short name this module answers to."""

TARGET: Final[str] = 'thought_embeddings'
"""The package every `the` name resolves to."""

# `import thought_embeddings` loads every submodule (a test holds it to that), so aliasing what is loaded covers them
# all: an import of `the.<module>` then finds it in `sys.modules` and never reaches the path finder, which would run the
# module's file a second time under the alias.
for _name, _module in list(sys.modules.items()):
    if _name.startswith(f'{TARGET}.'):
        sys.modules.setdefault(ALIAS + _name.removeprefix(TARGET), _module)

# Replacing our own entry makes `import the` return the package itself rather than this shim.
sys.modules[ALIAS] = thought_embeddings
