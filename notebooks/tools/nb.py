"""Notebook tooling entry point (`nb.py --help`); the code is in the `nbtools` package beside this file."""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from nbtools.cli import main  # noqa: E402 - the package sits beside this file, which the path line above makes importable

if __name__ == '__main__':
    raise SystemExit(main())
