"""What the plan modules share: where progress lines go, the workspace a call reads, and first-seen order."""

from collections.abc import Callable, Iterable
from pathlib import Path

from .. import session

type Printer = Callable[[str], None]
"""Where progress lines go: `print` in a notebook cell."""


def workspace_of(workspace: Path | None) -> Path:
    """The workspace whose catalogue and registry a call reads: the given one, else the session's."""
    return workspace if workspace is not None else session.current().workspace


def first_seen[T](values: Iterable[T]) -> list[T]:
    """The distinct values, in the order they first appear."""
    return list(dict.fromkeys(values))
