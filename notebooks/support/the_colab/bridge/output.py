"""What a child kernel's cell produces on the host: errors, results, rich outputs and sinks."""

# Deferred annotations are the default only from 3.14; this module must also import on Colab's 3.12 and 3.13.
from __future__ import annotations

import contextlib
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

from IPython.display import clear_output, display

type MimeBundle = dict[str, object]
"""A Jupyter display bundle: mime type -> data."""


class BridgeError(RuntimeError):
    """A child kernel could not run a cell."""

    def _render_traceback_(self) -> list[str]:
        """The message alone (a dead child's adds its last output lines): the host's frames say nothing useful."""
        return str(self).splitlines() or [type(self).__name__]


class KernelDied(BridgeError):
    """The child kernel process exited; its state is gone until `restart()`."""


class ChildError(BridgeError):
    """A cell failed in a child kernel; shows the child's own traceback, colours intact."""

    def __init__(self, kernel: str, ename: str, evalue: str, traceback: Sequence[str]) -> None:
        """Keep the child's error name, value and formatted traceback lines."""
        super().__init__(f'{ename}: {evalue}')
        self.kernel = kernel
        self.ename = ename
        self.evalue = evalue
        self.traceback = list(traceback)

    def _render_traceback_(self) -> list[str]:
        """Return the lines IPython prints instead of the host traceback, which says nothing about the cell."""
        return [*self.traceback, f'\x1b[2m(raised in the {self.kernel!r} kernel)\x1b[0m']


class Interrupted(KeyboardInterrupt):
    """A host interrupt that stopped a child's cell; the one line saying what stopped is already printed."""

    def _render_traceback_(self) -> list[str]:
        """Nothing more: the host's traceback would name only the bridge, never the cell."""
        return []


@dataclass(slots=True)
class Result:
    """What one cell produced: status, execution count, the last expression's bundle, and what was displayed."""

    status: str
    execution_count: int | None
    value: MimeBundle | None = None
    value_metadata: dict[str, object] = field(default_factory=dict)
    user_expressions: dict[str, object] = field(default_factory=dict)
    displays: int = 0
    updates: int = 0


class Value:
    """The child's last expression, shown by the host's displayhook as the cell's `Out[n]`."""

    def __init__(self, data: MimeBundle, metadata: dict[str, object]) -> None:
        """Keep the child's bundle and its metadata."""
        self.data = data
        self.metadata = metadata

    def _repr_mimebundle_(self, include: object = None, exclude: object = None) -> tuple[MimeBundle, dict[str, object]]:
        """Return the child's bundle unchanged."""
        return self.data, self.metadata

    def __repr__(self) -> str:
        """The bundle's plain text."""
        return str(self.data.get('text/plain', ''))


class Sink(Protocol):
    """Where a child's output goes: the host cell, or a recorder."""

    def stream(self, name: str, text: str) -> None:
        """Write stream text ('stdout' or 'stderr')."""

    def display(
        self, data: MimeBundle, metadata: Mapping[str, object], transient: Mapping[str, object], update: bool
    ) -> None:
        """Show (or update) a display bundle."""

    def clear(self, wait: bool) -> None:
        """Clear the cell's output."""


class HostSink:
    """Sends a child's output to the running host cell."""

    def stream(self, name: str, text: str) -> None:
        """Write to the host's `sys.stdout` or `sys.stderr` and flush, so output arrives live."""
        target = sys.stderr if name == 'stderr' else sys.stdout
        target.write(text)
        target.flush()

    def display(
        self, data: MimeBundle, metadata: Mapping[str, object], transient: Mapping[str, object], update: bool
    ) -> None:
        """Publish the bundle with its metadata and display id, so later updates find it."""
        flush()
        display(data, raw=True, metadata=dict(metadata), transient=dict(transient), update=update)

    def clear(self, wait: bool) -> None:
        """Clear the host cell's output."""
        clear_output(wait=wait)


@dataclass(slots=True)
class RecordingSink:
    """Keeps a child's output instead of showing it (the self-test)."""

    streams: list[tuple[str, str]] = field(default_factory=list)
    displays: list[tuple[MimeBundle, dict[str, object], bool]] = field(default_factory=list)

    def stream(self, name: str, text: str) -> None:
        """Record stream text."""
        self.streams.append((name, text))

    def display(
        self, data: MimeBundle, metadata: Mapping[str, object], transient: Mapping[str, object], update: bool
    ) -> None:
        """Record a bundle, its transient part (the display id) and whether it was an update."""
        self.displays.append((data, dict(transient), update))

    def clear(self, wait: bool) -> None:
        """Forget what was displayed."""
        self.displays.clear()


def flush() -> None:
    """Flush the host's standard streams so text and displays keep their order."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(Exception):
            stream.flush()
