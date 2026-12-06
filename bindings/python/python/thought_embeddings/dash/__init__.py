"""The dashboard: served from this process, written as one file that opens offline, and drawn in a notebook.

`serve` starts the dashboard's server on threads of the extension and returns at once; the handle stops it, and is a
context manager. `snapshot` writes the pages of some runs, or of a plan, with every answer they read, to one HTML
file, kept as a store artifact. In a notebook, `train.Plan`, `runs.Run` and `verdict.Scorecard` draw the dashboard's
own score bars, from the same component with the same refusals: a bar takes a whole Verdict metric, never a number.

- `serve(store, port=)`: a running `Dashboard`, with its `url` and `stop()`.
- `snapshot(store, path, plan=, runs=)`: the file written.

Example:
    >>> import tempfile
    >>> import the
    >>> with the.dash.serve(the.Store(tempfile.mkdtemp()), port=0) as served:
    ...     served.url.startswith('http://127.0.0.1:')
    True
"""

import webbrowser
from collections.abc import Sequence
from os import PathLike
from pathlib import Path
from typing import TypedDict

from .._native import Cancel
from .._native import dash as _native
from ..store import Store

DashError = _native.DashError
"""Raised for an address that cannot be bound, a failed server thread, and a snapshot that names nothing."""

Dashboard = _native.Dashboard
"""A dashboard served from this process: its `url` and `stop()`; a context manager."""


class KitRecord(TypedDict):
    """The dashboard kit a notebook draws score bars with, as the native `_kit` returns it.

    Attributes:
        modules (dict[str, str]): Each module's file name mapped to its text, in import order.
        css (str): The stylesheets, their root tokens scoped to the rendering's box.

    Example:
        >>> from thought_embeddings import _native
        >>> kit = _native.dash._kit()
        >>> sorted(kit) == sorted(KitRecord.__required_keys__)
        True
    """

    # File names are the dashboard's own module files; which there are is the dashboard's, not this module's.
    modules: dict[str, str]
    css: str


def serve(  # noqa: PLR0913
    store: Store,
    *,
    bind: str = '127.0.0.1',
    port: int = 7878,
    control: bool = True,
    open: bool = False,
    cancel: Cancel | None = None,
) -> Dashboard:
    """Serves the dashboard on a store from threads of this process, and returns at once.

    Off loopback every request needs the token the URL carries, and pause, resume, stop and seal are refused. A
    stopped run is resumed by starting the `the` binary found on `PATH`.

    Args:
        store (Store): The store.
        bind (str): The address to bind.
        port (int): The port; 0 for a free one.
        control (bool): Whether pause, resume, stop and seal are served.
        open (bool): Whether to open the URL in the system's browser.
        cancel (Cancel | None): Stops the start when fired; Ctrl-C fires only the call's own child of it. A dashboard
            already running is stopped with its `stop()`.

    Returns:
        Dashboard: The running dashboard.

    Raises:
        ValueError: `bind` is not an IP address.
        DashError: The address cannot be bound.
        StoreError: `cancel` fired before the server ran.

    Example:
        >>> import tempfile
        >>> import the
        >>> served = the.dash.serve(the.Store(tempfile.mkdtemp()), port=0)
        >>> served.running
        True
        >>> served.stop()
        >>> served.running
        False
    """
    served = _native.serve(store, bind=bind, port=port, control=control, cancel=cancel)

    if open:
        webbrowser.open(served.url)

    return served


def snapshot(
    store: Store,
    path: str | PathLike[str],
    *,
    plan: str | None = None,
    runs: Sequence[str] = (),
    cancel: Cancel | None = None,
) -> Path:
    """Writes a snapshot of the dashboard to one HTML file that opens offline, and keeps it as a store artifact.

    Args:
        store (Store): The store.
        path (str | PathLike[str]): The HTML file to write.
        plan (str | None): Every run of this plan, by its pin's name or a prefix of its key.
        runs (Sequence[str]): These runs, by key, unique prefix or name; used when no plan is named.
        cancel (Cancel | None): Stops the snapshot when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Path: The file written.

    Raises:
        ValueError: Neither a plan nor a run is named, or both are.
        DashError: The selection names nothing, or the file cannot be written.

    Example:
        >>> import tempfile
        >>> import the
        >>> try:
        ...     the.dash.snapshot(the.Store(tempfile.mkdtemp()), 'page.html')
        ... except ValueError as error:
        ...     print(error)
        name a plan, or at least one run
    """
    return Path(_native.snapshot(store, Path(path), plan=plan, runs=list(runs) or None, cancel=cancel))


__all__ = ['DashError', 'Dashboard', 'KitRecord', 'serve', 'snapshot']
