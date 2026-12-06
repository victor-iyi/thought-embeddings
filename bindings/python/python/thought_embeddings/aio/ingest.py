# Rendered by bindings/python/tools/aio-gen from `_native.AWAITABLES` and the sync wrappers; do not edit.
# Render again with `uv run python tools/aio-gen/aio_gen.py --write` in bindings/python.

"""Awaitable forms of `the.ingest`: each takes its sync call's arguments and gives its result.

A call awaited here holds no thread while it waits; cancelling the awaiting task stops that call only.

Example:
    >>> import inspect
    >>> import the
    >>> inspect.iscoroutinefunction(the.aio.ingest.build)
    True
"""

from os import PathLike

from .._native import Cancel
from .._native import ingest as _native
from ..ingest.build import _index, _warn_unmet
from ..ingest.source import FetchSummary, SourceIndex, _asked, _fetch_summary
from ..ir import Dataset
from ..store import Store
from ._task import started


async def build(  # noqa: PLR0913
    store: Store,
    dataset_id: str,
    source: str | PathLike[str] | None = None,
    *,
    jobs: int | None = None,
    fetch: bool = False,
    downloads: int | None = None,
    refresh: bool = False,
    cancel: Cancel | None = None,
) -> Dataset:
    """Awaits `the.ingest.build`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store to build into.
        dataset_id (str): The dataset id, such as `'zuco1'`; `the datasets` lists those with an adapter.
        source (str | PathLike[str] | None): The dataset's folder. Defaults to `<id>` in an absolute `$THE_DATA`,
            else `res/data/<id>` in the thought-embeddings workspace.
        jobs (int | None): Units run at once; defaults to the available cores, fewer on a small-memory machine.
        fetch (bool): Download whatever the source folder lacks first (see `fetch`).
        downloads (int | None): Downloads at once, for a build that fetches; at most 6, which is also the default.
            Given without `fetch`, it is refused, as `the ingest build --downloads` is without `--fetch`.
        refresh (bool): With `fetch`, list the dataset's remote again even when the pinned source index covers every
            file.
        cancel (Cancel | None): Stops the build when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Dataset: The dataset, pinned as `dataset.<id>`, every recording located in the store.

    Raises:
        ValueError: `downloads` was given for a build that does not fetch.
        IngestError: The dataset has no adapter, its source folder is missing or holds no source file, or a unit
            cannot be parsed or lowered.
        IrError: A recording the build published is gone from the store before the build returned.
        StoreError: The store failed.
        KeyboardInterrupt: Ctrl-C cancelled the build; finished units stay in the store.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.ingest.build)
        True
    """
    # Refused, not ignored: a caller who set it expects downloads, and this build makes none.
    if downloads is not None and not fetch:
        raise ValueError('downloads is read only by a build that fetches: pass fetch=True, or drop downloads')

    # The engine's summary holds the index it pinned and where the store put each recording: asking for it here spares
    # a read back through the pin, a second decode of the index and a second lookup of every recording.
    summary = await started(
        _native.start_build,
        store,
        dataset_id,
        source,
        jobs,
        fetch,
        downloads=downloads,
        dataset_index=True,
        **_asked(refresh=refresh, cancel=cancel),
    )
    _warn_unmet(dataset_id, summary)

    return Dataset._from(_index(summary))


async def fetch(  # noqa: PLR0913
    store: Store,
    dataset_id: str,
    source_dir: str | PathLike[str] | None = None,
    *,
    downloads: int | None = None,
    refresh: bool = False,
    cancel: Cancel | None = None,
) -> FetchSummary:
    """Awaits `the.ingest.fetch`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store whose source-fingerprint cache records each download.
        dataset_id (str): The dataset id, such as `'zuco1'`.
        source_dir (str | PathLike[str] | None): Where the files go. Defaults to `<id>` under an absolute `$THE_DATA`,
            else under `res/data` in the thought-embeddings workspace.
        downloads (int | None): Downloads at once; at most 6, which is also the default.
        refresh (bool): List the dataset's remote again even when the pinned source index covers every file.
        cancel (Cancel | None): Stops the fetch when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        FetchSummary: What the fetch did; it reads as the sequence of its files, sorted by path.

    Raises:
        IngestError: The dataset has no adapter or no published files, a download fails, or a file does not match
            its published checksum.
        StoreError: The store failed.
        KeyboardInterrupt: Ctrl-C cancelled the fetch; finished files stay, partial ones resume on the next run.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.ingest.fetch)
        True
    """
    record = await started(
        _native.start_fetch, store, dataset_id, source_dir, downloads, **_asked(refresh=refresh, cancel=cancel)
    )

    return _fetch_summary(record)


async def source(store: Store, dataset_id: str, *, cancel: Cancel | None = None) -> SourceIndex | None:
    """Awaits `the.ingest.source`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store to read.
        dataset_id (str): The dataset id, such as `'zuco1'`.
        cancel (Cancel | None): Stops the lookup when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        SourceIndex | None: The index, verified or not, or `None` if the dataset was never built into this store. Call
            `require_verified()` before reading it for anything downstream of ingest.

    Raises:
        IngestError: Nothing is pinned under `dataset_id` and no adapter implements it (a mistyped id), the index or
            one of its native artifacts cannot be read, or the pinned index is gone or failed verification (build
            again to rebuild it).
        StoreError: The store failed.
        KeyboardInterrupt: Ctrl-C stopped the lookup of the units' native artifacts.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.ingest.source)
        True
    """
    record = await started(_native.start_source_index, store, dataset_id, cancel=cancel)

    return None if record is None else SourceIndex._from_record(record)


async def verify(  # noqa: PLR0913
    store: Store,
    dataset_id: str,
    references: str | PathLike[str] | None = None,
    *,
    jobs: int | None = None,
    allow_missing: bool = False,
    cancel: Cancel | None = None,
) -> SourceIndex:
    """Awaits `the.ingest.verify`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store holding the built dataset.
        dataset_id (str): The dataset id, such as `'zuco1'`.
        references (str | PathLike[str] | None): The reference-digest folder. Defaults to `<id>` under an absolute
            `$THE_PARITY`, else under `res/parity` in the thought-embeddings workspace.
        jobs (int | None): Units digested at once; defaults to the available cores, fewer on a small-memory machine.
        allow_missing (bool): Accept a folder without a reference for some units (the dataset then stays unverified).
        cancel (Cancel | None): Stops the check when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        SourceIndex: The source index with each checked unit's parity; `verified` only if every unit passed.

    Raises:
        IngestError: The dataset has no independent reader or was never built, the folder is unusable, some unit has
            no reference (unless `allow_missing`), or some unit's parity failed; when both of the last two apply,
            the message names both.
        StoreError: The store failed.
        KeyboardInterrupt: Ctrl-C cancelled the check; the digests already computed stay in the store.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.ingest.verify)
        True
    """
    # The engine refuses a partial or failed check itself, by the rule the command line uses, in one message.
    record = await started(
        _native.start_verify, store, dataset_id, references, jobs, allow_missing=allow_missing, cancel=cancel
    )

    return SourceIndex._from_record(record['source_index'])


__all__ = ['build', 'fetch', 'source', 'verify']
