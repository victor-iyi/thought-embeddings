"""Datasets built into the store once: the adapter's native parse, its lowering to THE-IR, the index and its pin."""

import warnings
from os import PathLike, path
from typing import Final, NotRequired, TypedDict

from .._native import Cancel
from .._native import ingest as _native
from ..ir import Capability, Dataset
from ..ir.layout import DatasetIndexRecord
from ..store import Store
from .source import SourceIndexRecord, _asked

# Every public entry point (`build`, `data.zuco.parse` and the per-dataset wrappers over it) lives in the package, at
# a depth that differs between them, so the warning skips the package's frames rather than counting them.
_PACKAGE: Final[str] = path.join(path.dirname(path.dirname(__file__)), '')
"""The package's folder, with a trailing separator: frames in files under it are skipped by the warning."""


class BuildRecord(TypedDict):
    """What the native `build` returns, every key of it; the indexes only when asked for.

    Attributes:
        dataset (str): The dataset id.
        key (str): The dataset index's key.
        source (str): The source index's key.
        parsed (int): Units parsed this run.
        lowered (int): Units lowered this run.
        raced (int): Units another process finished first.
        nothing_done (bool): Whether everything was already in the store.
        capabilities (list[Capability]): What the lowered data allows.
        unmet (list[str]): The registry's expectations of the dataset the lowered data does not meet.
        dataset_index (NotRequired[DatasetIndexRecord]): The dataset index the build pinned, with `dataset_index=True`.
        source_index (NotRequired[SourceIndexRecord]): The source index the build pinned, with `source_index=True`.

    Example:
        >>> record: BuildRecord = _native.build(store, 'zuco1', corpus_dir, 1)
        >>> record['dataset'], record['nothing_done'], 'dataset_index' in record
        ('zuco1', True, False)
    """

    dataset: str
    key: str
    source: str
    parsed: int
    lowered: int
    raced: int
    nothing_done: bool
    capabilities: list[Capability]
    unmet: list[str]
    dataset_index: NotRequired[DatasetIndexRecord]
    source_index: NotRequired[SourceIndexRecord]


def _warn_unmet(dataset_id: str, summary: BuildRecord) -> None:
    """Warns when the lowered data lacks a capability the registry expects of the dataset.

    Args:
        dataset_id (str): The dataset id.
        summary (BuildRecord): The native build summary.
    """
    if unmet := summary['unmet']:
        # Attributed to the first caller outside the package, whichever public function it called.
        warnings.warn(
            f'datasets/registry.toml expects {dataset_id} to have {unmet}, which the lowered data does not give',
            skip_file_prefixes=(_PACKAGE,),
        )


def _index(summary: BuildRecord) -> DatasetIndexRecord:
    """The dataset index a build asked with `dataset_index=True` hands back.

    Args:
        summary (BuildRecord): The native build summary.

    Returns:
        DatasetIndexRecord: The index the build pinned.

    Raises:
        IngestError: The summary holds no dataset index, which a build asked for one never gives.
    """
    if 'dataset_index' not in summary:
        raise _native.IngestError('the build handed back no dataset index')

    return summary['dataset_index']


# Eight arguments, over the linter's limit: the last five are keyword-only options of the one engine call.
def build(  # noqa: PLR0913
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
    """Builds a dataset into the store, once, and returns it as THE-IR.

    Every stage (native parse, lowering, indexes) is a store artifact, so a rerun on an unchanged source does no work;
    each source byte is read once. The build runs on a Rust worker thread while this call waits, so Ctrl-C cancels it
    cleanly. The dataset returned is the one the build pinned, handed over by the build itself: the pin is not read
    back.

    What a run did is in its closing log record, under the logger `thought_embeddings.ingest.engine` (see
    `thought_embeddings.init_logging`): `dataset built`, with the units it `parsed` and `lowered` as fields, or a
    line saying that everything was already in the store.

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

    Warns:
        UserWarning: The lowered data lacks a capability `datasets/registry.toml` expects of the dataset.

    Example:
        >>> zuco = thought_embeddings.ingest.build(thought_embeddings.Store(), 'zuco1')  # doctest: +SKIP
        >>> len(zuco.recordings), sorted(zuco.tasks)  # the full extract  # doctest: +SKIP
        (36, ['NR', 'SR', 'TSR'])

        The two-file test corpus:

        >>> zuco = thought_embeddings.ingest.build(store, 'zuco1', corpus_dir, jobs=1)
        >>> len(zuco.recordings), sorted(zuco.tasks)
        (2, ['NR', 'SR'])
    """
    # Refused, not ignored: a caller who set it expects downloads, and this build makes none.
    if downloads is not None and not fetch:
        raise ValueError('downloads is read only by a build that fetches: pass fetch=True, or drop downloads')

    # The engine's summary holds the index it pinned and where the store put each recording: asking for it here spares
    # a read back through the pin, a second decode of the index and a second lookup of every recording.
    summary = _native.build(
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


__all__ = ['BuildRecord', 'build']
