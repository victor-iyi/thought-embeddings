"""Datasets built into the store once: the adapter's native parse, its lowering to THE-IR, the index and its pin."""

import warnings
from os import PathLike

from .._native import ingest as _native
from ..ir import Dataset, IrError, dataset
from ..store import Store


def build(
    store: Store,
    dataset_id: str,
    source: str | PathLike[str] | None = None,
    *,
    jobs: int | None = None,
    fetch: bool = False,
) -> Dataset:
    """Builds a dataset into the store, once, and returns it as THE-IR.

    Every stage (native parse, lowering, indexes) is a store artifact, so a rerun on an unchanged source does no work;
    each source byte is read once. The build runs on a Rust worker thread while this call waits, so Ctrl-C cancels it
    cleanly.

    Args:
        store (Store): The store to build into.
        dataset_id (str): The dataset id, such as `'zuco1'`; `the datasets` lists those with an adapter.
        source (str | PathLike[str] | None): The dataset's folder. Defaults to `<id>` in an absolute `$THE_DATA`,
            else `res/data/<id>` in the thought-embeddings workspace.
        jobs (int | None): Units run at once; defaults to the available cores, fewer on a small-memory machine.
        fetch (bool): Download whatever the source folder lacks first (see `fetch`).

    Returns:
        Dataset: The dataset, pinned as `dataset.<id>`, every recording resolved and checked.

    Raises:
        IngestError: The dataset has no adapter, its source folder is missing or holds no source file, or a unit
            cannot be parsed or lowered.
        IrError: The build finished but its pinned index could not be read back.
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
    summary = _native.build(store, dataset_id, source, jobs, fetch)
    if unmet := summary['unmet']:
        warnings.warn(
            f'datasets/registry.toml expects {dataset_id} to have {unmet}, which the lowered data does not give',
            stacklevel=2,
        )
    built = dataset(store, dataset_id)
    if built is None:
        raise IrError(f'{dataset_id} was built but no dataset.{dataset_id} pin was found')

    return built
