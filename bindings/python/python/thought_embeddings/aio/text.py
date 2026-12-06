# Rendered by bindings/python/tools/aio-gen from `_native.AWAITABLES` and the sync wrappers; do not edit.
# Render again with `uv run python tools/aio-gen/aio_gen.py --write` in bindings/python.

"""Awaitable forms of `the.text`: each takes its sync call's arguments and gives its result.

A call awaited here holds no thread while it waits; cancelling the awaiting task stops that call only.

Example:
    >>> import inspect
    >>> import the
    >>> inspect.iscoroutinefunction(the.aio.text.encode)
    True
"""

from collections.abc import Sequence

from .._native import Cancel
from .._native import text as _native
from ..compute import DeviceName
from ..store import Store
from ..text import Encoder, Pieces, PieceTable, TextLevel, TextTargets, Tokenizer, Vectors
from ..view import View
from ._task import started


async def encode(
    store: Store, texts: Sequence[str], *, model: str, device: DeviceName = 'flex', cancel: Cancel | None = None
) -> Vectors:
    """Awaits `the.text.encode`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store holding the model's files.
        texts (Sequence[str]): The texts to embed.
        model (str): A registry model that embeds text, by name.
        device (DeviceName): The device to run on, as `compute.resolve` takes it.
        cancel (Cancel | None): Stops the work when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Vectors: The vectors, `(len(texts), dim)`, read-only.

    Raises:
        TextError: The model's files are not in the store, or a text does not encode.
        ComputeError: The device name does not parse or the device is not available.
        StoreError: The work was stopped.
        KeyboardInterrupt: The work was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.text.encode)
        True
    """
    return await started(_native.start_encode, store, texts, model=model, device=device, cancel=cancel)


async def encode_with(encoder: Encoder, /, texts: Sequence[str], *, cancel: Cancel | None = None) -> Vectors:
    """Awaits `the.text.Encoder.encode`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        encoder (Encoder): The `Encoder` whose `encode` this awaits.
        texts (Sequence[str]): The texts to embed.
        cancel (Cancel | None): Stops the work when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Vectors: The vectors, `(len(texts), dim)`, read-only.

    Raises:
        TextError: A text does not encode.
        StoreError: The work was stopped.
        KeyboardInterrupt: The work was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.text.encode_with)
        True
    """
    return await started(encoder.start_encode, texts, cancel=cancel)


async def open_encoder(
    store: Store, model: str, *, device: DeviceName = 'flex', cancel: Cancel | None = None
) -> Encoder:
    """Awaits `the.text.open_encoder`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store holding the model's files.
        model (str): A registry model that embeds text, by name.
        device (DeviceName): The device to run on, as `compute.resolve` takes it.
        cancel (Cancel | None): Stops the work when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Encoder: The encoder.

    Raises:
        TextError: The model's files are not in the store, or the model embeds nothing.
        ModelError: The model is not in the registry.
        ComputeError: The device name does not parse or the device is not available.
        StoreError: The work was stopped.
        KeyboardInterrupt: The work was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.text.open_encoder)
        True
    """
    return await started(_native.start_open_encoder, store, model, device=device, cancel=cancel)


async def open_tokenizer(store: Store, tokenizer: str, *, cancel: Cancel | None = None) -> Tokenizer:
    """Awaits `the.text.open_tokenizer`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store holding the tokeniser's file.
        tokenizer (str): A registry model whose tokeniser to use, by name.
        cancel (Cancel | None): Stops the work when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Tokenizer: The tokeniser.

    Raises:
        TextError: The tokeniser's file is not in the store.
        ModelError: The model is not in the registry.
        StoreError: The work was stopped.
        KeyboardInterrupt: The work was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.text.open_tokenizer)
        True
    """
    return await started(_native.start_open_tokenizer, store, tokenizer, cancel=cancel)


async def piece_table(
    store: Store, dataset: str | View, *, tokenizer: str, level: TextLevel = 'sentence', cancel: Cancel | None = None
) -> PieceTable:
    """Awaits `the.text.piece_table`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store holding the dataset.
        dataset (str | View): The dataset id, or a `View` of it, used as it is (a view of another store is not checked
            against `store`, which the counts go to).
        tokenizer (str): A registry model whose tokeniser to use, by name.
        level (TextLevel): Which text of each unit: the `sentence` read, or a trial's class `label`.
        cancel (Cancel | None): Stops the work when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        PieceTable: The table: its `key`, `outcome`, `ids`, `offsets` and `counts`.

    Raises:
        TextError: The tokeniser's file is not in the store, a text does not encode, or the stored table is malformed.
        ModelError: The model is not in the registry.
        StoreError: The work was stopped.
        KeyboardInterrupt: The work was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.text.piece_table)
        True
    """
    return await started(_native.start_piece_table, store, dataset, tokenizer=tokenizer, level=level, cancel=cancel)


async def pieces(
    store: Store,
    dataset: str | View,
    *,
    tokenizer: str,
    level: TextLevel = 'sentence',
    cancel: Cancel | None = None,
) -> Pieces:
    """Awaits `the.text.pieces`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store holding the dataset.
        dataset (str | View): The dataset id, or a `View` of it, used as it is.
        tokenizer (str): A registry model whose tokeniser to use, by name.
        level (TextLevel): Which text of each unit: the `sentence` read, or a trial's class `label`.
        cancel (Cancel | None): Stops the work when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        Pieces: The counts.

    Raises:
        TextError: The tokeniser's file is not in the store, or a text does not encode.
        ModelError: The model is not in the registry.
        StoreError: The work was stopped.
        KeyboardInterrupt: The work was interrupted.

    Example:
        >>> import asyncio
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> store = the.Store(demo.store)
        >>> with contextlib.chdir(demo.root):
        ...     counts = asyncio.run(the.aio.text.pieces(store, demo.dataset, tokenizer=demo.model))
        >>> len(counts.counts) > 0
        True
    """
    return Pieces._of(
        await started(_native.start_piece_table, store, dataset, tokenizer=tokenizer, level=level, cancel=cancel)
    )


async def targets(  # noqa: PLR0913
    store: Store,
    dataset: str | View,
    *,
    model: str,
    level: TextLevel = 'sentence',
    tasks: Sequence[str] | None = None,
    cancel: Cancel | None = None,
) -> TextTargets:
    """Awaits `the.text.targets`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store holding the dataset; the targets are written to it.
        dataset (str | View): The dataset id, or a `View` of it, used as it is (a view of another store is not checked
            against `store`, which the targets go to).
        model (str): A registry model that embeds text, by name.
        level (TextLevel): Which text of each unit: the `sentence` read, or a trial's class `label`.
        tasks (Sequence[str] | None): Narrow a dataset id's view to these tasks; all of them when None. The targets
            cover the whole dataset's texts either way, so every view of one dataset shares one set.
        cancel (Cancel | None): Stops the work when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        TextTargets: The targets: their `key`, `ids`, `vectors` and `card`.

    Raises:
        TextError: The model's files are not in the store (the message is the command that fetches them), or the
            model embeds nothing.
        ModelError: The model is not in the registry.
        ViewError: The dataset is not built or a task is not its own.
        ValueError: A `View` is given with `tasks`.
        StoreError: The work was stopped.
        KeyboardInterrupt: The work was interrupted; finished artifacts are kept.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.text.targets)
        True
    """
    return await started(_native.start_targets, store, dataset, model=model, level=level, tasks=tasks, cancel=cancel)


async def tokenize(
    store: Store, texts: Sequence[str], *, tokenizer: str, cancel: Cancel | None = None
) -> list[list[int]]:
    """Awaits `the.text.tokenize`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        store (Store): The store holding the tokeniser's file.
        texts (Sequence[str]): The texts to tokenise.
        tokenizer (str): A registry model whose tokeniser to use, by name.
        cancel (Cancel | None): Stops the work when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        list[list[int]]: One list of ids per text, with the special tokens and the truncation the model's entry sets.

    Raises:
        TextError: The tokeniser's file is not in the store, or a text does not encode.
        ModelError: The model is not in the registry.
        StoreError: The work was stopped.
        KeyboardInterrupt: The work was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.text.tokenize)
        True
    """
    return await started(_native.start_tokenize, store, texts, tokenizer=tokenizer, cancel=cancel)


async def tokenize_with(
    tokenizer: Tokenizer, /, texts: Sequence[str], *, cancel: Cancel | None = None
) -> list[list[int]]:
    """Awaits `the.text.Tokenizer.tokenize`: the same arguments and result.

    Cancelling the awaiting task stops this call only.

    Args:
        tokenizer (Tokenizer): The `Tokenizer` whose `tokenize` this awaits.
        texts (Sequence[str]): The texts to tokenise.
        cancel (Cancel | None): Stops the work when fired; Ctrl-C fires only the call's own child of it.

    Returns:
        list[list[int]]: One list of ids per text, with the special tokens and the truncation the model's entry
        sets.

    Raises:
        TextError: A text does not encode.
        StoreError: The work was stopped.
        KeyboardInterrupt: The work was interrupted.

    Example:
        >>> import inspect
        >>> import the
        >>> inspect.iscoroutinefunction(the.aio.text.tokenize_with)
        True
    """
    return await started(tokenizer.start_tokenize, texts, cancel=cancel)


__all__ = [
    'encode',
    'encode_with',
    'open_encoder',
    'open_tokenizer',
    'piece_table',
    'pieces',
    'targets',
    'tokenize',
    'tokenize_with',
]
