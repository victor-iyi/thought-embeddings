"""Text targets, piece counts, embeddings and token ids of a registry model.

A run learns towards the vectors a frozen text encoder makes of each unit's text. They are made once per dataset and
model, on the CPU in `f32` whatever device a run trains on, and found in the store after. The registry is found from
the working directory, as `thought_embeddings.models` finds it, and the model's files must be in the store
(`models.fetch`).

- `targets(store, dataset, model=...)`: one unit-length vector per text of a dataset, as a `TextTargets` with
  read-only `ids` and `vectors` over the stored files.
- `pieces(store, dataset, tokenizer=...)`: how many word pieces each word of each text becomes, as `Pieces`;
  `piece_table` gives the same counts as three read-only arrays, a `PieceTable`.
- `encode(store, texts, model=...)`: the vectors of texts given here.
- `tokenize(store, texts, tokenizer=...)`: the token ids of texts given here.
- `open_encoder(store, model)` and `open_tokenizer(store, tokenizer)`: the model opened once, as an `Encoder` or a
  `Tokenizer` whose `encode` or `tokenize` serves many calls; the handle holds the model (on a GPU, its device
  memory) until it is dropped.

A dataset is given by its id or as a `View` of it, used as it is. Every long call takes `cancel=` and has an
awaitable form in `the.aio.text`.

Example:
    >>> import contextlib, tempfile
    >>> import the
    >>> demo = the.demo_workspace(tempfile.mkdtemp())
    >>> store = the.Store(demo.store)
    >>> with contextlib.chdir(demo.root):
    ...     targets = the.text.targets(store, demo.dataset, model=demo.model)
    >>> targets.vectors.shape == (len(targets), 64)
    True
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypedDict

from .._native import Cancel
from .._native import models as _models
from .._native import text as _native
from ..compute import FloatKind
from ..store import Json, Outcome, Store
from ..view import View

LicenseClass = _models.LicenseClass
TextLevel = _native.TextLevel

if TYPE_CHECKING:
    import numpy
    from numpy.typing import NDArray

type Vectors = NDArray[numpy.float32]
"""One unit-length `float32` vector per text, `(texts, dim)`, read-only: what `encode` returns."""


class LoadReportRecord(TypedDict):
    """What loading a model's weights applied and left over, as a targets card and a parity record give it.

    Attributes:
        applied (int): The tensors read into parameters.
        missing (list[str]): Parameters that found no tensor; empty after a load that passed.
        unused (list[str]): Tensors of the file no parameter used.
        dtype (FloatKind): The dtype every float parameter has.
        parameters (int): The values the module's parameters hold.

    Example:
        >>> from thought_embeddings.text import LoadReportRecord
        >>> sorted(LoadReportRecord.__required_keys__)
        ['applied', 'dtype', 'missing', 'parameters', 'unused']
    """

    applied: int
    missing: list[str]
    unused: list[str]
    dtype: FloatKind
    parameters: int


class TextCardRecord(TypedDict):
    """What made a dataset's text targets, as `TextTargets.card` returns it.

    Attributes:
        name (str): The registry model's name.
        revision (str): The commit its files are.
        license (str): Its licence's identifier.
        license_class (LicenseClass): Whether the licence is permissive, restricted or not accepted.
        spec (Json): The keyed part of the model's spec the vectors depend on.
        load (LoadReportRecord): What the load applied and left over.
        dtype (Literal['f32']): The dtype the vectors are computed in.
        device (str): The device they were computed on, such as `flex:0`.
        parity (Json): The model's parity record, or None.

    Example:
        >>> from thought_embeddings.text import TextCardRecord
        >>> sorted(TextCardRecord.__required_keys__)[:4]
        ['device', 'dtype', 'license', 'license_class']
    """

    name: str
    revision: str
    license: str
    license_class: LicenseClass
    # The spec is the model family's own tree (pooling, prefixes, widths), keyed as the registry writes it.
    spec: Json
    load: LoadReportRecord
    dtype: Literal['f32']
    device: str
    # Written as None today; a later producer may record the parity report here.
    parity: Json


class PieceCountsRecord(TypedDict):
    """Each text's non-zero piece counts by content id, as the native `pieces` returns them.

    Attributes:
        by_stimulus (dict[str, list[int]]): Each text's content id, written as decimal text, mapped to the non-zero
            piece count of each word.

    Example:
        >>> from thought_embeddings.text import PieceCountsRecord
        >>> counts: PieceCountsRecord = {'by_stimulus': {'7': [2, 1]}}
        >>> counts['by_stimulus']['7']
        [2, 1]
    """

    by_stimulus: dict[str, list[int]]


class PiecesRecord(TypedDict):
    """A dataset's piece counts under one tokeniser, as the native `pieces` returns them: what `Pieces` reads.

    Attributes:
        key (str): The `text.pieces` artifact's key.
        outcome (Outcome): Whether the counts were `created` now or found (`hit`).
        counts (PieceCountsRecord): Each text's counts.

    Example:
        >>> from thought_embeddings.text import PiecesRecord
        >>> sorted(PiecesRecord.__required_keys__)
        ['counts', 'key', 'outcome']
    """

    key: str
    outcome: Outcome
    counts: PieceCountsRecord


LEVELS: Final = tuple(_native.LEVELS)
"""The text levels `targets` and `pieces` take."""

TextTargets = _native.TextTargets
"""One unit-length vector per text of a dataset at one level, with `ids`, `vectors` and `card` read-only."""

TextError = _native.TextError
"""Raised when a model's files are not in the store, disagree with the registry, or a text does not encode."""

targets = _native.targets
"""Builds, or finds, the text targets of a dataset under one registry model."""

encode = _native.encode
"""Embeds texts with a registry model: one unit-length `float32` vector per text."""

tokenize = _native.tokenize
"""The token ids of texts under a registry model's tokeniser."""

Encoder = _native.Encoder
"""A registry model opened once as a text encoder, serving many `encode` calls; it holds the model until dropped."""

Tokenizer = _native.Tokenizer
"""A registry model's tokeniser opened once, serving many `tokenize` calls; it holds it until dropped."""

open_encoder = _native.open_encoder
"""Opens a registry model once as a text encoder on a device, for many `encode` calls."""

open_tokenizer = _native.open_tokenizer
"""Opens a registry model's tokeniser once, for many `tokenize` calls."""

PieceTable = _native.PieceTable
"""A dataset's piece counts as three read-only arrays: `ids`, `offsets` and `counts`."""

piece_table = _native.piece_table
"""The piece counts of a dataset's texts under a tokeniser, as a `PieceTable`."""


class PieceCounts(Mapping[int, tuple[int, ...]]):
    """Each text's content id mapped to the non-zero piece count of each word, in word order, over a `PieceTable`.

    Read-only: a lookup finds the id among the table's rising `ids` and slices its counts out of `counts`; nothing is
    copied up front. Each value is a tuple of Python `int`.
    """

    __slots__ = ('_counts', '_ids', '_offsets', '_search')

    def __init__(self, table: PieceTable) -> None:
        """Reads the counts of a table.

        Args:
            table (PieceTable): The table, as `piece_table` returns it.
        """
        import numpy  # noqa: PLC0415 - NumPy is imported when counts are read, never when the package loads

        self._ids = table.ids
        self._offsets = table.offsets
        self._counts = table.counts
        self._search = numpy.searchsorted

    @property
    def ids(self) -> NDArray[numpy.uint64]:
        """The content id of each text, rising: the keys, as the table holds them."""
        return self._ids

    @property
    def offsets(self) -> NDArray[numpy.uint64]:
        """Where each text's counts start in `counts`, with one past the last at the end."""
        return self._offsets

    @property
    def counts(self) -> NDArray[numpy.uint16]:
        """Every text's counts, laid end to end in the order of `ids`."""
        return self._counts

    def __getitem__(self, key: int) -> tuple[int, ...]:
        """The counts of the text with content id `key`.

        Args:
            key (int): The content id.

        Returns:
            tuple[int, ...]: The non-zero piece count of each word, in word order.

        Raises:
            KeyError: No text has that id.
        """
        if not isinstance(key, int) or key <= 0:
            raise KeyError(key)

        at = int(self._search(self._ids, key))

        if at >= len(self._ids) or int(self._ids[at]) != key:
            raise KeyError(key)

        start, end = int(self._offsets[at]), int(self._offsets[at + 1])

        return tuple(self._counts[start:end].tolist())

    def __iter__(self) -> Iterator[int]:
        """The content ids, rising, as Python `int`.

        Returns:
            Iterator[int]: The ids.
        """
        return iter(self._ids.tolist())

    def __len__(self) -> int:
        """The number of texts.

        Returns:
            int: How many ids the table holds.
        """
        return len(self._ids)

    def __repr__(self) -> str:
        """The counts as Python would spell them: the number of texts.

        Returns:
            str: The text.
        """
        return f'PieceCounts(texts={len(self._ids)})'


@dataclass(frozen=True, slots=True)
class Pieces:
    """How many word pieces each word of each text of a dataset becomes under one tokeniser.

    Attributes:
        key: The `text.pieces` artifact's key.
        outcome: Whether the counts were `created` now or found.
        counts: Each text's content id mapped to the non-zero piece count of each word, in word order.
    """

    key: str
    outcome: str
    counts: Mapping[int, tuple[int, ...]] = field(hash=False)

    @staticmethod
    def _of(table: PieceTable) -> Pieces:
        """Reads a piece table: its key, its outcome and its counts as a `PieceCounts`."""
        return Pieces(key=table.key, outcome=table.outcome, counts=PieceCounts(table))

    @staticmethod
    def _from(record: PiecesRecord) -> Pieces:
        """Reads one piece-count record, turning the ids JSON writes as text back into integers."""
        by_stimulus = record['counts']['by_stimulus']

        return Pieces(
            key=record['key'],
            outcome=record['outcome'],
            counts=MappingProxyType({int(stimulus): tuple(counts) for stimulus, counts in by_stimulus.items()}),
        )


def pieces(
    store: Store,
    dataset: str | View,
    *,
    tokenizer: str,
    level: TextLevel = 'sentence',
    cancel: Cancel | None = None,
) -> Pieces:
    """Counts the word pieces of every word of a dataset's texts under a tokeniser.

    Built once and found in the store after. Any registry model with a `tokenizer.json` serves: a text encoder, a
    static table or a tokeniser alone. The counts cross from the native module as one `PieceTable`.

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
        >>> import contextlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> store = the.Store(demo.store)
        >>> with contextlib.chdir(demo.root):
        ...     counts = the.text.pieces(store, demo.dataset, tokenizer=demo.model)
        >>> len(counts.counts) > 0
        True
    """
    return Pieces._of(_native.piece_table(store, dataset, tokenizer=tokenizer, level=level, cancel=cancel))


__all__ = [
    'LEVELS',
    'Encoder',
    'LoadReportRecord',
    'PieceCounts',
    'PieceCountsRecord',
    'PieceTable',
    'Pieces',
    'PiecesRecord',
    'TextCardRecord',
    'TextError',
    'TextLevel',
    'TextTargets',
    'Tokenizer',
    'Vectors',
    'encode',
    'open_encoder',
    'open_tokenizer',
    'piece_table',
    'pieces',
    'targets',
    'tokenize',
]
