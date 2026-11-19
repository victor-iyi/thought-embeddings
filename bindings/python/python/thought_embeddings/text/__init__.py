"""Text targets, piece counts, embeddings and token ids of a registry model.

A run learns towards the vectors a frozen text encoder makes of each unit's text. They are made once per dataset and
model, on the CPU in `f32` whatever device a run trains on, and found in the store after. The registry is found from
the working directory, as `thought_embeddings.models` finds it, and the model's files must be in the store
(`models.fetch`).

- `targets(store, dataset, model=...)`: one unit-length vector per text of a dataset, as a `TextTargets` with
  read-only `ids` and `vectors` over the stored files.
- `pieces(store, dataset, tokenizer=...)`: how many word pieces each word of each text becomes, as `Pieces`.
- `encode(store, texts, model=...)`: the vectors of texts given here.
- `tokenize(store, texts, tokenizer=...)`: the token ids of texts given here.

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

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Literal, cast

from .._native import text as _native
from ..store import Store

type TextLevel = Literal['sentence', 'label']
"""Which text of a unit is embedded: the sentence a reader read, or a trial's class label."""

type _Record = Mapping[str, object]

LEVELS: Final = cast('tuple[TextLevel, ...]', tuple(_native.LEVELS))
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
    def _from(record: _Record) -> Pieces:
        """Reads one piece-count record, turning the ids JSON writes as text back into integers."""
        by_stimulus = cast('Mapping[str, list[int]]', cast('_Record', record['counts'])['by_stimulus'])

        return Pieces(
            key=cast('str', record['key']),
            outcome=cast('str', record['outcome']),
            counts=MappingProxyType({int(stimulus): tuple(counts) for stimulus, counts in by_stimulus.items()}),
        )


def pieces(store: Store, dataset: str, *, tokenizer: str, level: TextLevel = 'sentence') -> Pieces:
    """Counts the word pieces of every word of a dataset's texts under a tokeniser.

    Built once and found in the store after. Any registry model with a `tokenizer.json` serves: a text encoder, a
    static table or a tokeniser alone.

    Args:
        store (Store): The store holding the dataset.
        dataset (str): The dataset id.
        tokenizer (str): A registry model whose tokeniser to use, by name.
        level (TextLevel): Which text of each unit: the `sentence` read, or a trial's class `label`.

    Returns:
        Pieces: The counts.

    Raises:
        TextError: The tokeniser's file is not in the store, or a text does not encode.
        ModelError: The model is not in the registry.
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
    return Pieces._from(_native.pieces(store, dataset, tokenizer=tokenizer, level=level))


__all__ = [
    'LEVELS',
    'Pieces',
    'TextError',
    'TextLevel',
    'TextTargets',
    'encode',
    'pieces',
    'targets',
    'tokenize',
]
