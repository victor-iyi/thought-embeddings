"""What a recipe's model costs, in closed form, and a finished run's held-out embeddings.

Parameter counts and multiply-adds come from the closed forms of the model crate, so they need no device and no
weights. A recipe is given as TOML text, as a mapping, or as any object with a `to_toml` method; a recipe names its
text encoder, and `text_dim` is that encoder's width, so no default names a model.

- `describe(recipe, channels=..., text_dim=...)`: the model's parameters, in all and module by module, as a `ModelCost`.
- `cost(recipe, samples=..., words=..., channels=...)`: what one batch costs, as a `Cost`.
- `embed(store, run)`: a finished run's embeddings with their readings, found in the store or computed once on a
  device, as `Embedded`; `embedded.embeddings()` makes them a `verdict.Embeddings` to score, built in the native
  module (`verdict.Embeddings(embedded.vectors, embedded.readings)` makes the same).

Example:
    >>> import pathlib, tempfile
    >>> import the
    >>> demo = the.demo_workspace(tempfile.mkdtemp())
    >>> recipe = (pathlib.Path(demo.root) / 'experiments' / 'recipes' / 'demo.toml').read_text()
    >>> the.nn.describe(recipe, channels=64, text_dim=64).kind
    'encoder'
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, Literal, Protocol, TypedDict, cast

from .._native import nn as _native
from ..store import Json

EmbedRole = _native.EmbedRole
ModelKind = _native.ModelKind


class _WritesToml(Protocol):
    """An object that writes itself as a recipe's TOML text, such as a `Recipe`."""

    def to_toml(self) -> str:
        """The recipe as TOML text."""
        ...


# A recipe as a mapping is its TOML tree, whose tables and keys the recipe format defines, not this module.
type RecipeLike = str | Mapping[str, Json] | _WritesToml
"""What `describe` and `cost` take as a recipe: TOML text, its tree as a mapping, or an object with `to_toml`.

Example:
    >>> from thought_embeddings.nn import RecipeLike
    >>> recipe: RecipeLike = 'name = "demo"'
    >>> isinstance(recipe, str)
    True
"""


class EncoderParamsRecord(TypedDict):
    """The encoder's learned parameters, module by module, as the native `describe` returns them.

    Attributes:
        projection (int): The channel projection.
        stem (int): The stem.
        temporal (int): The temporal stack.
        word_pool (int): The pool from samples to words.
        words (int): The word stack.
        sentence_pool (int): The pool from words to a sentence.
        head (int): The head into the text width.

    Example:
        >>> from thought_embeddings.nn import EncoderParamsRecord
        >>> 'head' in EncoderParamsRecord.__required_keys__
        True
    """

    projection: int
    stem: int
    temporal: int
    word_pool: int
    words: int
    sentence_pool: int
    head: int


class WindowedParamsRecord(TypedDict):
    """The windowed model's learned parameters, part by part, as the native `describe` returns them.

    Attributes:
        mixer (int): The channel mixer.
        conformer (int): The conformer stack.
        words (int): The word stack.
        pool (int): The pool to a sentence.
        head (int): The head into the text width.

    Example:
        >>> from thought_embeddings.nn import WindowedParamsRecord
        >>> sorted(WindowedParamsRecord.__required_keys__)
        ['conformer', 'head', 'mixer', 'pool', 'words']
    """

    mixer: int
    conformer: int
    words: int
    pool: int
    head: int


class ModelCostRecord(TypedDict):
    """A model's parameters as the native `describe` returns them: what `ModelCost` is read from.

    Attributes:
        kind (Literal['encoder', 'windowed']): Which model the recipe names.
        channels (int): The channels of the frames it reads.
        text_dim (int): The width of the text vectors its head maps into.
        params (int): The learned parameters in all.
        by_module (EncoderParamsRecord | WindowedParamsRecord): The parameters of each module, by the kind's parts.

    Example:
        >>> from thought_embeddings.nn import ModelCostRecord
        >>> sorted(ModelCostRecord.__required_keys__)
        ['by_module', 'channels', 'kind', 'params', 'text_dim']
    """

    kind: Literal['encoder', 'windowed']
    channels: int
    text_dim: int
    params: int
    by_module: EncoderParamsRecord | WindowedParamsRecord


class CostRecord(TypedDict):
    """One batch's cost as the native `cost` returns it: what `Cost` is read from.

    Attributes:
        params (int): The learned parameters.
        macs (int): The multiply-adds of the forward pass.
        elementwise (int): The element operations of the forward pass.
        train_macs (int): The multiply-adds of one training step.

    Example:
        >>> from thought_embeddings.nn import CostRecord
        >>> sorted(CostRecord.__required_keys__)
        ['elementwise', 'macs', 'params', 'train_macs']
    """

    params: int
    macs: int
    elementwise: int
    train_macs: int


KINDS: Final = tuple(_native.KINDS)
"""The models a recipe can name."""

ROLES: Final = tuple(_native.ROLES)
"""The roles `embed` takes."""

NnError = _native.NnError
"""Raised for a recipe that does not read, a channel count a model is not built for, or a run not finished."""

Embedded = _native.Embedded
"""A finished run's embeddings of one role: `units`, `roles` and `vectors` read-only, and their `readings`."""

embed = _native.embed
"""A finished run's embeddings of one role with their readings: found in the store, or computed on a device."""


@dataclass(frozen=True, slots=True)
class ModelCost:
    """A model's learned parameters, in all and module by module.

    Attributes:
        kind: Which model the recipe names.
        channels: The channels of the frames it reads.
        text_dim: The width of the text vectors its head maps into.
        params: The learned parameters in all.
        by_module: The parameters of each module, by name.
    """

    kind: ModelKind
    channels: int
    text_dim: int
    params: int
    by_module: Mapping[str, int] = field(hash=False)

    @staticmethod
    def _from(record: ModelCostRecord) -> ModelCost:
        """Reads one model cost record."""
        # Every part of either kind is an int; a `TypedDict` types its values `object` once seen as a mapping.
        by_module = cast('Mapping[str, int]', record['by_module'])

        return ModelCost(
            kind=record['kind'],
            channels=record['channels'],
            text_dim=record['text_dim'],
            params=record['params'],
            by_module=MappingProxyType(dict(by_module)),
        )


@dataclass(frozen=True, slots=True)
class Cost:
    """What one batch costs, as a closed form counts it.

    Attributes:
        params: The learned parameters.
        macs: The multiply-adds of the forward pass; a multiply-add is one multiply and one add.
        elementwise: The element operations of the forward pass: norms, activations, softmaxes and pool weights.
        train_macs: The multiply-adds of one training step: three times the forward, by convention.
    """

    params: int
    macs: int
    elementwise: int
    train_macs: int

    @staticmethod
    def _from(record: CostRecord) -> Cost:
        """Reads one cost record."""
        return Cost(
            params=record['params'],
            macs=record['macs'],
            elementwise=record['elementwise'],
            train_macs=record['train_macs'],
        )


def describe(recipe: RecipeLike, *, channels: int, text_dim: int) -> ModelCost:
    """Says what a recipe's model is and how many parameters it has, module by module.

    Args:
        recipe (RecipeLike): The recipe: TOML text, a mapping, or an object with a `to_toml` method.
        channels (int): The channels of the frames the model reads. The encoder's parameters do not depend on it; the
            windowed model is built for one channel count and refuses another.
        text_dim (int): The width of the text encoder's vectors, which the model's head maps into.

    Returns:
        ModelCost: The model's parameters.

    Raises:
        NnError: The recipe does not read, or the windowed model is asked for a channel count it is not built for.

    Example:
        >>> import pathlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> recipe = (pathlib.Path(demo.root) / 'experiments' / 'recipes' / 'demo.toml').read_text()
        >>> the.nn.describe(recipe, channels=64, text_dim=64).params
        6593
    """
    return ModelCost._from(_native.describe(recipe, channels=channels, text_dim=text_dim))


def cost(
    recipe: RecipeLike,
    *,
    samples: Sequence[int],
    words: Sequence[int],
    channels: int,
    text_dim: int | None = None,
) -> Cost:
    """Counts what one batch costs: the parameters, multiply-adds and element operations of the forward pass.

    Args:
        recipe (RecipeLike): The recipe: TOML text, a mapping, or an object with a `to_toml` method.
        samples (Sequence[int]): The samples of each window of the batch.
        words (Sequence[int]): The words of each reading of the batch.
        channels (int): The channels of the frames.
        text_dim (int | None): The width of the text encoder's vectors; the width of the recipe's registry model, found
            from the working directory, when None.

    Returns:
        Cost: The batch's cost.

    Raises:
        NnError: The recipe does not read, or its text slot names a model that embeds nothing.
        ModelError: The recipe's text slot names a model that is not in the registry.

    Example:
        >>> import pathlib, tempfile
        >>> import the
        >>> demo = the.demo_workspace(tempfile.mkdtemp())
        >>> recipe = (pathlib.Path(demo.root) / 'experiments' / 'recipes' / 'demo.toml').read_text()
        >>> the.nn.cost(recipe, samples=[500, 400], words=[7], channels=64, text_dim=64).macs > 0
        True
    """
    return Cost._from(_native.cost(recipe, samples=samples, words=words, channels=channels, text_dim=text_dim))


__all__ = [
    'KINDS',
    'ROLES',
    'Cost',
    'CostRecord',
    'Embedded',
    'EmbedRole',
    'EncoderParamsRecord',
    'ModelCost',
    'ModelCostRecord',
    'ModelKind',
    'NnError',
    'RecipeLike',
    'WindowedParamsRecord',
    'cost',
    'describe',
    'embed',
]
