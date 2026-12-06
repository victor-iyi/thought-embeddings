"""Checked reads of loose values in the notebooks: a form's text as one of a literal's values, a recipe's field."""

from collections.abc import Sequence
from typing import Final, get_args

import the

from . import diagnostics, theme, workspaces
from .session import stop

# The package names each closed set as a literal type only, so its values are read from the type itself.
TEXT_LEVELS: Final[tuple[the.text.TextLevel, ...]] = get_args(the.text.TextLevel.__value__)
"""The levels at which text is read: `sentence`, `label`, `word`."""

GALLERIES: Final[tuple[the.verdict.Gallery, ...]] = get_args(the.verdict.Gallery.__value__)
"""The galleries Verdict scores against."""

EVENT_KINDS: Final[tuple[the.view.EventKind, ...]] = get_args(the.view.EventKind.__value__)
"""The event kinds a view anchors or splits on."""

FEED_MODES: Final[tuple[the.train.FeedMode, ...]] = get_args(the.train.FeedMode.__value__)
"""How a run's packed data reaches the device: `auto`, `resident`, `stream`."""

MODES: Final[tuple[theme.Mode, ...]] = get_args(theme.Mode.__value__)
"""The colour modes a figure is drawn in: `light`, `dark`."""

BACKENDS: Final[tuple[diagnostics.Backend, ...]] = get_args(diagnostics.Backend.__value__)
"""The array libraries the diagnostics compute with: `numpy`, `cupy`."""

BASES: Final[tuple[workspaces.Base, ...]] = get_args(workspaces.Base.__value__)
"""What an overlay workspace is built on: `workspace`, `demo`."""


def one_of[T: str](value: object, choices: Sequence[T], name: str) -> T:
    """`value` as one of `choices`, so a form field's text reaches a typed argument checked.

    Raises:
        Stop: `value` is none of `choices`; the message names the field `name` and lists them.
    """
    for choice in choices:
        if value == choice:
            return choice

    stop(f'{name} is {value!r}: choose one of {", ".join(choices)}.')


def required[T](value: T | None, message: str) -> T:
    """`value`, or a stop with `message` when it is `None`; its type then holds in every later cell.

    Raises:
        Stop: `value` is `None`.
    """
    if value is None:
        stop(message)

    return value


def recipe_field[T](recipe: the.train.Recipe, path: str, kind: type[T]) -> T:
    """The recipe's field at the dotted `path` (`eval.resamples`), checked to be a `kind`.

    Raises:
        Stop: The recipe has no such field, or it holds another type.
    """
    value: object = recipe.to_dict()
    for part in path.split('.'):
        if not isinstance(value, dict) or part not in value:
            stop(f'The recipe has no field {path!r}.')

        value = value[part]

    # A JSON true is an `int` to Python, so a count never takes a flag.
    if not isinstance(value, kind) or (isinstance(value, bool) and kind is not bool):
        stop(f'The recipe field {path!r} is {value!r}, not of type {kind.__name__}.')

    return value
