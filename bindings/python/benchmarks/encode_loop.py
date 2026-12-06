"""The crossings of embedding texts one call at a time: with `the.text.encode`, then on one `the.text.Encoder`.

Both scripts count `opens`: the calls that open the model (`text.encode` opens it on every call, `text.open_encoder`
once). The row `encode/100-calls` compares the two.
"""

import contextlib
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from tally import Scenario, Tally, timed

import the

NAME: Final[str] = 'encode-loop'
"""The script's name in the output: one `text.encode` call per text."""

ENCODER_NAME: Final[str] = 'encode-loop/encoder'
"""The second script's name in the output: one `Encoder`, opened once, one `encode` call per text."""

ENCODE_TEXTS: Final[int] = 100
"""Texts of the demo dataset the loop embeds, one call each; the dataset's texts come round again if it has fewer."""


@dataclass(frozen=True, slots=True)
class State:
    """A workspace and the texts to embed.

    Attributes:
        root: The workspace folder.
        store: The store holding the model's files.
        model: The registry's model.
        texts: The texts, `ENCODE_TEXTS` of them.
    """

    root: Path
    store: the.Store
    model: str
    texts: list[str]


def prepare(folder: Path) -> State:
    """Writes the demo workspace and reads the texts of its dataset, outside the count.

    Args:
        folder (Path): Where to write the workspace.

    Returns:
        State: The workspace, its model and the texts.
    """
    demo = the.demo_workspace(folder)
    store = the.Store(demo.store)

    with contextlib.chdir(demo.root):
        targets = the.text.targets(store, demo.dataset, model=demo.model)
        view = the.view.View(store, demo.dataset)
        found = [text for text in (view.text(int(content)) for content in targets.ids) if text is not None]

    texts = list(itertools.islice(itertools.cycle(found), ENCODE_TEXTS))

    return State(root=demo.root, store=store, model=demo.model, texts=texts)


def opened(tally: Tally) -> None:
    """Counts one call that opens the model.

    Args:
        tally (Tally): Where the count is kept, as the note `opens`.
    """
    tally.notes['opens'] = tally.notes.get('opens', 0) + 1


def measure(state: State, tally: Tally) -> None:
    """Embeds each text with a call of its own, each opening the model.

    Args:
        state (State): What `prepare` made.
        tally (Tally): Where the crossings are counted; a call of `encode` is counted by the profile function.
    """
    with contextlib.chdir(state.root):
        for text in state.texts:
            opened(tally)
            the.text.encode(state.store, [text], model=state.model)


def measure_encoder(state: State, tally: Tally) -> None:
    """Opens the model once as an `Encoder`, then embeds each text with a call of its own on it.

    Args:
        state (State): What `prepare` made.
        tally (Tally): Where the crossings are counted; each call is counted by the profile function.
    """
    with contextlib.chdir(state.root):
        opened(tally)
        encoder = the.text.open_encoder(state.store, state.model)

    for text in state.texts:
        encoder.encode([text])


SCENARIO: Final[Scenario] = Scenario(
    NAME,
    lambda folder, tally, profile: timed(prepare, measure, folder, tally, profile=profile),
)
"""The plain loop as the probe runs it."""

ENCODER_SCENARIO: Final[Scenario] = Scenario(
    ENCODER_NAME,
    lambda folder, tally, profile: timed(prepare, measure_encoder, folder, tally, profile=profile),
)
"""The loop on one `Encoder` as the probe runs it."""
