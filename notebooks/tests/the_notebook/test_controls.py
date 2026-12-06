"""The instrument's negative control: shuffled vectors keep their readings and score at chance through Verdict."""

from typing import TYPE_CHECKING

import numpy as np
import pytest

if TYPE_CHECKING:
    from the.verdict import Embeddings, Scorecard

the = pytest.importorskip('the')

from the_notebook import controls  # noqa: E402

pytestmark = pytest.mark.needs_the

SUBJECTS = 6
"""Readers in the synthetic archive."""

TEXTS = 40
"""Texts each reader read."""


def embeddings(signal: float = 1.0) -> Embeddings:
    """Every reader reads every text; a vector is its text's direction times `signal`, plus noise."""
    rng = np.random.default_rng(7)
    directions = rng.normal(size=(TEXTS, 32))
    subject = [f'S{index}' for index in range(SUBJECTS) for _ in range(TEXTS)]
    stimulus = np.tile(np.arange(1, TEXTS + 1, dtype=np.uint64), SUBJECTS)
    length = np.tile(np.arange(TEXTS) % 5 + 3, SUBJECTS)
    vectors = signal * directions[stimulus.astype(np.int64) - 1] + rng.normal(size=(SUBJECTS * TEXTS, 32))
    readings = the.verdict.Readings.from_names(subject=subject, stimulus=stimulus, length=length)

    return the.verdict.Embeddings(vectors, readings, name='synthetic')


def score(data: Embeddings) -> Scorecard:
    """Reader S0 held out against the other readers of each text, the others declared as the training set."""
    trained = [f'S{index}' for index in range(1, SUBJECTS)]

    return the.verdict.score(data, trained_on=trained, gallery='cross-reader', holdout='S0')


def test_permute_moves_vectors_only_among_rows_of_one_subject_and_one_word_count() -> None:
    data = embeddings()

    shuffled = controls.permute(data, by_length=True, seed=3)

    original = np.asarray(data.vectors)
    moved = np.asarray(shuffled.vectors)
    source = [int(np.flatnonzero((original == row).all(axis=1))[0]) for row in moved]
    subject = np.asarray(data.readings.subject)
    length = np.asarray(data.readings.length)
    assert shuffled.readings == data.readings
    assert source != list(range(len(source)))
    assert (subject[source] == subject).all()
    assert (length[source] == length).all()


def test_permute_is_fixed_by_its_seed() -> None:
    data = embeddings()

    first = np.asarray(controls.permute(data, seed=1).vectors)

    assert np.array_equal(first, np.asarray(controls.permute(data, seed=1).vectors))
    assert not np.array_equal(first, np.asarray(controls.permute(data, seed=2).vectors))


def test_a_sound_instrument_returns_chance_and_clears_no_floor_on_shuffled_rows() -> None:
    data = embeddings()

    real = score(data)
    control = score(controls.permute(data, seed=0))

    assert real.top1.value > 0.5
    assert real.top1.p is not None
    assert real.top1.p < 0.05
    assert control.top1.p is not None
    assert control.top1.p > 0.05
    assert control.top1.basis.gallery_key == real.top1.basis.gallery_key
    assert control.top1.cleared == []
    assert control.rank_percentile.cleared == []


def test_an_unknown_gallery_label_stops_with_one_line() -> None:
    with pytest.raises(controls.ControlError, match='unknown gallery label'):
        controls._gallery('subjects')  # noqa: SLF001 - the label parser is the whole of this rule
