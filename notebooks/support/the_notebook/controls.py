"""The instrument's negative control: a bundle run's own embeddings re-scored by Verdict."""

from collections.abc import Mapping
from typing import Final, Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray

from the import verdict

from . import frames
from .bundle import Bundle
from .predicates import HEADLINE_GALLERY, SEED

type Gallery = Literal['cross-reader', 'cross-reader-band', 'text', 'text-band']
"""A gallery as `the.verdict.score` names it."""

type Trained = list[str] | Literal['undeclared']
"""What a run's model was trained on, as `the.verdict.score` takes it."""

GALLERIES: Final[Mapping[str, Gallery]] = {
    'cross_reader': 'cross-reader',
    'cross_reader_length_band': 'cross-reader-band',
    'text': 'text',
    'text_length_band': 'text-band',
}
"""A report's gallery kind -> the name `the.verdict.score` takes."""


class ControlError(ValueError):
    """A control cannot be scored from what the bundle holds; the message says what is missing."""


def _gallery(label: str) -> tuple[Gallery, int | None]:
    """A report's gallery label (`text_length_band:1`) as Verdict's gallery name and band width."""
    kind, _, tol = label.partition(':')
    if kind not in GALLERIES:
        raise ControlError(f'unknown gallery label {label!r}; the kinds are {", ".join(GALLERIES)}')

    return GALLERIES[kind], int(tol) if tol else None


def _model(source: Bundle, run: str) -> tuple[str, Trained]:
    """The run's held-out subject and what its model was trained on, as its held-out report says."""
    info = frames.find_run(source, run)
    rows = frames.scores(source).filter(pl.col('run') == info.key).select('model_fit', 'trained_on').collect()
    if rows.is_empty() or info.held_out is None:
        raise ControlError(f'run {info.name} has no held-out report, so nothing says what its model was trained on')
    if '+' in info.held_out:
        raise ControlError(f'run {info.name} holds out {info.held_out}; a control scores one held-out subject')

    trained = rows.item(0, 'trained_on')
    if rows.item(0, 'model_fit') != 'declared' or trained is None:
        return info.held_out, 'undeclared'

    return info.held_out, [str(subject) for subject in trained]


def _scored(embeddings: verdict.Embeddings, source: Bundle, run: str, label: str) -> verdict.Scorecard:
    """`embeddings` scored as the run's own report was: its held-out subject, its training set, the given gallery."""
    gallery, tol = _gallery(label)
    if gallery.startswith('text') and embeddings.text_vectors is None:
        raise ControlError(
            f'the embeddings of run {run} carry no text vectors (`text_content_id`, `text_vectors`), so {label} '
            'cannot be re-scored from the bundle'
        )

    subject, trained = _model(source, run)

    return verdict.score(embeddings, trained_on=trained, gallery=gallery, tol=tol, holdout=subject)


def _embeddings(source: Bundle, run: str) -> verdict.Embeddings:
    """The run's embeddings archive, as Verdict reads it."""
    embeddings = source.embeddings(run)
    if embeddings is None:
        raise ControlError(f'run {run} has no embeddings archive: the bundle was exported without embeddings')

    return embeddings


def permute(
    embeddings: verdict.Embeddings,
    *,
    by_length: bool = False,
    seed: int = SEED,
    pieces: NDArray[np.int64] | None = None,
) -> verdict.Embeddings:
    """The same readings with the vectors shuffled among the rows of one subject (and one word count when asked).

    Note:
        Verdict's `Embeddings` does not hand its piece counts back, so pass `pieces` (the bundle's `word_pieces`) to
        keep the signature floors; the text vectors are the gallery and stay as they are.
    """
    readings = embeddings.readings
    count = len(readings)
    columns = [np.asarray(readings.subject, dtype=np.int64)]
    if by_length:
        columns.append(np.asarray(readings.length, dtype=np.int64))

    groups = np.unique(np.stack(columns, axis=1), axis=0, return_inverse=True)[1].ravel()
    draws = np.random.default_rng(seed).random(count)

    # Both sorts list each group's rows as one block in the same group order, so row i takes a random row of its group.
    order = np.empty(count, dtype=np.int64)
    order[np.lexsort((np.arange(count), groups))] = np.lexsort((draws, groups))

    return verdict.Embeddings(
        embeddings.vectors[order],
        readings,
        name=embeddings.name,
        pieces=pieces,
        text_ids=embeddings.text_ids,
        text_vectors=embeddings.text_vectors,
    )


def negative_control(
    source: Bundle,
    run: str,
    label: str = HEADLINE_GALLERY,
    *,
    by_length: bool = False,
    seed: int = SEED,
) -> verdict.Scorecard:
    """The run's vectors shuffled against their readings, scored as its report was: a sound instrument gives chance.

    Note:
        The floors are those the archive allows: signature floors need `word_pieces`, and the gaze floor needs the
        view, so it is never among them. With `by_length` each row keeps a vector of its own word count, so whatever
        length carries survives and the length floors are what the scores should match.

    Raises:
        ControlError: The bundle lacks the run's embeddings, its report, or the text vectors a text gallery needs.
    """
    embeddings = _embeddings(source, run)
    pieces = frames.embeddings(source, run).pieces if embeddings.has_pieces else None
    shuffled = permute(embeddings, by_length=by_length, seed=seed, pieces=pieces)

    return _scored(shuffled, source, run, label)
