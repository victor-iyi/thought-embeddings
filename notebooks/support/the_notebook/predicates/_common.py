"""The registered constants, the `Predicate` record, and the refusals and fold reductions every predicate shares."""

import html
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final, Literal

import polars as pl

from the import verdict

from ..frames import not_held_out

type Outcome = Literal['holds', 'fails', 'not shown', 'not evaluable']
"""What a predicate found."""

type Rows = pl.DataFrame | pl.LazyFrame
"""A frame from `frames`, eager or lazy."""

HEADLINE_GALLERY: Final[str] = 'text_length_band:1'
"""The headline gallery: texts within one word of the query's length; the exact count can still rank them."""

SHOWN_NOT_TESTED: Final[tuple[str, ...]] = ('text', 'cross_reader_length_band:1', 'cross_reader')
"""Galleries a notebook shows beside the headline one; no predicate tests them, so no claim rests on them."""

ALPHA: Final[float] = 0.05
"""The level of the per-fold binomial test behind the vote count and the power line."""

# Three in four folds, fixed before any real run; only (d) still counts folds against it.
FOLD_FRACTION: Final[float] = 0.75
"""The share of planned folds in which the length probe must carry length for (d) to fail."""

# Below four folds one fold decides the outcome; a 12-subject LOSO plan has room to spare.
MIN_FOLDS: Final[int] = 4
"""Fewer planned folds than this give no outcome."""

# A convention, not a derived value: keeping half of the lift is where the reading changes, fixed before any run.
RETAINED: Final[float] = 0.5
"""The share of base's lift over chance the fixed-window arm must keep for (c) to hold."""

LEVEL: Final[float] = 0.95
"""The level of every fold bootstrap interval."""

RESAMPLES: Final[int] = 10_000
"""Bootstrap resamples of the folds."""

SEED: Final[int] = 0
"""The bootstrap's seed, so a predicate prints the same interval on every run."""

# A convention, not derived from the control's spread: under no length in the embedding, R^2 minus its permuted
# control scatters around zero, and a cell carries length only when the gap clears this, in R^2 units.
PROBE_MARGIN: Final[float] = 0.05
"""How far the length probe's R^2 must exceed its permuted control for a cell to count as carrying length."""

REQUIRED_FLOORS: Final[Mapping[str, tuple[str, ...]]] = {
    HEADLINE_GALLERY: ('length +-0', 'signature total', 'signature multiset', 'signature profile'),
}
"""The brain-free floors (b) needs on a gallery: those Verdict ranks there when the archive has piece counts."""

GAZE_FLOORS: Final[Mapping[bool, str]] = {True: 'features->text gaze', False: 'features gaze'}
"""The gaze floor's name on a text gallery (True) and on a reader gallery (False)."""

DEFAULTS: Final[Mapping[str, object]] = {
    'arm': 'base',
    'base': 'base',
    'fixed': 'fixed',
    'gallery': HEADLINE_GALLERY,
    'metric': 'top_1',
    'alpha': ALPHA,
    'fraction': FOLD_FRACTION,
    'retained': RETAINED,
    'margin': PROBE_MARGIN,
}
"""The registered value of every option a predicate takes; any other value marks the result `non-default`."""


@dataclass(frozen=True, slots=True)
class Predicate:
    """One predicate's rule, inputs and outcome."""

    name: str
    rule: str
    outcome: Outcome
    reason: str
    inputs: Mapping[str, object] = field(default_factory=dict)
    marks: tuple[str, ...] = ()

    def __str__(self) -> str:
        """The predicate in plain lines: name and outcome, rule, reason, inputs in their order, marks."""
        marks = f' [{", ".join(self.marks)}]' if self.marks else ''
        inputs = json.dumps(dict(self.inputs), default=str)

        return f'{self.name}: {self.outcome}{marks}\n  rule: {self.rule}\n  why: {self.reason}\n  inputs: {inputs}'

    def _repr_html_(self) -> str:
        """The predicate as a small HTML block."""
        marks = f' <b>[{html.escape(", ".join(self.marks))}]</b>' if self.marks else ''
        inputs = ''.join(
            f'<tr><td>{html.escape(str(key))}</td><td>{html.escape(str(value))}</td></tr>'
            for key, value in self.inputs.items()
        )

        return (
            f'<div><b>{html.escape(self.name)}</b>: {html.escape(self.outcome)}{marks}<br>'
            f'rule: {html.escape(self.rule)}<br>why: {html.escape(self.reason)}<table>{inputs}</table></div>'
        )


class Refused(Exception):
    """A predicate cannot give an outcome; the message is its reason."""


def collected(rows: Rows) -> pl.DataFrame:
    """The rows, collected, without scratch runs: a run outside the catalogue is no cell of the plan."""
    frame = rows.collect() if isinstance(rows, pl.LazyFrame) else rows
    # A null mark stays, so `marks` still refuses rows that do not say whether they are scratch.
    if 'scratch' in frame.columns:
        frame = frame.filter(pl.col('scratch').ne_missing(True))

    return frame


def changed(**given: object) -> tuple[str, ...]:
    """`non-default` when any option differs from its registered value."""
    return ('non-default',) if any(DEFAULTS[name] != value for name, value in given.items()) else ()


def marks(rows: pl.DataFrame) -> tuple[str, ...]:
    """`scratch` and `fixture` when any row carries them; rows without both columns are refused."""
    absent = [name for name in ('scratch', 'fixture') if name not in rows.columns]
    if absent or rows.select(pl.sum_horizontal(pl.col('scratch', 'fixture').null_count())).item():
        raise Refused('the rows have no scratch or fixture mark, so a scratch or fixture run cannot be named')

    return tuple(name for name in ('scratch', 'fixture') if rows.get_column(name).any())


def planned(runs: Rows, arm: str) -> pl.DataFrame:
    """The planned fold-seed cells of one arm, from the bundle's runs frame."""
    plan = collected(runs).filter(pl.col('arm') == arm).select('held_out', 'seed').unique()
    if plan.is_empty():
        raise Refused(f'the plan has no run of arm {arm}')

    folds = plan.get_column('held_out').n_unique()
    if folds < MIN_FOLDS:
        raise Refused(f'the plan holds {folds} folds of arm {arm}, fewer than {MIN_FOLDS}')

    return plan


def held_out(rows: pl.DataFrame) -> None:
    """Refuses score rows that do not show they are held out."""
    bad = not_held_out(rows)
    if not bad.is_empty():
        raise Refused(
            f'{bad.height} rows are not shown to be held out (model fit {bad.item(0, "model_fit")}, run '
            f'{bad.item(0, "run")}): a held-out rule needs a declared training set without the held-out subject'
        )


def distinct(rows: pl.DataFrame, keys: Sequence[str]) -> None:
    """Refuses rows that hold one cell twice: a duplicate would count one fold-seed cell as two."""
    if rows.select(keys).is_duplicated().any():
        raise Refused(f'a fold-seed cell appears twice in the rows ({", ".join(keys)})')


def coverage(plan: pl.DataFrame, rows: pl.DataFrame, *, allow_partial: bool) -> tuple[dict[str, int], tuple[str, ...]]:
    """The planned, scored and unscored cell counts; refused while a cell is unscored unless partial is allowed."""
    unscored = plan.join(rows, on=['held_out', 'seed'], how='anti').height
    counts = {'expected': plan.height, 'scored': plan.height - unscored, 'unscored': unscored}
    if unscored and not allow_partial:
        raise Refused(
            f'{unscored} of {plan.height} planned cells have no report; pass allow_partial=True to count them'
        )

    return counts, ('partial',) if unscored else ()


def fold_votes(plan: pl.DataFrame, cells: pl.DataFrame, *, missing: bool) -> pl.DataFrame:
    """Per planned fold: whether a strict majority of its planned seeds is true (an unscored seed is `missing`)."""
    return (
        plan.join(cells.select('held_out', 'seed', 'true'), on=['held_out', 'seed'], how='left')
        .with_columns(pl.col('true').fill_null(value=missing))
        .group_by('held_out')
        .agg(pl.len().alias('seeds'), pl.col('true').sum().alias('true_seeds'))
        .with_columns((pl.col('true_seeds') * 2 > pl.col('seeds')).alias('true'))
        .sort('held_out')
    )


def fold_means(plan: pl.DataFrame, cells: pl.DataFrame) -> pl.DataFrame:
    """Per planned fold, the means over its planned seeds of `score` and `reference`.

    Note:
        An unscored seed (only under `allow_partial`) enters with its score equal to its reference, a difference of
        zero, so a missing seed pulls its fold towards no effect instead of vanishing.
    """
    return (
        plan.join(cells.select('held_out', 'seed', 'score', 'reference'), on=['held_out', 'seed'], how='left')
        .with_columns(pl.col('reference').fill_null(pl.col('reference').mean().over('held_out')).fill_null(0.0))
        .with_columns(pl.col('score').fill_null(pl.col('reference')))
        .group_by('held_out')
        .agg(pl.col('score').mean(), pl.col('reference').mean())
        .sort('held_out')
    )


def fold_test(folds: pl.DataFrame, against: str) -> tuple[Outcome, dict[str, object], str]:
    """The fold-level test of `score - reference`: Verdict's paired bootstrap over folds, then the exact sign test.

    Note:
        `paired_bootstrap` resamples the planned folds with replacement, each fold's score and reference drawn
        together, so the interval is that of the mean per-fold difference; the folds, not seeds or queries, are the
        units. `holds` when it lies above 0, `fails` when it lies at or below 0, `not shown` when it straddles 0.
    """
    score = folds.get_column('score').to_numpy()
    reference = folds.get_column('reference').to_numpy()
    interval = verdict.paired_bootstrap(score, reference, resamples=RESAMPLES, level=LEVEL, seed=SEED)
    differences = score - reference
    above = int((differences > 0).sum())
    sign = verdict.binomial_tail(above, differences.size, 0.5)
    # Rounded past float noise, and with 0.0 added so a mean of -0.0 prints as +0.0000.
    mean = round(float(differences.mean()), 12) + 0.0

    outcome: Outcome = 'holds' if interval.low > 0 else 'fails' if interval.high <= 0 else 'not shown'
    inputs: dict[str, object] = {
        f'mean difference from {against}': round(mean, 6),
        'fold interval': (round(interval.low, 6), round(interval.high, 6)),
        'sign test p': float(f'{sign:.6g}'),
        'folds above': above,
    }
    reason = (
        f'mean difference from {against} {mean:+.4f}, {LEVEL:.0%} fold bootstrap {interval.low:+.4f} to '
        f'{interval.high:+.4f}; sign test p {sign:.3g} ({above} of {differences.size} folds above)'
    )

    return outcome, inputs, reason


def evaluated(name: str, rule: str, check: Callable[[], Predicate]) -> Predicate:
    """Runs `check`, turning a refusal into `not evaluable` with its reason."""
    try:
        return check()
    except Refused as refusal:
        return Predicate(name, rule, 'not evaluable', str(refusal))
