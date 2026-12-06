"""The falsification predicates, fixed before any run, as pure functions over the scores, floors and probes frames.

Each returns its inputs, its rule in words, and an outcome: `holds` (the claim survives this test), `fails`,
`not shown` (the interval straddles the threshold) or `not evaluable` with the reason. The unit of evidence is the
held-out fold: folds share training subjects and seeds are not replicates, so each predicate first reduces to one value
per planned fold, and a run without a report counts against the claim instead of vanishing.
"""

import json
from collections.abc import Sequence

import polars as pl

from ._common import (
    ALPHA,
    DEFAULTS,
    FOLD_FRACTION,
    GAZE_FLOORS,
    HEADLINE_GALLERY,
    LEVEL,
    MIN_FOLDS,
    PROBE_MARGIN,
    REQUIRED_FLOORS,
    RESAMPLES,
    RETAINED,
    SEED,
    SHOWN_NOT_TESTED,
    Outcome,
    Predicate,
    Rows,
)
from ._contrasts import base_against_fixed, length_probe
from ._scores import clears_chance, clears_floors, power

__all__ = [
    'ALPHA',
    'DEFAULTS',
    'FOLD_FRACTION',
    'GAZE_FLOORS',
    'HEADLINE_GALLERY',
    'LEVEL',
    'MIN_FOLDS',
    'PROBE_MARGIN',
    'REQUIRED_FLOORS',
    'RESAMPLES',
    'RETAINED',
    'SEED',
    'SHOWN_NOT_TESTED',
    'Outcome',
    'Predicate',
    'Rows',
    'base_against_fixed',
    'clears_chance',
    'clears_floors',
    'evaluate',
    'length_probe',
    'power',
    'rules',
    'table',
]


def evaluate(
    scores: Rows,
    floors: Rows,
    runs: Rows,
    probes: Rows | None = None,
    *,
    allow_partial: bool = False,
) -> tuple[Predicate, ...]:
    """The four predicates at their registered constants, over the folds the bundle's plan holds."""
    return (
        clears_chance(scores, runs, allow_partial=allow_partial),
        clears_floors(scores, floors, runs, allow_partial=allow_partial),
        base_against_fixed(scores, runs, allow_partial=allow_partial),
        length_probe(probes, scores, runs, allow_partial=allow_partial),
    )


def rules() -> pl.DataFrame:
    """The registered rules and constants, to print above any result; galleries shown but never tested are listed."""
    constants = {
        'alpha': ALPHA,
        'fold fraction': FOLD_FRACTION,
        'minimum folds': MIN_FOLDS,
        'retained': RETAINED,
        'level': LEVEL,
        'resamples': RESAMPLES,
        'bootstrap seed': SEED,
        'probe margin': PROBE_MARGIN,
    }
    fold_test = ('level', 'resamples', 'bootstrap seed', 'minimum folds')
    names = {
        '(a)': (*fold_test, 'alpha'),
        '(b)': fold_test,
        '(c)': ('retained', *fold_test),
        '(d)': ('probe margin', 'fold fraction', 'minimum folds'),
    }
    # With no planned run every predicate stops before reading a frame, so this yields each rule at its constants.
    plan = pl.DataFrame(schema={'arm': pl.String, 'held_out': pl.String, 'seed': pl.Int64})
    tested = [
        (each.name, each.rule, json.dumps({key: constants[key] for key in names[each.name[:3]]}), HEADLINE_GALLERY)
        for each in evaluate(pl.DataFrame(), pl.DataFrame(), plan)
    ]
    shown = [
        (f'shown, not tested: {gallery}', 'Drawn beside the headline gallery; no predicate reads it.', '{}', gallery)
        for gallery in SHOWN_NOT_TESTED
    ]

    return pl.DataFrame(tested + shown, schema=['predicate', 'rule', 'constants', 'gallery'], orient='row')


def table(predicates: Sequence[Predicate], *, status: object) -> pl.DataFrame:
    """One row per predicate: name, outcome, reason, rule, marks, inputs as JSON, and the results' status strip."""
    return pl.DataFrame(
        {
            'predicate': [each.name for each in predicates],
            'outcome': [each.outcome for each in predicates],
            'reason': [each.reason for each in predicates],
            'rule': [each.rule for each in predicates],
            'marks': [', '.join(each.marks) for each in predicates],
            'inputs': [json.dumps(dict(each.inputs), default=str) for each in predicates],
            'status': [str(status)] * len(predicates),
        }
    )
