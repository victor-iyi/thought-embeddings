"""(a) the score against chance and (b) against the strongest required brain-free floor, fold by fold."""

from typing import Final

import polars as pl

from the import verdict

from ._common import (
    ALPHA,
    GAZE_FLOORS,
    HEADLINE_GALLERY,
    LEVEL,
    MIN_FOLDS,
    REQUIRED_FLOORS,
    Predicate,
    Refused,
    Rows,
    changed,
    collected,
    coverage,
    distinct,
    evaluated,
    fold_means,
    fold_test,
    fold_votes,
    held_out,
    marks,
    planned,
)

FOLD_TEST: Final[str] = (
    f'Per planned fold d = score - reference, seeds averaged within the fold (an unscored seed adds d = 0); '
    f'holds when the {LEVEL:.0%} bootstrap interval of mean d over folds lies above 0, fails when it lies at or below '
    f'0, not shown when it straddles 0 (at least {MIN_FOLDS} folds). The exact sign test over folds and the old vote '
    'count are printed beside it as supporting information.'
)
"""The fold-level rule (a) and (b) share."""


def _selected(arm: str, gallery: str, metric: str) -> pl.Expr:
    """The rows of one arm, gallery and metric."""
    return (pl.col('arm') == arm) & (pl.col('gallery') == gallery) & (pl.col('metric') == metric)


def _hits_needed(queries: int, chance: float, alpha: float) -> int | None:
    """The fewest hits of `queries` whose exact binomial tail at `chance` is below `alpha`; None when none is."""
    low, high = 0, queries + 1
    while low < high:
        middle = (low + high) // 2
        if verdict.binomial_tail(middle, queries, chance) < alpha:
            high = middle
        else:
            low = middle + 1

    return low if low <= queries else None


def power(
    scores: Rows, *, arm: str = 'base', gallery: str = HEADLINE_GALLERY, metric: str = 'top_1', alpha: float = ALPHA
) -> str:
    """The power line: the hits one fold needs to clear chance at `alpha`, by the exact binomial tail."""
    rows = collected(scores).filter(_selected(arm, gallery, metric) & pl.col('k').is_not_null())
    if rows.is_empty():
        return f'power: no held-out {metric} with a binomial test on {gallery} for arm {arm}'

    lines = []
    for queries, chance in rows.select('denominator', 'chance').unique().sort('denominator', 'chance').iter_rows():
        needed = _hits_needed(queries, chance, alpha)
        if needed is None:
            lines.append(f'{queries} queries at chance {chance:.4f} cannot reach p < {alpha}')
        else:
            lines.append(f'{needed} of {queries} queries ({needed / queries:.1%}; chance {chance:.4f})')

    return f'power: one fold clears chance at p < {alpha} with ' + '; '.join(lines)


def clears_chance(  # noqa: PLR0913 - the options are keyword-only
    scores: Rows,
    runs: Rows,
    *,
    allow_partial: bool = False,
    arm: str = 'base',
    gallery: str = HEADLINE_GALLERY,
    metric: str = 'top_1',
    alpha: float = ALPHA,
) -> Predicate:
    """(a) The held-out score clears chance over the planned folds, by a fold bootstrap of score minus chance."""
    name = f'(a) {metric} on {gallery} clears chance'
    rule = (
        f'On the held-out report of arm {arm}, {metric} on {gallery} against chance. {FOLD_TEST} The vote counts folds '
        f'whose seeds mostly have exact binomial p < {alpha}. Necessary, not sufficient: inside a one-word band the '
        'exact word count still ranks texts, so a brain-free floor can clear chance too; read with (b).'
    )

    def check() -> Predicate:
        plan = planned(runs, arm)
        rows = collected(scores).filter(_selected(arm, gallery, metric))
        if rows.is_empty():
            raise Refused(f'no held-out {metric} on {gallery} for arm {arm} in the bundle')
        if rows.get_column('p').null_count() == rows.height:
            raise Refused(f'{metric} carries no binomial p (only top-k metrics do)')

        stamps = marks(rows)
        held_out(rows)
        distinct(rows, ('held_out', 'seed'))
        counts, partial = coverage(plan, rows, allow_partial=allow_partial)
        cells = rows.select('held_out', 'seed', pl.col('value').alias('score'), pl.col('chance').alias('reference'))
        outcome, tested, reason = fold_test(fold_means(plan, cells), 'chance')
        votes = fold_votes(
            plan,
            rows.with_columns(((pl.col('p') < alpha) & (pl.col('value') > pl.col('chance'))).alias('true')),
            missing=False,
        )
        voted = int(votes.get_column('true').sum())
        inputs = {
            **tested,
            'vote': f'{voted} of {votes.height} planned folds clear chance at p < {alpha}',
            'power': power(rows, arm=arm, gallery=gallery, metric=metric, alpha=alpha),
            **counts,
            'folds': votes.height,
            'dataset': ', '.join(sorted(rows.get_column('basis_dataset').unique().to_list())),
        }

        given = changed(arm=arm, gallery=gallery, metric=metric, alpha=alpha)

        return Predicate(name, rule, outcome, reason, inputs, stamps + partial + given)

    return evaluated(name, rule, check)


def _gaze(runs: Rows, arm: str) -> bool:
    """Whether the arm's view has a gaze route, as the bundle records per run; refused when it does not say."""
    rows = collected(runs).filter(pl.col('arm') == arm)
    if 'gaze' not in rows.columns or rows.get_column('gaze').null_count():
        raise Refused('the bundle does not record whether the view has a gaze route, so the gaze floor is unsettled')

    return bool(rows.get_column('gaze').any())


def clears_floors(  # noqa: PLR0913 - the options are keyword-only
    scores: Rows,
    floors: Rows,
    runs: Rows,
    *,
    allow_partial: bool = False,
    arm: str = 'base',
    gallery: str = HEADLINE_GALLERY,
    metric: str = 'top_1',
) -> Predicate:
    """(b) The held-out score clears the strongest required brain-free floor on its own basis, over planned folds."""
    required = REQUIRED_FLOORS.get(gallery, ())
    gaze = GAZE_FLOORS[gallery.startswith('text')]
    name = f'(b) every floor on {gallery} is cleared'
    rule = (
        f"For arm {arm}, {metric} on the score's own gallery ({gallery}) against the strongest required brain-free "
        f'floor of each cell: {", ".join(required) or "none registered"}, plus {gaze} when the view has a gaze '
        f'route. {FOLD_TEST} The vote counts folds whose seeds mostly clear every floor by their paired intervals.'
    )

    def check() -> Predicate:
        plan = planned(runs, arm)
        needed = (*required, gaze) if _gaze(runs, arm) else required
        if not needed:
            raise Refused(f'no brain-free floor is registered for {gallery}')

        rows = collected(floors).filter(_selected(arm, gallery, metric))
        if rows.is_empty():
            raise Refused(f'no floor on {gallery} ({metric}) for arm {arm} in the bundle')

        stamps = marks(rows)
        score_rows = collected(scores).filter(_selected(arm, gallery, metric))
        held_out(score_rows)
        distinct(score_rows, ('held_out', 'seed'))
        distinct(rows, ('held_out', 'seed', 'floor'))
        if rows.join(score_rows, on='run', how='anti').height:
            raise Refused('a floor row has no score row of its run, so nothing shows it is held out')

        present = set(rows.get_column('floor').unique().to_list())
        absent = [floor for floor in needed if floor not in present]
        if absent:
            raise Refused(f'the bundle has no {", ".join(absent)} floor on {gallery}; (b) needs every one')

        counts, partial = coverage(plan, score_rows, allow_partial=allow_partial)
        strongest = (
            rows.filter(pl.col('floor').is_in(needed))
            .group_by('held_out', 'seed')
            .agg(
                pl.col('floor_value').max().alias('reference'),
                pl.col('floor').sort_by('floor_value', descending=True).first().alias('strongest'),
                pl.col('floor').n_unique().alias('floors'),
            )
        )
        short = strongest.filter(pl.col('floors') < len(needed))
        if not short.is_empty():
            raise Refused(f'fold {short.item(0, "held_out")} seed {short.item(0, "seed")} lacks a required floor')

        cells = score_rows.select('held_out', 'seed', pl.col('value').alias('score')).join(
            strongest, on=['held_out', 'seed']
        )
        outcome, tested, reason = fold_test(fold_means(plan, cells), 'the strongest floor')
        everywhere = rows.group_by('held_out', 'seed').agg(
            (pl.col('cleared').all() & (pl.col('floor').n_unique() == len(present))).alias('true')
        )
        votes = fold_votes(plan, everywhere, missing=False)
        per_floor = rows.group_by('floor', maintain_order=True).agg(pl.col('cleared').sum(), pl.len().alias('cells'))
        inputs = {
            **tested,
            'vote': f'{int(votes.get_column("true").sum())} of {votes.height} planned folds clear every floor',
            'strongest floor': ', '.join(
                f'{floor} in {cells}'
                for floor, cells in strongest.group_by('strongest').len().sort('strongest').iter_rows()
            ),
            **counts,
            'folds': votes.height,
            'required': list(needed),
            **{
                f'floor {row["floor"]}': f'{row["cleared"]} of {row["cells"]} cells cleared'
                for row in per_floor.iter_rows(named=True)
            },
        }
        given = changed(arm=arm, gallery=gallery, metric=metric)

        return Predicate(name, rule, outcome, reason, inputs, stamps + partial + given)

    return evaluated(name, rule, check)
