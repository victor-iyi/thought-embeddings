"""(c) the fixed-window arm against base, and (d) the length probe."""

import numpy as np
import polars as pl

from the import verdict

from ._common import (
    FOLD_FRACTION,
    HEADLINE_GALLERY,
    LEVEL,
    MIN_FOLDS,
    PROBE_MARGIN,
    RESAMPLES,
    RETAINED,
    SEED,
    Outcome,
    Predicate,
    Refused,
    Rows,
    changed,
    collected,
    coverage,
    distinct,
    evaluated,
    fold_votes,
    held_out,
    marks,
    planned,
)


def _interval(values: np.ndarray) -> tuple[float, float]:
    """The central `LEVEL` interval of bootstrap draws (NaN draws ignored)."""
    tail = (1 - LEVEL) / 2
    low, high = np.nanquantile(values, [tail, 1 - tail])

    return float(low), float(high)


def base_against_fixed(  # noqa: PLR0913 - the options are keyword-only
    scores: Rows,
    runs: Rows,
    *,
    allow_partial: bool = False,
    base: str = 'base',
    fixed: str = 'fixed',
    gallery: str = HEADLINE_GALLERY,
    metric: str = 'rank_percentile',
    retained: float = RETAINED,
) -> Predicate:
    """(c) The fixed-window arm keeps enough of base's lift over chance, on the same queries; one-sided evidence."""
    name = f"(c) {fixed} keeps {base}'s lift on {gallery}"
    rule = (
        f'Over the planned folds of both arms, scored on the same gallery key, positives, denominator and queries, '
        f"the share of {base}'s mean lift over chance ({metric}) that {fixed} keeps has a {LEVEL:.0%} fold bootstrap "
        f'interval above {retained:.0%} (holds) or below it (fails); straddling it is not shown. Not evaluable '
        f"unless {base}'s own lift interval is above zero. Seeds are averaged within a fold first. If {fixed} loses "
        f"more than half of {base}'s lift: duration or later latencies; read with the gaze floor. One-sided evidence: "
        f'a hold supports the claim, a fail cannot say which. {retained:.0%} is a convention.'
    )

    def check() -> Predicate:
        plan = planned(runs, base).join(planned(runs, fixed), on=['held_out', 'seed'], how='inner')
        if plan.get_column('held_out').n_unique() < MIN_FOLDS:
            raise Refused(f'{base} and {fixed} share fewer than {MIN_FOLDS} planned folds')

        rows = collected(scores).filter((pl.col('gallery') == gallery) & (pl.col('metric') == metric))
        left = rows.filter(pl.col('arm') == base)
        right = rows.filter(pl.col('arm') == fixed)
        stamps = marks(pl.concat([left, right], how='diagonal_relaxed'))
        for side in (left, right):
            held_out(side)
            distinct(side, ('held_out', 'seed'))

        pairs = left.join(right, on=['held_out', 'seed'], suffix='_fixed')
        counts, partial = coverage(plan, pairs, allow_partial=allow_partial)
        if pairs.is_empty():
            raise Refused(f'no fold-seed cell has both {base} and {fixed} on {gallery}')

        for column in ('basis_dataset', 'gallery_key', 'positives', 'denominator', 'queries_scored'):
            if not pairs.filter(pl.col(column) != pl.col(f'{column}_fixed')).is_empty():
                raise Refused(f'the arms differ in {column}: not the same queries on the same basis')

        folds = (
            pairs.group_by('held_out')
            .agg(
                (pl.col('value') - pl.col('chance')).mean().alias('base'),
                (pl.col('value_fixed') - pl.col('chance_fixed')).mean().alias('fixed'),
            )
            .sort('held_out')
        )
        if folds.height < MIN_FOLDS:
            raise Refused(f'{folds.height} folds have both arms, fewer than {MIN_FOLDS}')

        lifts = folds.get_column('base').to_numpy()
        kept = folds.get_column('fixed').to_numpy()
        lift = verdict.bootstrap(lifts, resamples=RESAMPLES, level=LEVEL, seed=SEED)
        inputs: dict[str, object] = {
            **counts,
            'folds': folds.height,
            f'{base} mean lift': round(float(lifts.mean()), 6),
            f'{base} lift interval': (round(lift.low, 6), round(lift.high, 6)),
            f'{fixed} mean lift': round(float(kept.mean()), 6),
            'retained': retained,
            'level': LEVEL,
            'resamples': RESAMPLES,
        }
        given = changed(base=base, fixed=fixed, gallery=gallery, retained=retained)
        if not lift.low > 0:
            raise Refused(f'the interval of {base} lift over chance reaches {lift.low:.4f}: no lift shown to keep')

        # The package bootstraps a mean or a paired mean difference, not a ratio of two means over one set of draws,
        # so the retained share is resampled here, folds with replacement, both arms of a fold together.
        picks = np.random.default_rng(SEED).integers(0, lifts.size, size=(RESAMPLES, lifts.size))
        with np.errstate(divide='ignore', invalid='ignore'):
            shares = kept[picks].mean(axis=1) / lifts[picks].mean(axis=1)

        low, high = _interval(shares)
        share = float(kept.mean() / lifts.mean())
        inputs['share kept'] = round(share, 6)
        inputs['share interval'] = (round(low, 6), round(high, 6))
        outcome: Outcome = 'holds' if low >= retained else 'fails' if high < retained else 'not shown'
        reason = f"{fixed} keeps {share:.1%} of {base}'s lift ({LEVEL:.0%} interval {low:.1%} to {high:.1%})"

        return Predicate(name, rule, outcome, reason, inputs, stamps + partial + given)

    return evaluated(name, rule, check)


def length_probe(  # noqa: PLR0913 - the options are keyword-only
    probes: Rows | None,
    scores: Rows,
    runs: Rows,
    *,
    allow_partial: bool = False,
    arm: str = 'base',
    margin: float = PROBE_MARGIN,
    fraction: float = FOLD_FRACTION,
) -> Predicate:
    """(d) The length probe: the embedding does not carry word count beyond its control; the margin is a convention."""
    name = '(d) length is not decodable beyond control'
    rule = (
        f"For arm {arm}, a cell carries length when the length probe's held-out R^2 exceeds its permuted-target "
        f'control by more than {margin} (a convention); the rule fails when a strict majority of seeds carries it in '
        f'at least {fraction:.0%} of planned folds (an unscored cell counts as carrying). When it fails, a length '
        'route is open: read (b) with it. The text targets themselves encode length, so this bounds how much, not '
        'whether.'
    )

    def check() -> Predicate:
        plan = planned(runs, arm)
        if probes is None:
            raise Refused('the bundle carries no length probe')

        rows = collected(probes).filter((pl.col('arm') == arm) & (pl.col('target') == 'length'))
        rows = rows.drop_nulls(['r2', 'r2_control'])
        if rows.is_empty():
            raise Refused('the bundle carries no applicable length probe (no R^2) for this arm')

        stamps = marks(rows)
        distinct(rows, ('held_out', 'seed'))
        score_rows = collected(scores).filter(pl.col('arm') == arm)
        held_out(score_rows)
        if rows.join(score_rows, on='run', how='anti').height:
            raise Refused('a probe row has no score row of its run, so nothing shows it is held out')

        counts, partial = coverage(plan, rows, allow_partial=allow_partial)
        cells = rows.with_columns((pl.col('r2') - pl.col('r2_control') > margin).alias('true'))
        folds = fold_votes(plan, cells, missing=True)
        carrying = int(folds.get_column('true').sum())
        share = carrying / folds.height
        inputs = {
            **counts,
            'folds': folds.height,
            'folds carrying length': carrying,
            'share': round(share, 6),
            'margin': margin,
            'fraction': fraction,
        }
        outcome: Outcome = 'fails' if share >= fraction else 'holds'
        reason = f'{carrying} of {folds.height} planned folds carry length beyond the margin'
        given = changed(arm=arm, margin=margin, fraction=fraction)

        return Predicate(name, rule, outcome, reason, inputs, stamps + partial + given)

    return evaluated(name, rule, check)
