"""Held-out score figures: the per-fold forest, arm against arm, and rank-percentile distributions."""

from collections.abc import Callable, Sequence
from typing import Final

import plotly.graph_objects as go
import polars as pl

from .. import theme
from ..theme import Mode
from ._common import (
    BASIS_COLUMNS,
    FLOOR_SYMBOLS,
    MARKS,
    SAME,
    FigureError,
    finish,
    frame,
    held_out_only,
    one_basis,
    require,
    series_style,
    span,
)

# Seeds of one arm sit a little apart on a fold's row so their intervals do not overlap.
SEED_STEP: Final[float] = 0.12

SAME_QUERIES: Final[tuple[str, ...]] = ('basis_dataset', 'gallery', 'gallery_key', 'positives', 'denominator')
"""What two score rows must share to stand on one basis: the same gallery over the same queries."""

FOLD_BASIS: Final[tuple[str, ...]] = ('gallery_key', 'denominator', 'queries_scored', 'chance')
"""What every run of one fold must share for the fold's row to carry one chance marker and one floor per name."""


def _select(scores: pl.DataFrame | pl.LazyFrame, gallery: str, metric: str, what: str) -> pl.DataFrame:
    """The score rows of one gallery and metric, refused without a basis or marks, not held out, or on mixed bases."""
    rows = frame(scores).filter((pl.col('gallery') == gallery) & (pl.col('metric') == metric))
    require(rows, (*BASIS_COLUMNS, *MARKS, 'value', 'ci_low', 'ci_high', 'held_out', 'arm', 'seed'), what)
    held_out_only(rows, what)
    one_basis(rows, what)

    return rows


def _floors_of(floors: pl.DataFrame | pl.LazyFrame | None, rows: pl.DataFrame) -> pl.DataFrame:
    """The floor rows of `rows` (same run, gallery, metric and gallery key), refused off the score's own basis."""
    if floors is None:
        return pl.DataFrame()

    keys = rows.select('run', 'gallery', 'metric', 'gallery_key', 'basis_dataset', 'denominator').unique()
    matched = frame(floors).join(keys, on=['run', 'gallery', 'metric'], how='inner', suffix='_score')
    if matched.is_empty():
        return matched

    require(
        matched, ('floor', 'floor_value', 'cleared', 'chance', 'gallery_key', 'basis_dataset', 'denominator'), 'floors'
    )
    for column in ('gallery_key', 'basis_dataset', 'denominator'):
        differ = matched.filter(pl.col(column) != pl.col(f'{column}_score'))
        if not differ.is_empty():
            raise FigureError(
                f'floors: floor {differ.item(0, "floor")} of run {differ.item(0, "run")} differs from its score in '
                f"{column}; a floor is drawn only on the score's own basis"
            )

    return matched.drop(f'{column}_score' for column in ('gallery_key', 'basis_dataset', 'denominator'))


def _one_per_fold(rows: pl.DataFrame, columns: Sequence[str], what: str) -> None:
    """Refuses a fold whose runs differ in any of `columns`: its row cannot carry one marker for them."""
    for column in columns:
        spread = rows.group_by('held_out').agg(pl.col(column).n_unique().alias('distinct'))
        mixed = spread.filter(pl.col('distinct') > 1)
        if not mixed.is_empty():
            raise FigureError(
                f'{what}: the runs of fold {mixed.item(0, "held_out")} differ in {column}; draw arms on different '
                'bases in separate figures'
            )


def forest(  # noqa: PLR0913 - the options are keyword-only
    scores: pl.DataFrame | pl.LazyFrame,
    floors: pl.DataFrame | pl.LazyFrame | None = None,
    *,
    gallery: str,
    metric: str = 'top_1',
    status: object,
    mode: Mode = 'light',
) -> go.Figure:
    """One row per held-out fold: each arm and seed's score with its interval, beside chance and every floor.

    Raises:
        FigureError: A row has no basis or chance, the rows mix bases, or none match.
    """
    what = f'forest of {metric} on {gallery}'
    rows = _select(scores, gallery, metric, what).sort('held_out', 'arm', 'seed')
    _one_per_fold(rows, FOLD_BASIS, what)
    floor_rows = _floors_of(floors, rows)
    folds = sorted(rows.get_column('held_out').unique().to_list())
    position = {fold: index for index, fold in enumerate(folds)}
    arms = sorted(rows.get_column('arm').unique().to_list())
    seeds = sorted(rows.get_column('seed').unique().to_list())
    groups = len(arms) * len(seeds)
    colours = theme.palette(mode)
    figure = go.Figure()

    for arm_index, arm in enumerate(arms):
        colour, symbol, _ = series_style(arm_index, mode)
        for seed_index, seed in enumerate(seeds):
            group = rows.filter((pl.col('arm') == arm) & (pl.col('seed') == seed))
            if group.is_empty():
                continue

            offset = (arm_index * len(seeds) + seed_index - (groups - 1) / 2) * SEED_STEP
            scratch = bool(group.get_column('scratch').any()) if 'scratch' in group.columns else False
            values = group.get_column('value')
            figure.add_trace(
                go.Scatter(
                    name=f'{arm} seed {seed}' + (' (scratch)' if scratch else ''),
                    legendgroup=arm,
                    x=values.to_list(),
                    y=[position[fold] + offset for fold in group.get_column('held_out').to_list()],
                    mode='markers',
                    marker={'color': colour, 'symbol': f'{symbol}-open' if scratch else symbol, 'size': 9},
                    error_x={
                        'type': 'data',
                        'symmetric': False,
                        'array': (group.get_column('ci_high') - values).to_list(),
                        'arrayminus': (values - group.get_column('ci_low')).to_list(),
                        'color': colour,
                    },
                    customdata=group.select('held_out', 'p', 'queries_scored').rows(),
                    hovertemplate='fold %{customdata[0]}: %{x:.4f}, p %{customdata[1]}, n %{customdata[2]}'
                    '<extra>%{fullData.name}</extra>',
                )
            )

    # Chance and floors differ per fold, so each is drawn on its fold's row, never as one line across folds; every run
    # of a fold shares them (checked above), so the first is the fold's.
    per_fold = rows.group_by('held_out').agg(pl.col('chance').first()).sort('held_out')
    figure.add_trace(
        go.Scatter(
            name='chance',
            x=per_fold.get_column('chance').to_list(),
            y=[position[fold] for fold in per_fold.get_column('held_out').to_list()],
            mode='markers',
            marker={'symbol': 'line-ns-open', 'size': 22, 'line': {'width': 2, 'color': colours.chance}},
            hovertemplate='chance %{x:.4f}<extra></extra>',
        )
    )
    _floor_traces(figure, floor_rows, lambda fold: float(position[fold]), mode)

    figure.update_layout(
        xaxis={'title': {'text': f'{metric} (held-out report)'}, 'range': [0, 1]},
        yaxis={'tickvals': list(position.values()), 'ticktext': folds, 'title': {'text': 'held-out fold'}},
        height=max(360, 60 * len(folds) + 220),
    )

    return finish(figure, rows, title=f'{metric} per fold on {gallery}', kind='forest', status=status, mode=mode)


def _floor_traces(figure: go.Figure, floors: pl.DataFrame, place: Callable[[str], float], mode: Mode) -> None:
    """One trace per floor: its value on each fold's row, marked by its own glyph, with cleared or not in the hover."""
    if floors.is_empty():
        return

    colours = theme.palette(mode)
    names = list(dict.fromkeys(floors.get_column('floor').to_list()))
    for index, name in enumerate(names):
        rows = (
            floors.filter(pl.col('floor') == name)
            .group_by('held_out')
            .agg(
                pl.col('floor_value').first(),
                (pl.col('floor_value').max() - pl.col('floor_value').min()).alias('spread'),
                pl.col('cleared').all().alias('all_cleared'),
            )
        )
        uneven = rows.filter(pl.col('spread') >= SAME)
        if not uneven.is_empty():
            raise FigureError(
                f'floor {name} differs between the runs of fold {uneven.item(0, "held_out")}; it is not one floor'
            )

        figure.add_trace(
            go.Scatter(
                name=f'floor {name}',
                legendgroup='floors',
                x=rows.get_column('floor_value').to_list(),
                y=[place(fold) for fold in rows.get_column('held_out').to_list()],
                mode='markers',
                marker={
                    'symbol': FLOOR_SYMBOLS[index % len(FLOOR_SYMBOLS)],
                    'size': 14,
                    'color': colours.floor,
                    'line': {'width': 2, 'color': colours.floor},
                },
                customdata=rows.select('held_out', 'all_cleared').rows(),
                hovertemplate=f'{name}: ' + '%{x:.4f}, cleared on every run of fold %{customdata[0]}: %{customdata[1]}'
                '<extra></extra>',
            )
        )


def arms(  # noqa: PLR0913 - the options are keyword-only
    scores: pl.DataFrame | pl.LazyFrame,
    floors: pl.DataFrame | pl.LazyFrame | None = None,
    *,
    gallery: str,
    a: str,
    b: str,
    metric: str = 'rank_percentile',
    status: object,
    mode: Mode = 'light',
) -> go.Figure:
    """Arm `b` against arm `a`, one point per fold and seed on the same basis, with chance, floors and the diagonal.

    Raises:
        FigureError: A pair differs in dataset, gallery, gallery key, positives, denominator or queries scored, or no
            fold and seed has both arms.
    """
    rows = _select(scores, gallery, metric, f'{b} against {a} on {gallery}')
    left = rows.filter(pl.col('arm') == a)
    right = rows.filter(pl.col('arm') == b)
    pairs = left.join(right, on=['held_out', 'seed'], suffix='_b')
    if pairs.is_empty():
        raise FigureError(f'no fold and seed has both {a} and {b} on {gallery}')

    for column in (*SAME_QUERIES, 'queries_scored'):
        differ = pairs.filter(pl.col(column) != pl.col(f'{column}_b'))
        if not differ.is_empty():
            raise FigureError(
                f'{a} and {b} differ in {column} on fold {differ.item(0, "held_out")}: not the same basis'
            )

    colours = theme.palette(mode)
    figure = go.Figure()
    figure.add_shape(
        name='equal',
        type='line',
        x0=0,
        y0=0,
        x1=1,
        y1=1,
        line={'color': colours.rule_strong, 'dash': 'dot'},
    )
    colour, symbol, _ = series_style(0, mode)
    figure.add_trace(
        go.Scatter(
            name=f'{b} against {a}',
            x=pairs.get_column('value').to_list(),
            y=pairs.get_column('value_b').to_list(),
            mode='markers',
            marker={'color': colour, 'symbol': symbol, 'size': 9},
            error_x={
                'type': 'data',
                'symmetric': False,
                'array': (pairs.get_column('ci_high') - pairs.get_column('value')).to_list(),
                'arrayminus': (pairs.get_column('value') - pairs.get_column('ci_low')).to_list(),
            },
            error_y={
                'type': 'data',
                'symmetric': False,
                'array': (pairs.get_column('ci_high_b') - pairs.get_column('value_b')).to_list(),
                'arrayminus': (pairs.get_column('value_b') - pairs.get_column('ci_low_b')).to_list(),
            },
            customdata=pairs.select('held_out', 'seed').rows(),
            hovertemplate='fold %{customdata[0]} seed %{customdata[1]}: %{x:.4f} vs %{y:.4f}<extra></extra>',
        )
    )
    figure.add_trace(
        go.Scatter(
            name='chance',
            x=pairs.get_column('chance').to_list(),
            y=pairs.get_column('chance_b').to_list(),
            mode='markers',
            marker={'symbol': 'cross-thin-open', 'size': 12, 'line': {'width': 2, 'color': colours.chance}},
        )
    )

    floor_rows = _floors_of(floors, rows)
    if not floor_rows.is_empty():
        keyed = floor_rows.select('arm', 'held_out', 'seed', 'floor', 'floor_value')
        both = keyed.filter(pl.col('arm') == a).join(
            keyed.filter(pl.col('arm') == b), on=['held_out', 'seed', 'floor'], suffix='_b'
        )
        for index, name in enumerate(dict.fromkeys(both.get_column('floor').to_list())):
            floor = both.filter(pl.col('floor') == name)
            figure.add_trace(
                go.Scatter(
                    name=f'floor {name}',
                    legendgroup='floors',
                    x=floor.get_column('floor_value').to_list(),
                    y=floor.get_column('floor_value_b').to_list(),
                    mode='markers',
                    marker={'symbol': FLOOR_SYMBOLS[index % len(FLOOR_SYMBOLS)], 'size': 12, 'color': colours.floor},
                )
            )

    above = int((pairs.get_column('value_b') > pairs.get_column('value')).sum())
    figure.add_annotation(
        name='pairs',
        text=f'{b} above {a} in {above} of {pairs.height} fold-seed pairs (descriptive)',
        xref='paper',
        yref='paper',
        x=0.0,
        y=1.0,
        xanchor='left',
        yanchor='bottom',
        showarrow=False,
    )
    figure.update_layout(
        xaxis={'title': {'text': f'{a}: {metric}'}, 'range': [0, 1]},
        yaxis={'title': {'text': f'{b}: {metric}'}, 'range': [0, 1], 'scaleanchor': 'x'},
        height=560,
    )

    return finish(figure, rows, title=f'{b} against {a}: {metric} on {gallery}', kind='arms', status=status, mode=mode)


def rank_percentiles(  # noqa: PLR0913 - the options are keyword-only
    per_query: pl.DataFrame | pl.LazyFrame,
    scores: pl.DataFrame | pl.LazyFrame,
    floors: pl.DataFrame | pl.LazyFrame | None = None,
    *,
    gallery: str,
    status: object,
    mode: Mode = 'light',
) -> go.Figure:
    """The distribution of per-query rank percentiles per arm and seed (ECDF), with chance and floors on the same basis.

    Raises:
        FigureError: The cards' rank-percentile rows lack a basis or chance, or no query matches.
    """
    rows = _select(scores, gallery, 'rank_percentile', f'rank percentiles on {gallery}')
    queries = frame(per_query).filter(pl.col('gallery') == gallery).join(rows.select('run'), on='run', how='semi')
    if queries.is_empty():
        raise FigureError(f'no per-query rank percentile on {gallery} for the scored runs')

    colours = theme.palette(mode)
    figure = go.Figure()
    for index, ((arm, seed), group) in enumerate(
        queries.sort('arm', 'seed').group_by(['arm', 'seed'], maintain_order=True)
    ):
        colour, _, dash = series_style(index, mode)
        values = group.get_column('rank_percentile').drop_nulls().sort()
        count = values.len()
        figure.add_trace(
            go.Scatter(
                name=f'{arm} seed {seed} ({count} queries)',
                x=values.to_list(),
                y=[(position + 1) / count for position in range(count)],
                mode='lines',
                line={'color': colour, 'dash': dash, 'shape': 'hv'},
            )
        )

    _vertical(figure, 'chance', rows.get_column('chance'), colours.chance, 'dot')
    floor_rows = _floors_of(floors, rows)
    if not floor_rows.is_empty():
        for name in dict.fromkeys(floor_rows.get_column('floor').to_list()):
            values = floor_rows.filter(pl.col('floor') == name).get_column('floor_value')
            _vertical(figure, f'floor {name}', values, colours.floor, 'dash')

    figure.update_layout(
        xaxis={'title': {'text': 'rank percentile (1 best)'}, 'range': [0, 1]},
        yaxis={'title': {'text': 'share of queries at or below'}, 'range': [0, 1]},
        height=480,
    )

    return finish(
        figure, rows, title=f'Rank percentiles on {gallery}', kind='rank_percentiles', status=status, mode=mode
    )


def _vertical(figure: go.Figure, name: str, values: pl.Series, colour: str, dash: str) -> None:
    """A vertical line at a value, or a band over the range when folds differ, named and in the legend."""
    low, high = values.min(), values.max()
    if not isinstance(low, int | float) or not isinstance(high, int | float):
        return

    label = f'{name} {span(values)}'
    if high - low < SAME:
        figure.add_shape(
            name=name,
            type='line',
            x0=low,
            x1=low,
            y0=0,
            y1=1,
            line={'color': colour, 'dash': dash, 'width': 2},
            showlegend=True,
            label={'text': label, 'textposition': 'end'},
        )
    else:
        figure.add_shape(
            name=name,
            type='rect',
            x0=low,
            x1=high,
            y0=0,
            y1=1,
            line={'color': colour, 'dash': dash, 'width': 1},
            fillcolor=colour,
            opacity=0.18,
            showlegend=True,
            label={'text': label, 'textposition': 'top center'},
        )
