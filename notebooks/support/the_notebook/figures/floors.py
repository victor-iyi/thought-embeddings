"""The brain-free floor ladder: what each floor alone scores on every fold, beside that fold's chance."""

from typing import Final

import plotly.graph_objects as go
import polars as pl

from .. import theme
from ..theme import Mode
from ._common import BASIS_COLUMNS, FLOOR_SYMBOLS, counted, finish, frame, one_basis, require, span

# Floors that score the same sit a little apart on a fold's row, so none hides another.
FLOOR_STEP: Final[float] = 0.12


def ladder(
    rows: pl.DataFrame | pl.LazyFrame,
    *,
    metric: str = 'top_1',
    fixture: bool,
    status: object,
    mode: Mode = 'light',
) -> go.Figure:
    """One row per fold: each brain-free floor's score from `frames.floor_ladder`, beside the fold's chance.

    Note:
        A ladder holds no run, so the fixture mark is the caller's: say whether the dataset is synthetic.

    Raises:
        FigureError: A row has no basis, chance or value, the rows mix bases, or none match the metric.
    """
    what = f'floor ladder of {metric}'
    found = frame(rows).filter(pl.col('metric') == metric)
    require(found, (*BASIS_COLUMNS, 'fold', 'held_out', 'floor', 'value'), what)
    one_basis(found, what)

    folds = found.select('fold', 'held_out').unique().sort('fold')
    position = {fold: index for index, fold in enumerate(folds.get_column('held_out').to_list())}
    names = list(dict.fromkeys(found.sort('fold').get_column('floor').to_list()))
    colours = theme.palette(mode)
    figure = go.Figure()

    for index, name in enumerate(names):
        floor = found.filter(pl.col('floor') == name).sort('fold')
        offset = (index - (len(names) - 1) / 2) * FLOOR_STEP
        figure.add_trace(
            go.Scatter(
                name=f'floor {name}',
                legendgroup='floors',
                x=floor.get_column('value').to_list(),
                y=[position[fold] + offset for fold in floor.get_column('held_out').to_list()],
                mode='markers',
                marker={
                    'symbol': FLOOR_SYMBOLS[(index + 1) % len(FLOOR_SYMBOLS)],
                    'size': 12,
                    'color': colours.series[index % len(colours.series)],
                    'line': {'width': 2, 'color': colours.series[index % len(colours.series)]},
                },
                customdata=floor.select('held_out', 'queries_scored').rows(),
                hovertemplate=f'{name}: ' + '%{x:.4f} on fold %{customdata[0]}, n %{customdata[1]}<extra></extra>',
            )
        )

    # Chance differs per fold (each fold has its own gallery), so it is drawn on each fold's row.
    per_fold = found.group_by('held_out').agg(pl.col('chance').first())
    figure.add_trace(
        go.Scatter(
            name='chance',
            x=per_fold.get_column('chance').to_list(),
            y=[position[fold] for fold in per_fold.get_column('held_out').to_list()],
            mode='markers',
            marker={'symbol': 'line-ns-open', 'size': 26, 'line': {'width': 2, 'color': colours.chance}},
            hovertemplate='chance %{x:.4f}<extra></extra>',
        )
    )

    figure.update_layout(
        xaxis={'title': {'text': f'{metric} of the floor alone (no brain data)'}, 'range': [0, 1]},
        yaxis={'tickvals': list(position.values()), 'ticktext': list(position), 'title': {'text': 'held-out fold'}},
        height=max(360, 60 * len(position) + 220),
    )
    marked = found.with_columns(scratch=pl.lit(value=False), fixture=pl.lit(fixture))
    per_fold_queries = span(found.get_column('denominator').cast(pl.Float64)).replace('.0000', '')

    return finish(
        figure,
        marked,
        title=f'brain-free floors: {metric} per fold on {found.item(0, "gallery")}',
        kind='ladder',
        status=status,
        mode=mode,
        n=f'{per_fold_queries} queries per fold, {counted(len(position), "fold")}, {counted(len(names), "floor")}',
    )
