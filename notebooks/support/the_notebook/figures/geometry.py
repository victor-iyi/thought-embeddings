"""Descriptive geometry figures: similarity heatmaps and 2-D maps of one run's embeddings."""

from collections.abc import Sequence
from typing import Final

import numpy as np
import plotly.graph_objects as go
import polars as pl
from numpy.typing import NDArray

from .. import theme
from ..frames import IN_SAMPLE, EmbeddingTable
from ..theme import Mode
from ._common import ILLUSTRATION, FigureError, counted, finish

SQUARE: Final[int] = 2
"""The dimensions of a similarity matrix."""

WEBGL_ABOVE: Final[int] = 1000
"""Maps with more points than this draw through WebGL."""


def _illustration(figure: go.Figure, line: str) -> None:
    """The line that says a geometry figure is an illustration, above the plot."""
    figure.add_annotation(
        name='illustration',
        text=line,
        xref='paper',
        yref='paper',
        x=0.0,
        y=1.0,
        xanchor='left',
        yanchor='bottom',
        showarrow=False,
        font={'size': 11},
    )


def heatmap(  # noqa: PLR0913 - the options are keyword-only
    matrix: NDArray[np.floating],
    labels: Sequence[str],
    *,
    statistic: str,
    n: int,
    dataset: str,
    run: str | None = None,
    scratch: bool,
    fixture: bool,
    value_range: tuple[float, float] = (0.0, 1.0),
    note: str = ILLUSTRATION,
    status: object,
    mode: Mode = 'light',
) -> go.Figure:
    """A square similarity matrix (CKA, cosine, RSA) on a fixed colour scale, each cell written out, n stated.

    Note:
        `scratch` and `fixture` have no default: pass the marks of the runs the matrix compares (any of them).
        `note` is the line shown with the matrix; the default speaks of one run's embeddings, so a matrix of anything
        else (text spaces, say) passes its own, and an empty note shows none.

    Raises:
        FigureError: The matrix is not square, does not match the labels, or holds a non-finite value.
    """
    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != SQUARE or values.shape[0] != values.shape[1] or values.shape[0] != len(labels):
        raise FigureError(f'heatmap: a {values.shape} matrix for {len(labels)} labels')
    if not np.isfinite(values).all():
        raise FigureError('heatmap: the matrix holds a non-finite value')

    low, high = value_range
    diverging = low < 0 < high
    colours = theme.palette(mode)
    figure = go.Figure(
        go.Heatmap(
            name='similarity',
            z=values.tolist(),
            x=list(labels),
            y=list(labels),
            zmin=low,
            zmax=high,
            colorscale=[[0.0, colours.series[0]], [0.5, colours.surface], [1.0, colours.series[1]]]
            if diverging
            else [[index / 4, colour] for index, colour in enumerate(colours.ramp)],
            texttemplate='%{z:.2f}',
            colorbar={'title': {'text': statistic}},
        )
    )
    figure.update_layout(
        yaxis={'autorange': 'reversed', 'scaleanchor': 'x'},
        height=max(420, 36 * len(labels) + 220),
    )
    if note.strip():
        _illustration(figure, note)

    rows = pl.DataFrame({'dataset': [dataset], 'run': [run], 'scratch': [scratch], 'fixture': [fixture]})
    finish(
        figure,
        rows,
        title=f'{statistic} (descriptive)',
        kind='heatmap',
        status=status,
        mode=mode,
        basis=f'descriptive {statistic}, colour scale fixed at {low} to {high}',
        chance='n/a (descriptive)',
        n=counted(n, 'row'),
    )

    return figure


def embedding_map(  # noqa: PLR0913 - the options are keyword-only
    table: EmbeddingTable,
    coords: NDArray[np.floating],
    *,
    method: str,
    dataset: str,
    score: str | None = None,
    status: object,
    mode: Mode = 'light',
) -> go.Figure:
    """A 2-D map of one run's embeddings by subject: filled held out, open in-sample, open with a dot for no role.

    Raises:
        FigureError: The coordinates do not match the table's rows.
    """
    points = np.asarray(coords, dtype=np.float64)
    if points.shape != (table.rows.height, 2):
        raise FigureError(f'map: coordinates of shape {points.shape} for {table.rows.height} rows')

    rows = table.rows.with_columns(pl.Series('x', points[:, 0]), pl.Series('y', points[:, 1]))
    subjects = sorted(rows.get_column('subject').unique().to_list())
    trace = go.Scattergl if rows.height > WEBGL_ABOVE else go.Scatter
    colours = theme.palette(mode)
    figure = go.Figure()

    # Three groups, never two: a row whose role the archive does not name is not presented as held out.
    rows = rows.with_columns(
        pl.when(pl.col('role') == 'test')
        .then(pl.lit('held out'))
        .when(pl.col('role').is_in(list(IN_SAMPLE)))
        .then(pl.lit('in-sample'))
        .otherwise(pl.lit('unknown role'))
        .alias('group')
    )
    for (subject, group_name), group in rows.sort('subject', 'group').group_by('subject', 'group', maintain_order=True):
        index = subjects.index(subject)
        colour = colours.series[index % len(colours.series)]
        symbol = theme.SYMBOLS[index % len(theme.SYMBOLS)]
        role = '/'.join(sorted(group.get_column('role').unique().to_list()))
        glyph = {'held out': symbol, 'in-sample': f'{symbol}-open'}.get(str(group_name), f'{symbol}-open-dot')
        figure.add_trace(
            trace(
                name=f'{subject} ({group_name}: {role})',
                legendgroup=str(subject),
                x=group.get_column('x').to_list(),
                y=group.get_column('y').to_list(),
                mode='markers',
                marker={'color': colour, 'symbol': glyph, 'size': 7, 'line': {'width': 1, 'color': colour}},
                customdata=group.select('subject', 'role', 'task', 'n_words').rows(),
                hovertemplate='%{customdata[0]}, %{customdata[1]}, %{customdata[2]}, %{customdata[3]} words'
                '<extra></extra>',
            )
        )

    line = ILLUSTRATION + '<br>' + (score if score else 'Read the score of this run in its held-out report.')
    _illustration(figure, line)
    figure.update_layout(
        xaxis={'title': {'text': f'{method} 1'}},
        yaxis={'title': {'text': f'{method} 2'}},
        height=560,
    )
    marks = pl.DataFrame(
        {
            'dataset': [dataset],
            'run': [table.run],
            'held_out': [table.held_out],
            'scratch': [table.scratch],
            'fixture': [table.fixture],
        }
    )

    return finish(
        figure,
        marks,
        title=f'{method} map of {table.run_name} (one fold, one model)',
        kind='map',
        status=status,
        mode=mode,
        basis=f'descriptive {method} of {rows.height} rows; held-out subject {table.held_out}',
        chance='n/a (descriptive)',
        n=f'{counted(rows.height, "row")} of one run',
    )
