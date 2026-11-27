"""Training dynamics (loss terms, validation scores, the selection point), throughput, and resources over time."""

import json
from collections.abc import Sequence
from typing import Final

import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from .. import theme
from ..frames import KEY_PREFIX
from ..theme import Mode
from ._common import FigureError, counted, finish, frame, require, series_style

TERMS: Final[tuple[str, ...]] = ('loss/total', 'loss/e2t', 'loss/t2e', 'loss/var', 'loss/cov')
"""The loss terms drawn by default."""

GIB: Final[float] = float(1 << 30)
"""Bytes in a GiB."""

NOT_RETRIEVAL: Final[str] = 'not a retrieval number'
"""The footer's basis for figures that hold no score."""

# A trace of more points than this is cut to each bucket's lowest and highest value, so a peak still shows while the
# figure stays the same size however long the session ran.
POINTS: Final[int] = 2000
"""The most points a time-series trace draws."""

THINNED: Final[str] = f'at most {POINTS} points per trace (each bucket keeps its minimum and maximum)'
"""The footer's note on the point budget."""


def thin(x: pl.Series, y: pl.Series, budget: int = POINTS) -> tuple[list, list]:
    """`x` and `y` as lists of at most `budget` points: in order, each of `budget / 2` buckets keeps its min and max."""
    if x.len() <= budget:
        return x.to_list(), y.to_list()

    buckets = budget // 2
    rows = (
        pl.DataFrame({'x': x, 'y': y})
        .with_row_index('i')
        .with_columns((pl.col('i').cast(pl.Int64) * buckets // pl.len()).alias('bucket'))
    )
    position = pl.int_range(pl.len()).over('bucket')
    kept = rows.filter(
        (position == pl.col('y').arg_min().over('bucket')) | (position == pl.col('y').arg_max().over('bucket'))
    ).sort('i')

    return kept.get_column('x').to_list(), kept.get_column('y').to_list()


def _one_run(rows: pl.DataFrame, run: str, what: str) -> pl.DataFrame:
    """The rows of one run, named by its key, key prefix, id or name."""
    match = (pl.col('run') == run) | (pl.col('run_id') == run) | (pl.col('run_name') == run)
    if len(run) >= KEY_PREFIX:
        match = match | pl.col('run').str.starts_with(run)

    chosen = rows.filter(match)
    if chosen.is_empty():
        raise FigureError(f'{what}: no rows for run {run!r}')
    if chosen.get_column('run').n_unique() > 1:
        raise FigureError(f'{what}: {run!r} names several runs; name one by key, id or name')

    return chosen


# A validation row keeps its basis as Verdict's JSON; the footer names positives and fits as a score row's columns do.
def _basis_columns() -> list[pl.Expr]:
    """The positives, fit and model fit read from each validation row's basis JSON; `n/a` where it says none."""
    paths = {'positives': '$.positives', 'fit': '$.fit.kind', 'model_fit': '$.model.kind'}

    return [pl.col('basis').str.json_path_match(path).fill_null('n/a').alias(name) for name, path in paths.items()]


def _floor_values(floors: str | None) -> dict[str, float]:
    """The floor values of one validation row's floors column: name -> value."""
    if not floors:
        return {}

    values = {}
    for outcome in json.loads(floors):
        spec = outcome.get('floor', {})
        kind = spec.get('floor')
        detail = spec.get('tol', spec.get('kind', spec.get('name', '')))
        name = f'length +-{detail}' if kind == 'length' else f'{kind} {detail}'
        if isinstance(outcome.get('value'), int | float):
            values[name] = float(outcome['value'])

    return values


def training(  # noqa: PLR0913 - the options are keyword-only
    scalars: pl.DataFrame | pl.LazyFrame,
    validation: pl.DataFrame | pl.LazyFrame | None = None,
    *,
    run: str,
    terms: Sequence[str] = TERMS,
    metric: str = 'rank_percentile',
    gallery: str | None = None,
    status: object,
    mode: Mode = 'light',
) -> go.Figure:
    """One run's loss terms by update and, below, its validation score with chance, floors and the selected update.

    Raises:
        FigureError: The run has no scalars, or a validation row lacks its basis or chance.
    """
    losses = _one_run(frame(scalars), run, 'training dynamics').filter(pl.col('name').is_in(list(terms)))
    if losses.is_empty():
        raise FigureError(f'training dynamics: run {run!r} recorded none of {", ".join(terms)}')

    scored = None
    if validation is not None:
        scored = _one_run(frame(validation), run, 'validation scores').filter(pl.col('metric') == metric)
        if gallery is None:
            selection = scored.filter(pl.col('purpose') == 'selection').get_column('gallery').unique().sort()
            gallery = selection.item(0) if selection.len() else None
        scored = scored.filter(pl.col('gallery') == gallery).sort('u')
        require(scored, ('chance', 'basis', 'gallery_key', 'denominator', 'value', 'ci_low', 'ci_high'), 'validation')
        scored = scored.with_columns(_basis_columns())

    colours = theme.palette(mode)
    panels = 2 if scored is not None else 1
    titles = ['loss terms'] + (
        [f'validation {metric} on {gallery} (selection role, not held out)'] if scored is not None else []
    )
    figure = make_subplots(rows=panels, cols=1, shared_xaxes=True, vertical_spacing=0.08, subplot_titles=titles)

    kept = losses.filter(~pl.col('lost'))
    for index, term in enumerate(dict.fromkeys(term for term in terms if term in kept.get_column('name').to_list())):
        colour, symbol, dash = series_style(index, mode)
        series = kept.filter(pl.col('name') == term).sort('u')
        x, y = thin(series.get_column('u'), series.get_column('value'))
        figure.add_trace(
            go.Scatter(
                name=term,
                x=x,
                y=y,
                mode='lines' if len(x) < series.height else 'lines+markers',
                line={'color': colour, 'dash': dash},
                marker={'symbol': symbol, 'size': 5},
            ),
            row=1,
            col=1,
        )

    if scored is not None:
        _validation_traces(figure, scored, colours, mode)

    lost = losses.height - kept.height
    if lost:
        figure.add_annotation(
            name='lost',
            text=f'{lost} scalar rows from redone work are not drawn',
            xref='paper',
            yref='paper',
            x=0.0,
            y=1.06,
            showarrow=False,
            xanchor='left',
        )
    figure.update_xaxes(title={'text': 'update'}, row=panels, col=1)
    figure.update_layout(height=320 * panels + 160)
    rows = scored if scored is not None and not scored.is_empty() else losses
    name = losses.item(0, 'run_name')

    return finish(
        figure,
        rows,
        title=f'Training dynamics of {name}',
        kind='training',
        status=status,
        mode=mode,
        basis=None if rows is scored else NOT_RETRIEVAL,
        chance=None if rows is scored else 'n/a',
        n=None if rows is scored else THINNED,
    )


def _validation_traces(figure: go.Figure, scored: pl.DataFrame, colours: theme.Palette, mode: Mode) -> None:
    """The validation score with its interval, chance, each floor, and the selected update."""
    colour, symbol, _ = series_style(0, mode)
    values = scored.get_column('value')
    units = scored.get_column('u').to_list()
    figure.add_trace(
        go.Scatter(
            name='validation score',
            x=units,
            y=values.to_list(),
            mode='lines+markers',
            line={'color': colour},
            marker={'symbol': symbol},
            error_y={
                'type': 'data',
                'symmetric': False,
                'array': (scored.get_column('ci_high') - values).to_list(),
                'arrayminus': (values - scored.get_column('ci_low')).to_list(),
            },
        ),
        row=2,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            name='chance',
            x=units,
            y=scored.get_column('chance').to_list(),
            mode='lines',
            line={'color': colours.chance, 'dash': 'dot'},
        ),
        row=2,
        col=1,
    )

    floors = [_floor_values(value) for value in scored.get_column('floors').to_list()]
    names = list(dict.fromkeys(name for row in floors for name in row))
    for index, name in enumerate(names):
        figure.add_trace(
            go.Scatter(
                name=f'floor {name}',
                legendgroup='floors',
                x=units,
                y=[row.get(name) for row in floors],
                mode='lines',
                line={'color': colours.floor, 'dash': theme.DASHES[(index + 1) % len(theme.DASHES)], 'width': 1},
            ),
            row=2,
            col=1,
        )

    selected = scored.filter(pl.col('selected'))
    if not selected.is_empty():
        unit = selected.item(0, 'u')
        # One line through every panel: the panels share their x axis.
        figure.add_shape(
            name='selected',
            type='line',
            xref='x',
            yref='paper',
            x0=unit,
            x1=unit,
            y0=0,
            y1=1,
            line={'color': colours.model, 'dash': 'dash'},
        )
        figure.add_trace(
            go.Scatter(
                name=f'selected (update {unit})',
                x=[unit],
                y=[selected.item(0, 'value')],
                mode='markers',
                marker={'symbol': 'star', 'size': 14, 'color': colours.model},
            ),
            row=2,
            col=1,
        )


def throughput(
    scalars: pl.DataFrame | pl.LazyFrame,
    *,
    status: object,
    mode: Mode = 'light',
) -> go.Figure:
    """Updates per second over each run's wall time, from the times its scalars were written.

    Raises:
        FigureError: No run has two updates to measure between.
    """
    rows = frame(scalars).filter(~pl.col('lost'))
    require(rows, ('run', 'u', 't', 'scratch', 'fixture'), 'throughput')
    steps = (
        rows.group_by('run', 'run_name', 'arm', 'u')
        .agg(pl.col('t').min())
        .sort('run', 'u')
        .with_columns(
            (pl.col('t') - pl.col('t').min().over('run')).alias('elapsed'),
            (pl.col('u').diff().over('run') / pl.col('t').diff().over('run')).alias('rate'),
        )
        .drop_nulls('rate')
        .filter(pl.col('rate').is_finite())
    )
    if steps.is_empty():
        raise FigureError('throughput: no run has two updates written at different times')

    arms = sorted(steps.get_column('arm').unique().to_list())
    figure = go.Figure()
    for (key, name, arm), group in steps.group_by('run', 'run_name', 'arm', maintain_order=True):
        colour, symbol, dash = series_style(arms.index(arm), mode)
        x, y = thin(group.get_column('elapsed'), group.get_column('rate'))
        figure.add_trace(
            go.Scatter(
                name=str(name),
                legendgroup=str(arm),
                x=x,
                y=y,
                mode='lines' if len(x) < group.height else 'lines+markers',
                line={'color': colour, 'dash': dash},
                marker={'symbol': symbol, 'size': 5},
                meta=str(key),
            )
        )

    figure.update_layout(
        xaxis={'title': {'text': 'seconds since the run started'}},
        yaxis={'title': {'text': 'updates per second'}, 'rangemode': 'tozero'},
        height=420,
    )

    return finish(
        figure,
        rows,
        title='Throughput',
        kind='throughput',
        status=status,
        mode=mode,
        basis=NOT_RETRIEVAL,
        chance='n/a',
        n=f'{counted(steps.get_column("run").n_unique(), "run")}; {THINNED}',
    )


def resources(
    samples: pl.DataFrame | pl.LazyFrame,
    stages: pl.DataFrame | pl.LazyFrame | None = None,
    *,
    fixture: bool | None = None,
    status: object,
    mode: Mode = 'light',
) -> go.Figure:
    """CPU and GPU utilisation, memory and power over time, with each stage shaded and labelled with its outcome.

    Note:
        Samples carry no run, so the fixture mark is `fixture`, or else the one `status` records (a `Status`).

    Raises:
        FigureError: There is no sample, or neither `fixture` nor `status` says whether the data is synthetic.
    """
    rows = frame(samples).drop_nulls('t').sort('t')
    require(rows, ('t',), 'resources')
    recorded = getattr(status, 'fixture', None)
    if fixture is None and not isinstance(recorded, bool):
        raise FigureError('resources: say whether the data is synthetic: pass fixture= or the status strip of a bundle')

    synthetic = fixture if fixture is not None else bool(recorded)
    start = rows.item(0, 't')
    power = 'gpu_power_w' in rows.columns and rows.get_column('gpu_power_w').drop_nulls().len() > 0
    panels = 3 if power else 2
    titles = ['utilisation (0 to 1)', 'memory in use (GiB)'] + (['GPU power (W)'] if power else [])
    figure = make_subplots(rows=panels, cols=1, shared_xaxes=True, vertical_spacing=0.07, subplot_titles=titles)

    host = rows.unique('t', keep='first', maintain_order=True)
    seconds = host.get_column('t') - start
    x, y = thin(seconds, host.get_column('cpu'))
    figure.add_trace(go.Scatter(name='CPU', x=x, y=y, mode='lines'), row=1, col=1)
    x, y = thin(seconds, host.get_column('ram_used') / GIB)
    figure.add_trace(go.Scatter(name='RAM', x=x, y=y, mode='lines'), row=2, col=1)

    gpus = rows.drop_nulls('gpu_index') if 'gpu_index' in rows.columns else rows.clear()
    indexes = gpus.get_column('gpu_index').unique().sort().to_list() if 'gpu_index' in gpus.columns else []
    for index, gpu in enumerate(indexes):
        colour, _, dash = series_style(index + 1, mode)
        one = gpus.filter(pl.col('gpu_index') == gpu)
        elapsed = one.get_column('t') - start
        line = {'color': colour, 'dash': dash}
        panels_of = [('util', one.get_column('gpu_util'), 1), ('memory', one.get_column('gpu_mem_used') / GIB, 2)]
        if power:
            panels_of.append(('power', one.get_column('gpu_power_w'), 3))

        for name, values, panel in panels_of:
            x, y = thin(elapsed, values)
            figure.add_trace(go.Scatter(name=f'GPU {gpu} {name}', x=x, y=y, mode='lines', line=line), row=panel, col=1)

    if stages is not None:
        figure.update_layout(shapes=_stage_bands(frame(stages), start, mode))

    figure.update_yaxes(range=[0, 1], row=1, col=1)
    figure.update_xaxes(title={'text': 'seconds since the first sample'}, row=panels, col=1)
    figure.update_layout(height=260 * panels + 160)
    marked = rows.with_columns(scratch=pl.lit(value=False), fixture=pl.lit(synthetic))

    return finish(
        figure,
        marked,
        title='Resources over time',
        kind='resources',
        status=status,
        mode=mode,
        basis=NOT_RETRIEVAL,
        chance='n/a',
        n=f'{counted(host.height, "sample")}; {THINNED}',
    )


def _stage_bands(stages: pl.DataFrame, start: float, mode: Mode) -> list[dict[str, object]]:
    """One shaded band per run of consecutive stages with the same name and outcome; empty hits are dropped."""
    colours = theme.palette(mode)
    closed = stages.filter(pl.col('stop').is_not_null()).sort('start')
    if closed.is_empty():
        return []

    interrupted = pl.col('interrupted').fill_null(value=False) if 'interrupted' in closed.columns else pl.lit(False)
    labelled = (
        closed.with_columns(
            pl.when(interrupted)
            .then(pl.lit('interrupted'))
            .otherwise(pl.col('outcome').fill_null('open') if 'outcome' in closed.columns else pl.lit('open'))
            .alias('result')
        )
        .filter(~((pl.col('result') == 'hit') & (pl.col('stop') <= pl.col('start'))))
        .with_columns(pl.format('{} ({})', pl.col('name'), pl.col('result')).alias('label'))
        .with_columns((pl.col('label') != pl.col('label').shift()).fill_null(value=True).cum_sum().alias('band'))
        .group_by('band', maintain_order=True)
        .agg(pl.col('label').first(), pl.col('result').first(), pl.col('start').min(), pl.col('stop').max())
    )

    fills = {'interrupted': colours.caution, 'hit': colours.rule_strong}

    return [
        {
            'name': f'stage {band["label"]}',
            'type': 'rect',
            'xref': 'x',
            'yref': 'paper',
            'x0': band['start'] - start,
            'x1': band['stop'] - start,
            'y0': 0,
            'y1': 1,
            'fillcolor': fills.get(band['result'], colours.evaluation),
            'opacity': 0.12,
            'line': {'width': 0},
            'label': {'text': band['label'], 'textangle': -90, 'textposition': 'top left', 'font': {'size': 9}},
        }
        for band in labelled.iter_rows(named=True)
    ]
