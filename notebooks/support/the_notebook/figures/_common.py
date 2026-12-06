"""What every figure does: refuse rows without a basis, mark scratch and fixtures, write the footer and provenance."""

from collections.abc import Sequence
from typing import Final

import plotly.graph_objects as go
import polars as pl

from .. import theme
from ..frames import not_held_out
from ..session import counted
from ..theme import Mode

BASIS_COLUMNS: Final[tuple[str, ...]] = (
    'chance',
    'gallery',
    'gallery_key',
    'basis_dataset',
    'positives',
    'denominator',
)
"""The columns a score row must fill for a figure to draw it."""

MARKS: Final[tuple[str, ...]] = ('scratch', 'fixture')
"""The run marks every row a figure draws must carry, never null."""

FLOOR_SYMBOLS: Final[tuple[str, ...]] = (
    'line-ns',
    'triangle-right-open',
    'triangle-left-open',
    'diamond-tall-open',
    'hourglass',
    'bowtie',
    'y-up',
    'y-down',
)
"""Marker per floor, in order of first appearance: floors differ by glyph as well as by name."""

# Half of the last digit the footer prints: closer values print the same, so they are one value, not a range.
SAME: Final[float] = 5e-5
"""Values closer than this are shown as one."""

ILLUSTRATION: Final[str] = (
    'Descriptive illustration, not evidence. Transfer to a held-out reader is measured by Verdict (cross-reader and '
    'text galleries, LOSO); subject invariance needs a subject probe, which the package does not expose yet.'
)
"""The line under every geometry figure."""


class FigureError(ValueError):
    """A figure refused its rows: no basis or chance, mixed bases, or nothing to draw."""


def frame(rows: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame:
    """The rows, collected."""
    return rows.collect() if isinstance(rows, pl.LazyFrame) else rows


def require(rows: pl.DataFrame, columns: Sequence[str], what: str) -> None:
    """Refuses rows that lack a column or hold a null, NaN, empty text, chance outside 0 to 1 or a zero denominator."""
    if rows.is_empty():
        raise FigureError(f'{what}: no rows to draw')

    absent = [column for column in columns if column not in rows.columns]
    if absent:
        raise FigureError(f'{what}: the rows have no {", ".join(absent)} column')

    bad = [column for column in columns if _unusable(rows.get_column(column)).any()]
    if bad:
        raise FigureError(
            f'{what}: rows with an empty or non-finite {", ".join(bad)}; a score is not drawn without its basis and '
            'chance'
        )

    if 'chance' in columns and not rows.get_column('chance').is_between(0.0, 1.0).all():
        raise FigureError(f'{what}: a chance level outside 0 to 1')

    if 'denominator' in columns and not (rows.get_column('denominator') >= 1).all():
        raise FigureError(f'{what}: a denominator below one, so nothing was scored')


def _unusable(values: pl.Series) -> pl.Series:
    """Per row: a null, a non-finite number or an empty string."""
    missing = values.is_null()
    if values.dtype.is_float():
        missing = missing | ~values.is_finite().fill_null(value=False)
    elif values.dtype == pl.String:
        missing = missing | (values.str.strip_chars().str.len_chars() == 0).fill_null(value=False)

    return missing


def require_marks(rows: pl.DataFrame, what: str) -> None:
    """Refuses rows without their scratch and fixture marks: a reshaped frame must keep them to be drawn."""
    require(rows, MARKS, what)


def held_out_only(rows: pl.DataFrame, what: str) -> None:
    """Refuses rows whose training set is undeclared or holds the held-out subject: they are not held out."""
    require(rows, ('run', 'model_fit', 'held_out'), what)
    if 'trained_on' not in rows.columns:
        raise FigureError(f'{what}: the rows have no trained_on column, so nothing shows they are held out')

    bad = not_held_out(rows)
    if bad.is_empty():
        return

    if bad.item(0, 'model_fit') != 'declared':
        raise FigureError(
            f'{what}: {bad.height} rows have model fit {bad.item(0, "model_fit")!r}; a held-out number needs a '
            'declared training set'
        )

    raise FigureError(f'{what}: the model of run {bad.item(0, "run")} was trained on its held-out subject')


def one_basis(rows: pl.DataFrame, what: str) -> None:
    """Refuses rows that mix galleries, positives, datasets or fits: they cannot share an axis."""
    for column in ('gallery', 'positives', 'basis_dataset', 'fit', 'model_fit'):
        if column in rows.columns and rows.get_column(column).n_unique() > 1:
            values = ', '.join(sorted(str(value) for value in rows.get_column(column).unique().to_list()))
            raise FigureError(f'{what}: mixed bases ({column}: {values}); draw one basis per figure')


def span(values: pl.Series) -> str:
    """A number, or the range of several, at four decimals."""
    low, high = values.min(), values.max()
    if not isinstance(low, int | float) or not isinstance(high, int | float):
        return 'n/a'

    return f'{low:.4f}' if abs(high - low) < SAME else f'{low:.4f} to {high:.4f}'


def joined(rows: pl.DataFrame, column: str) -> str:
    """The distinct values of a column, joined."""
    if column not in rows.columns:
        return 'n/a'

    return ', '.join(sorted(str(value) for value in rows.get_column(column).unique().to_list() if value is not None))


def count_phrase(rows: pl.DataFrame) -> str:
    """The queries per run (the denominator, or its range), then the folds, seeds and runs; never a sum over runs."""
    parts = []
    if 'denominator' in rows.columns:
        per_run = span(rows.get_column('denominator').cast(pl.Float64)).replace('.0000', '')
        parts.append(f'{per_run} queries per run')
    for column, noun in (('held_out', 'fold'), ('seed', 'seed'), ('run', 'run')):
        if column in rows.columns:
            parts.append(counted(rows.get_column(column).n_unique(), noun))

    return ', '.join(parts) if parts else counted(rows.height, 'row')


def basis_phrase(rows: pl.DataFrame) -> str:
    """The basis in words: positives, denominator, fit and model fit."""
    parts = [f'positives {joined(rows, "positives")}']
    if 'denominator' in rows.columns:
        parts.append(f'denominator {span(rows.get_column("denominator").cast(pl.Float64))}'.replace('.0000', ''))
    if 'fit' in rows.columns:
        parts.append(f'fit {joined(rows, "fit")}')
    if 'model_fit' in rows.columns:
        parts.append(f'model {joined(rows, "model_fit")}')

    return ', '.join(parts)


def marks(figure: go.Figure, rows: pl.DataFrame, mode: Mode) -> str:
    """Stamps scratch and fixture runs on the figure; returns the title prefix that names them."""
    require_marks(rows, 'marks')
    colours = theme.palette(mode)
    labels = []
    if rows.get_column('fixture').any():
        labels.append('FIXTURE')
        figure.add_annotation(
            name='fixture',
            text='FIXTURE: synthetic stand-in data, not a result',
            xref='paper',
            yref='paper',
            x=1.0,
            y=1.0,
            xanchor='right',
            yanchor='bottom',
            showarrow=False,
            font={'color': colours.caution, 'size': 12},
            bordercolor=colours.caution,
            borderwidth=1,
        )
    if rows.get_column('scratch').any():
        labels.append('SCRATCH')
        figure.add_annotation(
            name='scratch',
            text='SCRATCH: outside the catalogue; one run is not identifiable',
            xref='paper',
            yref='paper',
            x=1.0,
            y=1.07,
            xanchor='right',
            yanchor='bottom',
            showarrow=False,
            font={'color': colours.caution, 'size': 12},
        )

    return ' '.join(f'[{label}]' for label in labels)


def provenance(figure: go.Figure, rows: pl.DataFrame, kind: str) -> None:
    """Records where the figure's numbers came from in `layout.meta`: runs, plan, dataset, gallery keys."""
    meta: dict[str, object] = {'kind': kind}
    for column, key in (('run', 'runs'), ('plan', 'plans'), ('dataset', 'datasets'), ('gallery_key', 'gallery_keys')):
        if column in rows.columns:
            meta[key] = sorted(str(value) for value in rows.get_column(column).unique().to_list() if value is not None)

    figure.update_layout(meta={'the': meta})


def finish(  # noqa: PLR0913 - the options are keyword-only
    figure: go.Figure,
    rows: pl.DataFrame,
    *,
    title: str,
    kind: str,
    status: object,
    mode: Mode,
    basis: str | None = None,
    chance: str | None = None,
    n: str | None = None,
) -> go.Figure:
    """Applies the theme, the run marks (required), the title, footer and provenance."""
    figure.update_layout(template=theme.template(mode))
    prefix = marks(figure, rows, mode)
    figure.update_layout(title={'text': f'{prefix} {title}'.strip()})
    theme.footer(
        figure,
        dataset=joined(rows, 'basis_dataset') if 'basis_dataset' in rows.columns else joined(rows, 'dataset'),
        gallery=joined(rows, 'gallery'),
        basis=basis if basis is not None else basis_phrase(rows),
        chance=chance if chance is not None else span(rows.get_column('chance')) if 'chance' in rows.columns else 'n/a',
        n=n if n is not None else count_phrase(rows),
        status=status,
        mode=mode,
    )
    provenance(figure, rows, kind)

    return figure


def series_style(index: int, mode: Mode) -> tuple[str, str, str]:
    """The colour, marker and dash of the `index`-th series."""
    colours = theme.palette(mode)

    return (
        colours.series[index % len(colours.series)],
        theme.SYMBOLS[index % len(theme.SYMBOLS)],
        theme.DASHES[index % len(theme.DASHES)],
    )
