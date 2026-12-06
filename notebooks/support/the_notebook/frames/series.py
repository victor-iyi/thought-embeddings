"""Time series of a bundle: the runs, their training scalars and validation scores, and the resources samples."""

from pathlib import Path
from typing import Final

import polars as pl

from ._bundle import FrameError, RunInfo, Source, obj, read_json, root, runs
from .scores import CONTEXT

EXPORT: Final[str] = 'export.csv'
"""The system's long-form CSV export of a run."""

CARD: Final[str] = 'card.json'
"""The run card a bundle keeps per run."""

EXPORT_TYPES: Final[pl.Schema] = pl.Schema(
    {
        'run': pl.String,
        'seq': pl.Int64,
        't': pl.Float64,
        'u': pl.Int64,
        'name': pl.String,
        'value': pl.Float64,
        'source': pl.String,
        'attempt': pl.Int64,
        'lost': pl.Boolean,
        'label': pl.String,
        'purpose': pl.String,
        'scorecard': pl.String,
        'chance': pl.Float64,
        'ci_low': pl.Float64,
        'ci_high': pl.Float64,
        'ci_level': pl.Float64,
        'p': pl.Float64,
        'gallery': pl.String,
        'gallery_key': pl.String,
        'denominator': pl.Int64,
        'floors': pl.String,
        'basis': pl.String,
    }
)
"""The columns of the CSV export, typed."""

RUNS_SCHEMA: Final[pl.Schema] = pl.Schema(
    {
        **CONTEXT,
        'state': pl.String,
        'has_report': pl.Boolean,
        'has_export': pl.Boolean,
        'device': pl.String,
        'numerics': pl.String,
        'attempts': pl.Int64,
        'lost_units': pl.Int64,
        'selected_unit': pl.Int64,
        'gaze': pl.Boolean,
    }
)
"""One row per run of the bundle; `gaze` is null where the bundle does not record whether the view has a gaze route."""

SCALARS_SCHEMA: Final[pl.Schema] = pl.Schema(
    {
        **CONTEXT,
        'seq': pl.Int64,
        't': pl.Float64,
        'u': pl.Int64,
        'name': pl.String,
        'value': pl.Float64,
        'attempt': pl.Int64,
        'lost': pl.Boolean,
    }
)
"""One row per training scalar (loss terms, gradient norm, learning rate, timings)."""

VALIDATION_SCHEMA: Final[pl.Schema] = pl.Schema(
    {
        **CONTEXT,
        'seq': pl.Int64,
        't': pl.Float64,
        'u': pl.Int64,
        'metric': pl.String,
        'value': pl.Float64,
        'gallery': pl.String,
        'gallery_spec': pl.String,
        'purpose': pl.String,
        'scorecard': pl.String,
        'chance': pl.Float64,
        'ci_low': pl.Float64,
        'ci_high': pl.Float64,
        'p': pl.Float64,
        'gallery_key': pl.String,
        'denominator': pl.Int64,
        'floors': pl.String,
        'basis': pl.String,
        'selected': pl.Boolean,
    }
)
"""One row per validation metric the run scored while training; the selected unit is flagged."""

GPU: Final[pl.Struct] = pl.Struct(
    {
        'index': pl.Int64,
        'name': pl.String,
        'util': pl.Float64,
        'mem_used': pl.Int64,
        'mem_total': pl.Int64,
        'power_w': pl.Float64,
        'temp_c': pl.Float64,
    }
)
"""One GPU of a resources sample."""

SAMPLES_TYPES: Final[pl.Schema] = pl.Schema(
    {
        't': pl.Float64,
        'cpu': pl.Float64,
        'ram_used': pl.Int64,
        'ram_total': pl.Int64,
        'disk_free': pl.Int64,
        'gpu': pl.List(GPU),
    }
)
"""A line of `samples.jsonl`."""


def _card(info: RunInfo) -> dict:
    """The run's card, or an empty record when the bundle kept none."""
    path = info.folder / CARD
    if not path.is_file():
        return {}

    return obj(read_json(path), str(path))


def runs_frame(source: Source) -> pl.LazyFrame:
    """One row per run: its fold, arm and seed, marks, files present, device and selected unit."""
    rows = []
    for info in runs(source):
        card = _card(info)
        device = card.get('device')
        build = card.get('build')
        lineage = card.get('lineage')
        selected = card.get('selected')
        attempts = lineage.get('attempts') if isinstance(lineage, dict) else None
        rows.append(
            {
                **info.context(),
                'state': info.state,
                'has_report': (info.folder / 'report.json').is_file(),
                'has_export': (info.folder / EXPORT).is_file(),
                'device': device.get('backend') if isinstance(device, dict) else None,
                'numerics': build.get('numerics') if isinstance(build, dict) else None,
                'attempts': len(attempts) if isinstance(attempts, list) else None,
                'lost_units': card.get('lost_units') if isinstance(card.get('lost_units'), int) else None,
                'selected_unit': selected.get('unit') if isinstance(selected, dict) else None,
                'gaze': info.gaze,
            }
        )

    return pl.LazyFrame(rows, schema=RUNS_SCHEMA)


def _exports(source: Source) -> list[tuple[RunInfo, pl.LazyFrame]]:
    """Each run's CSV export as a lazy scan with the run's context columns."""
    scans = []
    for info in runs(source):
        path = info.folder / EXPORT
        if not path.is_file():
            continue

        context = [pl.lit(value, dtype=CONTEXT[name]).alias(name) for name, value in info.context().items()]
        scan = pl.scan_csv(path, schema=EXPORT_TYPES).drop('run').with_columns(context)
        scans.append((info, scan))

    return scans


def scalars(source: Source) -> pl.LazyFrame:
    """Every training scalar of every run's export (loss terms, gradient norm, learning rate, timings)."""
    frames = [scan.filter(pl.col('scorecard').is_null()).select(list(SCALARS_SCHEMA)) for _, scan in _exports(source)]
    if not frames:
        return pl.LazyFrame(schema=SCALARS_SCHEMA)

    return pl.concat(frames)


def validation(source: Source) -> pl.LazyFrame:
    """Every validation score a run recorded while training, with its chance and basis; the selected unit flagged.

    Raises:
        FrameError: A score row of an export has no basis or no chance.
    """
    exports = _exports(source)
    scored = [scan.filter(pl.col('scorecard').is_not_null()) for _, scan in exports]
    # One pass over every export for the check, run together rather than one collect per run.
    counts = pl.collect_all(
        [rows.filter(pl.col('basis').is_null() | pl.col('chance').is_null()).select(pl.len()) for rows in scored]
    )
    for (info, _), missing in zip(exports, counts, strict=True):
        if missing.item() > 0:
            raise FrameError(f'{info.folder / EXPORT}: {missing.item()} score rows have no basis or no chance')

    frames = []
    for (info, _), rows in zip(exports, scored, strict=True):
        selected = _card(info).get('selected')
        unit = selected.get('unit') if isinstance(selected, dict) else None
        frames.append(
            rows.rename({'name': 'metric', 'gallery': 'gallery_spec', 'label': 'gallery'})
            .with_columns((pl.col('u') == unit).fill_null(value=False).alias('selected'))
            .select(list(VALIDATION_SCHEMA))
        )

    if not frames:
        return pl.LazyFrame(schema=VALIDATION_SCHEMA)

    return pl.concat(frames)


def _ledgers(source: Source, name: str) -> list[tuple[str, Path]]:
    """The session folders of the bundle's resources ledger that hold `name`."""
    folder = root(source) / 'resources'
    if not folder.is_dir():
        return []

    return [(session.name, session / name) for session in sorted(folder.iterdir()) if (session / name).is_file()]


def samples(source: Source) -> pl.LazyFrame:
    """The resources samples of every session, one row per sample and GPU (GPU columns null without a GPU)."""
    frames = [
        pl.scan_ndjson(path, schema=SAMPLES_TYPES)
        .explode('gpu', empty_as_null=True)
        .unnest('gpu', separator='_')
        .with_columns(pl.lit(session).alias('session'))
        for session, path in _ledgers(source, 'samples.jsonl')
    ]
    if not frames:
        empty = pl.LazyFrame(schema=SAMPLES_TYPES).explode('gpu').unnest('gpu', separator='_')

        return empty.with_columns(pl.lit(None, dtype=pl.String).alias('session'))

    return pl.concat(frames)
