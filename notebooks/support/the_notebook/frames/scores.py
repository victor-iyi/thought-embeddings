"""Held-out scores, their floors and per-query values from a bundle's reports, and the CLI's brain-free floor ladder."""

import functools
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import polars as pl

from ._bundle import (
    FrameError,
    Json,
    RunInfo,
    Source,
    field,
    integer,
    number,
    obj,
    optional_number,
    read_json,
    runs,
    seq,
    text,
)

REPORT: Final[str] = 'report.json'
"""The held-out report of a run: gallery label -> scorecard."""

PROBES_KEY: Final[str] = 'probes'
"""The report key that holds the probe results, when the exporter wrote them."""

REPORTS_KEPT: Final[int] = 4
"""Bundles whose parsed reports are kept at once."""

CONTEXT: Final[pl.Schema] = pl.Schema(
    {
        'run': pl.String,
        'run_id': pl.String,
        'run_name': pl.String,
        'experiment': pl.String,
        'dataset': pl.String,
        'plan': pl.String,
        'arm': pl.String,
        'seed': pl.Int64,
        'held_out': pl.String,
        'scratch': pl.Boolean,
        'fixture': pl.Boolean,
    }
)
"""The columns every per-run row carries."""

BASIS: Final[pl.Schema] = pl.Schema(
    {
        'gallery': pl.String,
        'gallery_spec': pl.String,
        'gallery_key': pl.String,
        'basis_dataset': pl.String,
        'positives': pl.String,
        'denominator': pl.Int64,
        'queries_total': pl.Int64,
        'queries_scored': pl.Int64,
        'excluded_no_positive': pl.Int64,
        'unlabelled': pl.Int64,
        'candidates_mean': pl.Float64,
        'fit': pl.String,
        'model_fit': pl.String,
        'trained_on': pl.List(pl.String),
    }
)
"""A metric's basis, flattened: what was ranked against what, and how many queries counted."""

SCORES_SCHEMA: Final[pl.Schema] = pl.Schema(
    {
        **CONTEXT,
        **BASIS,
        'metric': pl.String,
        'k': pl.Int64,
        'value': pl.Float64,
        'ci_low': pl.Float64,
        'ci_high': pl.Float64,
        'ci_level': pl.Float64,
        'chance': pl.Float64,
        'p': pl.Float64,
        'floors_total': pl.Int64,
        'floors_cleared': pl.Int64,
    }
)
"""One row per run x gallery x metric of the held-out report."""

FLOORS_SCHEMA: Final[pl.Schema] = pl.Schema(
    {
        **CONTEXT,
        'gallery': pl.String,
        'gallery_key': pl.String,
        'basis_dataset': pl.String,
        'denominator': pl.Int64,
        'metric': pl.String,
        'k': pl.Int64,
        'score': pl.Float64,
        'chance': pl.Float64,
        'floor': pl.String,
        'floor_kind': pl.String,
        'floor_spec': pl.String,
        'floor_value': pl.Float64,
        'difference_low': pl.Float64,
        'difference_high': pl.Float64,
        'difference_level': pl.Float64,
        'cleared': pl.Boolean,
        'floor_fit': pl.String,
    }
)
"""One row per run x gallery x metric x floor: the floor on the score's own basis and whether it was cleared."""

PER_QUERY_SCHEMA: Final[pl.Schema] = pl.Schema(
    {
        **CONTEXT,
        'gallery': pl.String,
        'row': pl.Int64,
        'rank_percentile': pl.Float64,
        'reciprocal': pl.Float64,
        'hit_1': pl.Float64,
        'hit_5': pl.Float64,
        'hit_10': pl.Float64,
    }
)
"""One row per scored query of a held-out card."""

PROBES_SCHEMA: Final[pl.Schema] = pl.Schema(
    {**CONTEXT, 'target': pl.String, 'r2': pl.Float64, 'r2_control': pl.Float64, 'fitted': pl.Int64, 'scored': pl.Int64}
)
"""One row per run x probe of the held-out report."""

LADDER_SCHEMA: Final[pl.Schema] = pl.Schema(
    {
        'fold': pl.Int64,
        'held_out': pl.String,
        **BASIS,
        'floor': pl.String,
        'floor_kind': pl.String,
        'floor_spec': pl.String,
        'metric': pl.String,
        'k': pl.Int64,
        'value': pl.Float64,
        'chance': pl.Float64,
        'cache': pl.String,
    }
)
"""One row per fold x brain-free floor x metric of `the verdict floors --json`."""


def metric_name(name: Json, where: str) -> tuple[str, int | None]:
    """A metric's name as the CSV export writes it (`top_1`, `mrr`, `rank_percentile`) and its k."""
    record = obj(name, where)
    kind = text(record, 'metric', where)
    if kind == 'top':
        k = integer(record, 'k', where)

        return f'top_{k}', k

    return kind, None


def floor_label(spec: Json, where: str) -> tuple[str, str]:
    """A floor's short name (`length +-1`, `signature total`, `features gaze`) and its kind."""
    record = obj(spec, where)
    kind = text(record, 'floor', where)
    match kind:
        case 'length':
            return f'length +-{integer(record, "tol", where)}', kind
        case 'signature':
            return f'signature {text(record, "kind", where)}', kind
        case 'features':
            return f'features {text(record, "name", where)}', kind
        case 'features_to_text':
            return f'features->text {text(record, "name", where)}', kind
        case _:
            return f'{kind} {json.dumps(record, sort_keys=True)}', kind


def gallery_label(spec: Json, where: str) -> str:
    """A gallery's label as a report keys it (`text_length_band:1`)."""
    record = obj(spec, where)
    kind = text(record, 'kind', where)
    tol = record.get('tol')

    return kind if tol is None else f'{kind}:{tol}'


def basis_columns(basis: Json, label: str, where: str) -> dict[str, object]:
    """The flattened basis of one metric; a missing basis or count is an error, never a null."""
    record = obj(basis, f'{where} basis')
    place = f'{where} basis'
    queries = obj(field(record, 'queries', place), f'{place} queries')
    model = obj(field(record, 'model', place), f'{place} model')
    trained_on = model.get('trained_on')
    candidates = record.get('candidates')

    return {
        'gallery': label,
        'gallery_spec': json.dumps(field(record, 'gallery', place), sort_keys=True),
        'gallery_key': text(record, 'gallery_key', place),
        'basis_dataset': text(record, 'dataset', place),
        'positives': text(record, 'positives', place),
        'denominator': integer(record, 'denominator', place),
        'queries_total': integer(queries, 'total', f'{place} queries'),
        'queries_scored': integer(queries, 'scored', f'{place} queries'),
        'excluded_no_positive': integer(queries, 'excluded_no_positive', f'{place} queries'),
        'unlabelled': integer(queries, 'unlabelled', f'{place} queries'),
        'candidates_mean': optional_number(candidates, 'mean') if isinstance(candidates, dict) else None,
        'fit': text(obj(field(record, 'fit', place), f'{place} fit'), 'kind', f'{place} fit'),
        'model_fit': text(model, 'kind', f'{place} model'),
        'trained_on': [str(subject) for subject in trained_on] if isinstance(trained_on, list) else [],
    }


def metric_rows(info: RunInfo, label: str, card: Mapping[str, Json], where: str) -> Iterator[tuple[dict, list[dict]]]:
    """Each metric of one card as a score row, with its floor rows."""
    context = info.context()
    for index, entry in enumerate(seq(field(card, 'metrics', where), where)):
        place = f'{where} metrics[{index}]'
        metric = obj(entry, place)
        name, k = metric_name(field(metric, 'name', place), place)
        ci = obj(field(metric, 'ci', place), f'{place} ci')
        basis = basis_columns(field(metric, 'basis', place), label, place)
        value = optional_number(metric, 'value')
        chance = number(metric, 'chance', place)
        floors = [obj(outcome, f'{place} floors') for outcome in seq(metric.get('floors', []), f'{place} floors')]

        score = {
            **context,
            **basis,
            'metric': name,
            'k': k,
            'value': value,
            'ci_low': number(ci, 'low', f'{place} ci'),
            'ci_high': number(ci, 'high', f'{place} ci'),
            'ci_level': number(ci, 'level', f'{place} ci'),
            'chance': chance,
            'p': optional_number(metric, 'p'),
            'floors_total': len(floors),
            'floors_cleared': sum(1 for outcome in floors if outcome.get('cleared') is True),
        }

        floor_rows = []
        for outcome in floors:
            floor, kind = floor_label(field(outcome, 'floor', place), place)
            difference = obj(field(outcome, 'difference', place), f'{place} {floor} difference')
            floor_fit = outcome.get('fit')
            floor_rows.append(
                {
                    **context,
                    'gallery': label,
                    'gallery_key': basis['gallery_key'],
                    'basis_dataset': basis['basis_dataset'],
                    'denominator': basis['denominator'],
                    'metric': name,
                    'k': k,
                    'score': value,
                    'chance': chance,
                    'floor': floor,
                    'floor_kind': kind,
                    'floor_spec': json.dumps(outcome['floor'], sort_keys=True),
                    'floor_value': optional_number(outcome, 'value'),
                    'difference_low': number(difference, 'low', place),
                    'difference_high': number(difference, 'high', place),
                    'difference_level': number(difference, 'level', place),
                    'cleared': field(outcome, 'cleared', place) is True,
                    'floor_fit': str(floor_fit.get('kind')) if isinstance(floor_fit, dict) else None,
                }
            )

        yield score, floor_rows


@dataclass(frozen=True, slots=True)
class _Reports:
    """Every row the held-out reports of one bundle give, from one parse of each report."""

    scores: pl.DataFrame
    floors: pl.DataFrame
    per_query: pl.DataFrame
    probes: pl.DataFrame


def _stamp(path: Path) -> tuple[int, int] | None:
    """A report's modification time and size, or None when the run has no report."""
    try:
        status = path.stat()
    except FileNotFoundError:
        return None

    return status.st_mtime_ns, status.st_size


def _reports(source: Source) -> _Reports:
    """The bundle's report rows, parsed once and reused until a report or the manifest changes."""
    infos = tuple(runs(source))

    return _parse(infos, tuple(_stamp(info.folder / REPORT) for info in infos))


def _queries(info: RunInfo, label: str, card: Mapping[str, Json]) -> pl.DataFrame:
    """The per-query values of one card."""
    where = f'{info.folder / REPORT} {label} per_query'
    queries = obj(field(card, 'per_query', where), where)
    rows = [int(row) for row in seq(field(queries, 'rows', where), where) if isinstance(row, int)]
    ks = [int(k) for k in seq(field(queries, 'ks', where), where) if isinstance(k, int)]
    hits = dict(zip(ks, seq(field(queries, 'hit_at', where), where), strict=True))
    columns: dict[str, object] = {
        'gallery': [label] * len(rows),
        'row': rows,
        'rank_percentile': seq(field(queries, 'rank_percentile', where), where),
        'reciprocal': seq(field(queries, 'reciprocal', where), where),
    }
    for k in (1, 5, 10):
        columns[f'hit_{k}'] = seq(hits[k], where) if k in hits else [None] * len(rows)

    context = {name: [value] * len(rows) for name, value in info.context().items()}

    return pl.DataFrame({**context, **columns}, schema=PER_QUERY_SCHEMA)


def _probe_rows(info: RunInfo, report: Mapping[str, Json], path: Path) -> Iterator[dict[str, object]]:
    """The probe results the exporter kept beside one report."""
    for index, entry in enumerate(seq(report.get(PROBES_KEY, []), f'{path} probes')):
        where = f'{path} probes[{index}]'
        probe = obj(entry, where)
        yield {
            **info.context(),
            'target': text(probe, 'target', where),
            'r2': optional_number(probe, 'r2'),
            'r2_control': optional_number(probe, 'r2_control'),
            'fitted': integer(probe, 'fitted', where),
            'scored': integer(probe, 'scored', where),
        }


# A few bundles at most: an analysis notebook reads one or two, and each entry holds every per-query value.
@functools.lru_cache(maxsize=REPORTS_KEPT)
def _parse(infos: tuple[RunInfo, ...], stamps: tuple[tuple[int, int] | None, ...]) -> _Reports:
    """Parses every report of these runs once; `stamps` keys the cache on each report's time and size."""
    scores: list[dict] = []
    floors: list[dict] = []
    queries: list[pl.DataFrame] = []
    probes: list[dict] = []
    for info, stamp in zip(infos, stamps, strict=True):
        if stamp is None:
            continue

        path = info.folder / REPORT
        report = obj(read_json(path), str(path))
        for label, entry in report.items():
            # The exporter may keep the report's probes beside the cards; they are not a scorecard.
            if label == PROBES_KEY:
                continue

            card = obj(entry, f'{path} {label}')
            for score, floor_rows in metric_rows(info, label, card, f'{path} {label}'):
                scores.append(score)
                floors.extend(floor_rows)

            queries.append(_queries(info, label, card))

        probes.extend(_probe_rows(info, report, path))

    return _Reports(
        scores=pl.DataFrame(scores, schema=SCORES_SCHEMA),
        floors=pl.DataFrame(floors, schema=FLOORS_SCHEMA),
        per_query=pl.concat(queries) if queries else pl.DataFrame(schema=PER_QUERY_SCHEMA),
        probes=pl.DataFrame(probes, schema=PROBES_SCHEMA),
    )


def scores(source: Source) -> pl.LazyFrame:
    """One row per run x gallery x metric of the held-out reports, with value, CI, chance, p, basis and floor counts.

    Raises:
        FrameError: A metric has no basis, chance or interval.
    """
    return _reports(source).scores.lazy()


def floors(source: Source) -> pl.LazyFrame:
    """One row per floor outcome of the held-out reports: the floor, its value, the paired difference, cleared."""
    return _reports(source).floors.lazy()


def per_query(source: Source) -> pl.LazyFrame:
    """One row per scored query of every held-out card: rank percentile, reciprocal rank and hits at 1, 5, 10."""
    return _reports(source).per_query.lazy()


def probes(source: Source) -> pl.LazyFrame:
    """The probe results the exporter kept beside each report (an empty frame when it kept none)."""
    return _reports(source).probes.lazy()


def not_held_out(rows: pl.DataFrame) -> pl.DataFrame:
    """The score rows that do not show they are held out: training set undeclared, or holding a held-out subject.

    Note:
        A fold that holds out several subjects names them joined by `+`; any of them in `trained_on` is a leak.
    """
    overlap = pl.col('trained_on').list.set_intersection(pl.col('held_out').str.split('+')).list.len() > 0

    return rows.filter((pl.col('model_fit') != 'declared') | pl.col('held_out').is_null() | overlap)


def floor_ladder(path: str | Path) -> pl.LazyFrame:
    """The brain-free floors per fold from the JSON `the verdict floors --json` writes, each with chance on its basis.

    Raises:
        FrameError: A floor's scorecard has no basis or chance.
    """
    path = Path(path)
    record = obj(read_json(path), str(path))
    label = gallery_label(field(record, 'gallery', str(path)), str(path))
    rows = []
    for fold_index, entry in enumerate(seq(field(record, 'folds', str(path)), str(path))):
        place = f'{path} folds[{fold_index}]'
        fold = obj(entry, place)
        for floor_index, floor_entry in enumerate(seq(field(fold, 'floors', place), place)):
            where = f'{place} floors[{floor_index}]'
            outcome = obj(floor_entry, where)
            floor, kind = floor_label(field(outcome, 'floor', where), where)
            card = obj(field(outcome, 'scorecard', where), f'{where} scorecard')
            for metric_index, metric_entry in enumerate(seq(field(card, 'metrics', where), where)):
                spot = f'{where} metrics[{metric_index}]'
                metric = obj(metric_entry, spot)
                name, k = metric_name(field(metric, 'name', spot), spot)
                rows.append(
                    {
                        'fold': integer(fold, 'fold', place),
                        'held_out': text(fold, 'held_out', place),
                        **basis_columns(field(metric, 'basis', spot), label, spot),
                        'floor': floor,
                        'floor_kind': kind,
                        'floor_spec': json.dumps(outcome['floor'], sort_keys=True),
                        'metric': name,
                        'k': k,
                        'value': optional_number(metric, 'value'),
                        'chance': number(metric, 'chance', spot),
                        'cache': str(outcome.get('cache', '')),
                    }
                )

    if not rows:
        raise FrameError(f'{path} holds no floor')

    return pl.LazyFrame(rows, schema=LADDER_SCHEMA)
