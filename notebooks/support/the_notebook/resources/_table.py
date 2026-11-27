"""Reading the resources ledger: stage marks joined with the sampler's samples into a cost table."""

import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import polars as pl

from ._ledger import LABELS, SAMPLES, STAGES, Loaded, Source


def _folders(sources: Source | Iterable[Source]) -> list[Path]:
    """Every session folder the sources name: a session folder itself, or each one inside a bundle (path or loaded)."""
    items: list[Source] = [sources] if isinstance(sources, str | Path | Loaded) else list(sources)
    folders: list[Path] = []

    for item in (Path(each) if isinstance(each, str | Path) else Path(each.path) for each in items):
        if (item / STAGES).is_file():
            folders.append(item)
        elif (item / 'resources').is_dir():
            folders.extend(sorted(path.parent for path in (item / 'resources').glob(f'*/{STAGES}')))

    return folders


def _lines(path: Path) -> Iterator[dict[str, object]]:
    """The JSON objects of a JSON-lines file; a torn last line (a killed writer) is skipped."""
    if not path.is_file():
        return

    with path.open(encoding='utf-8') as file:
        for line in file:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _number(value: object) -> float:
    """A JSON number as a float; NaN for null or anything else."""
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else np.nan


SAMPLE_COLUMNS: Final[tuple[str, ...]] = ('t', 'cpu', 'ram_used', 'gpu_util', 'gpu_busy', 'gpu_power', 'gpu_mem')
"""One session's samples as columns: GPUs flattened to mean and summed utilisation, summed power and memory."""


def _samples(path: Path) -> dict[str, npt.NDArray[np.float64]]:
    """One session's samples as float columns sorted by time; NaN is a field the host could not read."""
    columns: dict[str, list[float]] = {name: [] for name in SAMPLE_COLUMNS}

    for sample in _lines(path):
        t = _number(sample.get('t'))
        if np.isnan(t):
            continue

        listed = sample.get('gpu')
        gpus = [gpu for gpu in listed if isinstance(gpu, Mapping)] if isinstance(listed, list) else []
        utils = [value for gpu in gpus if not np.isnan(value := _number(gpu.get('util')))]
        powers = [value for gpu in gpus if not np.isnan(value := _number(gpu.get('power_w')))]
        memory = [value for gpu in gpus if not np.isnan(value := _number(gpu.get('mem_used')))]
        columns['t'].append(t)
        columns['cpu'].append(_number(sample.get('cpu')))
        columns['ram_used'].append(_number(sample.get('ram_used')))
        columns['gpu_util'].append(sum(utils) / len(utils) if utils else np.nan)
        columns['gpu_busy'].append(sum(utils) if utils else np.nan)
        columns['gpu_power'].append(sum(powers) if powers else np.nan)
        columns['gpu_mem'].append(sum(memory) if memory else np.nan)

    arrays = {name: np.asarray(values, dtype=np.float64) for name, values in columns.items()}
    order = np.argsort(arrays['t'], kind='stable')

    return {name: values[order] for name, values in arrays.items()}


STAGE_SCHEMA: Final[dict[str, type[pl.DataType]]] = {
    'session': pl.String,
    'stage': pl.String,
    'name': pl.String,
    **dict.fromkeys(LABELS, pl.String),
    'outcome': pl.String,
    'interrupted': pl.Boolean,
    'start': pl.Float64,
    'stop': pl.Float64,
}
"""The columns of the paired stage marks."""

# The sampler reads the machine's RAM in use, not a process's: two stages open at once read the same RAM, so the
# column is named for the machine.
MEASURES: Final[tuple[str, ...]] = (
    'cpu_mean',
    'machine_ram_peak',
    'gpu_s',
    'gpu_util_mean',
    'gpu_util_peak',
    'gpu_mem_peak',
    'energy_wh',
)
"""What the samples taken while a stage was open say of it; null where nothing was read."""


def _marks(folder: Path, last: float | None) -> list[dict[str, object]]:
    """One session's stages, start and stop paired; repeated hits of one stage name and labels count once."""
    session_id = folder.name
    starts: dict[str, Mapping[str, object]] = {}
    stops: dict[str, Mapping[str, object]] = {}

    for mark in _lines(folder / STAGES):
        target = starts if mark.get('event') == 'start' else stops
        target[str(mark.get('stage'))] = mark

    rows: list[dict[str, object]] = []
    hits: set[str] = set()
    for stage_id, start in starts.items():
        stop = stops.get(stage_id)
        begun = _number(start.get('t'))
        begun = 0.0 if np.isnan(begun) else begun
        # A stage that never closed (a killed kernel) ends at its session's last sample, and says so.
        ended = _number(stop.get('t')) if stop is not None else max(last or begun, begun)
        labels = start.get('labels')
        labels = labels if isinstance(labels, Mapping) else {}
        outcome = stop.get('outcome') if stop is not None else None
        # Every run of the plan cell marks each finished run again as a hit: one such mark per session is the fact.
        if outcome == 'hit':
            same = json.dumps([start.get('name'), labels], sort_keys=True, default=str)
            if same in hits:
                continue

            hits.add(same)

        rows.append(
            {
                'session': session_id,
                'stage': stage_id,
                'name': str(start.get('name')),
                **{label: str(labels[label]) if label in labels else None for label in LABELS},
                'outcome': outcome if isinstance(outcome, str) else None,
                'interrupted': stop is None,
                'start': begun,
                'stop': ended,
            }
        )

    return rows


def _range_sums(
    values: npt.NDArray[np.float64], low: npt.NDArray[np.intp], high: npt.NDArray[np.intp]
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """The sum and the count of the readable values of each range `[low, high)`, from prefix sums."""
    readable = ~np.isnan(values)
    sums = np.concatenate(([0.0], np.cumsum(np.where(readable, values, 0.0))))
    counts = np.concatenate(([0], np.cumsum(readable)))

    return sums[high] - sums[low], counts[high] - counts[low]


def _range_peaks(
    values: npt.NDArray[np.float64], low: npt.NDArray[np.intp], high: npt.NDArray[np.intp]
) -> npt.NDArray[np.float64]:
    """The largest readable value of each range `[low, high)`; NaN for an empty or unreadable range."""
    if not len(low):
        return np.empty(0)

    # A NaN past the end lets `high` reach the length; `reduceat` reduces each pair (low, high) on its own.
    padded = np.append(values, np.nan)
    bounds = np.empty(2 * len(low), dtype=np.intp)
    bounds[0::2], bounds[1::2] = low, high
    peaks = np.fmax.reduceat(padded, bounds)[0::2]

    return np.where(high > low, peaks, np.nan)


def _measure(rows: list[dict[str, object]], samples: Mapping[str, npt.NDArray[np.float64]]) -> None:
    """Adds to each stage what the samples inside it say, in memory linear in samples plus stages."""
    t = samples['t']
    starts = np.asarray([row['start'] for row in rows], dtype=np.float64)
    stops = np.asarray([row['stop'] for row in rows], dtype=np.float64)
    low = np.searchsorted(t, starts, side='left')
    high = np.searchsorted(t, stops, side='right')
    # Pairs of neighbouring samples inside a stage: sample i pairs with i - 1, so the first sample of a stage pairs
    # with none. Left Riemann sums for busy GPU seconds; the trapezoid for energy, as power is sampled.
    dt = np.diff(t, prepend=np.nan)
    busy = np.concatenate(([np.nan], samples['gpu_busy'][:-1])) * dt
    joules = (samples['gpu_power'] + np.concatenate(([np.nan], samples['gpu_power'][:-1]))) / 2 * dt
    paired = np.minimum(low + 1, high)

    cpu, cpu_n = _range_sums(samples['cpu'], low, high)
    util, util_n = _range_sums(samples['gpu_util'], low, high)
    gpu_s, gpu_n = _range_sums(busy, paired, high)
    energy, energy_n = _range_sums(joules, paired, high)
    measured = {
        'cpu_mean': np.where(cpu_n > 0, cpu / np.maximum(cpu_n, 1), np.nan),
        'machine_ram_peak': _range_peaks(samples['ram_used'], low, high),
        'gpu_s': np.where(gpu_n > 0, gpu_s, np.nan),
        'gpu_util_mean': np.where(util_n > 0, util / np.maximum(util_n, 1), np.nan),
        'gpu_util_peak': _range_peaks(samples['gpu_util'], low, high),
        'gpu_mem_peak': _range_peaks(samples['gpu_mem'], low, high),
        'energy_wh': np.where(energy_n > 0, energy / 3600, np.nan),
    }

    for index, row in enumerate(rows):
        row['samples'] = int(high[index] - low[index])
        row |= {name: None if np.isnan(value := float(values[index])) else value for name, values in measured.items()}


def stages(sources: Source | Iterable[Source], *, rate: float | None = None) -> pl.DataFrame:
    """One row per stage per session: its marks joined with the samples taken while it was open.

    Note:
        `billable_s` is zero for a hit, so a hit is never counted as cost; `units` is `billable_s` in hours times the
        rate the user typed, and null without one.
    """
    rows: list[dict[str, object]] = []

    for folder in _folders(sources):
        samples = _samples(folder / SAMPLES)
        found = _marks(folder, float(samples['t'][-1]) if len(samples['t']) else None)
        if found:
            _measure(found, samples)
            rows.extend(found)

    schema = {**STAGE_SCHEMA, 'samples': pl.Int64, **dict.fromkeys(MEASURES, pl.Float64)}
    table = pl.DataFrame(rows, schema=schema).with_columns(wall_s=pl.col('stop') - pl.col('start'))
    table = table.with_columns(
        billable_s=pl.when(pl.col('outcome') == 'hit').then(0.0).otherwise(pl.col('wall_s')),
    )

    return table.with_columns(
        units=pl.col('billable_s') / 3600 * rate if rate is not None else pl.lit(None, dtype=pl.Float64),
        depth=_depths(table),
    ).sort('session', 'start')


def _sum_or_null(column: str) -> pl.Expr:
    """A column's sum, or null when no value was read (no GPU), so an absent reading never shows as zero."""
    return pl.when(pl.col(column).is_not_null().any()).then(pl.col(column).sum()).otherwise(None)


DEPTH_BLOCK: Final[int] = 1024
"""Stages compared against every other stage of their session at once, bounding the comparison's memory."""


def _depths(table: pl.DataFrame) -> pl.Series:
    """How many other stages of the same session enclose each stage, so nested rows are not summed twice."""
    depths = np.zeros(table.height, dtype=np.uint32)
    sessions = table['session'].to_numpy()
    starts, stops = table['start'].to_numpy(), table['stop'].to_numpy()

    for name in np.unique(sessions):
        rows = np.flatnonzero(sessions == name)
        start, stop = starts[rows], stops[rows]
        for first in range(0, len(rows), DEPTH_BLOCK):
            block = slice(first, first + DEPTH_BLOCK)
            inner_start, inner_stop = start[block, None], stop[block, None]
            encloses = (start <= inner_start) & (inner_stop <= stop) & ((start != inner_start) | (stop != inner_stop))
            depths[rows[block]] = encloses.sum(axis=1)

    return pl.Series('depth', depths, dtype=pl.UInt32)


def table(sources: Source | Iterable[Source], *, rate: float | None = None) -> pl.DataFrame:
    """The cost table: stages summed across every session ledger, one row per stage name, plan and run.

    Note:
        Outcomes of a key across sessions are listed together (`computed+hit`), and `interrupted` holds when any
        session's stage never closed. Peaks are maxima, utilisation means are weighted by samples.
    """
    rows = stages(sources, rate=rate)
    keys: Sequence[str] = ('name', *LABELS)

    return (
        rows.group_by(keys, maintain_order=True)
        .agg(
            sessions=pl.col('session').n_unique(),
            stages=pl.len(),
            outcome=pl.col('outcome').drop_nulls().unique(maintain_order=True).str.join('+'),
            interrupted=pl.col('interrupted').any(),
            depth=pl.col('depth').min(),
            wall_s=pl.col('wall_s').sum(),
            billable_s=pl.col('billable_s').sum(),
            gpu_s=_sum_or_null('gpu_s'),
            gpu_util_mean=pl.when(pl.col('gpu_util_mean').is_not_null().any()).then(
                (pl.col('gpu_util_mean') * pl.col('samples')).sum()
                / pl.col('samples').filter(pl.col('gpu_util_mean').is_not_null()).sum()
            ),
            gpu_util_peak=pl.col('gpu_util_peak').max(),
            gpu_mem_peak=pl.col('gpu_mem_peak').max(),
            energy_wh=_sum_or_null('energy_wh'),
            machine_ram_peak=pl.col('machine_ram_peak').max(),
            samples=pl.col('samples').sum(),
            units=pl.col('units').sum() if rate is not None else pl.lit(None, dtype=pl.Float64),
        )
        .with_columns(outcome=pl.when(pl.col('outcome') == '').then(None).otherwise(pl.col('outcome')))
    )
