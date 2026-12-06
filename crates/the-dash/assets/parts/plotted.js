// What a curve panel plots, apart from how it draws it: the scores it admits (validation only), the chance and floor
// lines read from the newest score, the columns uPlot reads, the axis ticks, the work done again later as stretches
// (with their extent, the point under the pointer and its words), and the table behind the panel.

import { sourceKey } from './chips.js';
import { fixed, isNumber, refuse, short } from './dom.js';
import { floorWords, strongestFloor, unusable } from './scorebar.js';

/** What the page calls a point whose work a later attempt did again, as the Log tab says it. */
export const LOST_WORDS = 'done again later';

/** An axis tick's words: small values in exponent form, others with at most four significant digits. */
export function tick(value) {
  if (!isNumber(value)) {
    return '';
  }

  if (value !== 0 && Math.abs(value) < 1e-2) {
    return value.toExponential(1);
  }

  return String(Number(value.toPrecision(4)));
}

/** A typed column as uPlot reads it: `null` where the value is unknown, which uPlot draws as a gap. */
export function nullable(values, length) {
  const out = new Array(length);

  for (let index = 0; index < length; index += 1) {
    out[index] = Number.isFinite(values[index]) ? values[index] : null;
  }

  return out;
}

/** The scores a panel may draw: validation scores whose metric can be drawn. Anything else is refused. */
export function admitted(scores, strict) {
  const kept = [];

  for (const score of scores ?? []) {
    if (score?.role !== 'validation') {
      refuse('curve: a score that is not a validation score never appears on a curve', strict);
      continue;
    }

    const problem = unusable(score.metric, score.source);

    if (problem || !isNumber(score.x)) {
      refuse(`curve: ${problem?.why ?? 'a score has no position on the x axis'}`, strict);
      continue;
    }

    kept.push(score);
  }

  return kept.sort((a, b) => a.x - b.x);
}

/** The panel's references, from its newest score: chance, and each floor with a known value. */
export function references(scores) {
  const newest = scores.at(-1)?.metric;

  if (!newest) {
    return [];
  }

  const found = [];

  if (isNumber(newest.chance)) {
    found.push({ value: newest.chance, label: `chance ${fixed(newest.chance, 3)}`, token: '--role-chance', dash: [5, 4] });
  }

  const strongest = strongestFloor(newest.floors);

  for (const outcome of newest.floors) {
    if (isNumber(outcome?.value)) {
      const words = `${floorWords(outcome.floor)} ${fixed(outcome.value, 3)}`;
      found.push({ value: outcome.value, label: words, token: '--role-floor', dash: outcome === strongest ? [8, 3] : [3, 3] });
    }
  }

  return found;
}

/** A source as the panel's words: the artifact's or run's short key and the line's `seq`. */
export function sourceWords(source) {
  const key = sourceKey(source);

  return key ? `${short(key)}${isNumber(source?.seq) ? `:${source.seq}` : ''}` : 'no source';
}

/**
 * The work a column holds as done again later, as stretches: one per attempt that wrote it, each in x order, so the
 * lost work of two crashes is two stretches and no line joins them. Each is `{ attempt, points: [{ x, y, source }] }`.
 */
export function stretches(column) {
  const lost = column?.lost;

  if (!lost || lost.length === 0) {
    return [];
  }

  const byAttempt = new Map();

  for (let at = 0; at < lost.length; at += 1) {
    const attempt = lost.attempts[at] ?? 0;

    if (!byAttempt.has(attempt)) {
      byAttempt.set(attempt, []);
    }

    byAttempt.get(attempt).push({ x: lost.x[at], y: Number.isFinite(lost.y[at]) ? lost.y[at] : null, source: lost.sources[at] });
  }

  return [...byAttempt]
    .map(([attempt, points]) => ({ attempt, points: points.sort((a, b) => a.x - b.x) }))
    .sort((a, b) => a.points[0].x - b.points[0].x || a.attempt - b.attempt);
}

/** The x and y extent of every stretch in `ghosts` (one list per series), each `null` where nothing is finite. */
export function ghostExtent(ghosts) {
  const extent = { x: null, y: null };
  const grow = (axis, value) => {
    if (isNumber(value)) {
      extent[axis] = extent[axis] ? [Math.min(extent[axis][0], value), Math.max(extent[axis][1], value)] : [value, value];
    }
  };

  for (const point of ghosts.flat().flatMap((stretch) => stretch.points)) {
    grow('x', point.x);
    grow('y', point.y);
  }

  return extent;
}

/** An axis' span from its data (`low`, `high`, `null` when none) grown to `extent` when there is one. */
export function spanWith(low, high, extent) {
  if (!extent) {
    return low === null || low === undefined ? [null, null] : [low, high];
  }

  return [Math.min(low ?? extent[0], extent[0]), Math.max(high ?? extent[1], extent[1])];
}

/**
 * The ghost point nearest the pointer at (`left`, `top`) in the plot's pixels, within `reach` pixels: `{ index,
 * stretch, point }`, or `null`. `ghosts` holds one list of stretches per series, or `null` for a series not shown;
 * `place(x, y)` gives a point's pixels.
 */
export function nearestGhost(ghosts, place, left, top, reach = 10) {
  let best = null;
  let bestDistance = reach;

  ghosts.forEach((list, index) => {
    for (const stretch of list ?? []) {
      for (const point of stretch.points) {
        if (point.y === null) {
          continue;
        }

        const [px, py] = place(point.x, point.y);
        const distance = Math.hypot(px - left, py - top);

        if (distance <= bestDistance) {
          bestDistance = distance;
          best = { index, stretch, point };
        }
      }
    }
  });

  return best;
}

/** What a ghost point is, in words: its series, value and unit, where it sits, that it was done again, its source. */
export function ghostWords(label, found, options) {
  const { point, stretch } = found;
  const value = `${fixed(point.y, options.digits)}${options.unit ? ` ${options.unit}` : ''}`;
  const by = stretch.attempt > 0 ? `, written by attempt ${stretch.attempt}` : '';

  return `${label} ${value} at ${options.x} ${tick(point.x)}: ${LOST_WORDS}${by} · source ${sourceWords(point.source)}`;
}

/** The table behind a panel: one row per x, raw and smoothed values per series, the score and its interval, the source. */
export function tableOf(state, digits, name) {
  const rows = new Map();
  const row = (x) => {
    if (!rows.has(x)) {
      rows.set(x, { x });
    }

    return rows.get(x);
  };

  state.series.forEach((entry, index) => {
    const { x, y, length, sources } = entry.column;

    for (let at = 0; at < length; at += 1) {
      const target = row(x[at]);
      target[`s${index}`] = Number.isFinite(y[at]) ? y[at] : null;
      target.source ??= sources?.[at] ?? entry.source;
    }

    // The work done again later, in a column of its own beside the series.
    for (const stretch of stretches(entry.column)) {
      for (const point of stretch.points) {
        const target = row(point.x);
        target[`g${index}`] = point.y;
        target.source ??= point.source;
      }
    }
  });

  for (const score of state.scores) {
    const target = row(score.x);
    target.score = score.metric.value;
    target.low = score.metric.ci?.low ?? null;
    target.high = score.metric.ci?.high ?? null;
    target.source = { artifact: score.scorecard ?? sourceKey(score.source) };
  }

  const columns = [
    { key: 'x', label: 'x', digits: 0 },
    ...state.series.flatMap((entry, index) => [
      { key: `s${index}`, label: entry.label, digits },
      ...(entry.column?.lost?.length ? [{ key: `g${index}`, label: `${entry.label}, ${LOST_WORDS}`, digits }] : []),
    ]),
  ];

  if (state.scores.length) {
    columns.push(
      { key: 'score', label: 'validation score', digits: 3 },
      { key: 'low', label: 'interval low', digits: 3 },
      { key: 'high', label: 'interval high', digits: 3 },
    );
  }

  columns.push({
    key: 'source',
    label: 'source',
    numeric: false,
    format: sourceWords,
  });

  return { caption: `${name}: the plotted data`, columns, rows: [...rows.values()].sort((a, b) => a.x - b.x) };
}
