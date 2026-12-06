// The Runs table's rows and columns: the coordinates a filter names, what a row says of its progress and age, the
// columns a person may pick (kept in local storage), and a group row's summary of its members' scores. Other pages
// reach these through `runs.js`.

import { badge, roleChip, stateChip } from '../../parts/chips.js';
import { count, duration, el, fixed, isNumber } from '../../parts/dom.js';
import { compactScoreBar, metricName } from '../../parts/scorebar.js';
import { progressBar } from '../../parts/strip.js';

/** The coordinates a filter token can name, each with the row field it reads. */
const FIELDS = {
  state: 'state',
  arm: 'arm',
  exp: 'experiment',
  experiment: 'experiment',
  data: 'dataset',
  dataset: 'dataset',
  held: 'held_out',
  held_out: 'held_out',
  seed: 'seed',
  device: 'device',
  host: 'host',
};

/** The coordinates rows can be grouped by. */
export const GROUPS = ['experiment', 'arm', 'dataset', 'held_out', 'seed', 'state', 'device'];

/** Where this browser remembers the columns the viewer picked. */
const COLUMNS_KEY = 'the-dash-runs-columns';

// A grid's implicit column grows to its widest child's content; a wide table would push the page past a phone's width.
/** The style that keeps a `.stack` grid's one column inside its parent, so wide content scrolls within it. */
export const FILL = { 'grid-template-columns': 'minmax(0, 1fr)' };

/** States in which a run's trainer holds or is taking its lock. */
export const LIVE = new Set(['running', 'paused', 'preparing', 'finishing']);

/** A run's coordinates in words: `experiment / arm / held out S01 / seed 1`. */
export function coordinates(row) {
  return `${row.experiment} / ${row.arm} / held out ${row.held_out} / seed ${row.seed}`;
}

/** A run's progress in words: "2,800 of 4,480 updates, 7.90 a second, about 3 min left". */
export function progressWords(row) {
  const unit = row.unit || 'unit';
  const done = isNumber(row.total) ? `${count(row.done)} of ${count(row.total)} ${unit}s` : `${count(row.done)} ${unit}s, total unknown`;
  const parts = [done];

  if (isNumber(row.rate)) {
    parts.push(`${row.rate.toFixed(2)} a second`);
  }

  if (isNumber(row.eta_s) && LIVE.has(row.state)) {
    parts.push(`about ${duration(row.eta_s)} left`);
  }

  return parts.join(', ');
}

/** How long a run has taken: to its last heartbeat or record, or to now while it is live. */
export function elapsed(row, nowUnixMs = Date.now()) {
  if (!isNumber(row.started_unix_ms) || row.started_unix_ms <= 0) {
    return null;
  }

  const end = LIVE.has(row.state) ? nowUnixMs : row.updated_unix_ms;

  return Math.max(0, (end - row.started_unix_ms) / 1000);
}

/** A time of day and date, or "unknown" for a missing time. */
export function when(unixMs) {
  return isNumber(unixMs) && unixMs > 0 ? new Date(unixMs).toLocaleString() : 'unknown';
}

/** Whether `row` passes the filter `text`; scratch runs pass only when `scratch` or the filter names them. */
export function matches(row, text, scratch) {
  let wantsScratch = scratch;

  for (const token of text.toLowerCase().split(/\s+/).filter(Boolean)) {
    const [name, ...rest] = token.split(':');
    const value = rest.join(':');

    if (rest.length > 0 && name === 'scratch') {
      wantsScratch = value === 'yes' || value === 'true';
      continue;
    }

    if (rest.length > 0 && FIELDS[name]) {
      if (!String(row[FIELDS[name]] ?? '').toLowerCase().includes(value)) {
        return false;
      }

      continue;
    }

    const haystack = `${row.name} ${row.id} ${row.key}`.toLowerCase();

    if (!haystack.includes(token)) {
      return false;
    }
  }

  return wantsScratch || !row.scratch;
}

/** The columns the table can show: key, header, the cell's content, and `extra` for one shown only when picked. */
export const COLUMNS = [
  { key: 'state', label: 'State', cell: (row) => stateChip(row.state) },
  {
    key: 'name',
    label: 'Run',
    cell: (row) =>
      el('span', { class: 'row' }, el('a', { href: `#/run/${encodeURIComponent(row.key)}`, text: row.name }), row.scratch ? badge('scratch') : null),
  },
  {
    key: 'selection',
    label: 'Selection (validation)',
    cell: (row) =>
      row.selection ? compactScoreBar(row.selection.metric, { source: row.selection.source, role: 'validation', scratch: row.scratch }) : el('span', { class: 'muted', text: 'none yet' }),
  },
  {
    key: 'headline',
    label: 'Held-out score',
    cell: (row) =>
      row.headline ? compactScoreBar(row.headline.metric, { source: row.headline.source, role: 'held_out', scratch: row.scratch }) : el('span', { class: 'muted', text: 'no report' }),
  },
  { key: 'experiment', label: 'Experiment', extra: true, cell: (row) => row.experiment },
  { key: 'arm', label: 'Arm', extra: true, cell: (row) => row.arm },
  { key: 'dataset', label: 'Dataset', extra: true, cell: (row) => row.dataset },
  { key: 'held_out', label: 'Held-out fold', cell: (row) => roleChip('held_out', row.held_out) },
  { key: 'seed', label: 'Seed', numeric: true, extra: true, cell: (row) => String(row.seed) },
  {
    key: 'progress',
    label: 'Progress',
    wrap: true,
    cell: (row) =>
      el(
        'div',
        { class: 'runs-progress', title: progressWords(row) },
        progressBar(row.done, row.total, row.unit),
        el('span', { class: 'muted small' }, isNumber(row.total) ? `${count(row.done)} / ${count(row.total)}` : count(row.done), LIVE.has(row.state) && isNumber(row.eta_s) ? ` · ~${duration(row.eta_s)}` : ''),
      ),
  },
  { key: 'duration', label: 'Duration', numeric: true, cell: (row) => duration(elapsed(row)) },
  { key: 'device', label: 'Device', extra: true, cell: (row) => row.device || 'unknown' },
  { key: 'started', label: 'Started', numeric: true, extra: true, cell: (row) => started(row.started_unix_ms) },
];

/** A start time as the table shows it: day and time, the full date and time in its tooltip. */
function started(unixMs) {
  if (!isNumber(unixMs) || unixMs <= 0) {
    return 'unknown';
  }

  const date = new Date(unixMs);
  const words = date.toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });

  return el('time', { datetime: date.toISOString(), title: date.toLocaleString(), text: words });
}

/** The keys of a table page, as key caps beside what each does. */
export function keyHints(pairs) {
  return el(
    'p',
    { class: 'keys', 'aria-label': 'Keys' },
    pairs.map(([keys, words]) => el('span', null, keys.map((key) => el('kbd', { text: key })), words)),
  );
}

/** Every column's key, in the table's order. */
const ALL_COLUMNS = COLUMNS.map((column) => column.key);

// The run's name already carries its experiment, arm, dataset and seed, and device and start time are details: left
// to the Columns menu. The scores follow the name, so that both show whole in the first screen of a laptop.
/** The columns shown when the viewer has not picked any. */
const DEFAULT_COLUMNS = COLUMNS.filter((column) => !column.extra).map((column) => column.key);

/** The columns this browser remembers, or the default. */
export function storedColumns() {
  try {
    const value = JSON.parse(localStorage.getItem(COLUMNS_KEY) ?? 'null');
    return Array.isArray(value) ? value.filter((key) => ALL_COLUMNS.includes(key)) : DEFAULT_COLUMNS;
  } catch {
    return DEFAULT_COLUMNS;
  }
}

/** Remembers the columns picked in this browser. */
export function storeColumns(keys) {
  try {
    localStorage.setItem(COLUMNS_KEY, JSON.stringify(keys));
  } catch {
    // Storage may be off; the choice then lasts as long as the page.
  }
}

/**
 * The scores of `members` under `field` (`selection` or `headline`) in words: their mean and range over the members,
 * only when every one is the same metric on one gallery key; otherwise why there is none.
 */
export function groupScore(members, field) {
  const metrics = members.map((row) => row[field]?.metric).filter(Boolean);

  if (metrics.length === 0) {
    return 'no score';
  }

  const name = metricName(metrics[0].name);
  const sameMetric = metrics.every((metric) => metricName(metric.name).label === name.label);
  const sameGallery = metrics.every((metric) => metric.basis?.gallery_key === metrics[0].basis?.gallery_key);

  if (!sameMetric || !sameGallery) {
    return `${metrics.length} scores on ${sameMetric ? 'different galleries' : 'different metrics'}: no mean`;
  }

  const values = metrics.map((metric) => metric.value).filter(isNumber);

  if (values.length === 0) {
    return `${name.label}: every value unknown`;
  }

  // The page's own arithmetic over the rows shown: a mean and a range, never a test.
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  const unknown = metrics.length - values.length;

  return `${name.label}: mean ${fixed(mean, name.digits)}, range ${fixed(Math.min(...values), name.digits)} to ${fixed(Math.max(...values), name.digits)} over ${values.length}${unknown ? ` (${unknown} unknown)` : ''}`;
}
