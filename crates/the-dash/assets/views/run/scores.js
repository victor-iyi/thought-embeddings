// The Run page's Scores tab: per gallery key, the evaluations in order as compact score bars, the newest card as a
// table and its per-query histogram; the held-out report apart, with its probes and the gaze floor in words.

import { count, el, fixed, isNumber, short, svg } from '../../parts/dom.js';
import { compactScoreBar, floorWords, metricName, scoreBar } from '../../parts/scorebar.js';
import { dataTable, tableSwitch } from '../../parts/table.js';
import { encoderState, written } from '../common.js';
import { FILL } from '../runs.js';
import { metricOf, panel, selectionName, textOf } from './data.js';

/** What the Scores tab reads: its cards, the selection line that names the metric, and the report once it is read. */
export const SCORES_READS = new Set(['score', 'selection', 'report']);

/** Bins of a histogram of the per-query rank percentile. */
const BINS = 20;

/** The newest card of each label and gallery key, with every evaluation in order. */
function byGallery(rows, name) {
  const groups = new Map();

  for (const row of rows.filter((entry) => !entry.lost)) {
    const metric = metricOf(row.card, name);
    const key = `${row.label} · ${short(metric?.basis?.gallery_key ?? 'unknown')}`;
    groups.set(key, [...(groups.get(key) ?? []), { row, metric }]);
  }

  return groups;
}

/**
 * The report's cards as `way` shows them ('on': the fold's gallery-only readings among a reader gallery's candidates;
 * 'off': left out), each with the label it was written under. The report's `notes.without` pairs each gallery scored
 * both ways with the label of its scoring without them; a gallery outside it shows its one card either way, and one
 * that had nothing to score without them comes with no card.
 */
function reportCards(report, way) {
  const cards = report.cards ?? {};
  const without = report.notes?.without ?? {};
  const others = new Set(Object.values(without));

  return Object.entries(cards).flatMap(([label, sent]) => {
    if (others.has(label)) {
      return [];
    }

    if (way === 'on' || !(label in without)) {
      return [[label, sent]];
    }

    return [[without[label], cards[without[label]] ?? null]];
  });
}

/** A card's metrics as a table: value, interval, chance, each floor with its difference and whether it is cleared. */
function cardTable(card, caption) {
  const rows = (card?.metrics ?? []).map((metric) => {
    const name = metricName(metric.name);
    const hits = name.id === 'top' && isNumber(metric.value) && isNumber(metric.basis?.denominator) ? `${count(Math.round(metric.value * metric.basis.denominator))} of ${count(metric.basis.denominator)}` : '';
    const floors = (metric.floors ?? []).map(
      (outcome) => `${floorWords(outcome.floor)} ${fixed(outcome.value, name.digits)}, difference [${fixed(outcome.difference?.low, name.digits)}, ${fixed(outcome.difference?.high, name.digits)}], ${outcome.cleared ? 'cleared' : 'not cleared'}`,
    );

    return {
      metric: name.label,
      value: fixed(metric.value, name.digits),
      interval: `[${fixed(metric.ci?.low, name.digits)}, ${fixed(metric.ci?.high, name.digits)}]`,
      chance: fixed(metric.chance, name.digits),
      floors: floors.length ? floors.join('; ') : 'no floor',
      queries: `${count(metric.basis?.queries?.scored)} of ${count(metric.basis?.queries?.total)}`,
      hits,
    };
  });

  return dataTable({
    caption,
    columns: ['metric', 'value', 'interval', 'chance', 'floors', 'queries', 'hits'].map((key) => ({ key, label: key === 'hits' ? 'hits (top-k)' : key, numeric: false })),
    rows,
  });
}

/** A histogram of the per-query rank percentile of `card`, with its table. */
function histogram(card, name) {
  const values = card?.per_query?.rank_percentile ?? [];
  const counts = new Array(BINS).fill(0);
  let unknown = 0;

  for (const value of values) {
    if (isNumber(value)) {
      counts[Math.min(BINS - 1, Math.max(0, Math.floor(value * BINS)))] += 1;
    } else {
      unknown += 1;
    }
  }

  const most = Math.max(1, ...counts);
  const width = 300;
  const height = 80;
  const bars = counts.map((number, index) =>
    svg(
      'rect',
      { x: (index * width) / BINS + 0.5, width: width / BINS - 1, y: height - (number / most) * height, height: (number / most) * height, style: { fill: 'var(--role-model)' } },
      svg('title', { text: `${(index / BINS).toFixed(2)} to ${((index + 1) / BINS).toFixed(2)}: ${number} queries` }),
    ),
  );
  const chart = el(
    'div',
    null,
    svg(
      'svg',
      { viewBox: `0 0 ${width} ${height + 14}`, role: 'img', 'aria-label': `${name}: per-query rank percentile of ${values.length} queries`, style: { width: '100%', height: 'auto', 'max-height': '170px' } },
      bars,
      svg('text', { x: 0, y: height + 12, class: 'mark-axis-label', text: '0' }),
      svg('text', { x: width, y: height + 12, 'text-anchor': 'end', class: 'mark-axis-label', text: '1' }),
    ),
    el('p', { class: 'muted', text: `${count(values.length)} queries by rank percentile${unknown ? `; ${count(unknown)} unknown, not drawn` : ''}` }),
  );
  const switcher = tableSwitch(
    chart,
    () =>
      dataTable({
        caption: `${name}: queries per bin`,
        columns: [
          { key: 'bin', label: 'rank percentile', numeric: false },
          { key: 'queries', label: 'queries', digits: 0 },
        ],
        rows: counts.map((number, index) => ({ bin: `${(index / BINS).toFixed(2)} to ${((index + 1) / BINS).toFixed(2)}`, queries: number })),
      }),
    name,
  );

  return el('div', null, el('div', { class: 'row' }, el('h3', { text: 'Per-query rank percentile' }), switcher.button), switcher.view);
}

/** The probes and the gaze floor's state, as plain text. */
function probeLines(report) {
  const lines = (report.probes ?? []).map((probe) => {
    const fitted = probe.fit?.kind === 'train_split' ? `fitted on ${count(probe.fitted)} training readings` : `fitted on ${count(probe.fitted)} readings`;
    return `${probe.target} probe: R2 ${fixed(probe.r2, 2)}, permuted control ${fixed(probe.r2_control, 2)}, ${fitted}, scored on ${count(probe.scored)} queries`;
  });
  const gaze = report.notes?.gaze;

  const words = {
    floored: 'gaze floor: built, fitted on the training readings',
    no_gaze_route: 'gaze floor: no gaze route (the epochs carry no gaze)',
    fit_not_on_train: 'gaze floor: none (the fit is not on the training split)'
  };

  lines.push(words[gaze] ?? `gaze floor: ${written(gaze)}`);

  for (const missing of report.notes?.floors_missing ?? []) {
    lines.push(`floor missing: ${missing}`);
  }

  return el('div', { class: 'stack', style: { ...FILL, gap: '2px' } }, lines.map((text) => el('p', { text })));
}

/** The Scores tab: per gallery, the evaluations in order, the newest card as a table and its histogram; the report apart. */
export function scores(data, context, view) {
  const name = view.metric ?? selectionName(data);
  const names = data.cards[0]?.card?.metrics?.map((metric) => metric.name) ?? [];
  const pick = el(
    'select',
    { 'aria-label': 'Metric', onchange: (event) => view.redraw({ metric: names[Number(event.target.value)] }) },
    names.map((entry, index) => el('option', { value: index, selected: metricName(entry).label === metricName(name).label, text: metricName(entry).label })),
  );
  const flags = { scratch: data.row.scratch, unverified: encoderState(textOf(data)) === 'unverified' };
  const sections = [...byGallery(data.cards, name)].map(([key, entries]) => {
    const newest = entries.at(-1);

    return panel(`Gallery ${key}`, [
      el(
        'div',
        { class: 'stack', style: { ...FILL, gap: '4px' } },
        entries.map(({ row, metric }) =>
          el('div', { class: 'row' }, el('span', { class: 'muted', text: `unit ${count(row.u)} · ${row.purpose}` }), compactScoreBar(metric, { source: row.source, scorecard: row.scorecard, role: 'validation', ...flags })),
        ),
      ),
      cardTable(newest.row.card, `The newest card, at unit ${count(newest.row.u)}`),
      histogram(newest.row.card, `Gallery ${key}`),
    ]);
  });

  const way = view.readings ?? 'on';
  const both = Object.keys(data.report?.notes?.without ?? {}).length > 0;
  const toggle = both
    ? el(
        'label',
        { class: 'row', title: `${data.report.notes.gallery_only_readings} readings of the held-out stimuli by training subjects, never trained on: with them, a cross-reader gallery has positives` },
        el('input', { type: 'checkbox', checked: way === 'on', onchange: (event) => view.redraw({ readings: event.target.checked ? 'on' : 'off' }) }),
        el('span', { class: 'muted', text: 'gallery-only readings among reader-gallery candidates' }),
      )
    : [];
  const report = data.report
    ? panel('Held-out report: evaluated once, on the selected state', [
        toggle,
        reportCards(data.report, way).map(([label, sent]) =>
          el(
            'div',
            { class: 'stack', style: FILL },
            el('h3', { text: label }),
            sent
              ? (sent.card?.metrics ?? []).map((metric) => scoreBar(metric, { source: sent.source, scorecard: sent.scorecard, role: 'held_out', label: 'held out, scored once', ...flags }))
              : el('p', { class: 'muted', text: 'Nothing to score: without the gallery-only readings no query has a positive.' }),
          ),
        ),
        probeLines(data.report),
      ])
    : el('div', { class: 'empty', text: 'No held-out report yet: it is written once, on the selected state, after the run finishes.' });

  return {
    element: el(
      'div',
      { class: 'stack', style: FILL },
      el('div', { class: 'row' }, el('span', { class: 'muted', text: 'metric' }), pick),
      sections.length ? sections : el('div', { class: 'empty', text: 'No validation score yet.' }),
      report,
    ),
    panels: [],
  };
}
