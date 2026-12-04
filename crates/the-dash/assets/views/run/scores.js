// The Run page's Scores tab: per gallery key, a panel with the evaluations in order as compact score bars beside the
// newest card's per-query histogram, then that card as a table whose floors are marks (cleared or not, the numbers in
// their titles); the held-out report apart, its read-outs and floors as a checklist.

import { roleChip } from '../../parts/chips.js';
import { count, el, fixed, icon, isNumber, short } from '../../parts/dom.js';
import { emptyState } from '../../parts/forms.js';
import { adopt } from '../../parts/gl/overlay.js';
import { compactScoreBar, floorWords, metricName, scoreBar } from '../../parts/scorebar.js';
import { dataTable, tableSwitch } from '../../parts/table.js';
import { encoderState, written } from '../common.js';
import { FILL } from '../runs.js';
import { metricOf, selectionName, textOf } from './data.js';
import { checklist } from './glance.js';
import { barLabel, note, tabPanel, toolbar } from './kit.js';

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

/** One floor's outcome as a mark: cleared or not, with its value and the difference's interval in its title. */
function floorMark(outcome, digits) {
  const cleared = outcome.cleared === true;
  const title = `${floorWords(outcome.floor)} ${fixed(outcome.value, digits)}; difference [${fixed(outcome.difference?.low, digits)}, ${fixed(outcome.difference?.high, digits)}]; ${cleared ? 'cleared' : 'not cleared'}`;

  return el('span', { class: 'tb-mark', style: { '--tone': cleared ? 'var(--role-evaluation)' : 'var(--role-caution)' }, title }, icon(cleared ? 'check' : 'cross'), floorWords(outcome.floor));
}

/** A card's metrics as a table: value, interval, chance, each floor as a mark, the queries scored and the hits. */
function cardTable(card, caption) {
  const rows = (card?.metrics ?? []).map((metric) => {
    const name = metricName(metric.name);
    const hits = name.id === 'top' && isNumber(metric.value) && isNumber(metric.basis?.denominator) ? `${count(Math.round(metric.value * metric.basis.denominator))} of ${count(metric.basis.denominator)}` : '';

    return {
      metric: name.label,
      value: fixed(metric.value, name.digits),
      interval: `[${fixed(metric.ci?.low, name.digits)}, ${fixed(metric.ci?.high, name.digits)}]`,
      chance: fixed(metric.chance, name.digits),
      floors: { outcomes: metric.floors ?? [], digits: name.digits },
      queries: `${count(metric.basis?.queries?.scored)} of ${count(metric.basis?.queries?.total)}`,
      hits,
    };
  });
  const floors = ({ outcomes, digits }) => (outcomes.length ? el('span', { class: 'tb-chips' }, outcomes.map((outcome) => floorMark(outcome, digits))) : el('span', { class: 'muted', text: 'no floor' }));

  return dataTable({
    caption,
    columns: ['metric', 'value', 'interval', 'chance', 'floors', 'queries', 'hits'].map((key) => ({ key, label: key === 'hits' ? 'hits (top-k)' : key, numeric: false, format: key === 'floors' ? floors : key === 'value' ? (value) => el('b', { text: value }) : undefined })),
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
  const chart = el(
    'div',
    { class: 'sc-hist-frame' },
    el(
      'div',
      { class: 'sc-hist', role: 'img', 'aria-label': `${name}: per-query rank percentile of ${values.length} queries` },
      counts.map((number, index) => el('i', { class: number === 0 ? 'is-zero' : null, style: { height: `${Math.max(2, (number / most) * 100)}%` }, title: `${(index / BINS).toFixed(2)} to ${((index + 1) / BINS).toFixed(2)}: ${number} quer${number === 1 ? 'y' : 'ies'}` })),
    ),
    el('div', { class: 'sc-hist-axis', 'aria-hidden': 'true' }, el('span', { text: '0' }), el('span', { text: '0.5' }), el('span', { text: '1' })),
    el('p', { class: 'muted small', text: `${count(values.length)} queries by rank percentile${unknown ? `; ${count(unknown)} unknown, not drawn` : ''}` }),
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

  return el('div', { class: 'sc-side' }, el('div', { class: 'sc-side-head' }, el('h3', { class: 'tb-sub' }, icon('grid'), 'Per-query rank percentile'), switcher.button), switcher.view);
}

/** What the gaze floor's state means, by its name in the report's notes. */
const GAZE = {
  floored: ['yes', 'built, fitted on the training readings'],
  no_gaze_route: ['info', 'no gaze route: the epochs carry no gaze'],
  fit_not_on_train: ['info', 'none: the fit is not on the training split'],
};

/** The report's read-outs and floors as a checklist: each probe, the gaze floor, and each floor that is missing. */
function probeLines(report) {
  const probes = (report.probes ?? []).map((probe) => {
    const fitted = probe.fit?.kind === 'train_split' ? `fitted on ${count(probe.fitted)} training readings` : `fitted on ${count(probe.fitted)} readings`;

    return ['info', `${probe.target} probe`, `R² ${fixed(probe.r2, 2)} · permuted control ${fixed(probe.r2_control, 2)} · ${fitted} · scored on ${count(probe.scored)} queries`];
  });
  const gaze = report.notes?.gaze;
  const [verdict, words] = GAZE[gaze] ?? ['unknown', written(gaze)];
  const missing = (report.notes?.floors_missing ?? []).map((text) => ['no', 'floor missing', text]);

  return checklist([...probes, [verdict, 'gaze floor', words], ...missing]);
}

/** The Scores tab: per gallery, the evaluations in order, the newest card as a table and its histogram; the report apart. */
export function scores(data, context, view) {
  adopt('run-scores', CSS);

  const name = view.metric ?? selectionName(data);
  const names = data.cards[0]?.card?.metrics?.map((metric) => metric.name) ?? [];
  const pick = el(
    'select',
    { 'aria-label': 'Metric', onchange: (event) => view.redraw({ metric: names[Number(event.target.value)] }) },
    names.map((entry, index) => el('option', { value: index, selected: metricName(entry).label === metricName(name).label, text: metricName(entry).label })),
  );
  const flags = { scratch: data.row.scratch, unverified: encoderState(textOf(data)) === 'unverified' };
  const galleries = [...byGallery(data.cards, name)];
  const sections = galleries.map(([key, entries]) => {
    const newest = entries.at(-1);

    return tabPanel(
      { glyph: 'target', tone: '--role-caution', title: `Gallery ${key}`, aside: `${count(entries.length)} evaluation${entries.length === 1 ? '' : 's'}` },
      el(
        'div',
        { class: 'sc-top' },
        el(
          'div',
          { class: 'sc-evals' },
          el('h3', { class: 'tb-sub' }, icon('trend'), 'Over training'),
          entries.map(({ row, metric }) =>
            el('div', { class: 'sc-eval' }, el('span', { class: 'sc-at' }, el('b', { text: `unit ${count(row.u)}` }), el('span', { text: row.purpose })), compactScoreBar(metric, { source: row.source, scorecard: row.scorecard, role: 'validation', ...flags })),
          ),
        ),
        histogram(newest.row.card, `Gallery ${key}`),
      ),
      el('h3', { class: 'tb-sub' }, icon('list'), `The newest card, at unit ${count(newest.row.u)}`),
      cardTable(newest.row.card, `The newest card of gallery ${key}, at unit ${count(newest.row.u)}`),
    );
  });

  const way = view.readings ?? 'on';
  const both = Object.keys(data.report?.notes?.without ?? {}).length > 0;
  const toggle = both
    ? el(
        'label',
        { class: 'tb-toggle', title: `${data.report.notes.gallery_only_readings} readings of the held-out stimuli by training subjects, never trained on: with them, a cross-reader gallery has positives` },
        el('input', { type: 'checkbox', checked: way === 'on', onchange: (event) => view.redraw({ readings: event.target.checked ? 'on' : 'off' }) }),
        'gallery-only readings among reader-gallery candidates',
      )
    : null;
  const report = data.report
    ? tabPanel(
        { glyph: 'lock', tone: '--role-held-out', title: 'Held-out report', aside: 'evaluated once, on the selected state' },
        toggle,
        reportCards(data.report, way).map(([label, sent]) =>
          el(
            'div',
            { class: 'stack', style: { ...FILL, gap: 'var(--space-2)' } },
            el('h3', { class: 'tb-sub' }, icon('database'), label),
            sent
              ? (sent.card?.metrics ?? []).map((metric) => scoreBar(metric, { source: sent.source, scorecard: sent.scorecard, role: 'held_out', label: 'held out, scored once', ...flags }))
              : note('question', 'Nothing to score: without the gallery-only readings no query has a positive.'),
          ),
        ),
        el('h3', { class: 'tb-sub' }, icon('flask'), 'Read-outs and floors'),
        probeLines(data.report),
      )
    : tabPanel({ glyph: 'lock', tone: '--role-held-out', title: 'Held-out report' }, note('hourglass', 'Not written yet: it is scored once, on the selected state, after the run finishes.'));

  const kept = data.cards.filter((row) => !row.lost).length;
  const bar = toolbar(
    barLabel('target', 'metric'),
    pick,
    el('span', { class: 'tb-push tb-chips' }, roleChip('validation', `${count(kept)} card${kept === 1 ? '' : 's'}`), roleChip('held_out', data.report ? 'report written' : 'no report yet')),
  );

  return {
    element: el(
      'div',
      { class: 'stack', style: FILL },
      bar,
      sections.length ? sections : emptyState({ glyph: 'target', title: 'No validation score yet', body: 'The run scores its validation subjects as it trains; each evaluation appears here with its basis and chance.' }),
      report,
    ),
    panels: [],
  };
}

const CSS = `
.sc-top { display: grid; gap: var(--space-4); grid-template-columns: minmax(0, 3fr) minmax(240px, 2fr); align-items: start; }
@media (max-width: 900px) { .sc-top { grid-template-columns: minmax(0, 1fr); } }
.sc-evals { display: grid; gap: var(--space-2); min-width: 0; }
.sc-eval { display: grid; grid-template-columns: 7.5rem minmax(0, 1fr); gap: var(--space-2); align-items: center; padding: 6px 10px; border-radius: var(--radius-small); background: var(--surface-sunk); }
.sc-at { display: grid; line-height: 1.2; }
.sc-at b { font-size: var(--text-sm); font-variant-numeric: tabular-nums; }
.sc-at span { color: var(--text-muted); font-size: var(--text-xs); }
.sc-side { display: grid; gap: var(--space-2); min-width: 0; }
.sc-side-head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); }
.sc-side-head .tb-sub { margin: 0; }
.sc-hist-frame { display: grid; gap: 4px; padding: var(--space-3); border-radius: var(--radius-small); background: var(--surface-sunk); }
.sc-hist { display: flex; align-items: flex-end; gap: 2px; height: 110px; border-bottom: 1px solid var(--rule-strong); }
.sc-hist i { flex: 1; min-width: 0; border-radius: 3px 3px 0 0; background: color-mix(in srgb, var(--role-model) 80%, transparent); }
.sc-hist i:hover { background: var(--role-model); }
.sc-hist i.is-zero { background: var(--rule); }
.sc-hist-axis { display: flex; justify-content: space-between; color: var(--text-muted); font-size: var(--text-xs); font-variant-numeric: tabular-nums; }
`;
