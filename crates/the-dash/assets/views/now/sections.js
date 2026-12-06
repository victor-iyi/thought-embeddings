// The Now page's sections, each built from what `/api/now` and the stream say: a run's selection trail and its
// chart, the live card's extras, the matrices in motion as small grids, what needs attention, and the runs just
// finished.

import { Column } from '../../columns.js';
import { badge, provenanceChip, roleChip, sourceKey, stateChip, STATES } from '../../parts/chips.js';
import { count, cutParts, duration, el, fixed, icon, isNumber, setText } from '../../parts/dom.js';
import { compactScoreBar, floorWords, marginOver, metricName } from '../../parts/scorebar.js';
import { sparkline } from '../../parts/strip.js';
import { dataTable, tableSwitch } from '../../parts/table.js';
import { controls, copyable, scoreRow, selectionTrail } from '../common.js';
import { coordinates, when } from '../runs.js';

/** The attention codes a `now` message carries itself; the rest come from the runs' own lines, read when the page opened. */
export const SUMMARY_CODES = new Set(['failed', 'stale', 'foreign', 'attempts', 'scratch']);

/** States a resume button is offered for. */
const RESUMABLE = new Set(['failed', 'stale', 'stopped']);

/** The most warnings kept for one run, from its own lines; the oldest go first, so a page left open stays small. */
export const WARNINGS_PER_RUN = 50;

/** One live run's trail: its score and selection lines, its newest state's time, and its selection as a column. */
export function trailOf(lines, preferred) {
  const scores = lines.filter((row) => row.line.k === 'score').map(scoreRow);
  const trail = selectionTrail(scores, lines, preferred);
  const column = new Column();

  for (const score of trail) {
    column.push(score.x, score.metric.value, score.source);
  }

  const states = lines.filter((row) => row.line.k === 'state' && !row.lost);

  return { lines, trail, column, stateAt: states.at(-1)?.line.t ?? null };
}

/**
 * The selection trail as a sparkline with its "show as table" switch: one row per evaluation, its unit, value and
 * source. The chance line and the strongest floor are named at the line's right end. Before a second evaluation
 * there is no line worth drawing, so the area says what the one evaluation was, at the same height.
 */
function trailChart(row, trail, newest) {
  const name = `${row.name}: selection metric at each evaluation`;
  const { strongest } = marginOver(newest.metric);
  const references = [{ value: newest.metric.chance, label: `chance ${fixed(newest.metric.chance)}`, kind: 'chance' }];

  if (strongest) {
    references.push({ value: strongest.value, label: `${floorWords(strongest.floor)} ${fixed(strongest.value)}`, kind: 'floor' });
  }

  const chart =
    trail.column.length > 1
      ? sparkline(trail.column, { name, token: '--role-model', references })
      : el('p', { class: 'st-empty', title: 'the line starts with the second evaluation' }, el('b', { text: fixed(newest.metric.value) }), ` at unit ${count(newest.x)} · 1 evaluation`);
  const switcher = tableSwitch(
    el('div', null, chart),
    () =>
      dataTable({
        caption: name,
        columns: [
          { key: 'unit', label: 'unit', digits: 0 },
          { key: 'metric', label: 'metric', numeric: false },
          { key: 'value', label: 'value', digits: 3 },
          { key: 'source', label: 'source', numeric: false, format: (value) => provenanceChip(sourceKey(value)) },
        ],
        rows: trail.trail.map((score) => ({ unit: score.x, metric: metricName(score.metric.name).label, value: score.metric.value, source: score.source })),
      }),
    name,
  );

  return el(
    'section',
    { class: 'st-section', 'aria-label': name },
    el('header', null, el('span', { text: 'Selection trail' }), switcher.button),
    el('div', { class: 'st-trail' }, switcher.view),
  );
}

/**
 * What the page adds to the kit's card of one live run: coordinates, the trail, the age of the last state and the
 * control. Kept across `now` messages while the run's state and trail hold, so a heartbeat changes words only and
 * leaves the buttons and the table switch as they are. The card's own meta line states progress, rate and time left.
 */
export function liveExtras(row, trail, context) {
  const newest = trail?.trail.at(-1);
  const state = el('span', { class: 'st-kept' });
  const nodes = [
    el('div', { class: 'st-crumbs', title: coordinates(row) }, [row.experiment, row.arm, `seed ${row.seed}`].map((part) => el('span', { text: part }))),
    newest
      ? trailChart(row, trail, newest)
      : el(
          'section',
          { class: 'st-section' },
          el('header', null, el('span', { text: 'Selection trail' })),
          el('div', { class: 'st-trail' }, el('p', { class: 'st-empty', text: trail === null || trail === undefined ? 'reading…' : 'no evaluation yet' })),
        ),
    el('div', { class: 'st-foot' }, state, controls(row, context, { only: ['pause', 'resume', 'stop'] })),
  ];

  /** Rewrites the words a heartbeat changes. */
  const refresh = () => {
    setText(state, trail?.stateAt ? `saved ${duration(Date.now() / 1000 - trail.stateAt)} ago` : 'nothing saved yet');
  };

  refresh();

  return { newest, nodes, refresh, trail, state: row.state };
}

/** The grid of one plan in motion: arms as blocks, folds as rows, seeds as columns, each run a state glyph. */
export function matrixGrid(matrix) {
  const arms = [...new Set(matrix.cells.map((cell) => cell.arm))];
  const folds = [...new Set(matrix.cells.map((cell) => cell.held_out))].sort();
  const byPlace = new Map(matrix.cells.map((cell) => [`${cell.arm}\u0000${cell.held_out}\u0000${cell.seed}`, cell]));
  const square = (cell) => {
    if (!cell) {
      return el('span', { class: 'muted', text: '·', title: 'not in the plan' });
    }

    const known = STATES[cell.state] ?? { glyph: 'question', word: String(cell.state) };
    const words = `${cell.arm}, held out ${cell.held_out}, seed ${cell.seed}: ${known.word}`;

    return el('a', { class: 'chip state square', dataset: { state: cell.state }, href: `#/run/${encodeURIComponent(cell.run)}`, title: words, 'aria-label': words }, icon(known.glyph));
  };

  const blocks = arms.map((arm) => {
    const seeds = [...new Set(matrix.cells.filter((cell) => cell.arm === arm).map((cell) => cell.seed))].sort((a, b) => a - b);

    return el(
      'div',
      { class: 'arm', role: 'group', 'aria-label': `arm ${arm}` },
      el('h3', { text: arm }),
      el(
        'div',
        { class: 'squares', style: { 'grid-template-columns': `auto repeat(${seeds.length}, 24px)` } },
        el('span'),
        seeds.map((seed) => el('span', { text: `s${seed}` })),
        folds.flatMap((fold) => [el('span', { class: 'fold', text: fold }), ...seeds.map((seed) => square(byPlace.get(`${arm}\u0000${fold}\u0000${seed}`)))]),
      ),
    );
  });
  const chart = el('div', { class: 'state-grid' }, blocks);
  const switcher = tableSwitch(
    chart,
    () =>
      dataTable({
        caption: `${matrix.experiment} on ${matrix.dataset}: each run's state`,
        columns: ['arm', 'held_out', 'seed', 'state'].map((key) => ({ key, label: key.replace('_', ' '), numeric: false })),
        rows: matrix.cells.map((cell) => ({ ...cell, seed: String(cell.seed) })),
      }),
    `${matrix.experiment} runs`,
  );
  const rest = matrix.total - matrix.finished;
  const estimate = isNumber(matrix.mean_finished_ms)
    ? `about ${duration((rest * matrix.mean_finished_ms) / 1000)} of run time left, one run at a time (finished runs took ${duration(matrix.mean_finished_ms / 1000)} each on average)`
    : 'no run finished yet to estimate the rest from';
  const share = matrix.total > 0 ? matrix.finished / matrix.total : 0;

  return el(
    'section',
    { class: 'panel', 'aria-label': `${matrix.experiment} on ${matrix.dataset}` },
    el('header', null, el('h2', null, el('a', { href: `#/matrix?plan=${encodeURIComponent(matrix.plan)}`, text: `${matrix.experiment} / ${matrix.dataset}` })), switcher.button),
    el(
      'div',
      { class: 'mm-progress' },
      el('b', { class: 'mm-count' }, count(matrix.finished), el('span', { text: ` / ${count(matrix.total)}` })),
      el('span', { class: 'mm-bar', role: 'progressbar', 'aria-label': `${count(matrix.finished)} of ${count(matrix.total)} finished`, 'aria-valuemin': 0, 'aria-valuemax': matrix.total, 'aria-valuenow': matrix.finished }, el('i', { style: { width: `${(share * 100).toFixed(1)}%` } })),
      el('span', { class: 'mm-left', title: estimate }, icon('clock'), isNumber(matrix.mean_finished_ms) ? `~${duration((rest * matrix.mean_finished_ms) / 1000)} left` : 'no estimate yet'),
    ),
    switcher.view,
  );
}

/** A run's first line in a list: its state, its name cut in the middle (whole in its tooltip), then `tags` at the end. */
function runHead(state, key, name, ...tags) {
  return el(
    'div',
    { class: 'run-row-head' },
    stateChip(state),
    el('a', { class: 'run-row-name cut', href: `#/run/${encodeURIComponent(key)}`, title: name }, cutParts(name)),
    tags.some(Boolean) ? el('span', { class: 'run-row-tags' }, ...tags) : null,
  );
}

/** One run's attention items: the run, each code and its words, a command to copy, and Resume where it applies. */
export function attentionRow(items, row, context) {
  const first = items[0];
  const state = row?.state ?? first.state;

  return el(
    'li',
    null,
    runHead(state, first.run, first.name),
    items.map((item) =>
      el(
        'div',
        { class: 'row' },
        badge(item.code === 'scratch' ? 'scratch' : item.code === 'floors_missing' ? 'floors_missing' : 'warning', item.code),
        el('span', { class: 'small', text: item.text }),
        item.command ? copyable(item.command) : null,
      ),
    ),
    row && RESUMABLE.has(row.state) ? controls(row, context, { only: ['resume'] }) : null,
  );
}

/** The badge's words for each code of a warning about the store; the code itself stays in the badge's title. */
const STORE_WORDS = { disk_full: 'disk nearly full' };

/** A warning about the store itself, not a run: its words on a warning badge, and the API's sentence with the numbers. */
export function storeRow(item) {
  return el(
    'li',
    { role: 'alert' },
    el('div', { class: 'row' }, badge('warning', STORE_WORDS[item.code] ?? 'store warning', item.code), el('span', { class: 'small', text: item.text })),
  );
}

/** The list of runs just finished, each with its held-out bar. */
export function finishedList(done) {
  if (done.length === 0) {
    return el('p', { class: 'muted', text: 'No run has finished yet.' });
  }

  return el(
    'ul',
    { class: 'list-rows' },
    done.map((row) =>
      el(
        'li',
        null,
        runHead(row.state, row.key, row.name, row.scratch ? badge('scratch') : null, roleChip('held_out', row.held_out)),
        el(
          'div',
          { class: 'run-row-body' },
          row.headline ? compactScoreBar(row.headline.metric, { source: row.headline.source, role: 'held_out', scratch: row.scratch }) : el('span', { class: 'muted small', text: 'no held-out report' }),
          el('span', { class: 'muted small run-row-when', text: `finished ${when(row.updated_unix_ms)}` }),
        ),
      ),
    ),
  );
}
