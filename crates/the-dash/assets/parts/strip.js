// The live strip: one card per open run (state, progress with its estimate, heartbeat, the selection metric as a
// compact score bar) and the sparkline it and the tables use. A card refuses a row that names no source.

import { badge, roleChip, stateChip } from './chips.js';
import { compactScoreBar } from './scorebar.js';
import { count, cutParts, duration, el, icon, isNumber, patchChildren, refuse, svg } from './dom.js';

/** The width of a sparkline's drawing space; the drawing scales to its box. */
const SPARK_WIDTH = 100;

/** The height of a sparkline's drawing space. */
const SPARK_HEIGHT = 28;

/**
 * A sparkline of `column` (`{ x, y, length }`, as `columns.js` keeps them): a line with gaps where a value is unknown,
 * and a dot on the newest point. `options`: `name` (its accessible name), `token` (a colour token), `reference` (a
 * value drawn as a dotted line, such as chance), `references` (`[{ value, label, kind }]`, each a line named at the
 * right end, `kind` `chance` or `floor`) and `range` (`[low, high]`, else the data's own).
 */
export function sparkline(column, options = {}) {
  const length = column?.length ?? 0;
  const name = options.name ?? 'sparkline';
  let low = options.range?.[0] ?? Infinity;
  let high = options.range?.[1] ?? -Infinity;

  if (!options.range) {
    for (let index = 0; index < length; index += 1) {
      const value = column.y[index];

      if (Number.isFinite(value)) {
        low = Math.min(low, value);
        high = Math.max(high, value);
      }
    }

    for (const reference of referencesOf(options)) {
      low = Math.min(low, reference.value);
      high = Math.max(high, reference.value);
    }
  }

  const style = options.token ? { '--spark-colour': `var(${options.token})` } : null;

  if (length === 0 || !Number.isFinite(low)) {
    return svg('svg', { class: 'spark', role: 'img', 'aria-label': `${name}: no points yet`, style });
  }

  const xFirst = column.x[0];
  const xSpan = Math.max(column.x[length - 1] - xFirst, 1e-12);
  const ySpan = Math.max(high - low, 1e-12);
  const px = (index) => ((column.x[index] - xFirst) / xSpan) * SPARK_WIDTH;
  const py = (value) => SPARK_HEIGHT - 2 - ((value - low) / ySpan) * (SPARK_HEIGHT - 4);

  let path = '';
  let pen = false;
  let last = -1;

  for (let index = 0; index < length; index += 1) {
    const value = column.y[index];

    if (!Number.isFinite(value)) {
      pen = false;
      continue;
    }

    path += `${pen ? 'L' : 'M'}${px(index).toFixed(2)} ${py(value).toFixed(2)}`;
    pen = true;
    last = index;
  }

  const nodes = [];
  const references = referencesOf(options);

  for (const reference of references) {
    const y = py(reference.value).toFixed(2);
    nodes.push(svg('line', { class: `sp-ref ${reference.kind ?? ''}`.trim(), x1: 0, x2: SPARK_WIDTH, y1: y, y2: y, 'vector-effect': 'non-scaling-stroke' }));
  }

  nodes.push(svg('path', { class: 'sp-line', d: path, 'vector-effect': 'non-scaling-stroke' }));

  if (last >= 0) {
    // A line of no length with round caps draws a round dot that the stretched drawing space does not distort.
    const x = px(last).toFixed(2);
    const y = py(column.y[last]).toFixed(2);
    nodes.push(
      svg('line', {
        class: 'sp-line',
        x1: x,
        x2: x,
        y1: y,
        y2: y,
        'stroke-width': 5,
        'stroke-linecap': 'round',
        'vector-effect': 'non-scaling-stroke',
      }),
    );
  }

  const newest = last >= 0 ? `, newest ${column.y[last].toPrecision(4)}` : '';

  const drawing = svg(
    'svg',
    { class: 'spark', role: 'img', viewBox: `0 0 ${SPARK_WIDTH} ${SPARK_HEIGHT}`, preserveAspectRatio: 'none', 'aria-label': `${name}${newest}`, style },
    nodes,
  );
  const named = references.filter((reference) => reference.label);

  if (named.length === 0) {
    return drawing;
  }

  return el('div', { class: 'spark-frame' }, drawing, el('div', { class: 'sp-names', 'aria-hidden': 'true' }, nameAtEnds(named, py)));
}

/** The reference lines a sparkline draws: `references`, and `reference` as an unnamed chance line. */
function referencesOf(options) {
  const list = (options.references ?? []).filter((reference) => isNumber(reference?.value));

  return isNumber(options.reference) ? [{ value: options.reference, kind: 'chance' }, ...list] : list;
}

/** The smallest distance, as a share of the drawing's height, between two names at the line ends. */
const NAME_GAP = 0.3;

/**
 * The names of the reference lines at the right end of the drawing, each at its line's height; names closer than
 * {@link NAME_GAP} are pushed apart (in order of height) so no two overlap, and kept inside the drawing.
 */
function nameAtEnds(references, py) {
  const placed = references.map((reference) => ({ reference, at: py(reference.value) / SPARK_HEIGHT })).sort((a, b) => a.at - b.at);

  for (let index = 1; index < placed.length; index += 1) {
    placed[index].at = Math.max(placed[index].at, placed[index - 1].at + NAME_GAP);
  }

  const overflow = placed.length ? Math.max(0, placed.at(-1).at - 1) : 0;

  return placed.map(({ reference, at }) =>
    el('span', { class: `sp-name ${reference.kind ?? ''}`.trim(), style: { top: `${(Math.min(1, Math.max(0, at - overflow)) * 100).toFixed(1)}%` }, title: reference.label, text: reference.label }),
  );
}

/** A progress bar of `done` out of `total` units; an unknown total draws a hatched bar and says so. */
export function progressBar(done, total, unit = 'unit') {
  const known = isNumber(total) && total > 0;
  const fraction = known ? Math.min(1, Math.max(0, done / total)) : 0;
  const words = known ? `${count(done)} of ${count(total)} ${unit}s` : `${count(done)} ${unit}s, total unknown`;

  return el(
    'div',
    {
      class: 'progress',
      role: 'progressbar',
      'aria-label': words,
      'aria-valuemin': 0,
      'aria-valuemax': known ? total : null,
      'aria-valuenow': known ? done : null,
      'aria-valuetext': words,
      dataset: { known: String(known) },
    },
    el('span', { style: { width: `${(fraction * 100).toFixed(2)}%` } }),
  );
}

/** One stat of a card's meta: a small label over its value, and `title` for the words a hover adds. */
function stat(label, value, title = '') {
  return el('span', { class: 'st-stat', title: title || null }, el('small', { text: label }), el('b', null, value));
}

/**
 * The meta of a card, the one statement of its progress, as a row of stats: units done of the total (the share done
 * in its title), the rate, the time left, the heartbeat's age, the device, and the attempt after the first.
 */
function metaNodes(row, now) {
  const age = isNumber(row.updated_unix_ms) ? (now - row.updated_unix_ms) / 1000 : null;
  const unit = row.unit || 'unit';
  const nodes = [
    isNumber(row.total)
      ? stat(`${unit}s`, [count(row.done), el('span', { class: 'st-of', text: ` / ${count(row.total)}` })], `${count(row.done)} of ${count(row.total)} ${unit}s (${Math.floor((100 * row.done) / Math.max(row.total, 1))}%)`)
      : stat(`${unit}s`, [count(row.done), el('span', { class: 'st-of', text: ' / ?' })], 'total unknown'),
    stat('rate', isNumber(row.rate) ? `${row.rate.toFixed(2)}/s` : 'unknown', `${unit}s a second`),
    stat('left', isNumber(row.eta_s) ? `~${duration(row.eta_s)}` : 'unknown', 'time left, estimated'),
    stat('heartbeat', age === null ? 'unknown' : `${duration(age)} ago`, 'the run last wrote its state'),
    stat('device', row.device || 'unknown', row.host ? `${row.device || 'device unknown'} on ${row.host}` : ''),
  ];

  if (isNumber(row.attempt) && row.attempt > 1) {
    nodes.push(stat('attempt', String(row.attempt), 'resumed after an earlier attempt'));
  }

  return nodes;
}

/** The card's selection score: a compact score bar, or words while there is none. */
function scoreNode(row, options) {
  return row.selection
    ? compactScoreBar(row.selection.metric, { source: row.selection.source, role: 'validation', onProvenance: options.onProvenance })
    : el('span', { class: 'muted', text: 'no validation score yet' });
}

/**
 * One live run's card, from a run row of the API (with its `source`). `options`: `spark` (a column of the run's
 * selection or loss values), `sparkName`, `nowUnixMs`, `href` (where the name links), `onProvenance`.
 *
 * The card keeps one shape: `card.update(row)` rewrites its state, progress, meta line and score in place, so a
 * heartbeat moves words and a bar, never the layout, and a focused control inside the card keeps its focus.
 */
export function liveStrip(row, options = {}) {
  if (!row || typeof row !== 'object' || !row.source) {
    refuse('live strip: the run row came without its source', options.strict);

    const refused = el('div', { class: 'strip' }, el('span', { class: 'refusal' }, icon('warning'), 'no source'));
    refused.update = () => {};

    return refused;
  }

  const href = options.href ?? `#/run/${encodeURIComponent(row.id ?? row.key)}`;
  const state = el('span', null, stateChip(row.state));
  const progress = el('div', null, progressBar(row.done, row.total, row.unit));
  const meta = el('div', { class: 'st-meta' }, metaNodes(row, options.nowUnixMs ?? Date.now()));
  const score = el('div', { class: 'st-score' }, scoreNode(row, options));
  const card = el(
    'article',
    { class: 'strip', 'aria-label': `${row.name}, ${row.state}` },
    el(
      'div',
      { class: 'st-top' },
      state,
      el('a', { class: 'st-name cut', href, title: row.name }, cutParts(row.name)),
      row.held_out ? roleChip('held_out', row.held_out) : null,
      row.scratch ? badge('scratch') : null,
    ),
    progress,
    meta,
    options.spark ? sparkline(options.spark, { name: options.sparkName ?? 'progress', token: '--role-model' }) : null,
    score,
  );
  let shown = { state: row.state, selection: JSON.stringify(row.selection ?? null) };

  card.update = (next, nowUnixMs = Date.now()) => {
    if (!next?.source) {
      return;
    }

    if (next.state !== shown.state) {
      state.replaceChildren(stateChip(next.state));
      card.setAttribute('aria-label', `${next.name}, ${next.state}`);
    }

    const bar = progress.firstChild;
    const fresh = progressBar(next.done, next.total, next.unit);

    for (const name of ['aria-label', 'aria-valuemax', 'aria-valuenow', 'aria-valuetext', 'data-known']) {
      const value = fresh.getAttribute(name);

      if (value === null) {
        bar.removeAttribute(name);
      } else if (bar.getAttribute(name) !== value) {
        bar.setAttribute(name, value);
      }
    }

    if (bar.firstChild.style.width !== fresh.firstChild.style.width) {
      bar.firstChild.style.width = fresh.firstChild.style.width;
    }

    patchChildren(meta, metaNodes(next, nowUnixMs));

    const selection = JSON.stringify(next.selection ?? null);

    if (selection !== shown.selection) {
      score.replaceChildren(scoreNode(next, options));
    }

    shown = { state: next.state, selection };
  };

  return card;
}
