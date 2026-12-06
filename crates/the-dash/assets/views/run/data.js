// What the Run page's tabs read from one run's data (its open file, record card, journal lines and report), and the
// small pieces of layout they share.

import { el } from '../../parts/dom.js';
import { metricName } from '../../parts/scorebar.js';
import { written } from '../common.js';

/** `value` and everything under it as `[path, value]` pairs, objects walked, arrays and scalars kept whole. */
export function flatten(value, prefix = '', out = []) {
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    for (const [name, inner] of Object.entries(value)) {
      flatten(inner, prefix ? `${prefix}.${name}` : name, out);
    }
  } else if (prefix) {
    out.push([prefix, value]);
  }

  return out;
}

/** The fields of `value`, each by its path, as a quiet list under the heading `caption`; a line when it holds none. */
export function facts(caption, value) {
  const rows = flatten(value);

  if (rows.length === 0) {
    return el('p', { class: 'muted small', text: `${caption}: not recorded.` });
  }

  return el(
    'div',
    { class: 'facts', role: 'group', 'aria-label': caption },
    el('h3', { text: caption }),
    rows.map(([path, inner]) => fact(path, written(inner))),
  );
}

/** A panel titled `title`, holding `children`; `wide` spans the grid. */
export function panel(title, children, wide) {
  return el('section', { class: 'panel', style: wide ? { 'grid-column': '1 / -1' } : null, 'aria-label': title }, el('header', null, el('h2', { text: title })), children);
}

/** The one line that answers a panel's question, before its detail. */
export function answer(...children) {
  return el('p', { class: 'answer' }, children);
}

/** A label and its value on one row: the labels of a panel line up in one column, the values in the next. */
export function fact(label, value) {
  return el('div', { class: 'fact' }, el('span', { class: 'fact-label', text: label }), el('span', { class: 'fact-value' }, value));
}

/** What the run opened with: the live folder's open file, else the journal's newest `open` line. */
export function openOf(data) {
  return data.open ?? data.events.findLast((row) => row.line.k === 'open')?.line ?? null;
}

/** The subjects of each role, from the open file or the record's card. */
export function foldOf(data) {
  const fold = openOf(data)?.fold ?? data.card?.fold ?? {};

  return { train: fold.train ?? [], validation: fold.validation ?? [], held_out: fold.held_out ?? (data.row.held_out ? [data.row.held_out] : []) };
}

/** The run's keyed recipe and exec table: from the record's card, the open file, or the stream's `open` line. */
export function recipeOf(data) {
  const opened = openOf(data);

  return { recipe: data.card?.recipe ?? opened?.recipe ?? null, exec: opened?.exec ?? data.card?.exec ?? null };
}

/** The text encoder's card: the open file's, the record card's, or the report's notes. */
export function textOf(data) {
  return openOf(data)?.text ?? data.card?.text ?? data.report?.notes?.parity ?? null;
}

/** The metric the run's selection rule names: the record's, else the recipe's; `null` when neither says. */
export function preferredMetric(data) {
  return data.row.selection?.metric?.name ?? recipeOf(data).recipe?.selection?.metric ?? null;
}

/** The metric the selection rule reads: the record's, else the newest selection line's, else rank percentile. */
export function selectionName(data) {
  return data.row.selection?.metric?.name ?? data.trail.at(-1)?.metric?.name ?? { metric: 'rank_percentile' };
}

/** The metric of `card` named like `name`, else its first. */
export function metricOf(card, name) {
  const label = metricName(name).label;

  return card?.metrics?.find((metric) => metricName(metric.name).label === label) ?? card?.metrics?.[0] ?? null;
}

/** The base arm's run of the same experiment, dataset, fold and seed, if the store knows one. */
function baseOf(data, context) {
  const { row } = data;

  return [...context.stream.runs.values()].find(
    (other) => other.key !== row.key && other.arm === 'base' && other.experiment === row.experiment && other.dataset === row.dataset && other.held_out === row.held_out && other.seed === row.seed,
  );
}

/** The recipe paths at which this run differs from its base arm's run, from the API's diff; `null` without a base. */
export async function difference(data, context) {
  if (data.diff !== undefined) {
    return data.diff;
  }

  const base = baseOf(data, context);
  data.diff = null;

  if (base) {
    const reply = await context.api.get(`diff?runs=${encodeURIComponent(base.key)},${encodeURIComponent(data.row.key)}`);
    data.diff = { base, rows: reply.rows ?? [], runs: context.api.sourcedItems(reply.runs, 'compared run').kept };
  }

  return data.diff;
}
