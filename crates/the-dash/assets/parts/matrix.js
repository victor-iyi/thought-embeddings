// A Matrix cell: the seeds of one arm on one fold. It encodes "clears the floor" by fill pattern, and how far by one
// teal ramp: solid when every seed clears its strongest floor (darker for a larger margin), teal hatching when some do,
// grey hatching when none does, a dashed outline when nothing is known yet. There is no diverging scale; each seed is
// its own dot, so a difference inside the seed spread is never drawn as one number.

import { stateChip } from './chips.js';
import { marginOver, unusable } from './scorebar.js';
import { el, fixed, icon, isNumber, refuse, signed, svg } from './dom.js';

/** Steps of the teal ramp. */
const RAMP_STEPS = 5;

/** Each seed's reading: value, strongest floor, margin over it, whether it is cleared, and the row it came from. */
function seeds(cells, strict) {
  const read = [];

  for (const cell of cells) {
    if (!cell?.metric) {
      continue;
    }

    const problem = unusable(cell.metric, cell.source);

    if (problem) {
      refuse(`matrix cell: seed ${cell.seed}: ${problem.why}`, strict);
      continue;
    }

    const value = isNumber(cell.metric.value) ? cell.metric.value : null;
    read.push({ cell, value, ...marginOver(cell.metric) });
  }

  return read;
}

/** The ramp step for `margin` against the matrix's largest margin `scale`. */
function step(margin, scale) {
  if (!isNumber(margin) || !isNumber(scale) || scale <= 0) {
    return 1;
  }

  return Math.min(RAMP_STEPS, Math.max(1, Math.ceil((margin / scale) * RAMP_STEPS)));
}

/** The middle of `values` (the lower middle for an even count), which a cell shades by; never a new statistic shown. */
function middle(values) {
  const sorted = [...values].sort((a, b) => a - b);

  return sorted[Math.floor((sorted.length - 1) / 2)];
}

/**
 * One cell from the matrix reply's rows for one arm and fold (`{ arm, seed, held_out, run, state, metric, source }`
 * each). `options`: `range` (`[low, high]` for the seed dots), `scale` (the matrix's largest margin over a floor),
 * `onOpen(cells)`, `digits`, `strict`.
 */
export function matrixCell(cells, options = {}) {
  const digits = options.digits ?? 3;
  const read = seeds(cells, options.strict);
  const known = read.filter((seed) => seed.value !== null);
  const [low, high] = options.range ?? [0, 1];
  const span = Math.max(high - low, 1e-12);
  const label = `${cells[0]?.arm ?? 'arm'} on ${cells[0]?.held_out ?? 'fold'}`;

  let fill = 'unknown';
  let value = 'unknown';
  let note = '';
  let ramp = '';

  if (known.length > 0) {
    const cleared = known.filter((seed) => seed.cleared).length;
    fill = cleared === known.length ? 'solid' : cleared > 0 ? 'mixed' : 'none';
    const values = known.map((seed) => seed.value);
    const least = Math.min(...values);
    const most = Math.max(...values);
    value = known.length === 1 ? fixed(least, digits) : `${fixed(least, digits)}–${fixed(most, digits)}`;
    note = `${known.length} seed${known.length > 1 ? 's' : ''}, ${cleared} clear${cleared === 1 ? 's' : ''} the floor`;

    const margins = known.filter((seed) => seed.cleared && isNumber(seed.margin)).map((seed) => seed.margin);
    ramp = margins.length > 0 ? `mx-ramp-${step(middle(margins), options.scale)}` : 'mx-ramp-2';
  } else {
    const states = cells.map((cell) => cell?.state).filter(Boolean);
    note = states.length > 0 ? '' : 'no run';
  }

  const dots = known.map((seed) => {
    const x = `${(((Math.min(high, Math.max(low, seed.value)) - low) / span) * 100).toFixed(2)}%`;
    const words = `seed ${seed.cell.seed}: ${fixed(seed.value, digits)}, ${signed(seed.margin, digits)} over the strongest floor, ${seed.cleared ? 'cleared' : 'not cleared'}`;

    return svg('circle', { class: 'mx-seed', cx: x, cy: 7, r: 3.5, dataset: { cleared: String(seed.cleared) } }, svg('title', { text: words }));
  });

  const words = known.length
    ? `${label}: ${value}, ${note}`
    : `${label}: unknown${cells.length ? `, ${cells.map((cell) => `seed ${cell.seed} ${cell.state}`).join(', ')}` : ''}`;

  const body = [
    el('span', { class: 'mx-value', text: value }),
    known.length
      ? svg('svg', { class: 'mx-seeds', 'aria-hidden': 'true' }, svg('line', { class: 'mx-track', x1: '0%', x2: '100%', y1: 7, y2: 7 }), dots)
      : el('span', { class: 'row' }, [...new Set(cells.map((cell) => cell?.state).filter(Boolean))].map(stateChip)),
    el('span', { class: 'mx-note' }, fill === 'none' ? [icon('cross', 'icon'), ' '] : null, note),
  ];

  const attributes = {
    class: `mx-cell ${ramp}`.trim(),
    dataset: { fill },
    'aria-label': words,
    title: words,
  };

  if (options.onOpen) {
    return el('button', { ...attributes, type: 'button', onclick: () => options.onOpen(cells) }, body);
  }

  return el('div', { ...attributes, role: 'img' }, body);
}

/** The key that explains the cell fills. */
export function matrixKey() {
  const sample = (fill, ramp, words) =>
    el('span', { class: 'row' }, el('span', { class: `mx-cell ${ramp}`, dataset: { fill }, 'aria-hidden': 'true' }), words);

  return el(
    'div',
    { class: 'mx-key', role: 'note' },
    sample('solid', 'mx-ramp-2', 'every seed clears its strongest floor'),
    sample('solid', 'mx-ramp-5', 'stronger fill: a larger margin'),
    sample('mixed', 'mx-ramp-3', 'some seeds clear it'),
    sample('none', '', 'no seed clears it'),
    sample('unknown', '', 'not known yet'),
    el('span', null, 'Dots: one per seed; hollow when it does not clear.'),
  );
}

/** The largest margin over a floor among `rows` (the matrix reply's cells), for `options.scale`. */
export function largestMargin(rows) {
  let largest = null;

  for (const row of rows) {
    const { margin, cleared } = marginOver(row?.metric);

    if (cleared && margin !== null) {
      largest = largest === null ? margin : Math.max(largest, margin);
    }
  }

  return largest;
}
