// The score bar, the component the page is built around. Its input is one Verdict metric exactly as the API sent it
// (value, interval, chance, p, basis, floors) and the source that names where it was read; there is no way to give it
// a bare number. It refuses to draw without `basis`, `chance` or `floors`, and without a source: development throws,
// production shows the refusal in the bar's place. `null`, which is how Verdict writes NaN, reads as "unknown" and is
// drawn as a gap, never as zero.

import { badge, provenanceChip, roleChip, sourceKey } from './chips.js';
import { count, el, ensureDefs, fixed, icon, isNumber, refuse, signed, svg } from './dom.js';
import { LOCKED, UNDECLARED, basisDetail, basisWords, floorWords, metricName } from './words.js';

export { basisWords, floorWords, metricName } from './words.js';

/** An interval as `[low, high]`, each bound or "unknown". */
function interval(range, digits) {
  return `[${fixed(range?.low, digits)}, ${fixed(range?.high, digits)}]`;
}

/** What is missing for a bar to draw `metric` with `options`, or `null` when nothing is. */
function missing(metric, options) {
  if (metric === null || typeof metric !== 'object' || Array.isArray(metric)) {
    return { words: 'basis missing', why: 'a score bar takes a whole Verdict metric, never a bare number' };
  }

  const absent = ['basis', 'chance', 'floors'].filter((field) => metric[field] === undefined);

  if (metric.basis === null) {
    absent.push('basis');
  }

  if (absent.length > 0 || !Array.isArray(metric.floors)) {
    return { words: 'basis missing', why: `the metric has no ${[...new Set(absent)].join(', ') || 'floors list'}` };
  }

  if (!options?.source || typeof options.source !== 'object') {
    return { words: 'no source', why: 'the metric came without the source it was read from' };
  }

  return null;
}

/** Why `metric` read at `source` cannot be drawn (`{ words, why }`), or `null`: the check every score mark makes. */
export function unusable(metric, source) {
  return missing(metric, { source });
}

/** The refusal shown in a bar's place, or thrown in development. */
function refusal(problem, options, compact) {
  refuse(`score bar: ${problem.why}`, options?.strict);

  const body = el('span', { class: 'refusal', title: problem.why, role: 'note' }, icon('warning'), problem.words);

  return compact ? el('span', { class: 'compact-bar' }, body) : el('figure', { class: 'scorebar' }, body);
}

/** The strongest floor with a known value, or `null`. */
export function strongestFloor(floors) {
  let strongest = null;

  for (const outcome of floors ?? []) {
    if (isNumber(outcome?.value) && (strongest === null || outcome.value > strongest.value)) {
      strongest = outcome;
    }
  }

  return strongest;
}

/**
 * `metric` against its strongest floor: `{ strongest, margin, cleared }`, the floor `null` when none has a value and
 * the margin (value minus that floor) `null` when either is unknown. Every page that says "over the floor" reads it here.
 */
export function marginOver(metric) {
  const strongest = strongestFloor(metric?.floors);
  const margin = strongest && isNumber(metric?.value) ? metric.value - strongest.value : null;

  return { strongest, margin, cleared: strongest?.cleared === true };
}

/** The caution badges `metric` and `options` call for; a full bar (`full`) shows Verdict's warning in its words. */
function badges(metric, options, full) {
  const found = [];
  const basis = metric.basis;
  const nonFinite = (basis?.queries?.non_finite ?? 0) + (basis?.non_finite_candidates ?? 0);

  if (basis?.model?.kind !== 'declared') {
    found.push(badge('undeclared', full ? UNDECLARED : null, UNDECLARED));
  }

  if (metric.floors.length === 0) {
    found.push(badge('floors_missing', null, 'no brain-free floor was computed for this score'));
  }

  if (basis?.presentation?.order === 'stimulus_and_position_locked') {
    found.push(badge('position_locked', LOCKED.words, LOCKED.title));
  }

  if (nonFinite > 0) {
    found.push(badge('warning', `${count(nonFinite)} non-finite rows`, 'queries and candidates dropped for NaN or infinite embeddings'));
  }

  if (options.unverified) {
    found.push(badge('unverified', null, 'the text encoder is pinned, not verified'));
  }

  if (options.scratch) {
    found.push(badge('scratch', null, 'a recipe outside the catalogue'));
  }

  return found;
}

/** The role a score is drawn in: `held_out` for the never-seen subject, otherwise the model's. */
function drawRole(options) {
  return options.role === 'held_out' ? 'held-out' : 'model';
}

/** Where `value` sits on the track, as a percentage of its width. */
function at(value) {
  return `${(Math.min(1, Math.max(0, value)) * 100).toFixed(3)}%`;
}

/**
 * A label of the track at `value`, in its row. The label is placed at the value and slid back by the same fraction of
 * its own width (the `--at` rule in the styles), so it starts at its tick at 0, ends at it at 1 and never leaves the
 * track, whatever the track's width.
 */
function trackLabel(value, text, className) {
  return el('span', { class: `sb-label ${className}`, style: { '--at': at(value) }, title: text, text });
}

/**
 * The track with its words: the range's ends beside the axis, chance named above it and the strongest floor below
 * it. Each row holds one label, so no two labels can meet.
 */
function plot(metric, track, digits) {
  const strongest = strongestFloor(metric.floors);
  const chance = isNumber(metric.chance) ? metric.chance : null;
  const above = el('div', { class: 'sb-labels', 'aria-hidden': 'true' }, trackLabel(chance ?? 0.5, chance === null ? 'chance unknown' : `chance ${fixed(chance, digits)}`, 'chance'));
  const below = el('div', { class: 'sb-labels', 'aria-hidden': 'true' }, strongest ? trackLabel(strongest.value, `${floorWords(strongest.floor)} ${fixed(strongest.value, digits)}`, 'floor') : null);

  return el(
    'div',
    { class: 'sb-plot' },
    el('span', { class: 'sb-end', 'aria-hidden': 'true', text: '0' }),
    el('div', { class: 'sb-inner' }, above, track, below),
    el('span', { class: 'sb-end', 'aria-hidden': 'true', text: '1' }),
  );
}

/** One floor's words, for its tick's tooltip and accessible name. */
function floorTip(outcome, digits) {
  const verdict = outcome.cleared === true ? 'cleared' : 'not cleared';
  const fit = outcome.fit?.kind === 'train_split' ? `; floor fitted on ${count(outcome.fit.rows)} readings` : '';

  return `${floorWords(outcome.floor)}: ${fixed(outcome.value, digits)}, score minus floor ${interval(outcome.difference, digits)}, ${verdict}${fit}`;
}

/** The marks of a track: the floor band and ticks, the chance tick, and the score with its interval. */
function marks(metric, geometry, digits, role) {
  const { axis, band, tick, dot, whisker, labels } = geometry;
  const nodes = [];
  const strongest = strongestFloor(metric.floors);
  const chance = isNumber(metric.chance) ? metric.chance : null;

  nodes.push(svg('line', { class: 'mark-axis', x1: '0%', x2: '100%', y1: axis, y2: axis }));

  if (strongest) {
    const low = Math.min(chance ?? strongest.value, strongest.value);
    const high = Math.max(chance ?? strongest.value, strongest.value);
    nodes.push(
      svg('rect', {
        class: 'mark-floor-band',
        x: at(low),
        width: `${(Math.max(0, high - low) * 100).toFixed(3)}%`,
        y: axis - band / 2,
        height: band,
      }),
    );
  }

  for (const outcome of metric.floors) {
    if (!isNumber(outcome?.value)) {
      continue;
    }

    const words = floorTip(outcome, digits);
    nodes.push(
      svg(
        'g',
        { tabindex: labels ? 0 : null, 'data-tip': words, 'aria-label': words, role: labels ? 'img' : null },
        svg('title', { text: words }),
        svg('rect', { class: 'mark-floor-hit', x: at(outcome.value), width: 10, transform: 'translate(-5 0)', y: axis - tick, height: tick * 2 }),
        svg('line', { class: 'mark-floor', x1: at(outcome.value), x2: at(outcome.value), y1: axis - tick * 0.7, y2: axis + tick * 0.7 }),
      ),
    );
  }

  if (chance !== null) {
    nodes.push(svg('line', { class: 'mark-chance', x1: at(chance), x2: at(chance), y1: axis - tick, y2: axis + tick }));
  }

  const score = svg('g', { class: `role-${role}` });

  if (isNumber(metric.ci?.low) && isNumber(metric.ci?.high)) {
    score.append(svg('line', { class: 'mark-whisker', x1: at(metric.ci.low), x2: at(metric.ci.high), y1: axis, y2: axis }));

    for (const end of [metric.ci.low, metric.ci.high]) {
      score.append(svg('line', { class: 'mark-whisker', x1: at(end), x2: at(end), y1: axis - whisker, y2: axis + whisker }));
    }
  }

  if (isNumber(metric.value)) {
    score.append(svg('circle', { class: 'mark-dot', cx: at(metric.value), cy: axis, r: dot }));
  }

  nodes.push(score);

  return nodes;
}

/** The sentence a screen reader hears for a bar. */
function summary(metric, name, options) {
  const { strongest, margin, cleared } = marginOver(metric);
  const role = options.role === 'held_out' ? 'held out, ' : '';
  const parts = [
    `${name.label}, ${role}${fixed(metric.value, name.digits)}`,
    `interval ${fixed(metric.ci?.low, name.digits)} to ${fixed(metric.ci?.high, name.digits)}`,
    `chance ${fixed(metric.chance, name.digits)}`,
  ];

  if (strongest) {
    parts.push(`${signed(margin, name.digits)} over ${floorWords(strongest.floor)}, ${cleared ? 'cleared' : 'not cleared'}`);
  } else {
    parts.push('no floor');
  }

  return parts.join('; ');
}

/** The read-out to the right of the track: value, interval, margin over the strongest floor, count, provenance. */
function readout(metric, name, options) {
  const { strongest, margin, cleared } = marginOver(metric);
  const first = [
    el('span', { class: 'sb-value', text: fixed(metric.value, name.digits) }),
    el('span', { class: 'sb-ci', title: `${Math.round((metric.ci?.level ?? 0.95) * 100)}% interval`, text: interval(metric.ci, name.digits) }),
  ];
  const second = [];

  if (name.id === 'top' && isNumber(metric.value) && isNumber(metric.basis?.denominator)) {
    // A top-K value is hits over the denominator, so the count is exact.
    const hits = Math.round(metric.value * metric.basis.denominator);
    first.push(el('span', { class: 'sb-count', text: `${count(hits)} of ${count(metric.basis.denominator)}` }));
  }

  first.push(provenanceChip(options.scorecard ?? sourceKey(options.source), options.onProvenance));

  if (margin !== null) {
    second.push(
      el(
        'span',
        { class: 'sb-margin', dataset: { cleared: String(cleared) }, title: floorTip(strongest, name.digits) },
        icon(cleared ? 'check' : 'cross'),
        `${signed(margin, name.digits)} over ${floorWords(strongest.floor)}, ${cleared ? 'cleared' : 'not cleared'}`,
      ),
    );
  } else {
    second.push(el('span', { class: 'sb-margin', text: strongest ? 'value unknown' : 'no floor to compare' }));
  }

  if (metric.floors.length > 1) {
    const clearedCount = metric.floors.filter((outcome) => outcome.cleared === true).length;
    second.push(el('span', { class: 'sb-floors', text: `${clearedCount} of ${metric.floors.length} floors cleared` }));
  }

  return el('div', { class: 'sb-read' }, el('div', { class: 'sb-line' }, first), el('div', { class: 'sb-line' }, second));
}

/** Shows a tooltip for the floor tick under the pointer or the focus, inside the bar. */
function wireTips(figure, track) {
  const tip = el('div', { class: 'sb-tip', hidden: true, role: 'tooltip' });
  figure.append(tip);

  const show = (event) => {
    const target = event.target.closest?.('[data-tip]');

    if (!target) {
      return;
    }

    const box = target.getBoundingClientRect();
    const frame = figure.getBoundingClientRect();
    tip.textContent = target.dataset.tip;
    tip.hidden = false;
    const left = Math.min(Math.max(0, box.left - frame.left - 40), Math.max(0, frame.width - tip.offsetWidth));
    tip.style.left = `${left}px`;
    tip.style.top = `${box.bottom - frame.top + 6}px`;
  };
  const hide = () => {
    tip.hidden = true;
  };

  track.addEventListener('pointerover', show);
  track.addEventListener('focusin', show);
  track.addEventListener('pointerout', hide);
  track.addEventListener('focusout', hide);
}

/**
 * The full score bar of one Verdict metric.
 *
 * `options`: `source` (required: where the metric was read), `scorecard` (the key the provenance chip names; else the
 * source's artifact), `role` (`validation` or `held_out`), `label`, `scratch`, `unverified`, `onProvenance`,
 * and `strict` (throw on a refusal whatever the page's mode).
 */
export function scoreBar(metric, options = {}) {
  const problem = missing(metric, options);

  if (problem) {
    return refusal(problem, options, false);
  }

  ensureDefs();
  const name = metricName(metric.name);
  const role = drawRole(options);
  const head = el(
    'div',
    { class: 'sb-head' },
    el('span', { class: 'sb-name', text: name.label }),
    options.role ? roleChip(options.role) : null,
    options.label ? el('span', { text: options.label }) : null,
    isNumber(metric.p) ? el('span', { title: 'exact binomial probability at the chance level', text: `p ${metric.p.toExponential(1)}` }) : null,
  );
  const track = svg(
    'svg',
    { class: 'sb-track', role: 'img', 'aria-label': summary(metric, name, options) },
    marks(metric, { axis: 15, band: 14, tick: 11, dot: 5.5, whisker: 5, labels: true }, name.digits, role),
  );
  const basis = el('p', { class: 'sb-basis', title: basisDetail(metric.basis), text: basisWords(metric.basis).join(' · ') });
  const figure = el(
    'figure',
    { class: 'scorebar', role: 'group', 'aria-label': `${name.label} score` },
    head,
    el('div', { class: 'sb-row' }, plot(metric, track, name.digits), readout(metric, name, options)),
    basis,
    el('div', { class: 'sb-badges' }, badges(metric, options, true)),
  );

  wireTips(figure, track);

  return figure;
}

/**
 * The compact score bar for tables and cards: a small track with the dot, its interval, the chance tick and the floor
 * band, then the value. Same input and the same refusals as {@link scoreBar}; `options.chip` false leaves out the
 * provenance chip when the row already shows one.
 */
export function compactScoreBar(metric, options = {}) {
  const problem = missing(metric, options);

  if (problem) {
    return refusal(problem, options, true);
  }

  ensureDefs();
  const name = metricName(metric.name);
  const role = drawRole(options);
  const strongest = strongestFloor(metric.floors);
  const words = summary(metric, name, options);
  const flags = badges(metric, options, false).map((node) => node.textContent);
  const title = `${words}\n${basisWords(metric.basis).join(' · ')}${flags.length ? `\n${flags.join('; ')}` : ''}`;
  let mark = 'no floor';

  if (!isNumber(metric.value)) {
    mark = 'unknown';
  } else if (strongest) {
    mark = strongest.cleared ? 'cleared' : 'not cleared';
  }

  return el(
    'span',
    { class: 'compact-bar', title, role: 'group', 'aria-label': words },
    svg('svg', { 'aria-hidden': 'true' }, marks(metric, { axis: 9, band: 9, tick: 7, dot: 3.5, whisker: 3, labels: false }, name.digits, role)),
    el('span', { class: 'cb-value', text: fixed(metric.value, name.digits) }),
    el('span', { class: 'cb-mark', text: flags.length ? `${mark} · ${flags.length} flag${flags.length > 1 ? 's' : ''}` : mark }),
    options.chip === false ? null : provenanceChip(options.scorecard ?? sourceKey(options.source), options.onProvenance),
  );
}
