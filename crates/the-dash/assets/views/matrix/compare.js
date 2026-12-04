// The Matrix page's comparisons of arms. The slope chart puts the arms side by side on one axis and joins each fold's
// seed across them, so whether one arm sits above another in every fold reads from the slope of the lines; a hover
// lifts one fold. The forest plot is Verdict's own summary per arm and seed, drawn: the folds' range as a thin bar,
// mean ± sd as a thick one, the mean as a dot, chance as a dashed line through every row, and the folds where top-1
// is significant as pips. Both draw only numbers the API sent; neither computes a statistic.

import { el, fixed, icon, isNumber, svg } from '../../parts/dom.js';
import { metricName, unusable } from '../../parts/scorebar.js';
import { SERIES_STYLE, swatch } from '../../parts/series.js';

/** The slope chart's size, in its own units. */
const [SLOPE_W, SLOPE_H, SLOPE_PAD] = [640, 280, 28];

/** Where `value` falls on `range`, from 0 to 1. */
function at(value, [low, high]) {
  return Math.min(1, Math.max(0, (value - low) / Math.max(high - low, 1e-12)));
}

/** The arms' token, by their order in the plan. */
function tokenOf(arms, arm) {
  return SERIES_STYLE[arms.indexOf(arm) % SERIES_STYLE.length].token;
}

/** Each fold's seeds across the arms: one line per fold and seed, through each arm's finished value. */
export function slopeChart(cells, range, chance) {
  const arms = [...new Set(cells.map((cell) => cell.arm))];
  const folds = [...new Set(cells.map((cell) => cell.held_out))].sort();
  const usable = cells.filter((cell) => cell.state === 'finished' && isNumber(cell.metric?.value) && !unusable(cell.metric, cell.source));
  const x = (index) => SLOPE_PAD + 40 + (index * (SLOPE_W - 2 * SLOPE_PAD - 80)) / Math.max(1, arms.length - 1);
  const y = (value) => SLOPE_H - SLOPE_PAD - at(value, range) * (SLOPE_H - 2 * SLOPE_PAD);
  const figure = svg('svg', { class: 'mc-slope', viewBox: `0 0 ${SLOPE_W} ${SLOPE_H}`, role: 'img', 'aria-label': `Each fold's seeds joined across ${arms.join(', ')}` });

  // The axis: three ticks over the shared range, and chance when it falls on it.
  for (const tick of [range[0], (range[0] + range[1]) / 2, range[1]]) {
    figure.append(svg('line', { class: 'mc-grid', x1: SLOPE_PAD + 20, x2: SLOPE_W - SLOPE_PAD, y1: y(tick), y2: y(tick) }), svg('text', { class: 'mc-tick', x: SLOPE_PAD + 14, y: y(tick) + 4, 'text-anchor': 'end', text: fixed(tick) }));
  }

  if (isNumber(chance) && chance >= range[0] && chance <= range[1]) {
    figure.append(svg('line', { class: 'mc-chance', x1: SLOPE_PAD + 20, x2: SLOPE_W - SLOPE_PAD, y1: y(chance), y2: y(chance) }), svg('text', { class: 'mc-chance-word', x: SLOPE_W - SLOPE_PAD, y: y(chance) - 5, 'text-anchor': 'end', text: `chance ${fixed(chance)}` }));
  }

  arms.forEach((arm, index) => {
    figure.append(svg('line', { class: 'mc-arm-rule', x1: x(index), x2: x(index), y1: SLOPE_PAD - 6, y2: SLOPE_H - SLOPE_PAD + 6 }), svg('text', { class: 'mc-arm', x: x(index), y: SLOPE_H - 6, 'text-anchor': 'middle', fill: `var(${tokenOf(arms, arm)})`, text: arm }));
  });

  for (const fold of folds) {
    const group = svg('g', { class: 'mc-fold', tabindex: 0 }, svg('title', { text: fold }));
    const seeds = [...new Set(usable.filter((cell) => cell.held_out === fold).map((cell) => cell.seed))].sort((a, b) => a - b);

    for (const seed of seeds) {
      const points = arms.map((arm, index) => {
        const cell = usable.find((entry) => entry.arm === arm && entry.held_out === fold && entry.seed === seed);

        return cell ? { index, cell } : null;
      });
      const drawn = points.filter(Boolean);
      const d = drawn.map(({ index, cell }, i) => `${i === 0 ? 'M' : 'L'}${x(index).toFixed(1)} ${y(cell.metric.value).toFixed(1)}`).join('');

      if (drawn.length > 1) {
        group.append(svg('path', { class: 'mc-line', d }));
      }

      for (const { index, cell } of drawn) {
        group.append(svg('circle', { class: 'mc-dot', cx: x(index), cy: y(cell.metric.value), r: 4, fill: `var(${tokenOf(arms, cell.arm)})` }, svg('title', { text: `${cell.arm} · ${fold} · seed ${seed}: ${fixed(cell.metric.value)}` })));
      }

      const last = drawn.at(-1);

      if (last && seed === seeds[0]) {
        group.append(svg('text', { class: 'mc-fold-word', x: x(last.index) + 9, y: y(last.cell.metric.value) + 4, text: fold }));
      }
    }

    figure.append(group);
  }

  return el('figure', { class: 'mc-slope-wrap' }, figure, el('figcaption', { class: 'mc-caption' }, el('span', { text: '↗ one line per fold and seed' }), el('span', { text: 'hover a line to lift its fold' })));
}

/** Verdict's summary as a forest plot: a row per arm and seed on one axis, chance through every row. */
export function forestPlot(groups, arms, metric) {
  const spreadOf = (summary) => summary?.spreads?.find((entry) => metricName(entry.name).label === metric);
  const rows = arms.flatMap((arm) => groups.filter((group) => group.arm === arm).map((group) => ({ arm, group, spread: spreadOf(group.summary) })));

  // Seeds with nothing to draw fold into one row per arm, so a plan still running does not fill the plot with blanks.
  const blank = new Map();

  for (const row of rows.filter((entry) => !entry.spread)) {
    blank.set(row.arm, [...(blank.get(row.arm) ?? []), row.group]);
  }
  const known = rows.filter((row) => row.spread);

  if (rows.length === 0) {
    return el('p', { class: 'muted small mc-wait' }, icon('hourglass'), 'no held-out summary yet');
  }

  const values = known.flatMap(({ spread }) => [spread.min, spread.max, spread.chance]).filter(isNumber);
  const low = values.length ? Math.min(...values) : 0;
  const high = values.length ? Math.max(...values) : 1;
  const pad = Math.max((high - low) * 0.08, 0.005);
  const range = [Math.max(0, low - pad), Math.min(1, high + pad)];
  const chance = known.find(({ spread }) => isNumber(spread.chance))?.spread.chance;
  const left = (value) => `${(at(value, range) * 100).toFixed(2)}%`;

  const drawRow = ({ arm, group, spread }) => {
    const summary = group.summary;
    const missing = group.missing ?? [];
    const token = tokenOf(arms, arm);

    return el(
      'div',
      { class: 'mc-forest-row', role: 'row', style: { '--tone': `var(${token})` } },
      el('span', { role: 'rowheader', class: 'mc-who' }, swatch(SERIES_STYLE[arms.indexOf(arm) % SERIES_STYLE.length]), el('b', { text: arm }), el('span', { class: 'muted', text: `s${group.seed}` }), missing.length > 0 ? el('span', { class: 'mc-missing', title: missing.map((entry) => `${entry.held_out}: ${entry.reason}`).join('; ') }, icon('warning'), String(missing.length)) : null),
      el(
        'span',
        { role: 'cell', class: 'mc-track', title: spread ? `${metric}: mean ${fixed(spread.mean)}, sd ${fixed(spread.sd)}, range ${fixed(spread.min)} to ${fixed(spread.max)} over ${spread.folds} folds; chance ${fixed(spread.chance)}` : `${metric}: not in the summary` },
        isNumber(chance) ? el('i', { class: 'mc-track-chance', style: { left: left(chance) } }) : null,
        spread ? el('i', { class: 'mc-range', style: { left: left(spread.min), width: `calc(${left(spread.max)} - ${left(spread.min)})` } }) : null,
        spread ? el('i', { class: 'mc-sd', style: { left: left(spread.mean - spread.sd), width: `calc(${left(spread.mean + spread.sd)} - ${left(spread.mean - spread.sd)})` } }) : null,
        spread ? el('i', { class: 'mc-mean', style: { left: left(spread.mean) } }) : el('span', { class: 'muted small', text: summary ? 'not in the summary' : 'no report of this gallery' }),
      ),
      el('span', { role: 'cell', class: 'mc-num' }, spread ? [el('b', { text: fixed(spread.mean) }), el('span', { class: 'muted', text: ` ± ${fixed(spread.sd)}` })] : '—'),
      el(
        'span',
        { role: 'cell', class: 'mc-pips', title: summary ? `top-1 significant in ${summary.top1_significant} of ${summary.folds} folds; above chance in ${summary.top1_above_chance}` : '' },
        summary ? Array.from({ length: summary.folds ?? 0 }, (_, i) => el('i', { dataset: { on: String(i < (summary.top1_significant ?? 0)) } })) : null,
        summary ? el('span', { class: 'mc-pips-n', text: `${summary.top1_significant}/${summary.folds}` }) : null,
      ),
    );
  };

  return el(
    'div',
    { class: 'mc-forest', role: 'table', 'aria-label': `Verdict's summary of ${metric} per arm and seed` },
    el('div', { class: 'mc-forest-row mc-forest-head', role: 'row' }, el('span', { role: 'columnheader', text: 'arm · seed' }), el('span', { role: 'columnheader', class: 'mc-axis' }, el('span', { text: fixed(range[0]) }), el('span', { text: fixed(range[1]) })), el('span', { role: 'columnheader', text: 'mean ± sd' }), el('span', { role: 'columnheader', text: 'top-1 sig.' })),
    arms.flatMap((arm) => [
      ...rows.filter((row) => row.arm === arm && row.spread).map(drawRow),
      blank.has(arm)
        ? el(
            'div',
            { class: 'mc-forest-row is-blank', role: 'row', style: { '--tone': `var(${tokenOf(arms, arm)})` } },
            el('span', { role: 'rowheader', class: 'mc-who' }, swatch(SERIES_STYLE[arms.indexOf(arm) % SERIES_STYLE.length]), el('b', { text: arm }), el('span', { class: 'muted', text: blank.get(arm).length === 1 ? `s${blank.get(arm)[0].seed}` : `${blank.get(arm).length} seeds` })),
            el('span', { role: 'cell', class: 'mc-blank', title: blank.get(arm).map((group) => `seed ${group.seed}: ${group.summary ? `${metric} not in the summary` : 'no fold has a report of this gallery'}`).join('; ') }, icon('hourglass'), 'no report of this gallery yet'),
            el('span', { role: 'cell' }),
            el('span', { role: 'cell' }),
          )
        : null,
    ]),
    el('div', { class: 'mc-forest-key' },
 el('span', null, el('i', { class: 'mc-key-range' }), 'range over folds'), el('span', null, el('i', { class: 'mc-key-sd' }), 'mean ± sd'), el('span', null, el('i', { class: 'mc-key-mean' }), 'mean'), isNumber(chance) ? el('span', null, el('i', { class: 'mc-key-chance' }), `chance ${fixed(chance)}`) : null, el('span', null, el('i', { class: 'mc-key-pip' }), 'fold with significant top-1')),
  );
}
