// The Matrix page's drawings. The heat matrix: a row per fold, a column per arm, each cell shaded on one viridis
// scale from its lowest seed's colour to its highest (the seed spread drawn, never one number for it), its range
// written, its seeds as dots with the strongest floor as a tick, and a glyph for how many seeds clear that floor; the
// fold's strongest floor sits in the last column on the same scale, so a cell darker than its floor reads at a glance.
// The run mosaic: every run of the plan as a square in its state's colour. The arm strips: each arm's finished seeds
// on one axis with chance. The Verdict cards: Verdict's own summary per arm and seed, as the API sends it.

import { count, el, fixed, icon, isNumber, svg } from '../../parts/dom.js';
import { heatColour, heatLegend } from '../../parts/heatmap.js';
import { floorWords, marginOver, metricName, unusable } from '../../parts/scorebar.js';
import { SERIES_STYLE, swatch } from '../../parts/series.js';

/** Where viridis turns light enough that dark ink reads on it. */
const LIGHT_FROM = 0.58;

/** Where `value` falls on `range`, from 0 to 1. */
function at(value, [low, high]) {
  return Math.min(1, Math.max(0, (value - low) / Math.max(high - low, 1e-12)));
}

/** The seeds of a cell that are finished with a usable number, each with its margin over its strongest floor. */
function scored(seeds) {
  return seeds.filter((seed) => seed.state === 'finished' && isNumber(seed.metric?.value) && !unusable(seed.metric, seed.source)).map((seed) => ({ seed, value: seed.metric.value, ...marginOver(seed.metric) }));
}

/** One heat cell: a finished cell shaded across its seeds' values, or the states of an unfinished one. */
function heatCell(arm, fold, seeds, range, onOpen) {
  const read = seeds.every((seed) => seed.state === 'finished') ? scored(seeds) : [];
  const open = () => onOpen(seeds);

  if (read.length === 0) {
    const states = seeds.map((seed) => seed.state ?? 'unknown');
    const words = `${arm} on ${fold}: ${states.length ? states.map((state, i) => `seed ${seeds[i].seed} ${state}`).join(', ') : 'no run'}`;

    return el(
      'button',
      { type: 'button', class: 'mh-cell', dataset: { fill: 'unknown' }, title: words, 'aria-label': words, onclick: seeds.length ? open : null, disabled: seeds.length === 0 },
      el('span', { class: 'mh-states' }, states.map((state) => el('i', { class: 'mh-state', dataset: { state } }))),
      el('span', { class: 'mh-note', text: states.length ? `${states.filter((state) => state === 'finished').length} of ${states.length} finished` : 'no run' }),
    );
  }

  const values = read.map((entry) => entry.value);
  const cleared = read.filter((entry) => entry.cleared).length;
  const fill = cleared === read.length ? 'all' : cleared > 0 ? 'some' : 'none';
  const [low, high] = [Math.min(...values), Math.max(...values)];
  const t = at((low + high) / 2, range);
  const text = fixed(low) === fixed(high) ? fixed(low) : `${fixed(low)}–${fixed(high)}`;
  const words = `${arm} on ${fold}: ${text}; ${read.length} seed${read.length > 1 ? 's' : ''}, ${cleared} clear${cleared === 1 ? 's' : ''} the strongest floor`;
  const floors = [...new Map(read.filter((entry) => entry.strongest).map((entry) => [entry.strongest.value, entry.strongest])).values()];

  return el(
    'button',
    { type: 'button', class: 'mh-cell', dataset: { fill, ink: t >= LIGHT_FROM ? 'dark' : 'light' }, style: { '--heat': `linear-gradient(100deg, ${heatColour(low, range)}, ${heatColour(high, range)})` }, title: words, 'aria-label': words, onclick: open },
    el('span', { class: 'mh-value', text }),
    el(
      'span',
      { class: 'mh-seedrow' },
      svg(
        'svg',
        { class: 'mh-seeds', viewBox: '0 0 100 12', preserveAspectRatio: 'none', 'aria-hidden': 'true' },
        svg('line', { class: 'mh-track', x1: 0, x2: 100, y1: 6, y2: 6 }),
        floors.map((floor) => svg('line', { class: 'mh-floor', x1: at(floor.value, range) * 100, x2: at(floor.value, range) * 100, y1: 0, y2: 12 })),
      ),
      el('span', { class: 'mh-dots', 'aria-hidden': 'true' }, read.map((entry) => el('i', { dataset: { cleared: String(entry.cleared) }, style: { left: `${(at(entry.value, range) * 100).toFixed(2)}%` } }))),
    ),
    el('span', { class: 'mh-glyph', title: fill === 'all' ? 'every seed clears its strongest floor' : fill === 'some' ? 'some seeds clear it' : 'no seed clears it' }, icon(fill === 'all' ? 'check' : fill === 'some' ? 'ellipsis' : 'cross')),
  );
}

/** The fold's strongest floor among its cells, on the same scale as the cells. */
function floorCell(cells, range) {
  const floors = cells.flatMap((cell) => {
    const { strongest } = marginOver(cell.metric);

    return strongest ? [strongest] : [];
  });

  if (floors.length === 0) {
    return el('span', { class: 'mh-floorcell', dataset: { fill: 'unknown' }, text: 'not known yet' });
  }

  const top = floors.reduce((best, floor) => (floor.value > best.value ? floor : best));

  return el('span', { class: 'mh-floorcell', style: { '--heat': heatColour(top.value, range) }, dataset: { ink: at(top.value, range) >= LIGHT_FROM ? 'dark' : 'light' }, title: `strongest floor: ${floorWords(top.floor)} ${fixed(top.value)}` }, el('b', { text: fixed(top.value) }), el('span', { text: floorWords(top.floor) }));
}

/** The heat matrix of `cells` over `range`; `onOpen(seeds)` opens a cell's runs. */
export function heatMatrix(cells, range, chance, onOpen) {
  const arms = [...new Set(cells.map((cell) => cell.arm))];
  const folds = [...new Set(cells.map((cell) => cell.held_out))].sort();
  const of = (arm, fold) => cells.filter((cell) => cell.arm === arm && cell.held_out === fold).sort((a, b) => a.seed - b.seed);

  return el(
    'div',
    { class: 'mh-wrap' },
    el(
      'div',
      { class: 'mh-grid', role: 'table', 'aria-label': 'Folds by arms', style: { 'grid-template-columns': `minmax(72px, max-content) repeat(${arms.length}, minmax(132px, 1fr)) minmax(120px, 0.8fr)` } },
      el('span', { role: 'columnheader', class: 'mh-head mh-corner', text: 'held out' }),
      arms.map((arm, index) => el('span', { role: 'columnheader', class: 'mh-head' }, swatch(SERIES_STYLE[index % SERIES_STYLE.length]), el('b', { text: arm }))),
      el('span', { role: 'columnheader', class: 'mh-head mh-muted', text: 'strongest floor' }),
      folds.flatMap((fold) => [
        el('span', { role: 'rowheader', class: 'mh-fold' }, el('b', { text: fold })),
        ...arms.map((arm) => heatCell(arm, fold, of(arm, fold), range, onOpen)),
        floorCell(cells.filter((cell) => cell.held_out === fold && cell.state === 'finished'), range),
      ]),
    ),
    el('div', { class: 'mh-key' }, heatLegend(range, 'viridis', `colour: the seeds' values, lowest to highest${isNumber(chance) ? `; chance ${fixed(chance)}` : ''}`), el('span', { class: 'mh-key-glyphs' }, el('span', null, icon('check'), 'every seed clears its floor'), el('span', null, icon('ellipsis'), 'some do'), el('span', null, icon('cross'), 'none does'), el('span', null, el('i', { class: 'mh-key-tick' }), 'strongest floor'))),
  );
}

/** The run mosaic: a row per fold, a square per arm and seed in its run's state; a square opens its run. */
export function runMosaic(cells, navigate) {
  const arms = [...new Set(cells.map((cell) => cell.arm))];
  const seeds = [...new Set(cells.map((cell) => cell.seed))].sort((a, b) => a - b);
  const folds = [...new Set(cells.map((cell) => cell.held_out))].sort();
  const find = (arm, fold, seed) => cells.find((cell) => cell.arm === arm && cell.held_out === fold && cell.seed === seed);
  const states = cells.reduce((map, cell) => map.set(cell.state, (map.get(cell.state) ?? 0) + 1), new Map());

  return el(
    'div',
    { class: 'mh-mosaic' },
    el(
      'div',
      { class: 'mh-mosaic-grid', role: 'img', 'aria-label': [...states].map(([state, n]) => `${n} ${state}`).join(', '), style: { 'grid-template-columns': `auto repeat(${arms.length}, auto)` } },
      el('span'),
      arms.map((arm, index) => el('span', { class: 'mh-mosaic-arm' }, swatch(SERIES_STYLE[index % SERIES_STYLE.length]), arm)),
      folds.flatMap((fold) => [
        el('span', { class: 'mh-mosaic-fold', text: fold }),
        ...arms.map((arm) =>
          el(
            'span',
            { class: 'mh-mosaic-group' },
            seeds.map((seed) => {
              const cell = find(arm, fold, seed);

              return el('button', { type: 'button', class: 'mh-run', dataset: { state: cell?.state ?? 'none' }, title: cell ? `${arm} · ${fold} · seed ${seed}: ${cell.state}` : `${arm} · ${fold} · seed ${seed}: no run`, disabled: !cell, onclick: () => cell && navigate(`#/run/${encodeURIComponent(cell.run)}`) });
            }),
          ),
        ),
      ]),
    ),
    el('ul', { class: 'mh-mosaic-key' }, [...states].sort((a, b) => b[1] - a[1]).map(([state, n]) => el('li', null, el('i', { class: 'mh-run', dataset: { state } }), el('b', { text: count(n) }), state))),
  );
}

/** Each arm's finished seed values on one axis, with chance; a dot per run, its fold in its title. */
export function armStrips(cells, range, chance) {
  const arms = [...new Set(cells.map((cell) => cell.arm))];
  const x = (value) => 2 + at(value, range) * 96;

  return el(
    'div',
    { class: 'mh-strips' },
    arms.map((arm, index) => {
      const read = cells.filter((cell) => cell.arm === arm && cell.state === 'finished' && isNumber(cell.metric?.value));
      const style = SERIES_STYLE[index % SERIES_STYLE.length];

      return el(
        'div',
        { class: 'mh-strip' },
        el('span', { class: 'mh-strip-name' }, swatch(style), el('b', { text: arm }), el('span', { class: 'muted', text: `${read.length} runs` })),
        svg(
          'svg',
          { class: 'mh-strip-axis', viewBox: '0 0 100 24', preserveAspectRatio: 'none', role: 'img', 'aria-label': `${arm}: ${read.map((cell) => fixed(cell.metric.value)).join(', ') || 'no finished run'}` },
          svg('line', { class: 'mh-strip-track', x1: 2, x2: 98, y1: 12, y2: 12 }),
          isNumber(chance) && chance >= range[0] && chance <= range[1] ? svg('line', { class: 'mh-strip-chance', x1: x(chance), x2: x(chance), y1: 2, y2: 22 }) : null,
        ),
        el('span', { class: 'mh-strip-dots' }, read.map((cell) => el('i', { style: { left: `${x(cell.metric.value)}%`, top: `${30 + ((cell.seed * 37) % 40)}%`, background: `var(${style.token ?? `--series-${index + 1}`})` }, title: `${cell.held_out} seed ${cell.seed}: ${fixed(cell.metric.value)}` }))),
      );
    }),
    el('div', { class: 'mh-strip-scale' }, el('span', { text: fixed(range[0]) }), isNumber(chance) ? el('span', { class: 'muted', text: chance < range[0] ? `chance ${fixed(chance)} is below the axis` : chance > range[1] ? `chance ${fixed(chance)} is above the axis` : `dashed: chance ${fixed(chance)}` }) : el('span'), el('span', { text: fixed(range[1]) })),
  );
}

/** Verdict's summary for one arm: a card per seed with its spread on the matrix's axis and its significant folds. */
export function verdictCards(groups, arms, metric, range) {
  const spreadOf = (summary) => summary?.spreads?.find((entry) => metricName(entry.name).label === metric);

  return el(
    'div',
    { class: 'mh-verdicts' },
    arms.map((arm, index) => {
      const mine = groups.filter((group) => group.arm === arm);

      return el(
        'article',
        { class: 'mh-verdict' },
        el('header', { class: 'mh-verdict-head' }, swatch(SERIES_STYLE[index % SERIES_STYLE.length]), el('b', { text: arm })),
        mine.length === 0
          ? el('p', { class: 'muted small', text: 'no summary' })
          : mine.map((group) => {
              const summary = group.summary;
              const spread = spreadOf(summary);
              const missing = group.missing ?? [];

              return el(
                'div',
                { class: 'mh-seed' },
                el('span', { class: 'mh-seed-name', text: `seed ${group.seed}` }),
                !summary
                  ? el('span', { class: 'muted small', text: 'no fold has a report of this gallery' })
                  : [
                      spread
                        ? el(
                            'div',
                            { class: 'mh-spread', title: `${metric}: mean ${fixed(spread.mean)}, sd ${fixed(spread.sd)}, range ${fixed(spread.min)} to ${fixed(spread.max)} over ${spread.folds} folds; chance ${fixed(spread.chance)}` },
                            el('span', { class: 'mh-spread-mean' }, el('b', { text: fixed(spread.mean) }), el('span', { class: 'muted', text: ` ± ${fixed(spread.sd)} sd` })),
                            el('span', { class: 'mh-spread-bar' }, el('i', { class: 'mh-spread-range', style: { left: `${at(spread.min, range) * 100}%`, width: `${Math.max(0.5, (at(spread.max, range) - at(spread.min, range)) * 100)}%` } }), el('i', { class: 'mh-spread-dot', style: { left: `${at(spread.mean, range) * 100}%` } })),
                          )
                        : el('span', { class: 'muted small', text: `${metric}: not in the summary` }),
                      el(
                        'span',
                        { class: 'mh-pips', title: `top-1 significant in ${summary.top1_significant} of ${summary.folds} folds; above chance in ${summary.top1_above_chance}` },
                        Array.from({ length: summary.folds ?? 0 }, (_, i) => el('i', { dataset: { on: String(i < (summary.top1_significant ?? 0)) } })),
                        el('span', { class: 'muted small', text: `top-1 significant in ${summary.top1_significant} of ${summary.folds}` }),
                      ),
                    ],
                missing.length > 0 ? el('span', { class: 'muted small', text: `${missing.length} fold${missing.length === 1 ? '' : 's'} missing: ${missing.map((entry) => `${entry.held_out} (${entry.reason})`).join('; ')}` }) : null,
              );
            }),
      );
    }),
  );
}
