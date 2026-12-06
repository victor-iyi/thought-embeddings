// The five properties a thought embedding must meet, drawn rather than written: a tally of their statuses, then one
// card each with its glyph and status, its number on a scale with its interval and chance (and how many times chance
// it is), the floors it was held against as a heat grid of cleared and not cleared, its basis as chips, and its note.
// Status is always a word and a glyph as well as a colour.

import { el, fixed, icon, isNumber, pathIcon, svg } from '../../parts/dom.js';

/** Each status's words, glyph and order in the tally. */
const STATUS = {
  pass: { word: 'pass', glyph: 'check', rank: 0 },
  fail: { word: 'fail', glyph: 'cross', rank: 1 },
  needs: { word: 'needs another run', glyph: 'hourglass', rank: 2 },
  untestable: { word: 'untestable', glyph: 'slashed', rank: 3 },
};

/** Each property's glyph, by the first word of its name. */
const GLYPHS = {
  subject: 'M5.5 7a2.2 2.2 0 1 0 0-4.4a2.2 2.2 0 0 0 0 4.4zM1.5 13.5c0-2.4 1.8-4 4-4s4 1.6 4 4M10.8 7.2a2 2 0 1 0 0-4M11.5 9.6c1.8.3 3 1.8 3 3.9',
  compositionality: 'M2 9h5v5H2zM9 9h5v5H9zM5.5 2h5v5h-5z',
  device: 'M4 4h8v8H4zM6 1.5V4M10 1.5V4M6 12v2.5M10 12v2.5M1.5 6H4M1.5 10H4M12 6h2.5M12 10h2.5',
  decodability: 'M2.5 3.5h11M2.5 6.5h11M2.5 9.5h7M2.5 12.5h5',
  falsifiability: 'M6 1.5h4M6.5 1.5v4.2L2.8 12.4c-.5.9.1 2.1 1.2 2.1h8c1.1 0 1.7-1.2 1.2-2.1L9.5 5.7V1.5M4.5 10h7',
};

/** A floor in a note: `name on gallery: value (cleared)` or `(not cleared)`. */
const FLOOR = /^(.+?) on (\S+): (-?[\d.]+(?:e-?\d+)?) \((cleared|not cleared)\)$/;

/** The glyph of a property. */
function glyphOf(name) {
  const first = String(name).toLowerCase().split(/\s+/)[0];
  const d = GLYPHS[first] ?? GLYPHS.falsifiability;

  return pathIcon({ d, fill: 'none', stroke: 'currentColor', 'stroke-width': 1.4, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, 'pp-icon');
}

/** `ci` as `[low, high]` words. */
function interval(ci) {
  return ci && isNumber(ci.low) && isNumber(ci.high) ? `[${fixed(ci.low, 3)}, ${fixed(ci.high, 3)}]${isNumber(ci.level) ? ` ${Math.round(ci.level * 100)}%` : ''}` : '';
}

/** The smallest of 1, 2, 2.5 and 5 times a power of ten at or above `value`. */
function niceAbove(value) {
  const power = 10 ** Math.floor(Math.log10(Math.max(value, 1e-9)));

  return [1, 2, 2.5, 5, 10].map((step) => step * power).find((step) => step >= value) ?? 10 * power;
}

/** The number on its scale: the interval as a band, chance as a dashed tick, the value as a dot. */
function scale(property) {
  const values = [property.value, property.ci?.high, property.chance].filter(isNumber);
  const top = Math.min(1, niceAbove(Math.max(...values) * 1.12));
  const [width, height, pad] = [300, 34, 6];
  const x = (v) => pad + (Math.min(top, Math.max(0, v)) / top) * (width - 2 * pad);
  const words = [`value ${fixed(property.value, 3)}`, property.ci ? `interval ${interval(property.ci)}` : '', isNumber(property.chance) ? `chance ${fixed(property.chance, 3)}` : ''].filter(Boolean).join('; ');
  const figure = svg('svg', { class: 'pp-scale', viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': words }, svg('title', { text: words }));

  figure.append(svg('rect', { class: 'pp-track', x: pad, y: 11, width: width - 2 * pad, height: 6, rx: 3 }));
  figure.append(svg('rect', { class: 'pp-fill', x: pad, y: 11, width: Math.max(0, x(property.value) - pad), height: 6, rx: 3 }));

  if (property.ci && isNumber(property.ci.low) && isNumber(property.ci.high)) {
    figure.append(svg('rect', { class: 'pp-band', x: x(property.ci.low), y: 6, width: Math.max(2, x(property.ci.high) - x(property.ci.low)), height: 16, rx: 4 }));
  }

  if (isNumber(property.chance)) {
    figure.append(svg('line', { class: 'pp-chance', x1: x(property.chance), x2: x(property.chance), y1: 3, y2: 25 }));
  }

  figure.append(svg('circle', { class: 'pp-dot', cx: x(property.value), cy: 14, r: 5.5 }));

  for (const tick of [0, top / 2, top]) {
    figure.append(svg('text', { class: 'pp-tick', x: x(tick), y: height - 1, 'text-anchor': tick === 0 ? 'start' : tick === top ? 'end' : 'middle', text: fixed(tick, top < 0.1 ? 3 : 2) }));
  }

  return figure;
}

/** The floors a note names, as a grid of floors by gallery, or `null` when the note is not a list of floors. */
function floorsOf(note) {
  const parts = String(note ?? '').split('; ').map((part) => part.trim()).filter(Boolean);
  const read = parts.map((part) => part.match(FLOOR));

  if (parts.length < 2 || read.some((match) => !match)) {
    return null;
  }

  const floors = [...new Set(read.map((match) => match[1]))];
  const galleries = [...new Set(read.map((match) => match[2]))];
  const cells = new Map(read.map((match) => [`${match[1]}\u0000${match[2]}`, { value: Number(match[3]), cleared: match[4] === 'cleared' }]));

  return { floors, galleries, cells, cleared: read.filter((match) => match[4] === 'cleared').length, total: read.length };
}

/** The floors' heat grid: a row per floor, a column per gallery, each cell cleared or not, shaded by the floor's value. */
function floorGrid(grid) {
  const most = Math.max(1e-9, ...[...grid.cells.values()].map((cell) => cell.value));

  return el(
    'div',
    { class: 'pp-floors' },
    el('div', { class: 'pp-floors-head' }, el('span', { text: 'Floors held against' }), el('span', { class: 'pp-floors-tally' }, el('b', { text: String(grid.cleared) }), ` of ${grid.total} cleared`)),
    el(
      'div',
      { class: 'pp-grid', role: 'table', 'aria-label': 'Floors by gallery, cleared or not', style: { 'grid-template-columns': `minmax(0, 1fr) repeat(${grid.galleries.length}, minmax(52px, 72px))` } },
      el('span', { role: 'columnheader' }),
      grid.galleries.map((gallery) => el('span', { role: 'columnheader', class: 'pp-grid-col', text: gallery })),
      grid.floors.flatMap((floor) => [
        el('span', { role: 'rowheader', class: 'pp-grid-row', title: floor, text: floor }),
        ...grid.galleries.map((gallery) => {
          const cell = grid.cells.get(`${floor}\u0000${gallery}`);

          if (!cell) {
            return el('span', { role: 'cell', class: 'pp-cell', dataset: { state: 'none' }, title: `${floor} on ${gallery}: not run` });
          }

          const words = `${floor} on ${gallery}: ${fixed(cell.value, 4)}, ${cell.cleared ? 'cleared' : 'not cleared'}`;

          return el(
            'span',
            { role: 'cell', class: 'pp-cell', dataset: { state: cell.cleared ? 'cleared' : 'held' }, style: { '--heat': (0.25 + 0.75 * (cell.value / most)).toFixed(3) }, title: words, 'aria-label': words },
            icon(cell.cleared ? 'check' : 'cross', 'pp-cell-icon'),
            fixed(cell.value, 3),
          );
        }),
      ]),
    ),
  );
}

/** The basis as chips: each `;`-separated clause one chip. */
function basisChips(basis) {
  const parts = String(basis ?? '').split(';').map((part) => part.trim()).filter(Boolean);

  return parts.length > 0 ? el('div', { class: 'pp-basis' }, parts.map((part) => el('span', { class: 'pp-chip', text: part }))) : null;
}

/** One property's card. */
function propertyCard(property, role, roleWords) {
  const status = STATUS[property.status] ?? { word: String(property.status), glyph: 'question' };
  const hasNumber = isNumber(property.value);
  const floors = floorsOf(property.note);
  const lift = hasNumber && isNumber(property.chance) && property.chance > 0 ? property.value / property.chance : null;

  return el(
    'article',
    { class: 'pp-card', tabindex: 0, dataset: { status: property.status }, 'aria-label': `${property.name}: ${status.word}` },
    el(
      'header',
      { class: 'pp-head' },
      el('span', { class: 'pp-glyph' }, glyphOf(property.name)),
      el('span', { class: 'pp-name', text: property.name }),
      el('span', { class: 'pp-status' }, icon(status.glyph), status.word),
    ),
    hasNumber
      ? el(
          'div',
          { class: 'pp-number' },
          el('div', { class: 'pp-figures' }, el('span', { class: 'pp-value', text: fixed(property.value, 3) }), property.ci ? el('span', { class: 'pp-ci mono', text: interval(property.ci) }) : null, lift ? el('span', { class: 'pp-lift', title: `the value over chance (${fixed(property.chance, 4)})`, text: `${lift >= 10 ? lift.toFixed(0) : lift.toFixed(1)}× chance` }) : null),
          scale(property),
        )
      : null,
    property.measure && property.measure !== 'none' ? el('p', { class: 'pp-measure' }, el('span', { class: 'pp-label', text: 'measure' }), property.measure) : null,
    floors ? floorGrid(floors) : null,
    basisChips(property.basis || roleWords(role)),
    property.note && !floors ? el('p', { class: 'pp-note' }, icon(property.status === 'untestable' || property.status === 'needs' ? 'info' : 'dot', 'pp-note-icon'), el('span', { text: property.note })) : null,
  );
}

/** The tally of statuses: one segment per property in its status colour, then the counts in words. */
function tally(properties) {
  const sorted = [...properties].sort((a, b) => (STATUS[a.status]?.rank ?? 9) - (STATUS[b.status]?.rank ?? 9));
  const counts = Object.entries(STATUS).map(([key, status]) => [status, properties.filter((property) => property.status === key).length]).filter(([, n]) => n > 0);

  return el(
    'div',
    { class: 'pp-tally' },
    el('div', { class: 'pp-tally-bar', role: 'img', 'aria-label': counts.map(([status, n]) => `${n} ${status.word}`).join(', ') }, sorted.map((property) => el('span', { dataset: { status: property.status }, title: `${property.name}: ${STATUS[property.status]?.word ?? property.status}` }, glyphOf(property.name)))),
    el('div', { class: 'pp-tally-words' }, counts.map(([status, n]) => el('span', { class: 'pp-tally-count' }, icon(status.glyph), el('b', { text: String(n) }), status.word))),
  );
}

/** The tally and the cards of `properties`. */
export function propertiesView(properties, role, roleWords) {
  return el('div', { class: 'pp' }, tally(properties), el('div', { class: 'pp-list', role: 'list', 'aria-label': 'Properties' }, properties.map((property) => el('div', { role: 'listitem' }, propertyCard(property, role, roleWords)))));
}
