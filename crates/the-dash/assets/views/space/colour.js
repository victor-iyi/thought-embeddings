// What the Space page colours its points by, and the legend that goes with it: classes (subject, task, stimulus,
// role, top-10 hit) each get a categorical colour and a toggle; numbers (word length, sentence length) get a
// sequential map and a colour bar. A class switched off is a colour with no alpha, so the GPU skips it.

import { categorical, lut, oklch, isDark } from '../../parts/gl/colormap.js';

/** The ways to colour, in the order the page offers them: value, words, and the column each reads. */
export const COLOUR_BY = [
  { value: 'subject', words: 'subject', column: 'subject', dict: 'subject' },
  { value: 'task', words: 'task', column: 'task', dict: 'task' },
  { value: 'stimulus', words: 'stimulus', column: 'content' },
  { value: 'chars', words: 'word length (characters)', column: 'chars', numeric: true },
  { value: 'n_words', words: 'sentence length (words)', column: 'n_words', numeric: true },
  { value: 'role', words: 'role', column: 'role', dict: 'role' },
  { value: 'hit', words: 'correct at top-10', column: 'hit' },
];

/** Classes past which the legend lists only the largest, and the rest as one line. */
export const LEGEND_CLASSES = 24;

/** The code a label column sends for "no value". */
const NO_CODE_16 = 0xffff;
const NO_CODE_32 = 0xffffffff;

/** The colour of a point whose class is unknown. */
function unknownColour() {
  return isDark() ? [0.42, 0.45, 0.52] : [0.62, 0.65, 0.7];
}

/** The hit codes the points read sends, by code: missed, hit, tied at the cut-off (a hit by chance among ties). */
export const HIT_WORDS = { 0: 'missed at top-10', 1: 'hit at top-10', 2: 'tied at top-10' };

/** The hit codes' words and colours: hit, missed, tied, not scored. */
function hitClasses() {
  return [
    { label: 'hit at top-10', rgb: oklch(isDark() ? 0.78 : 0.6, 0.15, 160) },
    { label: 'missed', rgb: oklch(isDark() ? 0.72 : 0.58, 0.18, 15) },
    { label: 'tied at top-10 (a hit by chance)', rgb: oklch(isDark() ? 0.8 : 0.66, 0.12, 85) },
    { label: 'not a scored query', rgb: unknownColour() },
  ];
}

/**
 * The colouring of `frame` (`{ header, columns }` from the points read) by `mode`, with the classes in `hidden`
 * switched off: `{ codes, colours, legend }`. `legend` is `{ kind: 'classes', items: [{ key, label, count, rgb,
 * shown }], rest }` or `{ kind: 'scale', colormap, low, high, unknown }`.
 */
export function colouring(frame, mode, hidden = new Set()) {
  const spec = COLOUR_BY.find((entry) => entry.value === mode) ?? COLOUR_BY[0];
  const column = frame.columns[spec.column];
  const n = frame.columns.row?.length ?? 0;

  if (!column) {
    return { codes: new Uint32Array(n), colours: [[...unknownColour(), 1]], classes: [], legend: { kind: 'classes', items: [], rest: 0 } };
  }

  if (spec.numeric) {
    return scaled(column, n);
  }

  // Classes: each distinct value, in rising order, is one code into the palette.
  const counts = new Map();

  for (let i = 0; i < n; i += 1) {
    counts.set(column[i], (counts.get(column[i]) ?? 0) + 1);
  }

  const values = [...counts.keys()].sort((a, b) => a - b);
  const index = new Map(values.map((value, i) => [value, i]));
  const dict = spec.dict ? (frame.header.dicts?.[spec.dict] ?? []) : null;
  const texts = new Map(frame.header.texts ?? []);
  const unknown = (value) => value === NO_CODE_16 || value === NO_CODE_32 || (spec.column === 'hit' && value === 255);
  const palette = spec.column === 'hit' ? null : categorical(values.length);
  const hits = hitClasses();

  const items = values.map((value, i) => {
    let label;
    let rgb;

    if (spec.column === 'hit') {
      const which = hits[{ 1: 0, 0: 1, 2: 2 }[value] ?? 3];
      [label, rgb] = [which.label, which.rgb];
    } else {
      label = unknown(value) ? 'unknown' : dict ? (dict[value] ?? `code ${value}`) : (texts.get(value) ?? `stimulus ${value}`);
      rgb = unknown(value) ? unknownColour() : palette[i];
    }

    return { key: value, label, count: counts.get(value), rgb, shown: !hidden.has(value) };
  });

  const codes = new Uint32Array(n);

  for (let i = 0; i < n; i += 1) {
    codes[i] = index.get(column[i]);
  }

  const colours = items.map((item) => [...item.rgb, item.shown ? 1 : 0]);
  const listed = [...items].sort((a, b) => b.count - a.count || a.key - b.key).slice(0, LEGEND_CLASSES);
  const order = spec.column === 'content' ? listed : items.filter((item) => listed.includes(item));

  return { codes, colours, classes: items, legend: { kind: 'classes', items: order, rest: items.length - order.length } };
}

/** A numeric column as 256 steps of the sequential map; zero (unknown) is its own grey code past them. */
function scaled(column, n) {
  let [low, high] = [Infinity, -Infinity];

  for (let i = 0; i < n; i += 1) {
    if (column[i] > 0) {
      low = Math.min(low, column[i]);
      high = Math.max(high, column[i]);
    }
  }

  if (!Number.isFinite(low)) {
    [low, high] = [0, 1];
  }

  const table = lut('viridis');
  const colours = [];

  for (let i = 0; i < 256; i += 1) {
    colours.push([table[i * 4] / 255, table[i * 4 + 1] / 255, table[i * 4 + 2] / 255, 1]);
  }

  colours.push([...unknownColour(), 1]);

  const codes = new Uint32Array(n);
  const span = high - low || 1;
  let unknown = 0;

  for (let i = 0; i < n; i += 1) {
    if (column[i] > 0) {
      codes[i] = Math.round(((column[i] - low) / span) * 255);
    } else {
      codes[i] = 256;
      unknown += 1;
    }
  }

  return { codes, colours, classes: [], legend: { kind: 'scale', colormap: 'viridis', low, high, unknown } };
}
