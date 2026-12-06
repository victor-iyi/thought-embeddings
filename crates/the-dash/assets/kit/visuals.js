// The kit's visual components, each drawn from synthetic data made here: empty states and loading placeholders, the
// point cloud, the head and its flat map, stacked waveforms, a spectrogram, the store's treemap, and the lens report's
// property cards and probe chart. Every value is a function of a fixed seed, so the kit looks the same on every load.

import { el, emptyState, goTo, onTheme, skeleton } from '../parts/dom.js';
import { categorical } from '../parts/gl/colormap.js';
import { drawWave } from '../parts/wave.js';
import { spectrogramFigure } from '../parts/spectrogram.js';
import { treemap } from '../parts/treemap.js';
import { mountTopomap } from '../parts/topomap.js';
import { probesPanel, propertyCards } from '../views/space/report.js';

/** What the figures drawn last left listening (theme listeners, scenes): undone before the kit draws them again. */
const cleanups = [];

/** Keeps `undo` to run when the figures are drawn again. */
function keep(undo) {
  cleanups.push(undo);
}

/** A deterministic generator, so each figure is the same on every load. */
function generator(seed) {
  let state = seed;

  return () => (state = (state * 1103515245 + 12345) % 2147483648) / 2147483648;
}

/** `count` electrode positions on a golden-angle spiral over the upper half of the unit sphere, z up, +y front. */
function spiral(count) {
  const golden = Math.PI * (3 - Math.sqrt(5));

  return Array.from({ length: count }, (_, i) => {
    const z = 1 - (i + 0.5) / count;
    const r = Math.sqrt(1 - z * z);

    return [r * Math.cos(golden * i), r * Math.sin(golden * i), z];
  });
}

/** Empty states with their next step, a failure, and a loading placeholder. */
function states() {
  return el(
    'div',
    { class: 'grid two' },
    emptyState({ title: 'No runs yet', body: 'A run appears here as soon as it starts; train one from Operate.', actions: [goTo('Train a run', '#')] }),
    emptyState({ title: 'This run could not be read', body: 'run 3f2a… names segment 4, which the store does not hold', glyph: 'cross', role: 'alert', mono: true }),
    el('section', { class: 'panel', 'aria-label': 'Loading' }, el('header', null, el('h3', { text: 'Loading placeholder' })), skeleton({ label: 'Loading an example' })),
  );
}

/** A cloud of 3,000 points in six clusters, coloured by cluster. */
async function cloud() {
  const stage = el('div', { class: 'gl-stage', style: { height: '360px', 'border-radius': 'var(--radius)', border: '1px solid var(--rule)' } });
  const random = generator(11);
  const centres = Array.from({ length: 6 }, (_, k) => [Math.cos(k), Math.sin(k * 1.7), Math.cos(k * 2.3)].map((v) => v * 2));
  const n = 3000;
  const positions = new Float32Array(n * 3);
  const codes = new Uint32Array(n);

  for (let i = 0; i < n; i += 1) {
    const k = i % 6;
    codes[i] = k;
    positions.set(centres[k].map((c) => c + (random() + random() + random() - 1.5) * 0.7), i * 3);
  }

  const { hasWebGl2 } = await import('../parts/gl/context.js');

  if (!hasWebGl2()) {
    return el('p', { class: 'muted', text: 'This browser has no WebGL2: the Space page shows its points as a table.' });
  }

  const { mountPoints } = await import('../parts/gl/points.js');
  const scene = mountPoints(stage, { positions, codes, colours: categorical(6), label: 'Synthetic points in six clusters' });
  keep(onTheme(() => scene.setColours(categorical(6))));
  keep(() => scene.destroy());

  return stage;
}

/** A head and its flat map over 64 electrodes, one smooth value per electrode. */
async function heads() {
  const positions = spiral(64);
  const values = positions.map(([x, y, z]) => Math.sin(2 * x) + 0.8 * y + 0.4 * z);
  const names = positions.map((_, i) => `E${i + 1}`);
  const options = { positions, values, names, colormap: 'diverging', format: (v) => v.toFixed(2), label: 'Synthetic values over a 64-electrode cap' };
  const box = (child) => el('div', { style: { 'min-width': '0' } }, child);
  // The head sizes its own stage and colour bar; the flat map fills the height it is given.
  const [solid, flat] = [el('div'), el('div', { style: { height: '340px' } })];
  const { hasWebGl2 } = await import('../parts/gl/context.js');

  if (hasWebGl2()) {
    const { mountHead } = await import('../parts/gl/head.js');
    requestAnimationFrame(() => keep(mountHead(solid, options).destroy));
  } else {
    solid.append(el('p', { class: 'muted', text: 'No WebGL2: the flat map stands in.' }));
  }

  requestAnimationFrame(() => keep(mountTopomap(flat, { ...options, colormap: 'viridis' }).destroy));

  return el('div', { class: 'grid two' }, box(solid), box(flat));
}

/** Eight channels of ten seconds as min and max per column, one channel marked bad, with a gap. */
function waves() {
  const random = generator(5);
  const [count, columns] = [8, 600];
  const scale = 40 / 32767;
  const [min, max] = [new Int16Array(count * columns), new Int16Array(count * columns)];

  for (let k = 0; k < count; k += 1) {
    for (let i = 0; i < columns; i += 1) {
      const t = i / 60;
      const centre = 12 * Math.sin(2 * Math.PI * (k % 3 === 0 ? 10 : 6) * t + k) + 6 * Math.sin(0.6 * t + k);
      const spread = 2 + 3 * random();
      const gap = i >= 400 && i < 430;
      min[k * columns + i] = gap ? -32768 : Math.round((centre - spread) / scale);
      max[k * columns + i] = gap ? -32768 : Math.round((centre + spread) / scale);
    }
  }

  const header = {
    t0: 0,
    t1: 10,
    mode: 'minmax',
    columns,
    rows: 5000,
    gaps: [{ from: 6.67, to: 7.17 }],
    channels: Array.from({ length: count }, (_, k) => ({ name: k === 7 ? 'EOG' : `E${k + 1}`, kind: k === 7 ? 'eog' : 'eeg', unit: 'microvolt', symbol: 'µV', status: k === 5 ? 'bad' : 'good', scale, offset: 0 })),
  };
  const canvas = el('canvas', { role: 'img', 'aria-label': 'Synthetic waveforms of eight channels' });
  const host = el('div', { style: { 'min-width': '0' } }, canvas);
  const draw = () => drawWave(canvas, { header, columns: { min, max } }, { width: Math.max(320, host.clientWidth || 720), row: 22 });

  requestAnimationFrame(draw);
  keep(onTheme(draw));

  return host;
}

/** One channel's spectrogram: an alpha band that waxes and wanes over a 1/f background. */
function spectrogram() {
  const [px, bins] = [480, 129];
  const image = new Uint8Array(px * bins);
  const random = generator(9);

  for (let x = 0; x < px; x += 1) {
    const alpha = 0.5 + 0.5 * Math.sin(x / 40);

    for (let b = 0; b < bins; b += 1) {
      const hz = b * (250 / 128);
      const db = -10 * Math.log10(1 + hz) + 18 * alpha * Math.exp(-(((hz - 10) / 2) ** 2)) + 3 * random();
      image[x * bins + b] = Math.max(1, Math.min(255, Math.round(((db + 25) / 45) * 254 + 1)));
    }
  }

  const header = { t0: 0, t1: 60, px, bins, bin_hz: 250 / 128, nfft: 256, hop: 64, db: [-25, 20], unit: 'µV²/Hz', missing: 0, channel: { name: 'E1' } };
  const host = el('div', { style: { 'min-width': '0' } });
  const draw = () => host.replaceChildren(spectrogramFigure({ header, columns: { image } }, { width: Math.max(320, host.clientWidth || 720), height: 200, maxHz: 40 }));

  requestAnimationFrame(draw);
  keep(onTheme(draw));

  return host;
}

/** A store's artifacts by kind, sized by bytes. */
function sizes() {
  const groups = [
    ['ir.recording', [9.1e9, 8.7e9, 8.2e9, 7.9e9]],
    ['train.embeddings', [1.2e9, 0.9e9, 0.4e9]],
    ['view.epochs', [2.4e9, 1.1e9]],
    ['runs.segment', [3e8, 2e8, 1.5e8, 1e8, 5e7]],
    ['lens.projection', [2e7, 1e7]],
  ].map(([name, items]) => ({ name, value: items.reduce((a, b) => a + b, 0), items: items.map((value, i) => ({ name: `${name} #${i + 1}`, value, title: `${name} #${i + 1}: ${(value / 1e9).toFixed(2)} GB` })) }));

  return treemap(groups, { width: 720, height: 280, label: 'Synthetic store sizes by kind', format: (v) => `${(v / 1e9).toFixed(2)} GB` });
}

/** A lens report: the five properties in each status, and three probes against chance and their floors. */
function report() {
  const interval = (low, high) => ({ low, high, level: 0.95, method: 'bootstrap' });
  const synthetic = {
    role: 'test',
    properties: [
      { name: 'decodability', status: 'pass', measure: 'top-10, text gallery', value: 0.231, ci: interval(0.204, 0.259), chance: 0.1, basis: 'test rows, 1,512 queries', note: 'clears the length, position and frequency floors' },
      { name: 'subject invariance', status: 'fail', measure: 'subject probe, balanced accuracy', value: 0.41, ci: interval(0.37, 0.45), chance: 0.083, basis: 'test rows of a hold_out_groups run', note: 'readers stay apart: the probe finds who read' },
      { name: 'compositionality', status: 'untestable', measure: '', basis: '', note: 'untestable on this data: needs a balanced-order corpus' },
      { name: 'device agnosticism', status: 'untestable', measure: '', basis: '', note: 'untestable: one device in the data' },
      { name: 'falsifiability', status: 'needs', measure: 'arms run', value: null, basis: '3 of 5 arms', note: 'eog_only and window_3s are not run yet' },
    ],
    probes: [
      { target: 'subject', metric: 'balanced_accuracy', value: 0.41, ci: interval(0.37, 0.45), chance: 0.083, p_permutation: 0.001, floor_value: 0.09, grouped_by: 'stimulus', rows: 1512 },
      { target: 'word_length', metric: 'r2', value: 0.18, ci: interval(0.12, 0.23), chance: 0, p_permutation: 0.001, floor_value: 0.21, grouped_by: 'word_type', rows: 1512 },
      { target: 'frequency_band', metric: 'balanced_accuracy', value: 0.38, ci: interval(0.33, 0.43), chance: 0.25, p_permutation: 0.01, floor_value: 0.31, grouped_by: 'word_type', rows: 1512 },
    ],
  };

  return el('div', { class: 'stack' }, propertyCards(synthetic), probesPanel(synthetic));
}

/** Appends the visual sections to the kit through `section(title, words, ...body)`. */
export async function visuals(section) {
  cleanups.splice(0).forEach((undo) => undo());
  section('Empty states and loading', 'An empty page says why and what to do next, with the button that does it; a failure says what went wrong; a panel still loading holds its shape and shimmers (still, under reduced motion).', states());
  section('Point cloud', "A run's space in three dimensions: drag to turn, scroll to zoom, hover to name a point, click to pick it, Shift-drag to lasso.", await cloud());
  section('Head and flat map', 'One value per electrode on a dome by spherical splines (left), and the flat map the page falls back to (right); the nose is the front.', await heads());
  section('Waveforms', 'Stacked channels, each column its minimum to maximum, a bad channel greyed, a recorded pause shaded, the EOG channel in its own colour.', waves());
  section('Spectrogram', "One channel's power in dB through a perceptual colormap, low frequencies at the bottom, the colour bar under it.", spectrogram());
  section('Store treemap', 'Artifacts by kind, sized by bytes; boxes compare by area, and each opens what it stands for.', el('div', { class: 'panel' }, sizes()));
  section('Properties and probes', "A lens report's five property cards, each status in words and a glyph, and its probes against chance and their brain-free floors.", report());
}
