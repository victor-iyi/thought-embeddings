// Stacked waveforms on a canvas, from a `wave` read: one row per channel, its name and kind in a left gutter, each
// column drawn from its minimum to its maximum (so a spike survives any zoom) or, for exact samples, a line through
// them. Channels that share a unit share one amplitude scale, shown as a bar; a gap is shaded, a join is a dashed rule.

import { colour, faded } from './dom.js';

/** The `i16` a wave read sends for a column with no sample. */
export const MISSING = -32768;

/** The gutter, in CSS pixels, that holds the channel names. */
export const GUTTER = 92;

/** The colour token of each channel kind, so EEG, MEG and gaze read apart at a glance. */
const KIND_TOKENS = {
  eeg: '--series-1',
  meg_mag: '--series-2',
  meg_grad: '--series-7',
  ieeg: '--series-3',
  eog: '--series-5',
  gaze_x: '--series-6',
  gaze_y: '--series-4',
  pupil: '--series-8',
};

/** The colour token a channel of `kind` is drawn in. */
export function kindToken(kind) {
  return KIND_TOKENS[kind] ?? '--text-muted';
}

/** A round number at or below `value` (1, 2 or 5 times a power of ten), for a scale bar. */
export function niceBelow(value) {
  if (!(value > 0) || !Number.isFinite(value)) {
    return 0;
  }

  const power = 10 ** Math.floor(Math.log10(value));
  const step = [5, 2, 1].find((m) => m * power <= value) ?? 1;

  return step * power;
}

/** `value` in `symbol`, written short: 2e-12 T as "2 pT", 20 µV as "20 µV". */
export function withUnit(value, symbol) {
  if (symbol === 'T' || symbol === 'T/m') {
    const [factor, prefix] = [
      [1e-15, 'f'],
      [1e-12, 'p'],
      [1e-9, 'n'],
      [1, ''],
    ].find(([f]) => Math.abs(value) < f * 1000) ?? [1, ''];

    return `${+(value / factor).toPrecision(3)} ${prefix}${symbol}`;
  }

  return `${+value.toPrecision(3)} ${symbol}`;
}

/**
 * Each unit's amplitude: the median of its channels' half ranges, so one wild channel does not flatten the rest.
 * Returns `{ symbol: amplitude }`.
 */
export function amplitudes(header) {
  const bySymbol = {};

  for (const channel of header.channels) {
    (bySymbol[channel.symbol] ??= []).push(Math.abs(channel.scale) * 32767);
  }

  return Object.fromEntries(
    Object.entries(bySymbol).map(([symbol, ranges]) => {
      const sorted = ranges.filter((r) => r > 0).sort((a, b) => a - b);

      return [symbol, sorted.length > 0 ? sorted[Math.floor(sorted.length / 2)] : 1];
    }),
  );
}

/** Sizes `canvas` to its CSS box at the device's pixel ratio and returns its 2D context, scaled to CSS pixels. */
export function sized(canvas, width, height) {
  const ratio = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;

  const context = canvas.getContext('2d');
  context.setTransform(ratio, 0, 0, ratio, 0, 0);

  return context;
}

/**
 * Draws `frame` (a decoded `wave` read) on `canvas`, `width` CSS pixels wide with rows of `row` pixels; `gain`
 * multiplies every amplitude, `selected` is the channel index drawn emphasised. Returns the layout the page needs to
 * map a pointer back to a channel and a time: `{ top(k), channelAt(y), timeAt(x), xOf(t), plotWidth }`.
 */
export function drawWave(canvas, frame, { width, row = 18, gain = 1, selected = -1 }) {
  const { header, columns } = frame;
  const channels = header.channels;
  const height = Math.max(row, channels.length * row);
  const g = sized(canvas, width, height);
  const plot = Math.max(1, width - GUTTER);
  const span = header.t1 - header.t0;
  const xOf = (t) => GUTTER + ((t - header.t0) / span) * plot;
  const amplitude = amplitudes(header);

  g.clearRect(0, 0, width, height);
  g.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
  g.textBaseline = 'middle';

  // Gaps and joins, under the traces.
  for (const gap of header.gaps ?? []) {
    const [a, b] = [xOf(Math.max(gap.from, header.t0)), xOf(Math.min(gap.to, header.t1))];

    if (b - a > 1) {
      g.fillStyle = faded('--text-muted', 0.12);
      g.fillRect(a, 0, b - a, height);
    } else {
      g.strokeStyle = faded('--text-muted', 0.6);
      g.setLineDash([3, 3]);
      g.beginPath();
      g.moveTo(a + 0.5, 0);
      g.lineTo(a + 0.5, height);
      g.stroke();
      g.setLineDash([]);
    }
  }

  const text = colour('--text');
  const muted = colour('--text-muted');
  const exact = header.mode === 'exact';
  const n = header.columns;

  channels.forEach((channel, k) => {
    const centre = k * row + row / 2;
    const perUnit = ((row / 2) * gain) / (amplitude[channel.symbol] || 1);
    const yOf = (step) => centre - step * channel.scale * perUnit;
    const bad = channel.status !== 'good';

    if (k === selected) {
      g.fillStyle = faded('--accent', 0.1);
      g.fillRect(0, k * row, width, row);
    }

    g.fillStyle = bad ? muted : text;
    g.fillText(channel.name.length > 11 ? `${channel.name.slice(0, 10)}…` : channel.name, 4, centre);
    g.strokeStyle = bad ? faded('--text-muted', 0.5) : colour(kindToken(channel.kind));
    g.lineWidth = 1;
    g.beginPath();

    if (exact) {
      const values = columns.value.subarray(k * n, (k + 1) * n);
      let open = false;

      for (let i = 0; i < n; i += 1) {
        if (values[i] === MISSING) {
          open = false;
          continue;
        }

        const [x, y] = [xOf(header.t0 + columns.t[i]), yOf(values[i])];
        open ? g.lineTo(x, y) : g.moveTo(x, y);
        open = true;
      }
    } else {
      const [low, high] = [columns.min.subarray(k * n, (k + 1) * n), columns.max.subarray(k * n, (k + 1) * n)];
      const step = plot / n;
      let last = null;

      for (let i = 0; i < n; i += 1) {
        if (low[i] === MISSING) {
          last = null;
          continue;
        }

        const x = GUTTER + (i + 0.5) * step;
        const [top, bottom] = [yOf(high[i]), yOf(low[i])];

        // A line from the column before keeps a slow wave continuous; the column's own span shows its spread.
        if (last !== null) {
          g.moveTo(x - step, last);
          g.lineTo(x, (top + bottom) / 2);
        }

        g.moveTo(x, top);
        g.lineTo(x, Math.max(bottom, top + 0.5));
        last = (top + bottom) / 2;
      }
    }

    g.stroke();
  });

  return {
    plotWidth: plot,
    height,
    xOf,
    timeAt: (x) => header.t0 + ((x - GUTTER) / plot) * span,
    channelAt: (y) => Math.min(channels.length - 1, Math.max(0, Math.floor(y / row))),
    scaleBars: Object.entries(amplitude).map(([symbol, a]) => ({ symbol, value: niceBelow(a / gain), pixels: (niceBelow(a / gain) / a) * gain * (row / 2) })),
  };
}
