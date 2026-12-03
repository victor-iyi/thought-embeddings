// A spectrogram on a canvas, from a `spectrogram` read: a `u8` image of power in dB (columns of time, bins from 0 Hz),
// coloured through a perceptual lookup table, low frequencies at the bottom, a frequency axis on the left and a
// colour bar of the dB range under it. The image is drawn once into an offscreen canvas and scaled, so a resize does
// not re-read.

import { el } from './dom.js';
import { LUT_SIZE, lut } from './gl/colormap.js';
import { colorbar } from './gl/overlay.js';
import { sized } from './wave.js';

/** The left gutter, in CSS pixels, that holds the frequency axis. */
const AXIS = 44;

/** The image of `frame`'s bins up to `maxHz` as an offscreen canvas, coloured by colormap `name`. */
function image(frame, maxHz, name) {
  const { header, columns } = frame;
  const bins = header.bins;
  const shown = Math.max(1, Math.min(bins, Math.floor(maxHz / header.bin_hz) + 1));
  const px = header.px;
  const table = lut(name);
  const canvas = document.createElement('canvas');
  canvas.width = px;
  canvas.height = shown;

  const g = canvas.getContext('2d');
  const pixels = g.createImageData(px, shown);

  for (let x = 0; x < px; x += 1) {
    for (let y = 0; y < shown; y += 1) {
      const value = columns.image[x * bins + (shown - 1 - y)];
      const at = (y * px + x) * 4;

      // 0 is a cell with no power (a gap): left transparent.
      if (value === header.missing) {
        continue;
      }

      const entry = Math.round(((value - 1) / 254) * (LUT_SIZE - 1)) * 4;
      pixels.data.set(table.subarray(entry, entry + 4), at);
    }
  }

  g.putImageData(pixels, 0, 0);

  return { canvas, shown };
}

/**
 * Mounts a spectrogram of `frame` into `host`, `width` CSS pixels wide and `height` tall, showing bins up to `maxHz`.
 * Returns the figure element.
 */
export function spectrogramFigure(frame, { width, height = 180, maxHz = Infinity, colormap = 'viridis' }) {
  const { header } = frame;
  const top = Math.min(maxHz, (header.bins - 1) * header.bin_hz);
  const { canvas: picture, shown } = image(frame, top, colormap);
  const canvas = el('canvas', { role: 'img', tabindex: 0, 'aria-label': `Spectrogram of ${header.channel.name} from ${header.t0.toFixed(2)} s to ${header.t1.toFixed(2)} s, 0 to ${top.toFixed(0)} Hz, power from ${header.db[0].toFixed(1)} to ${header.db[1].toFixed(1)} dB` });
  const g = sized(canvas, width, height);
  const plot = width - AXIS;

  g.imageSmoothingEnabled = false;
  g.drawImage(picture, AXIS, 0, plot, height);
  g.font = '11px ui-monospace, SFMono-Regular, Menlo, monospace';
  g.fillStyle = getComputedStyle(document.body).color;
  g.textBaseline = 'middle';

  const topHz = (shown - 1) * header.bin_hz;

  for (const fraction of [0, 0.25, 0.5, 0.75, 1]) {
    const hz = topHz * fraction;
    g.fillText(`${hz.toFixed(0)}`, 4, height - fraction * (height - 8) - 4);
  }

  const bar = colorbar(colormap, header.db[0], header.db[1], { format: (v) => `${v.toFixed(0)} dB`, label: `power in dB re 1 ${header.unit}` });
  const caption = el(
    'figcaption',
    { class: 'muted small' },
    `Power spectral density of ${header.channel.name} in dB re 1 ${header.unit}; Hann windows of ${header.nfft} samples, ${header.hop} apart (${header.bin_hz.toFixed(2)} Hz bins); frequency in Hz on the left, time across. Blank columns are gaps.`,
  );

  return el('figure', { class: 'stack tight signal-figure', title: `Spectrogram of ${header.channel.name}` }, canvas, bar, caption);
}
