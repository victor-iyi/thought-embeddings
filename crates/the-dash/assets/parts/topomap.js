// A topomap in 2D: each electrode's direction from the head's centre laid flat by the azimuthal equidistant projection
// (the vertex in the middle, the ears on the circle, front up), the values between electrodes filled by inverse
// distance weighting, the head drawn as a circle with a nose. The page's fallback when the 3D head cannot draw.
//
//   mountTopomap(host, { positions, values, names, colormap, range, format, label }) -> { update(options), destroy() }

import { colour, el } from './dom.js';
import { LUT_SIZE, lut } from './gl/colormap.js';
import { colorbar } from './gl/overlay.js';
import { sized } from './wave.js';

/** Cells across the interpolation grid. */
const GRID = 96;

/** The power of distance in the inverse distance weights: 2 is the usual, smooth and local. */
const POWER = 2;

/** `positions` as flat 2D points on the unit disc's scale (radius 1 at the equator), `null` for none. */
export function project(positions) {
  return positions.map((p) => {
    if (!Array.isArray(p) || p.length < 3 || p.some((v) => !Number.isFinite(v))) {
      return null;
    }

    const length = Math.hypot(p[0], p[1], p[2]);

    if (length === 0) {
      return [0, 0];
    }

    const [x, y, z] = p.map((v) => v / length);
    const r = Math.acos(Math.max(-1, Math.min(1, z))) / (Math.PI / 2);
    const azimuth = Math.atan2(y, x);

    return [r * Math.cos(azimuth), r * Math.sin(azimuth)];
  });
}

/** The value at (`x`, `y`) by inverse distance weighting over `points` (`[x, y, value]` each). */
export function idw(points, x, y) {
  let [sum, weights] = [0, 0];

  for (const [px, py, value] of points) {
    const d2 = (px - x) ** 2 + (py - y) ** 2;

    if (d2 < 1e-12) {
      return value;
    }

    const w = 1 / d2 ** (POWER / 2);
    sum += w * value;
    weights += w;
  }

  return sum / weights;
}

/** Draws the map of `state` on `canvas`, `size` CSS pixels square. */
function draw(canvas, size, flat, state) {
  const g = sized(canvas, size, size);
  const points = flat.map((p, i) => (p && Number.isFinite(state.values[i]) ? [p[0], p[1], state.values[i]] : null)).filter(Boolean);
  const reach = Math.max(1, ...points.map(([x, y]) => Math.hypot(x, y))) * 1.05;
  const half = size / 2;
  const scale = (half - 14) / reach;
  const [low, high] = state.range ?? [Math.min(...points.map((p) => p[2])), Math.max(...points.map((p) => p[2]))];
  const table = lut(state.colormap);
  const cell = size / GRID;

  g.clearRect(0, 0, size, size);

  if (points.length >= 2) {
    for (let i = 0; i < GRID; i += 1) {
      for (let j = 0; j < GRID; j += 1) {
        const [cx, cy] = [(i + 0.5) * cell, (j + 0.5) * cell];
        const [x, y] = [(cx - half) / scale, (half - cy) / scale];

        if (Math.hypot(x, y) > reach) {
          continue;
        }

        const t = (idw(points, x, y) - low) / (high - low || 1);
        const entry = Math.round(Math.min(1, Math.max(0, t)) * (LUT_SIZE - 1)) * 4;
        g.fillStyle = `rgb(${table[entry]}, ${table[entry + 1]}, ${table[entry + 2]})`;
        g.fillRect(i * cell, j * cell, cell + 0.5, cell + 0.5);
      }
    }
  }

  // The head: the equator as a circle, and a nose at the front.
  g.strokeStyle = colour('--text');
  g.lineWidth = 1.5;
  g.beginPath();
  g.arc(half, half, scale, 0, Math.PI * 2);
  g.moveTo(half - 8, half - scale + 1);
  g.lineTo(half, half - scale - 10);
  g.lineTo(half + 8, half - scale + 1);
  g.stroke();

  g.fillStyle = colour('--text');
  flat.forEach((p) => {
    if (p) {
      g.beginPath();
      g.arc(half + p[0] * scale, half - p[1] * scale, 2, 0, Math.PI * 2);
      g.fill();
    }
  });

  return { low, high, scale, half };
}

/** Mounts a 2D topomap into `host`; see the file's head for the options. */
export function mountTopomap(host, options) {
  const size = options.size ?? 280;
  const state = { values: (options.values ?? []).map(Number), colormap: options.colormap ?? 'viridis', range: options.range ?? null };
  const names = options.names ?? [];
  const format = options.format ?? ((v) => v.toPrecision(3));
  const flat = project(options.positions ?? []);
  const canvas = el('canvas', { role: 'img', tabindex: 0 });
  const bar = el('div');
  const readout = el('p', { class: 'muted small mono', 'aria-live': 'polite', text: ' ' });
  const wrap = el('div', { class: 'stack tight' }, canvas, bar, readout);
  let layout = null;

  const render = () => {
    layout = draw(canvas, size, flat, state);
    canvas.setAttribute('aria-label', `${options.label ?? 'Topomap'}: ${flat.filter(Boolean).length} electrodes from ${format(layout.low)} to ${format(layout.high)}`);
    bar.replaceChildren(colorbar(state.colormap, layout.low, layout.high, { format, label: options.label }));
  };

  // The electrode nearest the pointer names itself and its value.
  canvas.addEventListener('pointermove', (event) => {
    const box = canvas.getBoundingClientRect();
    const [x, y] = [(event.clientX - box.left - layout.half) / layout.scale, (layout.half - (event.clientY - box.top)) / layout.scale];
    let best = -1;
    let distance = 0.08;

    flat.forEach((p, i) => {
      const d = p ? Math.hypot(p[0] - x, p[1] - y) : Infinity;

      if (d < distance) {
        [best, distance] = [i, d];
      }
    });

    readout.textContent = best >= 0 ? `${names[best] ?? best}: ${Number.isFinite(state.values[best]) ? format(state.values[best]) : 'no value'}` : ' ';
  });

  host.append(wrap);
  render();

  return {
    update(next) {
      Object.assign(state, { values: (next.values ?? state.values).map(Number), colormap: next.colormap ?? state.colormap, range: next.range ?? null });
      render();
    },
    destroy() {
      wrap.remove();
    },
  };
}
