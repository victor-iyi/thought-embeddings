// What tells one series from another on every page, and how a raw curve is smoothed: each arm's or run's colour token,
// dash pattern and marker, the marker shapes as SVG path data (which canvas also reads), the legend swatch, how work
// done again later is drawn (a faint dashed ghost with hollow points, and its swatch), and the time-weighted moving
// average the curve panel draws over the raw values.

import { svg } from './dom.js';

/** Each series' colour token, dash pattern and marker, in the order arms and runs take them. */
export const SERIES_STYLE = [
  { token: '--series-1', dash: [], marker: 'circle' },
  { token: '--series-2', dash: [7, 4], marker: 'square' },
  { token: '--series-3', dash: [2, 3], marker: 'triangle' },
  { token: '--series-4', dash: [9, 3, 2, 3], marker: 'diamond' },
  { token: '--series-5', dash: [14, 4], marker: 'triangle-down' },
  { token: '--series-6', dash: [4, 2, 4, 6], marker: 'plus' },
  { token: '--series-7', dash: [2, 2, 8, 2], marker: 'cross' },
  { token: '--series-8', dash: [1, 4], marker: 'star' },
];

/** A marker of `shape` centred on (`x`, `y`) with radius `r`, as SVG path data, which canvas reads as a `Path2D`. */
export function markerPath(shape, x, y, r) {
  const point = (angle, radius) => `${(x + radius * Math.cos(angle)).toFixed(2)} ${(y + radius * Math.sin(angle)).toFixed(2)}`;
  const polygon = (corners, turn, radius = r) =>
    `M${Array.from({ length: corners }, (_, index) => point(turn + (index * 2 * Math.PI) / corners, radius)).join('L')}Z`;

  switch (shape) {
    case 'square':
      return `M${x - r * 0.85} ${y - r * 0.85}h${r * 1.7}v${r * 1.7}h${-r * 1.7}Z`;
    case 'triangle':
      return polygon(3, -Math.PI / 2, r * 1.15);
    case 'triangle-down':
      return polygon(3, Math.PI / 2, r * 1.15);
    case 'diamond':
      return polygon(4, -Math.PI / 2, r * 1.15);
    case 'plus': {
      const w = r * 0.38;
      return `M${x - w} ${y - r}h${2 * w}v${r - w}h${r - w}v${2 * w}h${w - r}v${r - w}h${-2 * w}v${w - r}h${w - r}v${-2 * w}h${r - w}Z`;
    }
    case 'cross':
      return `M${x - r} ${y - r + 1.6}l1.6 -1.6l${r - 1.6} ${r - 1.6}l${r - 1.6} ${1.6 - r}l1.6 1.6l${1.6 - r} ${r - 1.6}l${r - 1.6} ${r - 1.6}l-1.6 1.6l${1.6 - r} ${1.6 - r}l${1.6 - r} ${r - 1.6}l-1.6 -1.6l${r - 1.6} ${1.6 - r}Z`;
    case 'star': {
      const corners = Array.from({ length: 10 }, (_, index) => point(-Math.PI / 2 + (index * Math.PI) / 5, index % 2 ? r * 0.5 : r * 1.2));
      return `M${corners.join('L')}Z`;
    }
    default:
      return `M${x - r} ${y}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0Z`;
  }
}

/** A legend swatch: a short line in the series' dash with its marker. */
export function swatch(style, faint) {
  return svg(
    'svg',
    { class: 'swatch-line', width: 28, height: 12, viewBox: '0 0 28 12', 'aria-hidden': 'true', style: { color: `var(${style.token})` } },
    svg('line', { x1: 1, x2: 27, y1: 6, y2: 6, stroke: 'currentColor', 'stroke-width': 2, 'stroke-dasharray': style.dash.join(' ') || null, opacity: faint ? 0.4 : 1 }),
    svg('path', { d: markerPath(style.marker, 14, 6, 3.6), fill: 'currentColor' }),
  );
}

/** The dash of a ghost: work done again later, drawn behind the line that counts. */
export const GHOST_DASH = [4, 3];

/** The legend swatch of a ghost: a faint dashed line with a hollow point, in the colour its class gives. */
export function ghostSwatch() {
  return svg(
    'svg',
    { class: 'swatch-line ghost-swatch', width: 28, height: 12, viewBox: '0 0 28 12', 'aria-hidden': 'true' },
    svg('line', { x1: 1, x2: 27, y1: 6, y2: 6, stroke: 'currentColor', 'stroke-width': 1.5, 'stroke-dasharray': GHOST_DASH.join(' '), opacity: 0.6 }),
    svg('circle', { cx: 14, cy: 6, r: 2.6, fill: 'none', stroke: 'currentColor', 'stroke-width': 1.25 }),
  );
}

/**
 * Draws one stretch of work done again later on `ctx`: a dashed line through `pixels` (`[x, y]` pairs in x order, `null`
 * for an unknown value, which breaks the line) in `stroke`, and a hollow point at each when they stand apart.
 */
function traceGhost(ctx, pixels, stroke, ratio) {
  ctx.save();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 1.5 * ratio;
  ctx.setLineDash(GHOST_DASH.map((length) => length * ratio));
  ctx.beginPath();
  let open = false;

  for (const pixel of pixels) {
    if (!pixel) {
      open = false;
      continue;
    }

    if (open) {
      ctx.lineTo(pixel[0], pixel[1]);
    } else {
      ctx.moveTo(pixel[0], pixel[1]);
      open = true;
    }
  }

  ctx.stroke();
  ctx.setLineDash([]);

  // Hollow points while they stand at least 7 px apart on average; a dense stretch is the line alone.
  const placed = pixels.filter(Boolean);
  const span = placed.length > 1 ? Math.abs(placed.at(-1)[0] - placed[0][0]) / (placed.length - 1) : Infinity;

  if (span >= 7 * ratio) {
    ctx.lineWidth = 1.25 * ratio;

    for (const [x, y] of placed) {
      ctx.beginPath();
      ctx.arc(x, y, 2.6 * ratio, 0, 2 * Math.PI);
      ctx.stroke();
    }
  }

  ctx.restore();
}

/**
 * Draws each series' stretches of work done again later on uPlot `u`'s canvas, inside the plot, each in its own
 * colour from `strokes`: `lists` holds one list of stretches per series, or `null` for one not drawn. Returns the
 * stretches drawn.
 */
export function drawGhosts(u, lists, strokes, ratio) {
  const { left, top, width, height } = u.bbox;
  const ctx = u.ctx;
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, width, height);
  ctx.clip();

  let drawn = 0;

  lists.forEach((list, index) => {
    for (const stretch of list ?? []) {
      const pixels = stretch.points.map((point) => (point.y === null ? null : [u.valToPos(point.x, 'x', true), u.valToPos(point.y, 'y', true)]));
      traceGhost(ctx, pixels, strokes[index], ratio);
      drawn += 1;
    }
  });

  ctx.restore();

  return drawn;
}

// The smoothing of the trackers researchers already read: each point weighs earlier ones by the smoothing weight to
// the power of their distance along x (in thousandths of the span), so uneven logging does not bend the line, and the
// sum of weights divides out, so the start is not pulled towards zero.
/** The x span a smoothing weight is applied per thousandth of. */
const VIEWPORT_SCALE = 1000;

/** `y` smoothed over `x` with `weight` in [0, 1); unknown values stay unknown and do not break the average. */
export function smooth(x, y, weight) {
  const length = y.length;
  const out = new Float64Array(length);

  if (!(weight > 0)) {
    out.set(y);
    return out;
  }

  const span = Math.max(x[length - 1] - x[0], 1e-12);
  let total = 0;
  let weights = 0;
  let lastX = x[0];

  for (let index = 0; index < length; index += 1) {
    const value = y[index];

    if (!Number.isFinite(value)) {
      out[index] = Number.NaN;
      continue;
    }

    const decay = weight ** (((x[index] - lastX) / span) * VIEWPORT_SCALE);
    total = total * decay + value;
    weights = weights * decay + 1;
    lastX = x[index];
    out[index] = total / weights;
  }

  return out;
}
