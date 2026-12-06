// A heat grid: a matrix of values as coloured cells, each with its words in its title, its rows and columns named at
// the edges, and the colour bar that reads a colour back as a number. A cell with no value is hatched, never coloured
// as a number. The colour comes from a colormap (viridis or diverging) over a range the caller states.

import { cssOf, diverging, viridis } from './gl/colormap.js';
import { el, fixed, isNumber, svg } from './dom.js';

/** The colormaps a grid may use. */
const MAPS = { viridis, diverging };

/** The colour of `value` on `map` over `[low, high]`, as CSS. */
export function heatColour(value, [low, high], map = 'viridis') {
  const t = (value - low) / Math.max(high - low, 1e-12);

  return cssOf((MAPS[map] ?? viridis)(Math.min(1, Math.max(0, t))));
}

/**
 * The grid of `values` (rows of numbers or `null`) as an SVG. `options`: `range` (`[low, high]`), `map`, `cell`
 * (`[width, height]` CSS pixels), `rowLabels`, `colLabels`, `title(row, col, value)`, `label` (the figure's name),
 * `gap` between cells, `onCell(row, col)`.
 */
export function heatGrid(values, options = {}) {
  const rows = values.length;
  const cols = Math.max(0, ...values.map((row) => row.length));
  const finite = values.flat().filter(isNumber);
  const range = options.range ?? [Math.min(...finite, 0), Math.max(...finite, 1)];
  const [w, h] = options.cell ?? [14, 14];
  const gap = options.gap ?? 1;
  const left = options.rowLabels ? (options.rowWidth ?? 56) : 0;
  const top = options.colLabels ? (options.colHeight ?? 18) : 0;
  const width = left + cols * (w + gap);
  const height = top + rows * (h + gap);
  const figure = svg('svg', { class: 'heat', viewBox: `0 0 ${width} ${height}`, width, height, role: 'img', 'aria-label': options.label ?? 'Heat grid' }, svg('title', { text: options.label ?? 'Heat grid' }));

  (options.colLabels ?? []).forEach((words, c) => figure.append(svg('text', { class: 'heat-col', x: left + c * (w + gap) + w / 2, y: top - 5, 'text-anchor': 'middle', text: words })));
  (options.rowLabels ?? []).forEach((words, r) => figure.append(svg('text', { class: 'heat-row', x: left - 6, y: top + r * (h + gap) + h / 2 + 3.5, 'text-anchor': 'end', text: words })));

  values.forEach((row, r) =>
    row.forEach((value, c) => {
      const words = options.title ? options.title(r, c, value) : isNumber(value) ? fixed(value, 4) : 'no value';
      const attributes = { class: isNumber(value) ? 'heat-cell' : 'heat-cell heat-none', x: left + c * (w + gap), y: top + r * (h + gap), width: w, height: h, rx: Math.min(3, w / 4) };

      if (isNumber(value)) {
        attributes.fill = heatColour(value, range, options.map);
      }

      if (options.onCell) {
        attributes.tabindex = 0;
        attributes.onclick = () => options.onCell(r, c);
      }

      figure.append(svg('rect', attributes, svg('title', { text: words })));
    }),
  );

  return figure;
}

/** The colour bar of `range` on `map`, its two ends written, and what the colour stands for. */
export function heatLegend(range, map = 'viridis', words = '') {
  const stops = Array.from({ length: 11 }, (_, i) => `${heatColour(range[0] + ((range[1] - range[0]) * i) / 10, range, map)} ${i * 10}%`);

  return el(
    'div',
    { class: 'heat-legend' },
    el('span', { class: 'mono', text: fixed(range[0], 3) }),
    el('span', { class: 'heat-ramp', style: { background: `linear-gradient(90deg, ${stops.join(', ')})` } }),
    el('span', { class: 'mono', text: fixed(range[1], 3) }),
    words ? el('span', { class: 'heat-words', text: words }) : null,
  );
}
