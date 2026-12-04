// A size treemap: the squarified layout (Bruls, Huizing and van Wijk), which keeps every box as close to square as
// its share allows, so sizes compare by area; and its SVG, two levels deep (a group, then its items), every box
// focusable, titled with its name and size, and opening what it stands for on click or Enter.

import { colour, el, svg } from './dom.js';

/** The worst aspect ratio of `row` (areas) laid along a side of length `side`. */
function worst(row, side) {
  const sum = row.reduce((a, b) => a + b, 0);
  const [max, min] = [Math.max(...row), Math.min(...row)];

  return Math.max((side * side * max) / (sum * sum), (sum * sum) / (side * side * min));
}

/**
 * Lays `values` (positive numbers, any order) into the rectangle `{ x, y, w, h }` by area, squarified. Returns one
 * `{ x, y, w, h, index }` per value, `index` its position in `values`.
 */
export function squarify(values, { x, y, w, h }) {
  const total = values.reduce((a, b) => a + b, 0);
  const order = values.map((value, index) => ({ value, index })).filter((item) => item.value > 0).sort((a, b) => b.value - a.value);
  const out = [];

  if (total <= 0 || w <= 0 || h <= 0) {
    return out;
  }

  const scale = (w * h) / total;
  const rect = { x, y, w, h };
  let row = [];

  /** Lays `row` along the short side of what is left and takes its strip off. */
  const lay = (items) => {
    const area = items.reduce((sum, item) => sum + item.value * scale, 0);
    const horizontal = rect.w >= rect.h;
    const thick = area / (horizontal ? rect.h : rect.w);
    let at = horizontal ? rect.y : rect.x;

    for (const item of items) {
      const length = (item.value * scale) / thick;

      out.push(horizontal ? { x: rect.x, y: at, w: thick, h: length, index: item.index } : { x: at, y: rect.y, w: length, h: thick, index: item.index });
      at += length;
    }

    if (horizontal) {
      rect.x += thick;
      rect.w -= thick;
    } else {
      rect.y += thick;
      rect.h -= thick;
    }
  };

  for (const item of order) {
    const side = Math.min(rect.w, rect.h);
    const areas = row.map((r) => r.value * scale);

    if (row.length === 0 || worst([...areas, item.value * scale], side) <= worst(areas, side)) {
      row.push(item);
    } else {
      lay(row);
      row = [item];
    }
  }

  if (row.length > 0) {
    lay(row);
  }

  return out;
}

/** The colour token of the `i`-th group: the theme's series, in turn. */
function groupToken(i) {
  return `--series-${(i % 8) + 1}`;
}

/**
 * The treemap of `groups` (`[{ name, value, token?, items: [{ name, value, title, open }] }]`) as an SVG `width` by
 * `height`: each group a box of its total in its colour token (the series by place when none), its items inside it.
 * `label` names the figure for assistive technology.
 */
export function treemap(groups, { width, height, label, format = String }) {
  const figure = svg('svg', { viewBox: `0 0 ${width} ${height}`, width: '100%', role: 'group', 'aria-label': label, class: 'treemap' }, svg('title', { text: label }));
  const outer = squarify(
    groups.map((group) => group.value),
    { x: 0, y: 0, w: width, h: height },
  );

  for (const box of outer) {
    const group = groups[box.index];
    const tint = colour(group.token ?? groupToken(box.index));
    const header = box.h > 34 && box.w > 60 ? 16 : 0;
    const inner = squarify(
      group.items.map((item) => item.value),
      { x: box.x + 1, y: box.y + header + 1, w: box.w - 2, h: box.h - header - 2 },
    );
    const node = svg(
      'g',
      { class: 'treemap-group' },
      svg('rect', { x: box.x, y: box.y, width: box.w, height: box.h, fill: tint, 'fill-opacity': 0.18, stroke: colour('--surface'), 'stroke-width': 1.5 }),
      header ? svg('text', { x: box.x + 4, y: box.y + 12, class: 'treemap-label', fill: colour('--text'), 'font-size': 11, 'font-weight': 600, text: `${group.name} · ${format(group.value)}` }) : null,
    );

    for (const cell of inner) {
      const item = group.items[cell.index];
      const title = item.title ?? `${item.name}: ${format(item.value)}`;
      const leaf = svg(
        'g',
        {
          class: 'treemap-leaf',
          tabindex: item.open ? 0 : null,
          role: item.open ? 'link' : 'img',
          'aria-label': title,
          onclick: () => item.open?.(),
          onkeydown: (event) => {
            if (event.key === 'Enter' || event.key === ' ') {
              event.preventDefault();
              item.open?.();
            }
          },
        },
        svg('title', { text: title }),
        svg('rect', { x: cell.x, y: cell.y, width: Math.max(0, cell.w), height: Math.max(0, cell.h), fill: tint, 'fill-opacity': 0.55, stroke: colour('--surface'), 'stroke-width': 1 }),
        cell.w > 70 && cell.h > 16 ? svg('text', { x: cell.x + 3, y: cell.y + 12, class: 'treemap-label', fill: colour('--text'), 'font-size': 10, text: item.name.slice(0, Math.floor(cell.w / 7)) }) : null,
      );

      node.append(leaf);
    }

    figure.append(node);
  }

  return el('div', { class: 'treemap-wrap' }, figure);
}
