// The Space page's smaller parts: the legend with a toggle per class (or a colour bar for a number), the card of a
// picked point and its neighbours in the full space, the card of a lasso's counts, and the points as a table.

import { count, el, fixed } from '../../parts/dom.js';
import { cssOf } from '../../parts/gl/colormap.js';
import { colorbar } from '../../parts/gl/overlay.js';
import { dataTable } from '../../parts/table.js';
import { roleWords } from './report.js';

/** Rows the text table of the points shows. */
export const TABLE_ROWS = 500;

/**
 * The legend of a colouring: a toggle per class (Alt-click shows one alone), or a colour bar. `toggle(key, alone)`
 * is called on a press.
 */
export function legend(colouring, toggle) {
  const { legend: shape } = colouring;

  if (shape.kind === 'scale') {
    return el(
      'div',
      { class: 'stack close' },
      colorbar(shape.colormap, shape.low, shape.high, { format: (v) => fixed(v, 0), label: 'colour scale' }),
      shape.unknown ? el('span', { class: 'muted small', text: `${count(shape.unknown)} points with no value are grey` }) : null,
    );
  }

  const items = shape.items.map((item) =>
    el(
      'button',
      {
        type: 'button',
        class: 'legend-item',
        'aria-pressed': String(item.shown),
        title: `${item.shown ? 'Hide' : 'Show'} ${item.label}; Alt-click to show it alone`,
        onclick: (event) => toggle(item.key, event.altKey),
      },
      el('span', { class: 'legend-swatch', style: { background: cssOf(item.rgb) } }),
      el('span', { text: item.label.length > 28 ? `${item.label.slice(0, 27)}…` : item.label }),
      el('span', { class: 'legend-count', text: count(item.count) }),
    ),
  );

  return el(
    'div',
    { class: 'stack close' },
    el('div', { class: 'legend', role: 'group', 'aria-label': 'Classes: press to show or hide' }, items),
    shape.rest ? el('span', { class: 'muted small', text: `and ${count(shape.rest)} more classes, coloured but not listed` }) : null,
  );
}

/** One neighbour line: who read it, what was read, and its cosine as a number and a bar. */
function neighbourLine(neighbour, onOpen) {
  const cosine = Math.max(0, Math.min(1, neighbour.cosine ?? 0));

  return el(
    'li',
    { tabindex: 0, onclick: () => onOpen(neighbour.row), onkeydown: (event) => event.key === 'Enter' && onOpen(neighbour.row) },
    el('span', { class: 'who', text: [neighbour.subject, neighbour.task, neighbour.word_index !== null && neighbour.word_index !== undefined ? `word ${neighbour.word_index + 1}` : null, `row ${neighbour.row}`].filter(Boolean).join(' · ') }),
    el('span', { class: 'what', text: neighbour.text ?? 'no text' }),
    el('span', { class: 'cos' }, fixed(neighbour.cosine, 3), el('span', { class: 'cos-bar' }, el('span', { style: { width: `${cosine * 100}%` } }))),
  );
}

/** The card of a picked point: what it is, and its nearest rows by cosine in the full embedding. */
export function neighbourCard(reply, { onOpen, onClear }) {
  const query = reply.query;

  return el(
    'div',
    { class: 'stack tight' },
    el(
      'div',
      { class: 'query' },
      el('div', { class: 'muted small', text: [query.subject, query.task, query.role, `row ${query.row}`].filter(Boolean).join(' · ') }),
      el('div', { class: 'what', text: query.text ?? 'no text' }),
    ),
    el('ol', { class: 'neighbours', 'aria-label': 'Nearest rows' }, reply.neighbours.map((neighbour) => neighbourLine(neighbour, onOpen))),
    el('p', { class: 'muted small', text: `Cosine in ${reply.basis.space} (${reply.basis.dim} values), among ${count(reply.basis.searched)} ${roleWords(reply.basis.role)}.` }),
    el('div', { class: 'row' }, el('button', { type: 'button', class: 'button small', text: 'Clear', onclick: onClear }), el('span', { class: 'muted small' }, el('span', { class: 'kbd', text: 'Esc' }), ' clears')),
  );
}

/** The card of a lasso: how many points, and how they split over the classes coloured now. */
export function lassoCard(indices, colouring, { onClear }) {
  const counts = new Map();

  for (const i of indices) {
    counts.set(colouring.codes[i], (counts.get(colouring.codes[i]) ?? 0) + 1);
  }

  // A code is an index into the classes in key order; the legend may list only some, so names come from the classes.
  const lines = [...counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 12)
    .map(([code, n]) => {
      const rgb = colouring.colours[code] ?? [0.5, 0.5, 0.5, 1];
      const name = colouring.classes[code]?.label ?? (colouring.legend.kind === 'scale' ? `step ${code}` : `class ${code}`);

      return el(
        'li',
        null,
        el('span', { class: 'legend-swatch', style: { background: cssOf(rgb) } }),
        el('span', { text: name }),
        el('span', { class: 'mono', text: `${count(n)} · ${fixed((n / indices.length) * 100, 0)}%` }),
        el('span', { class: 'meter' }, el('span', { style: { width: `${(n / indices.length) * 100}%`, background: cssOf(rgb) } })),
      );
    });

  return el(
    'div',
    { class: 'stack tight' },
    el('p', { text: `${count(indices.length)} points in the lasso.` }),
    el('ul', { class: 'counts-list' }, lines),
    el('div', { class: 'row' }, el('button', { type: 'button', class: 'button small', text: 'Clear', onclick: onClear })),
  );
}

/** The points as a table: the first {@link TABLE_ROWS}, with their labels and their place in the picture. */
export function pointsTable(frame) {
  const { columns, header } = frame;
  const texts = new Map(header.texts ?? []);
  const n = Math.min(TABLE_ROWS, columns.row.length);
  const rows = [];

  for (let i = 0; i < n; i += 1) {
    rows.push({
      row: String(columns.row[i]),
      subject: header.dicts?.subject?.[columns.subject[i]] ?? '',
      task: header.dicts?.task?.[columns.task[i]] ?? '',
      text: texts.get(columns.content[i]) ?? '',
      x: fixed(columns.position[i * 3], 3),
      y: fixed(columns.position[i * 3 + 1], 3),
      z: fixed(columns.position[i * 3 + 2], 3),
    });
  }

  return dataTable({
    caption: `The points of the picture (${count(columns.row.length)} in all)`,
    columns: ['row', 'subject', 'task', 'text', 'x', 'y', 'z'].map((key) => ({ key, label: key, numeric: false })),
    rows,
  });
}
