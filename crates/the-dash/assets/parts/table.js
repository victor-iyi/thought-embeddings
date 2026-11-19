// Tables: a real `<table>` of plotted data, and the switch every chart carries to show its data as one. Numbers are
// right-aligned with tabular figures, units are in the headers, and a missing value is written "unknown".

import { el, fixed, isNumber } from './dom.js';

/**
 * A data table. `columns`: `{ key, label, unit?, digits?, numeric?, format? }`; `rows`: objects keyed by column, or
 * arrays in column order. `format(value, row)` may return a node or text.
 */
export function dataTable({ caption, columns, rows, limit = 5000 }) {
  const head = el(
    'tr',
    null,
    columns.map((column) =>
      el('th', { scope: 'col', class: column.numeric === false ? null : 'num' }, column.label, column.unit ? ` (${column.unit})` : ''),
    ),
  );
  const shown = rows.slice(0, limit);
  const body = shown.map((row, index) =>
    el(
      'tr',
      null,
      columns.map((column, at) => {
        const value = Array.isArray(row) ? row[at] : row[column.key];

        if (column.format) {
          return el('td', { class: column.numeric === false ? null : 'num' }, column.format(value, row, index));
        }

        if (column.numeric === false) {
          return el('td', null, value === null || value === undefined ? 'unknown' : String(value));
        }

        return el('td', { class: isNumber(value) ? 'num' : 'num unknown' }, isNumber(value) ? fixed(value, column.digits ?? 3) : 'unknown');
      }),
    ),
  );
  const note = rows.length > shown.length ? `; the first ${shown.length} of ${rows.length} rows` : '';

  return el(
    'div',
    { class: 'data-table-wrap', tabindex: 0, role: 'region', 'aria-label': caption },
    el('table', { class: 'data' }, el('caption', null, `${caption}${note}`), el('thead', null, head), el('tbody', null, body)),
  );
}

/**
 * The "show as table" switch: a button that swaps `chart` for the table `table()` builds from the plotted data, and
 * back. Returns `{ button, view, refresh }`: `view` holds whichever is shown, `refresh()` rebuilds a shown table.
 */
export function tableSwitch(chart, table, name) {
  const view = el('div', { class: 'table-switch-view' }, chart);
  let shown = null;

  const button = el('button', {
    type: 'button',
    class: 'button table-switch',
    'aria-pressed': 'false',
    'aria-label': `Show ${name} as a table`,
    text: 'Table',
  });

  const render = () => {
    if (shown) {
      shown.replaceWith((shown = table()));
    }
  };

  button.addEventListener('click', () => {
    if (shown) {
      shown.replaceWith(chart);
      shown = null;
      button.setAttribute('aria-pressed', 'false');
      button.setAttribute('aria-label', `Show ${name} as a table`);
      button.textContent = 'Table';
      chart.dispatchEvent(new CustomEvent('the:shown'));
    } else {
      shown = table();
      chart.replaceWith(shown);
      button.setAttribute('aria-pressed', 'true');
      button.setAttribute('aria-label', `Show ${name} as a chart`);
      button.textContent = 'Chart';
    }
  });

  return { button, view, refresh: render };
}
