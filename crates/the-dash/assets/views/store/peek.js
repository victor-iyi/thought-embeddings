// A quick look inside one file of an artifact, from `/api/artifacts/{key}/peek`, in a sheet over the page: an array's
// type and shape, a summary of a bounded sample of its values with a small histogram, and its first rows as a table;
// or a text file's head.

import { count, el, fixed, svg } from '../../parts/dom.js';
import { heatGrid, heatLegend } from '../../parts/heatmap.js';
import { dataTable } from '../../parts/table.js';
import { bytesWords } from '../common.js';
import { fact } from '../run/data.js';

/** The histogram's size, CSS pixels. */
const [WIDTH, HEIGHT] = [320, 72];

/** A small histogram of `histogram` (`{ lo, hi, counts }`) as an SVG with its title and a text equivalent. */
function bars(histogram) {
  const counts = histogram.counts ?? [];
  const top = Math.max(1, ...counts);
  const step = WIDTH / Math.max(1, counts.length);
  const label = `Histogram of ${count(counts.reduce((a, b) => a + b, 0))} sampled values from ${fixed(histogram.lo)} to ${fixed(histogram.hi)} in ${counts.length} bins; the fullest holds ${count(top)}`;

  return el(
    'figure',
    { class: 'stack tight' },
    svg(
      'svg',
      { viewBox: `0 0 ${WIDTH} ${HEIGHT}`, width: WIDTH, height: HEIGHT, role: 'img', 'aria-label': label, tabindex: 0 },
      svg('title', { text: label }),
      counts.map((n, i) => svg('rect', { x: i * step, y: HEIGHT - (n / top) * HEIGHT, width: Math.max(1, step - 1), height: (n / top) * HEIGHT, fill: 'var(--role-model)' })),
    ),
    el('figcaption', { class: 'muted small mono', text: `${fixed(histogram.lo)} … ${fixed(histogram.hi)}` }),
  );
}

/** The first rows as a heat grid: diverging around zero when the values take both signs, viridis when they do not. */
function rowsHeat(reply) {
  const rows = reply.rows ?? [];
  const finite = rows.flat().filter((v) => typeof v === 'number' && Number.isFinite(v));

  if (finite.length === 0) {
    return null;
  }

  const [low, high] = [Math.min(...finite), Math.max(...finite)];
  const both = low < 0 && high > 0;
  const reach = Math.max(Math.abs(low), Math.abs(high));
  const range = both ? [-reach, reach] : [low, high];
  const map = both ? 'diverging' : 'viridis';
  const columns = Math.max(...rows.map((row) => row.length));
  const size = Math.max(10, Math.min(26, Math.floor(880 / Math.max(1, columns))));

  return el(
    'figure',
    { class: 'stack tight', style: { margin: 0 } },
    el(
      'div',
      { style: { overflow: 'auto' } },
      heatGrid(rows, { range, map, cell: [size, Math.max(10, Math.round(size * 0.8))], label: `The first ${rows.length} rows as colour`, title: (r, c, v) => `row ${r}, value ${c}: ${v === null ? 'NaN' : fixed(v, 4)}` }),
    ),
    heatLegend(range, map, both ? 'diverging around zero' : 'low to high'),
  );
}

/** What a peek at an array shows. */
function arrayView(reply) {
  const summary = reply.summary ?? {};
  const columns = Array.from({ length: reply.columns_shown }, (_, i) => ({ key: i, label: String(i), digits: 4 }));

  return el(
    'div',
    { class: 'stack' },
    el(
      'div',
      { class: 'grid two' },
      el(
        'div',
        { class: 'stack tight' },
        fact('type', reply.dtype),
        fact('shape', `[${reply.shape.join(', ')}] (${count(reply.values)} values)`),
        fact('summary of', summary.stride > 1 ? `${count(summary.sampled)} values, every ${count(summary.stride)}th` : `all ${count(summary.sampled)} values`),
        fact('min, mean, max', [summary.min, summary.mean, summary.max].map((v) => (v === null || v === undefined ? 'none' : fixed(v, 4))).join(', ')),
        fact('NaN', count(summary.nan ?? 0)),
      ),
      reply.histogram?.lo === null ? el('p', { class: 'muted', text: 'No finite value to draw.' }) : bars(reply.histogram),
    ),
    rowsHeat(reply),
    dataTable({
      caption: `The first ${reply.rows.length} rows${reply.row_values > reply.columns_shown ? `, the first ${reply.columns_shown} of ${reply.row_values} values each` : ''}`,
      columns,
      rows: reply.rows.map((row) => row.map((v) => (v === null ? Number.NaN : v))),
    }),
  );
}

/** What is inside `path` of artifact `key`, read from the server: an array's summary and rows, or a text's head. */
async function peekContent(key, path, context) {
  let reply;

  try {
    reply = await context.api.get(`artifacts/${encodeURIComponent(key)}/peek?path=${encodeURIComponent(path)}`);
  } catch (error) {
    return el('p', { role: 'alert', text: String(error?.message ?? error) });
  }

  if (reply.kind === 'npy') {
    return arrayView(reply);
  }

  if (reply.kind === 'text') {
    return el('div', { class: 'stack tight' }, el('pre', { class: 'mono small sx-text', tabindex: 0, text: reply.text }), reply.truncated ? el('p', { class: 'muted small', text: `The first ${bytesWords(reply.text.length)} of ${bytesWords(reply.bytes)}.` }) : null);
  }

  return el('p', { class: 'muted', text: `A binary file of ${bytesWords(reply.bytes)}; only arrays (.npy) and text are shown.` });
}

/**
 * The quick look at `path` of artifact `key`: a modal sheet over the page, its content read when it opens. Escape, the
 * close button or a click outside it closes it and calls `onClose`.
 */
export function quickLook(key, path, context, onClose) {
  const body = el('div', { class: 'sx-look-body' }, el('p', { class: 'muted', text: 'Reading…' }));
  const dialog = el(
    'dialog',
    { class: 'sx-look', 'aria-label': `Inside ${path}` },
    el(
      'header',
      { class: 'sx-look-head' },
      el('div', { class: 'stack tight' }, el('span', { class: 'sx-look-title mono', text: path }), el('span', { class: 'muted small mono', text: `in ${key.slice(0, 16)}` })),
      el('button', { type: 'button', class: 'button', text: 'Close', onclick: () => dialog.close() }),
    ),
    body,
  );

  dialog.addEventListener('close', () => {
    dialog.remove();
    onClose?.();
  });
  dialog.addEventListener('click', (event) => {
    if (event.target === dialog) {
      dialog.close();
    }
  });
  document.body.append(dialog);
  dialog.showModal();
  peekContent(key, path, context).then((node) => body.replaceChildren(node));

  return dialog;
}
