// A look inside one file of an artifact, from `/api/artifacts/{key}/peek`: an array's type and shape, a summary of a
// bounded sample of its values with a small histogram, and its first rows as a table; or a text file's head.

import { count, el, fixed, svg } from '../../parts/dom.js';
import { dataTable } from '../../parts/table.js';
import { bytesWords } from '../common.js';
import { fact, panel } from '../run/data.js';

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
    dataTable({
      caption: `The first ${reply.rows.length} rows${reply.row_values > reply.columns_shown ? `, the first ${reply.columns_shown} of ${reply.row_values} values each` : ''}`,
      columns,
      rows: reply.rows.map((row) => row.map((v) => (v === null ? Number.NaN : v))),
    }),
  );
}

/** The peek panel of `path` in artifact `key`. */
export async function peekPanel(key, path, context) {
  let reply;

  try {
    reply = await context.api.get(`artifacts/${encodeURIComponent(key)}/peek?path=${encodeURIComponent(path)}`);
  } catch (error) {
    return panel(`Inside ${path}`, el('p', { role: 'alert', text: String(error?.message ?? error) }), true);
  }

  const content =
    reply.kind === 'npy'
      ? arrayView(reply)
      : reply.kind === 'text'
        ? el('div', { class: 'stack tight' }, el('pre', { class: 'mono small', tabindex: 0, style: { 'max-height': '24em', overflow: 'auto', 'white-space': 'pre-wrap' }, text: reply.text }), reply.truncated ? el('p', { class: 'muted small', text: `The first ${bytesWords(reply.text.length)} of ${bytesWords(reply.bytes)}.` }) : null)
        : el('p', { class: 'muted', text: `A binary file of ${bytesWords(reply.bytes)}; only arrays (.npy) and text are shown.` });

  return panel(`Inside ${path}`, content, true);
}
