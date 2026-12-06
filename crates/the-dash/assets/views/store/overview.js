// The store at a glance and its housekeeping: the total over a capacity bar split by namespace, the tiles of what it
// holds, and what a collection would free as a ring of kept, spared and reclaimable artifacts beside the local areas'
// sizes and the shell commands that print the same. Every number is the live `/api/store` read, with its source.

import { count, el, svg } from '../../parts/dom.js';
import { bytesWords, copyable, liveChip, unsourced } from '../common.js';
import { tone } from './explorer.js';

/** The capacity bar: one segment per namespace, sized by its bytes, each named in the legend under it. */
function capacityBar(spaces, total) {
  const shown = spaces.filter((space) => space.bytes > 0);

  return el(
    'div',
    { class: 'sx-capacity' },
    el(
      'div',
      { class: 'sx-capacity-bar', role: 'img', 'aria-label': `The store by namespace: ${shown.map((space) => `${space.name} ${bytesWords(space.bytes)}`).join(', ')}` },
      shown.map((space) => el('span', { title: `${space.name}: ${bytesWords(space.bytes)} in ${count(space.artifacts)} artifacts`, style: { 'flex-grow': String(space.bytes / Math.max(1, total)), '--tone': tone(space.name) } })),
    ),
    el(
      'ul',
      { class: 'sx-legend' },
      shown.map((space) =>
        el('li', null, el('span', { class: 'sx-dot', style: { '--tone': tone(space.name) } }), el('b', { text: space.name }), el('span', { class: 'muted', text: `${bytesWords(space.bytes)} · ${((space.bytes / Math.max(1, total)) * 100).toFixed(space.bytes / total < 0.01 ? 1 : 0)}%` })),
      ),
    ),
  );
}

/** A tile: one number, its label and a line under it. */
function tile(value, label, note, accent) {
  return el('div', { class: 'sx-tile', dataset: { accent: accent ?? '' } }, el('span', { class: 'sx-tile-label', text: label }), el('span', { class: 'sx-tile-value', text: value }), note ? el('span', { class: 'sx-tile-note', text: note }) : null);
}

/** The head of the page: the store's size, its bar and its tiles. */
export function overview(spaces, totals, collection) {
  if (totals === false) {
    return el('section', { class: 'panel' }, unsourced("The store's totals"));
  }

  const total = totals?.bytes ?? spaces.reduce((sum, space) => sum + space.bytes, 0);
  const reclaim = collection && !collection.error ? collection : null;

  return el(
    'section',
    { class: 'sx-overview', 'aria-label': 'The store at a glance' },
    el(
      'div',
      { class: 'sx-overview-head' },
      el('div', { class: 'sx-total' }, el('span', { class: 'sx-total-value', text: bytesWords(total) }), el('span', { class: 'sx-total-label', text: `in ${count(totals?.artifacts ?? 0)} artifacts across ${spaces.length} namespaces` })),
      totals?.source ? liveChip(totals.source) : null,
    ),
    capacityBar(spaces, total),
    el(
      'div',
      { class: 'sx-tiles' },
      tile(count(totals?.artifacts ?? 0), 'Artifacts', `${count(spaces.reduce((sum, space) => sum + space.kinds.length, 0))} kinds`),
      tile(count(totals?.pins ?? 0), 'Pins', reclaim ? `keep ${count(reclaim.kept)} artifacts` : null, 'model'),
      tile(reclaim ? bytesWords(reclaim.bytes) : '—', 'Reclaimable', reclaim ? `${count(reclaim.artifacts)} artifacts no pin reaches` : 'no collection report', reclaim && reclaim.bytes > 0 ? 'caution' : ''),
      tile(count(totals?.unreadable ?? 0), 'Unreadable', `${count(totals?.quarantined ?? 0)} quarantined`, (totals?.unreadable ?? 0) > 0 ? 'danger' : ''),
    ),
  );
}

/** The ring of a collection: reachable, spared and reclaimable artifacts as arcs of one circle. */
function ring(collection) {
  const parts = [
    { n: collection.kept ?? 0, token: '--role-model', words: 'kept by a pin' },
    { n: collection.spared ?? 0, token: '--role-evaluation', words: 'spared: younger than an hour' },
    { n: collection.artifacts ?? 0, token: '--role-caution', words: 'reclaimable' },
  ];
  const all = Math.max(1, parts.reduce((sum, part) => sum + part.n, 0));
  const [r, width] = [42, 12];
  const length = 2 * Math.PI * r;
  let offset = 0;
  const arcs = parts.map((part) => {
    const share = (part.n / all) * length;
    const arc = svg('circle', { r, cx: 60, cy: 60, fill: 'none', stroke: `var(${part.token})`, 'stroke-width': width, 'stroke-dasharray': `${Math.max(0, share - (part.n > 0 ? 2 : 0))} ${length}`, 'stroke-dashoffset': -offset, transform: 'rotate(-90 60 60)', 'stroke-linecap': 'butt' }, svg('title', { text: `${count(part.n)} ${part.words}` }));
    offset += share;

    return arc;
  });

  return el(
    'div',
    { class: 'sx-ring' },
    svg(
      'svg',
      { viewBox: '0 0 120 120', width: 132, height: 132, role: 'img', 'aria-label': parts.map((part) => `${count(part.n)} ${part.words}`).join(', ') },
      svg('circle', { r, cx: 60, cy: 60, fill: 'none', stroke: 'var(--surface-sunk)', 'stroke-width': width }),
      arcs,
      svg('text', { x: 60, y: 58, 'text-anchor': 'middle', class: 'sx-ring-value', text: bytesWords(collection.bytes) }),
      svg('text', { x: 60, y: 74, 'text-anchor': 'middle', class: 'sx-ring-label', text: 'to free' }),
    ),
    el('ul', { class: 'sx-ring-key' }, parts.map((part) => el('li', null, el('span', { class: 'sx-dot', style: { '--tone': `var(${part.token})` } }), el('b', { text: count(part.n) }), el('span', { class: 'muted', text: part.words })))),
  );
}

/** The housekeeping panel: the collection's ring, the local areas and the commands that print the same. */
export function housekeeping(collection, areas) {
  const areaTotal = Math.max(1, areas.reduce((sum, area) => sum + (area.bytes ?? 0), 0));
  let report;

  if (collection === false) {
    report = unsourced('The collection report');
  } else if (!collection) {
    report = el('p', { class: 'muted', text: 'The store sent no collection report.' });
  } else if (collection.error) {
    report = el('p', { role: 'alert', text: `A collection cannot be judged here: ${collection.error}` });
  } else {
    report = el(
      'div',
      { class: 'stack tight' },
      ring(collection),
      el('p', { class: 'muted small', text: `A collection would also remove ${count(collection.stale_staging)} stale staging folders and ${count(collection.old_quarantine)} old quarantined copies.` }),
      el('div', { class: 'row' }, liveChip(collection.source)),
    );
  }

  return el(
    'section',
    { class: 'panel sx-house', 'aria-label': 'Housekeeping' },
    el('header', null, el('h2', { text: 'Housekeeping' }), el('span', { class: 'muted small', text: 'read-only: the page never removes an artifact' })),
    el(
      'div',
      { class: 'sx-house-grid' },
      el('div', { class: 'stack tight' }, el('h3', { text: 'What a collection would free' }), report),
      el(
        'div',
        { class: 'stack tight' },
        el('h3', { text: 'Local areas' }),
        areas.length > 0
          ? el(
              'ul',
              { class: 'sx-areas' },
              areas.map((area) => el('li', null, el('span', { class: 'mono', text: area.area }), el('span', { class: 'num', text: bytesWords(area.bytes) }), el('span', { class: 'sx-share' }, el('span', { style: { width: `${Math.max(1, ((area.bytes ?? 0) / areaTotal) * 100).toFixed(1)}%` } })))),
            )
          : el('p', { class: 'muted small', text: 'None.' }),
        el('h3', { text: 'From a shell' }),
        el('div', { class: 'stack tight' }, el('p', { class: 'muted small', text: '`gc` only reports until given `--apply`.' }), ['the store status', 'the store ls', 'the store gc'].map((command) => copyable(command))),
      ),
    ),
  );
}
