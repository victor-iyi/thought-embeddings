// The top of Now: the whole state at one glance. A ring of every run by state (each state a colour and a glyph, its
// count beside it, a click lists those runs), and tiles for what is open, the plans in motion, what needs attention
// and what just finished, each a jump to its section or page.

import { count, el, icon, iconBadge, svg } from '../../parts/dom.js';
import { STATES } from '../runs/strip.js';

/** The ring of `counts` (state -> runs), with the total in its middle. */
function ring(counts) {
  const total = Object.values(counts).reduce((sum, n) => sum + n, 0);
  const [r, width] = [42, 12];
  const length = 2 * Math.PI * r;
  const figure = svg('svg', { class: 'np-ring', viewBox: '0 0 120 120', role: 'img', 'aria-label': STATES.filter(([state]) => counts[state]).map(([state]) => `${counts[state]} ${state}`).join(', ') || 'no run' });
  let at = 0;

  figure.append(svg('circle', { cx: 60, cy: 60, r, class: 'np-ring-track', 'stroke-width': width }));

  for (const [state, , token] of STATES) {
    const n = counts[state] ?? 0;

    if (n > 0 && total > 0) {
      const share = (n / total) * length;
      figure.append(svg('circle', { cx: 60, cy: 60, r, class: 'np-ring-part', 'stroke-width': width, stroke: `var(${token})`, 'stroke-dasharray': `${Math.max(0, share - 1.5)} ${length}`, 'stroke-dashoffset': -at, transform: 'rotate(-90 60 60)' }, svg('title', { text: `${n} ${state}` })));
      at += share;
    }
  }

  figure.append(svg('text', { x: 60, y: 60, class: 'np-ring-total', text: count(total) }), svg('text', { x: 60, y: 77, class: 'np-ring-word', text: 'runs' }));

  return figure;
}

/** A tile: an icon, a number, its words, and where a click goes: an address, or a section of this page to scroll to. */
function tile(glyph, value, words, to, tone, extra = null) {
  const parts = [iconBadge(glyph, tone, 'ic-badge is-large'), el('b', { text: value }), el('span', { class: 'np-tile-words', text: words }), extra];
  const style = { '--tone': `var(${tone})` };

  return typeof to === 'string'
    ? el('a', { class: 'np-tile', href: to, style }, ...parts)
    : el('button', { type: 'button', class: 'np-tile', style, onclick: () => to?.scrollIntoView({ behavior: 'smooth', block: 'start' }) }, ...parts);
}

/** The pulse of `now`: the state ring with its legend, and the four tiles; `sections` are the page's sections a tile scrolls to. */
export function pulse(now, { attention, finished, sections }) {
  const counts = now?.counts ?? {};
  const live = (now?.live ?? []).length;
  const plans = now?.matrices ?? [];
  const [done, total] = plans.reduce(([a, b], plan) => [a + (plan.finished ?? 0), b + (plan.total ?? 0)], [0, 0]);
  const progress = total > 0 ? el('span', { class: 'np-progress', 'aria-hidden': 'true' }, el('i', { style: { width: `${((done / total) * 100).toFixed(1)}%` } })) : null;

  return el(
    'section',
    { class: 'np', 'aria-label': 'Everything at a glance' },
    el(
      'div',
      { class: 'np-states' },
      ring(counts),
      el(
        'ul',
        { class: 'np-legend' },
        STATES.filter(([state]) => counts[state]).map(([state, glyph, token]) =>
          el('li', null, el('a', { href: `#/runs?q=${encodeURIComponent(`state:${state}`)}`, style: { '--tone': `var(${token})` }, title: `List the ${state} runs` }, el('span', { class: 'np-dot' }, icon(glyph)), el('b', { text: count(counts[state]) }), state)),
        ),
      ),
    ),
    el(
      'div',
      { class: 'np-tiles' },
      tile('activity', count(live), live === 1 ? 'run open' : 'runs open', sections.live, '--role-model'),
      tile('grid', total > 0 ? `${done}/${total}` : '0', plans.length === 1 ? 'plan in motion' : 'plans in motion', plans[0] ? `#/matrix?plan=${plans[0].plan}` : '#/matrix', '--series-3', progress),
      tile(attention > 0 ? 'alert' : 'done', count(attention), attention === 0 ? 'all clear' : 'need you', sections.attention, attention > 0 ? '--role-caution' : '--role-evaluation'),
      tile('flag', count(finished), 'just finished', sections.finished, '--role-evaluation'),
    ),
  );
}
