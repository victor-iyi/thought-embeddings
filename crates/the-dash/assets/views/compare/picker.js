// The Compare page's picker, shown when fewer than two runs are named: every run as a table row with a box to tick.

import { badge, roleChip, stateChip } from '../../parts/chips.js';
import { el, emptyState } from '../../parts/dom.js';
import { nextStep } from '../common.js';
import { compactScoreBar } from '../../parts/scorebar.js';
import { matches } from '../runs.js';
/** The fewest and most runs one comparison takes, as the API bounds it. */
export const RUNS = [2, 8];

/**
 * The picker shown when fewer than two runs are named: the runs as a table (state, run, arm, held out, seed and the
 * selection score as a compact bar), each row with a box to tick, so a choice is made knowing what each run is.
 */
export function picker(context, scratch) {
  const picked = new Set();
  const rows = [...context.stream.runs.values()].filter((row) => matches(row, '', scratch)).sort((a, b) => a.name.localeCompare(b.name));
  const counted = el('span', { class: 'muted small', role: 'status', text: 'none picked' });
  const go = el('button', {
    type: 'button',
    class: 'button',
    text: 'Compare',
    disabled: true,
    onclick: () => context.navigate(`#/compare?runs=${[...picked].map(encodeURIComponent).join(',')}`),
  });
  const line = (row) =>
    el(
      'tr',
      null,
      el(
        'td',
        null,
        el('input', {
          type: 'checkbox',
          'aria-label': `pick ${row.name}`,
          onchange: (event) => {
            if (event.target.checked) {
              picked.add(row.key);
            } else {
              picked.delete(row.key);
            }

            go.disabled = picked.size < RUNS[0] || picked.size > RUNS[1];
            counted.textContent = picked.size === 0 ? 'none picked' : `${picked.size} picked${picked.size > RUNS[1] ? `: at most ${RUNS[1]}` : ''}`;
          },
        }),
      ),
      el('td', null, stateChip(row.state)),
      el('td', null, el('span', { class: 'row' }, el('a', { href: `#/run/${encodeURIComponent(row.key)}`, text: row.name }), row.scratch ? badge('scratch') : null)),
      el('td', null, row.arm),
      el('td', null, roleChip('held_out', row.held_out)),
      el('td', { class: 'num' }, String(row.seed)),
      el('td', null, row.selection ? compactScoreBar(row.selection.metric, { source: row.selection.source, role: 'validation', scratch: row.scratch }) : el('span', { class: 'muted', text: 'none yet' })),
    );

  return el(
    'div',
    { class: 'stack' },
    el(
      'div',
      { class: 'page-head' },
      el('p', { class: 'lede', text: 'Pick two to eight runs, or select them on the Runs page and press c.' }),
      el('div', { class: 'row' }, counted, go),
    ),
    el('a', { class: 'small', href: scratch ? '#/compare' : '#/compare?scratch=yes', text: scratch ? 'leave scratch runs out' : 'show scratch runs too' }),
    rows.length === 0
      ? emptyState({ title: 'No runs to compare yet', body: 'Compare lays two to eight runs side by side once the store holds them.', actions: [nextStep('Train a run', '#/ops/train')].filter(Boolean) })
      : el(
          'div',
          { class: 'data-table-wrap page-table', role: 'region', 'aria-label': 'Runs to compare', tabindex: 0, style: { '--table-top': '260px' } },
          el(
            'table',
            { class: 'data' },
            el('caption', { text: 'Runs this store knows' }),
            el('thead', null, el('tr', null, el('th', { scope: 'col', 'aria-label': 'Pick' }), ['State', 'Run', 'Arm', 'Held out'].map((text) => el('th', { scope: 'col', text })), el('th', { scope: 'col', class: 'num', text: 'Seed' }), el('th', { scope: 'col', text: 'Selection (validation)' }))),
            el('tbody', null, rows.map(line)),
          ),
        ),
  );
}
