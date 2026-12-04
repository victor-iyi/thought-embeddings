// The Compare page's picking: the runs compared as cards, and the picker shown when fewer than two runs are named: a tray of eight slots that fill with the runs
// picked (each in the colour it will carry in the comparison), a filter, and every run as a table row a click picks.

import { badge, roleChip, stateChip } from '../../parts/chips.js';
import { el, emptyState, icon } from '../../parts/dom.js';
import { adopt } from '../../parts/gl/overlay.js';
import { compactScoreBar } from '../../parts/scorebar.js';
import { SERIES_STYLE, swatch } from '../../parts/series.js';
import { nextStep } from '../common.js';
import { matches } from '../runs.js';

/** The fewest and most runs one comparison takes, as the API bounds it. */
export const RUNS = [2, 8];

/**
 * The picker shown when fewer than two runs are named: the tray of picked runs with Compare beside it, a filter, and
 * the runs as a table (state, run, arm, held out, seed and the selection score as a compact bar), so a choice is made
 * knowing what each run is.
 */
export function picker(context, scratch) {
  adopt('compare-picker', CSS);

  const picked = [];
  const all = [...context.stream.runs.values()].filter((row) => matches(row, '', scratch)).sort((a, b) => a.name.localeCompare(b.name));
  const byKey = new Map(all.map((row) => [row.key, row]));
  const tray = el('ol', { class: 'cp-slots', 'aria-label': 'Runs picked' });
  const counted = el('span', { class: 'cp-count', role: 'status' });
  const go = el('button', { type: 'button', class: 'button', onclick: () => context.navigate(`#/compare?runs=${picked.map(encodeURIComponent).join(',')}`) }, icon('arrows'), 'Compare');
  const body = el('tbody');
  const filter = el('input', { type: 'search', placeholder: 'filter: name, arm, held:S01', 'aria-label': 'Filter runs', oninput: () => drawRows() });

  /** Picks `key`, or puts it back when it is picked. */
  const toggle = (key) => {
    const at = picked.indexOf(key);

    if (at >= 0) {
      picked.splice(at, 1);
    } else if (picked.length < RUNS[1]) {
      picked.push(key);
    }

    draw();
  };

  /** The tray: one slot per run a comparison can take, the picked ones filled in their colour. */
  const drawTray = () => {
    tray.replaceChildren(
      ...Array.from({ length: RUNS[1] }, (_, index) => {
        const key = picked[index];
        const style = { '--tone': `var(${SERIES_STYLE[index % SERIES_STYLE.length].token})` };

        if (!key) {
          return el('li', { class: 'cp-slot is-empty', style, title: index < RUNS[0] ? 'pick a run' : 'room for one more' }, el('span', { class: 'cp-n', text: String(index + 1) }));
        }

        const row = byKey.get(key);

        return el(
          'li',
          { class: 'cp-slot', style, title: row?.name ?? key },
          el('span', { class: 'cp-n', text: String(index + 1) }),
          el('span', { class: 'cp-name', text: row ? `${row.arm} · ${row.held_out} · s${row.seed}` : key }),
          el('button', { type: 'button', class: 'cp-remove', 'aria-label': `put back ${row?.name ?? key}`, onclick: () => toggle(key) }, icon('cross')),
        );
      }),
    );

    const ready = picked.length >= RUNS[0];
    go.disabled = !ready;
    go.classList.toggle('primary', ready);
    counted.replaceChildren(el('b', { text: String(picked.length) }), ` of ${RUNS[1]} picked`, ready ? '' : el('span', { class: 'muted', text: ` · pick ${RUNS[0] - picked.length} more` }));
  };

  /** The rows that pass the filter, a picked one marked with its slot's colour. */
  const drawRows = () => {
    const words = filter.value.trim();

    body.replaceChildren(
      ...all
        .filter((row) => matches(row, words, true))
        .map((row) => {
          const at = picked.indexOf(row.key);
          const full = at < 0 && picked.length >= RUNS[1];

          return el(
            'tr',
            {
              class: at >= 0 ? 'is-picked' : full ? 'is-full' : null,
              style: at >= 0 ? { '--tone': `var(${SERIES_STYLE[at % SERIES_STYLE.length].token})` } : null,
              onclick: (event) => {
                if (!event.target.closest('a, input')) {
                  toggle(row.key);
                }
              },
            },
            el('td', null, el('input', { type: 'checkbox', checked: at >= 0, disabled: full, 'aria-label': `pick ${row.name}`, onchange: () => toggle(row.key) })),
            el('td', null, stateChip(row.state)),
            el('td', null, el('span', { class: 'row' }, el('a', { href: `#/run/${encodeURIComponent(row.key)}`, text: row.name }), row.scratch ? badge('scratch') : null)),
            el('td', null, row.arm),
            el('td', null, roleChip('held_out', row.held_out)),
            el('td', { class: 'num' }, String(row.seed)),
            el('td', null, row.selection ? compactScoreBar(row.selection.metric, { source: row.selection.source, role: 'validation', scratch: row.scratch }) : el('span', { class: 'muted', text: 'none yet' })),
          );
        }),
    );
  };

  const draw = () => {
    drawTray();
    drawRows();
  };

  if (all.length === 0) {
    return emptyState({ title: 'No runs to compare yet', body: 'Compare lays two to eight runs side by side once the store holds them.', actions: [nextStep('Train a run', '#/ops/train')].filter(Boolean) });
  }

  draw();

  return el(
    'div',
    { class: 'stack' },
    el(
      'section',
      { class: 'cp-tray', 'aria-label': 'Pick runs to compare' },
      el('div', { class: 'cp-tray-head' }, el('div', { class: 'cp-title' }, el('b', { text: 'Pick 2 to 8 runs' }), el('span', { class: 'muted small' }, 'click rows below · or select on ', el('a', { href: '#/runs', text: 'Runs' }), ' and press ', el('kbd', { text: 'c' }))), el('div', { class: 'row' }, counted, go)),
      tray,
    ),
    el(
      'div',
      { class: 'page-head' },
      el('label', { class: 'runs-search cp-search' }, icon('search'), filter),
      el('a', { class: 'small', href: scratch ? '#/compare' : '#/compare?scratch=yes', text: scratch ? 'leave scratch runs out' : 'show scratch runs too' }),
    ),
    el(
      'div',
      { class: 'data-table-wrap page-table', role: 'region', 'aria-label': 'Runs to compare', tabindex: 0, style: { '--table-top': '330px' } },
      el(
        'table',
        { class: 'data cp-table' },
        el('caption', { text: 'Runs this store knows' }),
        el('thead', null, el('tr', null, el('th', { scope: 'col', 'aria-label': 'Pick' }), ['State', 'Run', 'Arm', 'Held out'].map((text) => el('th', { scope: 'col', text })), el('th', { scope: 'col', class: 'num', text: 'Seed' }), el('th', { scope: 'col', text: 'Selection (validation)' }))),
        body,
      ),
    ),
  );
}

/** The runs compared, as cards in their series colours, with a link back to the picker to change them. */
export function chosen(rows) {
  adopt('compare-picker', CSS);

  return el(
    'div',
    { class: 'cp-chosen' },
    rows.map((row, index) => {
      const style = SERIES_STYLE[index % SERIES_STYLE.length];

      return el(
        'a',
        { class: 'cp-card', href: `#/run/${encodeURIComponent(row.key)}`, style: { '--tone': `var(${style.token})` }, title: row.name },
        el('span', { class: 'cp-card-top' }, el('span', { class: 'cp-n', text: String(index + 1) }), swatch(style), stateChip(row.state), row.scratch ? badge('scratch') : null),
        el('b', { class: 'cp-card-name', text: `${row.arm} · seed ${row.seed}` }),
        el('span', { class: 'cp-card-where' }, roleChip('held_out', row.held_out), el('span', { class: 'muted small', text: row.experiment })),
      );
    }),
    el('a', { class: 'cp-card cp-change', href: '#/compare' }, icon('reset'), 'pick other runs'),
  );
}

const CSS = `
.cp-tray { display: grid; gap: var(--space-3); padding: var(--space-4) var(--space-5); border: 1px solid var(--rule); border-radius: var(--radius); box-shadow: var(--shadow-card);
  background: radial-gradient(120% 160% at 0% 0%, color-mix(in srgb, var(--role-model) 8%, var(--surface)), var(--surface) 55%); }
.cp-tray-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: var(--space-3); }
.cp-title { display: grid; gap: 2px; }
.cp-title kbd { font-size: var(--text-xs); }
.cp-count { font-size: var(--text-sm); color: var(--text-muted); }
.cp-count b { color: var(--text); }
.cp-slots { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: var(--space-2); margin: 0; padding: 0; list-style: none; }
.cp-slot { display: flex; align-items: center; gap: 8px; min-width: 0; height: 40px; padding: 0 6px 0 6px; border-radius: 10px; border: 1px solid color-mix(in srgb, var(--tone) 45%, var(--rule));
  background: color-mix(in srgb, var(--tone) 10%, var(--surface)); }
.cp-slot.is-empty { border: 1px dashed var(--rule); background: transparent; }
.cp-n { display: grid; place-items: center; flex: none; width: 24px; height: 24px; border-radius: 50%; font-size: var(--text-xs); font-weight: 600; color: var(--surface); background: var(--tone); }
.cp-slot.is-empty .cp-n { color: var(--text-muted); background: var(--surface-sunk); }
.cp-name { flex: 1; min-width: 0; overflow: hidden; font-size: var(--text-sm); text-overflow: ellipsis; white-space: nowrap; }
.cp-remove { display: grid; place-items: center; width: 22px; height: 22px; padding: 0; border: 0; border-radius: 6px; background: transparent; color: var(--text-muted); cursor: pointer; }
.cp-remove:hover { background: var(--surface-sunk); color: var(--text); }
.cp-remove .icon { width: 10px; height: 10px; }
.cp-chosen { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: var(--space-2); }
.cp-card { display: grid; gap: 6px; padding: var(--space-3); border: 1px solid var(--rule); border-top: 3px solid var(--tone); border-radius: 10px; background: var(--surface);
  color: var(--text); text-decoration: none; transition: border-color 120ms ease, transform 120ms ease; }
.cp-card:hover { transform: translateY(-1px); border-color: color-mix(in srgb, var(--tone) 50%, var(--rule)); border-top-color: var(--tone); }
.cp-card-top { display: flex; align-items: center; gap: 8px; }
.cp-card-name { font-size: var(--text-md); }
.cp-card-where { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.cp-change { --tone: var(--rule); place-content: center; justify-items: center; color: var(--text-muted); border-style: dashed; border-top-style: dashed; }
.cp-change .icon { width: 16px; height: 16px; }
.cp-table tbody tr { cursor: pointer; }
.cp-search { width: min(100%, 360px); }
@media (max-width: 760px) { .cp-slots { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
.cp-table tbody tr.is-picked { box-shadow: inset 3px 0 0 var(--tone); background: color-mix(in srgb, var(--tone) 8%, transparent); }
.cp-table tbody tr.is-full { opacity: 0.55; cursor: default; }
`;
