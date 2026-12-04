// The pieces the Overview's lower panels are drawn from, so each reads at a glance: a panel with an icon badge, stat
// tiles (an icon, a label, a value and a line under it), a checklist (each line passed, failed or unknown), the readings
// packed per role as one stacked bar, and a group of fields folded under its name. And the styles they share.

import { count, el, icon, titled } from '../../parts/dom.js';
import { adopt } from '../../parts/gl/overlay.js';
import { fact, flatten } from './data.js';
import { written } from '../common.js';

/** A panel titled with the question it answers, under an icon badge in `tone`; `area` places it in the grid. */
export function questionPanel(glyph, tone, title, children, area) {
  return el('section', { class: `panel ov-panel ov-${area}`, 'aria-label': title }, el('header', null, titled('h2', glyph, title, tone)), children);
}

/** Stat tiles from `[glyph, label, value, under]`: `under` is a quiet line below the value, or nothing. */
export function tiles(list) {
  return el(
    'div',
    { class: 'ov-tiles' },
    list.filter(Boolean).map(([glyph, label, value, under]) =>
      el('div', { class: 'ov-tile', title: under ? `${label}: ${value}, ${under}` : `${label}: ${value}` }, el('small', null, icon(glyph), label), el('b', { text: value }), under ? el('span', { text: under }) : null),
    ),
  );
}

/** The mark of a checklist line by its verdict: passed, failed, recorded without a verdict, or not known. */
const MARKS = { yes: ['done', '--role-evaluation'], no: ['alert', '--role-caution'], info: ['info', '--role-model'], unknown: ['question', '--text-muted'] };

/** A checklist from `[verdict, label, words]`, `verdict` one of `yes`, `no`, `info` or `unknown`. */
export function checklist(items) {
  return el(
    'ul',
    { class: 'ov-checks' },
    items.map(([verdict, label, words]) => {
      const [glyph, tone] = MARKS[verdict] ?? MARKS.unknown;

      return el('li', { style: { '--tone': `var(${tone})` }, dataset: { verdict } }, el('span', { class: 'ov-mark' }, icon(glyph)), el('span', { class: 'ov-check-text' }, el('b', { text: label }), el('span', { text: words })));
    }),
  );
}

/** The roles of the packed counts, in their order: name, colour, and whether a reading of it is held out. */
const ROLES = [
  ['train', '--text-muted', false],
  ['validation', '--role-caution', false],
  ['test', '--role-held-out', true],
  ['calibration', '--role-held-out', true],
];

/** The readings packed per role (`[train, validation, test, calibration]`) as one stacked bar with its key. */
export function rolesBar(packed) {
  const total = packed.reduce((sum, n) => sum + n, 0);

  return el(
    'div',
    { class: 'ov-roles' },
    el(
      'div',
      { class: 'ov-roles-bar', role: 'img', 'aria-label': ROLES.map(([name], index) => `${name} ${count(packed[index])}`).join(', ') },
      ROLES.map(([name, tone, held], index) => (packed[index] > 0 ? el('i', { class: held ? 'is-held' : null, style: { flex: String(packed[index]), '--tone': `var(${tone})` }, title: `${name}: ${count(packed[index])}` }) : null)),
      total === 0 ? el('i', { class: 'is-empty', style: { flex: '1' } }) : null,
    ),
    el(
      'div',
      { class: 'ov-roles-key' },
      ROLES.map(([name, tone, held], index) => el('span', { class: held ? 'is-held' : null, style: { '--tone': `var(${tone})` } }, el('i'), name, el('b', { text: count(packed[index]) }))),
    ),
  );
}

/** The fields of `value` folded under `caption`, with how many there are; a quiet line when it holds none. */
export function folded(caption, value) {
  const rows = flatten(value);

  if (rows.length === 0) {
    return el('p', { class: 'muted small', text: `${caption}: not recorded` });
  }

  return el('details', { class: 'ov-fold' }, el('summary', null, el('span', { text: caption }), el('span', { class: 'ov-fold-n', text: String(rows.length) })), el('div', { class: 'facts' }, rows.map(([path, inner]) => fact(path, written(inner)))));
}

const CSS = `
.ov-grid { display: grid; gap: var(--space-4); grid-template-columns: repeat(12, minmax(0, 1fr)); align-items: start; }
.ov-grid > * { grid-column: span 12; min-width: 0; }
.ov-grid > .ov-honest { grid-column: span 8; }
.ov-grid > .ov-finish { grid-column: span 4; }
.ov-grid > .ov-kept, .ov-grid > .ov-what, .ov-grid > .ov-where { grid-column: span 4; }
@media (max-width: 1200px) {
  .ov-grid > .ov-honest, .ov-grid > .ov-finish { grid-column: span 12; }
  .ov-grid > .ov-kept, .ov-grid > .ov-what, .ov-grid > .ov-where { grid-column: span 6; }
  .ov-grid > .ov-where { grid-column: span 12; }
}
@media (max-width: 760px) { .ov-grid > * { grid-column: span 12 !important; } }
.ov-panel { display: grid; gap: var(--space-3); align-content: start; }
.ov-scores { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: var(--space-3); }
.ov-score { display: grid; gap: var(--space-2); align-content: start; min-width: 0; padding: var(--space-3); border-radius: var(--radius-small); background: var(--surface-sunk); }
.ov-score-head { display: flex; align-items: center; gap: 8px; font-size: var(--text-sm); color: var(--text-muted); }
.ov-wait { display: flex; align-items: center; gap: 8px; margin: 0; color: var(--text-muted); font-size: var(--text-sm); }
.ov-wait .icon { width: 14px; height: 14px; }
.ov-status { display: flex; align-items: baseline; justify-content: space-between; gap: var(--space-2); }
.ov-status b { font-size: 1.35rem; font-weight: 650; letter-spacing: -0.01em; }
.ov-status span { font-size: var(--text-sm); color: var(--text-muted); font-variant-numeric: tabular-nums; }
.ov-tiles { display: grid; grid-template-columns: repeat(auto-fill, minmax(110px, 1fr)); gap: var(--space-2); }
.ov-tile { display: grid; gap: 2px; min-width: 0; padding: var(--space-2) var(--space-3); border-radius: var(--radius-small); background: var(--surface-sunk); }
.ov-tile small { display: inline-flex; align-items: center; gap: 5px; font-size: var(--text-xs); color: var(--text-muted); }
.ov-tile small .icon { width: 12px; height: 12px; }
.ov-tile b { overflow: hidden; font-size: 1.05rem; font-weight: 600; text-overflow: ellipsis; white-space: nowrap; font-variant-numeric: tabular-nums; }
.ov-tile > span { overflow: hidden; font-size: var(--text-xs); color: var(--text-muted); text-overflow: ellipsis; white-space: nowrap; }
.ov-checks { display: grid; gap: var(--space-2); margin: 0; padding: 0; list-style: none; }
.ov-checks li { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 10px; align-items: start; }
.ov-mark { display: grid; place-items: center; width: 22px; height: 22px; border-radius: 50%; color: var(--tone); background: color-mix(in srgb, var(--tone) 15%, transparent); }
.ov-mark .icon { width: 13px; height: 13px; }
.ov-check-text { display: grid; gap: 1px; font-size: var(--text-sm); }
.ov-check-text span { color: var(--text-muted); font-size: var(--text-xs); overflow-wrap: anywhere; }
.ov-roles { display: grid; gap: var(--space-2); }
.ov-roles-bar { display: flex; gap: 2px; height: 12px; border-radius: 6px; overflow: hidden; background: var(--surface-sunk); }
.ov-roles-bar i { background: color-mix(in srgb, var(--tone) 70%, transparent); }
.ov-roles-bar i.is-held { background: repeating-linear-gradient(135deg, var(--tone) 0 4px, color-mix(in srgb, var(--tone) 55%, transparent) 4px 8px); }
.ov-roles-bar i.is-empty { background: transparent; }
.ov-roles-key { display: flex; flex-wrap: wrap; gap: 4px 12px; font-size: var(--text-xs); color: var(--text-muted); }
.ov-roles-key span { display: inline-flex; align-items: center; gap: 5px; }
.ov-roles-key i { width: 8px; height: 8px; border-radius: 2px; background: var(--tone); }
.ov-roles-key b { color: var(--text); font-variant-numeric: tabular-nums; }
.ov-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.ov-fold { border-top: 1px solid var(--rule); padding-top: var(--space-2); }
.ov-fold > summary { display: flex; align-items: center; gap: 8px; cursor: pointer; font-size: var(--text-sm); color: var(--text-muted); list-style-position: inside; }
.ov-fold > summary:hover { color: var(--text); }
.ov-fold-n { padding: 0 7px; border-radius: 999px; background: var(--surface-sunk); font-size: var(--text-xs); }
.ov-fold[open] > summary { margin-bottom: var(--space-2); color: var(--text); }
`;

/** Adopts the Overview's styles. */
export function adoptOverviewStyles() {
  adopt('run-overview', CSS);
}
