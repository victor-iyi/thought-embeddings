// What the Run page's tabs other than the Overview are drawn from: a panel titled under an icon badge with a quiet
// aside, a toolbar of controls, a line of note under an icon, a grid that lets one chart fill its row, and the styles
// they and each tab share, so every tab reads the same way.

import { el, icon, titled } from '../../parts/dom.js';
import { adopt } from '../../parts/gl/overlay.js';
import { adoptOverviewStyles } from './glance.js';

/** A panel titled `title` under the icon `glyph` in `tone`, `aside` quiet at the right of its title; `wide` spans its grid. */
export function tabPanel({ glyph, tone, title, aside, wide, className }, ...children) {
  return el(
    'section',
    { class: ['panel', 'tb-panel', wide ? 'is-wide' : null, className].filter(Boolean).join(' '), 'aria-label': title },
    el('header', null, titled('h2', glyph, title, tone, aside ? el('span', { class: 'ic-aside', text: aside }) : null)),
    children,
  );
}

/** A row of controls and words above a tab's panels; it wraps on a narrow screen. */
export function toolbar(...children) {
  return el('div', { class: 'tb-bar' }, children);
}

/** A control's label in a toolbar, under its icon. */
export function barLabel(glyph, text) {
  return el('span', { class: 'tb-label' }, icon(glyph), text);
}

/** A quiet line under an icon: what a panel holds, or why it holds nothing. */
export function note(glyph, ...children) {
  return el('p', { class: 'tb-note' }, icon(glyph), el('span', null, children));
}

/** A grid of charts in which a lone chart fills its row. */
export function chartGrid(children) {
  return el('div', { class: 'tb-charts' }, children);
}

const CSS = `
.tabs button { display: inline-flex; align-items: center; gap: 6px; }
.tabs button .icon { width: 13px; height: 13px; opacity: 0.7; }
.tabs button[aria-pressed='true'] .icon { opacity: 1; }
.tb-panel { display: grid; gap: var(--space-3); align-content: start; min-width: 0; }
.tb-bar { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2) var(--space-3); }
.tb-bar .tb-push { margin-left: auto; }
.tb-label { display: inline-flex; align-items: center; gap: 6px; color: var(--text-muted); font-size: var(--text-sm); }
.tb-label .icon { width: 13px; height: 13px; }
.tb-note { display: flex; align-items: flex-start; gap: 8px; margin: 0; color: var(--text-muted); font-size: var(--text-sm); }
.tb-note > .icon { flex: none; width: 14px; height: 14px; margin-top: 2px; }
.tb-charts { display: grid; gap: var(--space-3); grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr)); }
.tb-chart { display: grid; gap: 4px; min-width: 0; }
.tb-charts .curve.panel { border-color: transparent; background: var(--surface-sunk); box-shadow: none; }
.tb-live { display: inline-flex; align-items: center; gap: 6px; font-size: var(--text-xs); color: var(--text-muted); }
.tb-live::before { content: ''; width: 7px; height: 7px; border-radius: 50%; background: var(--role-model); }
.tb-grid { display: grid; gap: var(--space-4); grid-template-columns: repeat(12, minmax(0, 1fr)); align-items: start; }
.tb-grid > * { grid-column: span 12; min-width: 0; }
.tb-grid > .is-third { grid-column: span 4; }
.tb-grid > .is-half { grid-column: span 6; }
.tb-grid > .is-two-thirds { grid-column: span 8; }
@media (max-width: 1100px) { .tb-grid > .is-third, .tb-grid > .is-half, .tb-grid > .is-two-thirds { grid-column: span 12; } }
.tb-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.tb-jump { display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border: 1px solid var(--rule); border-radius: 999px; background: var(--surface);
  color: var(--text-muted); font: inherit; font-size: var(--text-xs); cursor: pointer; }
.tb-jump:hover { color: var(--text); border-color: var(--rule-strong); }
.tb-jump b { color: var(--text); font-variant-numeric: tabular-nums; }
.tb-jump .icon { width: 11px; height: 11px; }
.tb-mark { display: inline-flex; align-items: center; gap: 4px; padding: 1px 8px; border-radius: 999px; font-size: var(--text-xs); white-space: nowrap;
  color: var(--tone, var(--text-muted)); background: color-mix(in srgb, var(--tone, var(--text-muted)) 14%, transparent); }
.tb-mark .icon { width: 10px; height: 10px; }
.tb-sub { display: flex; align-items: center; gap: 8px; margin: var(--space-2) 0 0; color: var(--text-muted); font-size: var(--text-xs); font-weight: 600;
  letter-spacing: 0.06em; text-transform: uppercase; }
.tb-sub .icon { width: 12px; height: 12px; }
.tb-search { position: relative; display: inline-flex; align-items: center; width: min(100%, 320px); }
.tb-search .icon { position: absolute; left: 10px; width: 13px; height: 13px; color: var(--text-muted); pointer-events: none; }
.tb-search input { width: 100%; padding-left: 30px; }
.tb-toggle { display: inline-flex; align-items: center; gap: 6px; color: var(--text-muted); font-size: var(--text-sm); cursor: pointer; }
`;

/** Adopts the styles the Run page's tabs share, the Overview's tiles and checklists among them. */
export function adoptTabStyles() {
  adoptOverviewStyles();
  adopt('run-tabs', CSS);
}
