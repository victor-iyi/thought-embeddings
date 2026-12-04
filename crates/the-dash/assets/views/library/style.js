// The styles of the Library page, adopted once when it first opens: the stations of a recipe's slots, the heat grid of
// what each part needs, the part cards on their shelves, the plan shapes and the model cards. Colours are the theme's.

import { adopt } from '../../parts/gl/overlay.js';

const CSS = `
.lb-hero { display: grid; gap: var(--space-4); padding: var(--space-5); border: 1px solid var(--rule); border-radius: var(--radius); box-shadow: var(--shadow-card);
  background: radial-gradient(120% 140% at 100% 0%, color-mix(in srgb, var(--role-content) 10%, var(--surface)), var(--surface) 60%); }
.lb-hero-text h2 { margin: 0; font-size: var(--text-2xl); letter-spacing: -0.02em; }
.lb-hero-text p { margin: 4px 0 0; }
.lb-stations { position: relative; display: grid; grid-template-columns: repeat(auto-fit, minmax(96px, 1fr)); gap: var(--space-2); }
.lb-station { position: relative; display: grid; justify-items: center; gap: 4px; padding: var(--space-3) var(--space-2); border: 1px solid var(--rule); border-radius: var(--radius-small);
  background: var(--surface); color: var(--text); text-decoration: none; transition: transform var(--ease), border-color var(--ease), box-shadow var(--ease); }
.lb-station:hover { transform: translateY(-2px); border-color: color-mix(in srgb, var(--role-content) 55%, transparent); box-shadow: var(--shadow-lift); }
.lb-station:focus-visible { outline: none; box-shadow: var(--ring); }
.lb-station:not(:last-child)::after { content: ''; position: absolute; top: 50%; right: calc(-1 * var(--space-2)); width: var(--space-2); height: 2px;
  background: color-mix(in srgb, var(--role-content) 45%, transparent); }
.lb-step { display: inline-grid; place-items: center; width: 24px; height: 24px; border-radius: 50%; font-size: var(--text-xs); font-weight: var(--weight-strong);
  color: var(--role-content); background: color-mix(in srgb, var(--role-content) 14%, transparent); border: 1px solid color-mix(in srgb, var(--role-content) 35%, transparent); }
.lb-station-name { font-weight: var(--weight-strong); font-size: var(--text-sm); }
.lb-station-count { font-size: var(--text-xs); color: var(--text-muted); }

.lb-needs-wrap { overflow: auto; }
.lb-needs { display: grid; gap: 3px; align-items: end; min-width: min-content; }
.lb-needs-corner { font-size: var(--text-xs); color: var(--text-muted); align-self: end; padding-bottom: 4px; }
.lb-needs-cap { display: flex; justify-content: center; height: 128px; }
.lb-needs-cap span { writing-mode: vertical-rl; transform: rotate(180deg); font: var(--text-xs) / 1.2 var(--mono); color: var(--text-muted); white-space: nowrap; }
.lb-needs-part { display: flex; align-items: center; gap: var(--space-2); padding-right: var(--space-3); font-size: var(--text-sm); white-space: nowrap; }
.lb-needs-slot { min-width: 56px; font-size: var(--text-xs); color: var(--text-muted); }
.lb-need { display: block; height: 26px; border-radius: 5px; background: var(--surface-sunk); border: 1px solid var(--rule); }
.lb-need[data-need='all'] { background: linear-gradient(145deg, color-mix(in srgb, var(--role-content) 92%, #fff 8%), var(--role-content)); border-color: transparent; }
.lb-need[data-need='any'] { background: repeating-linear-gradient(135deg, color-mix(in srgb, var(--role-content) 55%, transparent) 0 4px, color-mix(in srgb, var(--role-content) 18%, transparent) 4px 8px); border-color: color-mix(in srgb, var(--role-content) 50%, transparent); }
.lb-needs-key { display: flex; flex-wrap: wrap; gap: var(--space-1) var(--space-4); font-size: var(--text-xs); color: var(--text-muted); }
.lb-needs-key span { display: inline-flex; align-items: center; gap: 6px; }
.lb-needs-key .lb-need { width: 16px; height: 12px; }

.lb-shelf { display: grid; gap: var(--space-3); scroll-margin-top: calc(var(--bar) + var(--space-4)); }
.lb-shelf-head { display: flex; align-items: center; gap: var(--space-3); flex-wrap: wrap; padding-bottom: var(--space-2); border-bottom: 1px solid var(--rule); }
.lb-shelf-head h2 { margin: 0; font-size: var(--text-lg); text-transform: capitalize; }
.lb-shelf-count { margin-left: auto; font-size: var(--text-xs); color: var(--text-muted); font-variant-numeric: tabular-nums; }
.lb-cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: var(--space-3); }
.lb-card { display: grid; align-content: start; gap: var(--space-2); padding: var(--space-3) var(--space-4); border: 1px solid var(--rule); border-radius: var(--radius-small);
  background: var(--surface); box-shadow: var(--shadow-card); transition: border-color var(--ease), box-shadow var(--ease); }
.lb-card:hover { border-color: var(--rule-strong); box-shadow: var(--shadow-lift); }
.lb-card-head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); }
.lb-card-name { font-weight: var(--weight-strong); font-size: var(--text-md); }
.lb-version { padding: 0 8px; border-radius: var(--radius-pill); font-size: var(--text-xs); color: var(--text-muted); background: var(--surface-sunk); border: 1px solid var(--rule); font-variant-numeric: tabular-nums; }
.lb-chips { display: flex; flex-wrap: wrap; gap: 4px; }
.lb-cap { padding: 1px 8px; border-radius: var(--radius-pill); font: var(--text-xs) / 1.6 var(--mono); color: var(--role-content); background: color-mix(in srgb, var(--role-content) 12%, transparent); }
.lb-cap-free { color: var(--role-model); background: var(--tint-model); font-family: var(--font); }
.lb-fields { display: grid; grid-template-columns: minmax(80px, auto) minmax(0, 1fr); gap: 3px var(--space-3); margin: 0; padding: var(--space-2) var(--space-3);
  border-radius: var(--radius-small); background: var(--surface-sunk); font-size: var(--text-xs); }
.lb-field { display: contents; }
.lb-fields dt { color: var(--text-muted); }
.lb-fields dd { margin: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text); }
.lb-required { color: var(--role-caution) !important; }
.lb-none { margin: 0; }
.lb-more summary { cursor: pointer; font-size: var(--text-xs); color: var(--accent); }
.lb-more .lb-fields { margin-top: 4px; }

.lb-plans { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: var(--space-3); }
.lb-plan { display: grid; gap: var(--space-2); padding: var(--space-3) var(--space-4); border: 1px solid var(--rule); border-radius: var(--radius-small); background: var(--surface-sunk);
  color: var(--text); text-decoration: none; transition: border-color var(--ease), transform var(--ease); }
a.lb-plan:hover { border-color: var(--accent); transform: translateY(-1px); }
.lb-plan-head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); }
.lb-plan-foot { display: flex; align-items: center; gap: var(--space-3); flex-wrap: wrap; font-size: var(--text-sm); }
.lb-shape { display: grid; gap: 4px; padding: var(--space-2) 0; }
.lb-shape-arm { display: flex; gap: 3px; }
.lb-shape-fold { display: grid; gap: 2px; }
.lb-shape-fold i { display: block; width: 9px; height: 6px; border-radius: 1.5px; background: var(--arm); opacity: .85; }

.lb-models { display: grid; gap: var(--space-2); }
.lb-model { display: grid; grid-template-columns: 34px minmax(0, 1fr) auto; gap: var(--space-3); align-items: center; padding: var(--space-2) var(--space-3);
  border: 1px solid var(--rule); border-radius: var(--radius-small); background: var(--surface-sunk); }
.lb-model-glyph { display: grid; place-items: center; width: 34px; height: 34px; border-radius: 9px; color: var(--role-evaluation); background: var(--tint-evaluation); }
.lb-model-glyph .icon { width: 18px; height: 18px; }
.lb-model-status { padding: 1px 9px; border-radius: var(--radius-pill); font-size: var(--text-xs); font-weight: var(--weight-medium); color: var(--text-muted); border: 1px solid var(--rule-strong); }
.lb-model[data-status='pinned'] .lb-model-status { color: var(--role-model); border-color: color-mix(in srgb, var(--role-model) 50%, transparent); background: var(--tint-model); }
@media (prefers-reduced-motion: reduce) { .lb-station, .lb-plan { transition: none; } .lb-station:hover, a.lb-plan:hover { transform: none; } }
`;

/** Adopts the Library page's styles. */
export function adoptLibraryStyles() {
  adopt('library', CSS);
}
