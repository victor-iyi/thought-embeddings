// The styles of the Space page, the Run page's Properties and Probes tabs and Compare's spaces, adopted once by
// whichever opens first: the stage and its side panel, the legend, the property cards, the probes chart and the
// neighbour list. Colours are the theme's tokens, so light and dark both read.

import { adopt } from '../../parts/gl/overlay.js';

const CSS = `
.space { display: grid; grid-template-columns: minmax(0, 1fr) minmax(300px, 380px); gap: var(--space-4); align-items: start; }
.space-main { display: grid; gap: var(--space-3); min-width: 0; }
.space-side { display: grid; gap: var(--space-4); min-width: 0; position: sticky; top: var(--space-4); max-height: calc(100vh - var(--bar) - var(--space-6)); overflow: auto; padding-right: 2px; }
.space .gl-stage { height: min(72vh, 760px); min-height: 380px; border: 1px solid var(--rule); box-shadow: var(--shadow-card); }
.space-toolbar { display: flex; flex-wrap: wrap; gap: var(--space-2) var(--space-3); align-items: center; }
.space-toolbar label { display: inline-flex; gap: var(--space-2); align-items: center; color: var(--text-muted); font-size: var(--text-sm); }
.space-toolbar select { min-height: var(--control-small); }
.space-stats { display: flex; flex-wrap: wrap; gap: var(--space-1) var(--space-4); color: var(--text-muted); font-size: var(--text-sm); }
.space-stats b { color: var(--text); font-weight: var(--weight-medium); font-variant-numeric: tabular-nums; }
@media (max-width: 1100px) { .space { grid-template-columns: minmax(0, 1fr); } .space-side { position: static; max-height: none; } }

.legend { display: flex; flex-wrap: wrap; gap: 6px; }
.legend-item { display: inline-flex; align-items: center; gap: 6px; min-height: 26px; padding: 2px 10px 2px 8px; border: 1px solid var(--rule);
  border-radius: var(--radius-pill); background: var(--surface); color: var(--text); font-size: var(--text-sm); cursor: pointer;
  transition: opacity var(--ease), border-color var(--ease), background var(--ease); }
.legend-item:hover { border-color: var(--rule-strong); background: var(--surface-hover); }
.legend-item:focus-visible { outline: none; box-shadow: var(--ring); }
.legend-item[aria-pressed='false'] { opacity: .42; }
.legend-item[aria-pressed='false'] .legend-swatch { background: transparent !important; }
.legend-swatch { width: 10px; height: 10px; border-radius: 50%; box-shadow: inset 0 0 0 1.5px color-mix(in srgb, #000 18%, transparent); flex: none; }
.legend-count { color: var(--text-muted); font-variant-numeric: tabular-nums; font-size: var(--text-xs); }

.props { display: grid; gap: var(--space-2); }
.prop { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 2px var(--space-3); padding: var(--space-3); border: 1px solid var(--rule);
  border-left: 3px solid var(--prop-tone, var(--rule-strong)); border-radius: var(--radius-small); background: var(--surface); }
.prop:focus-visible { outline: none; box-shadow: var(--ring); }
.prop[data-status='pass'] { --prop-tone: var(--role-model); }
.prop[data-status='fail'] { --prop-tone: var(--role-held-out); }
.prop[data-status='needs'] { --prop-tone: var(--role-caution); }
.prop[data-status='untestable'] { --prop-tone: var(--role-chance); }
.prop-name { font-weight: var(--weight-strong); text-transform: capitalize; }
.prop-status { display: inline-flex; gap: 4px; align-items: center; justify-self: end; align-self: start; white-space: nowrap; padding: 1px 8px; border-radius: var(--radius-pill);
  font-size: var(--text-xs); font-weight: var(--weight-medium); color: var(--prop-tone); background: color-mix(in srgb, var(--prop-tone) 13%, transparent); }
.prop-status .icon { width: 11px; height: 11px; }
.prop-number { grid-column: 1 / -1; display: flex; flex-wrap: wrap; align-items: baseline; gap: 2px var(--space-3); }
.prop-value { font-size: var(--text-xl); font-weight: var(--weight-strong); font-variant-numeric: tabular-nums; letter-spacing: -0.01em; }
.prop-detail { grid-column: 1 / -1; color: var(--text-muted); font-size: var(--text-sm); }
.prop-note { grid-column: 1 / -1; font-size: var(--text-sm); }

.probes-chart { width: 100%; max-width: 720px; height: auto; overflow: visible; font-size: 11px; }
.probes-chart .axis { stroke: var(--rule-strong); stroke-width: 1; }
.probes-chart .grid { stroke: var(--rule); stroke-width: 1; }
.probes-chart .label { fill: var(--text); font-size: 12px; }
.probes-chart .sub { fill: var(--text-muted); font-size: 10.5px; }
.probes-chart .tick { fill: var(--text-muted); font-size: 10px; }
.probes-chart .bar { fill: var(--tint-model); stroke: none; }
.probes-chart .whisker { stroke: var(--role-model); stroke-width: 1.6; stroke-linecap: round; }
.probes-chart .value { fill: var(--role-model); stroke: var(--surface); stroke-width: 1.5; }
.probes-chart .chance { stroke: var(--role-chance); stroke-width: 1.6; stroke-dasharray: 3 2.5; }
.probes-chart .floor { fill: var(--role-floor); stroke: var(--surface); stroke-width: 1.2; }
.probes-chart .row:focus-visible { outline: none; }
.probes-chart .row:focus-visible .hit { fill: color-mix(in srgb, var(--focus) 14%, transparent); }
.probes-chart .hit { fill: transparent; }
.probes-key { display: flex; flex-wrap: wrap; gap: var(--space-1) var(--space-4); font-size: var(--text-xs); color: var(--text-muted); }
.probes-key svg { width: 14px; max-width: none; height: 14px; vertical-align: -2px; margin-right: 4px; }

.neighbours { display: grid; gap: 2px; margin: 0; padding: 0; list-style: none; }
.neighbours li { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 2px var(--space-2); padding: 6px 8px; border-radius: var(--radius-small); cursor: pointer; }
.neighbours li:hover, .neighbours li:focus-visible { background: var(--surface-hover); outline: none; }
.neighbours .who { color: var(--text-muted); font-size: var(--text-xs); }
.neighbours .what { font-size: var(--text-sm); overflow-wrap: anywhere; }
.neighbours .cos { grid-row: 1 / span 2; grid-column: 2; align-self: center; display: grid; gap: 3px; justify-items: end; font-variant-numeric: tabular-nums; font-size: var(--text-xs); }
.neighbours .cos-bar { width: 56px; height: 4px; border-radius: 2px; background: var(--surface-sunk); overflow: hidden; }
.neighbours .cos-bar > span { display: block; height: 100%; background: var(--role-model); border-radius: 2px; }
.query { padding: var(--space-3); border-radius: var(--radius-small); background: var(--tint-evaluation); }
.query .what { font-size: var(--text-md); font-weight: var(--weight-medium); }

.counts-list { display: grid; gap: 4px; margin: 0; padding: 0; list-style: none; font-size: var(--text-sm); }
.counts-list li { display: grid; grid-template-columns: 12px minmax(0, 1fr) auto; gap: var(--space-2); align-items: center; }
.counts-list .meter { grid-column: 2 / -1; height: 3px; border-radius: 2px; background: var(--surface-sunk); }
.counts-list .meter > span { display: block; height: 100%; border-radius: 2px; }

.space-empty { display: grid; place-items: center; gap: var(--space-3); min-height: 380px; padding: var(--space-6); text-align: center;
  border: 1px dashed var(--rule-strong); border-radius: var(--radius); background: var(--surface-sunk); }
.space-empty p { max-width: 56ch; color: var(--text-muted); }
.space-pair { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: var(--space-3); }
.space-pair .gl-stage { height: min(52vh, 520px); min-height: 320px; border: 1px solid var(--rule); }
@media (max-width: 900px) { .space-pair { grid-template-columns: minmax(0, 1fr); } }
.kbd { display: inline-block; min-width: 18px; padding: 0 5px; border: 1px solid var(--rule-strong); border-bottom-width: 2px; border-radius: 5px;
  font: var(--text-xs) / 1.5 var(--mono); text-align: center; color: var(--text-muted); background: var(--surface); }
`;

/** Adopts the space views' styles. */
export function adoptSpaceStyles() {
  adopt('space', CSS);
}
