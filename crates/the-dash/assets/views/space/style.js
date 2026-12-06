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

.pp { display: grid; gap: var(--space-3); }
.pp-list { display: grid; gap: var(--space-3); }
.pp-tally { display: grid; gap: var(--space-2); }
.pp-tally-bar { display: flex; gap: 4px; }
.pp-tally-bar > span { flex: 1; display: grid; place-items: center; height: 30px; border-radius: 8px; color: var(--pp-tone); background: color-mix(in srgb, var(--pp-tone) 16%, transparent);
  border: 1px solid color-mix(in srgb, var(--pp-tone) 40%, transparent); }
.pp-tally-words { display: flex; flex-wrap: wrap; gap: 2px var(--space-3); font-size: var(--text-xs); color: var(--text-muted); }
.pp-tally-count { display: inline-flex; align-items: center; gap: 4px; }
.pp-tally-count b { color: var(--text); }
.pp-tally-count .icon { width: 11px; height: 11px; }
.pp [data-status='pass'] { --pp-tone: var(--role-model); }
.pp [data-status='fail'] { --pp-tone: var(--role-held-out); }
.pp [data-status='needs'] { --pp-tone: var(--role-caution); }
.pp [data-status='untestable'] { --pp-tone: var(--role-chance); }
.pp-icon { width: 16px; height: 16px; }
.pp-card { display: grid; gap: var(--space-3); padding: var(--space-3) var(--space-4) var(--space-4); border: 1px solid var(--rule); border-radius: var(--radius);
  background: linear-gradient(180deg, color-mix(in srgb, var(--pp-tone) 7%, var(--surface)), var(--surface) 64px); position: relative; overflow: hidden; }
.pp-card::before { content: ''; position: absolute; inset: 0 0 auto 0; height: 3px; background: var(--pp-tone); opacity: .85; }
.pp-card:focus-visible { outline: none; box-shadow: var(--ring); }
.pp-head { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; gap: var(--space-2); align-items: center; }
.pp-glyph { display: grid; place-items: center; width: 32px; height: 32px; border-radius: 9px; color: var(--pp-tone); background: color-mix(in srgb, var(--pp-tone) 15%, transparent); }
.pp-name { font-weight: var(--weight-strong); text-transform: capitalize; line-height: 1.25; }
.pp-status { display: inline-flex; gap: 4px; align-items: center; white-space: nowrap; padding: 2px 9px; border-radius: var(--radius-pill); font-size: var(--text-xs);
  font-weight: var(--weight-medium); color: var(--pp-tone); background: color-mix(in srgb, var(--pp-tone) 14%, transparent); border: 1px solid color-mix(in srgb, var(--pp-tone) 30%, transparent); }
.pp-status .icon { width: 11px; height: 11px; }
.pp-number { display: grid; gap: 4px; padding: var(--space-3); border-radius: var(--radius-small); background: var(--surface-sunk); }
.pp-figures { display: flex; flex-wrap: wrap; align-items: baseline; gap: 2px var(--space-3); }
.pp-value { font-size: 26px; font-weight: var(--weight-strong); letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }
.pp-ci { font-size: var(--text-xs); color: var(--text-muted); }
.pp-lift { margin-left: auto; padding: 1px 8px; border-radius: var(--radius-pill); font-size: var(--text-xs); font-weight: var(--weight-strong); color: var(--role-evaluation); background: var(--tint-evaluation); }
.pp-scale { width: 100%; height: auto; overflow: visible; }
.pp-track { fill: var(--surface); stroke: var(--rule); }
.pp-fill { fill: color-mix(in srgb, var(--pp-tone) 45%, transparent); }
.pp-band { fill: color-mix(in srgb, var(--pp-tone) 22%, transparent); stroke: var(--pp-tone); stroke-width: 1; stroke-opacity: .6; }
.pp-chance { stroke: var(--role-chance); stroke-width: 1.6; stroke-dasharray: 3 2.5; }
.pp-dot { fill: var(--pp-tone); stroke: var(--surface); stroke-width: 2; }
.pp-tick { fill: var(--text-muted); font-size: 9.5px; font-variant-numeric: tabular-nums; }
.pp-label { display: inline-block; margin-right: 6px; padding: 0 6px; border-radius: 4px; font-size: 10px; letter-spacing: var(--tracking-caps); text-transform: uppercase;
  color: var(--text-muted); background: var(--surface-sunk); }
.pp-measure { margin: 0; font-size: var(--text-sm); line-height: 1.45; }
.pp-floors { display: grid; gap: var(--space-2); }
.pp-floors-head { display: flex; justify-content: space-between; font-size: var(--text-xs); color: var(--text-muted); letter-spacing: var(--tracking-caps); text-transform: uppercase; }
.pp-floors-tally { text-transform: none; letter-spacing: 0; }
.pp-floors-tally b { color: var(--text); }
.pp-grid { display: grid; gap: 2px; font-size: var(--text-xs); }
.pp-grid-col { text-align: center; color: var(--text-muted); font-family: var(--mono); padding-bottom: 2px; overflow: hidden; text-overflow: ellipsis; }
.pp-grid-row { align-self: center; padding-right: var(--space-2); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; color: var(--text); }
.pp-cell { display: inline-flex; align-items: center; justify-content: center; gap: 3px; min-height: 22px; border-radius: 4px; font-variant-numeric: tabular-nums; font-size: 10.5px; }
.pp-cell[data-state='cleared'] { background: color-mix(in srgb, var(--role-model) calc(var(--heat) * 34%), transparent); color: var(--text); }
.pp-cell[data-state='held'] { background: color-mix(in srgb, var(--role-held-out) calc(var(--heat) * 48%), transparent); color: var(--text); box-shadow: inset 0 0 0 1px color-mix(in srgb, var(--role-held-out) 55%, transparent); }
.pp-cell[data-state='none'] { background: var(--surface-sunk); }
.pp-cell-icon { width: 9px; height: 9px; flex: none; }
.pp-cell[data-state='cleared'] .pp-cell-icon { color: var(--role-model); }
.pp-cell[data-state='held'] .pp-cell-icon { color: var(--role-held-out); }
.pp-basis { display: flex; flex-wrap: wrap; gap: 4px; }
.pp-chip { padding: 1px 8px; border-radius: var(--radius-pill); border: 1px solid var(--rule); font-size: 10.5px; color: var(--text-muted); background: var(--surface); max-width: 100%; overflow-wrap: anywhere; }
.pp-note { display: grid; grid-template-columns: 14px minmax(0, 1fr); gap: 6px; margin: 0; padding: var(--space-2) var(--space-3); border-radius: var(--radius-small);
  font-size: var(--text-sm); line-height: 1.45; background: color-mix(in srgb, var(--pp-tone) 9%, transparent); }
.pp-note-icon { width: 13px; height: 13px; margin-top: 3px; color: var(--pp-tone); }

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
