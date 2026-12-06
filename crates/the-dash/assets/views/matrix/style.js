// The styles of the Matrix page, adopted once when it first opens: the head and its tiles, the heat matrix, the run
// mosaic, the arm strips, the plan cards, and the comparisons: the slope chart and Verdict's forest plot.

import { adopt } from '../../parts/gl/overlay.js';

const CSS = `
.mh-head-panel { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: var(--space-4); align-items: center; padding: var(--space-5);
  border: 1px solid var(--rule); border-radius: var(--radius); box-shadow: var(--shadow-card);
  background: radial-gradient(80% 160% at 0% 0%, color-mix(in srgb, var(--series-3) 10%, var(--surface)), var(--surface) 65%); }
.mh-title { display: grid; gap: 6px; min-width: 0; }
.mh-title h2 { margin: 0; font-size: var(--text-xl, 1.35rem); }
.mh-basis { display: flex; flex-wrap: wrap; gap: 6px; }
.mh-basis span { font-size: var(--text-xs); padding: 2px 8px; border-radius: 999px; border: 1px solid var(--rule); background: var(--surface-sunk); color: var(--text-muted); }
.mh-basis b { color: var(--text); font-weight: var(--weight-medium); }
.mh-tiles { display: flex; flex-wrap: wrap; gap: var(--space-3); }
.mh-tile { display: grid; grid-template-columns: auto auto; gap: 2px var(--space-2); align-items: center; padding: var(--space-2) var(--space-3);
  border: 1px solid var(--rule); border-radius: 12px; background: var(--surface); min-width: 112px; }
.mh-tile b { font-size: 1.25rem; font-variant-numeric: tabular-nums; }
.mh-tile span { grid-column: 1 / -1; font-size: var(--text-xs); color: var(--text-muted); }
.mh-ring { width: 34px; height: 34px; grid-row: span 1; }
.mh-ring circle { fill: none; stroke-width: 4; }
.mh-ring .mh-ring-track { stroke: var(--rule); }
.mh-ring .mh-ring-done { stroke: var(--role-evaluation); stroke-linecap: round; transform: rotate(-90deg); transform-origin: 50% 50%; }

.mh-wrap { display: grid; gap: var(--space-3); overflow: auto; }
.mh-grid { display: grid; gap: 6px; min-width: min-content; align-items: stretch; }
.mh-head { display: flex; align-items: center; gap: 6px; font-size: var(--text-sm); padding: 0 4px 4px; }
.mh-muted, .mh-corner { color: var(--text-muted); font-size: var(--text-xs); text-transform: uppercase; letter-spacing: 0.04em; }
.mh-fold { display: flex; align-items: center; padding: 0 var(--space-2); border-radius: 10px; background: var(--surface-sunk);
  font-family: var(--font-mono); font-size: var(--text-sm); border-left: 3px solid var(--role-held-out); }
.mh-cell { position: relative; display: grid; grid-template-rows: auto auto; align-content: center; gap: 4px; min-height: 64px; padding: 8px 10px;
  border: 1px solid color-mix(in srgb, var(--text) 10%, transparent); border-radius: 10px; background: var(--heat); color: #fff; text-align: left; cursor: pointer;
  font: inherit; transition: transform 120ms ease, box-shadow 120ms ease; }
.mh-cell[data-ink='dark'] { color: #14161a; }
.mh-cell:hover:not(:disabled), .mh-cell:focus-visible { box-shadow: 0 6px 18px -8px color-mix(in srgb, var(--text) 40%, transparent); outline: none; }
.mh-cell:focus-visible { box-shadow: 0 0 0 2px var(--focus, var(--role-model)); }
.mh-cell[data-fill='unknown'] { background: repeating-linear-gradient(135deg, var(--surface-sunk) 0 6px, var(--surface) 6px 12px); color: var(--text-muted);
  border-style: dashed; border-color: var(--rule-strong, var(--rule)); }
.mh-cell[data-fill='none'] { box-shadow: inset 0 0 0 2px color-mix(in srgb, var(--role-caution) 70%, transparent); }
.mh-value { font-variant-numeric: tabular-nums; font-weight: var(--weight-strong); font-size: var(--text-sm); }
.mh-seeds { width: 100%; height: 12px; }
.mh-track { stroke: currentColor; stroke-opacity: 0.35; stroke-width: 1; vector-effect: non-scaling-stroke; }
.mh-floor { stroke: currentColor; stroke-width: 2; vector-effect: non-scaling-stroke; }
.mh-seedrow { position: relative; display: block; height: 12px; }
.mh-dots { position: absolute; inset: 0; pointer-events: none; }
.mh-dots i { position: absolute; top: 2px; width: 8px; height: 8px; margin-left: -4px; border-radius: 50%; background: currentColor; border: 1.5px solid currentColor; }
.mh-dots i[data-cleared='false'] { background: transparent; }
.mh-glyph { position: absolute; top: 6px; right: 6px; display: grid; place-items: center; width: 18px; height: 18px; border-radius: 50%;
  background: color-mix(in srgb, currentColor 18%, transparent); }
.mh-glyph .icon { width: 10px; height: 10px; }
.mh-states { display: flex; gap: 4px; }
.mh-state, .mh-run { display: inline-block; width: 12px; height: 12px; border-radius: 3px; background: var(--st, var(--rule)); border: 0; padding: 0; }
.mh-note { font-size: var(--text-xs); }
.mh-floorcell { display: grid; align-content: center; gap: 2px; padding: 8px 10px; border-radius: 10px; background: var(--heat); color: #fff; font-size: var(--text-xs);
  background-image: repeating-linear-gradient(45deg, transparent 0 5px, color-mix(in srgb, #000 12%, transparent) 5px 6px); }
.mh-floorcell[data-ink='dark'] { color: #14161a; }
.mh-floorcell b { font-size: var(--text-sm); font-variant-numeric: tabular-nums; }
.mh-floorcell[data-fill='unknown'] { background: var(--surface-sunk); color: var(--text-muted); }
.mh-key { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-3) var(--space-5); font-size: var(--text-xs); color: var(--text-muted); }
.mh-key-glyphs { display: flex; flex-wrap: wrap; gap: var(--space-3); }
.mh-key-glyphs > span { display: inline-flex; align-items: center; gap: 4px; }
.mh-key-glyphs .icon { width: 10px; height: 10px; }
.mh-key-tick { display: inline-block; width: 2px; height: 12px; background: var(--text-muted); }

:is(.mh-state, .mh-run)[data-state='finished'] { --st: var(--role-evaluation); }
:is(.mh-state, .mh-run)[data-state='running'], :is(.mh-state, .mh-run)[data-state='preparing'], :is(.mh-state, .mh-run)[data-state='finishing'] { --st: var(--role-model); }
:is(.mh-state, .mh-run)[data-state='pending'], :is(.mh-state, .mh-run)[data-state='queued'] { --st: color-mix(in srgb, var(--text-muted) 45%, transparent); }
:is(.mh-state, .mh-run)[data-state='failed'], :is(.mh-state, .mh-run)[data-state='stale'], :is(.mh-state, .mh-run)[data-state='stopped'], :is(.mh-state, .mh-run)[data-state='paused'], :is(.mh-state, .mh-run)[data-state='foreign'] { --st: var(--role-caution); }
.mh-run[data-state='running'] { animation: mh-pulse 1.6s ease-in-out infinite; }
.mh-run[data-state='none'] { background: transparent; outline: 1px dashed var(--rule); }
@keyframes mh-pulse { 50% { opacity: 0.45; } }

.mh-mosaic { display: grid; gap: var(--space-3); }
.mh-mosaic-grid { display: grid; gap: 6px var(--space-4); align-items: center; justify-content: start; }
.mh-mosaic-arm { display: inline-flex; align-items: center; gap: 6px; font-size: var(--text-xs); color: var(--text-muted); }
.mh-mosaic-fold { font-family: var(--font-mono); font-size: var(--text-xs); color: var(--text-muted); }
.mh-mosaic-group { display: flex; gap: 4px; }
.mh-mosaic-group .mh-run { width: 18px; height: 18px; border-radius: 5px; cursor: pointer; }
.mh-mosaic-group .mh-run:disabled { cursor: default; }
.mh-mosaic-group .mh-run:hover:not(:disabled) { outline: 2px solid var(--focus); outline-offset: 1px; }
.mh-mosaic-key { display: flex; flex-wrap: wrap; gap: var(--space-4); margin: 0; padding: 0; list-style: none; font-size: var(--text-xs); color: var(--text-muted); }
.mh-mosaic-key li { display: inline-flex; align-items: center; gap: 6px; }
.mh-mosaic-key b { color: var(--text); }

.mh-strips { display: grid; gap: var(--space-2); }
.mh-strip { position: relative; display: grid; grid-template-columns: minmax(140px, 200px) minmax(0, 1fr); align-items: center; gap: var(--space-3); }
.mh-strip-name { display: inline-flex; align-items: center; gap: 6px; font-size: var(--text-sm); }
.mh-strip-name .muted { font-size: var(--text-xs); }
.mh-strip-axis { width: 100%; height: 28px; grid-column: 2; grid-row: 1; }
.mh-strip-track { stroke: var(--rule); stroke-width: 6; stroke-linecap: round; vector-effect: non-scaling-stroke; }
.mh-strip-chance { stroke: var(--role-chance); stroke-width: 1.5; stroke-dasharray: 3 3; vector-effect: non-scaling-stroke; }
.mh-strip-dots { position: relative; grid-column: 2; grid-row: 1; height: 28px; }
.mh-strip-dots i { position: absolute; width: 10px; height: 10px; margin: -5px 0 0 -5px; border-radius: 50%; border: 1.5px solid var(--surface); opacity: 0.9; }
.mh-strip-scale { display: grid; grid-template-columns: auto 1fr auto; gap: var(--space-2); margin-left: calc(min(200px, 140px) + var(--space-3)); font-size: var(--text-xs);
  font-family: var(--font-mono); color: var(--text-muted); }
.mh-strip-scale > :nth-child(2) { text-align: center; font-family: inherit; }


.mh-plans { display: flex; gap: var(--space-2); overflow-x: auto; padding-bottom: 4px; }
.mh-plan { display: grid; grid-template-columns: minmax(0, 1fr) auto; grid-template-areas: 'name shape' 'meta shape'; gap: 2px var(--space-3); align-items: center;
  min-width: 220px; padding: 10px 12px; border: 1px solid var(--rule); border-radius: 12px; background: var(--surface); color: var(--text); cursor: pointer; font: inherit;
  text-align: left; transition: border-color 120ms ease, box-shadow 120ms ease; }
.mh-plan:hover { box-shadow: var(--shadow-card); }
.mh-plan[aria-pressed='true'] { border-color: var(--role-model); box-shadow: 0 0 0 1px var(--role-model), var(--shadow-card);
  background: color-mix(in srgb, var(--role-model) 7%, var(--surface)); }
.mh-plan-name { grid-area: name; display: grid; min-width: 0; }
.mh-plan-name b { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mh-plan-name span { font-size: var(--text-xs); color: var(--text-muted); }
.mh-plan-meta { grid-area: meta; font-size: var(--text-xs); color: var(--text-muted); font-variant-numeric: tabular-nums; }
.mh-plan-shape { grid-area: shape; display: grid; gap: 2px; }
.mh-plan-shape i { width: 6px; height: 6px; border-radius: 2px; background: color-mix(in srgb, var(--role-model) 55%, transparent); }
.mh-controls { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-3); }
.mh-select { display: inline-flex; align-items: center; gap: 6px; padding: 2px 4px 2px 10px; border: 1px solid var(--rule); border-radius: 10px; background: var(--surface);
  font-size: var(--text-sm); color: var(--text-muted); }
.mh-select select { border: 0; background: transparent; }

.mc-pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 420px), 1fr)); gap: var(--space-4); }
.mc-card { display: grid; align-content: start; gap: var(--space-3); padding: var(--space-4); border: 1px solid var(--rule); border-radius: var(--radius); background: var(--surface-sunk); }
.mc-title { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-3); margin: 0; font-size: var(--text-md, 1rem); text-transform: none; letter-spacing: 0; }
.mc-sub { font-size: var(--text-xs); color: var(--text-muted); font-weight: normal; }
.mc-slope-wrap { display: grid; gap: 4px; margin: 0; }
.mc-slope { width: 100%; height: auto; overflow: visible; }
.mc-grid { stroke: var(--rule); stroke-width: 1; }
.mc-tick { font-size: 11px; fill: var(--text-muted); font-family: var(--font-mono); }
.mc-chance { stroke: var(--role-chance); stroke-width: 1.5; stroke-dasharray: 4 4; }
.mc-chance-word { font-size: 11px; fill: var(--role-chance); }
.mc-arm-rule { stroke: var(--rule); stroke-width: 1; stroke-dasharray: 2 3; }
.mc-arm { font-size: 13px; font-weight: 600; }
.mc-fold { outline: none; cursor: default; }
.mc-line { fill: none; stroke: var(--text-muted); stroke-width: 1.5; stroke-opacity: 0.45; transition: stroke-opacity 120ms ease, stroke-width 120ms ease; }
.mc-dot { stroke: var(--surface); stroke-width: 1.5; }
.mc-fold-word { font-size: 11px; fill: var(--text-muted); font-family: var(--font-mono); opacity: 0.7; }
.mc-slope:has(.mc-fold:hover, .mc-fold:focus) .mc-fold:not(:hover):not(:focus) { opacity: 0.18; }
.mc-fold:hover .mc-line, .mc-fold:focus .mc-line { stroke: var(--text); stroke-opacity: 1; stroke-width: 2.5; }
.mc-fold:hover .mc-fold-word, .mc-fold:focus .mc-fold-word { opacity: 1; fill: var(--text); font-weight: 600; }
.mc-caption { display: flex; justify-content: space-between; gap: var(--space-2); font-size: var(--text-xs); color: var(--text-muted); }

.mc-forest { display: grid; gap: 2px; }
.mc-forest-row { display: grid; grid-template-columns: minmax(110px, 0.9fr) minmax(140px, 2fr) 92px 112px; gap: var(--space-3); align-items: center; padding: 6px 4px;
  border-radius: 8px; }
.mc-forest-row:not(.mc-forest-head):hover { background: var(--surface); }
.mc-forest-head { font-size: var(--text-xs); color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em; border-bottom: 1px solid var(--rule); border-radius: 0; }
.mc-axis { display: flex; justify-content: space-between; font-family: var(--font-mono); text-transform: none; letter-spacing: 0; }
.mc-who { display: inline-flex; align-items: center; gap: 6px; min-width: 0; font-size: var(--text-sm); }
.mc-missing { display: inline-flex; align-items: center; gap: 3px; font-size: var(--text-xs); color: var(--role-caution); white-space: nowrap; }
.mc-title > .icon { width: 16px; height: 16px; color: var(--text-muted); margin-right: -4px; }
.mh-select > span { display: inline-flex; align-items: center; gap: 6px; }
.mh-select .icon, .mc-missing .icon, .mc-blank .icon, .mc-wait .icon { width: 13px; height: 13px; }
.mc-blank, .mc-wait { display: inline-flex; align-items: center; gap: 6px; }
.mh-controls .segmented button { display: inline-flex; align-items: center; gap: 6px; }
.mh-controls .segmented .icon { width: 12px; height: 12px; }
.mc-card .mc-title, .mc-card .mc-title .mc-sub { text-transform: none; letter-spacing: 0; }
.mc-blank { grid-column: 2 / -1; font-size: var(--text-xs); color: var(--text-muted); padding: 3px 10px; border: 1px dashed var(--rule); border-radius: 999px; justify-self: start; }
.mc-forest-row.is-blank .mc-blank ~ span { display: none; }
.mc-track { position: relative; height: 22px; }
.mc-track::before { content: ''; position: absolute; left: 0; right: 0; top: 50%; height: 1px; background: var(--rule); }
.mc-track-chance { position: absolute; top: -4px; bottom: -4px; width: 0; border-left: 1.5px dashed var(--role-chance); }
.mc-range { position: absolute; top: 50%; height: 2px; margin-top: -1px; background: var(--tone); border-radius: 1px; }
.mc-sd { position: absolute; top: 50%; height: 10px; margin-top: -5px; border-radius: 3px; background: color-mix(in srgb, var(--tone) 40%, transparent); border: 1px solid var(--tone); }
.mc-mean { position: absolute; top: 50%; width: 12px; height: 12px; margin: -6px 0 0 -6px; border-radius: 50%; background: var(--tone); border: 2px solid var(--surface); box-shadow: 0 0 0 1px var(--tone); }
.mc-num { font-variant-numeric: tabular-nums; font-size: var(--text-sm); white-space: nowrap; }
.mc-pips { display: flex; flex-wrap: wrap; align-items: center; gap: 3px; }
.mc-pips i { width: 9px; height: 9px; border-radius: 3px; background: var(--rule); }
.mc-pips i[data-on='true'] { background: var(--role-evaluation); }
.mc-pips-n { margin-left: 4px; font-size: var(--text-xs); color: var(--text-muted); font-variant-numeric: tabular-nums; }
.mc-forest-key { display: flex; flex-wrap: wrap; gap: var(--space-3); padding-top: var(--space-2); font-size: var(--text-xs); color: var(--text-muted); }
.mc-forest-key > span { display: inline-flex; align-items: center; gap: 5px; }
.mc-key-range { width: 18px; height: 2px; background: var(--text-muted); }
.mc-key-sd { width: 14px; height: 9px; border-radius: 3px; border: 1px solid var(--text-muted); background: color-mix(in srgb, var(--text-muted) 30%, transparent); }
.mc-key-mean { width: 10px; height: 10px; border-radius: 50%; background: var(--text-muted); }
.mc-key-chance { height: 12px; border-left: 1.5px dashed var(--role-chance); }
.mc-key-pip { width: 9px; height: 9px; border-radius: 3px; background: var(--role-evaluation); }

.mh-section-title { display: flex; align-items: baseline; justify-content: space-between; gap: var(--space-3); flex-wrap: wrap; }
.mh-section-title h3 { margin: 0; }

@media (max-width: 860px) {
  .mh-head-panel { grid-template-columns: minmax(0, 1fr); }
  .mh-strip { grid-template-columns: minmax(0, 1fr); }
  .mh-strip-axis, .mh-strip-dots { grid-column: 1; grid-row: 2; }
  .mh-strip-scale { margin-left: 0; }
}
@media (prefers-reduced-motion: reduce) { .mh-run[data-state='running'] { animation: none; } .mh-cell { transition: none; } }
`;

/** Adopts the Matrix page's styles. */
export function adoptMatrixStyles() {
  adopt('matrix', CSS);
}
