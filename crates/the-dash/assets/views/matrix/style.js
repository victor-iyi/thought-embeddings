// The styles of the Matrix page, adopted once when it first opens: the head and its tiles, the heat matrix, the run
// mosaic, the arm strips and Verdict's cards.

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
.mh-cell:hover:not(:disabled), .mh-cell:focus-visible { transform: translateY(-1px); box-shadow: 0 6px 18px -8px color-mix(in srgb, var(--text) 40%, transparent); outline: none; }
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
.mh-mosaic-group .mh-run:hover:not(:disabled) { transform: scale(1.15); }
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

.mh-verdicts { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 260px), 1fr)); gap: var(--space-3); }
.mh-verdict { display: grid; align-content: start; gap: var(--space-2); padding: var(--space-3) var(--space-4); border: 1px solid var(--rule); border-radius: var(--radius);
  background: var(--surface-sunk); }
.mh-verdict-head { display: flex; align-items: center; gap: 6px; }
.mh-seed { display: grid; gap: 4px; padding-top: var(--space-2); border-top: 1px solid var(--rule); }
.mh-seed:first-of-type { border-top: 0; padding-top: 0; }
.mh-seed-name { font-size: var(--text-xs); color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em; }
.mh-spread { display: grid; gap: 4px; }
.mh-spread-mean b { font-size: 1.05rem; font-variant-numeric: tabular-nums; }
.mh-spread-bar { position: relative; height: 8px; border-radius: 4px; background: var(--rule); }
.mh-spread-range { position: absolute; top: 0; bottom: 0; border-radius: 4px; background: color-mix(in srgb, var(--role-evaluation) 55%, transparent); }
.mh-spread-dot { position: absolute; top: -3px; width: 14px; height: 14px; margin-left: -7px; border-radius: 50%; background: var(--role-evaluation); border: 2px solid var(--surface); }
.mh-pips { display: flex; flex-wrap: wrap; align-items: center; gap: 3px; }
.mh-pips i { width: 10px; height: 10px; border-radius: 3px; background: var(--rule); }
.mh-pips i[data-on='true'] { background: var(--role-evaluation); }
.mh-pips .small { margin-left: 6px; }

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
