// The styles of the Signals page, adopted once when it first opens: the recording's facts, the toolbar of moves, the
// outline of the whole recording with its window and jump list, and the band that marks the event in focus.

import { adopt } from '../../parts/gl/overlay.js';

const CSS = `
.sg-facts { display: flex; flex-wrap: wrap; gap: var(--space-2); }
.sg-fact { display: inline-flex; align-items: center; gap: 6px; padding: 6px 12px 6px 8px; border: 1px solid var(--rule); border-radius: 999px;
  background: var(--surface); font-size: var(--text-sm); color: var(--text-muted); box-shadow: var(--shadow-card); }
.sg-fact b { color: var(--text); font-variant-numeric: tabular-nums; }
.sg-fact-glyph { display: grid; place-items: center; width: 24px; height: 24px; border-radius: 50%; background: var(--surface-sunk); font-size: 13px; }

.sg-tools { display: inline-flex; align-items: center; gap: 2px; padding: 3px; border: 1px solid var(--rule); border-radius: 12px; background: var(--surface-sunk); }
.sg-tool { display: inline-flex; align-items: center; gap: 6px; height: 30px; min-width: 30px; padding: 0 7px; justify-content: center; border: 0; border-radius: 9px;
  background: transparent; color: var(--text); cursor: pointer; font: inherit; font-size: var(--text-sm); list-style: none; }
.sg-tool::-webkit-details-marker { display: none; }
.sg-tool:hover { background: var(--surface); box-shadow: var(--shadow-card); }
.sg-tool:focus-visible { outline: 2px solid var(--role-model); outline-offset: 1px; }
.sg-tool .icon { width: 16px; height: 16px; }
.sg-sep { width: 1px; height: 18px; margin: 0 3px; background: var(--rule); }
.sg-hint { display: inline-flex; align-items: center; gap: 5px; font-size: var(--text-xs); color: var(--text-muted); cursor: help; }
.sg-hint .icon { width: 13px; height: 13px; }

.sg-jump { position: relative; }
.sg-jump[open] > .sg-tool { background: var(--surface); box-shadow: var(--shadow-card); }
.sg-count { min-width: 20px; padding: 0 6px; border-radius: 999px; background: color-mix(in srgb, var(--role-content) 22%, transparent); font-size: var(--text-xs);
  font-variant-numeric: tabular-nums; }
.sg-pop { position: absolute; z-index: 20; top: calc(100% + 6px); left: 0; display: grid; gap: 6px; width: min(460px, 80vw); max-height: 380px; padding: 8px;
  border: 1px solid var(--rule); border-radius: 12px; background: var(--surface); box-shadow: 0 18px 40px -16px color-mix(in srgb, #000 45%, transparent); }
.sg-filter { width: 100%; }
.sg-list { margin: 0; padding: 0; list-style: none; overflow: auto; }
.sg-item { display: grid; grid-template-columns: 30px minmax(0, 1fr) auto; gap: 8px; align-items: center; width: 100%; padding: 6px 8px; border: 0; border-radius: 8px;
  background: transparent; color: var(--text); text-align: left; cursor: pointer; font: inherit; font-size: var(--text-sm); }
.sg-item:hover, .sg-item:focus-visible { background: var(--surface-sunk); outline: none; }
.sg-item[aria-current='true'] { background: color-mix(in srgb, var(--role-content) 18%, transparent); }
.sg-item-n { color: var(--text-muted); font-size: var(--text-xs); font-variant-numeric: tabular-nums; text-align: right; }
.sg-item-text { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.sg-item-t { color: var(--text-muted); font-family: var(--font-mono); font-size: var(--text-xs); }

.sg-outline { display: grid; gap: 2px; margin-left: 92px; }
.sg-track { position: relative; height: 22px; }
.sg-bar { position: absolute; inset: 4px 0; border-radius: 6px; background: var(--surface-sunk); cursor: crosshair; overflow: hidden; }
.sg-block { position: absolute; top: 0; bottom: 0; padding: 0; border: 0; border-radius: 2px; cursor: pointer;
  background: color-mix(in srgb, var(--role-content) 38%, transparent); }
.sg-block[data-odd='true'] { background: color-mix(in srgb, var(--role-content) 58%, transparent); }
.sg-block:hover { background: var(--role-content); }
.sg-block[data-focus] { background: var(--role-model); z-index: 1; }
.sg-window { position: absolute; top: 0; bottom: 0; border: 2px solid var(--text); border-radius: 6px; pointer-events: none;
  box-shadow: 0 0 0 9999px color-mix(in srgb, var(--surface) 35%, transparent); transition: left 160ms ease, width 160ms ease; }
.sg-track { overflow: hidden; border-radius: 6px; }
.sg-ends { display: flex; justify-content: space-between; font-size: var(--text-xs); color: var(--text-muted); font-family: var(--font-mono); }

.sg-stage { position: relative; }
.sg-focus { position: absolute; top: 0; bottom: 0; pointer-events: none; border-left: 2px solid var(--role-model); border-right: 2px solid var(--role-model);
  background: color-mix(in srgb, var(--role-model) 12%, transparent); animation: sg-in 220ms ease; }
.sg-focus[data-kind='fixation'] { border-color: var(--series-5); background: color-mix(in srgb, var(--series-5) 14%, transparent); }
.sg-focus-label { position: absolute; top: 4px; left: 4px; display: inline-flex; align-items: center; gap: 6px; max-width: min(420px, 60vw); padding: 3px 4px 3px 8px;
  border-radius: 999px; background: var(--surface); box-shadow: var(--shadow-card); font-size: var(--text-xs); white-space: nowrap; pointer-events: auto; }
.sg-focus-label > span { overflow: hidden; text-overflow: ellipsis; }
.sg-focus-label .icon { width: 12px; height: 12px; flex: none; color: var(--role-model); }
.sg-focus-close { display: grid; place-items: center; width: 20px; height: 20px; padding: 0; border: 0; border-radius: 50%; background: var(--surface-sunk); cursor: pointer; }
.sg-focus-close .icon { color: var(--text-muted); width: 9px; height: 9px; }
@keyframes sg-in { from { opacity: 0; } }

.sg-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-left: 92px; }
.sg-chip { display: inline-flex; align-items: center; gap: 4px; padding: 2px 9px; border-radius: 999px; background: var(--surface-sunk); font-size: var(--text-xs);
  color: var(--text-muted); cursor: default; }
.sg-chip b { color: var(--text); font-family: var(--font-mono); font-weight: var(--weight-medium); }
.sg-key-gap { width: 14px; height: 10px; border-radius: 2px; background: color-mix(in srgb, var(--text-muted) 30%, transparent); }
.sg-key-join { width: 0; height: 12px; border-left: 1.5px dashed var(--text-muted); margin: 0 4px; }

.lanes .lane-event { cursor: pointer; outline: none; }
.lanes .lane-event:focus-visible rect { stroke: var(--role-model); stroke-width: 2; stroke-opacity: 1; }
.lanes .lane-event.is-focus rect { stroke: var(--role-model); stroke-width: 2.4; stroke-opacity: 1; }

@media (max-width: 720px) { .sg-outline, .sg-chips { margin-left: 0; } .sg-hint { display: none; } }
@media (prefers-reduced-motion: reduce) { .sg-window { transition: none; } .sg-focus { animation: none; } }
`;

/** Adopts the Signals page's styles. */
export function adoptSignalStyles() {
  adopt('signals', CSS);
}
