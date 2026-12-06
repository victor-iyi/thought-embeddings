// The Devices page's drawings: a reading as a half-ring gauge (its share of the arc, the number in the middle, what it
// is under it), the device's glyph by what it is, and the page's styles. A reading the machine did not report is an
// empty gauge that says so.

import { el, icon, isNumber, pathIcon, svg } from '../../parts/dom.js';
import { adopt } from '../../parts/gl/overlay.js';

/** Glyphs of the kinds of device, on the 16-unit grid. */
const GLYPHS = {
  accelerator: 'M3 4h10v8H3zM5 1.8V4M8 1.8V4M11 1.8V4M5 12v2.2M8 12v2.2M11 12v2.2M5.5 6.5h5v3h-5z',
  processor: 'M4 4h8v8H4zM6 1.5V4M10 1.5V4M6 12v2.5M10 12v2.5M1.5 6H4M1.5 10H4M12 6h2.5M12 10h2.5',
};

/** Where the gauge's arc turns from calm to warm, and from warm to hot, as a share of it. */
const [WARM, HOT] = [0.7, 0.9];

/** The glyph of device `id` on backend `backend`: an accelerator unless it names a processor. */
export function deviceGlyph(id, backend) {
  const words = `${id} ${backend ?? ''}`.toLowerCase();
  const d = /cpu|ndarray|processor/.test(words) ? GLYPHS.processor : GLYPHS.accelerator;

  return pathIcon({ d, fill: 'none', stroke: 'currentColor', 'stroke-width': 1.3, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }, 'dv-glyph-icon');
}

/** A half-ring gauge of `share` (0 to 1, or not a number when unknown) with `value` in it and `label` (with `glyph`) under it. */
export function gauge(share, value, label, title = '', glyph = null) {
  const known = isNumber(share);
  const part = known ? Math.min(1, Math.max(0, share)) : 0;
  const [r, length] = [40, Math.PI * 40];
  const heat = part >= HOT ? 'hot' : part >= WARM ? 'warm' : 'calm';

  return el(
    'figure',
    { class: 'dv-gauge', dataset: { heat: known ? heat : 'unknown' }, title: title || `${label}: ${value}` },
    svg(
      'svg',
      { viewBox: '0 0 100 58', 'aria-hidden': 'true' },
      svg('path', { class: 'dv-gauge-track', d: 'M10 50A40 40 0 0 1 90 50' }),
      known ? svg('path', { class: 'dv-gauge-fill', d: 'M10 50A40 40 0 0 1 90 50', 'stroke-dasharray': `${(part * length).toFixed(1)} ${length}` }) : null,
    ),
    el('b', { class: 'dv-gauge-value', text: known ? value : '—' }),
    el('figcaption', null, glyph ? icon(glyph) : null, label),
  );
}

const CSS = `
.panel > header.dv-head { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; gap: var(--space-3); align-items: center; }
.dv-glyph { display: grid; place-items: center; width: 44px; height: 44px; border-radius: 12px; color: var(--tone, var(--role-model));
  background: linear-gradient(145deg, color-mix(in srgb, var(--tone, var(--role-model)) 22%, transparent), color-mix(in srgb, var(--tone, var(--role-model)) 6%, transparent));
  border: 1px solid color-mix(in srgb, var(--tone, var(--role-model)) 30%, transparent); }
.dv-glyph-icon { width: 24px; height: 24px; }
.dv-title { display: grid; gap: 2px; min-width: 0; justify-items: start; text-align: left; }
.dv-title h2 { margin: 0; }
.dv-sub { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; font-size: var(--text-xs); color: var(--text-muted); }
.dv-pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px; font-size: var(--text-sm); font-weight: var(--weight-medium);
  color: var(--tone); background: color-mix(in srgb, var(--tone) 14%, transparent); }
.dv-pill i { width: 8px; height: 8px; border-radius: 50%; background: var(--tone); }
.dv-pill[data-busy='true'] i { animation: dv-beat 1.6s ease-in-out infinite; }
@keyframes dv-beat { 50% { opacity: 0.35; } }
.dv-gauges { display: grid; grid-template-columns: repeat(auto-fit, minmax(96px, 1fr)); gap: var(--space-2); }
.dv-gauges[data-n='4'] { grid-template-columns: repeat(2, minmax(0, 1fr)); }
@media (min-width: 1500px) { .dv-gauges[data-n='4'] { grid-template-columns: repeat(4, minmax(0, 1fr)); } }
.dv-gauge { position: relative; display: grid; justify-items: center; margin: 0; padding: var(--space-2) var(--space-2) var(--space-1); border-radius: 12px; background: var(--surface-sunk); --g: var(--role-evaluation); }
.dv-gauge[data-heat='warm'] { --g: var(--role-caution); }
.dv-gauge[data-heat='hot'] { --g: var(--danger); }
.dv-gauge > svg { width: 100%; max-width: 120px; overflow: visible; }
.dv-gauge > svg path { fill: none; stroke-width: 9; stroke-linecap: round; }
.dv-gauge-track { stroke: color-mix(in srgb, var(--text-muted) 22%, transparent); }
.dv-gauge-fill { stroke: var(--g); transition: stroke-dasharray 400ms ease; }
.dv-gauge-value { margin-top: -26px; font-size: 1.05rem; font-variant-numeric: tabular-nums; }
.dv-gauge figcaption { display: inline-flex; align-items: center; gap: 5px; font-size: var(--text-xs); color: var(--text-muted); text-align: center; }
.dv-gauge figcaption .icon, .dv-note .icon { width: 12px; height: 12px; }
.dv-gauge[data-heat='unknown'] .dv-gauge-value { color: var(--text-muted); }
.dv-holders { display: flex; flex-wrap: wrap; gap: 6px; margin: 0; padding: 0; list-style: none; }
.dv-holders li { display: inline-flex; flex-wrap: wrap; max-width: 100%; min-width: 0; align-items: center; gap: 6px; padding: 3px 4px 3px 4px; border: 1px solid var(--rule); border-radius: 999px; background: var(--surface); font-size: var(--text-sm); }
.dv-note { display: inline-flex; flex-wrap: wrap; align-items: center; gap: 6px; font-size: var(--text-xs); color: var(--text-muted); }
@media (prefers-reduced-motion: reduce) { .dv-pill[data-busy='true'] i { animation: none; } .dv-gauge-fill { transition: none; } }
`;

/** Adopts the Devices page's styles. */
export function adoptDeviceStyles() {
  adopt('devices', CSS);
}
