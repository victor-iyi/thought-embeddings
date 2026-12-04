// The styles of the Now page, adopted once when it first opens: the pulse at its top (the state ring, its legend and
// the tiles with their icon badges) and the live heading's beat. The beat is still under `prefers-reduced-motion`.

import { adopt } from '../../parts/gl/overlay.js';

const CSS = `
.np { display: grid; grid-template-columns: minmax(260px, 0.9fr) minmax(0, 1.6fr); gap: var(--space-4); align-items: stretch; }
.np-states { display: grid; grid-template-columns: 120px minmax(0, 1fr); gap: var(--space-4); align-items: center; padding: var(--space-4); border: 1px solid var(--rule);
  border-radius: var(--radius); box-shadow: var(--shadow-card);
  background: radial-gradient(120% 140% at 0% 0%, color-mix(in srgb, var(--role-model) 9%, var(--surface)), var(--surface) 60%); }
.np-ring { width: 120px; height: 120px; }
.np-ring circle { fill: none; }
.np-ring-track { stroke: var(--surface-sunk); }
.np-ring-part { stroke-linecap: butt; transition: stroke-dasharray 300ms ease; }
.np-ring-total { text-anchor: middle; font-size: 24px; font-weight: 700; fill: var(--text); font-variant-numeric: tabular-nums; }
.np-ring-word { text-anchor: middle; font-size: 11px; fill: var(--text-muted); }
.np-legend { display: grid; grid-template-columns: repeat(auto-fill, minmax(112px, 1fr)); gap: 4px; margin: 0; padding: 0; list-style: none; }
.np-legend a { display: inline-flex; align-items: center; gap: 6px; padding: 4px 8px; border-radius: 8px; color: var(--text-muted); text-decoration: none; font-size: var(--text-sm); }
.np-legend a:hover { background: var(--surface-sunk); color: var(--text); }
.np-legend b { color: var(--text); font-variant-numeric: tabular-nums; }
.np-dot { display: grid; place-items: center; width: 20px; height: 20px; border-radius: 6px; color: var(--tone);
  background: color-mix(in srgb, var(--tone) 16%, transparent); }
.np-dot .icon { width: 10px; height: 10px; }
.np-tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: var(--space-3); }
.np-tile { position: relative; display: grid; align-content: space-between; gap: 6px; min-height: 112px; padding: var(--space-4); border: 1px solid var(--rule);
  border-radius: var(--radius); background: var(--surface); color: var(--text); text-decoration: none; text-align: left; cursor: pointer; font: inherit;
  box-shadow: var(--shadow-card); overflow: hidden; transition: transform 140ms ease, border-color 140ms ease; }
.np-tile::after { content: ''; position: absolute; inset: auto 0 0 0; height: 3px; background: var(--tone); opacity: 0.8; }
.np-tile:hover { transform: translateY(-2px); border-color: color-mix(in srgb, var(--tone) 50%, var(--rule)); }
.np-tile:focus-visible { outline: 2px solid var(--tone); outline-offset: 2px; }
.np-tile b { margin-top: var(--space-2); font-size: 1.9rem; font-weight: 650; letter-spacing: -0.02em; line-height: 1; font-variant-numeric: tabular-nums; }
.np-tile-words { font-size: var(--text-sm); color: var(--text-muted); }
.np-progress { display: block; height: 6px; border-radius: 3px; background: var(--surface-sunk); overflow: hidden; }
.np-progress i { display: block; height: 100%; background: var(--tone); border-radius: 3px; }
.np-heading { display: flex; align-items: center; gap: 10px; }
.np-heading-hint { font-size: var(--text-sm); font-weight: 400; color: var(--text-muted); }
.np-pulse { width: 10px; height: 10px; border-radius: 50%; background: var(--role-model); box-shadow: 0 0 0 0 color-mix(in srgb, var(--role-model) 60%, transparent);
  animation: np-beat 1.8s ease-out infinite; }
@keyframes np-beat { 70% { box-shadow: 0 0 0 10px transparent; } 100% { box-shadow: 0 0 0 0 transparent; } }
.mm-progress { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; gap: var(--space-3); align-items: center; }
.mm-count { font-size: 1.5rem; font-weight: 650; font-variant-numeric: tabular-nums; }
.mm-count span { font-size: var(--text-md); font-weight: 400; color: var(--text-muted); }
.mm-bar { display: block; height: 8px; border-radius: 4px; background: var(--surface-sunk); overflow: hidden; }
.mm-bar i { display: block; height: 100%; border-radius: 4px; background: linear-gradient(90deg, var(--role-model), var(--role-evaluation)); }
.mm-left { display: inline-flex; align-items: center; gap: 6px; padding: 3px 10px; border-radius: 999px; background: var(--surface-sunk); font-size: var(--text-xs); color: var(--text-muted); }
.mm-left .icon { width: 12px; height: 12px; }
.np-live { grid-template-columns: repeat(auto-fill, minmax(min(100%, 440px), 1fr)); }

@media (max-width: 900px) { .np { grid-template-columns: minmax(0, 1fr); } }
@media (prefers-reduced-motion: reduce) { .np-pulse { animation: none; } .np-tile { transition: none; } }
`;

/** Adopts the Now page's styles. */
export function adoptNowStyles() {
  adopt('now', CSS);
}
