// The styles of the Sync page, adopted once when it first opens: the two places and the link between them, and the
// job cards. The link flows while the tier answers and is still under `prefers-reduced-motion`.

import { adopt } from '../../parts/gl/overlay.js';

const CSS = `
.sy-topology { display: grid; grid-template-columns: minmax(0, 1fr) minmax(120px, 0.8fr) minmax(0, 1fr); align-items: center; gap: var(--space-3);
  padding: var(--space-5); border: 1px solid var(--rule); border-radius: var(--radius); box-shadow: var(--shadow-card);
  background: radial-gradient(90% 140% at 50% 0%, color-mix(in srgb, var(--role-evaluation) 8%, var(--surface)), var(--surface) 70%); }
.sy-loading { grid-template-columns: 1fr; min-height: 120px; place-items: center; }
.sy-place { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: var(--space-3); align-items: center; padding: var(--space-4); border: 1px solid var(--rule);
  border-radius: var(--radius); background: var(--surface); min-width: 0; --tone: var(--role-model); }
.sy-place[data-kind='remote'] { --tone: var(--role-evaluation); }
.sy-place[data-state='down'] { --tone: var(--danger); }
.sy-place[data-state='none'] { --tone: var(--role-chance); border-style: dashed; }
.sy-place-glyph { display: grid; place-items: center; width: 52px; height: 52px; border-radius: 14px; color: var(--tone);
  background: linear-gradient(145deg, color-mix(in srgb, var(--tone) 22%, transparent), color-mix(in srgb, var(--tone) 6%, transparent)); border: 1px solid color-mix(in srgb, var(--tone) 35%, transparent); }
.sy-place-icon { width: 26px; height: 26px; }
.sy-place-text { display: grid; gap: 3px; min-width: 0; }
.sy-place-title { font-weight: var(--weight-strong); }
.sy-place-path { font-size: var(--text-xs); color: var(--text-muted); overflow-wrap: anywhere; }
.sy-place-note { font-size: var(--text-xs); color: var(--tone); font-weight: var(--weight-medium); }
.sy-link { position: relative; display: grid; justify-items: center; gap: 6px; --tone: var(--role-model); }
.sy-link[data-state='down'] { --tone: var(--danger); }
.sy-link[data-state='none'] { --tone: var(--role-chance); }
.sy-link-line { width: 100%; height: 40px; overflow: visible; }
.sy-wire { stroke: color-mix(in srgb, var(--tone) 45%, transparent); stroke-width: 3; stroke-linecap: round; }
.sy-link[data-state='down'] .sy-wire { stroke-dasharray: 26 14; }
.sy-link[data-state='none'] .sy-wire { stroke-dasharray: 2 7; }
.sy-flow { stroke: var(--tone); stroke-width: 3; stroke-linecap: round; stroke-dasharray: 10 22; animation: sy-flow 1.4s linear infinite; }
.sy-link-mark { position: absolute; top: 6px; display: grid; place-items: center; width: 28px; height: 28px; border-radius: 50%; background: var(--surface);
  border: 2px solid var(--tone); color: var(--tone); }
.sy-link-mark path { fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.sy-link-words { font-size: var(--text-xs); color: var(--tone); font-weight: var(--weight-medium); text-align: center; }
@keyframes sy-flow { to { stroke-dashoffset: -32; } }

.sy-jobs { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 300px), 1fr)); gap: var(--space-4); }
.sy-job { display: grid; align-content: start; gap: var(--space-3); padding: var(--space-4); border: 1px solid var(--rule); border-radius: var(--radius);
  background: var(--surface-sunk); --tone: var(--role-evaluation); }
.sy-job[data-kind='push'] { --tone: var(--role-model); }
.sy-job-head { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: var(--space-3); align-items: center; }
.sy-job-head h3 { margin: 0; }
.sy-job-head p { margin: 2px 0 0; }
.sy-job-glyph { display: grid; place-items: center; width: 36px; height: 36px; border-radius: 10px; color: var(--tone); background: color-mix(in srgb, var(--tone) 14%, transparent); }
.sy-job-glyph .icon { width: 18px; height: 18px; }

@media (max-width: 860px) { .sy-topology { grid-template-columns: minmax(0, 1fr); } .sy-link-line { transform: rotate(90deg); width: 60px; } }
@media (prefers-reduced-motion: reduce) { .sy-flow { animation: none; } }
`;

/** Adopts the Sync page's styles. */
export function adoptSyncStyles() {
  adopt('sync', CSS);
}
