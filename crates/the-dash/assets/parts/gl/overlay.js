// What the 3D views draw over their canvas in HTML: the stylesheet they share (adopted once, so no page has to link
// it), the tooltip that follows the pointer, the hint of the controls, and the colour bar of a colormap.

import { el } from '../dom.js';
import { LUT_SIZE, cssOf, lut } from './colormap.js';

/** The style sheets adopted so far, by name, so each is adopted once whatever mounts it. */
const ADOPTED = new Map();

/** Adopts `css` under `name` once for the whole page. */
export function adopt(name, css) {
  if (ADOPTED.has(name)) {
    return;
  }

  const sheet = new CSSStyleSheet();
  sheet.replaceSync(css);
  document.adoptedStyleSheets = [...document.adoptedStyleSheets, sheet];
  ADOPTED.set(name, sheet);
}

/** The styles of a 3D view: its stage, its canvas, its tooltip, its hint, its colour bar and its lasso. */
const GL_CSS = `
.gl-stage { position: relative; min-height: 320px; border-radius: var(--radius); overflow: hidden; isolation: isolate;
  background: radial-gradient(120% 90% at 50% 35%, color-mix(in srgb, var(--surface-raised) 92%, var(--accent) 8%), var(--surface-sunk)); }
.gl-stage:focus-within { box-shadow: var(--ring); }
.gl-canvas { position: absolute; inset: 0; width: 100%; height: 100%; display: block; touch-action: none; outline: none; cursor: grab; }
.gl-canvas:active { cursor: grabbing; }
.gl-stage[data-lasso='true'] .gl-canvas { cursor: crosshair; }
.gl-tip { position: absolute; z-index: 3; pointer-events: none; max-width: 300px; padding: 7px 10px; border-radius: var(--radius-small);
  background: color-mix(in srgb, var(--surface-raised) 94%, transparent); backdrop-filter: blur(8px); color: var(--text);
  border: 1px solid var(--rule); box-shadow: var(--shadow); font-size: var(--text-sm); line-height: 1.35;
  transform: translate(12px, 12px); opacity: 0; transition: opacity 90ms ease-out; }
.gl-tip[data-shown='true'] { opacity: 1; }
.gl-tip b { font-weight: var(--weight-strong); }
.gl-tip .gl-tip-text { display: block; margin-top: 3px; color: var(--text-muted); font-style: italic; }
.gl-hint { position: absolute; z-index: 2; left: var(--space-3); bottom: var(--space-3); margin: 0; padding: 4px 9px; border-radius: var(--radius-pill);
  font-size: var(--text-xs); color: var(--text-muted); background: color-mix(in srgb, var(--surface) 70%, transparent); backdrop-filter: blur(6px);
  pointer-events: none; }
.gl-caption { position: absolute; z-index: 2; right: var(--space-3); top: var(--space-3); margin: 0; padding: 4px 10px; border-radius: var(--radius-pill);
  font-size: var(--text-xs); letter-spacing: .02em; color: var(--text-muted); border: 1px dashed var(--rule-strong);
  background: color-mix(in srgb, var(--surface) 75%, transparent); backdrop-filter: blur(6px); pointer-events: none; }
.gl-lasso { position: absolute; inset: 0; z-index: 2; width: 100%; height: 100%; pointer-events: none; overflow: visible; }
.gl-lasso path { fill: color-mix(in srgb, var(--role-evaluation) 12%, transparent); stroke: var(--role-evaluation); stroke-width: 1.5; stroke-dasharray: 5 4; }
.gl-colorbar { display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: var(--space-2); font-size: var(--text-xs); color: var(--text-muted); }
.gl-colorbar-ramp { height: 8px; border-radius: var(--radius-pill); border: 1px solid var(--rule); }
.gl-fallback { padding: var(--space-4); }
@media (prefers-reduced-motion: reduce) { .gl-tip { transition: none; } }
`;

/** Adopts the 3D views' styles. */
export function adoptGlStyles() {
  adopt('gl', GL_CSS);
}

/** A tooltip inside `stage`: `show(x, y, ...children)` at CSS pixels of the stage, `hide()`. */
export function tooltip(stage) {
  const node = el('div', { class: 'gl-tip', role: 'status', 'aria-live': 'polite', dataset: { shown: 'false' } });
  stage.append(node);

  return {
    node,
    show(x, y, ...children) {
      node.replaceChildren(...children);
      const box = stage.getBoundingClientRect();
      // Kept inside the stage: flipped to the left or above the pointer near the far edges.
      const flipX = x > box.width - 320;
      const flipY = y > box.height - 90;
      node.style.left = `${x}px`;
      node.style.top = `${y}px`;
      node.style.transform = `translate(${flipX ? 'calc(-100% - 12px)' : '12px'}, ${flipY ? 'calc(-100% - 12px)' : '12px'})`;
      node.dataset.shown = 'true';
    },
    hide() {
      node.dataset.shown = 'false';
    },
  };
}

/** The colour bar of colormap `name` from `low` to `high`, each end labelled with `format`. */
export function colorbar(name, low, high, { format = (v) => String(v), label } = {}) {
  const table = lut(name);
  const stops = [];

  for (let i = 0; i < LUT_SIZE; i += 32) {
    stops.push(`${cssOf([table[i * 4] / 255, table[i * 4 + 1] / 255, table[i * 4 + 2] / 255])} ${((i / (LUT_SIZE - 1)) * 100).toFixed(1)}%`);
  }

  const last = (LUT_SIZE - 1) * 4;
  stops.push(`${cssOf([table[last] / 255, table[last + 1] / 255, table[last + 2] / 255])} 100%`);

  return el(
    'div',
    { class: 'gl-colorbar', role: 'img', 'aria-label': `${label ?? 'colour scale'}: from ${format(low)} to ${format(high)}` },
    el('span', { class: 'mono', text: format(low) }),
    el('div', { class: 'gl-colorbar-ramp', style: { background: `linear-gradient(90deg, ${stops.join(', ')})` } }),
    el('span', { class: 'mono', text: format(high) }),
  );
}
