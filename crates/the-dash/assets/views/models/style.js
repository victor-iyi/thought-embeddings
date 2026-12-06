// The Models page's drawings and styles: a model's road to use as three steps (its files pinned, stored here, its
// outputs verified), each done, under way or still to do, with its words in a title; and the cards' chips.

import { el, icon } from '../../parts/dom.js';
import { adopt } from '../../parts/gl/overlay.js';

/** The three steps in order: icon, name, and what being done means. */
const STEPS = [
  ['pin', 'pinned', 'each file has its size and checksum in the registry'],
  ['box', 'stored', 'every file is in the store here'],
  ['shield', 'verified', 'its outputs agree with the reference implementation'],
];

/** The steps of a model: `done` holds whether each is done, `partly` whether the stored step is under way. */
export function readiness(done, partly, words) {
  const reached = done.findIndex((step) => !step);

  return el(
    'ol',
    { class: 'md-steps', 'aria-label': 'Readiness' },
    STEPS.map(([glyph, name, meaning], index) =>
      el(
        'li',
        { class: 'md-step', dataset: { state: done[index] ? 'done' : index === 1 && partly ? 'partly' : index === reached ? 'next' : 'todo' }, title: `${name}: ${done[index] ? 'yes' : 'not yet'}; ${meaning}${index === 1 && words ? ` (${words})` : ''}` },
        el('span', { class: 'md-step-dot' }, icon(glyph)),
        el('span', { class: 'md-step-name', text: name }),
      ),
    ),
  );
}

const CSS = `
.md-lede { display: flex; flex-wrap: wrap; gap: var(--space-2); align-items: center; }
.md-chip { display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px; border: 1px solid var(--rule); border-radius: 999px; background: var(--surface);
  font-size: var(--text-sm); color: var(--text-muted); box-shadow: var(--shadow-card); }
.md-chip b { color: var(--text); }
.md-chip .icon, .md-fact .icon { width: 13px; height: 13px; color: var(--text-muted); }
.md-chip[data-tone='recommended'] { border-color: color-mix(in srgb, var(--role-evaluation) 55%, var(--rule)); background: color-mix(in srgb, var(--role-evaluation) 8%, var(--surface)); }
.md-steps { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); margin: 0; padding: 0; list-style: none; counter-reset: step; }
.md-step { position: relative; display: grid; justify-items: center; gap: 4px; font-size: var(--text-xs); color: var(--text-muted); cursor: default; }
.md-step + .md-step::before { content: ''; position: absolute; top: 17px; right: 50%; width: 100%; height: 3px; margin-right: 18px; background: var(--rule); z-index: 0; }
.md-step[data-state='done'] + .md-step::before, .md-step[data-state='done']::before { background: var(--role-evaluation); }
.md-step-dot { position: relative; z-index: 1; display: grid; place-items: center; width: 36px; height: 36px; border-radius: 50%;
  color: var(--text-muted); background: var(--surface-sunk); border: 2px solid var(--rule); }
.md-step-dot .icon { width: 16px; height: 16px; }
.md-step[data-state='done'] .md-step-dot { color: var(--role-evaluation); border-color: var(--role-evaluation); background: color-mix(in srgb, var(--role-evaluation) 14%, var(--surface)); }
.md-step[data-state='partly'] .md-step-dot { color: var(--role-caution); border-color: var(--role-caution); border-style: dashed; }
.md-step[data-state='next'] .md-step-dot { color: var(--role-model); border-color: var(--role-model); border-style: dashed; }
.md-step[data-state='done'] .md-step-name { color: var(--text); font-weight: var(--weight-medium); }
.md-facts { display: flex; flex-wrap: wrap; gap: 6px; }
.md-fact { display: inline-flex; align-items: center; gap: 5px; padding: 3px 10px; border-radius: 999px; background: var(--surface-sunk); font-size: var(--text-xs); color: var(--text-muted); }
.md-fact b { color: var(--text); font-weight: var(--weight-medium); }
`;

/** Adopts the Models page's styles. */
export function adoptModelStyles() {
  adopt('models', CSS);
}
