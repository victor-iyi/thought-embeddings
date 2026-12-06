// The run states as one strip of pills: each state's icon, colour and count, a click filtering the list to it (and a
// second click clearing it). Now's ring draws the same states, so their icons and colours live here once.

import { count, el, icon } from '../../parts/dom.js';
import { adopt } from '../../parts/gl/overlay.js';

/** Each state's icon and colour token, in the order the ring and the strip draw them. */
export const STATES = [
  ['running', 'play', '--role-model'],
  ['paused', 'pause', '--role-caution'],
  ['pending', 'dot', '--text-muted'],
  ['stale', 'question', '--role-caution'],
  ['failed', 'cross', '--danger'],
  ['stopped', 'stop', '--role-caution'],
  ['foreign', 'slashed', '--role-chance'],
  ['finished', 'check', '--role-evaluation'],
];

/** A `state:` word in a filter. */
const STATE_WORD = /(^|\s)state:\S+/g;

/** The state a filter names, if it names one. */
export function stateOf(filter) {
  return filter.match(/(?:^|\s)state:(\S+)/)?.[1] ?? null;
}

/** `filter` with its state word replaced by `state`, or removed when `state` is null. */
export function withState(filter, state) {
  const rest = filter.replace(STATE_WORD, ' ').replace(/\s+/g, ' ').trim();

  return state ? `${rest} state:${state}`.trim() : rest;
}

/** The strip over `rows`: one pill per state that has a run, `active` pressed, `onPick` called with the state or null. */
export function stateStrip(rows, active, onPick) {
  const counts = new Map();

  for (const row of rows) {
    counts.set(row.state, (counts.get(row.state) ?? 0) + 1);
  }

  const pill = (state, glyph, token, n) =>
    el(
      'button',
      { type: 'button', class: 'rs-pill', style: { '--tone': `var(${token})` }, 'aria-pressed': String(active === state), title: active === state ? 'Show every state' : `Show only ${state} runs`, onclick: () => onPick(active === state ? null : state) },
      el('span', { class: 'rs-dot' }, icon(glyph)),
      el('b', { text: count(n) }),
      state,
    );

  return el(
    'div',
    { class: 'rs-strip', role: 'group', 'aria-label': 'Filter by state' },
    el('button', { type: 'button', class: 'rs-pill rs-all', 'aria-pressed': String(!active), onclick: () => onPick(null) }, el('span', { class: 'rs-dot' }, icon('list')), el('b', { text: count(rows.length) }), 'all'),
    STATES.filter(([state]) => counts.get(state) || active === state).map(([state, glyph, token]) => pill(state, glyph, token, counts.get(state) ?? 0)),
  );
}

const CSS = `
.rs-strip { display: flex; flex-wrap: wrap; gap: 6px; }
.rs-pill { --tone: var(--text-muted); display: inline-flex; align-items: center; gap: 6px; padding: 4px 12px 4px 5px; border: 1px solid var(--rule); border-radius: 999px;
  background: var(--surface); color: var(--text-muted); font: inherit; font-size: var(--text-sm); cursor: pointer; transition: border-color 120ms ease, background 120ms ease; }
.rs-pill b { color: var(--text); font-variant-numeric: tabular-nums; }
.rs-pill:hover { border-color: color-mix(in srgb, var(--tone) 50%, var(--rule)); }
.rs-pill[aria-pressed='true'] { border-color: var(--tone); background: color-mix(in srgb, var(--tone) 12%, var(--surface)); color: var(--text); }
.rs-pill:focus-visible { outline: 2px solid var(--tone); outline-offset: 2px; }
.rs-all { --tone: var(--role-model); }
.rs-dot { display: grid; place-items: center; width: 22px; height: 22px; border-radius: 50%; color: var(--tone); background: color-mix(in srgb, var(--tone) 16%, transparent); }
.rs-dot .icon { width: 11px; height: 11px; }
@media (prefers-reduced-motion: reduce) { .rs-pill { transition: none; } }
`;

/** Adopts the strip's styles. */
export function adoptStripStyles() {
  adopt('runs-strip', CSS);
}
