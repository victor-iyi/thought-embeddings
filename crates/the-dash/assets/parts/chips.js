// Chips: a run's state, a job's state, a split's role, a caution badge, the provenance chip and the live pill. Each
// says its meaning with a glyph and a word; colour comes third, so the page reads in greyscale.
//
//   stateChip(state)     a run: pending, running, paused, finished, failed, stale, ... (`STATES`)
//   jobStateChip(state)  a job the dashboard started: queued, running, paused, succeeded, failed, cancelled (`JOB_STATES`)

import { duration, el, icon, isNumber, short } from './dom.js';

/** Every state a run can be in, with its glyph and its word. */
export const STATES = {
  pending: { glyph: 'dot', word: 'pending' },
  claimed: { glyph: 'arrows', word: 'claimed elsewhere' },
  preparing: { glyph: 'ellipsis', word: 'preparing' },
  running: { glyph: 'play', word: 'running' },
  paused: { glyph: 'pause', word: 'paused' },
  stopped: { glyph: 'stop', word: 'stopped' },
  finishing: { glyph: 'hourglass', word: 'finishing' },
  finished: { glyph: 'check', word: 'finished' },
  failed: { glyph: 'cross', word: 'failed' },
  stale: { glyph: 'question', word: 'stale' },
  foreign: { glyph: 'slashed', word: 'foreign' },
};

/** A run's state as a chip; an unknown state is shown by its own name with a question mark. */
export function stateChip(state) {
  const known = STATES[state] ?? { glyph: 'question', word: String(state ?? 'unknown') };

  return el('span', { class: 'chip state', dataset: { state: String(state) } }, icon(known.glyph), known.word);
}

/** Every state a job the dashboard starts can be in, with its glyph and its word. */
export const JOB_STATES = {
  queued: { glyph: 'ellipsis', word: 'queued' },
  running: { glyph: 'play', word: 'running' },
  paused: { glyph: 'pause', word: 'paused' },
  succeeded: { glyph: 'check', word: 'succeeded' },
  failed: { glyph: 'cross', word: 'failed' },
  cancelled: { glyph: 'stop', word: 'cancelled' },
};

/** A job's state as a chip; an unknown state is shown by its own name with a question mark. */
export function jobStateChip(state) {
  const known = JOB_STATES[state] ?? { glyph: 'question', word: String(state ?? 'unknown') };

  return el('span', { class: 'chip job', dataset: { job: String(state) } }, icon(known.glyph), known.word);
}

/** The roles a split or a score can have, with their glyph and words. */
const ROLES = {
  train: { glyph: 'dot', word: 'train' },
  validation: { glyph: 'check', word: 'validation' },
  held_out: { glyph: 'lock', word: 'held out' },
};

/** A role chip: `train`, `validation` (filled) or `held_out` (outlined, with a lock); `detail` follows the words. */
export function roleChip(role, detail) {
  const known = ROLES[role] ?? { glyph: 'dot', word: String(role) };
  const className = `chip role-${String(role).replace('_', '-')}`;

  return el('span', { class: className }, icon(known.glyph), known.word, detail ? el('span', { class: 'muted', text: detail }) : null);
}

/** The caution badges and their words. */
const BADGES = {
  unverified: 'unverified text encoder',
  scratch: 'scratch recipe',
  stale: 'stale',
  floors_missing: 'floors missing',
  position_locked: 'stimulus-and-position-locked',
  undeclared: 'model fit undeclared',
  warning: 'warning',
};

/** A caution badge: a warning glyph and a word; `text` replaces the kind's own words, `title` explains it. */
export function badge(kind, text, title) {
  return el(
    'span',
    { class: `badge ${kind}`, title: title ?? null, dataset: { badge: kind } },
    icon('warning'),
    text ?? BADGES[kind] ?? kind,
  );
}

/** The provenance chip: the first eight hex digits of `key`; a click opens Store on it. */
export function provenanceChip(key, onOpen) {
  if (typeof key !== 'string' || key.length === 0) {
    return el('span', { class: 'refusal', title: 'this value names no artifact' }, icon('warning'), 'no source');
  }

  const open = onOpen ?? ((target) => (location.hash = `#/store/${target}`));

  return el(
    'button',
    {
      type: 'button',
      class: 'provenance',
      title: `artifact ${key}: open it in Store`,
      'aria-label': `artifact ${short(key)}, open in Store`,
      onclick: (event) => {
        event.stopPropagation();
        open(key);
      },
    },
    icon('link'),
    short(key),
  );
}

/** The artifact a source names, if any: `{artifact}`, `{journal}` (the run's key) or the first of `{scorecards}`. */
export function sourceKey(source) {
  if (!source || typeof source !== 'object') {
    return null;
  }

  return source.artifact ?? source.journal ?? source.scorecards?.[0] ?? null;
}

// The heartbeat is written at most once a second and the server scans once a second, so a few seconds of quiet is
// normal; past these ages the pill says the run has gone quiet, then that it may be gone.
/** Seconds of quiet after which the pill turns amber. */
const AMBER_AFTER_S = 10;

/** Seconds of quiet after which the pill turns red. */
const RED_AFTER_S = 60;

/** The live pill: the age of the newest heartbeat, amber then red as it grows; `null` when no run is live. */
export function livePill(heartbeatUnixMs, nowUnixMs = Date.now()) {
  if (!isNumber(heartbeatUnixMs)) {
    return el('span', { class: 'pill', dataset: { age: 'none' }, role: 'status' }, el('span', { class: 'dot' }), 'no live run');
  }

  const age = Math.max(0, (nowUnixMs - heartbeatUnixMs) / 1000);
  let level = 'fresh';
  let words = `live, ${duration(age)} ago`;

  if (age >= RED_AFTER_S) {
    level = 'red';
    words = `silent ${duration(age)}`;
  } else if (age >= AMBER_AFTER_S) {
    level = 'amber';
    words = `quiet ${duration(age)}`;
  }

  return el(
    'span',
    { class: 'pill', dataset: { age: level }, role: 'status', title: `newest heartbeat ${new Date(heartbeatUnixMs).toLocaleString()}` },
    el('span', { class: 'dot' }),
    words,
  );
}
