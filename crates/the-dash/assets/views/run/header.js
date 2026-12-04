// The Run page's header, one card: a banner per caveat, the state and name with the control the state allows, the
// coordinates as crumbs and the folds as chips, then the facts (device, precision, replay class, start, elapsed, time
// left) as small tiles and the id with a copy button.

import { badge, provenanceChip, roleChip, sourceKey, stateChip } from '../../parts/chips.js';
import { duration, el, icon } from '../../parts/dom.js';
import { adopt } from '../../parts/gl/overlay.js';
import { controls, copyable, encoderState, written } from '../common.js';
import { LIVE, elapsed, when } from '../runs.js';
import { foldOf, openOf, textOf } from './data.js';

/** What the header reads besides the run's row: the open file, the caveats' lines, and the report once it is read. */
export const HEADER_READS = new Set(['open', 'resume', 'score', 'report']);

/** The caveats the run carries, each a badge kind and its words, for the banner. */
function caveats(data) {
  const found = [];
  const encoder = encoderState(textOf(data));

  if (encoder === 'unverified') {
    found.push(['unverified', 'Parity unverified: the text encoder is pinned but its card does not say it passed its parity gate.']);
  }

  const missing = data.report?.notes?.floors_missing ?? [];
  const floorless = data.cards.some((row) => row.card?.metrics?.some((metric) => Array.isArray(metric.floors) && metric.floors.length === 0));

  if (missing.length > 0 || floorless) {
    found.push(['floors_missing', `Floors missing: ${missing.length ? missing.join('; ') : 'a score was computed with no floor'}.`]);
  }

  if (data.row.scratch) {
    found.push(['scratch', 'Scratch: a recipe outside the catalogue.']);
  }

  if (data.events.some((row) => row.line.k === 'resume' && row.line.same?.tuning === false)) {
    found.push(['warning', 'Resumed with a different tuning digest: timings before and after the resume differ in kind.']);
  }

  if (data.row.state === 'foreign') {
    found.push(['warning', 'Foreign: keyed under another numerics epoch; finish it with that build.']);
  }

  return found;
}

/** One fact of the header: an icon, a small label, and its value. */
function fact(glyph, label, value) {
  return el('div', { class: 'rh-fact', title: `${label}: ${value}` }, icon(glyph), el('small', { text: label }), el('b', { text: value }));
}

/** The header: state, name and control, coordinates and folds, the facts as tiles, the id, and the caveats. */
export function header(data, context) {
  const { row } = data;
  const fold = foldOf(data);
  const numerics = openOf(data)?.numerics ?? {};
  const age = elapsed(row);

  adopt('run-head', CSS);

  return el(
    'div',
    { class: 'run-head' },
    caveats(data).map(([kind, words]) => el('div', { class: 'banner', role: 'note', style: { margin: '0' } }, badge(kind), words)),
    el(
      'div',
      { class: 'rh-card', dataset: { state: row.state } },
      el(
        'div',
        { class: 'rh-top' },
        el('div', { class: 'rh-title' }, el('div', { class: 'row' }, stateChip(row.state), row.scratch ? badge('scratch') : null), el('h2', { class: 'run-name', text: row.name })),
        controlsOf(data, context),
      ),
      el(
        'div',
        { class: 'rh-where', 'aria-label': 'Coordinates' },
        el('span', { class: 'rh-crumbs' }, [row.experiment, row.arm, row.dataset, `seed ${row.seed}`].map((part) => el('span', { text: part }))),
        fold.train.map((subject) => roleChip('train', subject)),
        fold.validation.map((subject) => roleChip('validation', subject)),
        fold.held_out.map((subject) => roleChip('held_out', subject)),
      ),
      el(
        'div',
        { class: 'rh-facts' },
        fact('chip', 'device', `${row.device || 'unknown'}${row.host ? ` · ${row.host}` : ''}`),
        fact('ruler', 'precision', written(numerics.precision)),
        fact('layers', 'replay class', written(numerics.replay ?? numerics.replay_class)),
        fact('clock', 'started', when(row.started_unix_ms)),
        fact('activity', 'elapsed', duration(age)),
        LIVE.has(row.state) ? fact('flag', 'left', `~${duration(row.eta_s)}`) : null,
      ),
      el('div', { class: 'rh-id' }, el('span', { class: 'muted small', text: 'run id' }), copyable(row.key), provenanceChip(sourceKey(row.source))),
    ),
  );
}

const CSS = `
.rh-card { display: grid; gap: var(--space-3); padding: var(--space-4) var(--space-5); border: 1px solid var(--rule); border-radius: var(--radius); box-shadow: var(--shadow-card);
  background: radial-gradient(120% 160% at 0% 0%, color-mix(in srgb, var(--tone, var(--role-model)) 8%, var(--surface)), var(--surface) 55%); }
.rh-card[data-state='finished'] { --tone: var(--role-evaluation); }
.rh-card[data-state='failed'] { --tone: var(--danger); }
.rh-card[data-state='paused'], .rh-card[data-state='stale'], .rh-card[data-state='stopped'] { --tone: var(--role-caution); }
.rh-top { display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: var(--space-3); }
.rh-title { display: grid; gap: 6px; min-width: 0; }
.rh-title .run-name { margin: 0; overflow-wrap: anywhere; }
.rh-where { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; }
.rh-crumbs { display: inline-flex; flex-wrap: wrap; gap: 4px; margin-right: 6px; }
.rh-crumbs span { padding: 2px 9px; border-radius: 999px; background: var(--surface-sunk); font-size: var(--text-xs); color: var(--text-muted); }
.rh-facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: var(--space-2); }
.rh-fact { display: grid; grid-template-columns: auto minmax(0, 1fr); column-gap: 8px; align-items: center; padding: var(--space-2) var(--space-3); border-radius: var(--radius-small); background: var(--surface-sunk); }
.rh-fact .icon { grid-row: span 2; width: 15px; height: 15px; color: var(--text-muted); }
.rh-fact small { font-size: var(--text-xs); color: var(--text-muted); }
.rh-fact b { overflow: hidden; font-size: var(--text-sm); font-weight: var(--weight-medium); text-overflow: ellipsis; white-space: nowrap; font-variant-numeric: tabular-nums; }
.rh-id { display: flex; flex-wrap: wrap; align-items: center; gap: var(--space-2); }
`;

/** The run's control, kept while its state holds, so a heartbeat's redraw of the header leaves an answer in view. */
function controlsOf(data, context) {
  if (data.controls?.state !== data.row.state) {
    data.controls = { state: data.row.state, node: controls(data.row, context, { resumeBy: data.row.state === data.reply.run?.state ? data.reply.control?.resume : undefined }) };
  }

  return data.controls.node;
}
