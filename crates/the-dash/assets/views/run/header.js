// The Run page's header: a banner per caveat, the state, the coordinates as chips, the id with a copy button, device
// and timing, and the control the run's state allows.

import { badge, provenanceChip, roleChip, sourceKey, stateChip } from '../../parts/chips.js';
import { duration, el } from '../../parts/dom.js';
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

/** The header: state, coordinates as chips, the id with a copy button, device and timing, control, and the caveats. */
export function header(data, context) {
  const { row } = data;
  const fold = foldOf(data);
  const numerics = openOf(data)?.numerics ?? {};
  const age = elapsed(row);

  return el(
    'div',
    { class: 'run-head' },
    caveats(data).map(([kind, words]) => el('div', { class: 'banner', role: 'note', style: { margin: '0' } }, badge(kind), words)),
    el('div', { class: 'row' }, stateChip(row.state), el('h2', { class: 'run-name', text: row.name }), row.scratch ? badge('scratch') : null),
    el(
      'div',
      { class: 'row', 'aria-label': 'Coordinates' },
      el('span', { class: 'muted', text: `${row.experiment} / ${row.arm} / ${row.dataset} / seed ${row.seed}` }),
      fold.train.map((subject) => roleChip('train', subject)),
      fold.validation.map((subject) => roleChip('validation', subject)),
      fold.held_out.map((subject) => roleChip('held_out', subject)),
    ),
    el('div', { class: 'row' }, el('span', { class: 'muted small', text: 'run' }), copyable(row.key), provenanceChip(sourceKey(row.source))),
    el(
      'p',
      { class: 'muted small' },
      [
        `device ${row.device || 'unknown'}${row.host ? ` on ${row.host}` : ''}`,
        `precision ${written(numerics.precision)}`,
        `replay class ${written(numerics.replay ?? numerics.replay_class)}`,
        `started ${when(row.started_unix_ms)}`,
        `elapsed ${duration(age)}`,
        LIVE.has(row.state) ? `about ${duration(row.eta_s)} left` : null,
      ]
        .filter(Boolean)
        .join(' · '),
    ),
    controlsOf(data, context),
  );
}

/** The run's control, kept while its state holds, so a heartbeat's redraw of the header leaves an answer in view. */
function controlsOf(data, context) {
  if (data.controls?.state !== data.row.state) {
    data.controls = { state: data.row.state, node: controls(data.row, context, { resumeBy: data.row.state === data.reply.run?.state ? data.reply.control?.resume : undefined }) };
  }

  return data.controls.node;
}
