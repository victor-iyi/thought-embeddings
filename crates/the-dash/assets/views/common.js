// What several pages share: a command with a copy button, a run's control buttons, the selection trail read from a
// run's score and selection lines, the text encoder's state, a recorded value and a size in words, the chip of a live
// source, the check of one value's source and the words for one sent without it, and the metrics and curve width the
// pages ask the API for.

import { controlToken } from '../api.js';
import { provenanceChip, sourceKey } from '../parts/chips.js';
import { count, el, goTo, icon, isNumber } from '../parts/dom.js';
import { inlined } from '../snapshot.js';
import { metricName } from '../parts/scorebar.js';
import { when } from './runs.js';

/** The metrics the pages offer, as the API names them, with their words. */
export const METRICS = [
  ['rank_percentile', 'rank percentile'],
  ['mrr', 'MRR'],
  ['top-1', 'top-1'],
  ['top-5', 'top-5'],
  ['top-10', 'top-10'],
];

/** The pixel width series are reduced to. */
export const PX = 900;

/** How long after a read a page waits before the second read that follows a resume; the server's tail reads four
 * times a second, so by then it has read the new attempt's first lines. */
export const SETTLE_MS = 1500;

/**
 * Whether a run last read at `read` (`{ attempt, settle, readAt }`) is to be read again now that its row says
 * `attempt`: a later attempt resumed it, or the settle read after a resume is due.
 */
export function rereadDue(read, attempt) {
  return attempt > read.attempt || (read.settle > 0 && Date.now() - read.readAt >= SETTLE_MS);
}

/** The newest `seq` of `lines` that still counts (not lost), or `floor` when none is newer. */
export function newestCounting(lines, floor = -1) {
  return lines.reduce((newest, line) => (line.lost ? newest : Math.max(newest, line.seq)), floor);
}

/** The requests a run in each state can take, in the order the buttons show them. */
const REQUESTS = {
  running: ['pause', 'stop', 'seal'],
  preparing: ['stop'],
  paused: ['resume', 'stop', 'seal'],
  stopped: ['resume'],
  stale: ['resume'],
  failed: ['resume'],
  claimed: ['pause', 'resume', 'stop', 'seal'],
};

/** Each request's words and glyph. */
const ASKS = { pause: ['Pause', 'pause'], resume: ['Resume', 'play'], stop: ['Stop', 'stop'], seal: ['Seal now', 'check'] };

/** A recorded value in words: text as it is, anything else as JSON, a missing one as "not recorded". */
export function written(value) {
  if (value === null || value === undefined) {
    return 'not recorded';
  }

  return typeof value === 'string' ? value : JSON.stringify(value);
}

/** Bytes in words, in binary units; `exact` adds the count of bytes. */
export function bytesWords(bytes, { exact = false } = {}) {
  if (!isNumber(bytes)) {
    return 'unknown';
  }

  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let value = bytes;
  let at = 0;

  while (value >= 1024 && at < units.length - 1) {
    value /= 1024;
    at += 1;
  }

  const words = `${at === 0 ? count(value) : value.toFixed(1)} ${units[at]}`;

  return exact && at > 0 ? `${words} (${count(bytes)} bytes)` : words;
}

/** What live sources read, in words. */
const LIVE_WORDS = { probe: "this machine's sensors", tier: "the tier's list of claims", store: "this store's folders" };

/** A live source as a chip: what was read and when; "no source" for a value sent without one. */
export function liveChip(source) {
  if (!source || typeof source !== 'object' || !source.live) {
    return provenanceChip(sourceKey(source));
  }

  const what = LIVE_WORDS[source.live] ?? source.live;

  return el('span', { class: 'chip', title: `read live from ${what}, not from an artifact` }, `read ${when(source.read_unix_ms)}`);
}

/** `value` through the page's source check: itself when it carries its source, `false` when it came without one, `null`
 * when there is none. */
export function checked(value, what, context) {
  if (!value) {
    return null;
  }

  try {
    return context.api.sourced(value, what);
  } catch (error) {
    if (error?.name === 'NoSource') {
      return false;
    }

    throw error;
  }
}

/** The words for a value that came without its source, with the refusal chip. */
export function unsourced(what) {
  return el('p', { class: 'row' }, provenanceChip(null), el('span', { class: 'muted', text: `${what} came without its source and is not drawn.` }));
}

/** A command with a button that copies it. */
export function copyable(command) {
  return el(
    'span',
    { class: 'command' },
    el('code', { text: command }),
    el('button', { type: 'button', class: 'button', 'aria-label': `copy ${command}`, text: 'Copy', onclick: () => navigator.clipboard?.writeText(command) }),
  );
}

/**
 * The control a run's state allows: Pause, Resume, Stop and Seal now (`only` narrows them). With control off it shows
 * the command to copy instead. `resumeBy` is what a resume does (`request`, `start` or `tier`), as the run's reply says.
 */
export function controls(row, context, { only, resumeBy } = {}) {
  // A job of this dashboard that holds the run (queued or running) is its resume already: the page offers no second.
  const holder = (context.stream?.jobs ?? []).find((job) => job.run === row.key && HOLDING.has(job.state));
  const asks = (REQUESTS[row.state] ?? []).filter((ask) => (!only || only.includes(ask)) && !(ask === 'resume' && holder));

  if (holder && asks.length === 0) {
    return el('span', { class: 'muted', role: 'status', text: heldBy(holder) });
  }

  if (asks.length === 0) {
    return null;
  }

  if (context.meta?.control !== true || controlToken() === null) {
    return el('div', { class: 'commands' }, el('span', { class: 'muted small', text: 'Control is off on this page. From a shell:' }), asks.map((ask) => copyable(`the runs ${ask} ${row.id}`)));
  }

  const by = resumeBy ?? (row.state === 'paused' ? 'request' : row.state === 'claimed' ? 'tier' : 'start');
  const status = el('span', { class: 'muted', role: 'status', 'aria-live': 'polite' });
  const buttons = asks.map((ask) => {
    const [label, glyph] = ASKS[ask];
    let words = label;

    if (ask === 'resume' && by === 'start') {
      words = 'Resume (starts `the train resume`)';
    } else if (by === 'tier') {
      words = `${label} (through the tier)`;
    }

    return el(
      'button',
      {
        type: 'button',
        class: 'button',
        onclick: async (event) => {
          const button = event.currentTarget;
          button.disabled = true;
          status.textContent = `asking to ${ask}…`;

          try {
            const answer = await context.api.control(row.key, ask);

            if (answer?.did === 'started') {
              // The job holds the run now: no second resume from here.
              button.remove();
              const job = context.stream?.jobs?.find((item) => item.id === answer.job);
              status.textContent = `${heldBy(job ?? { id: answer.job, state: answer.state })} (see Operate): ${answer.command}`;
              return;
            }

            status.textContent = answer?.did === 'tier' ? (answer.note ?? 'takes effect within 30 s') : `acknowledged: ${answer?.state ?? ask}`;
          } catch (error) {
            status.textContent = refusalWords(error, ask, row);
          } finally {
            button.disabled = false;
          }
        },
      },
      icon(glyph),
      words,
    );
  });

  return el('div', { class: 'row' }, buttons, status);
}

/** The states of a job that hold its run: it waits for a slot or trains. */
const HOLDING = new Set(['queued', 'running', 'paused']);

/** What job `job` does with the run, in words. */
function heldBy(job) {
  switch (job.state) {
    case 'queued':
      return `job ${job.id} resumes this run when a training slot frees: it waits in the queue`;
    case 'paused':
      return `job ${job.id} holds this run, paused`;
    default:
      return `job ${job.id} resumes this run`;
  }
}

/** Why a control request did not go through, in words. */
function refusalWords(error, ask, row) {
  switch (error?.status) {
    case 403:
      return `control is off: run \`the runs ${ask} ${row.id}\``;
    case 503:
      return 'the dashboard is stopping; it starts no job';
    case 504:
      return 'no acknowledgement in time: the trainer may be between updates';
    default:
      return String(error?.message ?? error);
  }
}

/** An events reply's line as the cards endpoint writes a score: label, purpose, scorecard and card beside its source. */
export function scoreRow(row) {
  const line = row.line;

  return { seq: line.seq, u: line.u, t: line.t, label: line.label, purpose: line.purpose, scorecard: line.scorecard, card: line.card, lost: row.lost, source: row.source };
}

/** A metric's name in words, from Verdict's tagged name or from a name as a recipe writes it (`top-5`, `mrr`). */
export function metricLabel(name) {
  if (typeof name === 'string') {
    const lower = name.toLowerCase().replaceAll('_', '-').replaceAll(' ', '-');

    return { mrr: 'MRR', 'rank-percentile': 'rank percentile' }[lower] ?? lower;
  }

  return metricName(name).label;
}

/**
 * The selection trail: each `selection` line's metric, read from the score it names, as a validation score at its
 * unit. A `selection` line names the card's metric it read (`metric`), and that one is taken. A line written before
 * it did carries only a value, so the metric is the card's metric of that value; where several metrics share it, the
 * one `preferred` names (the run's selection rule), else the first, with the others in `tied`. `scores` are score
 * rows, `selections` events rows.
 */
export function selectionTrail(scores, selections, preferred = null) {
  const bySeq = new Map(scores.filter((row) => !row.lost).map((row) => [row.seq, row]));
  const fallback = preferred === null || preferred === undefined ? null : metricLabel(preferred);
  const trail = [];

  for (const row of selections) {
    const line = row.line;

    if (row.lost || line?.k !== 'selection') {
      continue;
    }

    const score = bySeq.get(line.of);
    const metrics = score?.card?.metrics ?? [];
    const equal = metrics.filter((candidate) => candidate.value === line.value);
    const named = line.metric
      ? metrics.find((candidate) => metricLabel(candidate.name) === metricLabel(line.metric))
      : fallback === null
        ? undefined
        : equal.find((candidate) => metricLabel(candidate.name) === fallback);
    const metric = named ?? equal[0];

    if (metric) {
      const tied = named || equal.length < 2 ? [] : equal.map((candidate) => metricLabel(candidate.name));
      trail.push({ x: line.u, role: 'validation', metric, tied, source: score.source, scorecard: line.scorecard, label: score.label, best: line.best });
    }
  }

  return trail;
}

/**
 * Whether a text encoder's card shows it verified: `verified`, `unverified` (a card that does not say it passed its
 * parity gate counts as unverified), or `none` when the run names no text encoder.
 */
export function encoderState(text) {
  if (text === null || text === undefined || (typeof text === 'object' && Object.keys(text).length === 0)) {
    return 'none';
  }

  const passed = text.passed ?? text.verified ?? text.parity?.passed ?? (text.parity === 'passed' || text.parity === 'verified' ? true : undefined);

  return passed === true ? 'verified' : 'unverified';
}

/**
 * The next step an empty state offers: a button to the page `hash` names, or nothing in a snapshot, which has no
 * server to start work on.
 */
export function nextStep(label, hash, { kind = 'primary', live = true } = {}) {
  return live && inlined() ? null : goTo(label, hash, { kind });
}
