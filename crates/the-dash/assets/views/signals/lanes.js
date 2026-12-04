// The reading track under the traces, on the waveform's time axis. Sentences and trials are ribbons that carry their
// text; words are tiles; fixations are the scanpath: each a capsule coloured by how long the eye rested (one fixed
// scale, so a colour means the same duration wherever the page is), joined to the next by a saccade arc whose height
// grows with the jump, regressions (a jump back to an earlier word) in their own colour under the line. A key and the
// counts of the range follow. An SVG, so every event reads as text to assistive technology and a hover names it. Every
// event is a button: a click or Enter opens it (the page zooms to it and marks its stretch on the waveform).

import { colour, el, svg } from '../../parts/dom.js';
import { heatColour } from '../../parts/heatmap.js';
import { GUTTER } from '../../parts/wave.js';

/** The lanes in order: each kind's words, colour token and height in CSS pixels. */
const LANES = [
  { kind: 'sentence', words: 'sentences', token: '--role-content', height: 30 },
  { kind: 'trial', words: 'trials', token: '--role-content', height: 30 },
  { kind: 'word', words: 'words', token: '--series-6', height: 24 },
  { kind: 'word_onset', words: 'word onsets', token: '--series-6', height: 24 },
  { kind: 'fixation', words: 'fixations', token: '--series-5', height: 66 },
];

/** The fixation durations the colour scale spans, milliseconds; a shorter or longer one takes the end colour. */
const DURATION_MS = [60, 480];

/** The band above the fixation capsules that the saccade arcs rise into, and the one under them regressions dip into. */
const [ARC_UP, ARC_DOWN] = [30, 14];

/** The pixels one character of lane text takes, for cutting text to its box. */
const CHAR_PX = 6.4;

/** `text` cut to fit `pixels`, with an ellipsis when cut. */
function fit(text, pixels) {
  const most = Math.floor((pixels - 10) / CHAR_PX);

  if (!text || most < 2) {
    return '';
  }

  return text.length > most ? `${text.slice(0, most - 1)}…` : text;
}

/** An event's words for its title. */
function describe(event) {
  return `${event.kind.replace('_', ' ')} at ${event.t.toFixed(3)} s for ${(event.duration * 1000).toFixed(0)} ms${event.text ? `: ${event.text}` : ''}`;
}

/** The attributes that make an event's group a button, marked when it is the event in focus. */
function hit(event, focus, extra = '') {
  return {
    class: `lane-event${extra}${event.event === focus ? ' is-focus' : ''}`,
    tabindex: 0,
    role: 'button',
    'aria-label': `Open ${describe(event)}`,
    dataset: { event: String(event.event) },
  };
}

/** The horizontal extent of `event` on the axis, clipped to the plot; `null` when nothing of it shows. */
function span(event, xOf, width) {
  const a = Math.max(GUTTER, xOf(event.t));
  const b = Math.min(width, xOf(event.t + event.duration));

  return b > a ? [a, b] : null;
}

/** A ribbon lane (sentences, trials): one rounded band per event with its text. */
function ribbons(group, events, { top, height, token, xOf, width, fill, text, focus }) {
  for (const event of events) {
    const at = span(event, xOf, width);

    if (!at) {
      continue;
    }

    const [a, b] = at;
    const words = fit(event.text, b - a);

    group.append(
      svg(
        'g',
        hit(event, focus),
        svg('title', { text: describe(event) }),
        svg('rect', { x: a + 0.5, y: top + 3, width: Math.max(1, b - a - 1), height: height - 6, rx: Math.min(8, (height - 6) / 2), fill: `url(#${fill})`, stroke: colour(token), 'stroke-opacity': 0.55, 'stroke-width': 1 }),
        words ? svg('text', { x: a + 8, y: top + height / 2 + 4, fill: text, 'font-size': 11.5, 'font-weight': 500, text: words }) : null,
      ),
    );
  }
}

/** A tile lane (words, word onsets): one small block per event with its text. */
function tiles(group, events, { top, height, token, xOf, width, text, focus }) {
  for (const event of events) {
    const at = span(event, xOf, width);

    if (!at) {
      continue;
    }

    const [a, b] = at;
    const words = fit(event.text, b - a);

    group.append(
      svg(
        'g',
        hit(event, focus),
        svg('title', { text: describe(event) }),
        svg('rect', { x: a + 0.5, y: top + 3, width: Math.max(1, b - a - 1), height: height - 6, rx: 3, fill: colour(token), 'fill-opacity': 0.18, stroke: colour(token), 'stroke-opacity': 0.6, 'stroke-width': 0.8 }),
        words ? svg('text', { x: a + 4, y: top + height / 2 + 4, fill: text, 'font-size': 11, text: words }) : null,
      ),
    );
  }
}

/** The scanpath: capsules coloured by duration, saccade arcs above, regressions below; returns its counts. */
function scanpath(group, events, { top, height, xOf, width, text, focus }) {
  const line = top + ARC_UP + (height - ARC_UP - ARC_DOWN) / 2;
  const capsule = height - ARC_UP - ARC_DOWN;
  const forward = colour('--role-model');
  const back = colour('--role-held-out');
  const ink = colour('--page');
  const counts = { fixations: 0, regressions: 0, total_ms: 0 };
  let previous = null;

  for (const event of events) {
    const at = span(event, xOf, width);
    const ms = event.duration * 1000;
    counts.fixations += 1;
    counts.total_ms += ms;

    // The jump from the previous fixation: back when it lands on an earlier word than the one it left.
    if (previous && at && previous.at) {
      const from = previous.at[1];
      const to = at[0];
      const regression = Number.isFinite(event.parent) && Number.isFinite(previous.event.parent) && event.parent < previous.event.parent;
      const words = regression ? 'regression: back to an earlier word' : event.parent === previous.event.parent ? 'refixation of the same word' : 'saccade forward';

      counts.regressions += regression ? 1 : 0;

      if (to - from > -2) {
        const mid = (from + to) / 2;
        const rise = Math.min(regression ? ARC_DOWN - 2 : ARC_UP - 4, 6 + Math.abs(to - from) * 0.22);
        const y = regression ? line + capsule / 2 + 1 : line - capsule / 2 - 1;
        const d = `M${from} ${y}Q${mid} ${regression ? y + rise * 2 : y - rise * 2} ${to} ${y}`;

        group.append(svg('path', { class: 'lane-arc', d, fill: 'none', stroke: regression ? back : forward, 'stroke-width': regression ? 1.6 : 1.2, 'stroke-opacity': regression ? 0.95 : 0.6, 'stroke-dasharray': regression ? '3 2' : null }, svg('title', { text: words })));
      }
    }

    if (at) {
      const [a, b] = at;
      const fill = heatColour(ms, DURATION_MS, 'viridis');
      const words = fit(event.text, b - a);
      const light = ms > (DURATION_MS[0] + DURATION_MS[1]) / 2;

      group.append(
        svg(
          'g',
          hit(event, focus, ' lane-fixation'),
          svg('title', { text: `${describe(event)}` }),
          svg('rect', { x: a + 0.5, y: line - capsule / 2, width: Math.max(2, b - a - 1), height: capsule, rx: Math.min(capsule / 2, Math.max(1, (b - a) / 2)), fill, stroke: colour('--surface'), 'stroke-width': 1 }),
          words ? svg('text', { x: (a + b) / 2, y: line + 4, 'text-anchor': 'middle', fill: light ? ink : text, 'font-size': 10.5, 'font-weight': 500, text: words }) : null,
        ),
      );
    }

    previous = { event, at };
  }

  return counts;
}

/** The gradients the ribbon lanes fill with, made once per drawing. */
function gradients(id) {
  const tint = colour('--role-content');

  return svg(
    'defs',
    null,
    svg('linearGradient', { id, x1: 0, x2: 0, y1: 0, y2: 1 }, svg('stop', { offset: '0%', 'stop-color': tint, 'stop-opacity': 0.32 }), svg('stop', { offset: '100%', 'stop-color': tint, 'stop-opacity': 0.12 })),
  );
}

/** The key under the lanes: the duration scale, the two arcs, and the counts of the range. */
function key(counts) {
  const stops = Array.from({ length: 9 }, (_, i) => `${heatColour(DURATION_MS[0] + ((DURATION_MS[1] - DURATION_MS[0]) * i) / 8, DURATION_MS, 'viridis')} ${i * 12.5}%`).join(', ');
  const mean = counts.fixations > 0 ? counts.total_ms / counts.fixations : 0;

  return el(
    'div',
    { class: 'lane-key' },
    el('span', { class: 'lane-key-item' }, el('span', { class: 'mono', text: `≤${DURATION_MS[0]}` }), el('span', { class: 'lane-ramp', style: { background: `linear-gradient(90deg, ${stops})` } }), el('span', { class: 'mono', text: `≥${DURATION_MS[1]} ms` }), 'fixation'),
    el('span', { class: 'lane-key-item' }, el('i', { class: 'lane-swatch', dataset: { arc: 'forward' } }), 'saccade forward'),
    el('span', { class: 'lane-key-item' }, el('i', { class: 'lane-swatch', dataset: { arc: 'back' } }), 'regression'),
    el(
      'span',
      { class: 'lane-stats' },
      el('b', { text: String(counts.fixations) }),
      ' fixations · mean ',
      el('b', { text: `${mean.toFixed(0)} ms` }),
      ' · ',
      el('b', { text: String(counts.regressions) }),
      ` regressions${counts.fixations > 1 ? ` (${((counts.regressions / (counts.fixations - 1)) * 100).toFixed(0)}% of jumps)` : ''}`,
    ),
  );
}

/** Counter for the ids of each drawing's gradients, so two drawings on a page never share one. */
let drawings = 0;

/**
 * The lanes of `reply` (an `events` read) as an SVG `width` CSS pixels wide, on the axis `xOf(t)`, event `focus`
 * marked; `onEvent(event)` opens one. Kinds with no event in the range are left out; a reply cut at its bound says so.
 */
export function lanes(reply, { width, xOf, focus = null, onEvent = null }) {
  const present = LANES.filter((lane) => reply.events.some((event) => event.kind === lane.kind));

  if (present.length === 0) {
    return el('p', { class: 'muted small', text: 'No event has samples in this stream in this range.' });
  }

  const height = present.reduce((sum, lane) => sum + lane.height, 0) + (present.length - 1) * 4;
  const fill = `lane-fill-${(drawings += 1)}`;
  const figure = svg('svg', { class: 'lanes', width, height, viewBox: `0 0 ${width} ${height}`, role: 'group', 'aria-label': `Events from ${reply.t0.toFixed(2)} s to ${reply.t1.toFixed(2)} s` }, svg('title', { text: 'Events in this range' }), gradients(fill));
  const text = colour('--text');
  const muted = colour('--text-muted');
  let top = 0;
  let counts = null;

  for (const lane of present) {
    const events = reply.events.filter((event) => event.kind === lane.kind);
    const group = svg('g', { class: 'lane', 'aria-label': lane.words });

    group.append(
      svg('rect', { x: GUTTER - 4, y: top, width: Math.max(0, width - GUTTER + 4), height: lane.height, rx: 6, fill: colour('--surface-sunk'), 'fill-opacity': 0.55 }),
      svg('text', { x: GUTTER - 10, y: top + lane.height / 2 + 4, 'text-anchor': 'end', fill: muted, 'font-size': 11, 'font-weight': 500, text: lane.words }),
    );

    const place = { top, height: lane.height, token: lane.token, xOf, width, text, fill, focus };

    if (lane.kind === 'fixation') {
      counts = scanpath(group, events, place);
    } else if (lane.kind === 'sentence' || lane.kind === 'trial') {
      ribbons(group, events, place);
    } else {
      tiles(group, events, place);
    }

    figure.append(group);
    top += lane.height + 4;
  }

  // One listener for every event: a click, or Enter or Space on the focused one, opens it.
  const byId = new Map(reply.events.map((event) => [String(event.event), event]));
  const open = (target) => {
    const event = byId.get(target.closest?.('.lane-event')?.dataset.event);

    if (event && onEvent) {
      onEvent(event);
    }
  };

  figure.addEventListener('click', (event) => open(event.target));
  figure.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      open(event.target);
    }
  });

  return el(
    'div',
    { class: 'stack tight lanes-wrap' },
    figure,
    counts ? key(counts) : null,
    reply.truncated ? el('p', { class: 'muted small', text: `The first ${reply.events.length} of ${reply.total} events; zoom in to see the rest.` }) : null,
  );
}
