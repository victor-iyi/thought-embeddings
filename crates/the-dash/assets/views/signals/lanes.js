// The event lanes under the traces: one lane per event kind (sentences, words, fixations, word onsets, trials), each
// event a box on the same time axis as the waveform, with its text where the box is wide enough and in its title
// always. An SVG, so every event reads as text to assistive technology and a hover names it.

import { colour, el, svg } from '../../parts/dom.js';
import { GUTTER } from '../../parts/wave.js';

/** The kinds in lane order, with their words and colour tokens. */
const KINDS = [
  ['sentence', 'sentences', '--role-content'],
  ['trial', 'trials', '--role-content'],
  ['word', 'words', '--series-3'],
  ['word_onset', 'word onsets', '--series-3'],
  ['fixation', 'fixations', '--series-5'],
];

/** One lane's height, CSS pixels. */
const LANE = 20;

/**
 * The lanes of `reply` (an `events` read) as an SVG `width` CSS pixels wide, on the axis `xOf(t)`. Kinds with no
 * event in the range are left out; a reply cut at its bound says so.
 */
export function lanes(reply, { width, xOf }) {
  const present = KINDS.filter(([kind]) => reply.events.some((event) => event.kind === kind));

  if (present.length === 0) {
    return el('p', { class: 'muted small', text: 'No event has samples in this stream in this range.' });
  }

  const height = present.length * LANE;
  const figure = svg('svg', { width, height, viewBox: `0 0 ${width} ${height}`, role: 'group', 'aria-label': `Events from ${reply.t0.toFixed(2)} s to ${reply.t1.toFixed(2)} s` }, svg('title', { text: 'Events in this range' }));
  const text = colour('--text');

  present.forEach(([kind, words, token], lane) => {
    const top = lane * LANE;
    const tint = colour(token);
    figure.append(svg('text', { x: 4, y: top + 14, fill: colour('--text-muted'), 'font-size': 11, text: words }));

    for (const event of reply.events.filter((e) => e.kind === kind)) {
      const a = Math.max(GUTTER, xOf(event.t));
      const b = Math.min(width, xOf(event.t + event.duration));
      const label = `${kind.replace('_', ' ')} at ${event.t.toFixed(3)} s for ${(event.duration * 1000).toFixed(0)} ms${event.text ? `: ${event.text}` : ''}`;

      if (b <= a) {
        continue;
      }

      figure.append(
        svg(
          'g',
          null,
          svg('title', { text: label }),
          svg('rect', { x: a, y: top + 2, width: Math.max(1, b - a), height: LANE - 4, rx: 2, fill: tint, 'fill-opacity': 0.25, stroke: tint, 'stroke-width': 0.8 }),
          event.text && b - a > 26 ? svg('text', { x: a + 3, y: top + 14, fill: text, 'font-size': 11, text: event.text.slice(0, Math.floor((b - a - 4) / 6.5)) }) : null,
        ),
      );
    }
  });

  return el('div', { class: 'stack tight' }, figure, reply.truncated ? el('p', { class: 'muted small', text: `The first ${reply.events.length} of ${reply.total} events; zoom in to see the rest.` }) : null);
}
