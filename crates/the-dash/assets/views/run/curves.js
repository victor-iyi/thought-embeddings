// The Run page's Curves tab: every series of the run grouped by its prefix, each group a titled panel in which a lone
// chart fills its row, one shared cursor, chips that jump to a group, and an x axis of units (which the stream grows),
// epochs or wall time.

import { RunColumns } from '../../columns.js';
import { curvePanel } from '../../parts/curve.js';
import { count, el, icon } from '../../parts/dom.js';
import { emptyState } from '../../parts/forms.js';
import { PX } from '../common.js';
import { FILL } from '../runs.js';
import { barLabel, chartGrid, note, tabPanel, toolbar } from './kit.js';

/** Each group's icon and colour. */
const GROUPS = {
  'Loss terms': ['trend', '--role-model'],
  Optimisation: ['sliders', '--role-caution'],
  Throughput: ['gauge', '--role-evaluation'],
  Counters: ['tag', '--role-chance'],
  Other: ['activity', '--text-muted'],
};

/** The group a series name belongs to on the Curves tab. */
function groupOf(name) {
  if (name.startsWith('loss')) {
    return 'Loss terms';
  }

  if (/^(lr|grad|logit|optim)/.test(name)) {
    return 'Optimisation';
  }

  if (/^(throughput|feed|rate|updates|time)/.test(name)) {
    return 'Throughput';
  }

  return /^(count|anchor|short)/.test(name) ? 'Counters' : 'Other';
}

/** A series reply with every point's source checked. */
async function seriesReply(data, context, names, axis = 'units') {
  const reply = await context.api.get(`runs/${encodeURIComponent(data.row.key)}/series?names=${names.map(encodeURIComponent).join(',')}&x=${axis}&px=${PX}`);

  for (const [name, points] of Object.entries(reply.series ?? {})) {
    reply.series[name] = context.api.sourcedItems(points, 'series point').kept;
  }

  return reply;
}

/** The Curves tab: every series grouped by prefix, one shared cursor, the x axis switched by the control row. */
export async function curves(data, context, view) {
  const axis = view.axis ?? 'units';
  const names = data.names ?? [];
  const panels = [];

  if (names.length === 0) {
    return { element: emptyState({ glyph: 'trend', title: 'No curves yet', body: 'This run has written no scalars yet: its curves appear here as it trains.' }), panels };
  }

  // The units axis is the one the stream grows; another axis is read once, into columns kept apart from the stream's.
  let run = context.columns.of(data.row.key);

  if (axis !== 'units' || names.some((name) => !run.filled.has(name))) {
    const reply = await seriesReply(data, context, names, axis);

    if (axis === 'units') {
      run.fill(reply);
    } else {
      // Wall time is drawn from the run's first point, so the axis reads in seconds rather than as a date.
      const first = Math.min(...Object.values(reply.series ?? {}).flatMap((points) => points.map((point) => point.x)));

      if (axis === 'time' && Number.isFinite(first)) {
        for (const points of Object.values(reply.series)) {
          points.forEach((point) => (point.x -= first));
        }
      }

      run = new RunColumns(data.row.key);
      run.fill(reply);
    }
  }

  const groups = new Map();

  for (const name of names) {
    groups.set(groupOf(name), [...(groups.get(groupOf(name)) ?? []), name]);
  }

  const unit = axis === 'units' ? `${data.row.unit || 'unit'}s` : axis === 'time' ? 's from the first point' : 'epochs';
  const sections = [...groups].map(([group, members]) => {
    const [glyph, tone] = GROUPS[group];

    return tabPanel(
      { glyph, tone, title: group, aside: `${count(members.length)} series`, className: 'cv-group' },
      chartGrid(
        members.map((name) => {
          const column = run.columns.get(name);

          if (!column || column.length === 0) {
            return note('question', `${name}: no point on the ${axis} axis`);
          }

          const curve = curvePanel({ name, title: name, x: { label: axis, unit }, series: [{ label: name, column }], sync: `run-${data.row.key}`, digits: 4 });
          panels.push(curve);
          const live = column.sources.filter((source) => source?.journal).length;

          return el('div', { class: 'tb-chart' }, curve.element, live ? el('span', { class: 'tb-live', text: `${count(live)} point${live === 1 ? '' : 's'} live, not yet in an artifact` }) : null);
        }),
      ),
    );
  });

  // With more than one group, a chip per group scrolls to it.
  const jumps =
    sections.length > 1
      ? el(
          'div',
          { class: 'tb-chips', role: 'group', 'aria-label': 'Go to a group' },
          [...groups].map(([group, members], index) =>
            el('button', { type: 'button', class: 'tb-jump', onclick: () => sections[index].scrollIntoView({ behavior: 'smooth', block: 'start' }) }, icon(GROUPS[group][0]), group, el('b', { text: count(members.length) })),
          ),
        )
      : null;
  const bar = toolbar(
    barLabel('clock', 'x axis'),
    el(
      'div',
      { class: 'segmented', role: 'group', 'aria-label': 'x axis' },
      ['units', 'epochs', 'time'].map((choice) => el('button', { type: 'button', 'aria-pressed': String(choice === axis), text: choice, onclick: () => view.redraw({ axis: choice }) })),
    ),
    el('span', { class: 'tb-push' }, jumps),
  );

  return {
    element: el('div', { class: 'stack', style: FILL }, bar, axis === 'units' ? null : note('info', 'Live points join the units axis only: switch back to see them arrive.'), sections),
    panels,
  };
}
