// The Run page's Curves tab: every series of the run grouped by its prefix, one shared cursor, and an x axis of units
// (which the stream grows), epochs or wall time.

import { RunColumns } from '../../columns.js';
import { curvePanel } from '../../parts/curve.js';
import { count, el } from '../../parts/dom.js';
import { PX } from '../common.js';
import { FILL } from '../runs.js';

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
    return { element: el('div', { class: 'empty', text: 'This run has written no scalars yet.' }), panels };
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

  const controlRow = el(
    'div',
    { class: 'row' },
    el('span', { class: 'muted', text: 'x axis' }),
    el(
      'div',
      { class: 'segmented', role: 'group', 'aria-label': 'x axis' },
      ['units', 'epochs', 'time'].map((choice) =>
        el('button', { type: 'button', 'aria-pressed': String(choice === axis), text: choice, onclick: () => view.redraw({ axis: choice }) }),
      ),
    ),
    axis === 'units' ? null : el('span', { class: 'muted', text: 'live points join the units axis only; switch back to see them arrive.' }),
  );
  const groups = new Map();

  for (const name of names) {
    groups.set(groupOf(name), [...(groups.get(groupOf(name)) ?? []), name]);
  }

  const sections = [...groups].map(([group, members]) =>
    el(
      'section',
      { class: 'stack', 'aria-label': group },
      el('h2', { text: group }),
      el(
        'div',
        { class: 'grid' },
        members.map((name) => {
          const column = run.columns.get(name);

          if (!column || column.length === 0) {
            return el('p', { class: 'muted', text: `${name}: no point on the ${axis} axis` });
          }

          const curve = curvePanel({ name, title: name, x: { label: axis, unit: axis === 'units' ? `${data.row.unit || 'unit'}s` : axis === 'time' ? 's from the first point' : 'epochs' }, series: [{ label: name, column }], sync: `run-${data.row.key}`, digits: 4 });
          panels.push(curve);
          const live = column.sources.filter((source) => source?.journal).length;

          return el('div', null, curve.element, live ? el('p', { class: 'muted', text: `${count(live)} point${live === 1 ? '' : 's'} live, not yet in an artifact` }) : null);
        }),
      ),
    ),
  );

  return { element: el('div', { class: 'stack', style: FILL }, controlRow, sections), panels };
}
