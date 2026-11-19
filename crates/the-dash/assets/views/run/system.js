// The Run page's System tab: device and host readings over wall time, and the ladder as the warm phase reported it.

import { Column } from '../../columns.js';
import { curvePanel } from '../../parts/curve.js';
import { el, isNumber } from '../../parts/dom.js';
import { PX } from '../common.js';
import { FILL } from '../runs.js';
import { facts, panel } from './data.js';

/** The kinds of journal line the System tab reads: the warm phase holds the ladder. */
export const SYSTEM_READS = new Set(['phase']);

/** The System tab: device and host readings over wall time, and the ladder from the warm phase. */
export async function system(data, context) {
  const reply = await context.api.get(`runs/${encodeURIComponent(data.row.key)}/system?px=${PX}`);
  const panels = [];
  const series = Object.entries(reply.series ?? {}).map(([name, points]) => [name, context.api.sourcedItems(points, 'system sample').kept]);
  const first = Math.min(...series.flatMap(([, points]) => points.map((point) => point.x)).filter(isNumber));
  const charts = series.map(([name, points]) => {
    const column = new Column();

    for (const point of points) {
      column.push(point.x - first, point.value, point.source);
    }

    const curve = curvePanel({ name, title: name, x: { label: 'time', unit: 's from the first sample' }, series: [{ label: name, column }], smoothing: 0, sync: `system-${data.row.key}`, digits: 3, height: 160 });
    panels.push(curve);

    return curve.element;
  });
  const warm = data.events.filter((entry) => entry.line.k === 'phase' && entry.line.phase === 'warm').at(-1)?.line;
  const ladder = warm ? facts('the ladder, as the warm phase reported it', Object.fromEntries(Object.entries(warm).filter(([key]) => !['k', 'seq', 't', 'u', 'phase'].includes(key)))) : el('p', { class: 'muted', text: 'No warm phase in the journal: no ladder to show.' });

  return {
    element: el(
      'div',
      { class: 'stack', style: FILL },
      el('p', { class: 'muted', text: 'Device readings are sampled over wall time; the Curves tab draws on units unless switched to time.' }),
      charts.length ? el('div', { class: 'grid' }, charts) : el('div', { class: 'empty', text: 'No system samples for this run.' }),
      panel('Ladder', ladder),
    ),
    panels,
  };
}
