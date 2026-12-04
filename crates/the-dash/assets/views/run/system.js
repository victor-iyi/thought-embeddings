// The Run page's System tab: device and host readings over wall time as one titled grid of charts, and the ladder the
// warm phase reported, each field a tile.

import { Column } from '../../columns.js';
import { curvePanel } from '../../parts/curve.js';
import { count, el, isNumber } from '../../parts/dom.js';
import { emptyState } from '../../parts/forms.js';
import { PX, written } from '../common.js';
import { FILL } from '../runs.js';
import { flatten } from './data.js';
import { tiles } from './glance.js';
import { chartGrid, note, tabPanel } from './kit.js';

/** The kinds of journal line the System tab reads: the warm phase holds the ladder. */
export const SYSTEM_READS = new Set(['phase']);

/** The fields of a journal line that say where and when it is, not what the warm phase found. */
const LINE_FIELDS = new Set(['k', 'seq', 't', 'u', 'phase']);

/** The icon of a system series by what its name reads. */
function glyphOf(name) {
  if (/temp|therm/.test(name)) {
    return 'thermometer';
  }

  if (/mem|rss|heap|vram/.test(name)) {
    return 'memory';
  }

  return /power|watt|energy/.test(name) ? 'bolt' : 'gauge';
}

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

    const curve = curvePanel({ name, title: name, x: { label: 'time', unit: 's from the first sample' }, series: [{ label: name, column }], smoothing: 0, sync: `system-${data.row.key}`, digits: 3, height: 180 });
    panels.push(curve);

    return curve.element;
  });
  const readings = charts.length
    ? tabPanel(
        { glyph: 'chip', tone: '--role-model', title: 'Device and host', aside: `${count(charts.length)} reading${charts.length === 1 ? '' : 's'} over wall time` },
        note('clock', 'Sampled over wall time; the Curves tab draws on units unless switched to time.'),
        chartGrid(charts),
      )
    : emptyState({ glyph: 'chip', title: 'No system samples', body: 'This run recorded no device or host readings: nothing sampled its temperature, memory or load.' });

  const warm = data.events.filter((entry) => entry.line.k === 'phase' && entry.line.phase === 'warm').at(-1)?.line;
  const found = warm ? flatten(Object.fromEntries(Object.entries(warm).filter(([key]) => !LINE_FIELDS.has(key)))) : [];
  const ladder = tabPanel(
    { glyph: 'layers', tone: '--role-caution', title: 'Ladder', aside: warm ? 'as the warm phase reported it' : null },
    found.length ? tiles(found.map(([path, value]) => [glyphOf(path), path, written(value)])) : note('hourglass', warm ? 'The warm phase reported no ladder.' : 'No warm phase in the journal: no ladder to show.'),
  );

  return { element: el('div', { class: 'stack', style: FILL }, readings, ladder), panels };
}
