// Devices: one card per device, with its reading now, the run that holds it, ten minutes of its history, and the size,
// age and digest of its tuning state; then the backends this binary was built with, this machine's own readings, and
// the claims workers hold on the tier. An idle device says why. The page reads `/api/devices` once when it opens, and the
// holding run's system samples for the history; nothing here polls. Every reading is drawn through its source: the
// probe's and the tier's are live, stamped with when they were read, and one sent without a source is not drawn.

import { Column } from '../columns.js';
import { badge, provenanceChip, sourceKey, stateChip } from '../parts/chips.js';
import { count, duration, el, fixed, isNumber, short } from '../parts/dom.js';
import { sparkline } from '../parts/strip.js';
import { dataTable, tableSwitch } from '../parts/table.js';
import { bytesWords, checked, liveChip, unsourced } from './common.js';
import { fact, panel } from './run/data.js';
import { LIVE, when } from './runs.js';

/** The seconds of history each card draws. */
const HISTORY_S = 600;

/** The pixel width the history is asked to be reduced to. */
const PX = 300;

/** The readings of a device, as the run's system series name them after the device's id: suffix, label, unit. */
const HISTORY = [
  ['util', 'use', 'of the device'],
  ['mem/used', 'memory used', 'bytes'],
  ['power_w', 'power', 'W'],
  ['temp_c', 'temperature', '°C'],
];

/** A card's headline reading: the value large, what it is under it. */
function stat(value, label) {
  return el('div', { class: 'stat' }, el('span', { class: 'stat-value', text: value }), el('span', { class: 'stat-label', text: label }));
}

/** A fraction of one as a percentage with its unit, or "unknown". */
function percent(fraction) {
  return isNumber(fraction) ? `${(fraction * 100).toFixed(0)} %` : 'unknown';
}

/** The device ids the page shows: those the host lists, those this machine sampled and those a run holds. */
function deviceIds(reply) {
  const listed = (Array.isArray(reply.host) ? reply.host : []).map((entry) => (typeof entry === 'string' ? entry : entry?.id)).filter(Boolean);
  const sampled = (reply.sample?.dev ?? []).map((entry) => entry.id);
  const held = (reply.holders ?? []).map((entry) => entry.device);

  return [...new Set([...listed, ...sampled, ...held])];
}

/** The host's own entry for a device, when it listed one as an object. */
function listedEntry(reply, id) {
  return (Array.isArray(reply.host) ? reply.host : []).find((entry) => entry?.id === id) ?? null;
}

/** Why a device with no running holder is idle, in words. */
function idleWords(holders, pending) {
  const held = holders.filter((holder) => LIVE.has(holder.state));

  if (held.length > 0 && held.every((holder) => holder.state === 'paused')) {
    return `idle: ${held.length === 1 ? 'its run is' : 'its runs are'} paused`;
  }

  return pending > 0 ? `idle: ${count(pending)} pending ${pending === 1 ? 'run has' : 'runs have'} not started` : 'idle: no pending runs';
}

/** The tuning state of a device as the host reports it (`tuning`: `bytes`, `written_unix_ms` and `digest`). */
function tuningLine(entry) {
  const tuning = entry?.tuning;

  if (!tuning || typeof tuning !== 'object') {
    return el('div', { class: 'facts' }, el('h3', { text: 'tuning state' }), fact('state', el('span', { class: 'muted', text: 'not reported by the host' })));
  }

  return el(
    'div',
    { class: 'facts' },
    el('h3', { text: 'tuning state' }),
    fact('size', bytesWords(tuning.bytes)),
    fact('written', isNumber(tuning.written_unix_ms) ? when(tuning.written_unix_ms) : 'not reported'),
    fact('digest', tuning.digest ? provenanceChip(tuning.digest) : 'no digest'),
  );
}

/** The readings of this device from this machine's own sample (as {@link checked} gives it), as words; `null` when
 * the sample has none for it. */
function nowLines(sample) {
  if (sample === null) {
    return null;
  }

  if (sample === false) {
    return unsourced("This device's reading");
  }

  const memory = sample.mem ?? [];

  return el(
    'div',
    { class: 'stack tight' },
    stat(isNumber(memory[0]) ? bytesWords(memory[0]) : 'unknown', isNumber(memory[1]) ? `memory in use, of ${bytesWords(memory[1])}` : 'memory in use'),
    el(
      'div',
      { class: 'facts' },
      el('h3', { text: 'now' }),
      fact('use', percent(sample.util)),
      fact('held by this process', bytesWords(sample.proc_mem)),
      fact('power', isNumber(sample.power_w) ? `${fixed(sample.power_w, 1)} W` : 'unknown'),
      fact('temperature', isNumber(sample.temp_c) ? `${fixed(sample.temp_c, 1)} °C` : 'unknown'),
      fact('source', liveChip(sample.source)),
    ),
  );
}

/** One reading's last ten minutes as a sparkline with its table switch, from a series reply's points. */
function historyChart(id, [suffix, label, unit], points, context) {
  const kept = context.api.sourcedItems(points, 'system sample').kept.filter((point) => isNumber(point.x));

  if (kept.length === 0) {
    return null;
  }

  const newest = Math.max(...kept.map((point) => point.x));
  const recent = kept.filter((point) => point.x >= newest - HISTORY_S);
  const column = new Column();

  for (const point of recent) {
    column.push(point.x - newest, point.value, point.source);
  }

  const name = `${id} ${label}, the last ${duration(Math.min(HISTORY_S, newest - recent[0].x))}`;
  const switcher = tableSwitch(
    el('div', null, sparkline(column, { name, token: '--role-model' })),
    () =>
      dataTable({
        caption: name,
        columns: [
          { key: 'age', label: 'seconds before the newest', digits: 1 },
          { key: 'value', label: label, unit, digits: suffix === 'mem/used' ? 0 : 2 },
          { key: 'source', label: 'source', numeric: false, format: (value) => provenanceChip(sourceKey(value)) },
        ],
        rows: recent.map((point) => ({ age: newest - point.x, value: point.value, source: point.source })),
      }),
    name,
  );

  return el('div', null, el('div', { class: 'row' }, el('span', { class: 'muted', text: label }), switcher.button), switcher.view);
}

/** The history of one device: the readings of the run that holds it, read once. */
async function history(id, holders, context) {
  const holder = holders.find((entry) => entry.state === 'running') ?? holders[0];

  if (!holder) {
    return el('p', { class: 'muted', text: 'No run holds this device, so there are no samples of it to draw.' });
  }

  try {
    const reply = await context.api.get(`runs/${encodeURIComponent(holder.run)}/system?px=${PX}`);
    const charts = HISTORY.map((reading) => historyChart(id, reading, reply.series?.[`${id}/${reading[0]}`], context)).filter(Boolean);

    return charts.length > 0
      ? el('div', { class: 'facts' }, el('h3', { text: `the last ${duration(HISTORY_S)}` }), el('p', { class: 'muted small', text: 'Samples the holding run recorded.' }), charts)
      : el('p', { class: 'muted small', text: 'The holding run has recorded no samples of this device.' });
  } catch (error) {
    return el('p', { class: 'muted', text: `No samples to draw: ${String(error?.message ?? error)}` });
  }
}

/** One device's card. */
async function card(id, reply, pending, context) {
  const holders = context.api.sourcedItems(reply.holders, 'device holder').kept.filter((holder) => holder.device === id);
  const sample = checked((reply.sample?.dev ?? []).find((entry) => entry.id === id), `the reading of ${id}`, context);
  const entry = listedEntry(reply, id);
  const running = holders.filter((holder) => LIVE.has(holder.state));
  const holding = running.filter((holder) => holder.state !== 'paused');

  const who =
    running.length > 0
      ? el(
          'ul',
          { class: 'stack close' },
          running.map((holder) => el('li', { class: 'row' }, stateChip(holder.state), el('a', { href: `#/run/${encodeURIComponent(holder.run)}`, text: holder.name }), holder.scratch ? badge('scratch') : null, provenanceChip(sourceKey(holder.source)))),
        )
      : null;
  const holder = holding[0];

  return el(
    'section',
    { class: 'panel', 'aria-label': id },
    el('header', null, el('h2', { class: 'mono', text: id }), entry?.backend ? el('span', { class: 'chip plain', title: 'backend', text: entry.backend }) : null),
    holder
      ? el('p', { class: 'answer' }, 'Runs ', el('a', { href: `#/run/${encodeURIComponent(holder.run)}`, text: holder.name }))
      : el('p', { class: 'answer muted', text: idleWords(holders, pending).replace(/^idle/, 'Idle') }),
    nowLines(sample) ?? el('p', { class: 'muted small', text: 'This machine has no reading for this device (it may be on another host).' }),
    who ? el('div', { class: 'facts' }, el('h3', { text: holding.length > 0 ? 'held by' : 'held by no running run' }), who) : null,
    tuningLine(entry),
    await history(id, holders, context),
  );
}

/** The backends this binary was built with, as chips. */
function backends(built) {
  const list = Array.isArray(built) ? built : [];

  return panel(
    'Backends built in',
    list.length > 0 ? el('div', { class: 'row' }, list.map((entry) => el('span', { class: 'chip', text: typeof entry === 'string' ? entry : (entry?.name ?? JSON.stringify(entry)) }))) : el('p', { class: 'muted', text: 'The host did not list the backends this binary was built with.' }),
  );
}

/** This machine's own readings, from the sample (as {@link checked} gives it). */
function machine(sample) {
  const ram = sample?.ram;
  let body;

  if (sample === null) {
    body = el('p', { class: 'muted', text: 'No reading of this machine.' });
  } else if (sample === false) {
    body = unsourced("This machine's reading");
  } else {
    body = el(
      'div',
      { class: 'stack tight' },
      stat(Array.isArray(ram) ? bytesWords(ram[0]) : 'unknown', Array.isArray(ram) ? `memory in use, of ${bytesWords(ram[1])}` : 'memory in use'),
      el(
        'div',
        { class: 'facts' },
        fact('processor use', percent(sample.cpu)),
        fact('memory pressure', isNumber(sample.pressure) ? ['normal', 'warning', 'critical'][sample.pressure] ?? String(sample.pressure) : 'unknown'),
        fact('read', isNumber(sample.t) ? when(sample.t * 1000) : 'unknown'),
        fact('source', liveChip(sample.source)),
      ),
    );
  }

  return panel('This machine', body);
}

/** Workers and tier claims: who holds which run's claim, and until when; a claim sent without a source is left out. */
function claims(reply, context) {
  const listed = reply.claims_listed_unix_ms;
  const { kept: rows, rejected } = context.api.sourcedItems(reply.claims, 'claim');
  const words = isNumber(listed) ? `Listed ${when(listed)}; the list is refreshed every 30 s at most.` : 'The tier has not been listed: there is no tier here, or no claim yet.';
  const table = rows.length
    ? dataTable({
        caption: 'Claims held on the tier',
        columns: [
          { key: 'name', label: 'claim', numeric: false },
          { key: 'run', label: 'run', numeric: false, format: (value) => (value ? el('a', { href: `#/run/${encodeURIComponent(value)}`, text: short(value) }) : 'none') },
          { key: 'owner', label: 'worker', numeric: false },
          { key: 'host', label: 'host', numeric: false },
          { key: 'pid', label: 'process', digits: 0 },
          { key: 'live', label: 'live', numeric: false, format: (value) => (value ? 'yes' : badge('stale', 'expired')) },
          { key: 'expires_unix_ms', label: 'expires', numeric: false, format: (value) => when(value) },
          { key: 'note', label: 'note', numeric: false },
          { key: 'source', label: 'source', numeric: false, format: (value) => liveChip(value) },
        ],
        rows,
      })
    : el('p', { class: 'muted', text: 'No claims.' });

  return panel('Workers and claims', el('div', { class: 'stack' }, el('p', { class: 'muted', text: words }), table, rejected > 0 ? unsourced(`${count(rejected)} ${rejected === 1 ? 'claim' : 'claims'}`) : null));
}

/** Mounts the Devices page. */
export async function mount(root, context) {
  let reply;

  try {
    reply = await context.api.get('devices');
  } catch (error) {
    // A snapshot holds no readings of a machine: it is a file, not a host.
    if (error?.status !== 404) {
      throw error;
    }

    root.replaceChildren(el('div', { class: 'empty' }, el('h2', { text: 'No devices here' }), el('p', { text: 'Devices are read from the machine the dashboard runs on; this page holds no reading of one.' })));

    return { unmount() {} };
  }

  const pending = [...context.stream.runs.values()].filter((row) => row.state === 'pending').length;
  const ids = deviceIds(reply);
  const cards = await Promise.all(ids.map((id) => card(id, reply, pending, context)));

  root.replaceChildren(
    el(
      'div',
      { class: 'page' },
      el('p', { class: 'lede', text: 'Readings are of this machine, taken when the page opened. A run on another host appears under Workers and claims.' }),
      cards.length > 0 ? el('div', { class: 'grid' }, cards) : el('div', { class: 'empty', text: 'The host lists no device and none is held by a run.' }),
      el('div', { class: 'grid' }, backends(reply.built), machine(checked(reply.sample, "this machine's reading", context))),
      claims(reply, context),
    ),
  );

  return { unmount() {} };
}
