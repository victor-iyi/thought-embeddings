// The Run page's Checkpoints tab: the states at a glance as tiles, the states the run published with best and last
// marked, the lineage drawing, the result of `verify` as a checklist, and the exports (the run's records and its
// weights) as cards, each with its command, its download where the server serves one, and its format's limits.

import { provenanceChip } from '../../parts/chips.js';
import { count, el, icon, short } from '../../parts/dom.js';
import { adopt } from '../../parts/gl/overlay.js';
import { lineage, lineageRows } from '../../parts/lineage.js';
import { LOST_WORDS } from '../../parts/plotted.js';
import { dataTable, tableSwitch } from '../../parts/table.js';
import { bytesWords, copyable } from '../common.js';
import { checklist, tiles } from './glance.js';
import { note, tabPanel } from './kit.js';

/** The kinds of journal line that change the lineage or `verify`'s answer, and only those ask for them again. */
export const CHECKPOINTS_READS = new Set(['state', 'sealed', 'resume', 'end']);

/** The kinds of journal line that change the list of states: a new state, or a resume that marks some done again. */
export const STATES_CHANGE = new Set(['state', 'resume']);

/** The run's records as `the runs export` writes them: each format and its limits. */
const RUN_EXPORTS = [
  ['csv', 'Scalars, counters and episode values, one row each; a score as one row per metric with its chance, interval, floors and gallery key'],
  ['tfevents', 'Training scalars and episode values only, as TensorBoard reads them; no score'],
  ['json', 'The card, every event as written (scorecards verbatim), the chain'],
];

/** The run's weights as `the weights export` writes them: each format, its file's extension and its limits. */
const WEIGHT_EXPORTS = [
  ['bpk', 'bpk', 'Native: tensors with their parameter ids, the optimiser record and metadata; the only format a run resumes from'],
  ['safetensors', 'safetensors', 'Tensors and a metadata map, with Burn or PyTorch names; no graph and no parameter ids (they follow from the paths); with --state, the optimiser moments and the cursor'],
  ['torch', 'pt', 'A state dict only, never a pickled module or optimiser; little-endian; a file above 4 GiB is refused'],
  ['onnx', 'onnx', 'Inference only, for the encoder; the fit and the training montage are baked in; no training graph'],
];

/** The lineage graph of a lineage reply: the bill, the segments in order, forks and losing copies, the record and report. */
function graphOf(reply) {
  const nodes = [];
  const edges = [];
  const pins = pinsByRole(reply.pins);
  const segments = [...(reply.segments ?? [])].sort((a, b) => a.ordinal - b.ordinal);
  const unpushed = new Set(reply.unpushed ?? []);

  if (pins.inputs) {
    nodes.push({ id: 'inputs', kind: 'inputs', label: 'bill of inputs', key: pins.inputs });
  }

  segments.forEach((segment, index) => {
    nodes.push({ id: segment.key, kind: 'segment', label: `segment ${segment.ordinal}, ${segment.held}`, key: segment.key, flag: unpushed.has(segment.key) ? 'unpushed' : undefined });
    edges.push({ from: index === 0 ? 'inputs' : segments[index - 1].key, to: segment.key });

    const state = segment.segment?.state;

    if (state) {
      nodes.push({ id: `state-${state.key}-${segment.key}`, kind: 'state', label: `state at unit ${state.unit}`, key: state.key });
      edges.push({ from: segment.key, to: `state-${state.key}-${segment.key}` });
    }
  });

  for (const [list, flag] of [
    [reply.forks ?? [], 'fork'],
    [reply.losers ?? [], 'loser'],
  ]) {
    for (const item of list) {
      const before = segments.find((segment) => segment.ordinal === item.ordinal - 1);
      nodes.push({ id: `${flag}-${item.key}`, kind: 'segment', label: `${flag === 'fork' ? 'fork' : 'losing copy'} at ${item.ordinal}`, key: item.key, flag });
      edges.push({ from: before?.key ?? 'inputs', to: `${flag}-${item.key}`, kind: flag === 'loser' ? 'loser' : 'made' });
    }
  }

  if (reply.record) {
    nodes.push({ id: 'record', kind: 'run', label: 'record', key: reply.record });
    edges.push({ from: segments.at(-1)?.key ?? 'inputs', to: 'record' });
  }

  if (pins.report) {
    nodes.push({ id: 'report', kind: 'report', label: 'held-out report', key: pins.report });
    edges.push({ from: reply.record ? 'record' : (segments.at(-1)?.key ?? 'inputs'), to: 'report' });
  }

  return { nodes: nodes.filter((node, index) => nodes.findIndex((other) => other.id === node.id) === index), edges: edges.filter((edge) => nodes.some((node) => node.id === edge.from)) };
}

/** The run's pins by role: the bill, the report, best, last. */
function pinsByRole(pins) {
  const found = {};

  for (const pin of pins ?? []) {
    const role = ['inputs', 'report', 'best', 'last', 'head'].find((suffix) => pin.name.endsWith(`.${suffix}`));

    if (role) {
      found[role] = pin.key;
    }
  }

  return found;
}

/**
 * The states the run published: those the page holds, or, once a line changed them, the run's reply read again
 * beside the lineage and `verify`, so the table, the pins and the drawing describe the same states.
 */
async function statesOf(data, context) {
  const held = data.states;

  if (held.rows) {
    return held.rows;
  }

  const reply = await context.api.get(`runs/${encodeURIComponent(data.row.key)}`);

  // A line that arrived while this was out leaves the list marked as changed, for the redraw it asked for.
  if (data.states === held) {
    data.states = { rows: reply.states };
  }

  return reply.states;
}

/** One export as a card: its format and file, its download when the server serves it, its limits, its command. */
function exportCard(format, extension, limits, command, href) {
  return el(
    'div',
    { class: 'ck-export' },
    el('div', { class: 'ck-export-head' }, el('b', { text: format }), el('span', { class: 'ck-ext', text: `.${extension}` }), href ? el('a', { class: 'ck-download', href, download: '' }, icon('download'), 'download') : null),
    el('p', { text: limits }),
    copyable(command),
  );
}

/** A state's marks: best, last, and whether a resume did its work again. */
function keptMarks(state, pins) {
  const marks = [
    pins.best === state.state ? ['flag', 'best', '--role-evaluation'] : null,
    pins.last === state.state ? ['pin', 'last', '--role-model'] : null,
    state.lost ? ['reset', LOST_WORDS, '--role-caution'] : null,
  ].filter(Boolean);

  return marks.length ? el('span', { class: 'tb-chips' }, marks.map(([glyph, words, tone]) => el('span', { class: 'tb-mark', style: { '--tone': `var(${tone})` } }, icon(glyph), words))) : el('span', { class: 'muted', text: '' });
}

/** What `verify` found, as a headline and a checklist; why it did not run, when it did not. */
function verifyPanel(reply, context) {
  if (reply.error) {
    return [el('div', { class: 'ck-verdict', dataset: { clean: 'unknown' } }, icon('question'), el('b', { text: 'Not verified' })), note('alert', `verify did not run: ${reply.error}`)];
  }

  const breaks = context.api.sourcedItems(reply.breaks, 'break').kept;
  const losers = context.api.sourcedItems(reply.losers, 'losing copy').kept;
  const attempts = reply.attempts ?? [];

  return [
    el('div', { class: 'ck-verdict', dataset: { clean: String(Boolean(reply.clean)) } }, icon(reply.clean ? 'done' : 'alert'), el('b', { text: reply.clean ? 'The lineage verifies' : 'The lineage does not verify' })),
    checklist([
      [breaks.length ? 'no' : 'yes', `${count(reply.links)} links`, breaks.length ? `${count(breaks.length)} broken` : 'every link checks out'],
      ['yes', `${count(reply.scores)} score${reply.scores === 1 ? '' : 's'} checked`, 'each score and selection against its state'],
      ['info', `attempt${attempts.length === 1 ? '' : 's'} ${attempts.join(', ') || 'none'}`, attempts.length > 1 ? 'resumed: the later attempts did some work again' : 'one attempt'],
      ...breaks.map((entry) => ['no', 'break', entry.text]),
      ...losers.map((entry) => ['info', 'losing copy', entry.text]),
    ]),
  ];
}

/** The Checkpoints tab: the states at a glance, the states, the lineage drawing, `verify`, and the exports. */
export async function checkpoints(data, context) {
  adopt('run-checkpoints', CSS);

  const key = encodeURIComponent(data.row.key);
  const [graphReply, verifyReply, stateRows] = await Promise.all([
    context.api.get(`runs/${key}/lineage`),
    context.api.get(`runs/${key}/verify`).catch((error) => ({ error: String(error?.message ?? error) })),
    statesOf(data, context),
  ]);
  const pinList = context.api.sourcedItems(graphReply.pins, 'pin').kept;
  const pins = pinsByRole(pinList);
  const segments = context.api.sourcedItems(graphReply.segments, 'segment').kept;
  const states = context.api.sourcedItems(stateRows, 'state').kept;
  const namedBy = new Map(segments.filter((segment) => segment.segment?.state).map((segment) => [segment.segment.state.key, segment]));
  const unitOf = (digest) => states.find((state) => state.state === digest)?.unit;

  const glance = tiles([
    ['layers', 'states kept', count(states.length), states.length ? `newest at unit ${count(Math.max(...states.map((state) => state.unit)))}` : 'none yet'],
    ['database', 'their size', bytesWords(states.reduce((sum, state) => sum + (state.bytes ?? 0), 0)), `${count(segments.length)} segment${segments.length === 1 ? '' : 's'}`],
    ['flag', 'best', pins.best ? short(pins.best) : 'none pinned', pins.best && unitOf(pins.best) !== undefined ? `at unit ${count(unitOf(pins.best))}` : null],
    ['pin', 'last', pins.last ? short(pins.last) : 'none pinned', pins.last && unitOf(pins.last) !== undefined ? `at unit ${count(unitOf(pins.last))}` : null],
    ['shield', 'verify', verifyReply.error ? 'did not run' : verifyReply.clean ? 'clean' : 'breaks', verifyReply.error ? null : `${count(verifyReply.links)} links`],
  ]);

  const table = dataTable({
    caption: 'The states this run published',
    columns: [
      { key: 'unit', label: 'unit', digits: 0 },
      { key: 'why', label: 'why', numeric: false },
      { key: 'part', label: 'part', numeric: false },
      { key: 'bytes', label: 'size', numeric: false, format: (value) => bytesWords(value) },
      { key: 'held', label: 'named by segment', numeric: false },
      { key: 'kept', label: 'kept as', numeric: false, format: (value) => keptMarks(value, pins) },
      { key: 'state', label: 'digest', numeric: false, format: (value) => provenanceChip(value) },
    ],
    rows: states.map((state) => {
      const segment = namedBy.get(state.state);

      return { unit: state.unit, why: state.why, part: state.part, bytes: state.bytes, held: segment ? `${segment.ordinal} (held: ${segment.held})` : 'not named by a segment', kept: state, state: state.state };
    }),
  });
  const graph = graphOf({
    ...graphReply,
    segments,
    pins: pinList,
    forks: context.api.sourcedItems(graphReply.forks, 'fork').kept,
    losers: context.api.sourcedItems(graphReply.losers, 'losing copy').kept,
  });
  const drawing = lineage(graph, { name: `lineage of ${data.row.name}` });
  const switcher = tableSwitch(
    drawing,
    () =>
      dataTable({
        caption: 'lineage, edge by edge',
        columns: [
          { key: 'from', label: 'from', numeric: false },
          { key: 'to', label: 'to', numeric: false },
          { key: 'kind', label: 'edge', numeric: false },
        ],
        rows: lineageRows(graph),
      }),
    'lineage',
  );
  const id = data.row.id;

  return {
    element: el(
      'div',
      { class: 'tb-grid' },
      el('div', { class: 'ck-glance' }, glance),
      tabPanel({ glyph: 'layers', tone: '--role-evaluation', title: 'States', aside: `${count(states.length)} published` }, states.length ? table : note('hourglass', 'No state published yet: the run keeps one at each cadence and at its end.')),
      el(
        'section',
        { class: 'panel tb-panel', 'aria-label': 'Lineage' },
        el('header', { class: 'ck-head' }, el('h2', { class: 'ic-title' }, el('span', { class: 'ic-badge', style: { '--tone': 'var(--role-model)' }, 'aria-hidden': 'true' }, icon('link')), el('span', { text: 'Lineage' }), el('span', { class: 'ic-aside', text: 'inputs -> segments -> states -> record' })), switcher.button),
        switcher.view,
      ),
      tabPanel({ glyph: 'shield', tone: verifyReply.clean ? '--role-evaluation' : '--role-caution', title: 'Verify', className: 'is-third' }, verifyPanel(verifyReply, context)),
      tabPanel(
        { glyph: 'download', tone: '--role-model', title: 'Export', aside: 'commands to copy, downloads where served', className: 'is-two-thirds' },
        el('h3', { class: 'tb-sub' }, icon('list'), 'The run: its scalars, scores and events'),
        el('div', { class: 'ck-exports' }, RUN_EXPORTS.map(([format, limits]) => exportCard(format, format, limits, `the runs export ${id} --format ${format} --out ${id}.${format}`, `/api/runs/${key}/export?format=${format}`))),
        el('h3', { class: 'tb-sub' }, icon('box'), 'Its weights'),
        el('div', { class: 'ck-exports' }, WEIGHT_EXPORTS.map(([format, extension, limits]) => exportCard(format, extension, limits, `the weights export ${id} --format ${format} --out ${id}.${extension}`, null))),
      ),
    ),
    panels: [],
  };
}

const CSS = `
.ck-glance .ov-tiles { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); }
.ck-glance .ov-tile { background: var(--surface); border: 1px solid var(--rule); box-shadow: var(--shadow-card); }
.ck-head { display: flex; align-items: center; justify-content: space-between; gap: var(--space-2); }
.ck-head .ic-title { flex: 1; min-width: 0; }
.ck-verdict { display: flex; align-items: center; gap: 8px; padding: var(--space-2) var(--space-3); border-radius: var(--radius-small);
  color: var(--tone); background: color-mix(in srgb, var(--tone) 12%, transparent); --tone: var(--text-muted); }
.ck-verdict[data-clean='true'] { --tone: var(--role-evaluation); }
.ck-verdict[data-clean='false'] { --tone: var(--role-caution); }
.ck-verdict b { color: var(--text); }
.ck-verdict .icon { width: 16px; height: 16px; }
.ck-exports { display: grid; gap: var(--space-2); grid-template-columns: repeat(auto-fill, minmax(min(100%, 260px), 1fr)); }
.ck-export { display: grid; gap: 6px; align-content: start; min-width: 0; padding: var(--space-3); border: 1px solid var(--rule); border-radius: var(--radius-small); background: var(--surface-sunk); }
.ck-export-head { display: flex; align-items: center; gap: 8px; }
.ck-export-head b { font-size: var(--text-md); }
.ck-ext { color: var(--text-muted); font-family: var(--mono); font-size: var(--text-xs); }
.ck-download { display: inline-flex; align-items: center; gap: 4px; margin-left: auto; font-size: var(--text-xs); }
.ck-download .icon { width: 12px; height: 12px; }
.ck-export p { margin: 0; color: var(--text-muted); font-size: var(--text-xs); line-height: 1.45; }
.ck-export .command { align-items: flex-start; }
.ck-export .command code { flex: 1; }
`;
