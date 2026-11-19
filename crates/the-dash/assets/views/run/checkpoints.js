// The Run page's Checkpoints tab: the states the run published, which are best and last, the lineage drawing, the
// result of `verify`, and the export commands (the run's records and its weights), each with its format's limits.

import { provenanceChip } from '../../parts/chips.js';
import { count, el, icon, short } from '../../parts/dom.js';
import { lineage, lineageRows } from '../../parts/lineage.js';
import { LOST_WORDS } from '../../parts/plotted.js';
import { dataTable, tableSwitch } from '../../parts/table.js';
import { copyable } from '../common.js';
import { FILL } from '../runs.js';
import { panel } from './data.js';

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
  ['onnx', 'onnx', 'Inference only, for the encoder (not the Python-equivalent arm); the fit and the training montage are baked in; no training graph'],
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

/** One export: its command to copy, a download link when the server serves it, and its limits beside them. */
function exportRow(command, limits, href) {
  return el(
    'div',
    { class: 'stack', style: { ...FILL, gap: '2px' } },
    copyable(command),
    el('span', { class: 'row' }, href ? el('a', { href: href.address, text: href.text }) : null, el('span', { class: 'muted', text: limits })),
  );
}

/** The Checkpoints tab: the states, which are best and last, the lineage drawing, `verify`, the export commands. */
export async function checkpoints(data, context) {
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

  const table = dataTable({
    caption: 'The states this run published',
    columns: [
      { key: 'unit', label: 'unit', digits: 0 },
      { key: 'why', label: 'why', numeric: false },
      { key: 'part', label: 'part', numeric: false },
      { key: 'bytes', label: 'size', unit: 'bytes', digits: 0 },
      { key: 'held', label: 'named by segment', numeric: false },
      { key: 'kept', label: 'kept as', numeric: false },
      { key: 'state', label: 'digest', numeric: false, format: (value) => provenanceChip(value) },
    ],
    rows: states.map((state) => {
      const segment = namedBy.get(state.state);
      const kept = [pins.best === state.state ? 'best' : null, pins.last === state.state ? 'last' : null, state.lost ? LOST_WORDS : null].filter(Boolean).join(', ');

      return { unit: state.unit, why: state.why, part: state.part, bytes: state.bytes, held: segment ? `${segment.ordinal} (held: ${segment.held})` : 'not named by a segment', kept: kept || '', state: state.state };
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
  const verified = verifyReply.error
    ? el('p', { class: 'refusal', text: `verify did not run: ${verifyReply.error}` })
    : el(
        'div',
        { class: 'stack', style: { ...FILL, gap: '4px' } },
        el('p', null, verifyReply.clean ? icon('check') : icon('cross'), verifyReply.clean ? ' The lineage verifies: every link, score and selection checks out.' : ' The lineage does not verify.'),
        el('p', { class: 'muted', text: `${count(verifyReply.links)} links, attempt${verifyReply.attempts?.length === 1 ? '' : 's'} ${(verifyReply.attempts ?? []).join(', ') || 'none'}, ${count(verifyReply.scores)} scores checked` }),
        context.api.sourcedItems(verifyReply.breaks, 'break').kept.map((entry) => el('p', { class: 'refusal', text: entry.text })),
        context.api.sourcedItems(verifyReply.losers, 'losing copy').kept.map((entry) => el('p', { class: 'muted', text: entry.text })),
      );
  const id = data.row.id;

  return {
    element: el(
      'div',
      { class: 'grid' },
      panel('States', [table, el('p', { class: 'muted', text: `best: ${pins.best ? short(pins.best) : 'none pinned'} · last: ${pins.last ? short(pins.last) : 'none pinned'}` })], true),
      el('section', { class: 'panel', style: { 'grid-column': '1 / -1' }, 'aria-label': 'Lineage' }, el('header', null, el('h2', { text: 'Lineage' }), switcher.button), switcher.view),
      panel('Verify', verified),
      panel('Export', [
        el('h3', { text: 'The run: its scalars, scores and events' }),
        RUN_EXPORTS.map(([format, limits]) =>
          exportRow(`the runs export ${id} --format ${format} --out ${id}.${format}`, limits, { address: `/api/runs/${key}/export?format=${format}`, text: `download ${format}` }),
        ),
        el('h3', { text: 'Its weights' }),
        WEIGHT_EXPORTS.map(([format, extension, limits]) => exportRow(`the weights export ${id} --format ${format} --out ${id}.${extension}`, limits, null)),
      ]),
    ),
    panels: [],
  };
}
