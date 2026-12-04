// The Run page's Log tab: the journal's phases, states, control requests, warnings and notes as a time line, oldest
// first, each line under its kind's icon with its unit and its time since the run opened; pills filter it by kind, and
// a switch shows it as a table.

import { provenanceChip, sourceKey } from '../../parts/chips.js';
import { count, duration, el, icon } from '../../parts/dom.js';
import { emptyState } from '../../parts/forms.js';
import { adopt } from '../../parts/gl/overlay.js';
import { LOST_WORDS } from '../../parts/plotted.js';
import { dataTable, tableSwitch } from '../../parts/table.js';
import { written } from '../common.js';
import { adoptStripStyles } from '../runs/strip.js';
import { FILL } from '../runs.js';

/** The kinds of journal line the Log shows. */
export const LOGGED = new Set(['open', 'phase', 'control', 'warn', 'note', 'resume', 'end', 'frozen', 'state', 'sealed']);

/** Each kind's icon, colour and name in the filter, in the order the filter lists them. */
const KINDS = {
  open: ['play', '--role-model', 'opened'],
  phase: ['flag', '--role-model', 'phases'],
  state: ['layers', '--role-evaluation', 'states'],
  sealed: ['lock', '--text-muted', 'sealed'],
  frozen: ['target', '--role-held-out', 'selection'],
  control: ['sliders', '--role-caution', 'control'],
  resume: ['reset', '--role-caution', 'resumes'],
  warn: ['warning', '--role-caution', 'warnings'],
  note: ['info', '--text-muted', 'notes'],
  end: ['done', '--role-evaluation', 'end'],
};

/** The kind the filter shows, kept while the tab redraws as lines arrive; `null` shows every kind. */
let shownKind = null;

/** What one line of the journal says, for the Log. */
function logWords(line) {
  switch (line.k) {
    case 'phase':
      return `phase ${line.phase}`;
    case 'control':
      return `${line.request} asked from ${line.from}; the run is ${line.state}`;
    case 'warn':
      return `warning ${line.code}: ${line.text}`;
    case 'note':
      return `note: ${line.text}`;
    case 'resume':
      return `attempt ${line.attempt} joined${line.restored ? ` from the state at unit ${line.restored.unit}` : ' from the beginning'}; ${line.lost_units} units to do again`;
    case 'end':
      return `ended ${line.state}${line.error ? `: ${line.error}` : ''}`;
    case 'frozen':
      return `selection froze on the state at unit ${line.best?.unit}`;
    case 'state':
      return `state kept at unit ${line.unit} (${line.why})`;
    case 'sealed':
      return `segment ${line.ordinal} sealed`;
    case 'open':
      return `opened attempt ${line.attempt} on ${written(line.device?.id)}`;
    default:
      return line.k;
  }
}

/** A line's icon and colour: its kind's, or failure's when the run ended failed. */
function markOf(row) {
  const [glyph, tone] = KINDS[row.kind] ?? ['dot', '--text-muted'];

  return row.kind === 'end' && row.failed ? ['cross', '--danger'] : [glyph, tone];
}

/** One line of the time line: its mark, its words, its unit and time, whether it was done again, its source. */
function entry(row, start) {
  const [glyph, tone] = markOf(row);
  const when = new Date(row.t * 1000).toLocaleString();

  return el(
    'li',
    { class: 'lg-line', style: { '--tone': `var(${tone})` }, dataset: { kind: row.kind, lost: String(Boolean(row.lost)) } },
    el('span', { class: 'lg-mark' }, icon(glyph)),
    el(
      'div',
      { class: 'lg-body' },
      el('span', { class: 'lg-words', text: row.words }),
      el('span', { class: 'lg-meta' }, el('span', { text: `unit ${count(row.u)}` }), el('time', { title: when, text: Number.isFinite(row.t - start) ? `+${duration(row.t - start)}` : when }), row.lost ? el('span', { class: 'tb-mark', style: { '--tone': 'var(--role-caution)' } }, icon('reset'), LOST_WORDS) : null),
    ),
    provenanceChip(sourceKey(row.source)),
  );
}

/** The Log tab: the journal as a time line, filtered by kind, with its table a switch away. */
export function log(data) {
  adopt('run-log', CSS);
  adoptStripStyles();

  const rows = data.events
    .filter((line) => LOGGED.has(line.line.k))
    .map((line) => ({ t: line.line.t, u: line.line.u, kind: line.line.k, words: logWords(line.line), failed: line.line.k === 'end' && line.line.state === 'failed', lost: line.lost, source: line.source }));

  if (rows.length === 0) {
    return { element: emptyState({ glyph: 'list', title: 'Nothing logged yet', body: 'Phases, kept states, control requests, warnings and notes appear here as the run writes them.' }), panels: [] };
  }

  const start = Math.min(...rows.map((row) => row.t).filter(Number.isFinite));
  const counts = new Map();

  for (const row of rows) {
    counts.set(row.kind, (counts.get(row.kind) ?? 0) + 1);
  }

  if (shownKind && !counts.has(shownKind)) {
    shownKind = null;
  }

  const list = el('ol', { class: 'lg-list', 'aria-label': 'The run\'s journal, oldest first' });
  const pills = el('div', { class: 'rs-strip', role: 'group', 'aria-label': 'Show one kind' });

  /** Draws the pills and the lines of the kind shown. */
  const draw = () => {
    const pick = (kind) => {
      shownKind = shownKind === kind ? null : kind;
      draw();
    };
    const pill = (kind, glyph, tone, words, n) =>
      el(
        'button',
        { type: 'button', class: 'rs-pill', style: { '--tone': `var(${tone})` }, 'aria-pressed': String(shownKind === kind), onclick: () => pick(kind) },
        el('span', { class: 'rs-dot' }, icon(glyph)),
        el('b', { text: count(n) }),
        words,
      );

    pills.replaceChildren(
      pill(null, 'list', '--role-model', 'all', rows.length),
      ...Object.entries(KINDS)
        .filter(([kind]) => counts.has(kind))
        .map(([kind, [glyph, tone, words]]) => pill(kind, glyph, tone, words, counts.get(kind))),
    );
    list.replaceChildren(...rows.filter((row) => !shownKind || row.kind === shownKind).map((row) => entry(row, start)));
  };

  draw();

  const switcher = tableSwitch(
    list,
    () =>
      dataTable({
        caption: 'The run\'s journal, oldest first',
        columns: [
          { key: 't', label: 'time', numeric: false, format: (value) => new Date(value * 1000).toLocaleString() },
          { key: 'u', label: 'unit', digits: 0 },
          { key: 'kind', label: 'kind', numeric: false },
          { key: 'words', label: 'what', numeric: false },
          { key: 'lost', label: LOST_WORDS, numeric: false, format: (value) => (value ? 'yes' : '') },
          { key: 'source', label: 'source', numeric: false, format: (value) => provenanceChip(sourceKey(value)) },
        ],
        rows,
      }),
    'log',
  );

  return {
    element: el(
      'div',
      { class: 'stack', style: FILL },
      el('div', { class: 'tb-bar' }, pills, el('span', { class: 'tb-push' }, switcher.button)),
      el('section', { class: 'panel', 'aria-label': 'Journal' }, switcher.view),
    ),
    panels: [],
  };
}

const CSS = `
.lg-list { position: relative; display: grid; gap: 0; margin: 0; padding: 0; list-style: none; }
.lg-line { position: relative; display: grid; grid-template-columns: 28px minmax(0, 1fr) auto; gap: var(--space-3); align-items: start; padding: 8px 0; }
.lg-line + .lg-line { border-top: 1px solid color-mix(in srgb, var(--rule) 60%, transparent); }
.lg-line::before { content: ''; position: absolute; left: 13px; top: 0; bottom: 0; width: 2px; background: var(--rule); }
.lg-line:first-child::before { top: 18px; }
.lg-line:last-child::before { bottom: calc(100% - 18px); }
.lg-mark { position: relative; z-index: 1; display: grid; place-items: center; width: 28px; height: 28px; border-radius: 50%; color: var(--tone);
  background: color-mix(in srgb, var(--tone) 16%, var(--surface)); box-shadow: 0 0 0 3px var(--surface); }
.lg-mark .icon { width: 13px; height: 13px; }
.lg-body { display: grid; gap: 2px; min-width: 0; padding-top: 3px; }
.lg-words { overflow-wrap: anywhere; font-size: var(--text-sm); }
.lg-line[data-kind='warn'] .lg-words, .lg-line[data-kind='end'] .lg-words { font-weight: 600; }
.lg-meta { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 12px; color: var(--text-muted); font-size: var(--text-xs); font-variant-numeric: tabular-nums; }
.lg-line[data-lost='true'] .lg-words { color: var(--text-muted); }
.lg-line > .chip { margin-top: 3px; }
`;
