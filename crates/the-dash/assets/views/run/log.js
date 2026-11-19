// The Run page's Log tab: phases, control requests, warnings and notes on a time line, oldest first.

import { badge, provenanceChip, sourceKey } from '../../parts/chips.js';
import { el } from '../../parts/dom.js';
import { LOST_WORDS } from '../../parts/plotted.js';
import { dataTable } from '../../parts/table.js';
import { written } from '../common.js';

/** The kinds of journal line the Log shows. */
export const LOGGED = new Set(['open', 'phase', 'control', 'warn', 'note', 'resume', 'end', 'frozen', 'state', 'sealed']);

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

/** The Log tab: phases, control requests, warnings and notes on a time line. */
export function log(data) {
  const rows = data.events
    .filter((entry) => LOGGED.has(entry.line.k))
    .map((entry) => ({ t: entry.line.t, u: entry.line.u, kind: entry.line.k, words: logWords(entry.line), lost: entry.lost, source: entry.source }));

  if (rows.length === 0) {
    return { element: el('div', { class: 'empty', text: 'Nothing logged yet.' }), panels: [] };
  }

  return {
    element: dataTable({
      caption: 'The run\'s journal, oldest first',
      columns: [
        { key: 't', label: 'time', numeric: false, format: (value) => new Date(value * 1000).toLocaleString() },
        { key: 'u', label: 'unit', digits: 0 },
        { key: 'kind', label: 'kind', numeric: false, format: (value) => (value === 'warn' ? badge('warning', 'warning') : value) },
        { key: 'words', label: 'what', numeric: false },
        { key: 'lost', label: LOST_WORDS, numeric: false, format: (value) => (value ? 'yes' : '') },
        { key: 'source', label: 'source', numeric: false, format: (value) => provenanceChip(sourceKey(value)) },
      ],
      rows,
    }),
    panels: [],
  };
}
