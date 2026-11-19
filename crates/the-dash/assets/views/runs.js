// Runs: one table of every run this store knows, fed by the stream's run list (read once when the page opens, then
// kept current by `runs` messages). Filter by typing (`arm:base state:running held:ZAB`), group by any coordinate with
// a group row of its members' scores, pick columns, select rows to compare. Scratch runs carry a mark and are left out
// unless asked for. Every score is a compact score bar of a whole Verdict metric, never a bare number.

import { badge, roleChip, stateChip } from '../parts/chips.js';
import { compactScoreBar, metricName } from '../parts/scorebar.js';
import { progressBar } from '../parts/strip.js';
import { count, duration, el, fixed, icon, isNumber } from '../parts/dom.js';

/** The coordinates a filter token can name, each with the row field it reads. */
const FIELDS = {
  state: 'state',
  arm: 'arm',
  exp: 'experiment',
  experiment: 'experiment',
  data: 'dataset',
  dataset: 'dataset',
  held: 'held_out',
  held_out: 'held_out',
  seed: 'seed',
  device: 'device',
  host: 'host',
};

/** The coordinates rows can be grouped by. */
const GROUPS = ['experiment', 'arm', 'dataset', 'held_out', 'seed', 'state', 'device'];

/** Where this browser remembers the columns the viewer picked. */
const COLUMNS_KEY = 'the-dash-runs-columns';

// A grid's implicit column grows to its widest child's content; a wide table would push the page past a phone's width.
/** The style that keeps a `.stack` grid's one column inside its parent, so wide content scrolls within it. */
export const FILL = { 'grid-template-columns': 'minmax(0, 1fr)' };

/** States in which a run's trainer holds or is taking its lock. */
export const LIVE = new Set(['running', 'paused', 'preparing', 'finishing']);

/** A run's coordinates in words: `experiment / arm / held out S01 / seed 1`. */
export function coordinates(row) {
  return `${row.experiment} / ${row.arm} / held out ${row.held_out} / seed ${row.seed}`;
}

/** A run's progress in words: "2,800 of 4,480 updates, 7.90 a second, about 3 min left". */
export function progressWords(row) {
  const unit = row.unit || 'unit';
  const done = isNumber(row.total) ? `${count(row.done)} of ${count(row.total)} ${unit}s` : `${count(row.done)} ${unit}s, total unknown`;
  const parts = [done];

  if (isNumber(row.rate)) {
    parts.push(`${row.rate.toFixed(2)} a second`);
  }

  if (isNumber(row.eta_s) && LIVE.has(row.state)) {
    parts.push(`about ${duration(row.eta_s)} left`);
  }

  return parts.join(', ');
}

/** How long a run has taken: to its last heartbeat or record, or to now while it is live. */
export function elapsed(row, nowUnixMs = Date.now()) {
  if (!isNumber(row.started_unix_ms) || row.started_unix_ms <= 0) {
    return null;
  }

  const end = LIVE.has(row.state) ? nowUnixMs : row.updated_unix_ms;

  return Math.max(0, (end - row.started_unix_ms) / 1000);
}

/** A time of day and date, or "unknown" for a missing time. */
export function when(unixMs) {
  return isNumber(unixMs) && unixMs > 0 ? new Date(unixMs).toLocaleString() : 'unknown';
}

/** Whether `row` passes the filter `text`; scratch runs pass only when `scratch` or the filter names them. */
export function matches(row, text, scratch) {
  let wantsScratch = scratch;

  for (const token of text.toLowerCase().split(/\s+/).filter(Boolean)) {
    const [name, ...rest] = token.split(':');
    const value = rest.join(':');

    if (rest.length > 0 && name === 'scratch') {
      wantsScratch = value === 'yes' || value === 'true';
      continue;
    }

    if (rest.length > 0 && FIELDS[name]) {
      if (!String(row[FIELDS[name]] ?? '').toLowerCase().includes(value)) {
        return false;
      }

      continue;
    }

    const haystack = `${row.name} ${row.id} ${row.key}`.toLowerCase();

    if (!haystack.includes(token)) {
      return false;
    }
  }

  return wantsScratch || !row.scratch;
}

/** The columns the table can show: key, header, the cell's content, and `extra` for one shown only when picked. */
const COLUMNS = [
  { key: 'state', label: 'State', cell: (row) => stateChip(row.state) },
  {
    key: 'name',
    label: 'Run',
    cell: (row) =>
      el('span', { class: 'row' }, el('a', { href: `#/run/${encodeURIComponent(row.key)}`, text: row.name }), row.scratch ? badge('scratch') : null),
  },
  {
    key: 'selection',
    label: 'Selection (validation)',
    cell: (row) =>
      row.selection ? compactScoreBar(row.selection.metric, { source: row.selection.source, role: 'validation', scratch: row.scratch }) : el('span', { class: 'muted', text: 'none yet' }),
  },
  {
    key: 'headline',
    label: 'Held-out score',
    cell: (row) =>
      row.headline ? compactScoreBar(row.headline.metric, { source: row.headline.source, role: 'held_out', scratch: row.scratch }) : el('span', { class: 'muted', text: 'no report' }),
  },
  { key: 'experiment', label: 'Experiment', extra: true, cell: (row) => row.experiment },
  { key: 'arm', label: 'Arm', extra: true, cell: (row) => row.arm },
  { key: 'dataset', label: 'Dataset', extra: true, cell: (row) => row.dataset },
  { key: 'held_out', label: 'Held-out fold', cell: (row) => roleChip('held_out', row.held_out) },
  { key: 'seed', label: 'Seed', numeric: true, extra: true, cell: (row) => String(row.seed) },
  {
    key: 'progress',
    label: 'Progress',
    wrap: true,
    cell: (row) => el('div', { class: 'stack close' }, progressBar(row.done, row.total, row.unit), el('span', { class: 'muted small', text: progressWords(row) })),
  },
  { key: 'duration', label: 'Duration', numeric: true, cell: (row) => duration(elapsed(row)) },
  { key: 'device', label: 'Device', extra: true, cell: (row) => row.device || 'unknown' },
  { key: 'started', label: 'Started', numeric: true, extra: true, cell: (row) => started(row.started_unix_ms) },
];

/** A start time as the table shows it: day and time, the full date and time in its tooltip. */
function started(unixMs) {
  if (!isNumber(unixMs) || unixMs <= 0) {
    return 'unknown';
  }

  const date = new Date(unixMs);
  const words = date.toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });

  return el('time', { datetime: date.toISOString(), title: date.toLocaleString(), text: words });
}

/** The keys of a table page, as key caps beside what each does. */
export function keyHints(pairs) {
  return el(
    'p',
    { class: 'keys', 'aria-label': 'Keys' },
    pairs.map(([keys, words]) => el('span', null, keys.map((key) => el('kbd', { text: key })), words)),
  );
}

/** Every column's key, in the table's order. */
const ALL_COLUMNS = COLUMNS.map((column) => column.key);

// The run's name already carries its experiment, arm, dataset and seed, and device and start time are details: left
// to the Columns menu. The scores follow the name, so that both show whole in the first screen of a laptop.
/** The columns shown when the viewer has not picked any. */
const DEFAULT_COLUMNS = COLUMNS.filter((column) => !column.extra).map((column) => column.key);

/** The columns this browser remembers, or the default. */
function storedColumns() {
  try {
    const value = JSON.parse(localStorage.getItem(COLUMNS_KEY) ?? 'null');
    return Array.isArray(value) ? value.filter((key) => ALL_COLUMNS.includes(key)) : DEFAULT_COLUMNS;
  } catch {
    return DEFAULT_COLUMNS;
  }
}

/** Remembers the columns picked in this browser. */
function storeColumns(keys) {
  try {
    localStorage.setItem(COLUMNS_KEY, JSON.stringify(keys));
  } catch {
    // Storage may be off; the choice then lasts as long as the page.
  }
}

/**
 * The scores of `members` under `field` (`selection` or `headline`) in words: their mean and range over the members,
 * only when every one is the same metric on one gallery key; otherwise why there is none.
 */
export function groupScore(members, field) {
  const metrics = members.map((row) => row[field]?.metric).filter(Boolean);

  if (metrics.length === 0) {
    return 'no score';
  }

  const name = metricName(metrics[0].name);
  const sameMetric = metrics.every((metric) => metricName(metric.name).label === name.label);
  const sameGallery = metrics.every((metric) => metric.basis?.gallery_key === metrics[0].basis?.gallery_key);

  if (!sameMetric || !sameGallery) {
    return `${metrics.length} scores on ${sameMetric ? 'different galleries' : 'different metrics'}: no mean`;
  }

  const values = metrics.map((metric) => metric.value).filter(isNumber);

  if (values.length === 0) {
    return `${name.label}: every value unknown`;
  }

  // The page's own arithmetic over the rows shown: a mean and a range, never a test.
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  const unknown = metrics.length - values.length;

  return `${name.label}: mean ${fixed(mean, name.digits)}, range ${fixed(Math.min(...values), name.digits)} to ${fixed(Math.max(...values), name.digits)} over ${values.length}${unknown ? ` (${unknown} unknown)` : ''}`;
}

/** Mounts the Runs page. */
export function mount(root, context) {
  const { stream, route } = context;
  const state = {
    filter: route.query.get('q') ?? '',
    scratch: route.query.get('scratch') === 'yes',
    group: GROUPS.includes(route.query.get('group')) ? route.query.get('group') : '',
    columns: new Set(storedColumns()),
    selected: new Set(),
    cursor: null,
    frame: 0,
    placing: 0,
  };

  const box = el('input', {
    type: 'search',
    value: state.filter,
    placeholder: 'arm:base state:running held:S01',
    'aria-label': 'Filter runs: free words, or coordinate:value',
    oninput: (event) => {
      state.filter = event.target.value;
      remember();
      draw();
    },
  });
  const scratch = el('input', {
    type: 'checkbox',
    checked: state.scratch,
    onchange: (event) => {
      state.scratch = event.target.checked;
      remember();
      draw();
    },
  });
  const group = el(
    'select',
    {
      'aria-label': 'Group by',
      onchange: (event) => {
        state.group = event.target.value;
        remember();
        draw();
      },
    },
    el('option', { value: '', text: 'no grouping' }),
    GROUPS.map((name) => el('option', { value: name, selected: name === state.group, text: `group by ${name.replace('_', ' ')}` })),
  );
  const picker = el(
    'details',
    null,
    el('summary', { class: 'button', text: 'Columns' }),
    el(
      'div',
      { class: 'popover' },
      COLUMNS.map((column) =>
        el(
          'label',
          { class: 'row' },
          el('input', {
            type: 'checkbox',
            checked: state.columns.has(column.key),
            onchange: (event) => {
              if (event.target.checked) {
                state.columns.add(column.key);
              } else {
                state.columns.delete(column.key);
              }

              storeColumns(COLUMNS.filter((entry) => state.columns.has(entry.key)).map((entry) => entry.key));
              draw();
            },
          }),
          column.label,
        ),
      ),
    ),
  );
  const compare = el('button', { type: 'button', class: 'button', onclick: () => compareSelected() });
  const counts = el('p', { class: 'muted small', role: 'status' });
  const body = el('div');

  root.replaceChildren(
    el(
      'div',
      { class: 'stack' },
      el(
        'div',
        { class: 'page-head runs-head' },
        box,
        el('div', { class: 'row runs-view' }, el('label', { class: 'row small' }, scratch, el('span', { class: 'runs-wide', text: 'show ' }), 'scratch runs'), group, picker),
        compare,
      ),
      el('div', { class: 'page-head' }, counts, keyHints([[['j', 'k'], 'move'], [['space'], 'selects'], [['Enter'], 'opens'], [['c'], 'compares the selection']])),
      body,
    ),
  );

  /** Writes the filter into the address without a navigation, so a reload or a shared link keeps it. */
  function remember() {
    const query = new URLSearchParams();

    if (state.filter) {
      query.set('q', state.filter);
    }

    if (state.scratch) {
      query.set('scratch', 'yes');
    }

    if (state.group) {
      query.set('group', state.group);
    }

    const text = query.toString();
    history.replaceState(null, '', `#/runs${text ? `?${text}` : ''}`);
  }

  /** Opens Compare on the selected runs. */
  function compareSelected() {
    if (state.selected.size >= 2 && state.selected.size <= 8) {
      context.navigate(`#/compare?runs=${[...state.selected].map(encodeURIComponent).join(',')}`);
    }
  }

  /** The rows shown, newest first. */
  function shown() {
    return [...stream.runs.values()]
      .filter((row) => matches(row, state.filter, state.scratch))
      .sort((a, b) => (b.started_unix_ms ?? 0) - (a.started_unix_ms ?? 0) || a.name.localeCompare(b.name));
  }

  /** One run's table row. */
  function line(row, columns) {
    const picked = el('input', {
      type: 'checkbox',
      checked: state.selected.has(row.key),
      'aria-label': `select ${row.name}`,
      onchange: (event) => {
        if (event.target.checked) {
          state.selected.add(row.key);
        } else {
          state.selected.delete(row.key);
        }

        draw();
      },
    });

    return el(
      'tr',
      {
        dataset: { key: row.key },
        'aria-selected': String(state.cursor === row.key),
      },
      el('td', null, picked),
      columns.map((column) => el('td', { class: column.numeric ? 'num' : column.wrap ? 'wrap' : null }, column.cell(row))),
    );
  }

  /** A group's row: its value, its members, how many finished, and their scores. */
  function groupLine(name, members, width) {
    const finished = members.filter((row) => row.state === 'finished').length;

    return el(
      'tr',
      { class: 'group-row' },
      el(
        'th',
        { scope: 'rowgroup', colspan: width },
        el('span', { class: 'row' }, el('b', { text: `${state.group.replace('_', ' ')}: ${name}` }), `${members.length} run${members.length === 1 ? '' : 's'}, ${finished} finished`),
        el('span', { class: 'muted small', text: ` · selection ${groupScore(members, 'selection')} · held out ${groupScore(members, 'headline')} (computed here from these rows)` }),
      ),
    );
  }

  /** Draws the table from the run list as it stands. */
  function draw() {
    const rows = shown();
    const columns = COLUMNS.filter((column) => state.columns.has(column.key));
    const hidden = [...stream.runs.values()].filter((row) => row.scratch && !state.scratch).length;
    const head = el('tr', null, el('th', { scope: 'col', 'aria-label': 'Pick', text: '' }), columns.map((column) => el('th', { scope: 'col', class: column.numeric ? 'num' : null, text: column.label })));
    const lines = [];

    if (state.group) {
      const groups = new Map();

      for (const row of rows) {
        const key = String(row[state.group] ?? 'unknown');
        groups.set(key, [...(groups.get(key) ?? []), row]);
      }

      for (const [name, members] of [...groups].sort(([a], [b]) => a.localeCompare(b, undefined, { numeric: true }))) {
        lines.push(groupLine(name, members, columns.length + 1), ...members.map((row) => line(row, columns)));
      }
    } else {
      lines.push(...rows.map((row) => line(row, columns)));
    }

    counts.textContent = `${count(rows.length)} of ${count(stream.runs.size)} runs shown${hidden ? `; ${hidden} scratch run${hidden === 1 ? '' : 's'} left out` : ''}.`;
    compare.replaceChildren(icon('arrows'), `Compare ${state.selected.size}`, el('span', { class: 'runs-wide', text: ' selected' }));
    compare.disabled = state.selected.size < 2 || state.selected.size > 8;
    compare.title = 'pick two to eight runs';

    body.replaceChildren(
      rows.length === 0
        ? el('div', { class: 'empty', text: stream.runs.size === 0 ? 'This store holds no runs yet.' : 'No run matches the filter.' })
        : el(
            'div',
            { class: 'data-table-wrap page-table', role: 'region', 'aria-label': 'Runs', tabindex: 0 },
            el('table', { class: 'data' }, el('caption', { text: 'Every run this store knows' }), el('thead', null, head), el('tbody', null, lines)),
          ),
    );

    place();
  }

  // The table takes the height of the window below its own top, so the page does not scroll twice. The top moves
  // when the window is resized or the controls above it rewrap, so it is measured again on either.
  /** Sets the table's height from where its top now sits. */
  function place() {
    const wrap = body.querySelector('.page-table');

    if (wrap) {
      wrap.style.setProperty('--table-top', `${Math.round(wrap.getBoundingClientRect().top + scrollY + 56)}px`);
    }
  }

  /** Measures the table again at most once a frame while the window or the controls above it change size. */
  const resized = () => {
    cancelAnimationFrame(state.placing);
    state.placing = requestAnimationFrame(place);
  };

  /** Redraws at most once a frame when the run list changes. */
  const changed = () => {
    cancelAnimationFrame(state.frame);
    state.frame = requestAnimationFrame(draw);
  };

  /** The keys of the page: j and k move, space selects, Enter opens, c compares. */
  const keys = (event) => {
    if (event.target.closest?.('input, select, textarea') || event.metaKey || event.ctrlKey || event.altKey) {
      return;
    }

    const rows = shown();
    const at = rows.findIndex((row) => row.key === state.cursor);

    if (event.key === 'j' || event.key === 'k') {
      const next = rows[Math.min(rows.length - 1, Math.max(0, at + (event.key === 'j' ? 1 : -1)))];
      state.cursor = next?.key ?? null;
      draw();
      body.querySelector(`tr[data-key="${state.cursor}"]`)?.scrollIntoView({ block: 'nearest' });
    } else if (event.key === ' ' && state.cursor) {
      event.preventDefault();

      if (!state.selected.delete(state.cursor)) {
        state.selected.add(state.cursor);
      }

      draw();
    } else if (event.key === 'Enter' && state.cursor) {
      context.navigate(`#/run/${encodeURIComponent(state.cursor)}`);
    } else if (event.key === 'c') {
      compareSelected();
    }
  };

  stream.addEventListener('runs', changed);
  document.addEventListener('keydown', keys);
  addEventListener('resize', resized);
  const heads = new ResizeObserver(resized);

  for (const head of root.querySelectorAll('.page-head')) {
    heads.observe(head);
  }

  draw();

  return {
    unmount() {
      cancelAnimationFrame(state.frame);
      cancelAnimationFrame(state.placing);
      stream.removeEventListener('runs', changed);
      document.removeEventListener('keydown', keys);
      removeEventListener('resize', resized);
      heads.disconnect();
    },
  };
}
