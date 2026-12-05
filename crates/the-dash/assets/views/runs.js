// Runs: one table of every run this store knows, fed by the stream's run list (read once when the page opens, then
// kept current by `runs` messages). Filter by typing (`arm:base state:running held:ZAB`), group by any coordinate with
// a group row of its members' scores, pick columns, select rows to compare. Scratch runs carry a mark and are left out
// unless asked for. Every score is a compact score bar of a whole Verdict metric, never a bare number.

import { count, el, emptyState, icon, iconSummary } from '../parts/dom.js';
import { nextStep } from './common.js';
import { adoptStripStyles, stateOf, stateStrip, withState } from './runs/strip.js';
import { GROUPS, LIVE, matches, COLUMNS, keyHints, storedColumns, storeColumns, groupScore } from './runs/rows.js';

export * from './runs/rows.js';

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
    iconSummary('columns', 'Columns'),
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
  const strip = el('div');
  const counts = el('p', { class: 'muted small', role: 'status' });

  adoptStripStyles();
  const body = el('div');

  root.replaceChildren(
    el(
      'div',
      { class: 'stack' },
      el(
        'div',
        { class: 'page-head runs-head' },
        el('label', { class: 'runs-search' }, icon('search'), box),
        el('div', { class: 'row runs-view' }, el('label', { class: 'row small' }, scratch, el('span', null, el('span', { class: 'runs-wide', text: 'show ' }), 'scratch runs')), group, picker),
        compare,
      ),
      strip,
      el('div', { class: 'page-head runs-foot' }, counts, keyHints([[['j', 'k'], 'move'], [['space'], 'selects'], [['Enter'], 'opens'], [['c'], 'compares the selection']])),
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

  /** Filters to `picked` (a state, or null for all), keeping the rest of the filter. */
  function pickState(picked) {
    state.filter = withState(state.filter, picked);
    box.value = state.filter;
    remember();
    draw();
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

  // A live run sends its row many times a second. The scrolled box, its table and every unchanged row stay in the
  // page, so a refresh neither resets the scroll nor restarts a hover or a transition; only changed rows are made again.
  /** The scrolled box, its table, and the rows drawn last, by their signature. */
  const table = { wrap: null, head: el('thead'), lines: el('tbody'), drawn: new Map() };

  /** What a row shows: its data, whether it is picked or under the cursor, and the columns. */
  function signature(row, columns) {
    const live = LIVE.has(row.state) ? Math.floor(Date.now() / 1000) : 0;

    return `${JSON.stringify(row)}|${state.selected.has(row.key)}|${state.cursor === row.key}|${columns.map((column) => column.key).join()}|${live}`;
  }

  /** The row for `row`: the one drawn last when nothing it shows has changed, else a new one. */
  function reused(row, columns, next) {
    const mark = signature(row, columns);
    const last = table.drawn.get(row.key);
    const made = last?.mark === mark ? last.node : line(row, columns);
    next.set(row.key, { mark, node: made });

    return made;
  }

  /** Puts `nodes` in `parent` in order, moving only those out of place, so unchanged rows stay where they are. */
  function settle(parent, nodes) {
    let at = parent.firstChild;

    for (const node of nodes) {
      if (node === at) {
        at = at.nextSibling;
      } else {
        parent.insertBefore(node, at);
      }
    }

    while (at) {
      const next = at.nextSibling;
      at.remove();
      at = next;
    }
  }

  /** Draws the table from the run list as it stands. */
  function draw() {
    const rows = shown();
    const columns = COLUMNS.filter((column) => state.columns.has(column.key));
    const hidden = [...stream.runs.values()].filter((row) => row.scratch && !state.scratch).length;
    const heading = columns.map((column) => column.key).join();
    const lines = [];
    const next = new Map();

    if (state.group) {
      const groups = new Map();

      for (const row of rows) {
        const key = String(row[state.group] ?? 'unknown');
        groups.set(key, [...(groups.get(key) ?? []), row]);
      }

      for (const [name, members] of [...groups].sort(([a], [b]) => a.localeCompare(b, undefined, { numeric: true }))) {
        lines.push(groupLine(name, members, columns.length + 1), ...members.map((row) => reused(row, columns, next)));
      }
    } else {
      lines.push(...rows.map((row) => reused(row, columns, next)));
    }

    // The strip counts what the rest of the filter leaves, so each pill says what a click on it would show.
    const unstated = withState(state.filter, null);
    strip.replaceChildren(stateStrip([...stream.runs.values()].filter((row) => matches(row, unstated, state.scratch)), stateOf(state.filter), pickState));

    counts.replaceChildren(el('b', { text: count(rows.length) }), ` of ${count(stream.runs.size)} runs`, hidden ? el('span', { class: 'runs-hidden', title: 'scratch runs are left out unless asked for', text: ` · ${hidden} scratch hidden` }) : '');
    compare.replaceChildren(icon('arrows'), `Compare ${state.selected.size}`, el('span', { class: 'runs-wide', text: ' selected' }));
    compare.disabled = state.selected.size < 2 || state.selected.size > 8;
    compare.classList.toggle('primary', !compare.disabled);
    compare.title = 'pick two to eight runs';

    table.drawn = next;

    if (rows.length === 0) {
      table.wrap = null;
      body.replaceChildren(
        stream.runs.size === 0
          ? emptyState({ title: 'No runs yet', body: 'A run appears here as soon as it starts; train one from Operate.', actions: [nextStep('Train a run', '#/ops/train')].filter(Boolean) })
          : emptyState({ title: 'No run matches the filter', body: 'Clear a filter or search for another name.', glyph: 'search' }),
      );
      place();

      return;
    }

    if (table.head.dataset.columns !== heading) {
      table.head.dataset.columns = heading;
      table.head.replaceChildren(el('tr', null, el('th', { scope: 'col', 'aria-label': 'Pick', text: '' }), columns.map((column) => el('th', { scope: 'col', class: column.numeric ? 'num' : null, text: column.label }))));
    }

    settle(table.lines, lines);

    if (!table.wrap) {
      table.wrap = el(
        'div',
        { class: 'data-table-wrap page-table', role: 'region', 'aria-label': 'Runs', tabindex: 0 },
        el('table', { class: 'data' }, el('caption', { text: 'Every run this store knows' }), table.head, table.lines),
      );
      body.replaceChildren(table.wrap);
      place();
    }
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
