// Now, the home page: a person walking past the screen learns the state of everything. The live strip (one card per
// open run, with its selection trail, its last state and Pause and Stop), the matrices in motion (one small square
// per run), what needs attention, and the runs just finished with their held-out bars. The page reads `/api/now` once
// (the shell did) and each open run's score, selection and state lines once; the stream keeps all of it current, and
// a `now` message redraws only the sections whose data changed.

import { Column } from '../columns.js';
import { badge, provenanceChip, roleChip, sourceKey, stateChip, STATES } from '../parts/chips.js';
import { count, cutParts, duration, el, fixed, icon, isNumber, setText } from '../parts/dom.js';
import { compactScoreBar, floorWords, marginOver, metricName } from '../parts/scorebar.js';
import { liveStrip, sparkline } from '../parts/strip.js';
import { dataTable, tableSwitch } from '../parts/table.js';
import { controls, copyable, newestCounting, rereadDue, scoreRow, selectionTrail } from './common.js';
import { coordinates, when } from './runs.js';

/** The attention codes a `now` message carries itself; the rest come from the runs' own lines, read when the page opened. */
const SUMMARY_CODES = new Set(['failed', 'stale', 'foreign', 'attempts', 'scratch']);

/** States a resume button is offered for. */
const RESUMABLE = new Set(['failed', 'stale', 'stopped']);

/** The most warnings kept for one run, from its own lines; the oldest go first, so a page left open stays small. */
const WARNINGS_PER_RUN = 50;

/** One live run's trail: its score and selection lines, its newest state's time, and its selection as a column. */
function trailOf(lines, preferred) {
  const scores = lines.filter((row) => row.line.k === 'score').map(scoreRow);
  const trail = selectionTrail(scores, lines, preferred);
  const column = new Column();

  for (const score of trail) {
    column.push(score.x, score.metric.value, score.source);
  }

  const states = lines.filter((row) => row.line.k === 'state' && !row.lost);

  return { lines, trail, column, stateAt: states.at(-1)?.line.t ?? null };
}

/**
 * The selection trail as a sparkline with its "show as table" switch: one row per evaluation, its unit, value and
 * source. The chance line and the strongest floor are named at the line's right end. Before a second evaluation
 * there is no line worth drawing, so the area says what the one evaluation was, at the same height.
 */
function trailChart(row, trail, newest) {
  const name = `${row.name}: selection metric at each evaluation`;
  const { strongest } = marginOver(newest.metric);
  const references = [{ value: newest.metric.chance, label: `chance ${fixed(newest.metric.chance)}`, kind: 'chance' }];

  if (strongest) {
    references.push({ value: strongest.value, label: `${floorWords(strongest.floor)} ${fixed(strongest.value)}`, kind: 'floor' });
  }

  const chart =
    trail.column.length > 1
      ? sparkline(trail.column, { name, token: '--role-model', references })
      : el('p', { class: 'muted small', text: `One evaluation so far, at unit ${count(newest.x)}: the line starts with the second.` });
  const switcher = tableSwitch(
    el('div', null, chart),
    () =>
      dataTable({
        caption: name,
        columns: [
          { key: 'unit', label: 'unit', digits: 0 },
          { key: 'metric', label: 'metric', numeric: false },
          { key: 'value', label: 'value', digits: 3 },
          { key: 'source', label: 'source', numeric: false, format: (value) => provenanceChip(sourceKey(value)) },
        ],
        rows: trail.trail.map((score) => ({ unit: score.x, metric: metricName(score.metric.name).label, value: score.metric.value, source: score.source })),
      }),
    name,
  );

  return el(
    'section',
    { class: 'st-section', 'aria-label': name },
    el('header', null, el('span', { text: 'Selection metric at each evaluation' }), switcher.button),
    el('div', { class: 'st-trail' }, switcher.view),
  );
}

/**
 * What the page adds to the kit's card of one live run: coordinates, the trail, the age of the last state and the
 * control. Kept across `now` messages while the run's state and trail hold, so a heartbeat changes words only and
 * leaves the buttons and the table switch as they are. The card's own meta line states progress, rate and time left.
 */
function liveExtras(row, trail, context) {
  const newest = trail?.trail.at(-1);
  const state = el('span', { class: 'muted' });
  const nodes = [
    el('div', { class: 'st-foot' }, el('span', { class: 'muted', text: coordinates(row) })),
    newest
      ? trailChart(row, trail, newest)
      : el(
          'section',
          { class: 'st-section' },
          el('header', null, el('span', { text: 'Selection metric at each evaluation' })),
          el('div', { class: 'st-trail' }, el('p', { class: 'muted small', text: trail === null || trail === undefined ? 'Reading the evaluations…' : 'No evaluation yet: the line starts with the second.' })),
        ),
    el('div', { class: 'st-foot' }, state, controls(row, context, { only: ['pause', 'resume', 'stop'] })),
  ];

  /** Rewrites the words a heartbeat changes. */
  const refresh = () => {
    setText(state, trail?.stateAt ? `state kept ${duration(Date.now() / 1000 - trail.stateAt)} ago` : 'no state kept yet');
  };

  refresh();

  return { newest, nodes, refresh, trail, state: row.state };
}

/** The grid of one plan in motion: arms as blocks, folds as rows, seeds as columns, each run a state glyph. */
function matrixGrid(matrix) {
  const arms = [...new Set(matrix.cells.map((cell) => cell.arm))];
  const folds = [...new Set(matrix.cells.map((cell) => cell.held_out))].sort();
  const byPlace = new Map(matrix.cells.map((cell) => [`${cell.arm}\u0000${cell.held_out}\u0000${cell.seed}`, cell]));
  const square = (cell) => {
    if (!cell) {
      return el('span', { class: 'muted', text: '·', title: 'not in the plan' });
    }

    const known = STATES[cell.state] ?? { glyph: 'question', word: String(cell.state) };
    const words = `${cell.arm}, held out ${cell.held_out}, seed ${cell.seed}: ${known.word}`;

    return el('a', { class: 'chip state square', dataset: { state: cell.state }, href: `#/run/${encodeURIComponent(cell.run)}`, title: words, 'aria-label': words }, icon(known.glyph));
  };

  const blocks = arms.map((arm) => {
    const seeds = [...new Set(matrix.cells.filter((cell) => cell.arm === arm).map((cell) => cell.seed))].sort((a, b) => a - b);

    return el(
      'div',
      { class: 'arm', role: 'group', 'aria-label': `arm ${arm}` },
      el('h3', { text: arm }),
      el(
        'div',
        { class: 'squares', style: { 'grid-template-columns': `auto repeat(${seeds.length}, 24px)` } },
        el('span'),
        seeds.map((seed) => el('span', { text: `s${seed}` })),
        folds.flatMap((fold) => [el('span', { class: 'fold', text: fold }), ...seeds.map((seed) => square(byPlace.get(`${arm}\u0000${fold}\u0000${seed}`)))]),
      ),
    );
  });
  const chart = el('div', { class: 'state-grid' }, blocks);
  const switcher = tableSwitch(
    chart,
    () =>
      dataTable({
        caption: `${matrix.experiment} on ${matrix.dataset}: each run's state`,
        columns: ['arm', 'held_out', 'seed', 'state'].map((key) => ({ key, label: key.replace('_', ' '), numeric: false })),
        rows: matrix.cells.map((cell) => ({ ...cell, seed: String(cell.seed) })),
      }),
    `${matrix.experiment} runs`,
  );
  const rest = matrix.total - matrix.finished;
  const estimate = isNumber(matrix.mean_finished_ms)
    ? `the rest: about ${duration((rest * matrix.mean_finished_ms) / 1000)} of run time, one run at a time (finished runs took ${duration(matrix.mean_finished_ms / 1000)} each on average)`
    : 'no run finished yet to estimate the rest from';

  return el(
    'section',
    { class: 'panel', 'aria-label': `${matrix.experiment} on ${matrix.dataset}` },
    el('header', null, el('h2', null, el('a', { href: `#/matrix?plan=${encodeURIComponent(matrix.plan)}`, text: `${matrix.experiment} / ${matrix.dataset}` })), switcher.button),
    el('p', { class: 'answer' }, `${count(matrix.finished)} of ${count(matrix.total)} finished`),
    el('p', { class: 'answer-sub', text: estimate }),
    switcher.view,
  );
}

/** A run's first line in a list: its state, its name cut in the middle (whole in its tooltip), then `tags` at the end. */
function runHead(state, key, name, ...tags) {
  return el(
    'div',
    { class: 'run-row-head' },
    stateChip(state),
    el('a', { class: 'run-row-name cut', href: `#/run/${encodeURIComponent(key)}`, title: name }, cutParts(name)),
    tags.some(Boolean) ? el('span', { class: 'run-row-tags' }, ...tags) : null,
  );
}

/** One run's attention items: the run, each code and its words, a command to copy, and Resume where it applies. */
function attentionRow(items, row, context) {
  const first = items[0];
  const state = row?.state ?? first.state;

  return el(
    'li',
    null,
    runHead(state, first.run, first.name),
    items.map((item) =>
      el(
        'div',
        { class: 'row' },
        badge(item.code === 'scratch' ? 'scratch' : item.code === 'floors_missing' ? 'floors_missing' : 'warning', item.code),
        el('span', { class: 'small', text: item.text }),
        item.command ? copyable(item.command) : null,
      ),
    ),
    row && RESUMABLE.has(row.state) ? controls(row, context, { only: ['resume'] }) : null,
  );
}

/** The badge's words for each code of a warning about the store; the code itself stays in the badge's title. */
const STORE_WORDS = { disk_full: 'disk nearly full' };

/** A warning about the store itself, not a run: its words on a warning badge, and the API's sentence with the numbers. */
function storeRow(item) {
  return el(
    'li',
    { role: 'alert' },
    el('div', { class: 'row' }, badge('warning', STORE_WORDS[item.code] ?? 'store warning', item.code), el('span', { class: 'small', text: item.text })),
  );
}

/** The list of runs just finished, each with its held-out bar. */
function finishedList(done) {
  if (done.length === 0) {
    return el('p', { class: 'muted', text: 'No run has finished yet.' });
  }

  return el(
    'ul',
    { class: 'list-rows' },
    done.map((row) =>
      el(
        'li',
        null,
        runHead(row.state, row.key, row.name, row.scratch ? badge('scratch') : null, roleChip('held_out', row.held_out)),
        el(
          'div',
          { class: 'run-row-body' },
          row.headline ? compactScoreBar(row.headline.metric, { source: row.headline.source, role: 'held_out', scratch: row.scratch }) : el('span', { class: 'muted small', text: 'no held-out report' }),
          el('span', { class: 'muted small run-row-when', text: `finished ${when(row.updated_unix_ms)}` }),
        ),
      ),
    ),
  );
}

/** Mounts the Now page. */
export function mount(root, context) {
  const { api, stream } = context;
  const trails = new Map();
  const cards = new Map();
  const drawn = { matrices: null, attention: null, finished: null };
  const state = { now: context.now ?? stream.now, frame: 0, pending: null, closed: false };

  // What the runs' own lines said needs attention, read once with `/api/now`, then grown by the stream's `warn` lines;
  // the stream's `now` messages carry the rest. By run, each run's items by the line's `seq`, oldest first.
  const fromLines = new Map();

  /** Keeps `item` unless its run holds it already, dropping that run's oldest past the bound; whether it was new. */
  const keepWarning = (item) => {
    const key = item.source?.seq ?? `${item.code}:${item.text}`;
    let items = fromLines.get(item.run);

    if (!items) {
      items = new Map();
      fromLines.set(item.run, items);
    }

    if (items.has(key)) {
      return false;
    }

    items.set(key, item);

    if (items.size > WARNINGS_PER_RUN) {
      items.delete(items.keys().next().value);
    }

    return true;
  };

  for (const item of api.sourcedItems(context.now?.attention, 'attention item').kept.filter((item) => !SUMMARY_CODES.has(item.code))) {
    keepWarning(item);
  }

  const live = el('div', { class: 'grid' });
  const motion = el('div', { class: 'grid two' });
  const attention = el('div');
  const finished = el('div');

  root.replaceChildren(
    el(
      'div',
      { class: 'page' },
      el('section', { 'aria-label': 'Live strip', class: 'section' }, el('h2', { text: 'Live strip' }), live),
      el('section', { 'aria-label': 'Matrices in motion', class: 'section' }, el('h2', { text: 'Matrices in motion' }), motion),
      el('div', { class: 'grid two' }, el('section', { class: 'panel', 'aria-label': 'Needs attention' }, el('header', null, el('h2', { text: 'Needs attention' })), attention), el('section', { class: 'panel', 'aria-label': 'Just finished' }, el('header', null, el('h2', { text: 'Just finished' })), finished)),
    ),
  );

  /** Whether `value` differs from what section `name` last drew; remembers it when it does. */
  const changed = (name, value) => {
    const text = JSON.stringify(value);

    if (drawn[name] === text) {
      return false;
    }

    drawn[name] = text;

    return true;
  };

  /**
   * Reads the score, selection and state lines of each open run not read yet, then lets the stream carry the rest. A
   * run a later attempt resumed since is read again, twice (the second read finds what the server's tail read after
   * the first), so the scores of work done again leave its trail, and the stream carries it on from there.
   */
  async function follow(rows) {
    const attemptOf = (row) => stream.runs.get(row.key)?.attempt ?? row.attempt ?? 0;
    const fresh = rows.filter((row) => {
      const trail = trails.get(row.key);

      return trail === undefined || (trail !== null && rereadDue(trail, attemptOf(row)));
    });
    stream.watch(rows.map((row) => row.key));

    if (fresh.length === 0) {
      return;
    }

    // Every run read again is carried on from its newest line that counts, with the stream reopened once for all.
    const rewinds = [];

    // A run's first trail rides in `/api/now`: the one the page opened with, else one read of it for every run.
    let given = null;
    const givenTrails = async () => {
      given ??= Promise.resolve(context.now?.trails ?? api.get('now').then((now) => now?.trails ?? []));
      const list = await given;

      return new Map((Array.isArray(list) ? list : []).map((trail) => [trail.run, trail.lines]));
    };

    await Promise.all(
      fresh.map(async (row) => {
        const before = trails.get(row.key);
        const attempt = attemptOf(row);
        trails.set(row.key, null);

        try {
          const first = before === undefined ? (await givenTrails()).get(row.key) : undefined;
          const reply = first ? { lines: first } : await api.get(`runs/${encodeURIComponent(row.key)}/events?kinds=score,selection,state`);
          const lines = api.sourcedItems(reply.lines, 'event line').kept;
          const resumed = before && attempt > before.attempt;
          const settle = resumed ? 1 : Math.max(0, (before?.settle ?? 0) - 1);
          trails.set(row.key, { ...trailOf(lines, row.selection?.metric?.name ?? null), attempt, settle, readAt: Date.now() });

          if (before) {
            rewinds.push([row.key, newestCounting(lines)]);
          }
        } catch (error) {
          console.warn(`the lines of ${row.name} did not read`, error);
        }
      }),
    );

    if (rewinds.length > 0) {
      stream.rewind(rewinds);
    }

    if (!state.closed) {
      drawLive();
    }
  }

  /** The live strip: the kit's card of each open run, with the page's parts kept while the run's state and trail hold. */
  function drawLive() {
    const rows = api.sourcedItems(state.now?.live, 'live run').kept.map((row) => stream.runs.get(row.key) ?? row);
    const open = new Set(rows.map((row) => row.key));

    for (const key of cards.keys()) {
      if (!open.has(key)) {
        cards.delete(key);
      }
    }

    if (rows.length === 0) {
      live.replaceChildren(el('div', { class: 'empty' }, el('h2', { text: 'No run is open' }), el('p', { text: 'A run appears here while it trains, is paused or is finishing.' })));
      return;
    }

    // A card is built once per run, state and trail; a heartbeat updates it in place, so nothing moves or loses focus.
    const wanted = rows.map((row) => {
      const trail = trails.get(row.key);
      let extras = cards.get(row.key);
      const shown = (newest) => (newest ? { ...row, selection: { metric: newest.metric, source: newest.source } } : row);

      if (!extras || extras.trail !== trail || extras.state !== row.state) {
        extras = liveExtras(row, trail, context);
        extras.card = liveStrip(shown(extras.newest), { href: `#/run/${encodeURIComponent(row.key)}` });
        extras.card.append(...extras.nodes);
        cards.set(row.key, extras);
      } else {
        extras.refresh();
        extras.card.update(shown(extras.newest));
      }

      return extras.card;
    });

    if (wanted.length !== live.children.length || wanted.some((card, index) => live.children[index] !== card)) {
      live.replaceChildren(...wanted);
    }
  }

  /** Everything but the live strip's trails, each section only when its data changed. */
  function draw() {
    const now = state.now;
    const rows = api.sourcedItems(now?.live, 'live run').kept;
    const matrices = api.sourcedItems(now?.matrices, 'plan').kept;

    // A line's item holds while its run is in the state it was read in: a resumed run's old items go, and so do the
    // items of a run the stream no longer lists.
    for (const [run, items] of fromLines) {
      const row = stream.runs.get(run);

      for (const [key, item] of items) {
        if (row ? row.state !== item.state : stream.runs.size > 0) {
          items.delete(key);
        }
      }

      if (items.size === 0) {
        fromLines.delete(run);
      }
    }

    const items = [
      ...api.sourcedItems(now?.attention, 'attention item').kept.filter((item) => SUMMARY_CODES.has(item.code)),
      ...[...fromLines.values()].flatMap((items) => [...items.values()]),
    ];
    const store = api.sourcedItems(now?.store_attention, 'store warning').kept;
    const done = api.sourcedItems(now?.just_finished, 'finished run').kept;

    drawLive();
    follow(rows);

    if (changed('matrices', matrices)) {
      motion.replaceChildren(...(matrices.length ? matrices.map(matrixGrid) : [el('p', { class: 'muted', text: 'No plan has unfinished runs.' })]));
    }

    if (changed('attention', [store.map((item) => [item.code, item.text]), items.map((item) => [item.run, item.code, item.text, item.command, stream.runs.get(item.run)?.state])])) {
      const byRun = new Map();

      for (const item of items) {
        byRun.set(item.run, [...(byRun.get(item.run) ?? []), item]);
      }

      attention.replaceChildren(
        byRun.size || store.length
          ? el('ul', { class: 'list-rows' }, [...store.map(storeRow), ...[...byRun].map(([run, list]) => attentionRow(list, stream.runs.get(run), context))])
          : el('p', { class: 'answer muted', text: 'Nothing needs you' }),
      );
    }

    if (changed('finished', done)) {
      finished.replaceChildren(finishedList(done));
    }
  }

  /** Redraws at most once a frame; a full draw waiting for the frame absorbs a later strip-only one, never the reverse. */
  const schedule = (what) => {
    if (state.pending === draw) {
      return;
    }

    cancelAnimationFrame(state.frame);
    state.pending = what;
    state.frame = requestAnimationFrame(() => {
      state.pending = null;
      what();
    });
  };

  const onNow = (event) => {
    state.now = event.detail;
    schedule(draw);
  };

  // A score, selection or state line of an open run grows its trail; other lines change nothing here.
  const onLine = (event) => {
    const message = event.detail;
    const trail = trails.get(message.run);
    const row = stream.runs.get(message.run);

    // A warning of an open run joins Needs attention as it arrives, as `/api/now` would list it.
    if (message.line?.k === 'warn' && row && message.source && keepWarning({ run: message.run, name: row.name, state: row.state, code: message.line.code, text: message.line.text, source: message.source })) {
      schedule(draw);
      return;
    }

    if (!trail || !['score', 'selection', 'state'].includes(message.line?.k) || trail.lines.some((line) => !line.lost && line.seq === message.seq)) {
      return;
    }

    const lines = [...trail.lines, { seq: message.seq, lost: false, source: message.source, line: message.line }];
    trails.set(message.run, { ...trailOf(lines, row?.selection?.metric?.name ?? null), attempt: trail.attempt, settle: trail.settle, readAt: trail.readAt });
    schedule(drawLive);
  };

  stream.addEventListener('now', onNow);
  stream.addEventListener('line', onLine);
  draw();

  return {
    unmount() {
      state.closed = true;
      cancelAnimationFrame(state.frame);
      stream.removeEventListener('now', onNow);
      stream.removeEventListener('line', onLine);
    },
  };
}
