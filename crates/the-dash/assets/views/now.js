// Now, the home page: a person walking past the screen learns the state of everything. The live strip (one card per
// open run, with its selection trail, its last state and Pause and Stop), the matrices in motion (one small square
// per run), what needs attention, and the runs just finished with their held-out bars. The page reads `/api/now` once
// (the shell did) and each open run's score, selection and state lines once; the stream keeps all of it current, and
// a `now` message redraws only the sections whose data changed.

import { el, emptyState, titled } from '../parts/dom.js';
import { liveStrip } from '../parts/strip.js';
import { newestCounting, nextStep, rereadDue } from './common.js';
import { pulse } from './now/pulse.js';
import { adoptNowStyles } from './now/style.js';
import { SUMMARY_CODES, WARNINGS_PER_RUN, attentionRow, finishedList, liveExtras, matrixGrid, storeRow, trailOf } from './now/sections.js';

/** Mounts the Now page. */
export function mount(root, context) {
  const { api, stream } = context;
  const trails = new Map();
  const cards = new Map();
  const drawn = { pulse: null, matrices: null, attention: null, finished: null };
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

  adoptNowStyles();

  const head = el('div');
  const live = el('div', { class: 'grid np-live' });
  const motion = el('div', { class: 'grid two' });
  const attention = el('div');
  const finished = el('div');
  const sections = {
    live: el('section', { 'aria-label': 'Live strip', class: 'section' }, el('h2', { class: 'np-heading' }, el('span', { class: 'np-pulse', 'aria-hidden': 'true' }), 'Live', el('span', { class: 'np-heading-hint', text: 'runs open now' })), live),
    attention: el('section', { class: 'panel', 'aria-label': 'Needs attention' }, el('header', null, titled('h2', 'alert', 'Needs attention', '--role-caution')), attention),
    finished: el('section', { class: 'panel', 'aria-label': 'Just finished' }, el('header', null, titled('h2', 'flag', 'Just finished', '--role-evaluation')), finished),
  };

  root.replaceChildren(
    el(
      'div',
      { class: 'page' },
      head,
      sections.live,
      el('section', { 'aria-label': 'Matrices in motion', class: 'section' }, titled('h2', 'grid', 'Matrices in motion', '--series-3'), motion),
      el('div', { class: 'grid two' }, sections.attention, sections.finished),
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
      live.replaceChildren(
        emptyState({
          title: 'No run is open',
          body: 'A run appears here while it trains, is paused or is finishing.',
          glyph: 'play',
          actions: [nextStep('Start training', '#/ops/train'), nextStep('See every run', '#/runs', { kind: 'secondary', live: false })].filter(Boolean),
        }),
      );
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

    if (changed('pulse', [now?.counts, rows.length, matrices.map((plan) => [plan.finished, plan.total]), items.length + store.length, done.length])) {
      head.replaceChildren(pulse(now, { attention: items.length + store.length, finished: done.length, sections }));
    }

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
