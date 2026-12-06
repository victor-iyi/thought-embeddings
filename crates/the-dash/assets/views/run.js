// Run: one run's header (state, coordinates as chips, id, device, timing, control, a banner per caveat) and its nine
// tabs, each drawn by its own module under `run/`: Overview (six panels, each titled with the question it answers),
// Curves, Scores, Properties and Probes (the lens report), System, Checkpoints, Recipe and Log. The run's lines arrive on the tab's one stream; a scalars line
// grows the curves in place, and any other line redraws only what reads its kind: the header for its caveats, the tab
// when it reads that kind (the Overview, panel by panel). The report is read again once the run finishes. When a later
// attempt resumes the run, the run is read again, so what that attempt does again is drawn as a ghost with no reload.
// Held-out numbers appear only in the report's bars, never on a curve.

import { roleChip, stateChip } from '../parts/chips.js';
import { el, icon } from '../parts/dom.js';
import { PX, SETTLE_MS, newestCounting, rereadDue, scoreRow, selectionTrail } from './common.js';
import { CHECKPOINTS_READS, STATES_CHANGE, checkpoints } from './run/checkpoints.js';
import { curves } from './run/curves.js';
import { preferredMetric } from './run/data.js';
import { HEADER_READS, header } from './run/header.js';
import { adoptTabStyles } from './run/kit.js';
import { LOGGED, log } from './run/log.js';
import { OVERVIEW_READS, overview } from './run/overview.js';
import { PROBES_READS, probes } from './run/probes.js';
import { PROPERTIES_READS, properties } from './run/properties.js';
import { RECIPE_READS, recipeTab } from './run/recipe.js';
import { SCORES_READS, scores } from './run/scores.js';
import { SYSTEM_READS, system } from './run/system.js';

/** The tabs, in order: route part, label and icon. */
const TABS = [
  ['overview', 'Overview', 'compass'],
  ['curves', 'Curves', 'trend'],
  ['scores', 'Scores', 'target'],
  ['properties', 'Properties', 'shield'],
  ['probes', 'Probes', 'flask'],
  ['system', 'System', 'chip'],
  ['checkpoints', 'Checkpoints', 'layers'],
  ['recipe', 'Recipe', 'sliders'],
  ['log', 'Log', 'list'],
];

/** The line kinds the page reads besides scalars and scores: what the tabs, the Log and the banners show. */
const KINDS = ['open', 'phase', 'state', 'sealed', 'control', 'resume', 'frozen', 'warn', 'note', 'end', 'selection'];

/** The kinds that change which metric a selection line names: a score, a selection, and the recipe's rule. */
const TRAIL_KINDS = new Set(['score', 'selection', 'open']);

/** Each tab's drawing function. */
const DRAW = { overview, curves, scores, properties, probes, system, checkpoints, recipe: recipeTab, log };

/** The kinds of line each tab reads, besides scalars; a line of another kind leaves the tab as it is. */
const READS = { overview: OVERVIEW_READS, curves: new Set(), scores: SCORES_READS, properties: PROPERTIES_READS, probes: PROBES_READS, system: SYSTEM_READS, checkpoints: CHECKPOINTS_READS, recipe: RECIPE_READS, log: LOGGED };

/** The run's held-out report, or `null` while none is written (the API answers 404). */
async function readReport(api, key) {
  try {
    const reply = await api.get(`runs/${key}/report`);

    return reply ? api.sourced(reply, 'held-out report') : null;
  } catch (error) {
    if (error?.status === 404) {
      return null;
    }

    throw error;
  }
}

/** Reads everything every tab shares: the run, its journal lines but scalars, its cards, its report, its loss. */
async function load(id, context) {
  const { api } = context;
  const reply = await api.get(`runs/${encodeURIComponent(id)}`);
  const row = api.sourced(reply.run, 'run row');
  const key = encodeURIComponent(row.key);
  const events = [];

  const pages = async () => {
    let after = null;

    do {
      const page = await api.get(`runs/${key}/events?kinds=${KINDS.join(',')}${after === null ? '' : `&after=${after}`}`);
      events.push(...api.sourcedItems(page.lines, 'event line').kept);
      after = page.next ?? null;
    } while (after !== null);
  };
  const [, cardsReply, report, loss] = await Promise.all([pages(), api.get(`runs/${key}/cards`), readReport(api, key), api.get(`runs/${key}/series?names=loss/total&x=units&px=${PX}`)]);

  const data = {
    reply,
    row,
    events,
    cards: api.sourcedItems(cardsReply.cards, 'score').kept,
    report,
    open: reply.open ? api.sourced(reply.open, 'open file').json : null,
    card: reply.card ? api.sourced(reply.card, 'record card').json : null,
    // The states the run published, as the run's reply listed them; `rows` is `null` once a line changed them.
    states: { rows: reply.states },
    names: loss.names ?? [],
    trail: [],
    seqs: null,
    attempt: row.attempt ?? 0,
    settle: 0,
    readAt: Date.now(),
  };

  // The lines read here that still count; the stream may send them again when it starts carrying the run, and each is
  // kept once. A lost line's `seq` comes again in the attempt that did its work again.
  data.seqs = new Set([...data.events, ...data.cards].filter((entry) => !entry.lost).map((entry) => entry.seq));

  loss.series = { 'loss/total': api.sourcedItems(loss.series?.['loss/total'], 'series point').kept };
  context.columns.of(row.key).fill(loss);
  data.trail = selectionTrail(data.cards, events, preferredMetric(data));

  return data;
}

/** Mounts the Run page. */
export async function mount(root, context) {
  adoptTabStyles();

  const view = { id: null, tab: 'overview', data: null, drawn: null, frame: 0, pending: new Set(), kinds: new Set(), axis: 'units', metric: null };
  const head = el('div');
  const tabs = el('div', { class: 'tabs', role: 'group', 'aria-label': 'Run tabs' });
  const body = el('div', { class: 'stack' });
  root.replaceChildren(el('div', { class: 'page' }, el('div', { class: 'stack' }, head, tabs), body));

  /** Draws the tab buttons. */
  const drawTabs = () => {
    tabs.replaceChildren(
      ...TABS.map(([name, label, glyph]) =>
        el('button', { type: 'button', 'aria-pressed': String(name === view.tab), onclick: () => context.navigate(`#/run/${encodeURIComponent(view.id)}/${name}`) }, icon(glyph), label),
      ),
    );

    // On a phone the tabs scroll sideways: keep the current one in view.
    const current = tabs.querySelector('[aria-pressed="true"]');

    if (current) {
      tabs.scrollLeft = Math.max(0, current.offsetLeft + current.offsetWidth - tabs.clientWidth + 24);
    }
  };

  /** Draws the current tab, destroying the curves of the one before. */
  const drawTab = async () => {
    const tab = view.tab;
    const drawn = await DRAW[tab](view.data, context, { axis: view.axis, metric: view.metric, readings: view.readings, redraw: (change) => redraw(change) });

    if (tab !== view.tab) {
      drawn.panels.forEach((curve) => curve.destroy());
      return;
    }

    view.drawn?.panels.forEach((curve) => curve.destroy());
    view.drawn = drawn;
    body.replaceChildren(drawn.element);
  };

  /** Redraws the tab with a changed control (the x axis, the metric, the gallery-only readings). */
  const redraw = (change) => {
    Object.assign(view, change);
    drawTab().catch(failed);
  };

  /** Shows why the page could not draw. */
  const failed = (error) => {
    console.error(error);
    body.replaceChildren(el('div', { class: 'empty', role: 'alert' }, el('h2', { text: 'This run could not be read' }), el('p', { class: 'mono', text: String(error?.message ?? error) })));
  };

  /** Opens the run and tab a route names. */
  const show = async (route) => {
    const id = route.parts[0];
    view.tab = TABS.some(([name]) => name === route.parts[1]) ? route.parts[1] : 'overview';

    if (!id) {
      body.replaceChildren(el('div', { class: 'empty', text: 'Open a run from the Runs page.' }));
      return;
    }

    // A planned run has no journal for the API to open: its row is all there is.
    const planned = [...context.stream.runs.values()].find((row) => row.key === id || row.id === id || row.key.startsWith(id));

    if (planned?.state === 'pending') {
      view.id = null;
      head.replaceChildren(el('div', { class: 'row' }, stateChip(planned.state), el('h2', { text: planned.name }), el('span', { class: 'muted', text: `${planned.experiment} / ${planned.arm} / ${planned.dataset} / seed ${planned.seed}` }), roleChip('held_out', planned.held_out)));
      tabs.replaceChildren();
      body.replaceChildren(el('div', { class: 'empty', text: 'This run is planned and not started: it has no journal yet.' }));
      return;
    }

    try {
      if (id !== view.id) {
        view.id = id;
        view.data = null;
        body.replaceChildren(el('p', { class: 'muted', text: 'Reading the run…' }));
        view.data = await load(id, context);

        // The stream carries the run on from the newest line read here, so what it sends first is only what came since.
        const newest = [...view.data.seqs].reduce((most, seq) => Math.max(most, seq), -1);
        context.stream.watch([view.data.row.key], newest >= 0 ? new Map([[view.data.row.key, newest]]) : new Map());
      }

      context.setTitle(`Run ${view.data.row.name}`);
      head.replaceChildren(header(view.data, context));
      drawTabs();
      await drawTab();
    } catch (error) {
      view.id = view.data ? view.id : null;
      failed(error);
    }
  };

  /**
   * Applies what changed since the last frame: new curve points in place; the header when the row or a line it reads
   * changed; the tab only for the kinds it reads, panel by panel where it can, so no request is made again for a line
   * that changes nothing it shows.
   */
  const flush = () => {
    const { pending, kinds } = view;
    view.pending = new Set();
    view.kinds = new Set();

    // A stream message can land before the run has been read; the first draw after the read shows it all.
    if (!view.data) {
      return;
    }

    if (pending.has('scalars')) {
      view.drawn?.panels.forEach((curve) => curve.update({}));
    }

    if (pending.has('row') || [...kinds].some((kind) => HEADER_READS.has(kind))) {
      head.replaceChildren(header(view.data, context));
    }

    const touched = new Set([...kinds].filter((kind) => READS[view.tab].has(kind)));

    if (touched.size > 0) {
      if (view.drawn?.onLines) {
        view.drawn.onLines(touched);
      } else {
        drawTab().catch(failed);
      }
    }

    if (pending.has('row')) {
      view.drawn?.onRow?.();
    }
  };

  const schedule = (what) => {
    view.pending.add(what);
    cancelAnimationFrame(view.frame);
    view.frame = requestAnimationFrame(flush);
  };

  /**
   * Reads the held-out report again while the page has none: the run writes it after its `end` line and its record,
   * so it is asked for on `end` and on each change of the row once the run is finished. A request asked for while one
   * is out is made again when that one answers with no report.
   */
  const refreshReport = () => {
    const data = view.data;

    if (!data || data.report) {
      return;
    }

    if (data.reportReading) {
      data.reportAgain = true;
      return;
    }

    data.reportReading = true;
    data.reportAgain = false;

    readReport(context.api, encodeURIComponent(data.row.key))
      .then((report) => {
        if (report && view.data === data) {
          data.report = report;
          view.kinds.add('report');
          schedule('lines');
        }
      })
      .catch((error) => console.warn(`the held-out report of ${data.row.name} did not read`, error))
      .finally(() => {
        data.reportReading = false;

        if (data.reportAgain) {
          refreshReport();
        }
      });
  };

  /** A line of this run from the stream: kept with the page's lines, and the tab told of its kind. */
  const onLine = (event) => {
    const message = event.detail;
    const data = view.data;

    if (!data || message.run !== data.row.key || !message.line || data.seqs.has(message.seq)) {
      return;
    }

    data.seqs.add(message.seq);

    const kind = message.line.k;

    if (kind === 'scalars') {
      schedule('scalars');
      return;
    }

    // Counters, episodes and any other kind the page does not show are left to the stream.
    if (kind !== 'score' && !KINDS.includes(kind)) {
      return;
    }

    const entry = { seq: message.seq, lost: false, source: message.source, line: message.line };

    if (kind === 'score') {
      data.cards.push(scoreRow(entry));
    } else {
      data.events.push(entry);
    }

    if (TRAIL_KINDS.has(kind)) {
      data.trail = selectionTrail(data.cards, data.events, preferredMetric(data));
    }

    if (STATES_CHANGE.has(kind)) {
      data.states = { rows: null };
    }

    view.kinds.add(kind);
    schedule('lines');

    if (kind === 'end') {
      refreshReport();
    }
  };

  /**
   * Reads the run again once a later attempt resumed it, so its lines, its scores and the work done again (a ghost on
   * the curves) are as the server reads them now, and carries the stream on from the newest line that still counts.
   * `rounds` reads in all, on changes of the row at least {@link SETTLE_MS} apart: a second read finds what the
   * server's tail read after the first.
   */
  const reread = async (rounds) => {
    const data = view.data;

    if (!data || data.rereading) {
      return;
    }

    data.rereading = true;

    try {
      context.columns.drop(data.row.key);
      const fresh = await load(data.row.key, context);

      if (view.data !== data) {
        return;
      }

      fresh.settle = rounds - 1;
      view.data = fresh;
      const newest = newestCounting([...fresh.events, ...fresh.cards], context.columns.of(fresh.row.key).seq);
      context.stream.rewind([[fresh.row.key, newest]]);
      head.replaceChildren(header(fresh, context));
      await drawTab();
    } catch (error) {
      console.warn(`${data.row.name} did not read again after its resume`, error);
    } finally {
      data.rereading = false;
    }
  };

  /** A change of this run's row from the stream. */
  const onRuns = (event) => {
    const data = view.data;
    const row = data && event.detail.changed.find((changed) => changed.key === data.row.key);

    if (row) {
      data.row = row;
      schedule('row');

      const attempt = row.attempt ?? 0;

      if (rereadDue(data, attempt)) {
        const resumed = attempt > data.attempt;
        data.attempt = Math.max(data.attempt, attempt);
        reread(resumed ? 2 : data.settle);
      }

      if (row.state === 'finished') {
        refreshReport();
      }
    }
  };

  context.stream.addEventListener('line', onLine);
  context.stream.addEventListener('runs', onRuns);
  await show(context.route);

  return {
    update: (route) => show(route),
    unmount() {
      cancelAnimationFrame(view.frame);
      context.stream.removeEventListener('line', onLine);
      context.stream.removeEventListener('runs', onRuns);
      view.drawn?.panels.forEach((curve) => curve.destroy());
    },
  };
}
