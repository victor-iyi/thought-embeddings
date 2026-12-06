// Matrix: one plan, every run of it. A head names the plan, its basis and how many runs are done. The heat matrix
// puts folds (named by the held-out subject) against arms, each cell shaded across its seeds on one scale with the
// fold's strongest floor beside it; a cell whose runs are not all finished shows their states and no number. Under it,
// the run mosaic (every run in its state), each arm's seeds on one axis with chance, and Verdict's own
// leave-one-subject-out summary per arm and seed, as the API sends it: the page computes no summary.

import { provenanceChip, sourceKey } from '../parts/chips.js';
import { count, el, emptyState, fixed, icon, isNumber, notice, short, svg, titled } from '../parts/dom.js';
import { floorWords, marginOver } from '../parts/scorebar.js';
import { dataTable, tableSwitch } from '../parts/table.js';
import { METRICS, nextStep } from './common.js';
import { forestPlot, slopeChart } from './matrix/compare.js';
import { armStrips, heatMatrix, runMosaic } from './matrix/heat.js';
import { adoptMatrixStyles } from './matrix/style.js';
import { FILL } from './runs.js';

/** The cells of a matrix reply that may be drawn: every cell with a metric has its source; the others carry a state. */
function drawable(cells, api) {
  const scored = api.sourcedItems(
    (cells ?? []).filter((cell) => cell.metric !== null && cell.metric !== undefined),
    'matrix cell',
  ).kept;

  return [...scored, ...(cells ?? []).filter((cell) => cell.metric === null || cell.metric === undefined)];
}

/** The strip's range: every known value and strongest floor, with a margin, inside the metric's own [0, 1]. */
function rangeOf(cells) {
  const values = cells.flatMap((cell) => [cell.metric?.value, marginOver(cell.metric).strongest?.value]).filter(isNumber);

  if (values.length === 0) {
    return [0, 1];
  }

  const low = Math.min(...values);
  const high = Math.max(...values);
  const pad = Math.max((high - low) * 0.1, 0.01);

  return [Math.max(0, low - pad), Math.min(1, high + pad)];
}

/** Why a run's row of the table has no number, in words that name the cause. */
function missingWords(entry, reply) {
  if (entry.state !== 'finished') {
    return 'not finished';
  }

  return reply.role === 'held_out'
    ? `no ${reply.metric} in its held-out report`
    : `${reply.metric} not scored on validation: the run selects on another metric, or recorded no selection`;
}

/** The table behind the matrix: one row per run, with its state, value, interval, strongest floor and margin. */
function matrixTable(cells, reply) {
  return dataTable({
    caption: `${reply.experiment} on ${reply.dataset}: ${reply.metric}, ${reply.role.replace('_', ' ')}`,
    columns: [
      { key: 'arm', label: 'arm', numeric: false },
      { key: 'held_out', label: 'held out', numeric: false },
      { key: 'seed', label: 'seed', numeric: false },
      { key: 'state', label: 'state', numeric: false },
      { key: 'value', label: 'value', numeric: false },
      { key: 'interval', label: 'interval', numeric: false },
      { key: 'floor', label: 'strongest floor', numeric: false },
      { key: 'verdict', label: 'margin', numeric: false },
      { key: 'gallery', label: 'gallery key', numeric: false },
      { key: 'source', label: 'source', numeric: false, format: (value) => (value ? provenanceChip(value) : 'no source') },
    ],
    rows: cells.map((entry) => {
      const { strongest, margin, cleared } = marginOver(entry.metric);
      const known = entry.metric && entry.state === 'finished';

      return {
        arm: entry.arm,
        held_out: entry.held_out,
        seed: String(entry.seed),
        state: entry.state,
        value: known ? fixed(entry.metric.value) : missingWords(entry, reply),
        interval: known ? `[${fixed(entry.metric.ci?.low)}, ${fixed(entry.metric.ci?.high)}]` : '',
        floor: known && strongest ? `${floorWords(strongest.floor)} ${fixed(strongest.value)}` : '',
        verdict: known && strongest ? `${fixed(margin)}, ${cleared ? 'cleared' : 'not cleared'}` : '',
        gallery: entry.gallery_key ? short(entry.gallery_key) : '',
        source: known ? sourceKey(entry.source) : null,
      };
    }),
  });
}

/** Arms scored on another gallery key than the arm before them on some fold: not comparable on one axis. */
function galleryBreaks(cells) {
  const arms = [...new Set(cells.map((entry) => entry.arm))];
  const folds = [...new Set(cells.map((entry) => entry.held_out))];
  const keys = (arm, fold) => new Set(cells.filter((entry) => entry.arm === arm && entry.held_out === fold).map((entry) => entry.gallery_key).filter(Boolean));

  return arms.slice(1).filter((arm, index) =>
    folds.some((fold) => {
      const a = keys(arms[index], fold);
      const b = keys(arm, fold);

      return a.size > 0 && b.size > 0 && [...a].some((key) => !b.has(key));
    }),
  ).map((arm) => [arms[arms.indexOf(arm) - 1], arm]);
}

/** A ring of `done` of `total`, with its words. */
function ring(done, total) {
  const r = 14;
  const length = 2 * Math.PI * r;

  return svg(
    'svg',
    { class: 'mh-ring', viewBox: '0 0 34 34', 'aria-hidden': 'true' },
    svg('circle', { class: 'mh-ring-track', cx: 17, cy: 17, r }),
    svg('circle', { class: 'mh-ring-done', cx: 17, cy: 17, r, 'stroke-dasharray': `${(length * done) / Math.max(total, 1)} ${length}` }),
  );
}

/** The head: the plan, its basis as chips, and tiles for its runs, folds, arms and seeds. */
function head(reply, cells, switcher) {
  const finished = cells.filter((entry) => entry.state === 'finished').length;
  const chance = cells.find((entry) => isNumber(entry.metric?.chance))?.metric.chance;
  const tile = (value, words, extra) => el('div', { class: 'mh-tile' }, extra ?? null, el('b', { text: value }), el('span', { text: words }));
  const distinct = (key) => new Set(cells.map((entry) => entry[key])).size;
  const basis = [
    ['metric', reply.metric],
    ['scored on', reply.role === 'held_out' ? `held out, gallery ${reply.label ?? 'none'}` : "validation: each run's selection metric"],
    ['protocol', reply.protocol],
    isNumber(chance) ? ['chance', fixed(chance)] : null,
  ].filter(Boolean);

  return el(
    'section',
    { class: 'mh-head-panel', 'aria-label': `${reply.experiment} on ${reply.dataset}` },
    el(
      'div',
      { class: 'mh-title' },
      el('h2', { text: `${reply.experiment} on ${reply.dataset}` }),
      el('div', { class: 'mh-basis' }, basis.map(([label, value]) => el('span', null, `${label} `, el('b', { text: value })))),
      el('div', { class: 'row' }, provenanceChip(reply.plan), switcher.button),
    ),
    el(
      'div',
      { class: 'mh-tiles' },
      tile(`${count(finished)}/${count(cells.length)}`, 'runs finished', ring(finished, cells.length)),
      tile(count(distinct('held_out')), 'folds'),
      tile(count(distinct('arm')), 'arms'),
      tile(count(distinct('seed')), 'seeds'),
    ),
  );
}

/** A panel with an icon badge, a title, a line of what it shows, and its body. */
function panel(glyph, tone, title, words, ...body) {
  return el('section', { class: 'panel', 'aria-label': title }, el('header', null, titled('h2', glyph, title, tone), el('span', { class: 'muted small', text: words })), ...body);
}

/** The scale every drawing of the page shares: the finished cells' range and chance. */
function scaleOf(cells) {
  const finished = cells.filter((entry) => entry.state === 'finished');

  return { range: rangeOf(finished), chance: finished.find((entry) => isNumber(entry.metric?.chance))?.metric.chance };
}

/** The heat matrix, with a warning above it when two arms were scored on different gallery keys. */
function drawing(cells, context) {
  const { range, chance } = scaleOf(cells);
  const breaks = galleryBreaks(cells);
  const open = (seeds) => {
    const runs = seeds.map((seed) => seed.run);
    context.navigate(runs.length === 1 ? `#/run/${encodeURIComponent(runs[0])}` : `#/compare?runs=${runs.slice(0, 8).map(encodeURIComponent).join(',')}`);
  };

  return el(
    'div',
    { class: 'stack' },
    breaks.length > 0
      ? notice(breaks.map(([left, right]) => `${right} was scored on another gallery key than ${left}`).join('; ') + ': those arms are not comparable on one axis.', { tone: 'warning', title: 'Different galleries.' })
      : null,
    heatMatrix(cells, range, chance, open),
  );
}

/** The arms compared: the slope chart (or, for one arm, its strip) beside Verdict's forest plot. */
function comparison(reply, cells) {
  const { range, chance } = scaleOf(cells);
  const arms = [...new Set(cells.map((entry) => entry.arm))];
  const groups = reply.summary?.summary?.groups ?? [];

  return el(
    'div',
    { class: 'mc-pair' },
    el('div', { class: 'mc-card' }, el('h3', { class: 'mc-title' }, icon('trend'), 'Fold by fold'), arms.length > 1 ? slopeChart(cells, range, chance) : armStrips(cells, range, chance)),
    el(
      'div',
      { class: 'mc-card' },
      el('h3', { class: 'mc-title' }, icon('scale'), 'Verdict', el('span', { class: 'mc-sub', text: reply.summary ? `leave one subject out · gallery ${reply.summary.summary.label}` : 'held-out reports only' })),
      forestPlot(groups, arms, reply.metric),
    ),
  );
}

/** Mounts the Matrix page. */
export async function mount(root, context) {
  adoptMatrixStyles();

  const { api } = context;
  const library = await api.get('library');
  const plans = api.sourcedItems(library.plans, 'plan').kept.sort((a, b) => `${a.experiment}${a.dataset}`.localeCompare(`${b.experiment}${b.dataset}`));
  const controls = el('div', { class: 'stack tight' });
  const body = el('div', { class: 'stack', style: FILL });
  root.replaceChildren(el('div', { class: 'stack', style: FILL }, controls, body));

  /** The address of the matrix with `change` applied to the current choices. */
  const address = (choices, change) => {
    const next = { ...choices, ...change };
    const query = new URLSearchParams(Object.entries(next).filter(([, value]) => value));

    return `#/matrix?${query.toString()}`;
  };

  /** Draws the switches: the plan, the role, the gallery and the metric. */
  const drawControls = (choices, reply) => {
    const select = (label, options, current, onPick) =>
      el(
        'label',
        { class: 'mh-select' },
        el('span', null, icon(label === 'gallery' ? 'image' : 'ruler'), label),
        el('select', { onchange: (event) => onPick(event.target.value) }, options.map(([value, words]) => el('option', { value, selected: value === current, text: words }))),
      );
    const heldOut = (reply?.labels ?? []).length > 0;

    // Each plan is a card: its names, its shape (arms by folds by seeds, as dots) and how many of its runs exist.
    const planCard = (plan) =>
      el(
        'button',
        {
          type: 'button',
          class: 'mh-plan',
          'aria-pressed': String(plan.plan === choices.plan),
          title: `${plan.experiment} / ${plan.dataset} / ${plan.protocol}: ${plan.arms} arms, ${plan.folds} folds, ${plan.seeds} seeds; ${plan.runs} runs`,
          onclick: () => context.navigate(address(choices, { plan: plan.plan, label: '' })),
        },
        el('span', { class: 'mh-plan-name' }, el('b', { text: plan.experiment }), el('span', { text: `${plan.dataset} · ${plan.protocol}` })),
        el('span', { class: 'mh-plan-shape', 'aria-hidden': 'true', style: { 'grid-template-columns': `repeat(${Math.min(plan.folds, 12)}, 6px)` } }, Array.from({ length: Math.min(plan.arms, 6) * Math.min(plan.folds, 12) }, () => el('i'))),
        el('span', { class: 'mh-plan-meta', text: `${plan.arms}×${plan.folds}×${plan.seeds} · ${plan.runs} runs` }),
      );

    controls.replaceChildren(
      el('div', { class: 'mh-plans', role: 'group', 'aria-label': 'Plan' }, plans.map(planCard)),
      el(
        'div',
        { class: 'mh-controls' },
        el(
          'div',
          { class: 'segmented', role: 'group', 'aria-label': 'role' },
          el('button', { type: 'button', 'aria-pressed': String(choices.role !== 'held_out'), title: "each run's selection metric", onclick: () => context.navigate(address(choices, { role: '' })) }, icon('check'), 'validation'),
          el('button', {
            type: 'button',
            'aria-pressed': String(choices.role === 'held_out'),
            disabled: !heldOut,
            title: heldOut ? "each run's held-out report" : 'no run of this plan has a held-out report yet',
            onclick: () => context.navigate(address(choices, { role: 'held_out' })),
          }, icon('lock'), 'held out'),
        ),
        heldOut ? select('gallery', reply.labels.map((label) => [label, label]), reply.label, (label) => context.navigate(address(choices, { label }))) : null,
        select('metric', METRICS, choices.metric || 'rank_percentile', (metric) => context.navigate(address(choices, { metric }))),
      ),
    );
  };

  /** Shows the matrix the route names. */
  const show = async (route) => {
    const query = route.query;
    const choices = {
      plan: query.get('plan') ?? plans.find((plan) => plan.runs > 0)?.plan ?? '',
      role: query.get('role') === 'held_out' ? 'held_out' : '',
      label: query.get('label') ?? '',
      metric: query.get('metric') ?? '',
    };

    if (!choices.plan) {
      drawControls(choices, null);
      body.replaceChildren(
        emptyState({
          title: 'No plan yet',
          body: 'A matrix is the runs of one plan: arms by folds and seeds. `the train plan` or `the train matrix` writes one, or start one from Operate.',
          actions: [nextStep('Plan a matrix', '#/ops/train')].filter(Boolean),
        }),
      );
      return;
    }

    try {
      const params = new URLSearchParams({ plan: choices.plan, metric: choices.metric || 'rank_percentile', role: choices.role || 'validation' });

      if (choices.label) {
        params.set('label', choices.label);
      }

      const reply = await api.get(`matrix?${params.toString()}`);
      const cells = drawable(reply.cells, api);
      const summary = reply.summary ? api.sourced(reply.summary, 'summary row') : null;
      const shown = { ...reply, summary };

      drawControls(choices, reply);
      context.setTitle(`Matrix: ${reply.experiment} / ${reply.dataset}`);

      const switcher = tableSwitch(drawing(cells, context), () => matrixTable(cells, reply), `${reply.experiment} matrix`);

      body.replaceChildren(
        head(reply, cells, switcher),
        panel(
          'grid',
          '--role-model',
          'Folds × arms',
          'a cell opens its runs',
          switcher.view,
          reply.role === 'validation' && reply.metric !== 'rank percentile' ? el('p', { class: 'muted small', text: "A validation cell shows each run's selection metric only." }) : null,
        ),
        panel('scale', '--series-3', 'Arms compared', 'one axis for all', comparison(shown, cells)),
        panel('list', '--role-evaluation', 'Runs', 'a square opens its run', runMosaic(cells, context.navigate)),
      );
    } catch (error) {
      drawControls(choices, null);
      body.replaceChildren(el('div', { class: 'empty', role: 'alert' }, el('h2', { text: 'This matrix could not be read' }), el('p', { class: 'mono', text: String(error?.message ?? error) })));
    }
  };

  await show(context.route);

  return { update: (route) => show(route) };
}
