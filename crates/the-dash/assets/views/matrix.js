// Matrix: one plan. Rows are folds, named by the held-out subject; columns are the plan's arms side by side, each in
// its own series style. A cell is the kit's matrix cell (one dot per seed, the fill saying whether every seed, some or
// none clears its strongest floor) with the strongest floor as a tick on the same strip; a cell whose runs are not all
// finished shows their states and no number. The right-hand column gives each fold's floors. The bottom row is
// Verdict's own leave-one-subject-out summary per arm and seed, as the API sends it: the page computes no summary.

import { badge, provenanceChip, roleChip, sourceKey } from '../parts/chips.js';
import { count, el, emptyState, fixed, isNumber, short, svg } from '../parts/dom.js';
import { largestMargin, matrixCell, matrixKey } from '../parts/matrix.js';
import { floorWords, marginOver, metricName } from '../parts/scorebar.js';
import { SERIES_STYLE, swatch } from '../parts/series.js';
import { dataTable, tableSwitch } from '../parts/table.js';
import { METRICS, nextStep } from './common.js';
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

/** One cell: the kit's cell of these seeds, with each distinct strongest floor drawn as a tick on its strip. */
function cell(seeds, range, scale, context) {
  const finished = seeds.length > 0 && seeds.every((seed) => seed.state === 'finished');

  // A cell whose runs are not all finished shows their states and no number.
  const shown = finished ? seeds : seeds.map((seed) => ({ ...seed, metric: null, source: null }));
  const node = matrixCell(shown, {
    range,
    scale,
    onOpen: (opened) => {
      const runs = opened.map((seed) => seed.run);
      context.navigate(runs.length === 1 ? `#/run/${encodeURIComponent(runs[0])}` : `#/compare?runs=${runs.slice(0, 8).map(encodeURIComponent).join(',')}`);
    },
  });
  const strip = node.querySelector('svg.mx-seeds');

  if (strip) {
    const [low, high] = range;
    const floors = new Map();

    for (const seed of shown) {
      const { strongest } = marginOver(seed.metric);

      if (strongest) {
        floors.set(`${floorWords(strongest.floor)} ${strongest.value}`, strongest);
      }
    }

    for (const strongest of floors.values()) {
      const x = `${(((Math.min(high, Math.max(low, strongest.value)) - low) / Math.max(high - low, 1e-12)) * 100).toFixed(2)}%`;
      strip.prepend(svg('line', { class: 'mark-floor', x1: x, x2: x, y1: 1, y2: 13 }, svg('title', { text: `strongest floor: ${floorWords(strongest.floor)} ${fixed(strongest.value)}` })));
    }
  }

  return node;
}

/** Each fold's floors, read from its cells' metrics: each floor's words and value, once. */
function foldFloors(cells) {
  const floors = new Map();
  let chance = null;

  for (const entry of cells) {
    if (!entry.metric) {
      continue;
    }

    chance ??= entry.metric.chance;

    for (const outcome of entry.metric.floors ?? []) {
      floors.set(`${floorWords(outcome.floor)} ${fixed(outcome.value)}`, outcome);
    }
  }

  if (floors.size === 0) {
    return el('span', { class: 'muted', text: 'floors not known yet' });
  }

  return el('div', { class: 'stack', style: { ...FILL, gap: '2px', 'font-size': '12px' } }, el('span', { class: 'muted', text: `chance ${fixed(chance)}` }), [...floors.keys()].map((words) => el('span', { text: words })));
}

/** Verdict's summary for one arm: one line per seed, in its words and numbers. */
function summaryCell(groups, metric) {
  if (groups.length === 0) {
    return el('span', { class: 'muted', text: 'no summary' });
  }

  return el(
    'div',
    { class: 'stack', style: { ...FILL, gap: '6px', 'font-size': '12px' } },
    groups.map((group) => {
      const summary = group.summary;
      const spread = summary?.spreads?.find((entry) => metricName(entry.name).label === metric);
      const missing = group.missing ?? [];
      const lines = [el('b', { text: `seed ${group.seed}` })];

      if (!summary) {
        lines.push(el('span', { class: 'muted', text: 'no fold has a report of this gallery' }));
      } else {
        lines.push(
          spread
            ? el('span', { text: `${metric}: mean ${fixed(spread.mean)}, sd ${fixed(spread.sd)}, range ${fixed(spread.min)} to ${fixed(spread.max)} over ${spread.folds} folds; chance ${fixed(spread.chance)}` })
            : el('span', { class: 'muted', text: `${metric}: not in the summary` }),
          el('span', { text: `top-1 significant in ${summary.top1_significant} of ${summary.folds} folds; above chance in ${summary.top1_above_chance}` }),
        );
      }

      if (missing.length > 0) {
        lines.push(el('span', { class: 'muted', text: `${missing.length} fold${missing.length === 1 ? '' : 's'} missing: ${missing.map((entry) => `${entry.held_out} (${entry.reason})`).join('; ')}` }));
      }

      return el('div', { class: 'stack', style: { ...FILL, gap: '1px' } }, lines);
    }),
  );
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

/** The grid: a header of arms (with "different gallery" between arms scored on other keys), a row per fold, Verdict's row. */
function grid(reply, cells, context) {
  const arms = [...new Set(cells.map((entry) => entry.arm))];
  const folds = [...new Set(cells.map((entry) => entry.held_out))].sort();
  const range = rangeOf(cells.filter((entry) => entry.state === 'finished'));
  const scale = largestMargin(cells.filter((entry) => entry.state === 'finished' && entry.metric));
  const of = (arm, fold) => cells.filter((entry) => entry.arm === arm && entry.held_out === fold).sort((a, b) => a.seed - b.seed);

  // Two arms compare on one fold only when their cells were scored on one gallery key.
  const differs = (left, right) =>
    folds.some((fold) => {
      const keys = (arm) => new Set(of(arm, fold).map((entry) => entry.gallery_key).filter(Boolean));
      const a = keys(left);
      const b = keys(right);
      return a.size > 0 && b.size > 0 && [...a].some((key) => !b.has(key));
    });

  const columns = `max-content repeat(${arms.length}, minmax(120px, 1fr)) minmax(140px, auto)`;
  const groups = reply.summary?.summary?.groups ?? [];

  return el(
    'div',
    { style: { overflow: 'auto' } },
    el(
      'div',
      { role: 'table', 'aria-label': `${reply.experiment} matrix`, style: { display: 'grid', 'grid-template-columns': columns, gap: '6px', 'align-items': 'stretch', 'min-width': 'min-content' } },
      el('span', { role: 'columnheader', class: 'muted', text: 'fold' }),
      arms.map((arm, index) =>
        el(
          'span',
          { role: 'columnheader', class: 'row' },
          swatch(SERIES_STYLE[index % SERIES_STYLE.length]),
          el('b', { text: arm }),
          index > 0 && differs(arms[index - 1], arm) ? badge('warning', 'different gallery', `${arm} was scored on another gallery key than ${arms[index - 1]}: not comparable on one axis`) : null,
        ),
      ),
      el('span', { role: 'columnheader', class: 'muted', text: 'floors of the fold' }),
      folds.flatMap((fold) => [
        el('span', { role: 'rowheader' }, roleChip('held_out', fold)),
        ...arms.map((arm) => cell(of(arm, fold), range, scale, context)),
        foldFloors(cells.filter((entry) => entry.held_out === fold)),
      ]),
      el('span', { role: 'rowheader', class: 'muted', text: 'Verdict' }),
      arms.map((arm) => summaryCell(groups.filter((group) => group.arm === arm), reply.metric)),
      el('span', { class: 'muted', style: { 'font-size': '12px' }, text: reply.summary ? `held-out reports, gallery ${reply.summary.summary.label}` : 'no held-out report yet' }),
    ),
  );
}

/** Mounts the Matrix page. */
export async function mount(root, context) {
  const { api } = context;
  const library = await api.get('library');
  const plans = api.sourcedItems(library.plans, 'plan').kept.sort((a, b) => `${a.experiment}${a.dataset}`.localeCompare(`${b.experiment}${b.dataset}`));
  const controls = el('div', { class: 'row' });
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
        { class: 'row' },
        el('span', { class: 'muted', text: label }),
        el('select', { onchange: (event) => onPick(event.target.value) }, options.map(([value, words]) => el('option', { value, selected: value === current, text: words }))),
      );
    const heldOut = (reply?.labels ?? []).length > 0;

    controls.replaceChildren(
      select(
        'plan',
        plans.map((plan) => [plan.plan, `${plan.experiment} / ${plan.dataset} / ${plan.protocol}: ${plan.arms} arms, ${plan.folds} folds, ${plan.seeds} seeds`]),
        choices.plan,
        (plan) => context.navigate(address(choices, { plan, label: '' })),
      ),
      el(
        'div',
        { class: 'segmented', role: 'group', 'aria-label': 'role' },
        el('button', { type: 'button', 'aria-pressed': String(choices.role !== 'held_out'), text: 'validation', onclick: () => context.navigate(address(choices, { role: '' })) }),
        el('button', {
          type: 'button',
          'aria-pressed': String(choices.role === 'held_out'),
          disabled: !heldOut,
          title: heldOut ? 'each run\'s held-out report' : 'no run of this plan has a held-out report yet',
          text: 'held out',
          onclick: () => context.navigate(address(choices, { role: 'held_out' })),
        }),
      ),
      heldOut ? select('gallery', reply.labels.map((label) => [label, label]), reply.label, (label) => context.navigate(address(choices, { label }))) : null,
      select('metric', METRICS, choices.metric ?? 'rank_percentile', (metric) => context.navigate(address(choices, { metric }))),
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

      const drawing = grid(shown, cells, context);
      const switcher = tableSwitch(drawing, () => matrixTable(cells, reply), `${reply.experiment} matrix`);
      const finished = cells.filter((entry) => entry.state === 'finished').length;
      const unfinished = cells.length - finished;

      body.replaceChildren(
        el(
          'section',
          { class: 'panel', 'aria-label': `${reply.experiment} on ${reply.dataset}` },
          el(
            'header',
            null,
            el(
              'div',
              { class: 'stack', style: { ...FILL, gap: '2px' } },
              el('h2', { text: `${reply.experiment} on ${reply.dataset} (${reply.protocol})` }),
              el('span', { class: 'muted', text: `${reply.metric}, ${reply.role === 'held_out' ? `held out, gallery ${reply.label ?? 'none'}` : 'validation: each run\'s selection metric'} · ${count(finished)} of ${count(cells.length)} runs finished${unfinished ? `, ${unfinished} not yet` : ''}` }),
            ),
            el('div', { class: 'row' }, provenanceChip(reply.plan), switcher.button),
          ),
          switcher.view,
          reply.role === 'validation' && reply.metric !== 'rank percentile' ? el('p', { class: 'muted', text: 'A validation cell shows each run\'s selection metric only; other metrics are in the held-out reports.' }) : null,
          matrixKey(),
          el('p', { class: 'muted', text: 'The tick on each strip is the strongest floor. A plan never pools datasets: another dataset is another plan.' }),
        ),
      );
    } catch (error) {
      drawControls(choices, null);
      body.replaceChildren(el('div', { class: 'empty', role: 'alert' }, el('h2', { text: 'This matrix could not be read' }), el('p', { class: 'mono', text: String(error?.message ?? error) })));
    }
  };

  await show(context.route);

  return { update: (route) => show(route) };
}
