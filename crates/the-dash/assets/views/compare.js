// Compare: two to eight runs, each in its own series style on every panel. What differs is the API's recipe
// difference; the scores are full score bars, one group per gallery key, and runs on another key are said to be not
// comparable and drawn apart. Where two runs share a key, the paired interval of their per-query difference is
// Verdict's, from the API, against the first run of the same key. Seed spread is shown as each arm's seeds on one
// strip, never as a bar of a difference, and the curves overlay the runs with a shared cursor.

import { badge, provenanceChip, sourceKey, stateChip } from '../parts/chips.js';
import { curvePanel } from '../parts/curve.js';
import { count, el, fixed, isNumber, short } from '../parts/dom.js';
import { matrixCell } from '../parts/matrix.js';
import { metricName, scoreBar } from '../parts/scorebar.js';
import { SERIES_STYLE, swatch } from '../parts/series.js';
import { dataTable, tableSwitch } from '../parts/table.js';
import { METRICS, PX, written } from './common.js';
import { RUNS, picker } from './compare/picker.js';
import { spaces } from './compare/space.js';
import { FILL, coordinates } from './runs.js';

/** The rows of the runs named, from the stream's list, or read one by one when the list lacks them. */
async function rowsOf(ids, context) {
  const runs = [...context.stream.runs.values()];

  return Promise.all(
    ids.map(async (id) => {
      const known = context.stream.runs.get(id) ?? runs.find((row) => row.id === id || row.key.startsWith(id));

      if (known) {
        return known;
      }

      const reply = await context.api.get(`runs/${encodeURIComponent(id)}`);

      return context.api.sourced(reply.run, 'run row');
    }),
  );
}

/** "What differs": one row per recipe path that differs, one column per run, from the API's diff. */
async function differs(rows, context) {
  const reply = await context.api.get(`diff?runs=${rows.map((row) => encodeURIComponent(row.key)).join(',')}`);
  context.api.sourcedItems(reply.runs, 'compared run');

  if ((reply.rows ?? []).length === 0) {
    return el('p', { text: 'The recipes are the same at every path.' });
  }

  return dataTable({
    caption: 'Recipe paths that differ; nothing equal is shown',
    columns: [{ key: 'path', label: 'path', numeric: false }, ...rows.map((row, index) => ({ key: `r${index}`, label: `${index + 1}. ${row.arm} s${row.seed}`, numeric: false }))],
    rows: reply.rows.map((entry) => Object.fromEntries([['path', entry.path], ...entry.values.map((value, index) => [`r${index}`, written(value)])])),
  });
}

/** Each run's card of each label for the role: the newest validation card, or the held-out report's. */
async function cardsOf(rows, role, context) {
  return Promise.all(
    rows.map(async (row) => {
      const key = encodeURIComponent(row.key);
      const found = new Map();

      if (role === 'held_out') {
        const report = context.api.sourced(await context.api.get(`runs/${key}/report`), 'held-out report');

        for (const [label, sent] of Object.entries(report.cards ?? {})) {
          found.set(label, { card: sent.card, source: sent.source, scorecard: sent.scorecard });
        }
      } else {
        const reply = await context.api.get(`runs/${key}/cards?purpose=selection`);

        for (const entry of context.api.sourcedItems(reply.cards, 'score').kept.filter((score) => !score.lost)) {
          found.set(entry.label, { card: entry.card, source: entry.source, scorecard: entry.scorecard });
        }
      }

      return found;
    }),
  );
}

/**
 * "Scores": the runs' cards of one label on one axis per gallery key. Within a key, each run's paired interval
 * against that key's first run with the metric is Verdict's; runs on another key are said to be not comparable.
 * `cards` is the reply of `cardsOf`, shared with the seed spread.
 */
async function scores(rows, choices, context, cards) {
  const role = choices.role;
  const read = await cards;
  const labels = [...new Set(read.flatMap((found) => [...found.keys()]))].sort();
  const label = labels.includes(choices.label) ? choices.label : labels[0];

  if (!label) {
    return { labels, element: el('p', { class: 'muted', text: role === 'held_out' ? 'No held-out report among these runs.' : 'No validation score among these runs yet.' }) };
  }

  const name = METRICS.find(([value]) => value === choices.metric)?.[1] ?? 'rank percentile';
  const entries = rows.map((row, index) => {
    const found = read[index].get(label);
    const metric = found?.card?.metrics?.find((candidate) => metricName(candidate.name).label === name) ?? null;

    return { row, index, found, metric, key: metric?.basis?.gallery_key ?? null };
  });
  const groups = new Map();
  const references = new Map();

  for (const entry of entries) {
    groups.set(entry.key, [...(groups.get(entry.key) ?? []), entry]);

    // Each gallery key's first run with the metric is what the others of that key are paired against.
    if (entry.key && entry.metric && !references.has(entry.key)) {
      references.set(entry.key, entry);
    }
  }

  const firstKey = references.keys().next().value;
  const pairs = await Promise.all(
    entries.map(async (entry) => {
      const reference = references.get(entry.key);

      if (!entry.metric || !reference || reference === entry) {
        return null;
      }

      const params = new URLSearchParams({ a: entry.row.key, b: reference.row.key, label, metric: choices.metric || 'rank_percentile', role: role === 'held_out' ? 'held_out' : 'validation' });
      const reply = await context.api.get(`pair?${params.toString()}`).catch((error) => ({ comparable: false, reason: String(error?.message ?? error) }));

      return { ...reply, reference };
    }),
  );

  const bar = (entry) => {
    const pair = pairs[entry.index];
    const words = [];

    if (pair?.comparable && pair.difference) {
      const difference = context.api.sourced(pair.difference, 'paired difference');
      const zero = difference.low <= 0 && difference.high >= 0;
      words.push(
        el(
          'p',
          { class: 'row' },
          `${entry.index + 1} minus ${pair.reference.index + 1}, per query, paired: [${fixed(difference.low)}, ${fixed(difference.high)}] at ${Math.round((difference.level ?? 0.95) * 100)}%${zero ? '; the interval holds zero' : ', the interval excludes zero'}`,
          ...(difference.source?.scorecards ?? []).map((key) => provenanceChip(key)),
        ),
      );
    } else if (pair && !pair.comparable) {
      words.push(el('p', { class: 'muted', text: pair.reason }));
    }

    return el(
      'div',
      { class: 'stack', style: { ...FILL, gap: '4px' } },
      el('div', { class: 'row' }, swatch(SERIES_STYLE[entry.index % SERIES_STYLE.length]), el('b', { text: `${entry.index + 1}. ${entry.row.name}` })),
      entry.metric
        ? scoreBar(entry.metric, { source: entry.found.source, scorecard: entry.found.scorecard, role, label: role === 'held_out' ? 'held out, scored once' : 'newest validation card', scratch: entry.row.scratch })
        : el('p', { class: 'muted', text: entry.found ? `its ${label} card has no ${name}` : `no ${label} card` }),
      words,
    );
  };

  const sections = [...groups].map(([key, members]) =>
    el(
      'section',
      { class: 'stack', 'aria-label': `gallery ${key ?? 'unknown'}` },
      el('h3', { text: key ? `gallery key ${short(key)}` : 'no card' }),
      key && key !== firstKey
        ? el('p', { class: 'banner', text: `different galleries: not comparable with run ${references.get(firstKey).index + 1}'s key; drawn apart, never on its axis, and paired only within this key` })
        : null,
      members.map(bar),
    ),
  );

  return { labels, label, element: el('div', { class: 'stack', style: FILL }, sections) };
}

/**
 * "Against seed spread": each arm's seeds on one strip; a difference inside the bands is said to be inside seed
 * spread. `cards` is the reply of `cardsOf`, shared with the scores.
 */
async function spread(rows, choices, context, cards) {
  const arms = new Map();

  for (const row of rows) {
    arms.set(row.arm, [...(arms.get(row.arm) ?? []), row]);
  }

  const folds = new Set(rows.map((row) => `${row.dataset} ${row.held_out}`));

  if (arms.size < 2 || [...arms.values()].some((members) => members.length < 2)) {
    return el('p', { class: 'muted', text: 'Select several seeds of each arm to see the run-to-run spread.' });
  }

  if (folds.size > 1) {
    return el('p', { class: 'muted', text: 'The selection mixes folds or datasets: seeds of one arm are compared within one fold only.' });
  }

  const name = METRICS.find(([value]) => value === choices.metric)?.[1] ?? 'rank percentile';
  const read = await cards;
  const seeds = rows.map((row, index) => {
    const found = read[index].get(choices.label) ?? [...read[index].values()][0];
    const metric = found?.card?.metrics?.find((candidate) => metricName(candidate.name).label === name) ?? null;

    return { arm: row.arm, seed: row.seed, held_out: row.held_out, run: row.key, state: row.state, metric, source: metric ? found.source : null, key: metric?.basis?.gallery_key };
  });

  if (new Set(seeds.map((seed) => seed.key).filter(Boolean)).size > 1) {
    return el('p', { class: 'banner', text: 'different galleries: not comparable; no seed bands are drawn' });
  }

  const values = seeds.flatMap((seed) => [seed.metric?.value, ...(seed.metric?.floors ?? []).map((outcome) => outcome.value)]).filter(isNumber);
  const range = values.length ? [Math.max(0, Math.min(...values) - 0.02), Math.min(1, Math.max(...values) + 0.02)] : [0, 1];
  const bands = [...arms.keys()].map((arm) => {
    const known = seeds.filter((seed) => seed.arm === arm && isNumber(seed.metric?.value)).map((seed) => seed.metric.value);
    return { arm, low: Math.min(...known), high: Math.max(...known), known: known.length };
  });
  const words = [];

  for (let left = 0; left < bands.length; left += 1) {
    for (let right = left + 1; right < bands.length; right += 1) {
      const a = bands[left];
      const b = bands[right];

      if (a.known < 2 || b.known < 2) {
        words.push(`${a.arm} and ${b.arm}: fewer than two known seeds, no spread`);
      } else if (a.low <= b.high && b.low <= a.high) {
        words.push(`${a.arm} and ${b.arm}: inside seed spread (their seeds' ranges overlap)`);
      } else {
        words.push(`${a.arm} and ${b.arm}: apart, beyond the seeds' ranges`);
      }
    }
  }

  return el(
    'div',
    { class: 'stack', style: FILL },
    el(
      'div',
      { class: 'row', style: { 'align-items': 'stretch' } },
      [...arms.keys()].map((arm) => seedStrip(arm, seeds.filter((seed) => seed.arm === arm), range, name)),
    ),
    words.map((text) => el('p', { text })),
  );
}

/** One arm's seeds on the kit's strip, with its "show as table" switch: each seed's value, interval and source. */
function seedStrip(arm, seeds, range, name) {
  const switcher = tableSwitch(
    matrixCell(seeds, { range }),
    () =>
      dataTable({
        caption: `${arm}: ${name} of each seed`,
        columns: [
          { key: 'seed', label: 'seed', numeric: false },
          { key: 'value', label: name, digits: 3 },
          { key: 'interval', label: 'interval', numeric: false },
          { key: 'source', label: 'source', numeric: false, format: (value) => provenanceChip(sourceKey(value)) },
        ],
        rows: seeds.map((seed) => ({
          seed: String(seed.seed),
          value: seed.metric?.value,
          interval: seed.metric ? `[${fixed(seed.metric.ci?.low)}, ${fixed(seed.metric.ci?.high)}]` : 'no card',
          source: seed.source,
        })),
      }),
    `${arm} seeds`,
  );

  return el('div', { class: 'stack', style: { ...FILL, gap: '2px' } }, el('div', { class: 'row' }, el('b', { text: arm }), switcher.button), switcher.view);
}

/** "Curves": the runs overlaid, one colour, dash and marker each, one shared cursor. */
async function curves(rows, choices, context, panels) {
  const replies = await Promise.all(
    rows.map((row) => context.api.get(`runs/${encodeURIComponent(row.key)}/series?names=${encodeURIComponent(choices.series)}&x=units&px=${PX}`)),
  );
  const shared = replies.map((reply) => new Set(reply.names ?? [])).reduce((left, right) => new Set([...left].filter((name) => right.has(name))));
  const series = rows.map((row, index) => {
    const reply = replies[index];
    reply.series = { [choices.series]: context.api.sourcedItems(reply.series?.[choices.series], 'series point').kept };
    const columns = context.columns.of(row.key);
    columns.fill(reply);

    return { label: `${index + 1}. ${row.arm} s${row.seed}`, column: columns.columns.get(choices.series), style: SERIES_STYLE[index % SERIES_STYLE.length] };
  });
  const drawn = series.filter((entry) => entry.column && entry.column.length > 0);
  const pick = el(
    'select',
    { 'aria-label': 'series', onchange: (event) => choices.change({ series: event.target.value }) },
    [...shared].sort().map((name) => el('option', { value: name, selected: name === choices.series, text: name })),
  );

  if (drawn.length === 0) {
    return el('div', { class: 'stack', style: FILL }, el('label', { class: 'row' }, 'series ', pick), el('p', { class: 'muted', text: `No run has ${choices.series} values.` }));
  }

  const curve = curvePanel({ name: `${choices.series} by run`, title: choices.series, x: { label: 'units', unit: 'units done' }, series: drawn, sync: 'compare' });
  panels.push(curve);

  return el('div', { class: 'stack', style: FILL }, el('label', { class: 'row' }, 'series ', pick), curve.element);
}

/** A section of the page. */
function section(title, child) {
  return el('section', { class: 'panel', 'aria-label': title }, el('header', null, el('h2', { text: title })), child);
}

/** Mounts the Compare page. */
export async function mount(root, context) {
  const view = { panels: [], frame: 0, keys: new Set(), spaces: null };

  /** Removes the curves drawn before. */
  const clear = () => {
    view.panels.forEach((curve) => curve.destroy());
    view.panels = [];
    view.spaces?.destroy();
    view.spaces = null;
  };

  /** Shows the comparison the route names. */
  const show = async (route) => {
    clear();
    const ids = (route.query.get('runs') ?? '').split(',').filter(Boolean);
    const choices = {
      role: route.query.get('role') === 'held_out' ? 'held_out' : 'validation',
      label: route.query.get('label') ?? '',
      metric: route.query.get('metric') ?? 'rank_percentile',
      series: route.query.get('series') ?? 'loss/total',
      change: (change) => {
        const query = new URLSearchParams(route.query);

        for (const [name, value] of Object.entries(change)) {
          query.set(name, value);
        }

        context.navigate(`#/compare?${query.toString()}`);
      },
    };

    if (ids.length < RUNS[0]) {
      root.replaceChildren(picker(context, route.query.get('scratch') === 'yes'));
      return;
    }

    if (ids.length > RUNS[1]) {
      root.replaceChildren(el('div', { class: 'empty', text: `Compare takes at most ${RUNS[1]} runs; ${ids.length} were named.` }));
      return;
    }

    try {
      const rows = await rowsOf(ids, context);
      view.keys = new Set(rows.map((row) => row.key));
      context.stream.watch(rows.map((row) => row.key));

      const legend = el(
        'ol',
        { class: 'stack', style: { ...FILL, gap: '4px', margin: '0', 'padding-left': '22px' } },
        rows.map((row, index) =>
          el(
            'li',
            { class: 'row' },
            swatch(SERIES_STYLE[index % SERIES_STYLE.length]),
            stateChip(row.state),
            el('a', { href: `#/run/${encodeURIComponent(row.key)}`, text: row.name }),
            row.scratch ? badge('scratch') : null,
            el('span', { class: 'muted', text: coordinates(row) }),
          ),
        ),
      );
      // One read of every run's cards, for the scores and the seed spread both.
      const cards = cardsOf(rows, choices.role, context);
      const [difference, scored, seedSpread, overlaid, pictured] = await Promise.all([
        differs(rows, context),
        scores(rows, choices, context, cards).catch((error) => ({ labels: [], element: el('p', { class: 'refusal', text: String(error?.message ?? error) }) })),
        spread(rows, choices, context, cards).catch((error) => el('p', { class: 'refusal', text: String(error?.message ?? error) })),
        curves(rows, choices, context, view.panels),
        rows.length === 2 ? spaces(rows, context).catch((error) => ({ element: el('p', { class: 'refusal', text: String(error?.message ?? error) }), destroy: () => {} })) : null,
      ]);
      view.spaces = pictured;
      const select = (label, options, current, name) =>
        el(
          'label',
          { class: 'row' },
          el('span', { class: 'muted', text: label }),
          el('select', { onchange: (event) => choices.change({ [name]: event.target.value }) }, options.map(([value, words]) => el('option', { value, selected: value === current, text: words }))),
        );
      const switches = el(
        'div',
        { class: 'row' },
        el(
          'div',
          { class: 'segmented', role: 'group', 'aria-label': 'role' },
          ['validation', 'held_out'].map((role) =>
            el('button', {
              type: 'button',
              'aria-pressed': String(choices.role === role),
              disabled: role === 'held_out' && rows.some((row) => !row.headline),
              title: role === 'held_out' && rows.some((row) => !row.headline) ? 'not every run has a held-out report' : null,
              text: role.replace('_', ' '),
              onclick: () => choices.change({ role, label: '' }),
            }),
          ),
        ),
        scored.labels.length ? select('gallery', scored.labels.map((label) => [label, label]), scored.label, 'label') : null,
        select('metric', METRICS, choices.metric, 'metric'),
      );

      context.setTitle(`Compare ${count(rows.length)} runs`);
      root.replaceChildren(
        el(
          'div',
          { class: 'stack', style: FILL },
          section('Runs', legend),
          section('What differs', difference),
          el('section', { class: 'panel', 'aria-label': 'Scores' }, el('header', null, el('h2', { text: 'Scores' }), switches), scored.element),
          section('Against seed spread', seedSpread),
          section('Curves', overlaid),
          pictured ? section('Spaces', pictured.element) : null,
        ),
      );
    } catch (error) {
      root.replaceChildren(el('div', { class: 'empty', role: 'alert' }, el('h2', { text: 'These runs could not be compared' }), el('p', { class: 'mono', text: String(error?.message ?? error) })));
    }
  };

  // A scalars line of a compared run grows its curve in place.
  const onLine = (event) => {
    if (view.keys.has(event.detail.run) && event.detail.line?.k === 'scalars') {
      cancelAnimationFrame(view.frame);
      view.frame = requestAnimationFrame(() => view.panels.forEach((curve) => curve.update({})));
    }
  };

  context.stream.addEventListener('line', onLine);
  await show(context.route);

  return {
    update: (route) => show(route),
    unmount() {
      cancelAnimationFrame(view.frame);
      context.stream.removeEventListener('line', onLine);
      clear();
    },
  };
}
