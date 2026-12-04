// The Run page's Overview tab: six panels, each titled with the question it answers and drawn to read at a glance. A line of the journal redraws
// only the panels that read its kind; the loss curve stays while the run moves, and an evaluation redraws only the
// selection metric's curve beside it.

import { provenanceChip, roleChip } from '../../parts/chips.js';
import { count, duration, el, icon, isNumber, titled } from '../../parts/dom.js';
import { curvePanel } from '../../parts/curve.js';
import { basisWords, metricName, scoreBar } from '../../parts/scorebar.js';
import { progressBar } from '../../parts/strip.js';
import { dataTable } from '../../parts/table.js';
import { encoderState, written } from '../common.js';
import { LIVE, elapsed } from '../runs.js';
import { difference, foldOf, metricOf, openOf, recipeOf, selectionName, textOf } from './data.js';
import { adoptOverviewStyles, checklist, folded, questionPanel, rolesBar, tiles } from './glance.js';

/** The panels each kind of journal line changes. */
const CHANGES = {
  score: ['loss', 'selection', 'honest', 'keptOut'],
  selection: ['loss', 'selection', 'honest', 'keptOut'],
  state: ['finishing'],
  control: ['finishing'],
  resume: ['finishing'],
  end: ['finishing', 'honest'],
  frozen: ['keptOut'],
  open: ['whereItIs', 'keptOut'],
  // Not a journal line: the page read the held-out report after the run finished.
  report: ['honest', 'keptOut'],
};

/** The kinds of journal line the Overview reads. */
export const OVERVIEW_READS = new Set(Object.keys(CHANGES));

/** The total loss, raw and smoothed, as a curve; `curve` is `null` while the run has no loss value. */
function lossPart(data, context) {
  const loss = context.columns.of(data.row.key).columns.get('loss/total');

  if (!loss) {
    return { element: el('p', { class: 'muted', text: 'No loss/total values yet.' }), curve: null };
  }

  const curve = curvePanel({ name: 'total loss', title: 'Total loss', x: { label: 'units', unit: `${data.row.unit || 'unit'}s` }, series: [{ label: 'loss/total', column: loss }], sync: `run-${data.row.key}` });

  return { element: curve.element, curve };
}

/** The selection metric at each evaluation on the newest gallery key, and how many earlier ones another key holds. */
function selectionPart(data) {
  const name = selectionName(data);
  const newest = data.trail.at(-1);
  const sameGallery = data.trail.filter((score) => score.metric.basis?.gallery_key === newest?.metric.basis?.gallery_key);
  const left = data.trail.length - sameGallery.length;
  const children = [];
  let curve = null;

  if (sameGallery.length > 0) {
    curve = curvePanel({
      name: `${metricName(name).label} at each evaluation`,
      title: `Selection metric: ${metricName(name).label} (validation)`,
      x: { label: 'units', unit: `${data.row.unit || 'unit'}s` },
      series: [],
      scores: sameGallery,
      sync: `run-${data.row.key}`,
    });
    children.push(curve.element);
  } else {
    children.push(el('p', { class: 'muted', text: 'No selection evaluation yet.' }));
  }

  if (left > 0) {
    children.push(el('p', { class: 'muted', text: `${left} earlier evaluation${left === 1 ? ' was' : 's were'} scored on another gallery key and ${left === 1 ? 'is' : 'are'} not drawn on this axis.` }));
  }

  // A box that lays its children out as the panel's own, so the part can be replaced on its own.
  return { element: el('div', { style: { display: 'contents' } }, children), curve };
}

/** "Is the score honest?": the newest selection score and, once the report exists, the held-out bars, side by side. */
function honest(data) {
  const newest = data.trail.at(-1);
  const fold = foldOf(data);
  const encoder = encoderState(textOf(data));
  const flags = { scratch: data.row.scratch, unverified: encoder === 'unverified' };
  const block = (...children) => el('div', { class: 'ov-score' }, ...children);
  const validation = fold.validation.join(', ') || 'subjects not recorded';
  const heldOut = fold.held_out.join(', ') || data.row.held_out;
  const waiting = (words) => el('p', { class: 'ov-wait' }, icon('hourglass'), words);
  const blocks = [];

  blocks.push(
    newest
      ? block(
          scoreBar(newest.metric, { source: newest.source, scorecard: newest.scorecard, role: 'validation', label: `${validation} · newest evaluation`, ...flags }),
          newest.tied.length > 0
            ? el('p', { class: 'muted small', text: `Equals ${newest.tied.length} metrics of its card (${newest.tied.join(', ')}) and no selection rule names one: the first is shown.` })
            : null,
        )
      : block(el('div', { class: 'ov-score-head' }, roleChip('validation', validation)), waiting('no validation score yet')),
  );

  if (data.report) {
    const name = selectionName(data);

    for (const [label, sent] of Object.entries(data.report.cards ?? {})) {
      blocks.push(block(scoreBar(metricOf(sent.card, name), { source: sent.source, scorecard: sent.scorecard, role: 'held_out', label: `${heldOut} · scored once · ${label}`, ...flags })));
    }
  } else {
    blocks.push(block(el('div', { class: 'ov-score-head' }, roleChip('held_out', heldOut)), waiting(data.row.state === 'finished' ? 'no held-out report read yet' : 'scored once, after the run finishes')));
  }

  return questionPanel('target', '--role-held-out', 'Is the score honest?', el('div', { class: 'ov-scores' }, blocks), 'honest');
}

/** "Will it finish?": where the run stands, its progress, and the stats behind the estimate as tiles. */
function finishing(data) {
  const { row } = data;
  const lines = data.events.filter((entry) => !entry.lost).map((entry) => entry.line);
  const states = lines.filter((line) => line.k === 'state');
  const last = states.at(-1);
  const pauses = lines.filter((line) => line.k === 'control' && line.request === 'pause').length;
  const resumes = lines.filter((line) => line.k === 'resume');
  const twice = resumes.reduce((sum, line) => sum + (line.lost_units ?? 0), 0);
  const unit = row.unit || 'unit';

  let headline = `Not running: ${row.state}`;

  if (row.state === 'finished') {
    headline = 'Finished';
  } else if (LIVE.has(row.state)) {
    headline = row.state === 'paused' ? 'Paused' : `About ${duration(row.eta_s)} left`;
  }

  return questionPanel(
    'flag',
    row.state === 'finished' ? '--role-evaluation' : '--role-model',
    'Will it finish?',
    [
      el('div', { class: 'ov-status' }, el('b', { text: headline }), el('span', { text: isNumber(row.total) ? `${count(row.done)} / ${count(row.total)} ${unit}s` : `${count(row.done)} ${unit}s` })),
      progressBar(row.done, row.total, row.unit),
      tiles([
        ['clock', 'elapsed', duration(elapsed(row))],
        LIVE.has(row.state) ? ['trend', 'left', `~${duration(row.eta_s)}`] : null,
        ['database', 'states kept', count(states.length), last ? `last at ${count(last.unit)} · ${duration(Date.now() / 1000 - last.t)} ago` : 'none yet'],
        ['pause', 'pauses', count(pauses)],
        ['reset', 'resumes', count(resumes.length), twice > 0 ? `${count(twice)} ${unit}s done twice` : null],
      ]),
    ],
    'finish',
  );
}

/** One chip per part of the recipe that names a version: its path, kind and version. */
function partChips(recipe) {
  const chips = [];
  const walk = (value, path) => {
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      return;
    }

    if (value.version !== undefined && (typeof value.version === 'number' || typeof value.version === 'string')) {
      chips.push(el('span', { class: 'chip plain' }, `${path || 'recipe'}${value.kind ? ` ${value.kind}` : ''} v${value.version}`));
    }

    for (const [name, inner] of Object.entries(value)) {
      walk(inner, path ? `${path}.${name}` : name);
    }
  };

  walk(recipe, '');

  return chips;
}

/** "What is it?": the experiment and arm, the recipe as its difference from the base arm, and the parts' versions. */
async function whatItIs(data, context) {
  const { recipe } = recipeOf(data);
  const diff = await difference(data, context);
  const chips = partChips(recipe);
  const recipeTab = el('a', { href: `#/run/${encodeURIComponent(data.row.key)}/recipe`, text: 'Recipe tab' });
  let body;

  if (data.row.arm === 'base') {
    body = el('p', { class: 'ov-wait' }, icon('box'), el('span', null, 'the base arm: the experiment\'s own recipe · ', recipeTab));
  } else if (!diff) {
    body = el('p', { class: 'ov-wait' }, icon('question'), el('span', null, 'no base-arm run of this fold and seed here to compare with · ', recipeTab));
  } else if (diff.rows.length === 0) {
    body = el('p', { class: 'ov-wait' }, icon('check'), `same recipe as the base arm (${diff.base.name})`);
  } else {
    body = dataTable({
      caption: `Recipe paths that differ from the base arm's run ${diff.base.name}`,
      // A recipe value can be a long unbroken name, so the cells wrap anywhere rather than widen the panel.
      columns: ['path', 'base', 'this'].map((key) => ({
        key,
        label: key === 'this' ? 'this run' : key,
        numeric: false,
        format: (value) => el('span', { class: 'wrap-any', text: value === null || value === undefined ? 'unknown' : String(value) }),
      })),
      rows: diff.rows.map((entry) => ({ path: entry.path, base: written(entry.values[0]), this: written(entry.values[1]) })),
    });
  }

  return questionPanel(
    'box',
    '--series-3',
    'What is it?',
    [
      el('div', { class: 'ov-status' }, el('b', { text: `${data.row.experiment} / ${data.row.arm}` }), diff && diff.rows.length > 0 ? el('span', { text: `${count(diff.rows.length)} ${diff.rows.length === 1 ? 'path differs' : 'paths differ'}` }) : null),
      body,
      chips.length ? el('div', { class: 'ov-chips' }, chips) : el('p', { class: 'muted small', text: 'no part of the recipe names a version' }),
    ],
    'what',
  );
}

/** "Was the held-out subject kept out?": the readings packed per role before selection froze, then a checklist. */
function keptOut(data) {
  const frozen = data.events.find((entry) => entry.line.k === 'frozen' && !entry.lost)?.line;
  const packed = frozen?.packed_before_selection;
  const children = [];

  if (Array.isArray(packed) && packed.length === 4) {
    const held = packed[2] + packed[3];
    children.push(el('div', { class: 'ov-status' }, el('b', { text: held === 0 ? 'Kept out' : `${count(held)} held-out readings packed` }), el('span', { text: 'before selection froze' })), rolesBar(packed));
  } else {
    children.push(el('div', { class: 'ov-status' }, el('b', { text: LIVE.has(data.row.state) ? 'Not frozen yet' : 'Not recorded' })), el('p', { class: 'ov-wait' }, icon('hourglass'), LIVE.has(data.row.state) ? 'the packed counts are written when selection freezes' : 'no frozen line in the journal: packed counts not recorded'));
  }

  const metric = data.trail.at(-1)?.metric ?? metricOf(Object.values(data.report?.cards ?? {})[0]?.card, selectionName(data));
  const model = data.report?.model_fit ?? metric?.basis?.model;
  const text = textOf(data);
  const encoder = encoderState(text);
  const licences = text?.license ?? text?.licence ?? text?.licenses ?? null;

  children.push(
    checklist([
      model?.kind === 'declared' ? ['yes', 'model fit declared', `trained on ${model.trained_on.length}: ${model.trained_on.join(', ')}`] : ['no', 'model fit undeclared', 'nothing shows it was not trained on the scored subjects'],
      [metric ? 'info' : 'unknown', "the fit's basis", metric ? basisWords(metric.basis).at(-1) : 'no score yet'],
      encoder === 'verified' ? ['yes', 'text encoder verified', 'it passed its parity gate'] : encoder === 'none' ? ['unknown', 'text encoder', 'none named'] : ['no', 'text encoder unverified', 'its card does not say it passed parity'],
      [licences ? 'info' : 'unknown', 'licences', written(licences)],
    ]),
  );

  return questionPanel('shield', '--role-evaluation', 'Was the held-out subject kept out?', children, 'kept');
}

/** "Where is it?": device and precision at a glance, then the device, numerics, exec and inputs folded by group. */
function whereItIs(data) {
  const opened = openOf(data);
  const device = opened?.device ?? data.card?.device ?? null;
  const numerics = opened?.numerics ?? null;
  const exec = opened?.exec ?? null;
  const inputs = opened?.inputs ?? data.card?.inputs ?? null;

  return questionPanel(
    'chip',
    '--role-model',
    'Where is it?',
    [
      tiles([
        ['chip', 'device', device?.id ?? device?.backend ?? data.row.device ?? 'not recorded', device?.backend ?? null],
        ['ruler', 'precision', written(numerics?.precision)],
        ['layers', 'feed', written(exec?.feed ?? exec?.mode ?? null)],
      ]),
      el('div', { class: 'ov-chips' }, el('span', { class: 'muted small', text: 'inputs' }), inputs ? provenanceChip(inputs) : el('span', { class: 'muted small', text: 'not recorded' })),
      folded('device', device),
      folded('numerics: precision, replay class, masks, chunking', numerics),
      folded('exec: the feed and its ladder', exec),
    ],
    'where',
  );
}

/** The Overview tab: six panels, each titled with the question it answers. */
export async function overview(data, context) {
  adoptOverviewStyles();

  // The tab's curves, both in "Is it learning?": one array, kept current as either part is replaced, so the page grows
  // and destroys what is drawn.
  const panels = [];
  const parts = { loss: lossPart(data, context), selection: selectionPart(data) };
  panels.push(...[parts.loss.curve, parts.selection.curve].filter(Boolean));

  /** Replaces one part of "Is it learning?", destroying only that part's curve. */
  const replacePart = (name, next) => {
    const before = parts[name].curve;

    if (before) {
      panels.splice(panels.indexOf(before), 1);
      before.destroy();
    }

    if (next.curve) {
      panels.push(next.curve);
    }

    parts[name] = next;

    return next.element;
  };

  const build = {
    // The loss curve grows in place with each scalars line: it is drawn again only while there was none to draw.
    loss: () => (parts.loss.curve ? parts.loss.element : replacePart('loss', lossPart(data, context))),
    selection: () => replacePart('selection', selectionPart(data)),
    honest: () => honest(data),
    finishing: () => finishing(data),
    keptOut: () => keptOut(data),
    whereItIs: () => whereItIs(data),
  };
  const nodes = {
    loss: parts.loss.element,
    selection: parts.selection.element,
    honest: build.honest(),
    finishing: build.finishing(),
    whatItIs: await whatItIs(data, context),
    keptOut: build.keptOut(),
    whereItIs: build.whereItIs(),
  };
  const learning = el('section', { 'aria-label': 'Is it learning?', class: 'section' }, titled('h2', 'trend', 'Is it learning?', '--role-model'), el('div', { class: 'grid two' }, nodes.loss, nodes.selection));
  const grid = el('div', { class: 'ov-grid' }, learning, nodes.honest, nodes.finishing, nodes.keptOut, nodes.whatItIs, nodes.whereItIs);

  /** Replaces one panel, or one part of "Is it learning?", with a fresh drawing of it; a part kept as it is stays. */
  const redraw = (name) => {
    const next = build[name]();

    if (next !== nodes[name]) {
      nodes[name].replaceWith(next);
      nodes[name] = next;
    }
  };

  // The row's state as the panels that read it were last drawn.
  let shownState = data.row.state;

  return {
    element: grid,
    panels,
    // A heartbeat changes the row every second while the run is live: only "Will it finish?" follows it, and the two
    // panels whose words depend on the state follow a change of state.
    onRow: () => {
      redraw('finishing');

      if (data.row.state !== shownState) {
        shownState = data.row.state;
        redraw('honest');
        redraw('keptOut');
      }
    },
    onLines: (kinds) => new Set([...kinds].flatMap((kind) => CHANGES[kind] ?? [])).forEach(redraw),
  };
}
