// The Run page's Overview tab: six panels, each titled with the question it answers. A line of the journal redraws
// only the panels that read its kind; the loss curve stays while the run moves, and an evaluation redraws only the
// selection metric's curve beside it.

import { provenanceChip } from '../../parts/chips.js';
import { count, duration, el } from '../../parts/dom.js';
import { curvePanel } from '../../parts/curve.js';
import { basisWords, metricName, scoreBar } from '../../parts/scorebar.js';
import { progressBar } from '../../parts/strip.js';
import { dataTable } from '../../parts/table.js';
import { encoderState, written } from '../common.js';
import { LIVE, elapsed, progressWords } from '../runs.js';
import { answer, difference, fact, facts, foldOf, metricOf, openOf, panel, recipeOf, selectionName, textOf } from './data.js';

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

/** "Is the score honest?": the newest selection score as a full bar, then the held-out bars once the report exists. */
function honest(data) {
  const newest = data.trail.at(-1);
  const fold = foldOf(data);
  const encoder = encoderState(textOf(data));
  const flags = { scratch: data.row.scratch, unverified: encoder === 'unverified' };
  const children = [];

  if (newest) {
    children.push(scoreBar(newest.metric, { source: newest.source, scorecard: newest.scorecard, role: 'validation', label: `validation: ${fold.validation.join(', ') || 'subjects not recorded'}`, ...flags }));

    if (newest.tied.length > 0) {
      children.push(
        el('p', {
          class: 'muted',
          text: `The selection value equals ${newest.tied.length} metrics of its card (${newest.tied.join(', ')}) and no selection rule is recorded to name one: the first is shown.`,
        }),
      );
    }
  } else {
    children.push(el('p', { class: 'muted', text: 'No validation score yet.' }));
  }

  if (data.report) {
    const name = selectionName(data);

    for (const [label, sent] of Object.entries(data.report.cards ?? {})) {
      const metric = metricOf(sent.card, name);
      children.push(scoreBar(metric, { source: sent.source, scorecard: sent.scorecard, role: 'held_out', label: `held out, scored once · ${label}`, ...flags }));
    }
  } else {
    children.push(
      el('p', {
        class: 'muted',
        text: data.row.state === 'finished' ? 'No held-out report is read for this run yet: its bars appear here once it is written.' : 'The held-out bars appear here once, after the run finishes and its report is written.',
      }),
    );
  }

  return panel('Is the score honest?', children);
}

/** "Will it finish?": progress, rate and estimate; states so far and the age of the last; pauses, resumes, units done twice. */
function finishing(data) {
  const { row } = data;
  const lines = data.events.filter((entry) => !entry.lost).map((entry) => entry.line);
  const states = lines.filter((line) => line.k === 'state');
  const last = states.at(-1);
  const pauses = lines.filter((line) => line.k === 'control' && line.request === 'pause').length;
  const resumes = lines.filter((line) => line.k === 'resume');
  const twice = resumes.reduce((sum, line) => sum + (line.lost_units ?? 0), 0);

  let headline = `Not running: ${row.state}`;

  if (row.state === 'finished') {
    headline = 'Finished';
  } else if (LIVE.has(row.state)) {
    headline = row.state === 'paused' ? 'Paused' : `About ${duration(row.eta_s)} left`;
  }

  return panel('Will it finish?', [
    answer(headline),
    progressBar(row.done, row.total, row.unit),
    el(
      'div',
      { class: 'facts' },
      fact('progress', progressWords(row)),
      fact('elapsed', duration(elapsed(row))),
      fact('estimate', LIVE.has(row.state) ? `about ${duration(row.eta_s)} left` : `not running (${row.state})`),
      fact('states kept', last ? `${count(states.length)}, the last at unit ${count(last.unit)}, ${duration(Date.now() / 1000 - last.t)} ago` : 'none yet'),
      fact('pauses', count(pauses)),
      fact('resumes', `${count(resumes.length)}; ${count(twice)} ${row.unit || 'unit'}s done twice`),
    ),
  ]);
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

/** "What is it?": the recipe as its difference from the base arm, and one chip per part with its version. */
async function whatItIs(data, context) {
  const { recipe } = recipeOf(data);
  const diff = await difference(data, context);
  const chips = partChips(recipe);
  const head = answer(`${data.row.experiment} / ${data.row.arm}`);
  let body;

  if (data.row.arm === 'base') {
    body = el('p', { class: 'muted', text: 'The base arm: its recipe is the experiment\'s base (the Recipe tab shows it).' });
  } else if (!diff) {
    body = el('p', { class: 'muted', text: 'No base-arm run of this fold and seed is in this store to compare with; the Recipe tab shows the whole recipe.' });
  } else if (diff.rows.length === 0) {
    body = el('p', { class: 'muted', text: `The recipe equals the base arm's (${diff.base.name}).` });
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

  const differs = diff && diff.rows.length > 0 ? el('p', { class: 'answer-sub', text: `${count(diff.rows.length)} recipe ${diff.rows.length === 1 ? 'path differs' : 'paths differ'} from the base arm` }) : null;

  return panel('What is it?', [head, differs, body, chips.length ? el('div', { class: 'row' }, chips) : el('p', { class: 'muted small', text: 'No part in the recipe names a version.' })]);
}

/** "Was the held-out subject kept out?": the packed counts per role, the model fit, the fit's basis, the encoder, licences. */
function keptOut(data) {
  const frozen = data.events.find((entry) => entry.line.k === 'frozen' && !entry.lost)?.line;
  const packed = frozen?.packed_before_selection;
  const children = [];

  if (Array.isArray(packed) && packed.length === 4) {
    const [train, validation, test, calibration] = packed;
    children.push(
      answer(`Held-out readings packed before selection froze: ${count(test + calibration)}`),
      el('p', { class: 'answer-sub', text: `per role: train ${count(train)}, validation ${count(validation)}, test ${count(test)}, calibration ${count(calibration)}` }),
    );
  } else {
    children.push(
      answer(LIVE.has(data.row.state) ? 'Not frozen yet' : 'Not recorded'),
      el('p', { class: 'answer-sub', text: LIVE.has(data.row.state) ? 'Selection has not frozen yet: the packed counts are written when it does.' : 'No frozen line in this run\'s journal: the packed counts were not recorded.' }),
    );
  }

  const metric = data.trail.at(-1)?.metric ?? metricOf(Object.values(data.report?.cards ?? {})[0]?.card, selectionName(data));
  const model = data.report?.model_fit ?? metric?.basis?.model;
  const text = textOf(data);
  const encoder = encoderState(text);

  children.push(
    el(
      'div',
      { class: 'facts' },
      fact('the model fit Verdict was told', model?.kind === 'declared' ? `trained on ${model.trained_on.length} subjects: ${model.trained_on.join(', ')}` : 'undeclared: nothing shows the model was not trained on the scored subjects'),
    fact('the fit\'s basis', metric ? basisWords(metric.basis).at(-1) : 'no score yet'),
    fact('text encoder', encoder === 'none' ? 'none named' : encoder === 'verified' ? 'verified: it passed its parity gate' : 'unverified'),
      fact('licences', written(text?.license ?? text?.licence ?? text?.licenses ?? null)),
    ),
  );

  return panel('Was the held-out subject kept out?', children);
}

/** "Where is it?": device, backend, precision, masks, tuning; the feed; the keys of its inputs. */
function whereItIs(data) {
  const opened = openOf(data);
  const device = opened?.device ?? data.card?.device ?? null;
  const numerics = opened?.numerics ?? null;
  const exec = opened?.exec ?? null;
  const inputs = opened?.inputs ?? data.card?.inputs ?? null;

  const where = [device?.id ?? device?.backend ?? data.row.device, numerics?.precision].filter(Boolean).join(' · ');

  return panel('Where is it?', [
    answer(where || 'Not recorded'),
    facts('device', device),
    facts('numerics: precision, replay class, masks, chunking', numerics),
    facts('exec: the feed and its ladder', exec),
    el('div', { class: 'facts' }, el('h3', { text: 'inputs' }), fact('bill of inputs', inputs ? provenanceChip(inputs) : 'not recorded')),
  ]);
}

/** The Overview tab: six panels, each titled with the question it answers. */
export async function overview(data, context) {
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
  const learning = el('section', { 'aria-label': 'Is it learning?', class: 'section', style: { 'grid-column': '1 / -1' } }, el('h2', { text: 'Is it learning?' }), el('div', { class: 'grid two' }, nodes.loss, nodes.selection));
  const grid = el('div', { class: 'grid' }, learning, nodes.honest, nodes.finishing, nodes.whatItIs, nodes.keptOut, nodes.whereItIs);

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
