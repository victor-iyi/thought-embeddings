// Operate's forms other than Train (Evaluate, Validate, Test, Lens, Data), and the helpers every form of the page shares.

import { el } from '../../parts/dom.js';
import { checkbox, field, launcher, select } from '../../parts/launch.js';

/** The value an option names, or the first choice when it names none of them. */
export function pick(choices, wanted) {
  return choices.includes(wanted) ? wanted : choices[0];
}

/** Each plan the catalogue's experiments make on their datasets, by pin name. */
function plans(options) {
  return (options.experiments ?? []).flatMap((experiment) =>
    (experiment.datasets ?? []).flatMap((dataset) => (experiment.protocols ?? []).map((protocol) => `plan.${experiment.name}.${dataset}.${protocol}`)),
  );
}

/** A text input with suggestions. */
function suggest(name, values, value, oninput, placeholder) {
  const list = el('datalist', { id: `ops-${name}-list` }, values.map((item) => el('option', { value: item })));
  const input = el('input', { type: 'text', value, list: list.id, placeholder, oninput, autocomplete: 'off', spellcheck: 'false' });

  return { input, nodes: [input, list] };
}

/** A row of checkboxes over `values`, the `chosen` ones ticked; `onchange` gets the ticked values. */
export function ticks(values, chosen, onchange, words = String) {
  const boxes = values.map((value) => checkbox(words(value), chosen.includes(value), () => onchange(boxes.filter((box) => box.input.checked).map((box) => box.value))));
  boxes.forEach((box, index) => (box.value = values[index]));

  return el('div', { class: 'ops-ticks' }, boxes.map((box) => box.node));
}

/** The Evaluate form: a plan's summary. */
function evaluateForm(context, options, started) {
  const all = plans(options);
  const state = { plan: all[0] ?? '' };
  const plan = suggest('evaluate-plan', all, state.plan, (event) => {
    state.plan = event.target.value.trim();
    launch.refresh();
  }, 'plan.EXPERIMENT.DATASET.PROTOCOL');
  const launch = launcher(context, {
    label: 'Summarise',
    actions: () => (state.plan ? [{ kind: 'runs_summary', plan: state.plan }] : { error: 'Name a plan.' }),
    onStarted: started,
  });

  return el('div', { class: 'stack' }, el('div', { class: 'form-grid' }, field('Plan', plan.nodes[0], 'A plan pin, its name without plan., or a key prefix.'), plan.nodes[1]), launch.node);
}

/** The Validate form: one run, or every run of a plan. */
function validateForm(context, options, started) {
  const runs = [...context.stream.runs.values()].map((row) => row.id ?? row.key).filter(Boolean);
  const all = plans(options);
  const state = { what: 'run', run: runs[0] ?? '', plan: all[0] ?? '' };
  const run = suggest('validate-run', runs, state.run, (event) => {
    state.run = event.target.value.trim();
    launch.refresh();
  }, 'a run id, name or key prefix');
  const plan = suggest('validate-plan', all, state.plan, (event) => {
    state.plan = event.target.value.trim();
    launch.refresh();
  }, 'plan.EXPERIMENT.DATASET.PROTOCOL');
  const runField = field('Run', run.input);
  const planField = field('Plan', plan.input);
  const segments = ['run', 'plan'].map((what) =>
    el('button', {
      type: 'button',
      'aria-pressed': String(state.what === what),
      text: what === 'run' ? 'One run' : 'Every run of a plan',
      onclick: () => {
        state.what = what;
        segments.forEach((button, index) => button.setAttribute('aria-pressed', String(['run', 'plan'][index] === what)));
        runField.hidden = what !== 'run';
        planField.hidden = what !== 'plan';
        launch.refresh();
      },
    }),
  );
  planField.hidden = true;

  const launch = launcher(context, {
    label: 'Verify',
    actions: () => {
      if (state.what === 'run') {
        return state.run ? [{ kind: 'runs_verify', run: state.run }] : { error: 'Name a run.' };
      }

      return state.plan ? [{ kind: 'runs_verify', plan: state.plan }] : { error: 'Name a plan.' };
    },
    onStarted: started,
  });

  return el(
    'div',
    { class: 'stack' },
    el('div', { class: 'segmented', role: 'group', 'aria-label': 'What to verify' }, segments),
    el('div', { class: 'form-grid' }, runField, planField, run.nodes[1], plan.nodes[1]),
    launch.node,
  );
}

/** The Test form: the floors of a dataset, every fold or one. */
function testForm(context, options, started) {
  const built = (options.datasets ?? []).filter((dataset) => dataset.built);
  const state = { dataset: built[0]?.id ?? '', fold: '' };
  const folds = el('div');
  const subjects = () => built.find((dataset) => dataset.id === state.dataset)?.subjects ?? [];
  const drawFolds = () =>
    folds.replaceChildren(
      field(
        'Folds',
        select([['', 'every fold'], ...subjects().map((subject, index) => [String(index), `fold ${index}: ${subject} held out`])], state.fold, (event) => {
          state.fold = event.target.value;
          launch.refresh();
        }),
        'Each fold leaves one subject out.',
      ),
    );
  const launch = launcher(context, {
    label: 'Score floors',
    actions: () =>
      state.dataset
        ? [{ kind: 'verdict_floors', dataset: state.dataset, fold: state.fold === '' ? undefined : Number(state.fold) }]
        : { error: 'No dataset is built yet.' },
    onStarted: started,
  });

  drawFolds();

  return el(
    'div',
    { class: 'stack' },
    el(
      'div',
      { class: 'form-grid' },
      field(
        'Dataset',
        select(
          built.map((dataset) => dataset.id),
          state.dataset,
          (event) => {
            state.dataset = event.target.value;
            state.fold = '';
            drawFolds();
            launch.refresh();
          },
        ),
      ),
      folds,
    ),
    launch.node,
  );
}

/** The Data form: build or verify a dataset. */
function dataForm(context, options, started) {
  const ids = (options.datasets ?? []).map((dataset) => dataset.id);
  const state = { dataset: ids[0] ?? '', what: 'build', fetch: false };
  const fetchBox = checkbox('Download missing source files first', state.fetch, (event) => {
    state.fetch = event.target.checked;
    launch.refresh();
  });
  const segments = ['build', 'verify'].map((what) =>
    el('button', {
      type: 'button',
      'aria-pressed': String(state.what === what),
      text: what === 'build' ? 'Build' : 'Verify',
      onclick: () => {
        state.what = what;
        segments.forEach((button, index) => button.setAttribute('aria-pressed', String(['build', 'verify'][index] === what)));
        fetchBox.node.hidden = what !== 'build';
        launch.refresh();
      },
    }),
  );
  const words = (id) => {
    const dataset = (options.datasets ?? []).find((item) => item.id === id);

    return `${id}${dataset?.built ? ' (built)' : ''}`;
  };
  const launch = launcher(context, {
    label: () => (state.what === 'build' ? 'Build dataset' : 'Verify dataset'),
    actions: () => {
      if (!state.dataset) {
        return { error: 'The registry lists no dataset.' };
      }

      return [state.what === 'build' ? { kind: 'ingest_build', dataset: state.dataset, fetch: state.fetch || undefined } : { kind: 'ingest_verify', dataset: state.dataset }];
    },
    onStarted: started,
  });

  return el(
    'div',
    { class: 'stack' },
    el('div', { class: 'segmented', role: 'group', 'aria-label': 'Build or verify' }, segments),
    el(
      'div',
      { class: 'form-grid' },
      field(
        'Dataset',
        select(
          ids.map((id) => [id, words(id)]),
          state.dataset,
          (event) => {
            state.dataset = event.target.value;
            launch.refresh();
          },
        ),
      ),
      el('fieldset', { class: 'ops-field field' }, el('legend', { text: 'Source' }), fetchBox.node),
    ),
    launch.node,
  );
}

/** The rows a lens reads: role and what it means; test first, the default of every read-out. */
const LENS_ROLES = [
  ['test', 'test: the scored rows, never seen while fitting'],
  ['validation', 'validation: the rows that chose the model'],
  ['train', 'train: the rows the model fitted'],
  ['calibration', 'calibration: label-free enrollment rows (only runs that calibrate have them)'],
];

/** The projections a lens makes. */
const LENS_METHODS = [
  ['pca', 'PCA: exact, linear'],
  ['umap', 'UMAP: a picture, not evidence'],
];

/** The Lens form: one run's 3D projection and property report, for the Space page and the run's Properties tab. */
function lensForm(context, options, started) {
  // Only a finished run has the embeddings a lens reads; any other would start a job that fails at once.
  const runs = [...context.stream.runs.values()]
    .filter((row) => row.state === 'finished')
    .sort((a, b) => (b.started_unix_ms ?? 0) - (a.started_unix_ms ?? 0))
    .map((row) => row.id ?? row.key)
    .filter(Boolean);
  const state = { run: runs[0] ?? '', role: 'test', method: 'pca' };
  const run = suggest('lens-run', runs, state.run, (event) => {
    state.run = event.target.value.trim();
    launch.refresh();
  }, 'a run id, name or key prefix');
  const launch = launcher(context, {
    label: 'Run the lens',
    actions: () => (state.run ? [{ kind: 'lens_run', run: state.run, role: state.role, method: state.method }] : { error: 'Name a finished run: only a finished run has embeddings to read.' }),
    onStarted: started,
  });

  return el(
    'div',
    { class: 'stack' },
    el(
      'div',
      { class: 'form-grid' },
      field('Run', run.input, 'The run must be scored: its embeddings are what the lens reads.'),
      run.nodes[1],
      field('Rows', select(LENS_ROLES, state.role, (event) => {
        state.role = event.target.value;
        launch.refresh();
      })),
      field('Projection', select(LENS_METHODS, state.method, (event) => {
        state.method = event.target.value;
        launch.refresh();
      })),
    ),
    launch.node,
  );
}

/** The forms by tab, but Train's. */
export const FORMS = { evaluate: evaluateForm, validate: validateForm, test: testForm, lens: lensForm, data: dataForm };
