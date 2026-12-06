// Operate's Train form. One fold and one seed start one `train run`; several folds, seeds or arms, or every fold,
// start one `train matrix` over every device this build trains on, so the runs share one process, its arenas and
// one worker per device, rather than fighting over one device as separate processes.

import { el } from '../../parts/dom.js';
import { checkbox, confirmDialog, estimateLine, field, launcher, select } from '../../parts/launch.js';
import { pick, ticks } from './forms.js';

/** The feed modes a run may take. */
const FEEDS = [
  ['auto', 'auto: resident when it fits'],
  ['resident', 'resident: every sample on the device'],
  ['stream', 'stream: batches uploaded one by one'],
];

/** The jobs that may wait for a slot at once, as the server bounds its queue. */
const QUEUED = 32;

/** The Train form. */
export function trainForm(context, options, started) {
  const defaults = options.defaults ?? {};
  const experiments = options.experiments ?? [];
  const datasets = new Map((options.datasets ?? []).map((dataset) => [dataset.id, dataset]));
  const devices = (options.devices ?? []).filter((device) => device.compiled);
  const workers = defaults.devices ?? [];
  const state = {
    experiment: experiments[0]?.name ?? '',
    arms: [],
    dataset: '',
    held: [],
    all: false,
    seeds: [],
    device: pick(
      devices.map((device) => device.id),
      defaults.device,
    ),
    feed: defaults.feed ?? 'auto',
    eval: defaults.eval !== false,
    sets: '',
    checkpoint: defaults.checkpoint_secs ?? '',
  };
  const body = el('div', { class: 'form-grid' });
  const node = el('div', { class: 'stack' }, body);
  let launch = null;

  const experiment = () => experiments.find((item) => item.name === state.experiment);

  // More than one run asked for: one matrix runs them all.
  const matrix = () => state.all || state.held.length > 1 || state.seeds.length > 1 || state.arms.length > 1;

  // A new experiment or dataset resets what depends on it: arms, folds, seeds.
  const reset = () => {
    const chosen = experiment();
    state.dataset = pick(chosen?.datasets ?? [], state.dataset);
    state.arms = state.arms.filter((arm) => chosen?.arms?.includes(arm));
    state.seeds = state.seeds.filter((seed) => chosen?.seeds?.includes(seed));

    if (state.arms.length === 0 && chosen?.arms?.length) {
      state.arms = [chosen.arms[0]];
    }

    if (state.seeds.length === 0 && chosen?.seeds?.length) {
      state.seeds = [chosen.seeds[0]];
    }

    const subjects = datasets.get(state.dataset)?.subjects ?? [];
    state.held = state.held.filter((subject) => subjects.includes(subject));

    if (state.held.length === 0 && subjects.length > 0) {
      state.held = [subjects[subjects.length - 1]];
    }
  };

  const actions = () => {
    if (!state.experiment) {
      return { error: 'The catalogue lists no experiment.' };
    }

    if (!state.dataset) {
      return { error: 'Pick a dataset.' };
    }

    if (datasets.get(state.dataset)?.built === false) {
      return { error: `Dataset ${state.dataset} is not built yet: build it under Data first.` };
    }

    if (state.arms.length === 0 || state.seeds.length === 0) {
      return { error: 'Tick at least one arm and one seed.' };
    }

    if (!state.all && state.held.length === 0) {
      return { error: 'Pick a held-out subject, or every fold.' };
    }

    if (matrix()) {
      return [
        {
          kind: 'train_matrix',
          experiment: state.experiment,
          dataset: state.dataset,
          arms: state.arms,
          folds: state.all ? undefined : state.held,
          seeds: state.seeds,
          devices: workers.length > 0 ? workers : undefined,
        },
      ];
    }

    // The server checks each override; the preview shows its refusal in words.
    const sets = state.sets
      .split('\n')
      .map((line) => line.trim())
      .filter(Boolean);

    const checkpoint = state.checkpoint !== '' && Number.isFinite(Number(state.checkpoint)) ? Math.max(1, Math.round(Number(state.checkpoint))) : undefined;

    return [
      {
        kind: 'train_run',
        experiment: state.experiment,
        arm: state.arms[0],
        dataset: state.dataset,
        held_out: state.held[0],
        seed: state.seeds[0],
        device: state.device || undefined,
        feed: state.feed || undefined,
        checkpoint_secs: checkpoint,
        set: sets.length > 0 ? sets : undefined,
        no_eval: state.eval ? undefined : true,
      },
    ];
  };

  // How many runs the matrix asked for now holds.
  const runs = () => {
    const folds = state.all ? (datasets.get(state.dataset)?.subjects?.length ?? 0) : state.held.length;

    return state.arms.length * folds * state.seeds.length;
  };

  const draw = () => {
    const chosen = experiment();
    const subjects = datasets.get(state.dataset)?.subjects ?? [];
    const many = matrix();
    const change = (key, rebuild = false) => (event) => {
      state[key] = event.target.type === 'checkbox' ? event.target.checked : event.target.value;

      if (rebuild) {
        reset();
        draw();
      } else {
        launch.refresh();
      }
    };
    // A tick that moves the form between one run and a matrix redraws it; any other only asks for the command again.
    const ticked = (key) => (values) => {
      const before = matrix();
      state[key] = values;

      if (matrix() === before) {
        launch.refresh();
      } else {
        draw();
      }
    };

    const held = el(
      'div',
      { class: 'stack tight' },
      checkbox('Every fold', state.all, (event) => {
        state.all = event.target.checked;
        draw();
      }).node,
      state.all ? null : ticks(subjects, state.held, ticked('held')),
    );

    const onlyOne = many ? 'A matrix runs with its plan\'s settings: pick one fold, seed and arm to set this.' : null;
    const advanced = el(
      'details',
      { class: 'ops-advanced' },
      el('summary', { text: 'Advanced' }),
      el(
        'div',
        { class: 'form-grid' },
        field(
          'Overrides',
          el('textarea', { rows: 3, placeholder: 'exec.slots=2', spellcheck: 'false', disabled: many, oninput: change('sets') }, state.sets),
          onlyOne ?? 'One path=value per line; a catalogue run changes only exec.* fields.',
        ),
        field(
          'Checkpoint every (s)',
          el('input', { type: 'number', min: 1, step: 1, inputmode: 'numeric', value: state.checkpoint, disabled: many, oninput: change('checkpoint') }),
          onlyOne ?? 'Seconds between two saved states; moves no key.',
        ),
      ),
    );

    body.replaceChildren(
      field('Experiment', select(experiments.map((item) => item.name), state.experiment, change('experiment', true))),
      field(
        'Dataset',
        select(
          (chosen?.datasets ?? []).map((id) => [id, datasets.get(id)?.built === false ? `${id} (not built)` : id]),
          state.dataset,
          change('dataset', true),
        ),
      ),
      el('fieldset', { class: 'ops-field field' }, el('legend', { text: 'Arms' }), ticks(chosen?.arms ?? [], state.arms, ticked('arms'))),
      el('fieldset', { class: 'ops-field field' }, el('legend', { text: 'Seeds' }), ticks(chosen?.seeds ?? [], state.seeds, ticked('seeds'))),
      el('fieldset', { class: 'ops-field field wide' }, el('legend', { text: 'Held out' }), held),
      many
        ? field('Devices', el('p', { class: 'muted', text: workers.length > 0 ? `${workers.length} worker${workers.length > 1 ? 's' : ''}, one per device: ${workers.join(', ')}` : 'The matrix picks its devices.' }))
        : field('Device', select(devices.map((device) => [device.id, `${device.label}${device.recommended ? ' (recommended)' : ''}`]), state.device, change('device'))),
      field('Feed', Object.assign(select(FEEDS, state.feed, change('feed')), { disabled: many }), onlyOne),
      el('fieldset', { class: 'ops-field field', disabled: many }, el('legend', { text: 'After training' }), checkbox('Evaluate the held-out subject', state.eval, change('eval')).node),
      el('div', { class: 'field wide' }, advanced),
    );

    launch?.refresh();
  };

  reset();
  draw();

  launch = launcher(context, {
    label: () => (matrix() ? `Start a matrix of ${runs()} runs` : 'Start training'),
    actions,
    confirm: async (wanted, checked) => {
      if (wanted[0]?.kind !== 'train_matrix') {
        return true;
      }

      const likely = estimateLine(checked?.[0]?.estimate);

      return confirmDialog({
        title: `Start a matrix of ${runs()} runs?`,
        body: `${likely ? `${likely} ` : ''}One job runs them all, ${workers.length || 'one'} at a time, one per device, and skips each run the store already holds. A job started while every slot is taken waits in a queue and starts when one frees (at most ${QUEUED} waiting).`,
        ok: 'Start the matrix',
      });
    },
    onStarted: started,
  });
  node.append(launch.node);

  return node;
}
