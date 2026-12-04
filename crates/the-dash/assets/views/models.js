// Models: the registry, one card per model: status, licence, size, whether its files are stored and pinned, and the
// parity result (a model that has not passed it is marked unverified, never left blank). Each card downloads or
// verifies its model, or resolves its pin, as a job with the log inline, and reads the registry again when the job
// ends; a panel prepares a dataset's text targets under a model. The text encoder this machine should use is
// recommended, with why. A snapshot shows the cards only: it starts nothing.

import { opsOptions } from '../api.js';
import { badge } from '../parts/chips.js';
import { count, el, icon, notice, short, titled } from '../parts/dom.js';
import { JobFeed, jobList, onJobsEnded } from '../parts/jobs.js';
import { controlOn, field, launcher, select } from '../parts/launch.js';
import { inlined } from '../snapshot.js';
import { bytesWords } from './common.js';
import { adoptModelStyles, readiness } from './models/style.js';

/** Each registry status in words: what it says about the entry's pin and its parity check. */
const STATUS = {
  candidate: 'candidate: named and pinned to a commit; its files and parity are not pinned yet',
  pinned: 'pinned: each file has its size and checksum; its outputs are not compared with the reference yet',
  verified: 'verified: its outputs agree with the reference implementation',
};

/** The licence classes in words. */
const CLASSES = {
  permissive: 'permissive',
  share_alike: 'share alike',
  non_commercial: 'non-commercial',
  unknown: 'class unknown',
};

/** The job kinds that act on one model. */
const MODEL_KINDS = new Set(['models_fetch', 'models_verify', 'models_pin']);

/** What "Resolve pin" does, in words: it reads, prints and writes nothing. */
const RESOLVE = "Resolves the model's revision and measures its files; the table is printed in the job's log and nothing is written. To record it in the registry, run `the models pin MODEL --write` in a shell.";

/** The licence, its class, and a badge for each flag it carries (gated, a class that limits use). */
function licence(card) {
  const flags = [];

  if (card?.gated) {
    flags.push(badge('warning', 'gated', 'the Hub asks for an accepted agreement before it serves the files'));
  }

  if (card?.license_class === 'non_commercial' || card?.license_class === 'unknown') {
    flags.push(badge('warning', CLASSES[card.license_class], 'this licence limits what the outputs may be used for'));
  }

  return el('span', { class: 'row' }, card?.license ?? 'not recorded', el('span', { class: 'muted', text: CLASSES[card?.license_class] ?? '' }), flags);
}

/** Whether the files are in the store, in words. */
function fetched(model) {
  const files = model?.files ?? [];

  if (files.length === 0) {
    return 'no files pinned yet';
  }

  if (model.complete) {
    return `yes, ${count(files.length)} ${files.length === 1 ? 'file' : 'files'}`;
  }

  const present = files.filter((file) => file.present).length;

  return `${count(present)} of ${count(files.length)} files, ${bytesWords(model.missing_bytes)} to fetch`;
}

/** The parity result: verified, or an unverified badge with the status in words. */
function parity(entry) {
  if (entry.status === 'verified') {
    return el('span', { text: 'verified', title: STATUS.verified });
  }

  return badge('unverified', `parity not verified (${entry.status})`, STATUS[entry.status]);
}

/** The model's size: the registry's file sizes added up. */
function size(entry) {
  const files = entry.source?.files ?? [];

  return files.length > 0 ? bytesWords(files.reduce((total, file) => total + (file.bytes ?? 0), 0)) : 'not pinned';
}

/** Whether every file of the entry has its size and checksum, in words. */
function pinned(entry) {
  const files = entry.source?.files ?? [];

  return files.length > 0 && files.every((file) => file.sha256) ? 'yes' : 'no';
}

/** Whether `job` acts on model `name`. */
function about(job, name) {
  return MODEL_KINDS.has(job.kind) && (job.argv ?? []).includes(name);
}

/** One model as a card whose facts can be drawn again while its job list stays; with no `feed` it starts nothing. */
class ModelCard {
  constructor(context, feed, name, started) {
    this.name = name;
    this.facts = el('div', { class: 'model-facts' });
    this.head = el('div', { class: 'model-head' });
    this.actions = el('div', { class: 'model-actions' });
    this.jobs = feed
      ? jobList(feed, {
          filter: (job) => about(job, name) && feed.jobs.find((other) => about(other, name))?.id === job.id,
          empty: '',
          label: `Jobs for ${name}`,
        })
      : null;
    this.jobs?.node.classList.add('model-jobs');
    this.context = context;
    this.started = started;
    this.node = el('li', { class: 'model-card', dataset: { model: name } }, this.head, this.facts, this.actions, this.jobs?.node ?? null);
  }

  /** Draws the card from the registry's row, `recommended` with why when this machine should use it. */
  draw(row, recommended) {
    const entry = row.entry;
    const stored = row.complete === true;
    const commit = entry.source?.revision;

    this.head.replaceChildren(
      ...[
        el('h3', { class: 'model-name', text: this.name }),
        el('span', { class: 'chip plain', text: entry.role ?? 'model' }),
        recommended ? el('span', { class: 'chip recommended', title: recommended, text: 'recommended' }) : null,
        parity(entry),
      ].filter(Boolean),
    );
    const files = row.files ?? [];
    const partly = !stored && files.some((file) => file.present);

    // The road to use first, then the facts as chips: what the licence allows, the size, the commit.
    this.facts.replaceChildren(
      readiness([pinned(entry) === 'yes', stored, entry.status === 'verified'], partly, fetched(row)),
      el(
        'div',
        { class: 'md-facts' },
        el('span', { class: 'md-fact', title: 'licence' }, icon('scale'), licence(entry.card)),
        el('span', { class: 'md-fact', title: 'size of its files' }, icon('database'), el('b', { text: size(entry) })),
        el('span', { class: 'md-fact mono', title: commit || entry.source?.repo || '' }, icon('tag'), commit ? `${entry.source?.repo ?? ''}@${short(commit)}…` : (entry.source?.repo ?? 'not recorded')),
      ),
    );

    if (!this.jobs) {
      return;
    }

    // The one primary action is what the model needs next: its files when they are missing, else a check of them.
    const next = stored ? 'verify' : 'fetch';
    const make = (kind, label, primary, title) => {
      const launch = launcher(this.context, {
        label,
        actions: () => [kind === 'models_fetch' ? { kind, models: [this.name] } : { kind, model: this.name }],
        onStarted: (jobs) => {
          this.started(jobs);
          jobs.forEach((job) => this.jobs.open(job.id));
        },
        preview: false,
      });
      const button = launch.node.querySelector('button');
      button.classList.toggle('primary', primary);

      if (title) {
        button.title = title;
      }

      return launch.node;
    };

    this.actions.replaceChildren(
      make('models_fetch', stored ? 'Download again' : 'Download', next === 'fetch'),
      make('models_verify', 'Verify', next === 'verify'),
      make('models_pin', 'Resolve pin', false, RESOLVE),
    );
  }

  /** Stops the card's job list. */
  stop() {
    this.jobs?.unmount();
  }
}

/** Mounts the Models page. */
export async function mount(root, context) {
  adoptModelStyles();

  // A snapshot has no server: no job feed, no form.
  const feed = inlined() ? null : new JobFeed(context).start();
  const list = el('ul', { class: 'model-cards', 'aria-label': 'Models' });
  const targetsBox = el('div', { class: 'stack' });
  const lede = el('div', { class: 'md-lede' });
  const error = el('div', { hidden: true });
  const cards = new Map();
  const targetJobs = feed ? jobList(feed, { filter: (job) => job.kind === 'models_targets', empty: '', label: 'Target jobs' }) : null;
  let datasets = [];
  let rows = [];
  let recommended = null;

  const started = (jobs) => jobs.forEach((job) => feed?.put(job));

  root.replaceChildren(
    el(
      'div',
      { class: 'stack ops-page' },
      lede,
      error,
      list,
      feed
        ? el('section', { class: 'panel', 'aria-label': 'Prepare targets' }, el('header', null, titled('h2', 'target', 'Prepare text targets', '--role-model')), el('div', { class: 'stack' }, targetsBox, targetJobs.node))
        : null,
    ),
  );

  const drawTargets = () => {
    const encoders = rows.filter((row) => row.entry.role === 'text-encoder').map((row) => row.entry.name);
    const names = encoders.length > 0 ? encoders : rows.map((row) => row.entry.name);
    const built = datasets.filter((dataset) => dataset.built).map((dataset) => dataset.id);
    const state = { dataset: built[0] ?? '', model: names.includes(recommended?.model) ? recommended.model : (names[0] ?? '') };
    const launch = launcher(context, {
      label: 'Prepare targets',
      actions: () => {
        if (!state.dataset) {
          return { error: 'No dataset is built yet.' };
        }

        return state.model ? [{ kind: 'models_targets', dataset: state.dataset, model: state.model }] : { error: 'The registry lists no model.' };
      },
      onStarted: (jobs) => {
        started(jobs);
        jobs.forEach((job) => targetJobs.open(job.id));
      },
    });

    targetsBox.replaceChildren(
      el('p', { class: 'muted small', text: "A dataset's text targets under a model, built once, so training never waits for them." }),
      el(
        'div',
        { class: 'form-grid' },
        field(
          'Dataset',
          select(built, state.dataset, (event) => {
            state.dataset = event.target.value;
            launch.refresh();
          }),
        ),
        field(
          'Model',
          select(
            names.map((name) => [name, name === recommended?.model ? `${name} (recommended)` : name]),
            state.model,
            (event) => {
              state.model = event.target.value;
              launch.refresh();
            },
          ),
          recommended?.why,
        ),
      ),
      launch.node,
    );
  };

  const draw = () => {
    const ordered = [...rows].sort((a, b) => Number(b.entry.name === recommended?.model) - Number(a.entry.name === recommended?.model) || a.entry.name.localeCompare(b.entry.name));

    for (const row of ordered) {
      const name = row.entry.name;
      let card = cards.get(name);

      if (!card) {
        card = new ModelCard(context, feed, name, started);
        cards.set(name, card);
      }

      card.draw(row, name === recommended?.model ? recommended.why : null);
      list.append(card.node);
    }

    const verified = rows.filter((row) => row.entry.status === 'verified').length;

    lede.replaceChildren(
      el('span', { class: 'md-chip' }, icon('box'), el('b', { text: count(rows.length) }), rows.length === 1 ? 'model' : 'models'),
      el('span', { class: 'md-chip', title: 'models whose outputs agree with the reference implementation' }, icon('done'), el('b', { text: count(verified) }), 'verified'),
      recommended ? el('span', { class: 'md-chip', dataset: { tone: 'recommended' }, title: recommended.why }, icon('sparkle'), el('b', { text: recommended.model }), 'for this machine') : '',
      feed && !controlOn(context) ? el('span', { class: 'md-chip', title: 'Control is off for this page: each button copies its command.' }, icon('copy'), 'buttons copy commands') : '',
      rows.length === 0 ? el('span', { class: 'md-chip', text: 'the registry lists no model' }) : '',
    );
    list.hidden = rows.length === 0;
  };

  const read = async () => {
    const [models, options] = await Promise.allSettled([context.api.get('models'), feed ? opsOptions(['datasets']) : Promise.resolve(null)]);
    const failures = [];

    if (models.status === 'fulfilled') {
      rows = models.value?.models ?? [];
      recommended = models.value?.recommended ?? null;
    } else {
      failures.push(`The registry could not be read: ${models.reason?.message ?? models.reason}`);
    }

    if (options.status === 'fulfilled') {
      datasets = options.value?.datasets ?? datasets;
    } else {
      failures.push(`The datasets could not be read: ${options.reason?.message ?? options.reason}`);
    }

    error.hidden = failures.length === 0;
    error.replaceChildren(...failures.map((failure) => notice(failure, { tone: 'danger' })));
    draw();
  };

  // A model job that ends changes what the registry says of the model: read it again.
  const stopWatch = feed ? onJobsEnded(feed, (job) => job.group === 'models', read) : () => {};

  await read();

  if (feed) {
    drawTargets();
  }

  return {
    unmount() {
      stopWatch();
      cards.forEach((card) => card.stop());
      targetJobs?.unmount();
      feed?.stop();
    },
  };
}
