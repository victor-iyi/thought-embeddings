// Operate: start work from the page. One tab per kind of work (Train, Evaluate, Validate, Test, Lens, Data), each a short
// form filled with this machine's defaults and the command it stands for; below them, every job the server holds,
// live, with its controls and its log.

import { opsOptions } from '../api.js';
import { el, notice } from '../parts/dom.js';
import { JobFeed, jobList } from '../parts/jobs.js';
import { controlOn } from '../parts/launch.js';
import { FORMS as OTHERS } from './ops/forms.js';
import { trainForm } from './ops/train.js';

/** The tabs, in order: route part, glyph, label, and what the tab is for. */
const TABS = [
  { id: 'train', glyph: '🏋️', label: 'Train', lede: 'Train one run, or several folds, seeds and arms as one matrix over every device.' },
  { id: 'evaluate', glyph: '⚖️', label: 'Evaluate', lede: "Summarise a plan's held-out scores per arm and seed." },
  { id: 'validate', glyph: '🛡️', label: 'Validate', lede: "Check a run's lineage and its held-out guard, or every run of a plan. Moves nothing." },
  { id: 'test', glyph: '🧪', label: 'Test', lede: 'Score the brain-free floors of a dataset, every fold or one.' },
  { id: 'lens', glyph: '🔭', label: 'Lens', lede: "Project a scored run's embeddings to 3D and write its property report, for Space and the run's Properties." },
  { id: 'data', glyph: '🗄️', label: 'Data', lede: 'Build a dataset into the store, or check its parse against the independent reader.' },
];

/** The forms by tab. */
const FORMS = { train: trainForm, ...OTHERS };

/** "this Mac", "this Linux machine", or "this machine", from the host the server reports. */
function machine(host) {
  return host?.os === 'macos' ? 'this Mac' : host?.os === 'linux' ? 'this Linux machine' : 'this machine';
}

/** The machine's defaults in one line, with the reasons behind a disclosure. */
function defaultsNotice(options) {
  const defaults = options.defaults ?? {};
  const why = defaults.why ?? [];
  const device = (options.devices ?? []).find((item) => item.id === defaults.device)?.label ?? defaults.device;
  const workers = defaults.devices?.length > 1 ? `a matrix on ${defaults.devices.length} devices` : null;
  const values = [device, workers, defaults.feed && `feed ${defaults.feed}`, defaults.checkpoint_secs && `a state every ${defaults.checkpoint_secs} s`].filter(Boolean);

  return notice(
    el(
      'details',
      { class: 'ops-why-box' },
      el('summary', null, el('strong', { text: `Defaults for ${machine(options.host)}: ` }), values.join(' · ')),
      why.length > 0 ? el('ul', { class: 'ops-why' }, why.map((line) => el('li', { text: line }))) : null,
    ),
  );
}

/** Mounts the Operate page. */
export async function mount(root, context) {
  const feed = new JobFeed(context).start();
  const jobs = jobList(feed, { empty: 'No jobs yet: start one above.' });
  const panel = el('section', { class: 'panel ops-panel', 'aria-label': 'Start work' });
  const tabs = el('div', { class: 'tabs', role: 'group', 'aria-label': 'Kind of work' });
  const lede = el('p', { class: 'muted' });
  const formBox = el('div');
  const defaultsBox = el('div');
  const off = controlOn(context) ? null : notice('Each form copies its command for a shell instead of starting it.', { tone: 'warning', title: 'Control is off for this page.' });
  let options = null;
  let current = null;

  root.replaceChildren(
    el(
      'div',
      { class: 'stack ops-page' },
      off,
      panel,
      el('section', { class: 'panel', 'aria-label': 'Jobs' }, el('header', null, el('h2', { text: 'Jobs' })), el('div', null, jobs.node)),
    ),
  );
  panel.append(el('div', null, tabs, lede, defaultsBox, formBox));

  const started = (list) => {
    list.forEach((job) => feed.put(job));

    if (list[0]) {
      jobs.open(list[0].id);
    }
  };

  const show = (id) => {
    const tab = TABS.find((item) => item.id === id) ?? TABS[0];

    if (current === tab.id && formBox.childElementCount > 0) {
      return;
    }

    current = tab.id;
    tabs.replaceChildren(
      ...TABS.map((item) =>
        el('button', {
          type: 'button',
          'aria-pressed': String(item.id === tab.id),
          title: item.lede,
          onclick: () => context.navigate(`#/ops/${item.id}`),
        }, el('span', { class: 'ops-tab-glyph', 'aria-hidden': 'true', text: item.glyph }), item.label),
      ),
    );
    lede.textContent = tab.lede;

    if (options) {
      formBox.replaceChildren(FORMS[tab.id](context, options, started));
    }
  };

  show(context.route.parts[0]);

  try {
    options = await opsOptions(['host', 'devices', 'experiments', 'datasets', 'defaults', 'limits']);
    defaultsBox.replaceChildren(defaultsNotice(options));
    current = null;
    show(context.route.parts[0]);
  } catch (error) {
    formBox.replaceChildren(notice(String(error?.message ?? error), { tone: 'danger', title: 'The launch options could not be read.' }));
  }

  return {
    update(route) {
      show(route.parts[0]);
    },
    unmount() {
      jobs.unmount();
      feed.stop();
    },
  };
}
