// Sync: the remote tier. Where it is and whether it answers, a folder to use instead, and two jobs: read its status,
// or push every local artifact it lacks. Each job's log shows below the buttons.

import { opsCommand, opsOptions } from '../api.js';
import { el, icon, notice } from '../parts/dom.js';
import { JobFeed, jobList, onJobsEnded } from '../parts/jobs.js';
import { confirmDialog, field, launcher } from '../parts/launch.js';
import { bytesWords } from './common.js';

/** The kinds of job this page starts. */
const KINDS = new Set(['store_push', 'store_status']);

/** Whether the tier answers, as a chip in the job states' colours. */
function reachableChip(reachable) {
  return el('span', { class: 'chip job', dataset: { job: reachable ? 'succeeded' : 'failed' } }, icon(reachable ? 'check' : 'cross'), reachable ? 'yes' : 'no: the folder does not answer');
}

/** The tier's state as a fact list. */
function tierFacts(remote, store) {
  const configured = remote?.configured === true;
  const reachable = remote?.reachable === true;

  return el(
    'div',
    { class: 'facts' },
    el('div', { class: 'fact' }, el('span', { class: 'fact-label', text: 'Local store' }), el('span', { class: 'fact-value mono', text: store ?? 'unknown' })),
    el('div', { class: 'fact' }, el('span', { class: 'fact-label', text: 'Remote tier' }), el('span', { class: 'fact-value mono wrap-anywhere', text: configured ? remote.path : 'not configured' })),
    el(
      'div',
      { class: 'fact' },
      el('span', { class: 'fact-label', text: 'Reachable' }),
      el(
        'span',
        { class: 'fact-value' },
        configured
          ? reachableChip(reachable)
          : el('span', { class: 'muted', text: 'set THE_STORE_REMOTE, or name a folder below' }),
      ),
    ),
  );
}

/** Mounts the Sync page. */
export async function mount(root, context) {
  const feed = new JobFeed(context).start();
  const jobs = jobList(feed, { filter: (job) => KINDS.has(job.kind), empty: 'No sync job yet.', label: 'Sync jobs' });
  const facts = el('div', null, el('p', { class: 'muted', text: 'Reading the tier…' }));
  const state = { remote: '' };
  const input = el('input', {
    type: 'text',
    placeholder: '/absolute/path/to/a/folder',
    spellcheck: 'false',
    autocomplete: 'off',
    oninput: (event) => {
      state.remote = event.target.value.trim();
      status.refresh();
      push.refresh();
    },
  });

  // An empty field means the configured tier; a named one must be absolute, as the command line requires.
  const remoteOf = () => {
    if (state.remote && !state.remote.startsWith('/') && !/^[A-Za-z]:[\\/]/.test(state.remote)) {
      return { error: 'The folder must be an absolute path.' };
    }

    return { remote: state.remote || undefined };
  };

  const action = (kind) => () => {
    const remote = remoteOf();

    return remote.error ? remote : [{ kind, ...remote }];
  };

  const started = (list) => {
    list.forEach((job) => feed.put(job));

    if (list[0]) {
      jobs.open(list[0].id);
    }
  };

  const status = launcher(context, { label: 'Check status', actions: action('store_status'), onStarted: started });
  const push = launcher(context, {
    label: 'Push to remote',
    actions: action('store_push'),
    confirm: async ([wanted]) => {
      // The free space is read once, here, rather than with every preview: the tier is often a slow mount.
      const command = await opsCommand(wanted, { free: true }).catch(() => null);
      const free = typeof command?.free_bytes === 'number' ? ` That disk has ${bytesWords(command.free_bytes)} free.` : '';

      return confirmDialog({
        title: 'Push the store to the remote tier?',
        body: `Every local artifact the tier lacks is uploaded to ${wanted.remote ?? 'the configured tier'}.${free}`,
        ok: 'Push',
      });
    },
    onStarted: started,
  });

  root.replaceChildren(
    el(
      'div',
      { class: 'stack ops-page' },
      el('section', { class: 'panel', 'aria-label': 'Remote tier' }, el('header', null, el('h2', { text: 'Remote tier' })), el('div', null, facts)),
      el(
        'section',
        { class: 'panel', 'aria-label': 'Sync' },
        el('header', null, el('h2', { text: 'Sync' })),
        el(
          'div',
          { class: 'stack' },
          el(
            'p',
            { class: 'muted' },
            'Push uploads every artifact in the local store that the remote tier lacks, so another machine can read it. On a Google Drive folder, Drive keeps a local copy of each file it uploads: the disk is freed only once its download is removed (Finder, right-click, Remove download).',
          ),
          field('Remote folder', input, 'Leave empty for the configured tier; or the absolute path of an empty folder, or of one a push made before (never the store or the workspace), such as a Google Drive folder.'),
          el('div', { class: 'ops-pair' }, el('div', { class: 'stack tight' }, el('h3', { text: 'Status' }), status.node), el('div', { class: 'stack tight' }, el('h3', { text: 'Push' }), push.node)),
          jobs.node,
        ),
      ),
    ),
  );

  const read = async () => {
    try {
      const options = await opsOptions(['workspace']);
      const remote = options.workspace?.remote;
      facts.replaceChildren(tierFacts(remote, options.workspace?.store));

      if (remote?.configured) {
        input.placeholder = remote.path;
      }
    } catch (error) {
      facts.replaceChildren(notice(String(error?.message ?? error), { tone: 'danger', title: 'The tier could not be read.' }));
    }
  };

  // A sync job that ends may change what the tier holds or whether it answers: read it again.
  const stopWatch = onJobsEnded(feed, (job) => KINDS.has(job.kind), read);
  await read();

  return {
    unmount() {
      stopWatch();
      jobs.unmount();
      feed.stop();
    },
  };
}
