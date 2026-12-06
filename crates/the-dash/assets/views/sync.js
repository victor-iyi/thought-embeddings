// Sync: the remote tier. The head draws this store and its tier as two places joined by a link whose look says
// whether the tier answers (flowing when it does, broken when it does not, faint when none is set). Under it, the
// folder to use instead and two jobs as cards: read the tier's status, or push every local artifact it lacks. The
// jobs' logs follow as the page's activity.

import { opsCommand, opsOptions } from '../api.js';
import { count, el, notice, pathIcon, svg } from '../parts/dom.js';
import { JobFeed, jobList, onJobsEnded } from '../parts/jobs.js';
import { confirmDialog, field, launcher } from '../parts/launch.js';
import { bytesWords } from './common.js';
import { adoptSyncStyles } from './sync/style.js';

/** The kinds of job this page starts. */
const KINDS = new Set(['store_push', 'store_status']);

/** Icons of the two places and the two jobs. */
const GLYPHS = {
  local: 'M2.5 4c0-1.4 2.5-2.5 5.5-2.5s5.5 1.1 5.5 2.5v8c0 1.4-2.5 2.5-5.5 2.5S2.5 13.4 2.5 12zM2.5 4c0 1.4 2.5 2.5 5.5 2.5s5.5-1.1 5.5-2.5M2.5 8c0 1.4 2.5 2.5 5.5 2.5s5.5-1.1 5.5-2.5',
  remote: 'M4.5 12.5a3 3 0 0 1-.4-6 4.2 4.2 0 0 1 8.1-.9 3.4 3.4 0 0 1 .3 6.9z',
  status: 'M8 1.5a6.5 6.5 0 1 1 0 13a6.5 6.5 0 1 1 0-13zM8 4.5V8l2.5 1.5',
  push: 'M8 13.5V5M4.5 8.5L8 5l3.5 3.5M3 2.5h10',
};

/** A stroked icon of `d`, its class `name`. */
function glyph(d, name = 'icon') {
  return pathIcon({ d, fill: 'none', stroke: 'currentColor', 'stroke-width': 1.4, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, name);
}

/** The link between the two places, drawn in the state the tier is in. */
function link(state) {
  const words = { up: 'the tier answers', down: 'the tier does not answer', none: 'no tier is set' }[state];
  const mark = state === 'down' ? 'M-5 -5L5 5M5 -5L-5 5' : state === 'none' ? 'M-2.5 -3.5a2.8 2.8 0 1 1 3.3 2.6c-.6.2-.8.6-.8 1.2v.8M0 4.4v.3' : 'M-5 0L-1 4L5.5 -4';

  return el(
    'div',
    { class: 'sy-link', dataset: { state }, role: 'img', 'aria-label': words },
    svg(
      'svg',
      { viewBox: '0 0 200 40', preserveAspectRatio: 'none', class: 'sy-link-line', 'aria-hidden': 'true' },
      svg('line', { class: 'sy-wire', x1: 0, y1: 20, x2: 200, y2: 20 }),
      state === 'up' ? svg('line', { class: 'sy-flow', x1: 0, y1: 20, x2: 200, y2: 20 }) : null,
    ),
    el('span', { class: 'sy-link-mark' }, svg('svg', { viewBox: '-8 -8 16 16', width: 16, height: 16, 'aria-hidden': 'true' }, svg('path', { d: mark }))),
    el('span', { class: 'sy-link-words', text: words }),
  );
}

/** One of the two places: its icon, its name, its path and a line of what is known of it. */
function place(kind, title, path, note, state) {
  return el(
    'article',
    { class: 'sy-place', dataset: { kind, state } },
    el('span', { class: 'sy-place-glyph' }, glyph(GLYPHS[kind], 'sy-place-icon')),
    el('div', { class: 'sy-place-text' }, el('span', { class: 'sy-place-title', text: title }), el('code', { class: 'sy-place-path', text: path }), note ? el('span', { class: 'sy-place-note' }, note) : null),
  );
}

/** The head: this store, the link and the tier. */
function topology(remote, store, totals) {
  const configured = remote?.configured === true;
  const state = !configured ? 'none' : remote.reachable === true ? 'up' : 'down';
  const localNote = totals ? `${bytesWords(totals.bytes)} in ${count(totals.artifacts)} artifacts` : 'reading its size…';

  return el(
    'section',
    { class: 'sy-topology', 'aria-label': 'This store and its remote tier' },
    place('local', 'This store', store ?? 'unknown', localNote, 'up'),
    link(state),
    place('remote', 'Remote tier', configured ? remote.path : 'not configured', configured ? (state === 'up' ? 'answers' : 'does not answer') : 'set THE_STORE_REMOTE, or name a folder below', state),
  );
}

/** A job card: its icon, its name, what it does and its launcher. */
function jobCard(kind, title, words, node) {
  return el('article', { class: 'sy-job', dataset: { kind } }, el('header', { class: 'sy-job-head' }, el('span', { class: 'sy-job-glyph' }, glyph(GLYPHS[kind])), el('div', null, el('h3', { text: title }), el('p', { class: 'muted small', text: words }))), node);
}

/** Mounts the Sync page. */
export async function mount(root, context) {
  adoptSyncStyles();

  const feed = new JobFeed(context).start();
  const jobs = jobList(feed, { filter: (job) => KINDS.has(job.kind), empty: 'No sync job yet.', label: 'Sync jobs' });
  const head = el('div', null, el('div', { class: 'sy-topology sy-loading' }, el('p', { class: 'muted', text: 'Reading the tier…' })));
  const state = { remote: '', tier: null, store: null, totals: null };
  const input = el('input', {
    type: 'text',
    placeholder: '/absolute/path/to/a/folder',
    spellcheck: 'false',
    autocomplete: 'off',
    class: 'mono',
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

  const drawHead = () => head.replaceChildren(topology(state.tier, state.store, state.totals));

  root.replaceChildren(
    el(
      'div',
      { class: 'stack ops-page' },
      head,
      el(
        'section',
        { class: 'panel', 'aria-label': 'Sync' },
        el('header', null, el('h2', { text: 'Sync' }), el('span', { class: 'muted small', text: 'push uploads what the tier lacks, so another machine can read it' })),
        field('Remote folder', input, 'Leave empty for the configured tier; or the absolute path of an empty folder, or of one a push made before (never the store or the workspace), such as a Google Drive folder.'),
        el('div', { class: 'sy-jobs' }, jobCard('status', 'Check status', 'Reads what the tier holds and whether it answers. Changes nothing.', status.node), jobCard('push', 'Push', 'Uploads every local artifact the tier lacks. Asks first.', push.node)),
        notice('Drive keeps a local copy of each file it uploads: the disk is freed only once its download is removed (Finder, right-click, Remove download).', { tone: 'info', title: 'On a Google Drive folder.' }),
      ),
      el('section', { class: 'panel', 'aria-label': 'Activity' }, el('header', null, el('h2', { text: 'Activity' }), el('span', { class: 'muted small', text: 'each sync job, newest first, with its log' })), jobs.node),
    ),
  );

  const read = async () => {
    try {
      const options = await opsOptions(['workspace']);
      state.tier = options.workspace?.remote;
      state.store = options.workspace?.store;
      drawHead();

      if (state.tier?.configured) {
        input.placeholder = state.tier.path;
      }
    } catch (error) {
      head.replaceChildren(notice(String(error?.message ?? error), { tone: 'danger', title: 'The tier could not be read.' }));
    }
  };

  // The store's size beside it: read once, off the page's first paint.
  context.api.get('store?size=1').then(
    (reply) => {
      state.totals = reply.totals ?? null;

      if (state.tier !== null) {
        drawHead();
      }
    },
    () => {},
  );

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
