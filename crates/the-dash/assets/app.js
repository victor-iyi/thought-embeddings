// The page shell: the rail in four groups, the top bar (title, counts, the go-to palette, the live pill, control, the
// theme switch), the page's intro (its group and its question), a loading placeholder while a page opens, routing by
// the address's fragment, and the one event stream every page shares. Pages are the modules under `views/`;
// each exports `mount(root, context)` and may return `{ update(route), unmount() }`. A page whose module cannot be
// read shows a "not available" panel, so a build that lacks a page still opens every other one.

import { ApiError, Stream, control, controlToken, get, sourced, sourcedItems } from './api.js';
import { ColumnStore } from './columns.js';
import { inlined } from './snapshot.js';
import { livePill, stateChip, STATES } from './parts/chips.js';
import { applyTheme, count, cutParts, el, emptyState, goTo, icon, pathIcon, skeleton, storedTheme, themeSwitch } from './parts/dom.js';
import { arrive, leave, pageTurn, turns } from './parts/flow.js';
import { palette } from './parts/palette.js';

/** The rail's groups, in order: what each group of pages is for. */
const GROUPS = [
  { id: 'watch', label: 'Watch' },
  { id: 'understand', label: 'Understand' },
  { id: 'operate', label: 'Operate' },
  { id: 'store', label: 'Store' },
];

/**
 * The pages of the rail, in order: route, label, group, the one question the page answers, view module, the icon's
 * path data, and whether only a server has it.
 */
const ALL_PAGES = [
  { route: 'now', label: 'Now', group: 'watch', question: 'What is training right now, and is anything wrong?', view: 'now', path: 'M1.5 8.5h3l2-5 3 9 2-4h3' },
  { route: 'runs', label: 'Runs', group: 'watch', question: 'Which runs exist, how did each end, and what did it score?', view: 'runs', path: 'M2 3.5h12M2 8h12M2 12.5h12' },
  { route: 'matrix', label: 'Matrix', group: 'watch', question: 'How does each arm do across folds and seeds?', view: 'matrix', path: 'M2 2h5v5H2zM9 2h5v5H9zM2 9h5v5H2zM9 9h5v5H9z' },
  { route: 'compare', label: 'Compare', group: 'watch', question: 'How do these runs differ, curve by curve and space by space?', view: 'compare', path: 'M1.5 12l4-5 3 3 6-7M1.5 13.5h13' },
  { route: 'signals', label: 'Signals', group: 'understand', question: 'What do the recordings hold, channel by channel and word by word?', view: 'signals', live: true, path: 'M1.5 8h2l1.5-4.5 2 9 2-7 1.5 4.5 1-2h3' },
  { route: 'space', label: 'Space', group: 'understand', question: "Where do a run's thought embeddings fall, and what lies near each?", view: 'space', live: true, path: 'M6 10.5L2 13.5M6 10.5V2.5M6 10.5l8 2.5M9.5 5.5h.01M11.5 8.5h.01M3.5 6.5h.01M8.5 8h.01' },
  { route: 'ops', label: 'Operate', group: 'operate', question: 'What should run next? Start it here and follow its jobs.', view: 'ops', live: true, path: 'M2 4h6M11 4h3M2 8h2M7 8h7M2 12h8M13 12h1M9.5 2.5v3M5.5 6.5v3M11.5 10.5v3' },
  { route: 'models', label: 'Models', group: 'operate', question: 'Which text models are here, and has each passed its parity gate?', view: 'models', path: 'M8 1.5l6 3.2v6.6L8 14.5l-6-3.2V4.7zM8 8l6-3.3M8 8L2 4.7M8 8v6.5' },
  { route: 'devices', label: 'Devices', group: 'operate', question: 'Which devices can train, and how busy is each?', view: 'devices', path: 'M4 4h8v8H4zM6 1.5v2.5M10 1.5v2.5M6 12v2.5M10 12v2.5M1.5 6H4M1.5 10H4M12 6h2.5M12 10h2.5' },
  { route: 'library', label: 'Library', group: 'store', question: 'Which parts can a recipe be built from?', view: 'library', path: 'M2.5 2v12M5.5 2v12M8.5 2.5l4 11.5M2 14h12' },
  { route: 'store', label: 'Store', group: 'store', question: 'What does the store hold, how large is it, and what made it?', view: 'store', path: 'M2.5 4c0-1.4 2.5-2.5 5.5-2.5s5.5 1.1 5.5 2.5v8c0 1.4-2.5 2.5-5.5 2.5S2.5 13.4 2.5 12zM2.5 4c0 1.4 2.5 2.5 5.5 2.5s5.5-1.1 5.5-2.5M2.5 8c0 1.4 2.5 2.5 5.5 2.5s5.5-1.1 5.5-2.5' },
  { route: 'sync', label: 'Sync', group: 'store', question: 'Is this store in step with its remote?', view: 'sync', live: true, path: 'M13.5 6.5A5.6 5.6 0 0 0 3.2 5M2.5 2v3.2h3.2M2.5 9.5A5.6 5.6 0 0 0 12.8 11M13.5 14v-3.2h-3.2' },
];

/** Operate's forms, each a place the palette can go to. */
const OPS_TABS = [
  ['train', 'Train'],
  ['evaluate', 'Evaluate'],
  ['validate', 'Validate'],
  ['test', 'Test'],
  ['lens', 'Lens'],
  ['data', 'Data'],
];

// A snapshot has no server to start a job on or to sync: its pages that only start work are left out.
/** The pages this page shows: every page on a server, those that need none in a snapshot. */
const PAGES = ALL_PAGES.filter((page) => !page.live || !inlined());

/** Routes that are not in the rail, and the rail entry each highlights. */
const INNER = {
  run: { view: 'run', within: 'runs', label: 'Run', group: 'watch', question: 'How did this run train, and what did it score on data it never saw?' },
  artifact: { view: 'store', within: 'store', label: 'Artifact', group: 'store', question: 'What is this artifact, what made it, and what does it hold?' },
};

/** How long the page waits for the stream's first `runs` and `now` messages before it reads them itself. */
const FIRST_MESSAGES_MS = 3000;

/** The states the top bar counts, in the order it shows them. */
const COUNTED = ['running', 'paused', 'preparing', 'finishing', 'stale', 'failed', 'stopped'];

/** The route the address's fragment names: `#/page/part/part?key=value`. */
export function route(hash = location.hash) {
  const text = hash.replace(/^#\/?/, '');
  const [path, query = ''] = text.split('?');
  const parts = path.split('/').filter(Boolean).map(decodeURIComponent);
  const page = parts.shift() ?? 'now';
  const known = PAGES.find((entry) => entry.route === page) ?? (INNER[page] ? { route: page, ...INNER[page] } : null);

  return { page: known ? page : 'now', entry: known ?? PAGES[0], parts, query: new URLSearchParams(query) };
}

/** The shell's state shared with every page. */
const shell = {
  meta: null,
  now: null,
  stream: new Stream(),
  columns: new ColumnStore(),
  view: null,
  mounted: null,
  address: null,
};

/** The elements of the shell that change. */
const parts = {
  title: el('h1', { class: 'title cut', title: 'Now' }, cutParts('Now')),
  counts: el('div', { class: 'counts', 'aria-label': 'Runs by state' }),
  pill: el('span'),
  control: el('span', { class: 'control' }),
  banner: el('div', { class: 'banner', role: 'status', hidden: true }),
  intro: el('div', { class: 'page-intro' }),
  main: el('main', { class: 'main', id: 'main', tabindex: -1 }),
  rail: el('nav', { class: 'rail', id: 'pages', 'aria-label': 'Pages', dataset: { open: 'false' } }),
  menu: el('button', {
    type: 'button',
    class: 'button icon-only menu-button',
    'aria-controls': 'pages',
    'aria-expanded': 'false',
    'aria-label': 'Pages',
    title: 'Pages',
    onclick: () => openMenu(parts.menu.getAttribute('aria-expanded') !== 'true'),
  }, icon('menu')),
  version: el('span', { class: 'muted' }),
  theme: themeSwitch(),
  palette: null,
};

/** Builds the shell into `root`. */
function build(root) {
  for (const group of GROUPS) {
    const pages = PAGES.filter((page) => page.group === group.id);

    if (pages.length === 0) {
      continue;
    }

    const heading = `rail-${group.id}`;

    parts.rail.append(
      el(
        'div',
        { class: 'rail-group', role: 'group', 'aria-labelledby': heading },
        el('span', { class: 'rail-heading', id: heading, text: group.label }),
        pages.map((page) =>
          el(
            'a',
            { href: `#/${page.route}`, title: page.label, dataset: { route: page.route }, onclick: () => openMenu(false) },
            pathIcon({ d: page.path, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }),
            el('span', { class: 'rail-label', text: page.label }),
          ),
        ),
      ),
    );
  }

  parts.rail.append(el('div', { class: 'rail-foot' }, parts.version, el('a', { href: 'assets/kit.html', text: 'Component kit' })));

  // A button, not a link: the fragment is the router's, so a link to `#main` would change page.
  const skip = el('button', { type: 'button', class: 'skip', text: 'Skip to the page', onclick: () => parts.main.focus() });

  // The go-to palette: every page, Operate's forms and every run by name, opened by its button, Ctrl or Cmd with K,
  // or `/`.
  const groupOf = (id) => GROUPS.find((group) => group.id === id)?.label ?? 'page';
  const forms = PAGES.some((page) => page.route === 'ops') ? OPS_TABS.map(([tab, label]) => ({ label: `Operate: ${label}`, hint: 'form', hash: `#/ops/${tab}` })) : [];
  parts.palette = palette({
    pages: () => [...PAGES.map((page) => ({ label: page.label, hint: groupOf(page.group), hash: `#/${page.route}`, path: page.path })), ...forms],
    runs: () => [...shell.stream.runs.values()].map((run) => ({ label: run.name ?? run.key, hint: run.state, hash: `#/run/${encodeURIComponent(run.key)}` })),
    navigate: (hash) => (location.hash = hash),
  });

  root.replaceChildren(
    skip,
    el(
      'div',
      { class: 'shell' },
      el(
        'aside',
        { class: 'side' },
        el('a', { class: 'brand', href: '#/now', title: 'thought-embeddings' }, el('span', { class: 'mark', 'aria-hidden': 'true', text: 'the' }), el('span', { class: 'brand-name', text: 'thought-embeddings' })),
        parts.rail,
      ),
      el('header', { class: 'topbar' }, parts.menu, parts.title, parts.counts, parts.palette.button, parts.pill, parts.control, parts.theme),
      el('div', { class: 'shell-main' }, parts.banner, parts.intro, parts.main),
    ),
    parts.palette.dialog,
  );

  // On a phone the theme switch moves into the pages menu, so the top bar keeps two short lines.
  const phone = matchMedia('(max-width: 760px)');
  const placeTheme = () => (phone.matches ? parts.rail.querySelector('.rail-foot') : parts.control).after(parts.theme);
  phone.addEventListener('change', placeTheme);
  placeTheme();

  // On a phone the rail is a menu: Escape or a click outside it closes it.
  addEventListener('keydown', (event) => {
    if (event.key === 'Escape') {
      openMenu(false);
    }
  });
  addEventListener('click', (event) => {
    if (!parts.rail.contains(event.target) && !parts.menu.contains(event.target)) {
      openMenu(false);
    }
  });
}

/** Opens or closes the pages menu that stands in for the rail on a phone. */
function openMenu(open) {
  const top = parts.menu.closest('.topbar')?.getBoundingClientRect().bottom ?? 0;
  parts.rail.style.setProperty('--menu-top', `${Math.round(top + 4)}px`);
  parts.rail.dataset.open = String(open);
  parts.menu.setAttribute('aria-expanded', String(open));
}

/** Rewrites the top bar's counts from a `now` message. */
function showCounts(now) {
  const counts = now?.counts ?? {};
  const chips = COUNTED.filter((state) => counts[state] > 0).map((state) => {
    const chip = stateChip(state);
    chip.title = `${counts[state]} ${STATES[state].word}`;
    chip.lastChild.replaceWith(el('span', { text: count(counts[state]) }), el('span', { class: 'count-word', text: ` ${STATES[state].word}` }));
    return chip;
  });

  parts.counts.replaceChildren(...chips);
}

/** Rewrites the live pill from the newest heartbeat. */
function showPill() {
  parts.pill.replaceChildren(livePill(shell.now?.heartbeat_unix_ms ?? null));
}

/** Shows whether this page can control runs, and how to do it when it cannot. */
function showControl() {
  const on = shell.meta?.control === true && controlToken() !== null;
  const node = el(
    'span',
    { class: 'chip', title: on ? 'pause, resume, stop and seal are on for this page' : 'control is off: the run pages show the command to copy' },
    icon(on ? 'play' : 'slashed'),
    el('span', { class: 'control-word', text: on ? 'control on' : 'control off' }),
  );
  node.classList.add('plain');
  parts.control.replaceChildren(node);
}

/**
 * Shows the banner that says the live stream is down, and empties it while the stream is open, so nothing that reads
 * the page's text (a screen reader, a text extraction) hears "closed" while the stream is up.
 */
function showStream(status) {
  if (status === 'open') {
    parts.banner.hidden = true;
    parts.banner.replaceChildren();

    return;
  }

  parts.banner.hidden = false;
  parts.banner.replaceChildren(icon('warning'), status === 'connecting' ? 'The live stream is reconnecting; what you see may be behind.' : 'The live stream is closed.');
}

/** Writes `text` as the top bar's title, cut in the middle when the bar is short of room, and as the tab's title. */
function showTitle(text) {
  parts.title.replaceChildren(...cutParts(text));
  parts.title.title = text;
  document.title = `${text} · thought-embeddings`;
}

/** What every page receives. */
function context(current) {
  return {
    route: current,
    meta: shell.meta,
    now: shell.now,
    stream: shell.stream,
    columns: shell.columns,
    api: { get, control, sourced, sourcedItems, ApiError },
    navigate: (hash) => (location.hash = hash),
    setTitle: (text) => showTitle(text),
  };
}

/** Shows the page the address names, reusing a mounted page of the same view. */
async function navigate() {
  const current = route();
  const view = current.entry.view;
  const label = current.entry.label;

  for (const link of parts.rail.querySelectorAll('a[data-route]')) {
    const active = link.dataset.route === (current.entry.within ?? current.page);
    link.toggleAttribute('aria-current', false);

    if (active) {
      link.setAttribute('aria-current', 'page');
    }
  }

  showTitle(label);
  showIntro(current.entry);

  // An address is its path without the query, so a page that writes its filters into the address keeps one place.
  const address = location.hash.split('?')[0];

  if (shell.address && shell.address !== address) {
    leave(shell.address);
  }

  shell.address = address;

  if (shell.view === view && shell.mounted?.update) {
    shell.mounted.update(current);
    return;
  }

  shell.view = view;
  await pageTurn(() => open(view, label, current));

  if (shell.view === view) {
    arrive(address);
  }
}

/** Replaces the page with `view`'s: a placeholder while its module loads, then the page itself. */
async function open(view, label, current) {
  shell.mounted?.unmount?.();
  shell.mounted = null;
  // A placeholder holds the page's place while its module loads and its first read comes back.
  parts.main.replaceChildren(skeleton({ label: `Loading ${label}` }));
  parts.main.classList.remove('entering');

  // Where pages turn, the turn is the page's entrance; elsewhere it settles in on its own.
  if (!turns()) {
    void parts.main.offsetWidth;
    parts.main.classList.add('entering');
  }

  let module;

  try {
    module = await loadView(view);
  } catch (error) {
    console.error(error);

    if (shell.view === view) {
      parts.main.replaceChildren(unavailable(label));
    }

    return;
  }

  // Another page was asked for while this one loaded.
  if (shell.view !== view) {
    return;
  }

  try {
    if (typeof module.mount !== 'function') {
      parts.main.replaceChildren(emptyState({ title: label, body: 'This page has nothing to show yet.' }));
      return;
    }

    shell.mounted = (await module.mount(parts.main, context(current))) ?? null;
  } catch (error) {
    console.error(error);
    parts.main.replaceChildren(emptyState({ title: `${label} could not open`, body: String(error?.message ?? error), glyph: 'cross', role: 'alert', mono: true, actions: [goTo('Go to Now', '#/now', { kind: 'secondary' })] }));
  }
}

/**
 * A page's module, asked again once under a second address when the first fetch fails: a browser remembers a failed
 * module for the life of the page, and a socket it opened early can be answered with the refusal of a head that never
 * came.
 */
async function loadView(view) {
  try {
    return await import(`./views/${view}.js`);
  } catch (error) {
    console.warn(`the ${view} page did not load; asking once more`, error);

    return import(`./views/${view}.js?again`);
  }
}

/** Writes the page's intro: its group and the one question it answers. */
function showIntro(entry) {
  const group = GROUPS.find((item) => item.id === entry.group);

  parts.intro.hidden = !entry.question;
  parts.intro.replaceChildren(group ? el('span', { class: 'page-group', text: group.label }) : null, el('p', { class: 'page-question', text: entry.question ?? '' }));
}

/** The panel a page shows when its module cannot be read: this build has no such page, or it failed to load. */
function unavailable(label) {
  return emptyState({
    title: `${label} is not available`,
    body: 'This build of the dashboard could not load the page. It may not ship it yet; every other page still works.',
    glyph: 'warning',
    actions: [goTo('Go to Now', '#/now', { kind: 'secondary' })],
  });
}

/**
 * The stream's first `runs` and `now` messages, which the server sends as a stream opens; `null` when the stream
 * closes or they do not come in time, and at once in a snapshot, which has no stream.
 */
function firstMessages(stream) {
  if (inlined()) {
    return Promise.resolve(null);
  }

  return new Promise((resolve) => {
    const seen = { runs: false, now: null };
    const listeners = [];
    const finish = (value) => {
      for (const [name, listener] of listeners) {
        stream.removeEventListener(name, listener);
      }

      clearTimeout(timer);
      resolve(value);
    };
    const listen = (name, listener) => {
      listeners.push([name, listener]);
      stream.addEventListener(name, listener);
    };
    const timer = setTimeout(() => finish(null), FIRST_MESSAGES_MS);
    const done = () => seen.runs && seen.now && finish(seen);

    listen('runs', () => {
      seen.runs = true;
      done();
    });
    listen('now', (event) => {
      seen.now = event.detail;
      done();
    });
    listen('status', (event) => event.detail === 'closed' && finish(null));
  });
}

/** Starts the page: the theme, the shell, the stream and its first messages (or the two reads they stand for), and the router. */
async function start() {
  applyTheme(storedTheme());
  build(document.getElementById('app'));

  shell.stream.addEventListener('now', (event) => {
    shell.now = event.detail;
    showCounts(shell.now);
    showPill();
  });
  shell.stream.addEventListener('status', (event) => showStream(event.detail));
  shell.stream.addEventListener('line', (event) => shell.columns.add(event.detail));

  // The stream opens at once, and its first messages are the run list and the `now` data; from then on its `runs` and
  // `now` messages keep them current. `meta` reads no store file and goes out beside it.
  const first = firstMessages(shell.stream);
  shell.stream.open();
  const [meta, opened] = await Promise.allSettled([get('meta'), first]);
  shell.meta = meta.status === 'fulfilled' ? meta.value : null;

  if (opened.status === 'fulfilled' && opened.value) {
    shell.now = opened.value.now;
  } else {
    // Where the stream cannot open (and in a snapshot), the page reads both itself, as before.
    const [now, runs] = await Promise.allSettled([get('now'), get('runs')]);
    shell.now = now.status === 'fulfilled' ? now.value : null;

    if (runs.status === 'fulfilled') {
      shell.stream.seed(Array.isArray(runs.value) ? runs.value : (runs.value?.runs ?? []));
    }
  }

  parts.version.textContent = shell.meta ? `version ${shell.meta.version}` : 'offline';
  showCounts(shell.now);
  showPill();
  showControl();

  // The pill's age is the only thing a clock moves; it reads nothing from the server.
  setInterval(showPill, 1000);

  addEventListener('hashchange', navigate);
  await navigate();
}

start();
