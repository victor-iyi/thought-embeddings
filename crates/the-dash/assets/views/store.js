// Store: what the store holds, browsed like a file explorer. The head gives the store's size over a bar split by
// namespace and its tiles; the explorer walks namespaces, kinds and artifacts in columns (or, in its space view, a
// sunburst of where the bytes are, with the largest artifacts and how the store filled) with an inspector of the
// artifact chosen, its files a quick look away; the foot is the housekeeping a collection
// would do. Every provenance chip opens this page on its key (`#/store/<key>`, or `#/artifact/<key>`); `?peek=` opens
// a file's quick look. One `/api/store` read when the page opens, one artifact read per selection. Read-only: the page
// never produces, moves or removes an artifact.

import { el } from '../parts/dom.js';
import { checked } from './common.js';
import { FILL } from './runs.js';
import { explorer, glyph, namespaceOf, shelves } from './store/explorer.js';
import { inspector, inspectorEmpty } from './store/inspector.js';
import { storeSpace } from './store/space.js';
import { housekeeping, overview } from './store/overview.js';
import { quickLook } from './store/peek.js';
import { adoptStoreStyles } from './store/style.js';

/** The artifacts one listing read brings for the columns and the map: the largest, up to the server's page bound. */
const LISTED = 1000;

/** The view icons: columns and space. */
const VIEW_GLYPHS = { columns: 'M2 2.5h12v11H2zM6 2.5v11M10 2.5v11', space: 'M8 1.5a6.5 6.5 0 1 1 0 13a6.5 6.5 0 1 1 0-13zM8 4.5a3.5 3.5 0 1 1 0 7a3.5 3.5 0 1 1 0-7zM8 1.5v3M14.5 8h-3' };

/** The address box: a key or its first characters, opened on Enter. */
function finder(current, context) {
  const input = el('input', { type: 'search', value: current, spellcheck: 'false', autocomplete: 'off', 'aria-label': 'Artifact key or prefix', placeholder: 'Go to a key or its first characters…', class: 'mono sx-find-input' });

  return el(
    'form',
    {
      class: 'sx-find',
      role: 'search',
      onsubmit: (event) => {
        event.preventDefault();

        const text = input.value.trim();

        if (text) {
          context.navigate(`#/store/${encodeURIComponent(text)}`);
        }
      },
    },
    glyph('M7 2.5a4.5 4.5 0 1 1 0 9a4.5 4.5 0 1 1 0-9zM10.4 10.4L13.5 13.5'),
    input,
  );
}

/** Mounts the Store page. */
export async function mount(root, context) {
  adoptStoreStyles();
  root.replaceChildren(el('div', { class: 'stack', style: FILL }, el('div', { class: 'sx-loading' }, el('p', { class: 'muted', text: 'Reading the store…' }))));

  let reply;

  try {
    reply = await context.api.get(`store?size=${LISTED}`);
  } catch (error) {
    root.replaceChildren(el('div', { class: 'empty', role: 'alert' }, el('h2', { text: 'The store could not be read' }), el('p', { class: 'mono', text: String(error?.message ?? error) })));

    return { unmount() {} };
  }

  const kinds = context.api.sourcedItems(reply.kinds, 'kind size').kept;
  const areas = context.api.sourcedItems(reply.areas, 'local area size').kept;
  // Each value is checked on its own, so one sent without its source never hides the other.
  const totals = checked(reply.totals, "the store's totals", context);
  const collection = checked(reply.collection, 'the collection report', context);
  const spaces = shelves(kinds, reply.page?.artifacts ?? []);
  const state = { view: 'columns', draw: 0, look: null, leaving: false };
  const finderBox = el('div', { class: 'sx-find-box' });
  const stage = el('div', { class: 'sx-stage' });

  const browse = explorer(spaces, context, { onKey: (key) => context.navigate(`#/store/${key}`) });
  browse.inspect(inspectorEmpty());

  const viewButton = (view, words) =>
    el('button', { type: 'button', 'aria-pressed': String(state.view === view), title: `${words} view`, 'aria-label': `${words} view`, onclick: () => setView(view) }, glyph(VIEW_GLYPHS[view]));
  const views = el('div', { class: 'segmented sx-views', role: 'group', 'aria-label': 'View' });

  /** Shows the columns or the space view, focused where the columns are. */
  const setView = (view) => {
    state.view = view;
    views.replaceChildren(viewButton('columns', 'Columns'), viewButton('space', 'Space'));

    if (view === 'space') {
      stage.replaceChildren(storeSpace(spaces, reply.page?.artifacts ?? [], null, { onKind: (space, kind) => (browse.select({ space, kind, key: null }), setView('columns')), onKey: (key) => context.navigate(`#/store/${key}`) }));
    } else {
      stage.replaceChildren(browse.columns);
    }
  };

  setView('columns');

  root.replaceChildren(
    el(
      'div',
      { class: 'stack', style: FILL },
      overview(spaces, totals, collection),
      el(
        'section',
        { class: 'sx-explorer', 'aria-label': 'Explorer' },
        el('div', { class: 'sx-toolbar' }, browse.crumbs, finderBox, views),
        stage,
      ),
      housekeeping(collection, areas),
    ),
  );

  /** Opens the quick look the route names, once. */
  const look = (key, path) => {
    if (state.look) {
      return;
    }

    state.look = quickLook(key, path, context, () => {
      state.look = null;

      // Closing it leaves the artifact's address; leaving the page closes it and keeps the new address.
      if (!state.leaving && location.hash.includes('peek=')) {
        history.replaceState(null, '', `#/store/${key}`);
      }
    });
  };

  /** Selects the artifact the route names and fills the inspector, or clears it. */
  const show = async (route) => {
    const key = route.parts[0] ?? '';
    const mine = (state.draw += 1);

    finderBox.replaceChildren(finder(key, context));
    context.setTitle(key ? `Store: ${key.slice(0, 8)}` : 'Store');

    if (!key) {
      browse.select({ key: null });
      browse.inspect(inspectorEmpty());

      return;
    }

    try {
      const artifact = context.api.sourced(await context.api.get(`artifacts/${encodeURIComponent(key)}`), 'artifact');

      if (mine !== state.draw) {
        return;
      }

      const kind = artifact.recipe?.kind ?? artifact.manifest?.recipe?.kind;
      browse.select({ space: kind ? namespaceOf(kind) : browse.state.space, kind: kind ?? browse.state.kind, key: artifact.key });
      browse.inspect(inspector(artifact, { onPeek: (path) => context.navigate(`#/store/${artifact.key}?peek=${encodeURIComponent(path)}`) }));

      if (state.view !== 'columns') {
        setView('columns');
      }

      const peeked = route.query?.get('peek');

      if (peeked) {
        look(artifact.key, peeked);
      }
    } catch (error) {
      if (mine === state.draw) {
        browse.inspect(inspectorEmpty(`No such artifact: ${String(error?.message ?? error)}`));
      }
    }
  };

  await show(context.route);

  return {
    update: show,
    unmount() {
      state.leaving = true;
      state.look?.close();
    },
  };
}
