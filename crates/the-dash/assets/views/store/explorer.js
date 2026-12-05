// The store as a column browser, after a file explorer's column view: the namespaces a kind's name opens with, the
// kinds in the one selected, that kind's artifacts largest first, and the inspector of the artifact selected. Each
// column is a list the arrow keys walk (Up and Down inside it, Right into the next, Left back); its rows carry their
// share of the column's bytes as a thin bar. A kind past the first page of the listing reads its own page once.

import { count, el, pathIcon } from '../../parts/dom.js';
import { bytesWords } from '../common.js';

/** The namespaces in the order the pipeline makes them; each takes the series colour of its place. */
export const NAMESPACES = ['ingest', 'ir', 'view', 'text', 'train', 'lens', 'hub', 'verdict'];

/** The most artifacts a kind's own read lists. */
const KIND_PAGE = 1000;

/** Icon paths, on the 16-unit grid every icon uses. */
export const GLYPH = {
  folder: 'M1.5 4.2c0-.8.6-1.4 1.4-1.4h3.2l1.6 1.6h5.4c.8 0 1.4.6 1.4 1.4v6.1c0 .8-.6 1.4-1.4 1.4H2.9c-.8 0-1.4-.6-1.4-1.4z',
  kind: 'M8 1.6l5.6 3v6.8L8 14.4l-5.6-3V4.6zM2.4 4.6L8 7.7l5.6-3.1M8 7.7v6.7',
  artifact: 'M3.5 1.8h6l3 3v9.4h-9zM9.5 1.8v3h3',
  chevron: 'M6 3.5l4.5 4.5L6 12.5',
  pin: 'M10.2 1.8l4 4-1.6.4-2.4 2.4.3 2.7-1.3 1.3-2.6-2.6-3.4 3.4-.6-.6 3.4-3.4-2.6-2.6 1.3-1.3 2.7.3 2.4-2.4z',
  home: 'M2 7.2L8 2l6 5.2M3.6 6v7.5h8.8V6',
};

/** The namespace a kind belongs to: the part of its name before the first dot. */
export function namespaceOf(kind) {
  const at = String(kind).indexOf('.');

  return at > 0 ? kind.slice(0, at) : String(kind);
}

/** The colour token of namespace `name`. */
export function toneToken(name) {
  const at = NAMESPACES.indexOf(name);

  // Any other namespace is a dataset adapter's own: they share the content role's colour.
  return at < 0 ? '--role-content' : `--series-${at + 1}`;
}

/** The colour of namespace `name`, as a CSS value. */
export function tone(name) {
  return `var(${toneToken(name)})`;
}

/** A stroked icon of `d`. */
export function glyph(d, className = 'icon') {
  return pathIcon({ d, fill: 'none', stroke: 'currentColor', 'stroke-width': 1.4, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }, className);
}

/** How long ago `ms` milliseconds is, in the largest unit that fits. */
export function ago(ms) {
  const seconds = Math.max(0, ms) / 1000;
  const steps = [
    [60 * 60 * 24 * 365, 'y'],
    [60 * 60 * 24 * 7, 'w'],
    [60 * 60 * 24, 'd'],
    [60 * 60, 'h'],
    [60, 'min'],
  ];
  const [size, unit] = steps.find(([size]) => seconds >= size) ?? [1, 's'];

  return `${Math.floor(seconds / size)} ${unit} ago`;
}

/** The store's kinds grouped by namespace, largest first, each kind with the listed artifacts it has. */
export function shelves(kinds, listed) {
  const byKind = new Map(kinds.map((kind) => [kind.kind, { ...kind, listed: [] }]));

  for (const artifact of listed) {
    byKind.get(artifact.kind)?.listed.push(artifact);
  }

  const spaces = new Map();

  for (const kind of byKind.values()) {
    const name = namespaceOf(kind.kind);
    const space = spaces.get(name) ?? { name, bytes: 0, artifacts: 0, kinds: [] };
    space.bytes += kind.bytes ?? 0;
    space.artifacts += kind.artifacts ?? 0;
    space.kinds.push(kind);
    spaces.set(name, space);
  }

  const largest = (a, b) => (b.bytes ?? 0) - (a.bytes ?? 0);

  return [...spaces.values()].map((space) => ({ ...space, kinds: space.kinds.sort(largest) })).sort(largest);
}

/** One row of a column: its glyph in its tone, its name, its numbers and its share of the column. */
function row({ d, colour, name, title, meta, sub, share, selected, chevron, onSelect, mono = false }) {
  return el(
    'button',
    { type: 'button', class: 'sx-row', role: 'option', 'aria-selected': String(selected), title: title ?? name, onclick: onSelect, style: { '--tone': colour } },
    el('span', { class: 'sx-glyph' }, glyph(d)),
    el('span', { class: `sx-name${mono ? ' mono' : ''}`, text: name }),
    el('span', { class: 'sx-meta', text: meta }),
    el('span', { class: 'sx-chevron' }, chevron ? glyph(GLYPH.chevron) : null),
    sub ? el('span', { class: 'sx-sub' }, sub) : null,
    share === null || share === undefined ? null : el('span', { class: 'sx-share', 'aria-hidden': 'true' }, el('span', { style: { width: `${Math.max(1.5, share * 100).toFixed(1)}%` } })),
  );
}

/** A column: its heading, how many rows and their bytes, and its rows in a list the arrow keys walk. */
function column(heading, summary, rows, { wide = false, empty = 'Nothing here.' } = {}) {
  const list = el('div', { class: 'sx-list', role: 'listbox', 'aria-label': heading }, rows.length > 0 ? rows : el('p', { class: 'sx-empty', text: empty }));

  return el('section', { class: `sx-col${wide ? ' wide' : ''}` }, el('header', { class: 'sx-col-head' }, el('span', { text: heading }), el('span', { class: 'sx-col-sum', text: summary })), list);
}

/** Moves the focus between rows and columns with the arrow keys. */
function walk(event) {
  const current = event.target.closest?.('.sx-row');

  if (!current) {
    return;
  }

  const rows = [...current.parentElement.querySelectorAll('.sx-row')];
  const at = rows.indexOf(current);
  const columns = [...current.closest('.sx-columns').querySelectorAll('.sx-col')];
  const col = columns.indexOf(current.closest('.sx-col'));
  const focusIn = (index) => (columns[index]?.querySelector('.sx-row[aria-selected="true"]') ?? columns[index]?.querySelector('.sx-row'))?.focus();
  const moves = {
    ArrowDown: () => rows[Math.min(rows.length - 1, at + 1)]?.focus(),
    ArrowUp: () => rows[Math.max(0, at - 1)]?.focus(),
    ArrowRight: () => focusIn(col + 1),
    ArrowLeft: () => focusIn(col - 1),
  };

  if (moves[event.key]) {
    event.preventDefault();
    moves[event.key]();
  }
}

/**
 * The column browser over `spaces` (from [`shelves`]). `select({ space, kind, key })` moves the selection and redraws;
 * `onKey(key)` is called when an artifact is chosen, `inspector` is the node the last column shows.
 */
export function explorer(spaces, context, { onKey }) {
  const state = { space: spaces[0]?.name ?? null, kind: spaces[0]?.kinds[0]?.kind ?? null, key: null };
  const pages = new Map();
  const columns = el('div', { class: 'sx-columns', onkeydown: walk });
  const crumbs = el('nav', { class: 'sx-crumbs', 'aria-label': 'Where the selection is' });
  const side = el('div', { class: 'sx-col wide sx-inspector-col' });
  const total = spaces.reduce((sum, space) => sum + space.bytes, 0);

  /** The kind's artifacts: the listed ones, or its own page when the listing holds fewer than it has. */
  const artifactsOf = (kind) => {
    const page = pages.get(kind.kind);

    if (Array.isArray(page)) {
      return page;
    }

    if (!page && kind.listed.length < (kind.artifacts ?? 0)) {
      pages.set(kind.kind, 'reading');
      context.api.get(`store?kind=${encodeURIComponent(kind.kind)}&size=${KIND_PAGE}`).then(
        (reply) => {
          pages.set(kind.kind, reply.page?.artifacts ?? kind.listed);
          draw();
        },
        () => pages.set(kind.kind, kind.listed),
      );
    }

    return kind.listed;
  };

  /** Writes the breadcrumb: the store, the namespace, the kind and the artifact, each a step back. */
  const drawCrumbs = () => {
    const step = (words, onClick, d, current) => el('button', { type: 'button', class: 'sx-crumb', 'aria-current': current ? 'location' : null, onclick: onClick }, d ? glyph(d) : null, words);
    const sep = () => el('span', { class: 'sx-sep', 'aria-hidden': 'true' }, glyph(GLYPH.chevron));
    const parts = [step('store', () => select({ space: spaces[0]?.name, kind: spaces[0]?.kinds[0]?.kind, key: null }), GLYPH.home, !state.space)];

    if (state.space) {
      parts.push(sep(), step(state.space, () => select({ space: state.space, kind: null, key: null }), null, !state.kind));
    }

    if (state.kind) {
      parts.push(sep(), step(state.kind.slice(state.space.length + 1) || state.kind, () => select({ space: state.space, kind: state.kind, key: null }), null, !state.key));
    }

    if (state.key) {
      parts.push(sep(), el('span', { class: 'sx-crumb mono', 'aria-current': 'location', text: state.key.slice(0, 12) }));
    }

    crumbs.replaceChildren(...parts);
  };

  /** Redraws the columns from the state. */
  const draw = () => {
    const space = spaces.find((entry) => entry.name === state.space);
    const kind = space?.kinds.find((entry) => entry.kind === state.kind);
    const spaceRows = spaces.map((entry) =>
      row({
        d: GLYPH.folder,
        colour: tone(entry.name),
        name: entry.name,
        meta: bytesWords(entry.bytes),
        sub: `${entry.kinds.length} ${entry.kinds.length === 1 ? 'kind' : 'kinds'} · ${count(entry.artifacts)}`,
        share: total > 0 ? entry.bytes / total : 0,
        selected: entry.name === state.space,
        chevron: true,
        onSelect: () => select({ space: entry.name, kind: entry.kinds[0]?.kind ?? null, key: null }),
      }),
    );
    const kindRows = (space?.kinds ?? []).map((entry) =>
      row({
        d: GLYPH.kind,
        colour: tone(space.name),
        name: entry.kind.slice(space.name.length + 1) || entry.kind,
        title: entry.kind,
        meta: bytesWords(entry.bytes),
        sub: `${count(entry.artifacts)} ${entry.artifacts === 1 ? 'artifact' : 'artifacts'}`,
        share: space.bytes > 0 ? entry.bytes / space.bytes : 0,
        selected: entry.kind === state.kind,
        chevron: true,
        onSelect: () => select({ space: space.name, kind: entry.kind, key: null }),
      }),
    );
    const listed = kind ? artifactsOf(kind) : [];
    const largest = Math.max(1, ...listed.map((entry) => entry.bytes ?? 0));
    const artifactRows = listed.map((entry) =>
      row({
        d: GLYPH.artifact,
        colour: tone(space.name),
        name: entry.key.slice(0, 12),
        title: `${entry.key}: ${bytesWords(entry.bytes)}, ${entry.files} files${entry.pins.length ? `, pinned as ${entry.pins.join(', ')}` : ''}`,
        meta: bytesWords(entry.bytes),
        mono: true,
        sub: [
          entry.pins.length ? el('span', { class: 'sx-pin', title: `pinned as ${entry.pins.join(', ')}` }, glyph(GLYPH.pin), el('span', { text: entry.pins.length === 1 ? entry.pins[0] : `${entry.pins.length} pins` })) : null,
          `${count(entry.files)} ${entry.files === 1 ? 'file' : 'files'}`,
          Number.isFinite(entry.age_ms) ? ` · ${ago(entry.age_ms)}` : '',
        ],
        share: (entry.bytes ?? 0) / largest,
        selected: entry.key === state.key,
        onSelect: () => onKey(entry.key),
      }),
    );
    const more = kind && listed.length < kind.artifacts ? el('p', { class: 'sx-empty', text: `The ${count(listed.length)} largest of ${count(kind.artifacts)}.` }) : null;

    const third = column('Artifacts', kind ? `${count(kind.artifacts)} · ${bytesWords(kind.bytes)}` : '', artifactRows, { empty: kind ? 'Reading its artifacts…' : 'Choose a kind.' });
    third.querySelector('.sx-list').append(...(more ? [more] : []));

    columns.replaceChildren(
      column('Namespaces', `${spaces.length} · ${bytesWords(total)}`, spaceRows),
      column('Kinds', space ? `${space.kinds.length} · ${bytesWords(space.bytes)}` : '', kindRows, { empty: 'Choose a namespace.' }),
      third,
      side,
    );
    drawCrumbs();

    // Keep the selected artifact in sight when the list scrolls.
    columns.querySelector('.sx-col:nth-child(3) .sx-row[aria-selected="true"]')?.scrollIntoView({ block: 'nearest' });
  };

  /** Moves the selection to `next` and redraws. */
  const select = (next) => {
    Object.assign(state, next);
    draw();
  };

  draw();

  return {
    crumbs,
    columns,
    state,
    select,
    /** Shows `node` in the inspector column. */
    inspect(node) {
      side.replaceChildren(node);
    },
  };
}
