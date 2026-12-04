// The explorer's map view: the same shelves as a treemap whose area is size on disk. At the store's top the boxes are
// namespaces holding their kinds; inside a namespace they are its kinds holding their largest artifacts. A kind's box
// opens it in the columns; an artifact's box opens its inspector.

import { count, el } from '../../parts/dom.js';
import { treemap } from '../../parts/treemap.js';
import { bytesWords } from '../common.js';
import { toneToken } from './explorer.js';

/** The artifacts of each kind a box draws one by one; the rest of a kind is one box. */
const PER_KIND = 24;

/** The namespaces as boxes holding their kinds. */
function topLevel(spaces, onKind) {
  return spaces.map((space) => ({
    name: space.name,
    value: space.bytes,
    token: toneToken(space.name),
    items: space.kinds.map((kind) => ({
      name: kind.kind.slice(space.name.length + 1) || kind.kind,
      value: kind.bytes,
      title: `${kind.kind}: ${bytesWords(kind.bytes)} in ${count(kind.artifacts)} artifacts. Open it.`,
      open: () => onKind(space.name, kind.kind),
    })),
  }));
}

/** One namespace's kinds as boxes holding their largest artifacts. */
function inside(space, onKey) {
  return space.kinds.map((kind) => {
    const shown = kind.listed.slice(0, PER_KIND);
    const rest = kind.bytes - shown.reduce((sum, artifact) => sum + artifact.bytes, 0);
    const items = shown.map((artifact) => ({ name: artifact.key.slice(0, 8), value: artifact.bytes, title: `${kind.kind} ${artifact.key.slice(0, 12)}: ${bytesWords(artifact.bytes)}, ${artifact.files} files. Open it.`, open: () => onKey(artifact.key) }));

    if (rest > 0) {
      items.push({ name: 'the rest', value: rest, title: `${kind.kind}: ${bytesWords(rest)} in ${count(Math.max(0, kind.artifacts - shown.length))} smaller artifacts` });
    }

    return { name: kind.kind.slice(space.name.length + 1) || kind.kind, value: kind.bytes, token: toneToken(space.name), items };
  });
}

/** The map of `spaces`, or of the one named `focus`; `onKind(space, kind)` and `onKey(key)` open what a box names. */
export function storeMap(spaces, focus, { onKind, onKey }) {
  const space = spaces.find((entry) => entry.name === focus);
  const groups = (space ? inside(space, onKey) : topLevel(spaces, onKind)).filter((group) => group.value > 0);
  const total = groups.reduce((sum, group) => sum + group.value, 0);

  if (groups.length === 0) {
    return el('p', { class: 'sx-empty', text: 'Nothing to draw.' });
  }

  return el(
    'figure',
    { class: 'sx-map' },
    treemap(groups, { width: 1100, height: 460, label: space ? `${space.name}: ${bytesWords(total)} by kind, then artifact` : `The store's ${bytesWords(total)} by namespace, then kind`, format: bytesWords }),
    el('figcaption', { class: 'muted small', text: space ? `Area is size on disk: each block one kind of ${space.name}, the boxes inside its largest artifacts (up to ${PER_KIND}). Click or press Enter on a box to open it.` : 'Area is size on disk: each block one namespace, the boxes inside its kinds. Click or press Enter on a kind to open it.' }),
  );
}
