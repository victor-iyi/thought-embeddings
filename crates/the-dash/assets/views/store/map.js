// The store at a glance, from one page of its listing (the largest artifacts, each with its kind): a treemap of sizes
// by kind then artifact, and a tree (kind -> artifact -> files) whose files are read when an artifact is opened.

import { count, el } from '../../parts/dom.js';
import { treemap } from '../../parts/treemap.js';
import { bytesWords } from '../common.js';
import { panel } from '../run/data.js';

/** The artifacts of each kind a treemap draws one by one; the rest of a kind is one box. */
const PER_KIND = 24;

/** `listed` (a page of artifacts) grouped by kind, each kind's total taken from `kinds` (the whole store's). */
function grouped(listed, kinds) {
  const byKind = new Map(kinds.map((kind) => [kind.kind, { name: kind.kind, value: kind.bytes, artifacts: kind.artifacts, listed: [] }]));

  for (const artifact of listed) {
    if (!byKind.has(artifact.kind)) {
      byKind.set(artifact.kind, { name: artifact.kind, value: 0, artifacts: 0, listed: [] });
    }

    byKind.get(artifact.kind).listed.push(artifact);
  }

  return [...byKind.values()].filter((group) => group.value > 0).sort((a, b) => b.value - a.value);
}

/** The treemap of `groups`, each artifact opening its card through `navigate`. */
function sizesMap(groups, navigate) {
  const shaped = groups.map((group) => {
    const shown = group.listed.slice(0, PER_KIND);
    const rest = group.value - shown.reduce((sum, a) => sum + a.bytes, 0);
    const items = shown.map((a) => ({ name: a.key.slice(0, 8), value: a.bytes, title: `${group.name} ${a.key.slice(0, 12)}: ${bytesWords(a.bytes)}, ${a.files} files${a.pins.length ? `, pinned as ${a.pins.join(', ')}` : ''}`, open: () => navigate(`#/store/${a.key}`) }));

    if (rest > 0) {
      items.push({ name: 'the rest', value: rest, title: `${group.name}: ${bytesWords(rest)} in ${count(Math.max(0, group.artifacts - shown.length))} smaller artifacts` });
    }

    return { name: group.name, value: group.value, items };
  });
  const total = groups.reduce((sum, g) => sum + g.value, 0);

  return el(
    'figure',
    { class: 'stack tight' },
    treemap(shaped, { width: 960, height: 420, label: `The store's ${bytesWords(total)} by kind, then by artifact`, format: bytesWords }),
    el('figcaption', { class: 'muted small', text: `Area is size on disk. Each coloured block is one kind of artifact; the boxes inside are its largest artifacts (up to ${PER_KIND}), the rest of the kind one box. Click or press Enter on an artifact's box to open it.` }),
  );
}

/** One artifact in the tree: its row, and its files once opened. */
function artifactNode(artifact, context) {
  const files = el('div', { class: 'stack tight' }, el('p', { class: 'muted small', text: 'Reading its files…' }));
  const node = el(
    'details',
    {
      ontoggle: async (event) => {
        if (!event.target.open || files.dataset.read) {
          return;
        }

        files.dataset.read = 'yes';

        try {
          const reply = await context.api.get(`artifacts/${artifact.key}`);
          files.replaceChildren(el('ul', { class: 'tree' }, (reply.manifest?.files ?? []).map((file) => el('li', { class: 'mono small' }, el('a', { href: `#/store/${artifact.key}?peek=${encodeURIComponent(file.path)}`, text: file.path }), ` · ${bytesWords(file.bytes)}`))));
        } catch (error) {
          files.replaceChildren(el('p', { role: 'alert', text: String(error?.message ?? error) }));
        }
      },
    },
    el('summary', null, el('a', { class: 'mono', href: `#/store/${artifact.key}`, text: artifact.key.slice(0, 12) }), ` · ${bytesWords(artifact.bytes)} · ${count(artifact.files)} files${artifact.pins.length ? ` · pinned as ${artifact.pins.join(', ')}` : ''}`),
    files,
  );

  return el('li', null, node);
}

/** The tree: kind -> artifact -> files. */
function tree(groups, context) {
  return el(
    'ul',
    { class: 'tree', 'aria-label': 'Artifacts by kind' },
    groups.map((group) =>
      el(
        'li',
        null,
        el(
          'details',
          null,
          el('summary', null, el('strong', { text: group.name }), ` · ${bytesWords(group.value)} in ${count(group.artifacts)} ${group.artifacts === 1 ? 'artifact' : 'artifacts'}`),
          el('ul', { class: 'tree' }, group.listed.map((artifact) => artifactNode(artifact, context))),
          group.listed.length < group.artifacts ? el('p', { class: 'muted small', text: `The ${count(group.listed.length)} largest of ${count(group.artifacts)}; the rest are smaller.` }) : null,
        ),
      ),
    ),
  );
}

/** The store at a glance from `reply` (an `/api/store` read with a page of artifacts). */
export function storeMap(reply, context) {
  const listed = reply.page?.artifacts ?? [];
  const groups = grouped(listed, reply.kinds ?? []);

  if (groups.length === 0) {
    return panel('What is in the store', el('p', { class: 'muted', text: 'The store holds no artifact.' }), true);
  }

  return panel(
    'What is in the store',
    el(
      'div',
      { class: 'stack' },
      sizesMap(groups, context.navigate),
      el('h3', { text: 'By kind, then artifact, then file' }),
      tree(groups, context),
      reply.page && reply.page.matching > listed.length ? el('p', { class: 'muted small', text: `The ${count(listed.length)} largest of ${count(reply.page.matching)} artifacts are listed; \`the store ls\` prints them all.` }) : null,
    ),
    true,
  );
}
