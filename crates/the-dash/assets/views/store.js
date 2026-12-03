// Store: paste a key or a prefix to read an artifact: its manifest, its recipe, its files (each one a peek away), and
// the pins that reach it. Every provenance chip and every lineage node opens this page on its key (`#/store/<key>`,
// or `#/artifact/<key>`). Below it, the store at a glance (a treemap and a tree of its largest artifacts by kind), its
// sizes by kind and by local area, and what a collection would free, all from one `/api/store` read when the page
// opens. Read-only: the page never produces, moves or removes an artifact.

import { provenanceChip, sourceKey, badge } from '../parts/chips.js';
import { count, el } from '../parts/dom.js';
import { progressBar } from '../parts/strip.js';
import { dataTable, tableSwitch } from '../parts/table.js';
import { bytesWords, checked, copyable, liveChip, unsourced } from './common.js';
import { FILL, when } from './runs.js';
import { fact, facts, panel } from './run/data.js';
import { storeMap } from './store/map.js';
import { peekPanel } from './store/peek.js';

/** The artifacts one listing read brings for the map and the tree: the largest, up to the server's page bound. */
const LISTED = 1000;

/** The form that takes a key or a prefix and opens it. */
function finder(current, context) {
  const input = el('input', { type: 'text', value: current, spellcheck: 'false', autocomplete: 'off', 'aria-label': 'Artifact key or prefix', placeholder: 'a key or the first characters of one', style: { width: 'min(100%, 36em)' }, class: 'mono' });
  const form = el(
    'form',
    {
      class: 'row',
      onsubmit: (event) => {
        event.preventDefault();

        const text = input.value.trim();

        if (text) {
          context.navigate(`#/store/${encodeURIComponent(text)}`);
        }
      },
    },
    input,
    el('button', { type: 'submit', class: 'button', text: 'Open' }),
  );

  return form;
}

/** Style that lets a long hexadecimal digest wrap inside a phone's width instead of widening the page. */
const WRAP = { 'overflow-wrap': 'anywhere' };

/** A key as text that wraps, with a button that copies it. */
function keyLine(key) {
  return el(
    'div',
    { class: 'row' },
    el('code', { text: key, style: WRAP }),
    el('button', { type: 'button', class: 'button', 'aria-label': `copy ${key}`, text: 'Copy', onclick: () => navigator.clipboard?.writeText(key) }),
  );
}

/** What the artifact is: its kind, key, size, where it is and how it was made. */
function summary(reply) {
  const manifest = reply.manifest ?? {};

  return panel(
    'Artifact',
    el(
      'div',
      { class: 'stack', style: FILL },
      el('p', { class: 'row answer' }, el('span', { text: manifest.recipe?.kind ?? 'unknown kind' }), reply.local ? el('span', { class: 'chip', title: 'the files are here', text: 'in this store' }) : badge('warning', 'on the tier only', 'the files are on the remote tier and not in this store')),
      keyLine(reply.key),
      fact('size', bytesWords(reply.bytes, { exact: true })),
      fact('written', when(manifest.created_unix_ms)),
      fact('determinism', manifest.determinism ?? 'not recorded'),
      fact('output', manifest.output ? el('span', { class: 'mono', style: WRAP, text: manifest.output }) : 'not recorded'),
    ),
  );
}

/** The recipe: the producer, its parameters, and the inputs, each of which opens this page on its own key. */
function recipePanel(reply) {
  const recipe = reply.recipe ?? {};
  const producer = recipe.producer ?? {};
  const inputs = recipe.inputs ?? [];

  return panel(
    'Recipe',
    el(
      'div',
      { class: 'stack', style: FILL },
      fact('producer', `${producer.name ?? 'unknown'} version ${producer.version ?? 'unknown'}`),
      fact('built against', producer.closure ? el('span', { class: 'mono', style: WRAP, text: producer.closure }) : 'not recorded'),
      facts('parameters', recipe.params),
      inputs.length > 0 ? el('div', null, el('p', { class: 'muted', text: `Made from ${count(inputs.length)} ${inputs.length === 1 ? 'input' : 'inputs'}:` }), el('div', { class: 'row' }, inputs.map((input) => provenanceChip(input)))) : el('p', { class: 'muted', text: 'It is made from no other artifact.' }),
    ),
  );
}

/** The files the manifest lists, each with a link that peeks inside it. */
function filesPanel(reply) {
  const files = reply.manifest?.files ?? [];

  return panel(
    'Files',
    files.length > 0
      ? dataTable({
          caption: 'Files of the artifact',
          columns: [
            { key: 'path', label: 'path', numeric: false },
            { key: 'bytes', label: 'size', unit: 'bytes', digits: 0 },
            { key: 'blake3', label: 'BLAKE3', numeric: false, format: (value) => el('span', { class: 'mono', style: WRAP, text: value ?? 'unknown' }) },
            { key: 'path', label: 'inside', numeric: false, format: (value) => el('a', { href: `#/store/${reply.key}?peek=${encodeURIComponent(value)}`, text: 'peek' }) },
          ],
          rows: files,
        })
      : el('p', { class: 'muted', text: 'The manifest lists no file.' }),
  );
}

/** The pins that reach the artifact, directly or through the inputs of what they name. */
function pinsPanel(reply) {
  const pins = reply.pins ?? [];

  return panel(
    'Pins that reach it',
    pins.length > 0
      ? dataTable({
          caption: 'Pins that name this artifact or reach it through inputs',
          columns: [
            { key: 'pin', label: 'pin', numeric: false },
            { key: 'key', label: 'pinned artifact', numeric: false, format: (value) => provenanceChip(value) },
            { key: 'direct', label: 'reaches it', numeric: false, format: (value) => (value ? 'directly' : 'through inputs') },
          ],
          rows: pins,
        })
      : el('p', { class: 'muted', text: 'No pin reaches it: a collection may remove it.' }),
  );
}

/** The shell commands that print the same sizes; none changes the store, and `gc` only reports until given `--apply`. */
function commands() {
  return el('div', { class: 'commands' }, el('p', { class: 'muted small', text: 'A shell prints the same; none of these changes the store, and `gc` only reports until given `--apply`:' }), ['the store status', 'the store ls', 'the store gc'].map((command) => copyable(command)));
}

/** One group of sizes as bars of the store's bytes, with its table switch; `name` labels each row. */
function shares(caption, rows, name, total) {
  const chart = el(
    'div',
    { class: 'stack' },
    rows.map((row) => el('div', { class: 'share-row' }, el('div', { class: 'row' }, el('span', { class: 'mono', text: row[name] }), el('span', { class: 'num', text: bytesWords(row.bytes) })), progressBar(row.bytes, total, 'byte'))),
  );
  const columns = [
    { key: name, label: name, numeric: false },
    ...(rows.some((row) => 'artifacts' in row) ? [{ key: 'artifacts', label: 'artifacts', digits: 0 }] : []),
    { key: 'bytes', label: 'size', unit: 'bytes', digits: 0 },
    { key: 'source', label: 'source', numeric: false, format: (value) => liveChip(value) },
  ];
  const switcher = tableSwitch(chart, () => dataTable({ caption, columns, rows }), caption);

  return el('div', { class: 'stack tight' }, el('div', { class: 'page-head' }, el('h3', { text: caption }), switcher.button), rows.length > 0 ? switcher.view : el('p', { class: 'muted', text: 'None.' }));
}

/** What a collection that only reports found, in words. */
function collectionWords(collection) {
  if (collection.error) {
    return el('p', { role: 'alert', text: `A collection cannot be judged here: ${collection.error}` });
  }

  return el(
    'div',
    { class: 'facts' },
    el(
      'div',
      { class: 'stat' },
      el('span', { class: 'stat-value', text: bytesWords(collection.bytes) }),
      el('span', { class: 'stat-label', text: `a collection would free this: ${count(collection.artifacts)} ${collection.artifacts === 1 ? 'artifact' : 'artifacts'} no pin reaches (${count(collection.bytes)} bytes)` }),
    ),
    fact('spared', `${count(collection.spared)} unreachable but younger than an hour`),
    fact('kept', `${count(collection.kept)} reachable from a pin`),
    fact('it would also remove', `${count(collection.stale_staging)} stale staging folders, ${count(collection.old_quarantine)} old quarantined copies`),
    fact('source', liveChip(collection.source)),
  );
}

/** The store's totals in words with their live chip; the refusal when they came without a source. */
function totalsWords(totals) {
  if (totals === false) {
    return unsourced("The store's totals");
  }

  if (!totals) {
    return el('p', { class: 'muted', text: 'The store sent no totals.' });
  }

  return el(
    'div',
    { class: 'stack tight' },
    el('div', { class: 'stat' }, el('span', { class: 'stat-value', text: bytesWords(totals.bytes) }), el('span', { class: 'stat-label', text: `in ${count(totals.artifacts)} artifacts (${count(totals.bytes)} bytes), ${count(totals.pins)} pins` })),
    el('div', { class: 'row' }, liveChip(totals.source)),
  );
}

/**
 * The store at a glance, then its sizes by kind and by local area and what a collection would free, each read live
 * with its source: one listing read for both.
 */
async function sizesPanel(context) {
  let reply;

  try {
    reply = await context.api.get(`store?size=${LISTED}`);
  } catch (error) {
    return panel('Sizes and collection', el('div', { class: 'stack' }, el('p', { class: 'muted', text: `No sizes to draw: ${String(error?.message ?? error)}.` }), commands()));
  }

  const kinds = context.api.sourcedItems(reply.kinds, 'kind size').kept;
  const areas = context.api.sourcedItems(reply.areas, 'local area size').kept;
  // Each value is checked on its own, so one sent without its source never hides the other.
  const totals = checked(reply.totals, "the store's totals", context);
  const collection = checked(reply.collection, 'the collection report', context);
  const total = totals?.bytes ?? kinds.reduce((sum, kind) => sum + (kind.bytes ?? 0), 0);

  const sizes = panel(
    'Sizes and collection',
    el(
      'div',
      { class: 'grid two' },
      el('div', { class: 'stack' }, el('h3', { text: 'The store' }), totalsWords(totals), shares('Sizes by kind', kinds, 'kind', total), shares('Sizes by local area', areas, 'area', areas.reduce((sum, area) => sum + (area.bytes ?? 0), 0))),
      el(
        'div',
        { class: 'stack' },
        el('h3', { text: 'What a collection would free' }),
        collection ? collectionWords(collection) : collection === false ? unsourced('The collection report') : el('p', { class: 'muted', text: 'The store sent no collection report.' }),
        commands(),
      ),
    ),
  );

  return el('div', { class: 'stack' }, storeMap(reply, context), sizes);
}

/** Mounts the Store page. */
export async function mount(root, context) {
  const finderBox = el('div');
  const body = el('div', { class: 'stack', style: FILL });
  const sizes = el('div', null, el('p', { class: 'muted', text: 'Reading the sizes of the store…' }));
  let draw = 0;

  // Read once when the page opens, whatever artifact it shows; the box moves with each draw.
  sizesPanel(context).then(
    (node) => sizes.replaceChildren(node),
    (error) => sizes.replaceChildren(el('p', { role: 'alert', text: String(error?.message ?? error) })),
  );

  root.replaceChildren(el('div', { class: 'stack', style: FILL }, finderBox, body));

  /** Shows the artifact the route names, or the finder and the sizes alone. */
  const show = async (route) => {
    const key = route.parts[0] ?? '';
    const mine = (draw += 1);

    finderBox.replaceChildren(finder(key, context));
    context.setTitle(key ? `Store: ${key.slice(0, 8)}` : 'Store');

    if (!key) {
      body.replaceChildren(el('p', { class: 'muted', text: 'Paste a key or the first characters of one. Every provenance chip on every page opens here.' }), sizes);
      return;
    }

    try {
      const reply = context.api.sourced(await context.api.get(`artifacts/${encodeURIComponent(key)}`), 'artifact');

      if (mine !== draw) {
        return;
      }

      const peeked = route.query?.get('peek');
      const inside = peeked ? await peekPanel(reply.key, peeked, context) : null;

      if (mine !== draw) {
        return;
      }

      body.replaceChildren(
        el('p', { class: 'row' }, 'Source:', provenanceChip(sourceKey(reply.source))),
        el('div', { class: 'grid' }, summary(reply), recipePanel(reply)),
        filesPanel(reply),
        inside,
        pinsPanel(reply),
        sizes,
      );
    } catch (error) {
      if (mine === draw) {
        body.replaceChildren(el('div', { class: 'empty', role: 'alert' }, el('h2', { text: 'No such artifact' }), el('p', { text: String(error?.message ?? error) })), sizes);
      }
    }
  };

  await show(context.route);

  return { update: show, unmount() {} };
}
