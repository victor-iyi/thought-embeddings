// The inspector of one artifact, the explorer's last column: its kind and key, its size and when it was written, what
// made it (the producer, its parameters, the artifacts it was made from), its files (each a peek away) and the pins
// that keep it. Everything is the artifact's own manifest, read from `/api/artifacts/{key}`.

import { badge, provenanceChip } from '../../parts/chips.js';
import { count, el, pathIcon } from '../../parts/dom.js';
import { bytesWords, written } from '../common.js';
import { flatten } from '../run/data.js';
import { when } from '../runs.js';
import { GLYPH, ago, glyph, namespaceOf, tone } from './explorer.js';

/** The parameters shown before the rest fold away. */
const PARAMS_SHOWN = 8;

/** Icons of a file by what its extension says it holds. */
const FILE_GLYPHS = {
  array: 'M2.5 2.5h11v11h-11zM2.5 6.2h11M2.5 9.8h11M6.2 2.5v11M9.8 2.5v11',
  text: 'M3.5 1.8h6l3 3v9.4h-9zM9.5 1.8v3h3M5.5 8h5M5.5 10.5h5M5.5 5.5h2',
  binary: 'M8 1.6l5.6 3v6.8L8 14.4l-5.6-3V4.6zM2.4 4.6L8 7.7l5.6-3.1M8 7.7v6.7',
  eye: 'M1.5 8s2.4-4.5 6.5-4.5S14.5 8 14.5 8 12.1 12.5 8 12.5 1.5 8 1.5 8zM8 6a2 2 0 1 1 0 4a2 2 0 1 1 0-4z',
  copy: 'M5.5 5.5h8v8h-8zM10.5 5.5V2.5h-8v8h3',
};

/** What a file holds, by its extension. */
function fileKind(path) {
  const extension = path.split('.').pop()?.toLowerCase() ?? '';

  if (extension === 'npy' || extension === 'npz') {
    return { d: FILE_GLYPHS.array, word: 'array' };
  }

  if (['json', 'toml', 'txt', 'md', 'csv', 'tsv', 'jsonl', 'yaml', 'yml', 'log'].includes(extension)) {
    return { d: FILE_GLYPHS.text, word: 'text' };
  }

  return { d: FILE_GLYPHS.binary, word: extension || 'file' };
}

/** A titled block of the inspector. */
function block(title, ...children) {
  return el('section', { class: 'sx-block' }, el('h3', { class: 'sx-block-title', text: title }), children);
}

/** A copy button for `text`, saying it copied for a moment. */
function copyButton(text, label) {
  return el('button', {
    type: 'button',
    class: 'sx-icon-button',
    'aria-label': label,
    title: label,
    onclick: async (event) => {
      const target = event.currentTarget;

      try {
        await navigator.clipboard.writeText(text);
        target.dataset.done = 'true';
        setTimeout(() => delete target.dataset.done, 1200);
      } catch {
        target.dataset.done = 'false';
      }
    },
  }, glyph(FILE_GLYPHS.copy));
}

/** The files the manifest lists, largest first, each with its share of the artifact and a peek. */
function filesBlock(reply, onPeek) {
  const files = [...(reply.manifest?.files ?? [])].sort((a, b) => (b.bytes ?? 0) - (a.bytes ?? 0));
  const largest = Math.max(1, ...files.map((file) => file.bytes ?? 0));

  if (files.length === 0) {
    return block('Files', el('p', { class: 'muted small', text: 'The manifest lists no file.' }));
  }

  return block(
    `Files · ${count(files.length)}`,
    el(
      'ul',
      { class: 'sx-files' },
      files.map((file) => {
        const kind = fileKind(file.path);

        return el(
          'li',
          null,
          el(
            'button',
            { type: 'button', class: 'sx-file', title: `${file.path}: ${bytesWords(file.bytes, { exact: true })}; BLAKE3 ${file.blake3 ?? 'unknown'}. Peek inside.`, onclick: () => onPeek(file.path) },
            el('span', { class: 'sx-file-glyph', dataset: { kind: kind.word } }, glyph(kind.d)),
            el('span', { class: 'sx-file-name mono', text: file.path }),
            el('span', { class: 'sx-file-size', text: bytesWords(file.bytes) }),
            el('span', { class: 'sx-file-peek', 'aria-hidden': 'true' }, glyph(FILE_GLYPHS.eye)),
            el('span', { class: 'sx-share', 'aria-hidden': 'true' }, el('span', { style: { width: `${Math.max(1.5, ((file.bytes ?? 0) / largest) * 100).toFixed(1)}%` } })),
          ),
        );
      }),
    ),
  );
}

/** The recipe's parameters as a key-value list, the first few shown and the rest a click away. */
function paramsBlock(params) {
  const rows = flatten(params ?? {});

  if (rows.length === 0) {
    return null;
  }

  const line = ([name, value]) => el('div', { class: 'sx-kv' }, el('dt', { class: 'mono', text: name }), el('dd', { class: 'mono', text: written(value) }));
  const rest = rows.slice(PARAMS_SHOWN);

  return block(
    `Parameters · ${rows.length}`,
    el('dl', { class: 'sx-kvs' }, rows.slice(0, PARAMS_SHOWN).map(line)),
    rest.length > 0 ? el('details', { class: 'sx-more' }, el('summary', { text: `${rest.length} more` }), el('dl', { class: 'sx-kvs' }, rest.map(line))) : null,
  );
}

/** The pins that keep the artifact, each saying whether it names it or reaches it through inputs. */
function pinsBlock(pins) {
  if (pins.length === 0) {
    return block('Kept by', el('p', { class: 'sx-loose' }, glyph(GLYPH.pin), 'No pin reaches it: a collection may remove it.'));
  }

  return block(
    `Kept by · ${pins.length}`,
    el(
      'ul',
      { class: 'sx-pins' },
      pins.map((pin) => el('li', null, el('span', { class: 'sx-pin-name' }, glyph(GLYPH.pin), el('span', { class: 'mono', text: pin.pin })), el('span', { class: 'muted small', text: pin.direct ? 'names it' : 'through inputs' }), pin.direct ? null : provenanceChip(pin.key))),
    ),
  );
}

/** The inspector of `reply` (an artifact read); `onPeek(path)` opens a file's quick look. */
export function inspector(reply, { onPeek }) {
  const manifest = reply.manifest ?? {};
  const recipe = reply.recipe ?? manifest.recipe ?? {};
  const producer = recipe.producer ?? {};
  const inputs = recipe.inputs ?? [];
  const kind = recipe.kind ?? 'unknown kind';
  const space = namespaceOf(kind);
  const created = manifest.created_unix_ms;

  return el(
    'article',
    { class: 'sx-inspector', style: { '--tone': tone(space) }, 'aria-label': `Artifact ${reply.key}` },
    el(
      'header',
      { class: 'sx-hero' },
      el('span', { class: 'sx-hero-glyph' }, pathIcon({ d: GLYPH.artifact, fill: 'none', stroke: 'currentColor', 'stroke-width': 1.3, 'stroke-linejoin': 'round' }, 'sx-hero-icon')),
      el('div', { class: 'sx-hero-text' }, el('span', { class: 'sx-kind-chip', text: kind }), el('div', { class: 'sx-key' }, el('code', { class: 'mono', text: reply.key }), copyButton(reply.key, 'Copy the key'))),
    ),
    el(
      'div',
      { class: 'sx-stats' },
      el('div', { class: 'sx-stat' }, el('span', { class: 'sx-stat-value', text: bytesWords(reply.bytes) }), el('span', { class: 'sx-stat-label', text: 'size' })),
      el('div', { class: 'sx-stat' }, el('span', { class: 'sx-stat-value', text: count(manifest.files?.length ?? 0) }), el('span', { class: 'sx-stat-label', text: 'files' })),
      el('div', { class: 'sx-stat', title: when(created) }, el('span', { class: 'sx-stat-value', text: Number.isFinite(created) ? ago(Date.now() - created) : '—' }), el('span', { class: 'sx-stat-label', text: 'written' })),
    ),
    el(
      'div',
      { class: 'row sx-badges' },
      reply.local ? el('span', { class: 'chip', title: 'the files are in this store' }, 'in this store') : badge('warning', 'on the tier only', 'the files are on the remote tier and not in this store'),
      el('span', { class: 'chip', title: 'how the producer says its output depends on its recipe' }, manifest.determinism ?? 'determinism not recorded'),
    ),
    block(
      'Made by',
      el('div', { class: 'sx-producer' }, el('b', { text: producer.name ?? 'unknown' }), el('span', { class: 'sx-version', text: `v${producer.version ?? '?'}` })),
      producer.closure ? el('p', { class: 'mono small sx-wrap muted', title: 'the closure the producer was built against', text: producer.closure }) : null,
    ),
    block(
      inputs.length > 0 ? `Made from · ${inputs.length}` : 'Made from',
      inputs.length > 0 ? el('div', { class: 'sx-inputs' }, el('span', { class: 'sx-input-line', 'aria-hidden': 'true' }), el('div', { class: 'row' }, inputs.map((input) => provenanceChip(input)))) : el('p', { class: 'muted small', text: 'No other artifact: it is a source.' }),
    ),
    paramsBlock(recipe.params),
    filesBlock(reply, onPeek),
    pinsBlock(reply.pins ?? []),
    manifest.output ? block('Output', el('p', { class: 'mono small sx-wrap', text: manifest.output })) : null,
  );
}

/** The inspector's place when nothing is selected: what the column will show, and how to fill it. */
export function inspectorEmpty(words = 'Choose an artifact to see what made it, what it holds and what keeps it.') {
  return el('div', { class: 'sx-inspector-empty' }, el('span', { class: 'sx-hero-glyph' }, glyph(GLYPH.artifact, 'sx-hero-icon')), el('p', { text: words }));
}
