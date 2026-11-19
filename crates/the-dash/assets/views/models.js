// Models: the registry as a table: name, role, the pinned commit, licence and its flags, whether the files are fetched,
// size, and the parity result. A model that has not passed its parity check is marked unverified, never left blank. Read
// once when the page opens.

import { badge } from '../parts/chips.js';
import { count, el, short } from '../parts/dom.js';
import { dataTable } from '../parts/table.js';
import { bytesWords, copyable } from './common.js';
import { FILL } from './runs.js';

/** Each registry status in words: what it says about the entry's pin and its parity check. */
const STATUS = {
  candidate: 'candidate: named and pinned to a commit; its files and parity are not pinned yet',
  pinned: 'pinned: each file has its size and checksum; its outputs are not compared with the reference yet',
  verified: 'verified: its outputs agree with the reference implementation',
};

/** The licence classes in words. */
const CLASSES = {
  permissive: 'permissive',
  share_alike: 'share alike',
  non_commercial: 'non-commercial',
  unknown: 'class unknown',
};

/** The licence, its class, and a badge for each flag it carries (gated, a class that limits use). */
function licence(card) {
  const flags = [];

  if (card?.gated) {
    flags.push(badge('warning', 'gated', 'the Hub asks for an accepted agreement before it serves the files'));
  }

  if (card?.license_class === 'non_commercial' || card?.license_class === 'unknown') {
    flags.push(badge('warning', CLASSES[card.license_class], 'this licence limits what the outputs may be used for'));
  }

  return el('span', { class: 'row' }, card?.license ?? 'not recorded', el('span', { class: 'muted', text: CLASSES[card?.license_class] ?? '' }), flags);
}

/** Whether the files are in the store, in words, and the command that fetches the rest. */
function fetched(model) {
  const files = model.files ?? [];

  if (files.length === 0) {
    return el('span', { class: 'muted', text: 'no files pinned yet' });
  }

  const present = files.filter((file) => file.present).length;

  if (model.complete) {
    return el('span', { text: `yes, ${count(files.length)} ${files.length === 1 ? 'file' : 'files'}` });
  }

  return el('div', null, `${count(present)} of ${count(files.length)} files, ${bytesWords(model.missing_bytes)} to fetch`, model.fetch ? copyable(model.fetch) : null);
}

/** The parity result: verified, or an unverified badge with the status in words. */
function parity(entry) {
  if (entry.status === 'verified') {
    return el('span', { text: 'verified', title: STATUS.verified });
  }

  return badge('unverified', `parity not verified (${entry.status})`, STATUS[entry.status]);
}

/** The model's size: the registry's file sizes added up. */
function size(entry) {
  const files = entry.source?.files ?? [];

  return files.length === 0 ? 'not pinned' : bytesWords(files.reduce((total, file) => total + (file.bytes ?? 0), 0));
}

/** Mounts the Models page. */
export async function mount(root, context) {
  const reply = await context.api.get('models');
  const models = [...(reply.models ?? [])].sort((a, b) => `${a.entry.role}/${a.entry.name}`.localeCompare(`${b.entry.role}/${b.entry.name}`));

  const table = dataTable({
    caption: `The model registry: ${models.length} ${models.length === 1 ? 'entry' : 'entries'}`,
    columns: [
      { key: 'name', label: 'name', numeric: false },
      { key: 'role', label: 'role', numeric: false },
      { key: 'commit', label: 'commit', numeric: false, format: (_, row) => el('span', { class: 'mono', title: row.commit || row.repo, text: row.commit ? `${row.repo}@${short(row.commit)}…` : row.repo }) },
      { key: 'licence', label: 'licence', numeric: false, format: (_, row) => licence(row.card) },
      { key: 'fetched', label: 'fetched', numeric: false, format: (_, row) => fetched(row.model) },
      { key: 'size', label: 'size', numeric: false },
      { key: 'parity', label: 'parity', numeric: false, format: (_, row) => parity(row.entry) },
    ],
    rows: models.map((model) => ({
      name: model.entry.name,
      role: model.entry.role,
      repo: model.entry.source?.repo ?? '',
      commit: model.entry.source?.revision ?? '',
      card: model.entry.card,
      model,
      entry: model.entry,
      size: size(model.entry),
    })),
  });

  root.replaceChildren(
    el(
      'div',
      { class: 'stack', style: FILL },
      el('p', { class: 'muted' }, 'Read-only: ', el('code', { text: 'the models fetch NAME' }), ' brings a model into the store. A model whose parity check has not passed is marked unverified.'),
      models.length > 0 ? el('section', { class: 'panel', 'aria-label': 'Models' }, table) : el('div', { class: 'empty', text: 'The registry lists no model.' }),
    ),
  );

  return { unmount() {} };
}
