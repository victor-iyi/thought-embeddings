// Library: read-only lists that make mixing and matching discoverable. The parts by slot (their fields, defaults,
// versions and the capabilities each needs), the datasets built here with their capabilities, the catalogue's
// experiments with their matrix sizes and a link to each Matrix page, and the plans this store pins. The parts,
// datasets and experiments are what the host lists; the plans are read from the store, each with its source.

import { badge, provenanceChip, sourceKey } from '../parts/chips.js';
import { el } from '../parts/dom.js';
import { dataTable } from '../parts/table.js';
import { FILL } from './runs.js';

/** The slots as the host lists them: an array of `{ slot, parts }`, or an object holding each slot's parts. */
function slotsOf(parts) {
  const slots = parts?.slots;

  if (Array.isArray(slots)) {
    return slots.map((entry) => ({ slot: entry.slot ?? entry.name ?? 'slot', parts: entry.parts ?? entry.kinds ?? [] }));
  }

  if (slots && typeof slots === 'object') {
    return Object.entries(slots).map(([slot, list]) => ({ slot, parts: Array.isArray(list) ? list : (list?.parts ?? []) }));
  }

  return [];
}

/** A part's fields as `name` and `default` pairs, from a list of fields or an object of defaults. */
function fieldsOf(part) {
  const fields = part.fields ?? {};

  if (Array.isArray(fields)) {
    return fields.map((field) => (typeof field === 'string' ? { name: field } : { name: field.name, default: field.default }));
  }

  return Object.entries(fields).map(([name, value]) => ({ name, default: value }));
}

/** A default in words: text as written (a host sends TOML text), anything else as JSON, a missing one as "required". */
function defaultWords(value) {
  if (value === undefined) {
    return 'required';
  }

  return typeof value === 'string' ? value : JSON.stringify(value);
}

/** The capabilities a part or a dataset names, as chips. */
function capabilities(list) {
  const items = Array.isArray(list) ? list : [];

  return items.length > 0 ? el('span', { class: 'row' }, items.map((name) => el('span', { class: 'chip', text: String(name) }))) : el('span', { class: 'muted', text: 'none' });
}

/** One slot's parts as a table. */
function slotTable({ slot, parts }) {
  return el(
    'section',
    { class: 'panel', 'aria-label': `Parts of slot ${slot}` },
    el('header', null, el('h2', { text: slot })),
    parts.length > 0
      ? dataTable({
          caption: `Parts that fill the ${slot} slot`,
          columns: [
            { key: 'name', label: 'part', numeric: false },
            { key: 'version', label: 'version', numeric: false },
            {
              key: 'fields',
              label: 'fields and defaults',
              numeric: false,
              format: (fields) => (fields.length > 0 ? el('div', null, fields.map((field) => el('div', { class: 'mono', text: `${field.name} = ${defaultWords(field.default)}` }))) : el('span', { class: 'muted', text: 'none' })),
            },
            { key: 'needs', label: 'needs', numeric: false, format: capabilities },
          ],
          rows: parts.map((part) => ({ name: part.name ?? part.kind ?? 'unnamed', version: part.version ?? 'not recorded', fields: fieldsOf(part), needs: part.needs ?? part.capabilities })),
        })
      : el('p', { class: 'muted', text: 'No part fills this slot.' }),
  );
}

/** The datasets the host lists as built here, with what each can give an experiment. */
function datasetsTable(datasets) {
  return el(
    'section',
    { class: 'panel', 'aria-label': 'Datasets' },
    el('header', null, el('h2', { text: 'Datasets' })),
    datasets.length > 0
      ? dataTable({
          caption: 'Datasets and the capabilities each gives',
          columns: [
            { key: 'id', label: 'dataset', numeric: false },
            { key: 'built', label: 'built here', numeric: false, format: (built) => (built === false ? badge('warning', 'not built', 'its adapter is listed but no THE-IR is pinned in this store') : 'yes') },
            { key: 'capabilities', label: 'capabilities', numeric: false, format: capabilities },
          ],
          rows: datasets.map((dataset) => ({ id: dataset.id ?? dataset.name ?? 'unnamed', built: dataset.built, capabilities: dataset.capabilities })),
        })
      : el('p', { class: 'muted', text: 'The host listed no dataset.' }),
  );
}

/** The link to a plan's Matrix page. */
function matrixLink(plan) {
  return el('a', { href: `#/matrix?plan=${encodeURIComponent(plan.plan)}`, text: 'Matrix' });
}

/** The catalogue's experiments with their matrix sizes, and the Matrix page of the plan this store pins for each. */
function experimentsTable(experiments, plans) {
  return el(
    'section',
    { class: 'panel', 'aria-label': 'Experiments' },
    el('header', null, el('h2', { text: 'Experiments' })),
    experiments.length > 0
      ? dataTable({
          caption: 'Catalogue experiments, their matrix sizes and their plans in this store',
          columns: [
            { key: 'id', label: 'experiment', numeric: false },
            { key: 'dataset', label: 'dataset', numeric: false },
            { key: 'arms', label: 'arms', digits: 0 },
            { key: 'folds', label: 'folds', digits: 0 },
            { key: 'seeds', label: 'seeds', digits: 0 },
            { key: 'runs', label: 'runs', digits: 0 },
            { key: 'plans', label: 'plans here', numeric: false, format: (found) => (found.length > 0 ? el('span', { class: 'row' }, found.map(matrixLink)) : el('span', { class: 'muted', text: 'none pinned' })) },
          ],
          rows: experiments.map((experiment) => {
            const id = experiment.id ?? experiment.name ?? 'unnamed';
            const arms = experiment.arms?.length ?? experiment.arms;
            const folds = experiment.folds?.length ?? experiment.folds;
            const seeds = experiment.seeds?.length ?? experiment.seeds;

            return { id, dataset: experiment.dataset ?? 'not recorded', arms, folds, seeds, runs: Number.isFinite(arms * folds * seeds) ? arms * folds * seeds : null, plans: plans.filter((plan) => plan.experiment === id) };
          }),
        })
      : el('p', { class: 'muted', text: 'The host listed no catalogue experiment.' }),
  );
}

/** The plans this store pins, each with its source and its Matrix page. */
function plansTable(plans) {
  return el(
    'section',
    { class: 'panel', 'aria-label': 'Plans in this store' },
    el('header', null, el('h2', { text: 'Plans in this store' })),
    plans.length > 0
      ? dataTable({
          caption: 'Plans pinned in this store',
          columns: [
            { key: 'experiment', label: 'experiment', numeric: false },
            { key: 'dataset', label: 'dataset', numeric: false },
            { key: 'protocol', label: 'protocol', numeric: false },
            { key: 'arms', label: 'arms', digits: 0 },
            { key: 'folds', label: 'folds', digits: 0 },
            { key: 'seeds', label: 'seeds', digits: 0 },
            { key: 'runs', label: 'runs', digits: 0 },
            { key: 'plan', label: 'plan', numeric: false, format: (_, row) => el('span', { class: 'row' }, matrixLink(row), provenanceChip(sourceKey(row.source))) },
          ],
          rows: plans,
        })
      : el('p', { class: 'muted', text: 'No plan is pinned in this store: `the train plan` writes one.' }),
  );
}

/** Mounts the Library page. */
export async function mount(root, context) {
  const library = await context.api.get('library');
  const plans = context.api.sourcedItems(library.plans, 'plan').kept;
  const slots = slotsOf(library.parts);
  const datasets = Array.isArray(library.parts?.datasets) ? library.parts.datasets : [];
  const experiments = Array.isArray(library.parts?.experiments) ? library.parts.experiments : [];

  root.replaceChildren(
    el(
      'div',
      { class: 'stack', style: FILL },
      el('p', { class: 'muted', text: 'Read-only. The parts, datasets and experiments are what this binary lists (`the parts ls` prints the parts from a shell); the plans are read from this store.' }),
      slots.length > 0 ? slots.map(slotTable) : el('div', { class: 'empty', text: 'The host listed no parts.' }),
      el('div', { class: 'grid' }, datasetsTable(datasets), experimentsTable(experiments, plans)),
      plansTable(plans),
    ),
  );

  return { unmount() {} };
}
