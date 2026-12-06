// Library: what a recipe can be built from, laid out to browse. A recipe's slots in pipeline order lead the page, each
// a station that jumps to its shelf; a heat grid shows which capability of the data each part needs; each slot's
// parts are cards with their version, fields and defaults; then the text models, the datasets and experiments the
// host lists, and the plans this store pins, each drawn as its arms by folds by seeds. The parts, models, datasets
// and experiments are what the host lists; the plans are read from the store, each with its source. Read-only.

import { badge, provenanceChip, sourceKey } from '../parts/chips.js';
import { count, el, pathIcon } from '../parts/dom.js';
import { FILL } from './runs.js';
import { adoptLibraryStyles } from './library/style.js';

/** The slots in the order a recipe uses them; a slot not named here follows, by name. */
const PIPELINE = ['view', 'text', 'sampler', 'model', 'loss', 'optim', 'schedule', 'program', 'fit', 'select', 'eval'];

/** What each slot does, in a few words. */
const SLOT_WORDS = {
  view: 'cuts the recordings into samples',
  text: 'turns words into targets',
  sampler: 'chooses each batch',
  model: 'maps a sample to the space',
  loss: 'pulls brain and text together',
  optim: 'steps the weights',
  schedule: 'sets the learning rate',
  program: 'how the run trains',
  fit: 'normalises on the fit rows',
  select: 'picks the checkpoint',
  eval: 'scores against floors',
};

/** A part's fields shown before the rest fold away. */
const FIELDS_SHOWN = 6;

/** A default longer than this many characters is cut, its whole text in its title. */
const DEFAULT_CHARS = 42;

/** The slots as the host lists them: an array of `{ slot, parts }`, or an object holding each slot's parts. */
function slotsOf(parts) {
  const slots = parts?.slots;
  let list = [];

  if (Array.isArray(slots)) {
    list = slots.map((entry) => ({ slot: entry.slot ?? entry.name ?? 'slot', parts: entry.parts ?? entry.kinds ?? [] }));
  } else if (slots && typeof slots === 'object') {
    list = Object.entries(slots).map(([slot, inner]) => ({ slot, parts: Array.isArray(inner) ? inner : (inner?.parts ?? []) }));
  }

  const rank = (slot) => (PIPELINE.includes(slot) ? PIPELINE.indexOf(slot) : PIPELINE.length);

  return list.sort((a, b) => rank(a.slot) - rank(b.slot) || a.slot.localeCompare(b.slot));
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

/** The capabilities a part needs: each entry is one need, its `|` alternatives any one of which will do. */
function needsOf(part) {
  const needs = part.needs ?? part.capabilities ?? [];

  return (Array.isArray(needs) ? needs : []).map((need) => String(need).split('|'));
}

/** The id an element of a slot's shelf carries, for the stations to jump to. */
function shelfId(slot) {
  return `library-${slot.replace(/[^\w-]/g, '-')}`;
}

/** The stations: the slots in pipeline order, each with its number of parts, joined by a line. */
function stations(slots) {
  return el(
    'nav',
    { class: 'lb-stations', 'aria-label': 'Slots of a recipe' },
    slots.map((entry, index) =>
      el(
        'a',
        { class: 'lb-station', href: `#/library`, title: SLOT_WORDS[entry.slot] ?? entry.slot, onclick: (event) => (event.preventDefault(), document.getElementById(shelfId(entry.slot))?.scrollIntoView({ behavior: 'smooth', block: 'start' })) },
        el('span', { class: 'lb-step', text: String(index + 1) }),
        el('span', { class: 'lb-station-name', text: entry.slot }),
        el('span', { class: 'lb-station-count', text: `${entry.parts.length} ${entry.parts.length === 1 ? 'part' : 'parts'}` }),
      ),
    ),
  );
}

/** The heat grid of needs: a row per part that needs anything, a column per capability; a cell says how it is needed. */
function needsGrid(slots) {
  const rows = slots.flatMap((entry) => entry.parts.map((part) => ({ slot: entry.slot, name: part.name ?? part.kind ?? 'unnamed', needs: needsOf(part) }))).filter((row) => row.needs.length > 0);
  const capabilities = [...new Set(rows.flatMap((row) => row.needs.flat()))].sort();

  if (rows.length === 0) {
    return null;
  }

  const how = (row, capability) => {
    const need = row.needs.find((alternatives) => alternatives.includes(capability));

    return !need ? 'none' : need.length === 1 ? 'all' : 'any';
  };

  return el(
    'section',
    { class: 'panel', 'aria-label': 'What each part needs of the data' },
    el('header', null, el('h2', { text: 'What each part needs of the data' }), el('span', { class: 'muted small', text: `${rows.length} of ${count(slots.reduce((sum, entry) => sum + entry.parts.length, 0))} parts need a capability; the rest run on any dataset` })),
    el(
      'div',
      { class: 'lb-needs-wrap' },
      el(
        'div',
        { class: 'lb-needs', role: 'table', 'aria-label': 'Parts by the capabilities they need', style: { 'grid-template-columns': `minmax(150px, max-content) repeat(${capabilities.length}, minmax(34px, 56px))` } },
        el('span', { role: 'columnheader', class: 'lb-needs-corner', text: 'part' }),
        capabilities.map((capability) => el('span', { role: 'columnheader', class: 'lb-needs-cap' }, el('span', { text: capability }))),
        rows.flatMap((row) => [
          el('span', { role: 'rowheader', class: 'lb-needs-part' }, el('span', { class: 'lb-needs-slot', text: row.slot }), el('b', { text: row.name })),
          ...capabilities.map((capability) => {
            const kind = how(row, capability);
            const words = kind === 'all' ? `${row.name} needs ${capability}` : kind === 'any' ? `${row.name} needs ${capability} or one of its alternatives` : `${row.name} does not need ${capability}`;

            return el('span', { role: 'cell', class: 'lb-need', dataset: { need: kind }, title: words, 'aria-label': words });
          }),
        ]),
      ),
    ),
    el('div', { class: 'lb-needs-key' }, el('span', null, el('i', { class: 'lb-need', dataset: { need: 'all' } }), 'needed'), el('span', null, el('i', { class: 'lb-need', dataset: { need: 'any' } }), 'one of these will do'), el('span', null, el('i', { class: 'lb-need', dataset: { need: 'none' } }), 'not needed')),
  );
}

/** One part's card: its name and version, what it needs, and its fields with their defaults. */
function partCard(part) {
  const fields = fieldsOf(part);
  const needs = needsOf(part);
  const line = (field) => {
    const words = defaultWords(field.default);

    return el('div', { class: 'lb-field' }, el('dt', { class: 'mono', text: field.name }), el('dd', { class: `mono${field.default === undefined ? ' lb-required' : ''}`, title: words, text: words.length > DEFAULT_CHARS ? `${words.slice(0, DEFAULT_CHARS - 1)}…` : words }));
  };
  const rest = fields.slice(FIELDS_SHOWN);

  return el(
    'article',
    { class: 'lb-card' },
    el('header', { class: 'lb-card-head' }, el('span', { class: 'lb-card-name', text: part.name ?? part.kind ?? 'unnamed' }), el('span', { class: 'lb-version', text: `v${part.version ?? '?'}` })),
    needs.length > 0
      ? el('div', { class: 'lb-chips' }, needs.map((alternatives) => el('span', { class: 'lb-cap', title: alternatives.length > 1 ? `any one of: ${alternatives.join(', ')}` : `needs ${alternatives[0]}` }, alternatives.join(' | '))))
      : el('div', { class: 'lb-chips' }, el('span', { class: 'lb-cap lb-cap-free', text: 'runs on any dataset' })),
    fields.length > 0 ? el('dl', { class: 'lb-fields' }, fields.slice(0, FIELDS_SHOWN).map(line)) : el('p', { class: 'muted small lb-none', text: 'No field to set.' }),
    rest.length > 0 ? el('details', { class: 'lb-more' }, el('summary', { text: `${rest.length} more ${rest.length === 1 ? 'field' : 'fields'}` }), el('dl', { class: 'lb-fields' }, rest.map(line))) : null,
  );
}

/** One slot's shelf: its name, what it does, and its parts as cards. */
function shelf({ slot, parts }, index) {
  return el(
    'section',
    { class: 'lb-shelf', id: shelfId(slot), 'aria-label': `Parts of slot ${slot}` },
    el('header', { class: 'lb-shelf-head' }, el('span', { class: 'lb-step', text: String(index + 1) }), el('h2', { text: slot }), el('span', { class: 'muted small', text: SLOT_WORDS[slot] ?? '' }), el('span', { class: 'lb-shelf-count', text: `${parts.length} ${parts.length === 1 ? 'part' : 'parts'}` })),
    parts.length > 0 ? el('div', { class: 'lb-cards' }, parts.map(partCard)) : el('p', { class: 'muted', text: 'No part fills this slot.' }),
  );
}

/** The glyph of a plan's shape: its folds as columns of seed dots, one row of columns per arm. */
function shape(arms, folds, seeds) {
  const [a, f, s] = [Math.min(arms ?? 0, 6), Math.min(folds ?? 0, 16), Math.min(seeds ?? 0, 5)];

  return el(
    'div',
    { class: 'lb-shape', role: 'img', 'aria-label': `${arms} arms by ${folds} folds by ${seeds} seeds` },
    Array.from({ length: a }, (_, arm) => el('div', { class: 'lb-shape-arm', style: { '--arm': `var(--series-${(arm % 8) + 1})` } }, Array.from({ length: f }, () => el('span', { class: 'lb-shape-fold' }, Array.from({ length: s }, () => el('i')))))),
  );
}

/** The plans this store pins, each a card with its shape, its run count and its Matrix page. */
function plansShelf(plans) {
  return el(
    'section',
    { class: 'panel', 'aria-label': 'Plans in this store' },
    el('header', null, el('h2', { text: 'Plans in this store' }), el('span', { class: 'muted small', text: 'each a matrix of arms, folds and seeds' })),
    plans.length > 0
      ? el(
          'div',
          { class: 'lb-plans' },
          plans.map((plan) =>
            el(
              'a',
              { class: 'lb-plan', href: `#/matrix?plan=${encodeURIComponent(plan.plan)}`, title: `Open the matrix of ${plan.pin ?? plan.experiment}` },
              el('div', { class: 'lb-plan-head' }, el('b', { text: plan.experiment }), el('span', { class: 'lb-cap', text: plan.protocol })),
              el('span', { class: 'muted small', text: `on ${plan.dataset}` }),
              shape(plan.arms, plan.folds, plan.seeds),
              el('div', { class: 'lb-plan-foot' }, el('span', null, el('b', { text: count(plan.runs) }), ' runs'), el('span', { class: 'muted', text: `${plan.arms} × ${plan.folds} × ${plan.seeds}` }), provenanceChip(sourceKey(plan.source))),
            ),
          ),
        )
      : el('p', { class: 'muted', text: 'No plan is pinned in this store: `the train plan` writes one.' }),
  );
}

/** The text models the host lists: each a card with its role, licence and whether it is pinned. */
function modelsShelf(models) {
  if (!Array.isArray(models) || models.length === 0) {
    return null;
  }

  const glyph = pathIcon({ d: 'M8 1.5l6 3.2v6.6L8 14.5l-6-3.2V4.7zM8 8l6-3.3M8 8L2 4.7M8 8v6.5', fill: 'none', stroke: 'currentColor', 'stroke-width': 1.3, 'stroke-linejoin': 'round' });

  return el(
    'section',
    { class: 'panel', 'aria-label': 'Text models' },
    el('header', null, el('h2', { text: 'Text models' }), el('a', { href: '#/models', class: 'small', text: 'Models page' })),
    el(
      'div',
      { class: 'lb-models' },
      models.map((model) =>
        el(
          'article',
          { class: 'lb-model', dataset: { status: model.status ?? '' } },
          el('span', { class: 'lb-model-glyph' }, glyph.cloneNode(true)),
          el('div', { class: 'stack tight' }, el('b', { class: 'mono', text: model.name ?? 'unnamed' }), el('span', { class: 'muted small', text: `${(model.role ?? 'model').replaceAll('-', ' ')} · ${model.license ?? 'licence unknown'}` })),
          el('span', { class: 'lb-model-status', text: model.status ?? 'unknown' }),
        ),
      ),
    ),
  );
}

/** The datasets the host lists as built here, with what each can give an experiment; nothing when it lists none. */
function datasetsShelf(datasets) {
  if (datasets.length === 0) {
    return null;
  }

  return el(
    'section',
    { class: 'panel', 'aria-label': 'Datasets' },
    el('header', null, el('h2', { text: 'Datasets' })),
    el(
      'div',
      { class: 'lb-cards' },
      datasets.map((dataset) =>
        el(
          'article',
          { class: 'lb-card' },
          el('header', { class: 'lb-card-head' }, el('span', { class: 'lb-card-name', text: dataset.id ?? dataset.name ?? 'unnamed' }), dataset.built === false ? badge('warning', 'not built', 'its adapter is listed but no THE-IR is pinned in this store') : el('span', { class: 'lb-version', text: 'built' })),
          el('div', { class: 'lb-chips' }, (dataset.capabilities ?? []).map((capability) => el('span', { class: 'lb-cap', text: String(capability) }))),
        ),
      ),
    ),
  );
}

/** The catalogue's experiments with their shapes and the plans this store pins for each; nothing when it lists none. */
function experimentsShelf(experiments, plans) {
  if (experiments.length === 0) {
    return null;
  }

  return el(
    'section',
    { class: 'panel', 'aria-label': 'Experiments' },
    el('header', null, el('h2', { text: 'Experiments' })),
    el(
      'div',
      { class: 'lb-plans' },
      experiments.map((experiment) => {
        const id = experiment.id ?? experiment.name ?? 'unnamed';
        const [arms, folds, seeds] = [experiment.arms, experiment.folds, experiment.seeds].map((value) => value?.length ?? value);
        const found = plans.filter((plan) => plan.experiment === id);

        return el(
          'article',
          { class: 'lb-plan' },
          el('div', { class: 'lb-plan-head' }, el('b', { text: id }), el('span', { class: 'lb-cap', text: experiment.dataset ?? 'no dataset' })),
          shape(arms, folds, seeds),
          el('div', { class: 'lb-plan-foot' }, el('span', { class: 'muted', text: `${arms} × ${folds} × ${seeds}` }), found.length > 0 ? found.map((plan) => el('a', { href: `#/matrix?plan=${encodeURIComponent(plan.plan)}`, text: 'Matrix' })) : el('span', { class: 'muted', text: 'no plan pinned' })),
        );
      }),
    ),
  );
}

/** Mounts the Library page. */
export async function mount(root, context) {
  adoptLibraryStyles();

  const library = await context.api.get('library');
  const plans = context.api.sourcedItems(library.plans, 'plan').kept;
  const slots = slotsOf(library.parts);
  const datasets = Array.isArray(library.parts?.datasets) ? library.parts.datasets : [];
  const experiments = Array.isArray(library.parts?.experiments) ? library.parts.experiments : [];
  const parts = slots.reduce((sum, entry) => sum + entry.parts.length, 0);

  root.replaceChildren(
    el(
      'div',
      { class: 'stack', style: FILL },
      el(
        'section',
        { class: 'lb-hero', 'aria-label': 'A recipe, slot by slot' },
        el('div', { class: 'lb-hero-text' }, el('h2', { text: `${count(parts)} parts in ${slots.length} slots` }), el('p', { class: 'muted', text: 'A recipe takes one part for each slot, in this order. Choose a slot to see its parts. Read-only: `the parts ls` prints the same from a shell.' })),
        slots.length > 0 ? stations(slots) : el('div', { class: 'empty', text: 'The host listed no parts.' }),
      ),
      needsGrid(slots),
      slots.map(shelf),
      el('div', { class: 'grid two' }, plansShelf(plans), modelsShelf(library.models)),
      datasetsShelf(datasets),
      experimentsShelf(experiments, plans),
    ),
  );

  return { unmount() {} };
}
