// The Run page's Recipe tab: the keyed recipe and the exec table as two panels of `path` and value rows, a filter over
// both, and the rows that differ from the base arm's run marked (with a switch to show only those).

import { count, el, icon } from '../../parts/dom.js';
import { adopt } from '../../parts/gl/overlay.js';
import { FILL } from '../runs.js';
import { difference, flatten, recipeOf } from './data.js';
import { note, tabPanel, toolbar } from './kit.js';

/** The kinds of journal line the Recipe tab reads: the `open` line holds the recipe while the run is live. */
export const RECIPE_READS = new Set(['open']);

/** How many fields, in words. */
function fields(n) {
  return `${count(n)} field${n === 1 ? '' : 's'}`;
}

/** A value as the recipe writes it: a string quoted, anything else as JSON. */
function valueWords(value) {
  return JSON.stringify(value);
}

/** The Recipe tab: the keyed recipe and the exec table, a filter over both, the rows that differ from the base marked. */
export async function recipeTab(data, context) {
  adopt('run-recipe', CSS);

  const { recipe, exec } = recipeOf(data);
  const diff = await difference(data, context);
  const differing = new Set((diff?.rows ?? []).map((entry) => entry.path.replace(/^\//, '').replaceAll('/', '.')));
  const lists = [
    { rows: flatten(recipe), caption: 'the keyed recipe', body: el('div', { class: 'rc-rows', role: 'list', 'aria-label': 'the keyed recipe' }) },
    { rows: flatten(exec), caption: 'the exec table', body: el('div', { class: 'rc-rows', role: 'list', 'aria-label': 'the exec table' }) },
  ];
  const filter = el('input', { type: 'search', placeholder: 'filter: a path or a value', 'aria-label': 'Filter the recipe', oninput: () => draw() });
  const only = el('input', { type: 'checkbox', onchange: () => draw() });

  /** Fills both lists with the rows the filter and the switch let through. */
  const draw = () => {
    const words = filter.value.trim().toLowerCase();

    for (const { rows, caption, body } of lists) {
      const shown = rows.filter(([path, value]) => (!only.checked || differing.has(path)) && (!words || `${path} = ${valueWords(value)}`.toLowerCase().includes(words)));

      if (rows.length === 0) {
        body.replaceChildren(note('question', `${caption}: not recorded.`));
        continue;
      }

      body.replaceChildren(
        ...(shown.length
          ? shown.map(([path, value]) => {
              const marked = differing.has(path);
              const at = path.lastIndexOf('.');

              return el(
                'div',
                { class: 'rc-row', role: 'listitem', dataset: { marked: String(marked) }, title: marked ? `differs from the base arm's run ${diff.base.name}` : null },
                el('span', { class: 'rc-path' }, marked ? el('span', { class: 'rc-diff', 'aria-label': 'differs', text: '±' }) : null, at > 0 ? el('span', { class: 'rc-parent', text: path.slice(0, at + 1) }) : null, path.slice(at + 1)),
                el('span', { class: 'rc-value', text: valueWords(value) }),
              );
            })
          : [note('search', 'No field matches.')]),
      );
    }
  };

  draw();

  const status = diff
    ? note('arrows', el('b', { text: fields(differing.size) }), ' differ from the base arm\'s run ', el('a', { href: `#/run/${encodeURIComponent(diff.base.key)}/recipe`, text: diff.base.name }))
    : note(data.row.arm === 'base' ? 'box' : 'question', data.row.arm === 'base' ? 'This run is the base arm: the experiment\'s own recipe.' : 'No base-arm run of this fold and seed to compare with: nothing is marked.');

  return {
    element: el(
      'div',
      { class: 'stack', style: FILL },
      toolbar(el('label', { class: 'tb-search' }, icon('search'), filter), diff ? el('label', { class: 'tb-toggle' }, only, 'only what differs') : null, el('span', { class: 'tb-push' }, status)),
      el(
        'div',
        { class: 'tb-grid' },
        tabPanel({ glyph: 'tag', tone: '--role-model', title: 'Keyed slots', aside: `${fields(lists[0].rows.length)} · enter the run's key`, className: 'is-half' }, lists[0].body),
        tabPanel({ glyph: 'sliders', tone: '--role-caution', title: '[exec]', aside: `${fields(lists[1].rows.length)} · never enter the key`, className: 'is-half' }, lists[1].body),
      ),
    ),
    panels: [],
  };
}

const CSS = `
.rc-rows { display: grid; gap: 2px; font-family: var(--mono); font-size: var(--text-sm); }
.rc-row { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: var(--space-3); padding: 5px 10px; border-radius: 6px; }
.rc-row:nth-child(odd) { background: var(--surface-sunk); }
.rc-row[data-marked='true'] { background: color-mix(in srgb, var(--role-caution) 14%, transparent); box-shadow: inset 3px 0 0 var(--role-caution); }
.rc-path { min-width: 0; overflow-wrap: anywhere; color: var(--text); }
.rc-parent { color: var(--text-muted); }
.rc-diff { margin-right: 6px; color: var(--role-caution); font-weight: 700; }
.rc-value { min-width: 0; overflow-wrap: anywhere; color: var(--role-model); text-align: right; }
.rc-rows .tb-note { font-family: var(--font); }
`;
