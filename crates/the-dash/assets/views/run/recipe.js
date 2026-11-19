// The Run page's Recipe tab: the keyed recipe and the exec table apart, one `path = value` line per field, the lines
// that differ from the base arm's run marked.

import { el } from '../../parts/dom.js';
import { FILL } from '../runs.js';
import { difference, flatten, recipeOf } from './data.js';

/** The kinds of journal line the Recipe tab reads: the `open` line holds the recipe while the run is live. */
export const RECIPE_READS = new Set(['open']);

/** The Recipe tab: the keyed recipe and the exec table apart, a line per field, the lines that differ from the base marked. */
export async function recipeTab(data, context) {
  const { recipe, exec } = recipeOf(data);
  const diff = await difference(data, context);
  const differing = new Set((diff?.rows ?? []).map((entry) => entry.path.replace(/^\//, '').replaceAll('/', '.')));
  const listing = (value, caption) => {
    const rows = flatten(value);

    if (rows.length === 0) {
      return el('p', { class: 'muted', text: `${caption}: not recorded.` });
    }

    return el(
      'pre',
      { class: 'mono panel', style: { overflow: 'auto', margin: '0' }, 'aria-label': caption },
      rows.map(([path, inner]) => {
        const marked = differing.has(path);
        return el('div', { style: marked ? { background: 'var(--tint-caution)' } : null }, `${marked ? '± ' : '  '}${path} = ${JSON.stringify(inner)}`);
      }),
    );
  };

  return {
    element: el(
      'div',
      { class: 'stack', style: FILL },
      el('p', { class: 'muted', text: diff ? `Lines marked ± differ from the base arm's run ${diff.base.name}.` : data.row.arm === 'base' ? 'This run is the base arm.' : 'No base-arm run to compare with: nothing is marked.' }),
      el('h2', { text: 'Keyed slots' }),
      listing(recipe, 'the keyed recipe'),
      el('h2', { text: '[exec]' }),
      el('p', { class: 'muted', text: 'The exec settings do not enter the run\'s key.' }),
      listing(exec, 'the exec table'),
    ),
    panels: [],
  };
}
