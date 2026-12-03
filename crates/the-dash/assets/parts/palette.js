// The go-to palette: a dialog that finds a page, one of Operate's forms or a run by name as one types, opened by its top-bar button, by Ctrl
// or Cmd with K, or by `/` outside a text field. It draws only the best few matches, so a store of thousands of runs
// costs one filter per keystroke and a bounded list.

import { el, icon, pathIcon } from './dom.js';

/** The most matches the palette lists at once. */
const MAX_RESULTS = 20;

/** Whether `target` takes typed text, so `/` there is a character, not the shortcut. */
function typing(target) {
  return target instanceof HTMLElement && (target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName));
}

/** How well `label` matches the words of `query`: `null` when a word is missing, lower is better. */
function rank(label, words) {
  const text = label.toLowerCase();
  let total = 0;

  for (const word of words) {
    const at = text.indexOf(word);

    if (at < 0) {
      return null;
    }

    // A word that starts the label or a path part ranks above one found inside a part.
    total += at === 0 || '/ -_.'.includes(text[at - 1]) ? at / 100 : 1 + at / 100;
  }

  return total;
}

/**
 * The palette over `pages()` and `runs()` (each a list of `{ label, hint, hash, path? }`, `path` a page's icon),
 * going to an item with `navigate`.
 * Returns the dialog to put in the page and the button that opens it.
 */
export function palette({ pages, runs, navigate }) {
  const input = el('input', {
    type: 'search',
    class: 'palette-input',
    placeholder: 'Go to a page or a run…',
    'aria-label': 'Go to a page or a run',
    autocomplete: 'off',
    spellcheck: 'false',
    role: 'combobox',
    'aria-expanded': 'true',
    'aria-controls': 'palette-list',
    'aria-autocomplete': 'list',
  });
  const list = el('ul', { class: 'palette-list', id: 'palette-list', role: 'listbox', 'aria-label': 'Matches' });
  const dialog = el(
    'dialog',
    { class: 'palette', 'aria-label': 'Go to' },
    el('div', { class: 'palette-field' }, icon('search'), input, el('kbd', { text: 'Esc' })),
    list,
    el('p', { class: 'palette-foot' }, el('kbd', { text: '↑' }), el('kbd', { text: '↓' }), ' to choose, ', el('kbd', { text: 'Enter' }), ' to go'),
  );
  const state = { items: [], active: 0 };

  const go = (item) => {
    if (item) {
      dialog.close();
      navigate(item.hash);
    }
  };

  const mark = () => {
    for (const [index, node] of [...list.children].entries()) {
      node.setAttribute('aria-selected', String(index === state.active));
    }

    const current = list.children[state.active];
    input.setAttribute('aria-activedescendant', current?.id ?? '');
    current?.scrollIntoView({ block: 'nearest' });
  };

  const draw = () => {
    const words = input.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const all = [...pages(), ...(words.length ? runs() : [])];
    const ranked = [];

    for (const item of all) {
      const score = words.length ? rank(item.label, words) : 0;

      if (score !== null) {
        ranked.push([score, item]);
      }
    }

    ranked.sort((a, b) => a[0] - b[0]);
    state.items = ranked.slice(0, MAX_RESULTS).map(([, item]) => item);
    state.active = 0;

    list.replaceChildren(
      ...state.items.map((item, index) =>
        el(
          'li',
          {
            role: 'option',
            id: `palette-${index}`,
            onclick: () => go(item),
            onpointermove: () => {
              if (state.active !== index) {
                state.active = index;
                mark();
              }
            },
          },
          item.path ? pathIcon({ d: item.path, 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }) : icon(item.hint === 'form' ? 'play' : 'dot'),
          el('span', { class: 'palette-label', text: item.label }),
          el('span', { class: 'palette-hint', text: item.hint ?? '' }),
        ),
      ),
    );

    if (!state.items.length) {
      list.append(el('li', { class: 'palette-none', text: 'Nothing matches.' }));
    }

    mark();
  };

  const open = () => {
    if (dialog.open) {
      return;
    }

    input.value = '';
    draw();
    dialog.showModal();
    input.focus();
  };

  input.addEventListener('input', draw);
  input.addEventListener('keydown', (event) => {
    const step = { ArrowDown: 1, ArrowUp: -1 }[event.key];

    if (step && state.items.length) {
      event.preventDefault();
      state.active = (state.active + step + state.items.length) % state.items.length;
      mark();
    } else if (event.key === 'Enter') {
      event.preventDefault();
      go(state.items[state.active]);
    }
  });

  // A click on the backdrop lands on the dialog itself, outside its box.
  dialog.addEventListener('click', (event) => event.target === dialog && dialog.close());

  addEventListener('keydown', (event) => {
    const chord = (event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k';

    if (chord || (event.key === '/' && !event.metaKey && !event.ctrlKey && !event.altKey && !typing(event.target))) {
      event.preventDefault();
      dialog.open ? dialog.close() : open();
    }
  });

  const mac = /Mac|iPhone|iPad/.test(navigator.platform ?? '');
  const button = el(
    'button',
    { type: 'button', class: 'button ghost palette-button', title: 'Go to a page or a run', 'aria-haspopup': 'dialog', onclick: open },
    icon('search'),
    el('span', { class: 'palette-word', text: 'Go to' }),
    el('kbd', { text: mac ? '⌘K' : 'Ctrl K' }),
  );

  return { dialog, button, open };
}
