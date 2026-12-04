// The whole recording at a glance, above the waveform: every sentence (or trial) as a block on one bar the length of
// the stream, the range on screen as a window over it, and the event in focus marked. A click on the bar centres the
// view there; a click on a block, or a pick from the jump list, opens that event. The list filters as one types.

import { el, icon } from '../../parts/dom.js';

/** The most items the jump list draws at once; the filter finds the rest. */
const LISTED = 400;

/** `seconds` as `m:ss.s`, or `s.s s` under a minute. */
export function clock(seconds) {
  if (seconds < 60) {
    return `${seconds.toFixed(1)} s`;
  }

  const minutes = Math.floor(seconds / 60);

  return `${minutes}:${(seconds - minutes * 60).toFixed(1).padStart(4, '0')}`;
}

/** The outline and its jump list; `onPick(item)` opens an item, `onSeek(t)` centres the view on time `t`. */
export function outline({ onPick, onSeek }) {
  const state = { items: [], duration: 0, focus: null };
  const bar = el('div', { class: 'sg-bar', role: 'presentation' });
  const window_ = el('div', { class: 'sg-window', 'aria-hidden': 'true' });
  const ends = el('div', { class: 'sg-ends' });
  const filter = el('input', { type: 'search', class: 'sg-filter', placeholder: 'Filter…', spellcheck: 'false', 'aria-label': 'Filter the list' });
  const list = el('ol', { class: 'sg-list' });
  const count = el('span', { class: 'sg-count' });
  const pop = el('div', { class: 'sg-pop' }, filter, list);
  const summary = el('summary', { class: 'sg-tool', title: 'Jump to a sentence or trial' }, icon('list'), el('span', { text: 'Jump to' }), count);
  const menu = el('details', { class: 'sg-jump' }, summary, pop);
  const node = el('div', { class: 'sg-outline' }, el('div', { class: 'sg-track' }, bar, window_), ends);
  const at = (t) => `${((t / Math.max(state.duration, 1e-9)) * 100).toFixed(3)}%`;

  // A click on the bar but not on a block centres the view there.
  bar.addEventListener('click', (event) => {
    if (event.target === bar) {
      const box = bar.getBoundingClientRect();
      onSeek(((event.clientX - box.left) / box.width) * state.duration);
    }
  });

  const drawList = () => {
    const words = filter.value.trim().toLowerCase();
    const shown = state.items.map((item, index) => ({ item, index })).filter(({ item }) => !words || (item.text ?? '').toLowerCase().includes(words));

    list.replaceChildren(
      ...shown.slice(0, LISTED).map(({ item, index }) =>
        el(
          'li',
          null,
          el(
            'button',
            {
              type: 'button',
              class: 'sg-item',
              'aria-current': state.focus === item.event ? 'true' : null,
              onclick: () => {
                menu.open = false;
                onPick(item);
              },
            },
            el('span', { class: 'sg-item-n', text: String(index + 1) }),
            el('span', { class: 'sg-item-text', text: item.text || item.kind }),
            el('span', { class: 'sg-item-t', text: clock(item.t) }),
          ),
        ),
      ),
      shown.length > LISTED ? el('li', { class: 'muted small', text: `${shown.length - LISTED} more: filter to find them` }) : '',
      shown.length === 0 ? el('li', { class: 'muted small', text: 'nothing matches' }) : '',
    );
  };

  filter.addEventListener('input', drawList);
  // The list floats over the page, placed under its button: the traces scroll sideways and would clip it.
  menu.addEventListener('toggle', () => {
    if (menu.open) {
      const box = summary.getBoundingClientRect();
      pop.style.position = 'fixed';
      pop.style.top = `${box.bottom + 6}px`;
      pop.style.left = `${Math.max(8, Math.min(box.left, window.innerWidth - pop.offsetWidth - 8))}px`;
      drawList();
      filter.focus();
    }
  });
  filter.addEventListener('keydown', (event) => event.key === 'Escape' && (menu.open = false));

  // A fixed list would drift from its button when the page scrolls under it, so a scroll outside the list closes it.
  const onScroll = (event) => {
    if (menu.open && !pop.contains(event.target)) {
      menu.open = false;
    }
  };

  window.addEventListener('scroll', onScroll, { capture: true, passive: true });

  return {
    node,
    menu,

    /** Stops listening to the page's scroll. */
    destroy() {
      window.removeEventListener('scroll', onScroll, { capture: true });
    },

    /** Shows `items` (sentences or trials, by onset) on a stream `duration` seconds long. */
    set(items, duration) {
      state.items = items;
      state.duration = duration;
      count.textContent = String(items.length);
      menu.hidden = items.length === 0;
      ends.replaceChildren(el('span', { text: '0' }), el('span', { text: `${items.length} ${items[0]?.kind === 'trial' ? 'trials' : 'sentences'}` }), el('span', { text: clock(duration) }));
      bar.replaceChildren(
        ...items.map((item, index) =>
          el('button', {
            type: 'button',
            class: 'sg-block',
            dataset: { odd: String(index % 2 === 1), event: String(item.event) },
            style: { left: at(item.t), width: `max(2px, ${at(item.duration)})` },
            title: `${index + 1}. ${item.text ?? item.kind} (${clock(item.t)})`,
            'aria-label': `${item.kind} ${index + 1}: ${item.text ?? ''}`,
            onclick: () => onPick(item),
          }),
        ),
      );
    },

    /** Moves the window to `[t0, t1)` and marks event `focus`. */
    move(t0, t1, focus) {
      state.focus = focus ?? null;
      window_.style.left = at(t0);
      window_.style.width = `max(3px, ${at(t1 - t0)})`;

      for (const block of bar.children) {
        block.toggleAttribute('data-focus', block.dataset.event === String(focus));
        block.toggleAttribute('data-inside', Number.parseFloat(block.style.left) <= (t1 / state.duration) * 100 && Number.parseFloat(block.style.left) >= (t0 / state.duration) * 100);
      }
    },

    /** The item after (`+1`) or before (`-1`) the one in focus, or the view's middle `t`. */
    step(direction, t) {
      const from = state.items.findIndex((item) => item.event === state.focus);

      if (from >= 0) {
        return state.items[from + direction] ?? null;
      }

      return direction > 0 ? (state.items.find((item) => item.t > t) ?? null) : (state.items.findLast((item) => item.t + item.duration < t) ?? null);
    },
  };
}
