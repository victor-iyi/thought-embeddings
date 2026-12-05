// The form parts every page may use (their styles are in `styles/parts/forms.css`, each shown in `kit.html`), reached
// through `dom.js`:
//   button(label, { kind, small, icon, ...attributes })  kind: 'primary' | 'secondary' (default) | 'danger' | 'ghost'
//   iconButton(glyph, label, attributes), copyButton(text, label), iconSummary(glyph, label)  icon-only controls
//   field(label, control, { help, wide })                 a label over its control, with help text under it
//   checkField(label, { checked, help, ...attributes })   a checkbox and its words, one click target
//   formGrid(...fields), formRow(...controls)             fields in auto-fitting columns; controls in a wrapping row
//   emptyState({ title, body, actions, glyph }), goTo(label, hash), skeleton({ lines, blocks })
//   notice(text, { tone, title })                         tone: 'info' (default) | 'success' | 'warning' | 'danger'
//   toast(text, { tone, timeoutMs })                      a passing message at the corner; at most four at once
//   progressBar(fraction, text) -> { node, set }          `null` draws the bar as unknown
//   logBox({ maxLines, label }) -> { node, append, clear } monospace lines, newest kept, follows the end

import { el, icon, isNumber, setText } from './dom.js';

/** A button: `kind` is `primary`, `secondary` (the default), `danger` or `ghost`; `small` makes it compact. */
export function button(label, { kind = 'secondary', small = false, icon: glyph, ...attributes } = {}) {
  const classes = ['button', kind === 'secondary' ? null : kind, small ? 'small' : null].filter(Boolean).join(' ');

  return el('button', { type: 'button', ...attributes, class: [classes, attributes.class].filter(Boolean).join(' ') }, glyph ? icon(glyph) : null, label);
}

/** A button that is only an icon: `label` is its accessible name and its tooltip. */
export function iconButton(glyph, label, { small = true, ...attributes } = {}) {
  return el('button', {
    type: 'button',
    title: label,
    'aria-label': label,
    ...attributes,
    class: ['button', 'icon-only', small ? 'small' : null, attributes.class].filter(Boolean).join(' '),
  }, icon(glyph));
}

/** A disclosure's summary that is only an icon, `label` its accessible name and its tooltip; pressed while open. */
export function iconSummary(glyph, label) {
  return el('summary', { class: 'button icon-only small', title: label, 'aria-label': label }, icon(glyph));
}

/** A copy button for `text` (or the text `text()` returns): a tick for a moment once copied, a cross if it failed. */
export function copyButton(text, label = 'Copy') {
  const node = iconButton('copy', label, {
    onclick: async () => {
      let done = true;

      try {
        await navigator.clipboard.writeText(typeof text === 'function' ? text() : text);
      } catch {
        done = false;
      }

      node.dataset.done = String(done);
      node.replaceChildren(icon(done ? 'check' : 'cross'));
      node.title = done ? 'Copied' : 'Copy failed';

      setTimeout(() => {
        delete node.dataset.done;
        node.replaceChildren(icon('copy'));
        node.title = label;
      }, 1400);
    },
  });

  return node;
}

/** How many fields this page has numbered, so each label names its control. */
let fields = 0;

/** A field: its label over `control` (an input, a select, a textarea, or any element), then `help` in small words. */
export function field(label, control, { help, wide = false } = {}) {
  fields += 1;
  const id = control.id || `field-${fields}`;
  const helpId = help ? `${id}-help` : null;
  control.id = id;

  if (helpId) {
    control.setAttribute('aria-describedby', helpId);
  }

  return el(
    'div',
    { class: wide ? 'field wide' : 'field' },
    el('label', { for: id, text: label }),
    control,
    help ? el('p', { class: 'help', id: helpId, text: help }) : null,
  );
}

/** A checkbox and its words as one click target, with optional help under it. */
export function checkField(label, { checked = false, help, ...attributes } = {}) {
  const input = el('input', { type: 'checkbox', ...attributes });
  input.checked = checked;

  return el('div', { class: 'field' }, el('label', { class: 'check' }, input, el('span', { text: label })), help ? el('p', { class: 'help', text: help }) : null);
}

/** Fields laid out in as many columns as fit, each at least the width a select needs. */
export function formGrid(...children) {
  return el('div', { class: 'form-grid' }, ...children);
}

/** Controls in one wrapping row; give the last the class `push` to set it at the right. */
export function formRow(...children) {
  return el('div', { class: 'form-row' }, ...children);
}

/**
 * An empty state that says what to do next: a glyph, a title, a line of why, and the actions that fill the page (a
 * link to the page that starts the work, or the job's button); `role` is `status`, or `alert` for a failure.
 */
export function emptyState({ title, body, actions = [], glyph = 'info', role = 'status', mono = false } = {}) {
  return el(
    'div',
    { class: 'empty', role },
    el('span', { class: 'empty-glyph', 'aria-hidden': 'true' }, icon(glyph)),
    title ? el('h2', { text: title }) : null,
    body ? el('p', { class: mono ? 'mono' : null, text: body }) : null,
    actions.length > 0 ? el('div', { class: 'empty-actions' }, actions) : null,
  );
}

/** A link styled as a button, to the page `hash` names: the next step an empty state offers. */
export function goTo(label, hash, { kind = 'primary' } = {}) {
  return el('a', { class: kind === 'secondary' ? 'button' : `button ${kind}`, href: hash, text: label });
}

/**
 * A loading placeholder shaped like what is coming: `lines` bars of text, then `blocks` panels; it says "Loading" to
 * a screen reader and shimmers unless motion is reduced.
 */
export function skeleton({ lines = 2, blocks = 2, label = 'Loading' } = {}) {
  return el(
    'div',
    { class: 'skeleton', role: 'status', 'aria-label': label, 'aria-busy': 'true' },
    Array.from({ length: lines }, (_, index) => el('span', { class: 'skeleton-line', style: { width: `${index === 0 ? 42 : 68 - index * 9}%` } })),
    blocks > 0 ? el('div', { class: 'skeleton-blocks' }, Array.from({ length: blocks }, () => el('span', { class: 'skeleton-block' }))) : null,
  );
}

/** The glyph each tone of a notice carries, so a tone reads without its colour. */
const TONE_GLYPHS = { info: 'info', success: 'check', warning: 'warning', danger: 'cross' };

/** An inline notice: a glyph, an optional bold title, and `text`; `tone` is `info`, `success`, `warning` or `danger`. */
export function notice(text, { tone = 'info', title } = {}) {
  return el(
    'div',
    { class: 'notice', dataset: { tone }, role: tone === 'danger' || tone === 'warning' ? 'alert' : 'status' },
    icon(TONE_GLYPHS[tone] ?? 'info'),
    el('div', null, title ? el('strong', { text: title }) : null, title ? ' ' : null, text),
  );
}

/** The most toasts on screen at once; a new one past it removes the oldest. */
const MAX_TOASTS = 4;

/** How long a toast stays, unless its caller says otherwise. */
const TOAST_MS = 5000;

/** The corner region toasts appear in, made on first use. */
let toasts = null;

/** Shows `text` as a passing message at the corner of the page; returns the function that removes it early. */
export function toast(text, { tone = 'info', timeoutMs = TOAST_MS } = {}) {
  if (!toasts) {
    toasts = el('div', { class: 'toasts', role: 'status', 'aria-live': 'polite' });
    document.body.append(toasts);
  }

  const node = notice(text, { tone });
  node.removeAttribute('role');
  node.classList.add('toast');
  const close = el('button', { type: 'button', class: 'button ghost small', 'aria-label': 'Dismiss', text: '×' });
  node.append(close);

  let timer = 0;
  const dismiss = () => {
    clearTimeout(timer);
    node.remove();
  };

  close.addEventListener('click', dismiss);
  toasts.append(node);

  while (toasts.childElementCount > MAX_TOASTS) {
    toasts.firstElementChild.remove();
  }

  if (timeoutMs > 0) {
    timer = setTimeout(dismiss, timeoutMs);
  }

  return dismiss;
}

/** A progress bar with an optional line of words over it; `set(fraction, text)` moves it, `null` draws it unknown. */
export function progressBar(fraction = null, text = '') {
  const fill = el('span');
  const bar = el('div', { class: 'progress', role: 'progressbar', 'aria-valuemin': 0, 'aria-valuemax': 100 }, fill);
  const words = el('span', { class: 'progress-text' });
  const node = el('div', { class: 'progress-row' }, words, bar);

  const set = (next, label) => {
    const known = isNumber(next);
    const percent = known ? Math.max(0, Math.min(100, next * 100)) : 0;
    bar.dataset.known = String(known);
    fill.style.width = `${percent}%`;

    if (known) {
      bar.setAttribute('aria-valuenow', percent.toFixed(0));
    } else {
      bar.removeAttribute('aria-valuenow');
    }

    if (label !== undefined) {
      setText(words, label);
      words.hidden = !label;
    }
  };

  set(fraction, text);

  return { node, set };
}

/** The most lines a log box keeps unless told otherwise; older lines are dropped as new ones arrive. */
const LOG_LINES = 2000;

/**
 * A log viewer: monospace lines in a box of bounded height that scrolls; it keeps the newest `maxLines` and follows
 * the end unless the reader has scrolled up. Appends within one frame are drawn once.
 */
export function logBox({ maxLines = LOG_LINES, label = 'Log' } = {}) {
  const pre = el('pre', { class: 'logbox', tabindex: 0, role: 'log', 'aria-label': label });
  const lines = [];
  let frame = 0;

  const draw = () => {
    frame = 0;
    const follow = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 8;
    pre.textContent = lines.join('\n');

    if (follow) {
      pre.scrollTop = pre.scrollHeight;
    }
  };

  const schedule = () => {
    if (!frame) {
      frame = requestAnimationFrame(draw);
    }
  };

  return {
    node: pre,
    append(more) {
      for (const line of Array.isArray(more) ? more : String(more).split('\n')) {
        lines.push(String(line));
      }

      if (lines.length > maxLines) {
        lines.splice(0, lines.length - maxLines);
      }

      schedule();
    },
    clear() {
      lines.length = 0;
      schedule();
    },
  };
}
