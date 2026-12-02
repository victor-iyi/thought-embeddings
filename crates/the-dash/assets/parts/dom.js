// The kit's small tools: element builders for HTML and SVG, the shared SVG patterns, number formatting that never
// prints a missing value as a number, the page's mode (development throws where production refuses), and the theme's
// colours resolved for canvas drawing.
//
// The form parts every page may use (their styles are in `styles/parts/forms.css`, each shown in `kit.html`):
//   button(label, { kind, small, icon, ...attributes })  kind: 'primary' | 'secondary' (default) | 'danger' | 'ghost'
//   field(label, control, { help, wide })                 a label over its control, with help text under it
//   checkField(label, { checked, help, ...attributes })   a checkbox and its words, one click target
//   formGrid(...fields), formRow(...controls)             fields in auto-fitting columns; controls in a wrapping row
//   notice(text, { tone, title })                         tone: 'info' (default) | 'success' | 'warning' | 'danger'
//   toast(text, { tone, timeoutMs })                      a passing message at the corner; at most four at once
//   progressBar(fraction, text) -> { node, set }          `null` draws the bar as unknown
//   logBox({ maxLines, label }) -> { node, append, clear } monospace lines, newest kept, follows the end

/** The SVG namespace, read from a parsed element so no address is written in the page. */
const SVG_NS = (() => {
  const template = document.createElement('template');
  template.innerHTML = '<svg></svg>';

  return template.content.firstElementChild.namespaceURI;
})();

/** Sets `attributes` on `node`: `class`, `text`, `on<event>` handlers, `style` objects, and plain attributes. */
function assign(node, attributes) {
  for (const [name, value] of Object.entries(attributes ?? {})) {
    if (value === undefined || value === null || value === false) {
      continue;
    }

    if (name === 'text') {
      node.textContent = String(value);
    } else if (name === 'style' && typeof value === 'object') {
      for (const [property, setting] of Object.entries(value)) {
        node.style.setProperty(property, setting);
      }
    } else if (name.startsWith('on') && typeof value === 'function') {
      node.addEventListener(name.slice(2), value);
    } else if (name === 'dataset') {
      Object.assign(node.dataset, value);
    } else {
      node.setAttribute(name, value === true ? '' : String(value));
    }
  }
}

/** Appends each child: nodes, strings as text, arrays flattened, nothing for `null`, `undefined` or `false`. */
function append(node, children) {
  for (const child of children.flat(Infinity)) {
    if (child === null || child === undefined || child === false) {
      continue;
    }

    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }

  return node;
}

/** An HTML element. */
export function el(tag, attributes, ...children) {
  const node = document.createElement(tag);
  assign(node, attributes);

  return append(node, children);
}

/** An SVG element. */
export function svg(tag, attributes, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  assign(node, attributes);

  return append(node, children);
}

// Glyphs are drawn, not typed: a font's emoji forms differ between systems, and an outline icon takes `currentColor`.
const GLYPHS = {
  play: 'M4 2.5v11l9-5.5z',
  pause: 'M3.5 2.5h3v11h-3zM9.5 2.5h3v11h-3z',
  stop: 'M3 3h10v10H3z',
  hourglass: 'M3.5 1.5h9v1.2c0 2.2-1.8 3.9-3.3 5.3 1.5 1.4 3.3 3.1 3.3 5.3v1.2h-9v-1.2c0-2.2 1.8-3.9 3.3-5.3C5.3 6.6 3.5 4.9 3.5 2.7z',
  check: 'M2 8.6l1.6-1.6 3 3L12.4 4.2 14 5.8 6.6 13.2z',
  cross: 'M3.4 2l4.6 4.6L12.6 2 14 3.4 9.4 8l4.6 4.6-1.4 1.4L8 9.4 3.4 14 2 12.6 6.6 8 2 3.4z',
  question:
    'M8 1.5c2.4 0 4.2 1.5 4.2 3.6 0 1.7-1 2.6-2.1 3.3-.9.6-1.2 1-1.2 1.9v.4H7v-.5c0-1.6.6-2.3 1.8-3.1.9-.6 1.4-1 1.4-1.9 0-1-.9-1.7-2.2-1.7S5.8 4.3 5.7 5.5H3.8C3.9 3.1 5.6 1.5 8 1.5zM6.8 12.3h2.2v2.2H6.8z',
  dot: 'M8 5a3 3 0 1 1 0 6a3 3 0 1 1 0-6z',
  arrows: 'M2 5h9.2L9 2.8 10.2 1.6 14.6 6l-4.4 4.4L9 9.2 11.2 7H2zM14 11H4.8L7 13.2 5.8 14.4 1.4 10l4.4-4.4L7 6.8 4.8 9H14z',
  slashed:
    'M8 1.5a6.5 6.5 0 1 1 0 13a6.5 6.5 0 1 1 0-13zm0 1.8c-1 0-2 .3-2.7.9l6.5 6.5c.6-.8.9-1.7.9-2.7A4.7 4.7 0 0 0 8 3.3zM4.2 5.4c-.6.8-.9 1.6-.9 2.6A4.7 4.7 0 0 0 8 12.7c1 0 1.9-.3 2.6-.9z',
  ellipsis: 'M2 6.6h2.8v2.8H2zM6.6 6.6h2.8v2.8H6.6zM11.2 6.6H14v2.8h-2.8z',
  lock: 'M5 7V5.2C5 3.4 6.3 2 8 2s3 1.4 3 3.2V7h1v7H4V7zm1.6 0h2.8V5.2c0-.9-.6-1.6-1.4-1.6s-1.4.7-1.4 1.6z',
  warning: 'M8 1.5l7 12.5H1zM7.1 5.8v4h1.8v-4zm0 5.2v1.8h1.8V11z',
  link: 'M6.5 9.5l3-3M7 4.5l1.2-1.2a2.6 2.6 0 0 1 3.6 3.6L10.6 8M9 11.5l-1.2 1.2a2.6 2.6 0 0 1-3.6-3.6L5.4 8',
  search: 'M7 2.5a4.5 4.5 0 1 1 0 9a4.5 4.5 0 1 1 0-9zM10.4 10.4L13.5 13.5',
  sun: 'M8 5.2a2.8 2.8 0 1 1 0 5.6a2.8 2.8 0 1 1 0-5.6zM8 1.5v1.6M8 12.9v1.6M1.5 8h1.6M12.9 8h1.6M3.4 3.4l1.1 1.1M11.5 11.5l1.1 1.1M3.4 12.6l1.1-1.1M11.5 4.5l1.1-1.1',
  moon: 'M13.5 9.6A5.8 5.8 0 0 1 6.4 2.5a5.8 5.8 0 1 0 7.1 7.1z',
  screen: 'M2 3h12v8H2zM6 14h4M8 11v3',
  info: 'M8 1.5a6.5 6.5 0 1 1 0 13a6.5 6.5 0 1 1 0-13zM7.1 7v4.8h1.8V7zm0-2.8V6h1.8V4.2z',
};

/** Glyphs drawn as outlines rather than filled shapes. */
const STROKED = new Set(['link', 'search', 'sun', 'screen']);

/** A 16-unit icon of one path with `attributes` (`d` and how it is painted), `aria-hidden` like every icon. */
export function pathIcon(attributes, className = 'icon') {
  return svg('svg', { class: className, viewBox: '0 0 16 16', 'aria-hidden': 'true', focusable: 'false' }, svg('path', attributes));
}

/** An icon by name, `aria-hidden` because the word beside it carries the meaning. */
export function icon(name, className = 'icon') {
  const stroked = STROKED.has(name);

  return pathIcon(
    {
      d: GLYPHS[name] ?? GLYPHS.dot,
      fill: stroked ? 'none' : 'currentColor',
      stroke: stroked ? 'currentColor' : 'none',
      'stroke-width': stroked ? 1.6 : 0,
      'stroke-linecap': 'round',
    },
    className,
  );
}

/** Makes sure the page holds the hatch patterns the marks refer to by id; they take their colours from the theme. */
export function ensureDefs() {
  if (document.getElementById('the-hatch-floor')) {
    return;
  }

  const hatch = (id, className, gap) =>
    svg(
      'pattern',
      { id, class: className, width: gap, height: gap, patternUnits: 'userSpaceOnUse', patternTransform: 'rotate(45)' },
      svg('line', { x1: 0, y1: 0, x2: 0, y2: gap }),
    );

  const defs = svg(
    'svg',
    { width: 0, height: 0, 'aria-hidden': 'true', style: { position: 'absolute' } },
    svg('defs', null, hatch('the-hatch-floor', 'hatch-floor', 5), hatch('the-hatch-mixed', 'hatch-mixed', 6)),
  );

  document.body.prepend(defs);
}

/** Whether `value` is a finite number: `null` (Verdict's NaN), `undefined` and strings are not. */
export function isNumber(value) {
  return typeof value === 'number' && Number.isFinite(value);
}

/** `value` at `digits` fixed digits, or the word "unknown". */
export function fixed(value, digits = 3) {
  return isNumber(value) ? value.toFixed(digits) : 'unknown';
}

/** `value` with its sign at `digits` fixed digits, or "unknown". */
export function signed(value, digits = 3) {
  if (!isNumber(value)) {
    return 'unknown';
  }

  const text = Math.abs(value).toFixed(digits);

  return value < 0 ? `−${text}` : `+${text}`;
}

/** A whole number with thousands grouped, or "unknown". */
export function count(value) {
  return isNumber(value) ? Math.round(value).toLocaleString('en-GB') : 'unknown';
}

/** A duration in seconds as hours, minutes and seconds, with its units. */
export function duration(seconds) {
  if (!isNumber(seconds)) {
    return 'unknown';
  }

  const whole = Math.max(0, Math.round(seconds));
  const hours = Math.floor(whole / 3600);
  const minutes = Math.floor((whole % 3600) / 60);
  const rest = whole % 60;

  if (hours > 0) {
    return `${hours} h ${String(minutes).padStart(2, '0')} min`;
  }

  if (minutes > 0) {
    return `${minutes} min ${String(rest).padStart(2, '0')} s`;
  }

  return `${rest} s`;
}

/**
 * `text` as the two parts of a name cut in the middle (an element with class `cut` holds them): the start, which ends
 * in an ellipsis when the line is short of room, and its last two `/` parts, which always show, so two runs that
 * differ only in fold and seed never read the same. The element's text is still the whole name, so its accessible name
 * is too; give it the name as `title` for a pointer.
 */
export function cutParts(text) {
  const whole = String(text ?? '');
  const last = whole.lastIndexOf('/');
  const at = last > 0 ? whole.lastIndexOf('/', last - 1) : -1;
  const split = at >= 0 ? at : last;

  if (split < 0) {
    return [el('span', { class: 'cut-head', text: whole })];
  }

  return [el('span', { class: 'cut-head', text: whole.slice(0, split) }), el('span', { class: 'cut-tail', text: whole.slice(split) })];
}

/** Sets the text of `node` (an element holding one text node, or none) only when it differs, keeping that text node. */
export function setText(node, text) {
  const only = node.childNodes.length === 1 && node.firstChild.nodeType === Node.TEXT_NODE ? node.firstChild : null;

  if (only) {
    if (only.nodeValue !== text) {
      only.nodeValue = text;
    }
  } else if (node.textContent !== text) {
    node.textContent = text;
  }
}

/**
 * Makes the children of `target` read as `fresh` (a list of nodes built the same way), changing only the text nodes
 * whose words differ while the two have the same shape; a different shape replaces the children. So a heartbeat
 * moves words, never an element, and a screen reader or a focused control nearby is left alone.
 */
export function patchChildren(target, fresh) {
  const same = (a, b) =>
    a.nodeType === b.nodeType &&
    a.nodeName === b.nodeName &&
    a.childNodes.length === b.childNodes.length &&
    (a.nodeType !== Node.ELEMENT_NODE || a.getAttribute('class') === b.getAttribute('class')) &&
    [...a.childNodes].every((child, index) => same(child, b.childNodes[index]));
  const nodes = fresh.filter((node) => node !== null && node !== undefined);

  if (target.childNodes.length !== nodes.length || !nodes.every((node, index) => same(target.childNodes[index], node))) {
    target.replaceChildren(...nodes);
    return;
  }

  const copy = (into, from) => {
    if (into.nodeType === Node.TEXT_NODE) {
      if (into.nodeValue !== from.nodeValue) {
        into.nodeValue = from.nodeValue;
      }

      return;
    }

    into.childNodes.forEach((child, index) => copy(child, from.childNodes[index]));
  };

  nodes.forEach((node, index) => copy(target.childNodes[index], node));
}

/** The first eight hex digits of a key, which is how the page names an artifact. */
export function short(key) {
  return typeof key === 'string' ? key.slice(0, 8) : '';
}

/**
 * The page's mode: `development` throws on a refusal so a mistake fails loudly; anything else shows it. The address's
 * `?mode=` wins (open `/?mode=development` or `assets/kit.html?mode=development`), then the page's `data-mode`.
 */
export function mode() {
  const asked = new URLSearchParams(location.search).get('mode') ?? document.documentElement.dataset.mode;

  return asked === 'development' ? 'development' : 'production';
}

/** A refusal: thrown in development (or when `strict` says so), returned as a message in production. */
export function refuse(message, strict) {
  const throws = strict ?? mode() === 'development';

  if (throws) {
    throw new TypeError(message);
  }

  return message;
}

/** A probe element whose computed colour resolves a theme token to the value canvas drawing needs. */
let probe = null;

/** The current value of a colour token such as `--role-model`, as an `rgb()` string. */
export function colour(token) {
  if (!probe) {
    probe = el('span', { 'aria-hidden': 'true', style: { display: 'none' } });
    document.body.append(probe);
  }

  probe.style.color = `var(${token})`;

  return getComputedStyle(probe).color;
}

/** `colour(token)` with its alpha set to `alpha`. */
export function faded(token, alpha) {
  const rgb = colour(token).match(/[\d.]+/g) ?? ['0', '0', '0'];

  return `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alpha})`;
}

/** Where the viewer's theme choice is remembered in this browser. */
const THEME_KEY = 'the-dash-theme';

/** The theme choice remembered in this browser: `light`, `dark`, or `system` when none (or storage is off). */
export function storedTheme() {
  try {
    const value = localStorage.getItem(THEME_KEY);
    return value === 'light' || value === 'dark' ? value : 'system';
  } catch {
    return 'system';
  }
}

/** Applies `choice` (`system`, `light` or `dark`) to the page, remembers it, and tells the charts to redraw. */
export function applyTheme(choice) {
  if (choice === 'light' || choice === 'dark') {
    document.documentElement.dataset.theme = choice;
  } else {
    delete document.documentElement.dataset.theme;
  }

  try {
    if (choice === 'light' || choice === 'dark') {
      localStorage.setItem(THEME_KEY, choice);
    } else {
      localStorage.removeItem(THEME_KEY);
    }
  } catch {
    // Storage may be off; the choice then lasts as long as the page.
  }

  document.dispatchEvent(new CustomEvent('the:theme', { detail: choice }));
}

/** The glyph of each theme choice in the switch; its word is the button's name and tooltip. */
const THEME_GLYPHS = { system: 'screen', light: 'sun', dark: 'moon' };

/** The theme switch: the system's setting, or light or dark by choice, as three glyphs each named by its word. */
export function themeSwitch() {
  const current = storedTheme();
  const group = el('div', { class: 'segmented theme-switch', role: 'group', 'aria-label': 'Theme' });

  for (const choice of ['system', 'light', 'dark']) {
    const word = choice[0].toUpperCase() + choice.slice(1);

    group.append(
      el('button', {
        type: 'button',
        'aria-pressed': String(choice === current),
        'aria-label': `${word} theme`,
        title: `${word} theme`,
        onclick: (event) => {
          for (const button of group.querySelectorAll('button')) {
            button.setAttribute('aria-pressed', String(button === event.currentTarget));
          }

          applyTheme(choice);
        },
      }, icon(THEME_GLYPHS[choice])),
    );
  }

  return group;
}

/** Calls `callback` whenever the theme changes, by the system's setting or the page's switch; returns the undo. */
export function onTheme(callback) {
  const media = matchMedia('(prefers-color-scheme: dark)');
  const listener = () => callback();
  media.addEventListener('change', listener);
  document.addEventListener('the:theme', listener);

  return () => {
    media.removeEventListener('change', listener);
    document.removeEventListener('the:theme', listener);
  };
}

// ---------------------------------------------------------------- form parts

/** A button: `kind` is `primary`, `secondary` (the default), `danger` or `ghost`; `small` makes it compact. */
export function button(label, { kind = 'secondary', small = false, icon: glyph, ...attributes } = {}) {
  const classes = ['button', kind === 'secondary' ? null : kind, small ? 'small' : null].filter(Boolean).join(' ');

  return el('button', { type: 'button', ...attributes, class: [classes, attributes.class].filter(Boolean).join(' ') }, glyph ? icon(glyph) : null, label);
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
