// The explorer's space view: where the bytes are. A sunburst rings the store from the inside out (namespaces, their
// kinds, the kinds' largest artifacts), each arc's angle its size on disk, a pinned artifact solid and an unpinned one
// faint. A click on an arc drills into it (the centre steps back up), a hover names it in the centre. Beside it, what
// the ring in focus holds as a ranked list, and the largest artifacts; under it, how the listed artifacts filled the
// store over time, stacked by namespace. Everything is drawn from the one listing the page read.

import { count, el, svg } from '../../parts/dom.js';
import { bytesWords } from '../common.js';
import { GLYPH, ago, glyph, namespaceOf, tone } from './explorer.js';

/** The artifacts of a kind the outer ring draws one by one; the rest of the kind is one arc. */
const PER_KIND = 40;

/** The rings' inner and outer radii, in the drawing's units (it is 400 across). */
const RINGS = [
  [74, 116],
  [119, 156],
  [159, 192],
];

/** The thinnest arc drawn, in radians; thinner ones fold into their parent's colour. */
const MIN_ARC = 0.004;

/** The largest artifacts listed beside the sunburst. */
const BIGGEST = 8;

/** The width and height of the growth chart, in its own units. */
const [GROWTH_W, GROWTH_H] = [1000, 180];

/** The store as a tree: the root, its namespaces, their kinds, the kinds' largest artifacts and the rest of each. */
function tree(spaces) {
  return {
    id: 'store',
    name: 'the store',
    bytes: spaces.reduce((sum, space) => sum + space.bytes, 0),
    artifacts: spaces.reduce((sum, space) => sum + space.artifacts, 0),
    depth: 0,
    children: spaces.map((space) => ({
      id: space.name,
      name: space.name,
      space: space.name,
      bytes: space.bytes,
      artifacts: space.artifacts,
      depth: 1,
      children: space.kinds.map((kind) => {
        const shown = kind.listed.slice(0, PER_KIND);
        const rest = kind.bytes - shown.reduce((sum, artifact) => sum + artifact.bytes, 0);
        const leaves = shown.map((artifact) => ({ id: artifact.key, name: artifact.key.slice(0, 10), space: space.name, kind: kind.kind, bytes: artifact.bytes, artifact, depth: 3, children: [] }));

        if (rest > 0) {
          leaves.push({ id: `${kind.kind} rest`, name: `${count(Math.max(0, kind.artifacts - shown.length))} smaller`, space: space.name, kind: kind.kind, bytes: rest, rest: true, depth: 3, children: [] });
        }

        return { id: kind.kind, name: kind.kind.slice(space.name.length + 1) || kind.kind, space: space.name, kind: kind.kind, bytes: kind.bytes, artifacts: kind.artifacts, depth: 2, children: leaves };
      }),
    })),
  };
}

/** The arc from angle `a` to `b` between radii `r0` and `r1`, as SVG path data; angles from twelve o'clock, clockwise. */
function arc(a, b, r0, r1) {
  const point = (angle, r) => [r * Math.sin(angle), -r * Math.cos(angle)].map((v) => v.toFixed(2)).join(' ');
  const large = b - a > Math.PI ? 1 : 0;

  // A whole ring is two halves: one arc cannot start and end at the same point.
  if (b - a >= 2 * Math.PI - 1e-6) {
    return `M${point(0, r1)}A${r1} ${r1} 0 1 1 ${point(Math.PI, r1)}A${r1} ${r1} 0 1 1 ${point(0, r1)}M${point(0, r0)}A${r0} ${r0} 0 1 0 ${point(Math.PI, r0)}A${r0} ${r0} 0 1 0 ${point(0, r0)}Z`;
  }

  return `M${point(a, r1)}A${r1} ${r1} 0 ${large} 1 ${point(b, r1)}L${point(b, r0)}A${r0} ${r0} 0 ${large} 0 ${point(a, r0)}Z`;
}

/** The words of a node, for a title and the centre. */
function describe(node, total) {
  const share = total > 0 ? ` · ${((node.bytes / total) * 100).toFixed(1)}%` : '';
  const what = node.artifact ? `${node.kind} ${node.artifact.key.slice(0, 12)}…` : node.kind && node.rest ? `${node.kind}: ${node.name}` : (node.kind ?? node.name);

  return `${what}: ${bytesWords(node.bytes)}${share}`;
}

/** The sunburst of `root` (rings for up to three levels under it); `on` holds `drill(node)`, `up()`, `open(key)`, `hover(node)`. */
function sunburst(root, total, on) {
  const figure = svg('svg', { class: 'sx-sun', viewBox: '-200 -200 400 400', role: 'group', 'aria-label': `${describe(root, total)}, by part` });
  const centre = svg('g', { class: 'sx-sun-centre' });
  const arcs = svg('g', null);

  // Lays each level of children around the ring under its parent's angle.
  const lay = (node, a, b, ring) => {
    if (ring >= RINGS.length || node.bytes <= 0) {
      return;
    }

    let at = a;

    for (const child of node.children) {
      const sweep = ((b - a) * child.bytes) / node.bytes;
      const [r0, r1] = RINGS[ring];

      if (sweep >= MIN_ARC) {
        const faint = child.artifact ? child.artifact.pins.length === 0 : child.rest;
        const path = svg(
          'path',
          {
            d: arc(at + 0.002, at + sweep - 0.002, r0, r1),
            class: 'sx-arc',
            tabindex: 0,
            role: 'button',
            'aria-label': describe(child, total),
            dataset: { ring: String(ring), faint: String(Boolean(faint)) },
            style: { '--tone': tone(child.space) },
          },
          svg('title', { text: `${describe(child, total)}${child.artifact ? (faint ? ' · not pinned' : ' · pinned') : ''}` }),
        );
        const act = () => (child.artifact ? on.open(child.artifact.key) : child.children.length > 0 ? on.drill(child) : null);

        path.addEventListener('click', act);
        path.addEventListener('keydown', (event) => (event.key === 'Enter' || event.key === ' ') && (event.preventDefault(), act()));
        path.addEventListener('pointerenter', () => on.hover(child));
        path.addEventListener('focus', () => on.hover(child));
        path.addEventListener('pointerleave', () => on.hover(null));
        arcs.append(path);
        lay(child, at, at + sweep, ring + 1);
      }

      at += sweep;
    }
  };

  lay(root, 0, 2 * Math.PI, 0);
  figure.append(arcs, centre);

  return { figure, centre };
}

/** Fills the centre with `node`'s size, name and share; a step-up button when the view is drilled in. */
function fillCentre(centre, node, total, drilled, up) {
  const words = node.artifact ? node.artifact.key.slice(0, 10) : node.name;
  const share = total > 0 ? `${((node.bytes / total) * 100).toFixed(1)}% of the store` : '';

  centre.replaceChildren(
    svg('circle', { r: 70, class: 'sx-sun-hole' + (drilled ? ' is-up' : ''), tabindex: drilled ? 0 : -1, role: drilled ? 'button' : null, 'aria-label': drilled ? 'Step back out' : null }),
    svg('text', { y: -14, class: 'sx-sun-big', text: bytesWords(node.bytes) }),
    svg('text', { y: 8, class: 'sx-sun-name', text: words.length > 18 ? `${words.slice(0, 17)}…` : words }),
    svg('text', { y: 26, class: 'sx-sun-share', text: share }),
    drilled ? svg('text', { y: 48, class: 'sx-sun-up', text: '↩ back out' }) : null,
  );

  const hole = centre.firstChild;

  if (drilled) {
    hole.addEventListener('click', up);
    hole.addEventListener('keydown', (event) => event.key === 'Enter' && up());
  }
}

/** What the node in focus holds, largest first, each a row that drills in (or opens an artifact). */
function contents(node, on) {
  const most = Math.max(1, ...node.children.map((child) => child.bytes));

  return el(
    'ol',
    { class: 'sx-parts' },
    node.children.map((child) =>
      el(
        'li',
        null,
        el(
          'button',
          {
            type: 'button',
            class: 'sx-part',
            style: { '--tone': tone(child.space) },
            disabled: child.rest,
            onclick: () => (child.artifact ? on.open(child.artifact.key) : on.drill(child)),
            onpointerenter: () => on.hover(child),
            onpointerleave: () => on.hover(null),
          },
          el('span', { class: 'sx-part-dot' }),
          el('span', { class: `sx-part-name${child.artifact ? ' mono' : ''}`, text: child.name }),
          el('span', { class: 'sx-part-size', text: bytesWords(child.bytes) }),
          el('span', { class: 'sx-part-bar', 'aria-hidden': 'true' }, el('i', { style: { width: `${Math.max(1, (child.bytes / most) * 100).toFixed(1)}%` } })),
          child.artifacts ? el('span', { class: 'sx-part-count', title: `${count(child.artifacts)} artifacts` }, glyph(GLYPH.artifact), count(child.artifacts)) : child.artifact?.pins.length ? el('span', { class: 'sx-part-count', text: '📌' }) : el('span'),
        ),
      ),
    ),
  );
}

/** The largest listed artifacts, each a row that opens it. */
function biggest(listed, onOpen) {
  const top = [...listed].sort((a, b) => b.bytes - a.bytes).slice(0, BIGGEST);
  const most = Math.max(1, top[0]?.bytes ?? 1);

  return el(
    'ol',
    { class: 'sx-biggest' },
    top.map((artifact, index) =>
      el(
        'li',
        null,
        el(
          'button',
          { type: 'button', class: 'sx-big', style: { '--tone': tone(namespaceOf(artifact.kind)) }, title: `${artifact.kind} ${artifact.key}`, onclick: () => onOpen(artifact.key) },
          el('span', { class: 'sx-big-rank', text: String(index + 1) }),
          el('span', { class: 'sx-big-name' }, el('b', { text: artifact.kind }), el('span', { class: 'mono', text: artifact.key.slice(0, 10) })),
          el('span', { class: 'sx-big-size', text: bytesWords(artifact.bytes) }),
          el('span', { class: 'sx-big-bar', 'aria-hidden': 'true' }, el('i', { style: { width: `${((artifact.bytes / most) * 100).toFixed(1)}%` } })),
          el('span', { class: 'sx-big-meta' }, artifact.pins.length > 0 ? glyph(GLYPH.pin, 'icon sx-pin') : null, el('span', { text: ago(artifact.age_ms) })),
        ),
      ),
    ),
  );
}

/** How the listed artifacts filled the store: bytes written so far over time, stacked by namespace. */
function growth(spaces, listed) {
  const dated = listed.filter((artifact) => Number.isFinite(artifact.created_unix_ms)).sort((a, b) => a.created_unix_ms - b.created_unix_ms);

  if (dated.length < 2) {
    return null;
  }

  const names = spaces.map((space) => space.name);
  const [from, to] = [dated[0].created_unix_ms, Math.max(dated.at(-1).created_unix_ms, Date.now())];
  const total = dated.reduce((sum, artifact) => sum + artifact.bytes, 0);
  const x = (t) => ((t - from) / Math.max(1, to - from)) * GROWTH_W;
  const y = (bytes) => GROWTH_H - (bytes / Math.max(1, total)) * (GROWTH_H - 8);
  const running = Object.fromEntries(names.map((name) => [name, 0]));
  const steps = [{ t: from, sums: { ...running } }];

  for (const artifact of dated) {
    running[namespaceOf(artifact.kind)] = (running[namespaceOf(artifact.kind)] ?? 0) + artifact.bytes;
    steps.push({ t: artifact.created_unix_ms, sums: { ...running } });
  }

  steps.push({ t: to, sums: { ...running } });

  // Each band is the area between the stack under it and itself, drawn as steps: bytes arrive all at once.
  const bands = names.map((name, index) => {
    const below = (sums) => names.slice(0, index).reduce((sum, other) => sum + (sums[other] ?? 0), 0);
    const top = steps.flatMap((step, i) => [i > 0 ? `${x(step.t).toFixed(1)},${y(below(steps[i - 1].sums) + (steps[i - 1].sums[name] ?? 0)).toFixed(1)}` : null, `${x(step.t).toFixed(1)},${y(below(step.sums) + (step.sums[name] ?? 0)).toFixed(1)}`]).filter(Boolean);
    const bottom = [...steps].reverse().map((step) => `${x(step.t).toFixed(1)},${y(below(step.sums)).toFixed(1)}`);

    return svg('polygon', { class: 'sx-growth-band', points: [...top, ...bottom].join(' '), style: { '--tone': tone(name) } }, svg('title', { text: `${name}: ${bytesWords(running[name] ?? 0)}` }));
  });
  const day = (t) => new Date(t).toLocaleDateString(undefined, { month: 'short', day: 'numeric' });

  return el(
    'figure',
    { class: 'sx-growth' },
    el('figcaption', null, el('b', { text: '📈 How it filled' }), el('span', { class: 'muted small', text: `the ${count(dated.length)} largest artifacts, ${bytesWords(total)}, by when each was written` })),
    svg('svg', { viewBox: `0 0 ${GROWTH_W} ${GROWTH_H}`, preserveAspectRatio: 'none', class: 'sx-growth-plot', role: 'img', 'aria-label': `Bytes written over time, from ${day(from)} to ${day(to)}` }, bands),
    el('div', { class: 'sx-growth-axis' }, el('span', { text: day(from) }), el('span', { text: 'now' })),
  );
}

/** The space view of `spaces` (with `listed`, the artifacts the page read), focused on `focus` (a namespace or kind name, or none). */
export function storeSpace(spaces, listed, focus, { onKind, onKey }) {
  const root = tree(spaces);
  const total = root.bytes;
  const find = (node, id) => (node.id === id ? node : node.children.reduce((found, child) => found ?? find(child, id), null));
  const state = { node: (focus && find(root, focus)) || root };
  const wheel = el('div', { class: 'sx-sun-wrap' });
  const side = el('div', { class: 'sx-side' });
  const trail = el('nav', { class: 'sx-trail', 'aria-label': 'Where the view is' });

  if (total <= 0) {
    return el('p', { class: 'sx-empty', text: 'Nothing to draw.' });
  }

  const path = (node) => {
    const chain = [root];

    for (const id of [node.space, node.kind].filter(Boolean)) {
      const next = chain.at(-1).children.find((child) => child.id === id);

      if (next && next !== chain.at(-1)) {
        chain.push(next);
      }
    }

    return chain;
  };

  let sun = null;

  const draw = () => {
    const node = state.node;
    const chain = path(node).filter((entry, index, all) => all.indexOf(entry) === index);

    sun = sunburst(node, total, on);
    fillCentre(sun.centre, node, total, node !== root, on.up);
    wheel.replaceChildren(sun.figure, el('div', { class: 'sx-sun-key' }, el('span', null, el('i', { class: 'sx-key-solid' }), 'pinned'), el('span', null, el('i', { class: 'sx-key-faint' }), 'not pinned'), el('span', { class: 'muted', text: 'click to drill in' })));
    trail.replaceChildren(
      ...chain.map((entry, index) =>
        el('button', { type: 'button', class: 'sx-trail-step', 'aria-current': index === chain.length - 1 ? 'location' : null, onclick: () => on.drill(entry) }, index === 0 ? glyph(GLYPH.home) : null, el('span', { text: entry === root ? 'store' : entry.name })),
      ),
    );
    side.replaceChildren(
      el('div', { class: 'sx-side-head' }, el('b', { text: node === root ? '🗂 Namespaces' : node.depth === 1 ? '📦 Kinds' : '📄 Artifacts' }), node.kind ? el('button', { type: 'button', class: 'sx-open-cols', onclick: () => onKind(node.space, node.kind) }, glyph(GLYPH.chevron), 'open in columns') : null),
      contents(node, on),
    );
  };

  const on = {
    drill: (node) => {
      state.node = node;
      draw();
    },
    up: () => {
      const chain = path(state.node);
      state.node = chain.at(-2) ?? root;
      draw();
    },
    open: onKey,
    hover: (node) => sun && fillCentre(sun.centre, node ?? state.node, total, !node && state.node !== root, on.up),
  };

  draw();

  return el(
    'div',
    { class: 'sx-space' },
    trail,
    el('div', { class: 'sx-space-main' }, wheel, side, el('div', { class: 'sx-side' }, el('div', { class: 'sx-side-head' }, el('b', { text: '🏋️ Biggest' })), biggest(listed, onKey))),
    growth(spaces, listed),
  );
}
