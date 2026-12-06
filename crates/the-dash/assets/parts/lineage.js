// The lineage drawing: artifacts left to right, each node a store key that opens Store, each edge what was made from
// what. Forks and losing local copies are dashed and named in words, so they read without colour.

import { el, short, svg } from './dom.js';

/** A node's width. */
const NODE_WIDTH = 168;

/** A node's height. */
const NODE_HEIGHT = 58;

/** The space between columns. */
const GAP_X = 56;

/** The space between nodes of a column. */
const GAP_Y = 16;

/** Words for a node's flag. */
const FLAGS = { fork: 'fork', loser: 'losing copy', unpushed: 'not pushed' };

/** Each node's column: its longest path from a node with no inputs. A cycle's nodes go after the rest. */
function columns(nodes, edges) {
  const inputs = new Map(nodes.map((node) => [node.id, 0]));
  const outputs = new Map(nodes.map((node) => [node.id, []]));

  for (const edge of edges) {
    if (inputs.has(edge.from) && inputs.has(edge.to)) {
      inputs.set(edge.to, inputs.get(edge.to) + 1);
      outputs.get(edge.from).push(edge.to);
    }
  }

  const column = new Map();
  const ready = nodes.filter((node) => inputs.get(node.id) === 0).map((node) => node.id);

  for (const id of ready) {
    column.set(id, 0);
  }

  while (ready.length > 0) {
    const id = ready.shift();

    for (const next of outputs.get(id)) {
      column.set(next, Math.max(column.get(next) ?? 0, column.get(id) + 1));
      inputs.set(next, inputs.get(next) - 1);

      if (inputs.get(next) === 0) {
        ready.push(next);
      }
    }
  }

  const last = Math.max(0, ...column.values());

  for (const node of nodes) {
    if (!column.has(node.id) || inputs.get(node.id) > 0) {
      column.set(node.id, last + 1);
    }
  }

  return column;
}

/**
 * The lineage of `graph`: `{ nodes: [{ id, kind, label, key, flag? }], edges: [{ from, to, kind? }] }`, where `kind`
 * is what the artifact is (dataset, view, run, segment, state, scorecard, report...) and `flag` one of `fork`, `loser`
 * or `unpushed`. `options`: `name` (its accessible name), `onOpen(key)`.
 */
export function lineage(graph, options = {}) {
  const nodes = graph?.nodes ?? [];
  const edges = graph?.edges ?? [];
  const name = options.name ?? 'lineage';

  if (nodes.length === 0) {
    return el('div', { class: 'empty', text: 'no lineage to draw' });
  }

  const column = columns(nodes, edges);
  const byColumn = new Map();

  for (const node of nodes) {
    const at = column.get(node.id);
    byColumn.set(at, [...(byColumn.get(at) ?? []), node]);
  }

  const tallest = Math.max(...[...byColumn.values()].map((list) => list.length));
  const height = tallest * NODE_HEIGHT + (tallest - 1) * GAP_Y;
  const place = new Map();

  for (const [at, list] of byColumn) {
    const top = (height - (list.length * NODE_HEIGHT + (list.length - 1) * GAP_Y)) / 2;
    list.forEach((node, index) => place.set(node.id, { x: at * (NODE_WIDTH + GAP_X), y: top + index * (NODE_HEIGHT + GAP_Y) }));
  }

  const width = (Math.max(...column.values()) + 1) * (NODE_WIDTH + GAP_X) - GAP_X;
  const open = options.onOpen ?? ((key) => (location.hash = `#/store/${key}`));

  const lines = edges
    .filter((edge) => place.has(edge.from) && place.has(edge.to))
    .map((edge) => {
      const from = place.get(edge.from);
      const to = place.get(edge.to);
      const x1 = from.x + NODE_WIDTH;
      const y1 = from.y + NODE_HEIGHT / 2;
      const x2 = to.x;
      const y2 = to.y + NODE_HEIGHT / 2;
      const bend = Math.max(24, (x2 - x1) / 2);

      return svg('path', {
        class: 'ln-edge',
        dataset: { kind: edge.kind ?? 'made' },
        d: `M${x1} ${y1}C${x1 + bend} ${y1} ${x2 - bend} ${y2} ${x2} ${y2}`,
      });
    });

  const boxes = nodes.map((node) => {
    const { x, y } = place.get(node.id);
    const flag = FLAGS[node.flag];
    const words = `${node.kind}: ${node.label ?? ''} ${node.key ?? ''}${flag ? `, ${flag}` : ''}`;
    const activate = () => node.key && open(node.key);

    return svg(
      'g',
      {
        class: 'ln-node',
        dataset: { kind: node.kind ?? 'artifact', flag: node.flag ?? '' },
        transform: `translate(${x} ${y})`,
        tabindex: 0,
        role: 'button',
        'aria-label': `${words}; open in Store`,
        onclick: activate,
        onkeydown: (event) => {
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            activate();
          }
        },
      },
      svg('title', { text: words }),
      svg('rect', { width: NODE_WIDTH, height: NODE_HEIGHT, rx: 8 }),
      svg('text', { class: 'ln-kind', x: 10, y: 16, text: node.kind ?? 'artifact' }),
      flag ? svg('text', { class: 'ln-flag', x: NODE_WIDTH - 10, y: 16, 'text-anchor': 'end', text: flag }) : null,
      svg('text', { class: 'ln-label', x: 10, y: 34, text: truncate(node.label ?? '', 22) }),
      svg('text', { class: 'ln-key', x: 10, y: 49, text: node.key ? short(node.key) : 'no key' }),
    );
  });

  return el(
    'div',
    { class: 'lineage', role: 'group', 'aria-label': name },
    svg('svg', { width, height, viewBox: `0 0 ${width} ${height}` }, lines, boxes),
  );
}

/** `text` cut to `length` characters with an ellipsis. */
function truncate(text, length) {
  return text.length > length ? `${text.slice(0, length - 1)}…` : text;
}

/** A lineage table for the "show as table" switch: one row per edge, in words. */
export function lineageRows(graph) {
  const byId = new Map((graph?.nodes ?? []).map((node) => [node.id, node]));

  return (graph?.edges ?? []).map((edge) => {
    const from = byId.get(edge.from);
    const to = byId.get(edge.to);

    return {
      from: from ? `${from.kind} ${short(from.key)}` : edge.from,
      to: to ? `${to.kind} ${short(to.key)}` : edge.to,
      kind: edge.kind ?? 'made',
    };
  });
}
