// Compare's Spaces section, for exactly two runs: their pictures of the same test units side by side, run b turned
// and scaled onto run a, each point coloured by how far it moved; hovering or picking a point in one marks the same
// unit in the other. Beside them, the linear CKA `the lens compare` stored for the pair, with its chance level and
// basis, or the command and the job that make it; and the caption that says what the section is not.

import { count, el, fixed, iconSummary, isNumber } from '../../parts/dom.js';
import { startJob } from '../../api.js';
import { getFrame } from '../../parts/binary.js';
import { lut } from '../../parts/gl/colormap.js';
import { hasWebGl2 } from '../../parts/gl/context.js';
import { adoptGlStyles, colorbar, tooltip } from '../../parts/gl/overlay.js';
import { PICKED, mountPoints } from '../../parts/gl/points.js';
import { dataTable } from '../../parts/table.js';
import { adoptSpaceStyles } from '../space/style.js';

/** The role and method the section compares: held-out test rows, principal components. */
const ROLE = 'test';
const METHOD = 'pca';

/** Steps of the displacement colour map. */
const STEPS = 256;

/** Rows the text table of the matched units shows. */
const TABLE_ROWS = 500;

/** Each shared point's displacement as a code into {@link STEPS} steps of viridis, with the map's top. */
function displacementColours(displacement) {
  let high = 0;

  for (const d of displacement) {
    high = Math.max(high, d);
  }

  const top = high || 1;
  const codes = new Uint32Array(displacement.length);

  for (let i = 0; i < displacement.length; i += 1) {
    codes[i] = Math.min(STEPS - 1, Math.round((displacement[i] / top) * (STEPS - 1)));
  }

  const table = lut('viridis');
  const colours = Array.from({ length: STEPS }, (_, i) => [table[i * 4] / 255, table[i * 4 + 1] / 255, table[i * 4 + 2] / 255, 1]);

  return { codes, colours, high: top };
}

/** The matched units as a table: the first {@link TABLE_ROWS}, largest displacement first. */
function matchedTable(columns) {
  const order = Array.from(columns.unit, (_, i) => i).sort((a, b) => columns.displacement[b] - columns.displacement[a]);

  return dataTable({
    caption: `Units both pictures show, largest displacement first (${count(order.length)} in all)`,
    columns: [
      { key: 'unit', label: 'unit', numeric: true },
      { key: 'a_row', label: 'row in a', numeric: true },
      { key: 'b_row', label: 'row in b', numeric: true },
      { key: 'displacement', label: 'displacement (spreads)', numeric: true },
    ],
    rows: order.slice(0, TABLE_ROWS).map((i) => ({ unit: String(columns.unit[i]), a_row: String(columns.a_row[i]), b_row: String(columns.b_row[i]), displacement: fixed(columns.displacement[i], 3) })),
  });
}

/** The CKA card: the stored number with its chance level and basis, or how to make it. */
function ckaCard(cka) {
  if (!cka.comparison) {
    return el(
      'div',
      { class: 'prop', tabindex: 0 },
      el('span', { class: 'prop-name', text: 'Linear CKA' }),
      el('span', { class: 'prop-status', text: 'not made' }),
      el('p', { class: 'prop-detail', text: `${cka.missing}. It is computed once and stored:` }),
      el('code', { class: 'mono small', text: cka.command }),
      el('button', {
        type: 'button',
        class: 'btn',
        text: 'Compute it',
        onclick: async (event) => {
          const button = event.currentTarget;
          button.disabled = true;
          const job = await startJob(cka.job).catch((error) => ({ error }));
          button.replaceWith(el('p', { class: 'muted small', role: 'status', text: job?.error ? String(job.error.message ?? job.error) : 'Started: the number appears here once it is stored. Its log is on the Operate page.' }));
        },
      }),
    );
  }

  const found = cka.comparison;
  const chance = isNumber(found.chance) ? `chance ${fixed(found.chance, 3)}` : 'no chance level';
  const p = isNumber(found.p_permutation) ? `, p ${fixed(found.p_permutation, 3)} over ${count(found.permutations)} shuffles` : '';

  return el(
    'div',
    { class: 'prop', tabindex: 0 },
    el('span', { class: 'prop-name', text: 'Linear CKA' }),
    el('span', { class: 'prop-status', text: 'similarity' }),
    el('div', { class: 'prop-number' }, el('span', { class: 'prop-value', text: isNumber(found.value) ? fixed(found.value, 3) : 'not readable' }), el('span', { class: 'muted small', text: `${chance}${p}; on ${count(found.rows)} of ${count(found.shared)} shared ${found.role ?? 'all'} rows` })),
    el('p', { class: 'prop-detail', text: found.basis }),
  );
}

/** The numbers beside the pictures: CKA with its chance level and basis, and the alignment's fit. */
function numbers(header) {
  const { cka, procrustes } = header;

  return el(
    'div',
    { class: 'props' },
    ckaCard(cka),
    el(
      'div',
      { class: 'prop', tabindex: 0 },
      el('span', { class: 'prop-name', text: 'Alignment' }),
      el('span', { class: 'prop-status', text: header.method.toUpperCase() }),
      el('div', { class: 'prop-number' }, el('span', { class: 'prop-value', text: fixed(procrustes.residual, 3) }), el('span', { class: 'muted small', text: 'root mean square displacement, in spreads of run a' })),
      el('p', { class: 'prop-detail', text: `Run b ${procrustes.reflected ? 'mirrored, ' : ''}scaled by ${fixed(procrustes.scale, 3)} and turned onto run a over ${count(header.shared)} shared units, matched by ${header.matched_by}.` }),
    ),
  );
}

/**
 * The Spaces section for two runs (`rows`, as Compare reads them): `{ element, destroy }`. With no picture of either
 * run yet, it says which command makes one.
 */
export async function spaces(rows, context) {
  adoptGlStyles();
  adoptSpaceStyles();

  const [a, b] = rows;
  let frame;

  try {
    frame = await getFrame(`space/compare?a=${encodeURIComponent(a.key)}&b=${encodeURIComponent(b.key)}&role=${ROLE}&method=${METHOD}`);
  } catch (error) {
    const element = el(
      'div',
      { class: 'stack tight' },
      el('p', { class: 'muted', text: String(error?.message ?? error) }),
      el('p', { class: 'muted small', text: 'Each run needs its picture from `the lens` first:' }),
      el('code', { class: 'mono small', text: rows.map((row) => `the lens ${row.key} --role ${ROLE} --method ${METHOD}`).join('\n') }),
    );

    return { element, destroy: () => {} };
  }

  const { columns, header } = frame;
  const colour = displacementColours(columns.displacement);
  const table = el('details', null, iconSummary('table', 'The matched units as a table'), matchedTable(columns));
  const readout = el('p', { class: 'muted small', role: 'status', text: 'Hover or click a point: the same unit is marked in both pictures.' });
  const scenes = [];

  const legendBar = colorbar('viridis', 0, colour.high, { format: (v) => fixed(v, 2), label: 'displacement, in spreads of run a' });
  const caption = el('p', { class: 'muted small', text: header.caption });

  if (!hasWebGl2()) {
    table.open = true;

    return { element: el('div', { class: 'stack' }, numbers(header), el('p', { class: 'muted', text: 'This browser cannot draw WebGL2: the units are in the table.' }), table, caption), destroy: () => {} };
  }

  // Marks unit `i` (an index into the matched columns) in both pictures, or clears the mark.
  const mark = (i) => {
    const flags = new Uint8Array(columns.unit.length);

    if (i >= 0) {
      flags[i] = PICKED;
      readout.textContent = `Unit ${columns.unit[i]}: row ${columns.a_row[i]} in a, row ${columns.b_row[i]} in b, moved ${fixed(columns.displacement[i], 3)} spreads.`;
    }

    scenes.forEach((scene) => scene.setFlags(flags));
  };

  const stageOf = (row, positions, which) => {
    const stage = el('div', { class: 'gl-stage' });
    const tip = tooltip(stage);
    const scene = mountPoints(stage, {
      positions,
      codes: colour.codes,
      colours: colour.colours,
      label: `Run ${which}, ${row.name}: its ${ROLE} rows in three dimensions, coloured by displacement`,
      onHover: (i, x, y) => {
        if (i < 0) {
          tip.hide();
          return;
        }

        tip.show(x, y, el('b', { text: `unit ${columns.unit[i]}` }), el('span', { class: 'muted small', text: `moved ${fixed(columns.displacement[i], 3)} spreads` }));
      },
      onPick: (i) => {
        mark(i);
        scenes.filter((other) => other !== scene).forEach((other) => i >= 0 && other.focus(i));
      },
    });
    stage.append(el('p', { class: 'gl-caption', text: `${which} · ${row.name}${which === 'b' ? ' · aligned onto a' : ''}` }));
    scenes.push(scene);

    return stage;
  };

  const pair = el('div', { class: 'space-pair' }, stageOf(a, columns.a_position, 'a'), stageOf(b, columns.b_position, 'b'));
  const element = el('div', { class: 'stack' }, pair, el('div', { class: 'row' }, legendBar, readout), numbers(header), table, caption);

  return { element, destroy: () => scenes.forEach((scene) => scene.destroy()) };
}
