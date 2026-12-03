// The Run page's Properties tab: the five properties a thought embedding must meet, as the run's lens report states
// them for its test rows, each a focusable card with its number, its basis and its verdict; and the shared reading of
// that report, which the Probes tab uses too. With no report yet, the way to make one.

import { startJob } from '../../api.js';
import { el } from '../../parts/dom.js';
import { controlOn, refusal } from '../../parts/launch.js';
import { falsifiabilityPanel, noReport, propertyCards, readLensReport, roleWords, section } from '../space/report.js';
import { adoptSpaceStyles } from '../space/style.js';

/** The kinds of journal line the Properties tab reads: none, since the lens report is made outside the run. */
export const PROPERTIES_READS = new Set();

/** The role the Run page's lens tabs read: the held-out test rows. */
const ROLE = 'test';

/**
 * Draws a lens tab of the run in `data`: `draw(read)` builds its body from a read report; with none yet, the panel
 * that says how to make one, with its button when control is on.
 */
export async function lensTab(data, context, redraw, draw) {
  adoptSpaceStyles();

  const key = data.row.key;
  const read = await readLensReport(context.api, key, ROLE);

  if (read) {
    return { element: el('div', { class: 'stack' }, draw(read.report), el('p', { class: 'muted small' }, 'Read from ', el('a', { href: `#/space/${encodeURIComponent(key)}`, text: 'the run’s space' }), `: ${roleWords(read.report.role ?? ROLE)}.`)), panels: [] };
  }

  const status = el('div', { role: 'status' });
  const start = async () => {
    try {
      await startJob({ kind: 'lens_run', run: key, role: ROLE });
      status.replaceChildren(el('p', { class: 'muted', text: 'The lens is running; its log is on the Operate page.' }), el('button', { type: 'button', class: 'button small', text: 'Look again', onclick: () => redraw({}) }));
    } catch (error) {
      status.replaceChildren(el('p', { class: 'refusal', text: refusal(error) }));
    }
  };

  return { element: el('div', { class: 'stack' }, noReport(key, ROLE, controlOn(context) ? start : null), status), panels: [] };
}

/** The Properties tab: the five property cards and what was run to break them. */
export function properties(data, context, { redraw }) {
  return lensTab(data, context, redraw, (report) =>
    el('div', { class: 'stack' }, section('Properties', propertyCards(report), roleWords(report.role ?? ROLE)), section('Tried to break it', falsifiabilityPanel(report))),
  );
}
