// The Run page's Probes tab: what a linear read-out finds in the run's test embeddings, each probe a value with its
// interval beside its chance level and its brain-free floor, read from the same lens report as the Properties tab.

import { el } from '../../parts/dom.js';
import { probesPanel, roleWords, section, semanticPanel } from '../space/report.js';
import { lensTab } from './properties.js';

/** The kinds of journal line the Probes tab reads: none, since the lens report is made outside the run. */
export const PROBES_READS = new Set();

/** The Probes tab: the probes chart and table, and the semantic structure read beside them. */
export function probes(data, context, { redraw }) {
  return lensTab(data, context, redraw, (report) =>
    el('div', { class: 'stack' }, section('Probes', probesPanel(report), roleWords(report.role ?? 'test')), section('Semantic structure', semanticPanel(report), 'a read-out, not a property')),
  );
}
