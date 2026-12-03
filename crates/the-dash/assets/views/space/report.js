// What a run's `lens.report` says, drawn: the five property cards (each with its status, number, interval, chance,
// basis and note), the probes as a chart (value with its interval, against chance and the brain-free floor) with a
// table beside it, the semantic-structure read-out, and the checklist of what was and was not run. The Space page's
// side panel and the Run page's Properties and Probes tabs draw from here.

import { el, fixed, icon, isNumber, svg } from '../../parts/dom.js';
import { dataTable, tableSwitch } from '../../parts/table.js';
import { adoptSpaceStyles } from './style.js';

/** Each status's words and glyph. */
const STATUS = {
  pass: { word: 'pass', glyph: 'check' },
  fail: { word: 'fail', glyph: 'cross' },
  untestable: { word: 'untestable', glyph: 'slashed' },
  needs: { word: 'needs another run', glyph: 'hourglass' },
};

/** The words of each probe target. */
const TARGETS = {
  length: 'sentence length (words)',
  subject: 'subject',
  task: 'task',
  characters: 'word length (characters)',
  frequency_band: 'word frequency band',
  fixation: 'first-fixation duration',
  position: 'position in sentence',
};

/** The words of each grouping a probe's folds keep together. */
const GROUPED = { stimulus: 'by stimulus', word_type: 'by word type' };

/** `ci` (`{ low, high, level }`) as `[low, high]` words, or empty. */
function interval(ci, digits = 3) {
  return ci && isNumber(ci.low) && isNumber(ci.high) ? `[${fixed(ci.low, digits)}, ${fixed(ci.high, digits)}]${isNumber(ci.level) ? ` ${Math.round(ci.level * 100)}%` : ''}` : '';
}

/**
 * The run's lens report of `role`, or `null` when `the lens` has not made it (the API answers 404); `{ report, key,
 * role, source }` otherwise.
 */
export async function readLensReport(api, run, role = 'test') {
  try {
    return await api.get(`space/${encodeURIComponent(run)}/report?role=${encodeURIComponent(role)}`);
  } catch (error) {
    if (error?.status === 404) {
      return null;
    }

    throw error;
  }
}

/** The words of the role a report read, said on every number: test rows are held out; any other role is fit data. */
export function roleWords(role) {
  if (!role || role === 'all') {
    return 'every row (fit data included)';
  }

  return role === 'test' ? 'test rows (held out)' : `${role} rows (fit data, not held out)`;
}

/** One property's card: focusable, its status in words and glyph, never colour alone. */
export function propertyCard(property, role) {
  const status = STATUS[property.status] ?? { word: String(property.status), glyph: 'question' };
  const hasNumber = isNumber(property.value);

  return el(
    'article',
    { class: 'prop', tabindex: 0, dataset: { status: property.status }, 'aria-label': `${property.name}: ${status.word}` },
    el('span', { class: 'prop-name', text: property.name }),
    el('span', { class: 'prop-status' }, icon(status.glyph), status.word),
    hasNumber
      ? el(
          'div',
          { class: 'prop-number' },
          el('span', { class: 'prop-value', text: fixed(property.value, 3) }),
          property.ci ? el('span', { class: 'mono small', text: interval(property.ci) }) : null,
          isNumber(property.chance) ? el('span', { class: 'muted small', text: `chance ${fixed(property.chance, 3)}` }) : null,
        )
      : null,
    el('div', { class: 'prop-detail' }, el('span', { text: property.measure }), property.measure ? ' · ' : '', el('span', { text: property.basis || roleWords(role) })),
    property.note ? el('div', { class: 'prop-note', text: property.note }) : null,
  );
}

/** The five property cards of `report`. */
export function propertyCards(report) {
  adoptSpaceStyles();

  return el('div', { class: 'props', role: 'list', 'aria-label': 'Properties' }, (report.properties ?? []).map((property) => el('div', { role: 'listitem' }, propertyCard(property, report.role))));
}

/** The probes as a chart: one row per probe, value with its interval against chance and the floor, on 0 to 1. */
export function probesChart(probes) {
  const rows = probes.filter((probe) => probe);
  const [width, rowHeight, left, right, top] = [560, 44, 230, 18, 22];
  const height = top + rows.length * rowHeight + 8;
  const span = width - left - right;
  const values = rows.flatMap((probe) => [probe.value, probe.ci?.low, probe.chance, probe.floor_value]).filter(isNumber);
  // R² can be negative; the axis reaches below zero only when a number does, and no further than -1: a worse fit is
  // pinned to the edge, where its words still give the number.
  const low = Math.max(-1, Math.min(0, ...values.map((v) => Math.floor(v * 10) / 10)));
  const x = (v) => left + ((Math.min(1, Math.max(low, v)) - low) / (1 - low)) * span;
  const chart = svg('svg', { class: 'probes-chart', viewBox: `0 0 ${width} ${height}`, role: 'group', 'aria-label': 'Probes: value with its interval, chance and floor' });

  const step = low < 0 ? 0.5 : 0.25;

  for (let t = Math.ceil(low / step - 1e-9) * step; t <= 1.0001; t += step) {
    chart.append(svg('line', { class: Math.abs(t) < 1e-9 ? 'axis' : 'grid', x1: x(t), x2: x(t), y1: top - 6, y2: height - 6 }), svg('text', { class: 'tick', x: x(t), y: top - 10, 'text-anchor': 'middle', text: fixed(t, 2) }));
  }

  rows.forEach((probe, i) => {
    const y = top + i * rowHeight + rowHeight / 2;
    const name = TARGETS[probe.target] ?? String(probe.target).replaceAll('_', ' ');
    const metric = probe.metric === 'r2' ? 'R²' : 'balanced acc.';
    const words = [
      `${name}, ${metric}`,
      isNumber(probe.value) ? `value ${fixed(probe.value, 3)} ${interval(probe.ci)}` : 'no value',
      isNumber(probe.chance) ? `chance ${fixed(probe.chance, 3)}` : '',
      isNumber(probe.floor_value) ? `floor ${fixed(probe.floor_value, 3)}` : 'no floor',
      isNumber(probe.p_permutation) ? `permutation p ${fixed(probe.p_permutation, 3)}` : '',
    ].filter(Boolean).join('; ');
    const row = svg('g', { class: 'row', tabindex: 0, role: 'img', 'aria-label': words }, svg('title', { text: words }));

    row.append(
      svg('rect', { class: 'hit', x: 0, y: y - rowHeight / 2 + 2, width, height: rowHeight - 4, rx: 6 }),
      svg('text', { class: 'label', x: 0, y: y - 2, text: name }),
      svg('text', { class: 'sub', x: 0, y: y + 12, text: `${metric} · ${GROUPED[probe.grouped_by] ?? probe.grouped_by ?? ''} · ${probe.rows ?? 0} rows` }),
    );

    if (isNumber(probe.value)) {
      row.append(svg('rect', { class: 'bar', x: x(Math.max(low, 0)), y: y - 7, width: Math.max(0, x(probe.value) - x(Math.max(low, 0))), height: 14, rx: 4 }));
    }

    if (isNumber(probe.chance)) {
      row.append(svg('line', { class: 'chance', x1: x(probe.chance), x2: x(probe.chance), y1: y - 13, y2: y + 13 }));
    }

    if (probe.ci && isNumber(probe.ci.low) && isNumber(probe.ci.high)) {
      row.append(
        svg('line', { class: 'whisker', x1: x(probe.ci.low), x2: x(probe.ci.high), y1: y, y2: y }),
        svg('line', { class: 'whisker', x1: x(probe.ci.low), x2: x(probe.ci.low), y1: y - 4, y2: y + 4 }),
        svg('line', { class: 'whisker', x1: x(probe.ci.high), x2: x(probe.ci.high), y1: y - 4, y2: y + 4 }),
      );
    }

    if (isNumber(probe.floor_value)) {
      const fx = x(probe.floor_value);
      row.append(svg('path', { class: 'floor', d: `M${fx} ${y - 6}L${fx + 6} ${y}L${fx} ${y + 6}L${fx - 6} ${y}Z` }));
    }

    if (isNumber(probe.value)) {
      row.append(svg('circle', { class: 'value', cx: x(probe.value), cy: y, r: 5.5 }));
    }

    chart.append(row);
  });

  return chart;
}

/** The chart's key: what each mark is, drawn as it is drawn. */
function probesKey() {
  const mark = (child) => svg('svg', { width: 14, height: 14, viewBox: '-7 -7 14 14', 'aria-hidden': 'true', class: 'probes-chart' }, child);

  return el(
    'div',
    { class: 'probes-key' },
    el('span', null, mark(svg('circle', { class: 'value', r: 5 })), 'value, with its interval'),
    el('span', null, mark(svg('line', { class: 'chance', x1: 0, x2: 0, y1: -6, y2: 6 })), 'chance (balanced)'),
    el('span', null, mark(svg('path', { class: 'floor', d: 'M0 -5L5 0L0 5L-5 0Z' })), 'the same probe on brain-free features'),
  );
}

/** The probes of `report`: the chart and a table of the same numbers, switchable, with the key and the role. */
export function probesPanel(report) {
  adoptSpaceStyles();
  const probes = report.probes ?? [];

  if (!probes.length) {
    return el('p', { class: 'muted', text: 'The report holds no probe.' });
  }

  const table = () => dataTable({
    caption: `Probes on ${roleWords(report.role)}`,
    columns: ['target', 'metric', 'value', 'interval', 'chance', 'floor', 'p', 'grouped', 'rows', 'basis'].map((key) => ({ key, label: key, numeric: false })),
    rows: probes.map((probe) => ({
      target: TARGETS[probe.target] ?? probe.target,
      metric: probe.metric,
      value: isNumber(probe.value) ? fixed(probe.value, 3) : '—',
      interval: interval(probe.ci),
      chance: isNumber(probe.chance) ? fixed(probe.chance, 3) : '—',
      floor: isNumber(probe.floor_value) ? fixed(probe.floor_value, 3) : 'none',
      p: isNumber(probe.p_permutation) ? fixed(probe.p_permutation, 3) : '—',
      grouped: GROUPED[probe.grouped_by] ?? probe.grouped_by ?? '',
      rows: String(probe.rows ?? 0),
      basis: probe.note ? `${probe.basis ?? ''} (${probe.note})` : (probe.basis ?? ''),
    })),
  });

  const switcher = tableSwitch(el('div', { class: 'stack tight' }, probesChart(probes), probesKey()), table, 'probes');

  return el(
    'div',
    { class: 'stack tight' },
    el('p', { class: 'muted small', text: `Linear probes on ${roleWords(report.role)}; folds keep a stimulus or a word type on one side. Higher is better; a probe at chance reads nothing.` }),
    el('div', { class: 'row', style: { 'justify-content': 'flex-end' } }, switcher.button),
    switcher.view,
  );
}

/** The semantic-structure read-out: its number against chance, its basis, and the caption that says what it is not. */
export function semanticPanel(report) {
  const rsa = report.semantic;

  if (!rsa) {
    return el('p', { class: 'muted', text: 'Not read: the run names no target space to compare with.' });
  }

  return el(
    'div',
    { class: 'stack tight' },
    el('div', { class: 'prop-number' }, el('span', { class: 'prop-value', text: fixed(rsa.value, 3) }), el('span', { class: 'muted small', text: `Spearman, chance ${fixed(rsa.chance, 3)} · permutation p ${fixed(rsa.p_permutation, 3)}` })),
    el('p', { class: 'small', text: `${rsa.stimuli} stimuli from ${rsa.rows} rows of ${roleWords(rsa.role)}. ${rsa.basis}` }),
    el('p', { class: 'muted small', text: rsa.caption }),
  );
}

/** What was and was not run to try to break the result: a checklist, not a card. */
export function falsifiabilityPanel(report) {
  const list = report.falsifiability ?? { run: [], not_run: [] };
  const line = (done) => (words) => el('li', { class: 'row' }, el('span', { class: done ? 'chip plain' : 'chip plain muted' }, icon(done ? 'check' : 'dot'), done ? 'run' : 'not run'), el('span', { text: words }));

  return el('ul', { class: 'stack close', style: { margin: 0, padding: 0, 'list-style': 'none' } }, (list.run ?? []).map(line(true)), (list.not_run ?? []).map(line(false)));
}

/** A titled section of a report's drawing. */
export function section(title, child, note) {
  return el('section', { class: 'panel', 'aria-label': title }, el('header', null, el('h2', { text: title }), note ? el('span', { class: 'muted small', text: note }) : null), child);
}

/** The panel shown when a run has no lens report of a role, with the command or the button that makes it. */
export function noReport(run, role, start) {
  adoptSpaceStyles();

  return el(
    'div',
    { class: 'space-empty' },
    el('h2', { text: 'No lens report yet' }),
    el('p', { text: `The properties and probes of this run's ${roleWords(role)} are computed once by \`the lens\` and stored; the dashboard only reads them.` }),
    start ? el('button', { type: 'button', class: 'button primary', text: 'Run the lens', onclick: start }) : null,
    el('code', { class: 'mono small', text: `the lens ${run} --role ${role}` }),
  );
}
