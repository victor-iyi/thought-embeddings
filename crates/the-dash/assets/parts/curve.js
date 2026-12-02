// The curve panel, drawn with the vendored uPlot. Raw values are drawn faint with a smoothed line on top (a
// time-weighted moving average with its start corrected); scores are never smoothed, each is a dot with its interval.
// Work a later attempt did again is never on a series' line: it is a ghost behind it, one dashed stretch per attempt
// that wrote it, shown until the legend's "done again later" switch hides it, and named with its source on hover.
// A panel with scores carries the chance line and every floor line, dashed and labelled right of the plot (or at its
// right edge, when the panel is too narrow to spare the room), so a curve that never clears its floor is plain to see.
// Held-out numbers never appear on a curve: a score of any role but `validation` is refused. Every series has its own
// dash and marker as well as its colour, the legend takes focus, the arrow keys step the cursor, and a switch shows the
// plotted data as a table.

import { colour, el, faded, fixed, isNumber, onTheme } from './dom.js';
import { LOST_WORDS, admitted, ghostExtent, ghostWords, nearestGhost, nullable, references, spanWith, stretches, tableOf, tick } from './plotted.js';
import { SERIES_STYLE, drawGhosts, ghostSwatch, markerPath, smooth, swatch } from './series.js';
import { dataTable, tableSwitch } from './table.js';

/** The largest share of a plot's width the reference labels' gutter may take; past it they go inside the plot. */
const MAX_GUTTER = 0.5;

/** The plot's right padding when no labels sit beside it: room for half of the last tick's number. */
const RIGHT_PADDING = 14;

/** A canvas context kept only to measure label widths, so the gutter fits the widest label. */
const measure = document.createElement('canvas').getContext('2d');

/** The theme's colours a panel draws with, read once per theme. */
function palette(series) {
  return {
    text: colour('--text-muted'),
    rule: colour('--rule'),
    surface: colour('--surface'),
    model: colour('--role-model'),
    series: series.map((entry) => ({ line: colour(entry.style.token), ghost: faded(entry.style.token, 0.28), lost: faded(entry.style.token, 0.55) })),
    refs: { '--role-chance': colour('--role-chance'), '--role-floor': colour('--role-floor') },
  };
}

/**
 * A curve panel. `spec`: `name` (accessible name), `title`, `x` (`{ label, unit }`), `unit` (the y unit), `series`
 * (`[{ label, column, style? }]`, each `column` from `columns.js`, carrying its points' sources), `scores`
 * (`[{ x, role: 'validation', metric, source, scorecard }]`), `smoothing` (0 to 0.99), `height`, `sync` (a cursor
 * sync key shared by a page's panels), `digits`, `strict`, `ghost` (false to start with the work done again later
 * hidden). Returns `{ element, update(spec), destroy() }`.
 */
export function curvePanel(spec) {
  const uPlot = globalThis.uPlot;
  const name = spec.name ?? spec.title ?? 'curve';
  const digits = spec.digits ?? 3;
  let smoothing = spec.smoothing ?? 0.6;
  let state = prepare(spec);
  let plot = null;
  let colours = null;
  let range = null;
  let ghostShown = spec.ghost !== false;

  const live = el('p', { class: 'visually-hidden', 'aria-live': 'polite' });
  const values = state.series.map(() => el('span', { class: 'cv-value', text: '' }));
  const legend = el(
    'div',
    { class: 'cv-legend', role: 'group', 'aria-label': `${name}: series` },
    state.series.map((entry, index) =>
      el(
        'button',
        {
          type: 'button',
          'aria-pressed': 'true',
          'aria-label': `${entry.label}: shown; press to hide`,
          onclick: (event) => toggle(index, event.currentTarget),
        },
        swatch(entry.style),
        entry.label,
        values[index],
      ),
    ),
    state.scores.length ? el('span', { class: 'row' }, swatch({ token: '--role-model', dash: [], marker: 'circle' }), 'validation score with its interval') : null,
  );
  // One switch for the work done again later, there only while the panel has some.
  const ghostButton = el(
    'button',
    { type: 'button', class: 'cv-ghost', 'aria-pressed': String(ghostShown), onclick: () => showGhost(!ghostShown) },
    ghostSwatch(),
    LOST_WORDS,
  );
  legend.append(ghostButton);
  labelGhost();
  const tip = el('div', { class: 'cv-tip', role: 'tooltip', hidden: true });
  // The slot holds the plot's height before the plot exists, so drawing it inside the resize observer changes no
  // observed size (no observer loop) and the page does not move when the chart arrives.
  const target = el('div', {
    class: 'cv-plot',
    tabindex: 0,
    role: 'img',
    'aria-label': `${name}; arrow keys step through the points`,
    style: { 'min-height': `${spec.height ?? 220}px` },
  });
  target.append(tip);
  const refs = el('p', { class: 'cv-refs' });
  const chart = el('div', null, target, legend, refs);
  const table = () => dataTable(tableOf(state, digits, name));
  const switcher = tableSwitch(chart, table, name);
  const slider = el('input', {
    type: 'range',
    min: 0,
    max: 0.99,
    step: 0.01,
    value: smoothing,
    'aria-label': `${name}: smoothing weight`,
    oninput: (event) => {
      smoothing = Number(event.target.value);
      weightText.textContent = smoothing.toFixed(2);
      redraw();
    },
  });
  const weightText = el('span', { text: smoothing.toFixed(2) });
  const element = el(
    'section',
    { class: 'curve panel', 'aria-label': name },
    el(
      'header',
      null,
      el('h3', { text: spec.title ?? name }),
      el('div', { class: 'cv-controls' }, el('label', null, 'smoothing ', slider), weightText, switcher.button),
    ),
    switcher.view,
  );

  /** Shows or hides the work done again later, which counts for the extents only while shown. */
  function showGhost(shown) {
    ghostShown = shown;
    tip.hidden = true;
    range = null;
    labelGhost();
    redraw();
  }

  /** The ghost switch's state and words, and whether the panel has any ghost at all. */
  function labelGhost() {
    ghostButton.hidden = !state.ghosts.some((list) => list.length > 0);
    ghostButton.setAttribute('aria-pressed', String(ghostShown));
    ghostButton.setAttribute('aria-label', `${LOST_WORDS}: ${ghostShown ? 'shown; press to hide' : 'hidden; press to show'}`);
  }

  /** Each series' stretches as drawn now: `null` for a series hidden, and all `null` while the ghost is hidden. */
  function visibleGhosts(u) {
    return state.ghosts.map((list, index) => (ghostShown && u.series[1 + index * 2]?.show ? list : null));
  }

  /** The x range: the data, and the ghost while it is shown. */
  function xRange(_, low, high) {
    return spanWith(low, high, ghostShown ? ghostExtent(state.ghosts).x : null);
  }

  /** Names the ghost point under the pointer, with its source, in a tooltip; hides it elsewhere. */
  function ghostTip(u) {
    const { left, top } = u.cursor;
    const found = left >= 0 && top >= 0 ? nearestGhost(visibleGhosts(u), (x, y) => [u.valToPos(x, 'x'), u.valToPos(y, 'y')], left, top) : null;

    if (!found) {
      tip.hidden = true;
      return;
    }

    tip.textContent = ghostWords(state.series[found.index].label, found, { digits, unit: spec.unit, x: spec.x?.label ?? 'x' });
    tip.hidden = false;
    const over = u.over.getBoundingClientRect();
    const frame = target.getBoundingClientRect();
    const px = over.left - frame.left + u.valToPos(found.point.x, 'x');
    const py = over.top - frame.top + u.valToPos(found.point.y, 'y');
    tip.style.left = `${Math.max(0, Math.min(px + 12, frame.width - tip.offsetWidth))}px`;
    tip.style.top = `${Math.max(0, py - tip.offsetHeight - 10)}px`;
  }

  /** Shows or hides series `index` (its raw ghost and its smoothed line). */
  function toggle(index, button) {
    const shown = button.getAttribute('aria-pressed') !== 'true';
    button.setAttribute('aria-pressed', String(shown));
    button.setAttribute('aria-label', `${state.series[index].label}: ${shown ? 'shown; press to hide' : 'hidden; press to show'}`);
    plot?.setSeries(1 + index * 2, { show: shown });
    plot?.setSeries(2 + index * 2, { show: shown });
  }

  /** The data uPlot draws: x, then each series' raw and smoothed values, then the scores. */
  function data() {
    const tables = [];
    const modes = [];
    target.dataset.points = state.series.reduce((sum, entry) => sum + entry.column.length, 0);

    for (const entry of state.series) {
      const { x, y, length } = entry.column;
      const xs = Array.from(x.subarray(0, length));
      const smoothed = smooth(x.subarray(0, length), y.subarray(0, length), smoothing);
      tables.push([xs, nullable(y, length), nullable(smoothed, length)]);
      modes.push([0, 1, 1]);
    }

    if (state.scores.length) {
      tables.push([state.scores.map((score) => score.x), state.scores.map((score) => (isNumber(score.metric.value) ? score.metric.value : null))]);
      modes.push([0, 1]);
    }

    if (tables.length === 0) {
      return [[]];
    }

    return tables.length === 1 ? tables[0] : uPlot.join(tables, modes);
  }

  /** The y range: the data and the references, grown with a margin and never shrunk while the panel lives. */
  function yRange(_, low, high) {
    let least = low;
    let most = high;

    const extra = [
      ...state.refs.map((reference) => reference.value),
      ...state.scores.flatMap((score) => [score.metric.ci?.low, score.metric.ci?.high]),
      ...(ghostShown ? (ghostExtent(state.ghosts).y ?? []) : []),
    ];

    for (const value of extra.filter(isNumber)) {
      least = Math.min(least ?? value, value);
      most = Math.max(most ?? value, value);
    }

    if (!isNumber(least) || !isNumber(most)) {
      return range ?? [0, 1];
    }

    if (range === null || least < range[0] || most > range[1]) {
      const margin = Math.max((most - least) * 0.08, Math.abs(most) * 1e-3, 1e-9);
      range = [Math.min(range?.[0] ?? Infinity, least - margin), Math.max(range?.[1] ?? -Infinity, most + margin)];
    }

    return range;
  }

  /** Draws each series' markers, each score's interval, and the reference lines with their labels. */
  function decorate(u) {
    const ctx = u.ctx;
    const ratio = uPlot.pxRatio ?? devicePixelRatio;
    const { left, top, width, height } = u.bbox;
    const font = getComputedStyle(element).fontFamily;
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, width, height);
    ctx.clip();

    // Markers along each smoothed line, far enough apart that the line stays readable.
    state.series.forEach((entry, index) => {
      const seriesIndex = 2 + index * 2;

      if (!u.series[seriesIndex].show) {
        return;
      }

      const ys = u.data[seriesIndex];
      let lastPx = -Infinity;
      ctx.fillStyle = colours.series[index].line;
      ctx.strokeStyle = colours.surface;
      ctx.lineWidth = ratio;

      for (let at = 0; at < ys.length; at += 1) {
        if (ys[at] === null || ys[at] === undefined) {
          continue;
        }

        const px = u.valToPos(u.data[0][at], 'x', true);

        if (px - lastPx < 72 * ratio) {
          continue;
        }

        lastPx = px;
        const marker = new Path2D(markerPath(entry.style.marker, px, u.valToPos(ys[at], 'y', true), 3.6 * ratio));
        ctx.fill(marker);
        ctx.stroke(marker);
      }
    });

    // Each score's interval as a whisker; uPlot draws the dot.
    ctx.strokeStyle = colours.model;
    ctx.lineWidth = 2 * ratio;

    for (const score of state.scores) {
      const { low, high } = score.metric.ci ?? {};

      if (isNumber(low) && isNumber(high)) {
        const px = u.valToPos(score.x, 'x', true);
        const y1 = u.valToPos(low, 'y', true);
        const y2 = u.valToPos(high, 'y', true);
        ctx.beginPath();
        ctx.moveTo(px, y1);
        ctx.lineTo(px, y2);
        ctx.moveTo(px - 4 * ratio, y1);
        ctx.lineTo(px + 4 * ratio, y1);
        ctx.moveTo(px - 4 * ratio, y2);
        ctx.lineTo(px + 4 * ratio, y2);
        ctx.stroke();
      }
    }

    ctx.restore();

    // Reference lines, dashed, labelled at the right edge; labels are pushed apart so none hides another.
    const placed = state.refs
      .map((reference) => ({ ...reference, y: u.valToPos(reference.value, 'y', true) }))
      .sort((a, b) => a.y - b.y);
    const gap = 13 * ratio;

    for (let index = 1; index < placed.length; index += 1) {
      placed[index].labelY = Math.max(placed[index].y, (placed[index - 1].labelY ?? placed[index - 1].y) + gap);
    }

    // With room beside the plot the labels sit in the gutter right of it, clear of the points; else at its right edge.
    const outside = gutter(u.width) > 0;

    ctx.save();
    ctx.font = `600 ${10.5 * ratio}px ${font}`;
    ctx.textAlign = outside ? 'left' : 'right';
    ctx.textBaseline = 'bottom';

    for (const reference of placed) {
      const stroke = colours.refs[reference.token];
      ctx.strokeStyle = stroke;
      ctx.lineWidth = 1.25 * ratio;
      ctx.setLineDash(reference.dash.map((length) => length * ratio));
      ctx.beginPath();
      ctx.moveTo(left, reference.y);
      ctx.lineTo(left + width, reference.y);
      ctx.stroke();
      ctx.setLineDash([]);
      const labelY = (reference.labelY ?? reference.y) - 2 * ratio;
      ctx.fillStyle = stroke;

      if (outside) {
        ctx.fillText(reference.label, left + width + 6 * ratio, labelY + 6 * ratio);
        continue;
      }

      const textWidth = ctx.measureText(reference.label).width;
      ctx.fillStyle = colours.surface;
      ctx.fillRect(left + width - textWidth - 6 * ratio, labelY - 11 * ratio, textWidth + 4 * ratio, 11 * ratio);
      ctx.fillStyle = stroke;
      ctx.fillText(reference.label, left + width - 4 * ratio, labelY);
    }

    ctx.restore();
  }

  /** Writes the values under the cursor into the legend and the live region. */
  function cursorMoved(u) {
    const at = u.cursor.idx;

    if (at === null || at === undefined) {
      values.forEach((node) => (node.textContent = ''));
      return;
    }

    const words = [`${spec.x?.label ?? 'x'} ${u.data[0][at]}`];
    state.series.forEach((entry, index) => {
      const raw = u.data[1 + index * 2][at];
      const smoothed = u.data[2 + index * 2][at];
      values[index].textContent = isNumber(raw) ? fixed(raw, digits) : '';

      if (isNumber(raw)) {
        words.push(`${entry.label} ${fixed(raw, digits)}, smoothed ${fixed(smoothed, digits)}`);
      }
    });
    visibleGhosts(u).forEach((list, index) => {
      for (const point of (list ?? []).flatMap((stretch) => stretch.points).filter((each) => each.x === u.data[0][at] && isNumber(each.y))) {
        words.push(`${state.series[index].label} ${fixed(point.y, digits)}, ${LOST_WORDS}`);
      }
    });
    live.textContent = words.join('; ');
  }

  /**
   * The width kept right of the plot for the reference labels: the widest label and a margin, or 0 when the panel is
   * too narrow to spare it (the labels then sit inside the plot's right edge).
   */
  function gutter(plotWidth) {
    if (!state.refs.length) {
      return 0;
    }

    measure.font = `600 10.5px ${getComputedStyle(element).fontFamily}`;
    const widest = Math.max(...state.refs.map((reference) => measure.measureText(reference.label).width));
    const room = Math.ceil(widest) + 12;

    return room <= plotWidth * MAX_GUTTER ? room : 0;
  }

  /** Builds the uPlot instance once the panel has a width. */
  function build(width) {
    colours = palette(state.series);
    const series = [{ label: spec.x?.label ?? 'x' }];

    state.series.forEach((entry, index) => {
      series.push({ label: `${entry.label} (raw)`, stroke: () => colours.series[index].ghost, width: 1, points: { show: false } });
      series.push({
        label: entry.label,
        stroke: () => colours.series[index].line,
        width: 2,
        dash: entry.style.dash,
        points: { show: false },
      });
    });

    if (state.scores.length) {
      series.push({
        label: 'validation score',
        stroke: () => colours.model,
        paths: () => null,
        points: { show: true, size: 9, width: 1.5, fill: () => colours.model, stroke: () => colours.surface },
      });
    }

    const axis = (label) => ({
      label,
      values: (_, splits) => splits.map(tick),
      stroke: () => colours.text,
      grid: { stroke: () => colours.rule, width: 1 },
      ticks: { stroke: () => colours.rule, width: 1 },
      font: `11px ${getComputedStyle(element).fontFamily}`,
      labelFont: `600 11px ${getComputedStyle(element).fontFamily}`,
    });

    plot = new uPlot(
      {
        width,
        height: spec.height ?? 220,
        legend: { show: false },
        cursor: { sync: spec.sync ? { key: spec.sync } : undefined, focus: { prox: 24 } },
        focus: { alpha: 0.5 },
        scales: { x: { time: false, range: xRange }, y: { range: yRange } },
        // uPlot's own right padding is lost once the side is a function, so the fallback keeps the last tick whole.
        padding: [null, (u) => gutter(u.width) || RIGHT_PADDING, null, null],
        axes: [axis(spec.x?.unit ? `${spec.x.label} (${spec.x.unit})` : spec.x?.label), axis(spec.unit ?? '')],
        series,
        hooks: {
          // The plot says how many stretches it draws, and how many points its lines hold, for a reader of the page.
          drawAxes: [(u) => (target.dataset.ghosts = drawGhosts(u, visibleGhosts(u), colours.series.map((entry) => entry.lost), uPlot.pxRatio ?? devicePixelRatio))],
          draw: [decorate],
          setCursor: [cursorMoved, ghostTip],
        },
      },
      data(),
      target,
    );

    refs.textContent = state.refs.length
      ? `References from the newest score: ${state.refs.map((reference) => reference.label).join(' · ')}`
      : state.scores.length
        ? 'The newest score names no chance level and no floor.'
        : '';
  }

  /** Rebuilds the data after new points or a new smoothing weight; points append in place. */
  function redraw() {
    labelGhost();
    plot?.setData(data());
    switcher.refresh();
  }

  const resize = new ResizeObserver(([entry]) => {
    const width = Math.floor(entry.contentRect.width);

    if (width <= 0) {
      return;
    }

    if (plot) {
      plot.setSize({ width, height: spec.height ?? 220 });
    } else {
      build(width);
    }
  });
  resize.observe(target);

  const offTheme = onTheme(() => {
    if (plot) {
      colours = palette(state.series);
      plot.redraw(false);
    }
  });

  target.addEventListener('keydown', (event) => {
    if (!plot || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) {
      return;
    }

    event.preventDefault();
    const last = plot.data[0].length - 1;
    const current = plot.cursor.idx ?? (event.key === 'ArrowLeft' ? last + 1 : -1);
    const next = { ArrowLeft: current - 1, ArrowRight: current + 1, Home: 0, End: last }[event.key];
    const at = Math.min(last, Math.max(0, next));
    const ys = plot.data.slice(1).map((column) => column[at]).find(isNumber);
    plot.setCursor({ left: plot.valToPos(plot.data[0][at], 'x'), top: isNumber(ys) ? plot.valToPos(ys, 'y') : 0 });
  });

  return {
    element: el('div', null, element, live),
    update(next) {
      const before = state.series.length;
      state = prepare({ ...spec, ...next });

      if (state.series.length !== before) {
        plot?.destroy();
        plot = null;
        target.replaceChildren(tip);
        build(Math.max(1, Math.floor(target.clientWidth)));
      } else {
        redraw();
      }
    },
    destroy() {
      resize.disconnect();
      offTheme();
      plot?.destroy();
    },
  };

  /** The spec's series with their styles and the scores the panel may draw, checked. */
  function prepare(input) {
    const series = [];

    (input.series ?? []).forEach((entry, index) => {
      if (!entry?.column || !(entry.column.sources || entry.source)) {
        refuse(`curve: the series ${entry?.label ?? index} came without its source`, input.strict);
        return;
      }

      series.push({ ...entry, style: entry.style ?? SERIES_STYLE[index % SERIES_STYLE.length] });
    });

    const scores = admitted(input.scores, input.strict);

    return { series, scores, refs: references(scores), ghosts: series.map((entry) => stretches(entry.column)) };
  }
}
