// Signals: what the data looks like. Pick a dataset, a recording and a stream; the page draws the stream's channels as
// stacked waveforms over a time range, the events under them, a channel's spectrogram and every channel's band power
// on a head. Wheel to zoom, drag to pan (or the arrow keys, + and -); the page reads the new range a moment after the
// last move. An outline of the whole recording sits above the traces: click a sentence there, in the jump list or in
// the lanes, or a fixation in the lanes, and the view zooms to it with its stretch marked on the traces; the reset
// button (or 0) puts the view back as the page opened it. Everything is read from THE-IR through the API; nothing
// names a dataset.

import { getFrame } from '../parts/binary.js';
import { el, emptyState, icon } from '../parts/dom.js';
import { nextStep } from './common.js';
import { GUTTER, drawWave, withUnit } from '../parts/wave.js';
import { lanes } from './signals/lanes.js';
import { outline } from './signals/outline.js';
import { bandsPanel, choice, spectrogramPanel } from './signals/panels.js';
import { adoptSignalStyles } from './signals/style.js';
import { FILL } from './runs.js';
import { panel } from './run/data.js';

/** How long after the last pan or zoom the page reads the new range, milliseconds. */
const SETTLE_MS = 150;

/** The longest range a read covers, seconds (`MAX_SPAN_S` on the server). */
const MAX_SPAN_S = 600;

/** The shortest range the page zooms to, seconds. */
const MIN_SPAN_S = 0.05;

/** The channels a page of the waveform shows, the choices offered. */
const PAGE_SIZES = [16, 32, 64, 128];

/** Defaults the reset button returns to, beside the range the page opened on. */
const DEFAULTS = { first: 0, row: 18, gain: 1 };

/** The kinds the outline and the jump list hold, read once for the whole stream. */
const OUTLINE_KINDS = 'sentence,trial';

/** The modalities whose recordings are not time series this page draws. */
const NO_VIEWER = { fmri: 'fMRI volumes', fnirs: 'fNIRS optodes' };

/** A path segment, encoded. */
const part = (text) => encodeURIComponent(text);

/** Mounts the Signals page. */
export async function mount(root, context) {
  adoptSignalStyles();

  const state = { datasets: [], dataset: null, recording: null, info: null, stream: 0, t0: 0, span: 10, size: 32, ...DEFAULTS, selected: -1, focus: null, opened: { t0: 0, span: 10 } };
  const pickers = el('div', { class: 'row' });
  const summary = el('div', { class: 'stack tight' });
  const canvas = el('canvas', { tabindex: 0, role: 'img', style: { cursor: 'grab', 'touch-action': 'none' } });
  const scale = el('div', { class: 'sg-chips' });
  const events = el('div');
  const status = el('p', { class: 'muted small', 'aria-live': 'polite' });
  const toolbar = el('div', { class: 'row' });
  const band = el('div', { class: 'sg-focus', hidden: true }, el('span', { class: 'sg-focus-label' }));
  const stage = el('div', { class: 'sg-stage' }, canvas, band);
  const nav = outline({ onPick: (item) => openEvent(item), onSeek: (t) => seek(t) });
  const traces = el('div', { class: 'stack tight', style: { 'overflow-x': 'auto' } }, toolbar, nav.node, stage, events, scale, status);
  const spectro = spectrogramPanel(() => base());
  const bands = bandsPanel(() => base());
  const body = el('div', { class: 'stack', style: FILL });
  let layout = null;
  let frame = null;
  let timer = 0;
  let reading = 0;
  let readAbort = null;

  root.replaceChildren(el('div', { class: 'stack', style: FILL }, pickers, body));

  const base = () => `data/${part(state.dataset.id)}/${part(state.recording)}`;
  const stream = () => state.info?.streams[state.stream];
  const width = () => Math.max(320, traces.clientWidth || root.clientWidth || 900);
  const t1 = () => state.t0 + state.span;

  /** Keeps the range inside the stream and the server's bound. */
  const clamp = () => {
    const duration = stream()?.duration_s ?? 0;
    state.span = Math.min(MAX_SPAN_S, Math.max(MIN_SPAN_S, state.span), Math.max(MIN_SPAN_S, duration));
    state.t0 = Math.max(0, Math.min(state.t0, Math.max(0, duration - state.span)));
  };

  /** Draws what was read last, as it is now laid out. */
  const redraw = () => {
    if (!frame) {
      return;
    }

    layout = drawWave(canvas, frame, { width: width(), row: state.row, gain: state.gain, selected: state.selected - state.first });
    placeBand();
    canvas.setAttribute('aria-label', `Waveforms of ${frame.header.channels.length} channels from ${frame.header.t0.toFixed(2)} s to ${frame.header.t1.toFixed(2)} s`);
    scale.replaceChildren(
      ...layout.scaleBars.map((bar) => el('span', { class: 'sg-chip', title: 'amplitude scale' }, '📏 ', el('b', { text: withUnit(bar.value, bar.symbol) }), ` = ${bar.pixels.toFixed(0)} px`)),
      frame.header.mode === 'exact'
        ? el('span', { class: 'sg-chip', title: 'every sample is drawn' }, '• every sample')
        : el('span', { class: 'sg-chip', title: `each of ${frame.header.columns} columns is drawn from its minimum to its maximum` }, `▥ min–max × ${frame.header.columns}`),
      el('span', { class: 'sg-chip', title: 'a recorded pause' }, el('i', { class: 'sg-key-gap' }), 'pause'),
      el('span', { class: 'sg-chip', title: 'two stretches laid end to end' }, el('i', { class: 'sg-key-join' }), 'join'),
    );
  };

  /** Reads the waveform and the events of the range now, and moves the panels to it. */
  const read = async () => {
    const mine = (reading += 1);
    // A newer read supersedes this one: the older requests are aborted, so the server stops their work.
    readAbort?.abort();
    const abort = (readAbort = new AbortController());
    const info = stream();
    const last = Math.min(info.montage.channels.length, state.first + state.size) - 1;
    const range = `stream=${state.stream}&t0=${state.t0}&t1=${t1()}`;

    status.textContent = `Reading ${state.t0.toFixed(2)} s to ${t1().toFixed(2)} s…`;

    try {
      const [wave, listed] = await Promise.all([
        getFrame(`${base()}/wave?${range}&ch=${state.first}-${last}&px=${Math.min(4096, Math.round(width() - GUTTER))}`, { signal: abort.signal }),
        context.api.get(`${base()}/events?${range}`, { signal: abort.signal }),
      ]);

      if (mine !== reading) {
        return;
      }

      frame = wave;
      redraw();
      events.replaceChildren(lanes(listed, { width: width(), xOf: layout.xOf, focus: state.focus?.event ?? null, onEvent: (event) => openEvent(event) }));
      status.textContent = `${state.t0.toFixed(2)}–${t1().toFixed(2)} s of ${info.duration_s.toFixed(2)} s · ${frame.header.rows} rows`;
      spectro.move({ t0: state.t0, t1: t1(), width: width() });
      bands.show({ stream: state.stream, t0: state.t0, t1: t1(), rate: info.rate_hz });
    } catch (error) {
      if (mine === reading) {
        status.textContent = `This range did not read: ${error?.message ?? error}`;
      }
    }

    history.replaceState(null, '', `#/signals/${part(state.dataset.id)}/${part(state.recording)}?stream=${state.stream}&t0=${state.t0.toFixed(3)}&span=${state.span.toFixed(3)}`);
  };

  /** Marks the event in focus on the traces: its stretch shaded, its text and a close button on top. */
  const placeBand = () => {
    const focus = state.focus;
    const a = focus && layout ? Math.max(layout.xOf(state.t0), layout.xOf(focus.t)) : 0;
    const b = focus && layout ? Math.min(layout.xOf(t1()), layout.xOf(focus.t + focus.duration)) : 0;

    band.hidden = !(b > a);

    if (!band.hidden) {
      band.style.left = `${a}px`;
      band.style.width = `${Math.max(2, b - a)}px`;
      band.dataset.kind = focus.kind;
      band.firstChild.replaceChildren(
        icon('focus'),
        el('span', { text: `${focus.text ?? focus.kind.replace('_', ' ')} · ${(focus.duration * 1000).toFixed(0)} ms` }),
        el('button', { type: 'button', class: 'sg-focus-close', title: 'Clear the focus (Esc)', 'aria-label': 'Clear the focus', onclick: () => unfocus() }, icon('cross')),
      );
    }

    nav.move(state.t0, t1(), focus?.event);
  };

  /** Opens `event`: zooms to it with room around it and marks it. A short event gets a wider view, so its neighbours show. */
  const openEvent = (event) => {
    const long = event.kind === 'sentence' || event.kind === 'trial';
    const span = long ? event.duration * 1.12 + 0.2 : Math.max(1.2, event.duration * 6);

    state.focus = event;
    state.span = Math.min(MAX_SPAN_S, Math.max(MIN_SPAN_S, span));
    state.t0 = event.t + event.duration / 2 - state.span / 2;
    settle();
    placeBand();
  };

  /** Drops the focus mark and keeps the view where it is. */
  const unfocus = () => {
    state.focus = null;
    placeBand();
    events.querySelectorAll('.is-focus').forEach((node) => node.classList.remove('is-focus'));
  };

  /** Centres the view on time `t`. */
  const seek = (t) => {
    state.t0 = t - state.span / 2;
    settle();
  };

  /** Puts the view back as the page opened it: its range, the first channels, row height and gain, no focus. */
  const reset = () => {
    Object.assign(state, DEFAULTS, { t0: state.opened.t0, span: state.opened.span, selected: -1, focus: null });
    spectro.reset();
    tools();
    clamp();
    read();
  };

  /** Opens the sentence or trial after (`+1`) or before (`-1`) the one in focus. */
  const step = (direction) => {
    const item = nav.step(direction, state.t0 + state.span / 2);

    if (item) {
      openEvent(item);
    }
  };

  /** Reads again a moment after the last move. */
  const settle = () => {
    clamp();
    clearTimeout(timer);
    timer = setTimeout(read, SETTLE_MS);
    status.textContent = `${state.t0.toFixed(2)} s to ${t1().toFixed(2)} s…`;
  };

  /** Zooms by `factor` around time `at`. */
  const zoom = (factor, at = state.t0 + state.span / 2) => {
    const span = Math.min(MAX_SPAN_S, Math.max(MIN_SPAN_S, state.span * factor));
    state.t0 = at - ((at - state.t0) / state.span) * span;
    state.span = span;
    settle();
  };

  /** Opens channel `index`'s spectrogram. */
  const pick = (index) => {
    state.selected = index;
    redraw();
    spectro.show({ stream: state.stream, channel: index, t0: state.t0, t1: t1(), width: width() });
  };

  canvas.addEventListener('wheel', (event) => {
    if (!layout) {
      return;
    }

    event.preventDefault();

    if (event.shiftKey || Math.abs(event.deltaX) > Math.abs(event.deltaY)) {
      state.t0 += ((event.shiftKey ? event.deltaY : event.deltaX) / layout.plotWidth) * state.span;
      settle();
    } else {
      zoom(event.deltaY > 0 ? 1.25 : 0.8, layout.timeAt(event.offsetX));
    }
  }, { passive: false });

  let drag = null;
  canvas.addEventListener('pointerdown', (event) => {
    drag = { x: event.clientX, t0: state.t0, moved: false };
    canvas.setPointerCapture(event.pointerId);
    canvas.style.cursor = 'grabbing';
  });
  canvas.addEventListener('pointermove', (event) => {
    if (drag && layout && Math.abs(event.clientX - drag.x) > 3) {
      drag.moved = true;
      state.t0 = drag.t0 - ((event.clientX - drag.x) / layout.plotWidth) * state.span;
      settle();
    }
  });
  canvas.addEventListener('pointerup', (event) => {
    canvas.style.cursor = 'grab';

    if (drag && !drag.moved && layout) {
      pick(state.first + layout.channelAt(event.offsetY));
    }

    drag = null;
  });
  canvas.addEventListener('keydown', (event) => {
    const count = stream()?.montage.channels.length ?? 0;
    const moves = {
      ArrowLeft: () => ((state.t0 -= state.span * 0.1), settle()),
      ArrowRight: () => ((state.t0 += state.span * 0.1), settle()),
      '0': reset,
      '[': () => step(-1),
      ']': () => step(1),
      Escape: unfocus,
      '+': () => zoom(0.8),
      '=': () => zoom(0.8),
      '-': () => zoom(1.25),
      ArrowUp: () => ((state.selected = Math.max(state.first, state.selected - 1)), redraw()),
      ArrowDown: () => ((state.selected = Math.min(Math.min(count, state.first + state.size) - 1, Math.max(state.first, state.selected + 1))), redraw()),
      Enter: () => state.selected >= 0 && pick(state.selected),
    };

    if (moves[event.key]) {
      event.preventDefault();
      moves[event.key]();
    }
  });

  /** The toolbar: moves as icon buttons (each names itself and its key), the jump list, then channel page, rows, gain. */
  const tools = () => {
    const count = stream().montage.channels.length;
    const pages = [];

    for (let first = 0; first < count; first += state.size) {
      pages.push([first, `${first + 1}–${Math.min(count, first + state.size)} of ${count}`]);
    }

    const button = (glyph, words, key, action) => el('button', { type: 'button', class: 'sg-tool', title: `${words} (${key})`, 'aria-label': words, onclick: action }, icon(glyph));
    const moves = el(
      'div',
      { class: 'sg-tools', role: 'toolbar', 'aria-label': 'Move the view' },
      button('reset', 'Reset the view', '0', reset),
      el('span', { class: 'sg-sep' }),
      button('zoom-out', 'Zoom out', '−', () => zoom(1.25)),
      button('zoom-in', 'Zoom in', '+', () => zoom(0.8)),
      el('span', { class: 'sg-sep' }),
      button('left', 'Pan left', '←', () => ((state.t0 -= state.span * 0.25), settle())),
      button('right', 'Pan right', '→', () => ((state.t0 += state.span * 0.25), settle())),
      el('span', { class: 'sg-sep' }),
      button('previous', 'Previous sentence', '[', () => step(-1)),
      button('next', 'Next sentence', ']', () => step(1)),
      nav.menu,
    );
    const items = [
      moves,
      pages.length > 1 ? choice('channels', pages, state.first, (v) => ((state.first = Number(v)), read())) : null,
      choice('per page', PAGE_SIZES.map((n) => [n, String(n)]), state.size, (v) => ((state.size = Number(v)), (state.first = 0), tools(), read())),
      choice('rows', [[14, 'small'], [18, 'medium'], [28, 'large']], state.row, (v) => ((state.row = Number(v)), redraw())),
      choice('gain', [[0.5, '×0.5'], [1, '×1'], [2, '×2'], [4, '×4'], [8, '×8']], state.gain, (v) => ((state.gain = Number(v)), redraw())),
      el('span', { class: 'sg-hint', title: 'Wheel: zoom · drag or shift-wheel: pan · click a channel: its spectrogram · click an event: zoom to it · Esc: clear the focus' }, icon('info'), 'wheel · drag · click'),
    ];

    toolbar.replaceChildren(...items.filter(Boolean));
  };

  /** Shows the recording `state.recording` of `state.dataset`. */
  const showRecording = async () => {
    try {
      state.info = await context.api.get(base());
    } catch (error) {
      body.replaceChildren(el('div', { class: 'empty', role: 'alert' }, el('h2', { text: 'This recording does not open' }), el('p', { text: String(error?.message ?? error) })));
      return;
    }

    const modality = state.dataset.card?.modality;

    if (NO_VIEWER[modality]) {
      body.replaceChildren(el('div', { class: 'empty', role: 'status' }, el('h2', { text: `No viewer for ${NO_VIEWER[modality]} yet` }), el('p', { text: 'THE-IR holds this modality as time series only once it is widened for it; this page draws time series.' })));
      return;
    }

    if (state.info.streams.length === 0) {
      body.replaceChildren(el('p', { class: 'muted', text: 'This recording has no stream.' }));
      return;
    }

    state.stream = Math.min(state.stream, state.info.streams.length - 1);
    state.selected = -1;
    state.focus = null;
    spectro.reset();
    const info = stream();

    // The recording as facts at a glance, each a glyph and a number; the full sentence is the tiles' titles.
    const fact = (glyph, value, words, title) => el('span', { class: 'sg-fact', role: 'listitem', title: title ?? words }, el('span', { class: 'sg-fact-glyph', text: glyph }), el('b', { text: value }), el('span', { text: words }));

    summary.replaceChildren(
      el(
        'div',
        { class: 'sg-facts', role: 'list', 'aria-label': `${state.info.name}: ${info.name}` },
        fact('🧠', info.kind.replaceAll('_', ' '), info.name),
        fact('📡', String(info.montage.channels.length), 'channels', `Montage ${info.montage.name}${info.montage.frame ? `, positions in ${info.montage.frame.replaceAll('_', ' ')}` : ', no positions'}`),
        fact('〰️', `${info.rate_hz}`, 'Hz'),
        fact('⏱', info.duration_s >= 60 ? `${(info.duration_s / 60).toFixed(1)} min` : `${info.duration_s.toFixed(1)} s`, 'long', "Seconds on the stream's own clock: spans the source gives no start for are laid end to end."),
        fact('🧩', String(info.spans), info.spans === 1 ? 'span' : 'spans'),
        info.gaps ? fact('⛓', String(info.gaps), 'gaps or joins', 'Shaded on the traces: a recorded pause; dashed: two stretches laid end to end.') : null,
      ),
    );
    tools();
    body.replaceChildren(summary, panel('Waveforms', traces, true), spectro.node, bands.node);
    clamp();

    // The outline is read once per stream, beside the first range; a recording with neither kind shows no outline.
    const outlined = context.api.get(`${base()}/events?stream=${state.stream}&kind=${OUTLINE_KINDS}&whole=1`).then(
      (reply) => nav.set(reply.events ?? [], info.duration_s),
      () => nav.set([], info.duration_s),
    );

    await Promise.all([read(), outlined]);
    nav.move(state.t0, t1(), state.focus?.event);
  };

  /** The pickers for the dataset, recording and stream now chosen. */
  const showPickers = () => {
    const recordings = state.dataset?.recordings ?? [];

    // The native call writes a `null` child as the text "null", so the pickers not shown are dropped first.
    pickers.replaceChildren(
      ...[
        choice('dataset', state.datasets.map((d) => [d.id, `${d.card.name} (${d.card.modality}, ${d.card.paradigm.replaceAll('_', ' ')})`]), state.dataset?.id, (v) => context.navigate(`#/signals/${part(v)}`)),
        recordings.length > 0 ? choice('recording', recordings.map((r) => [r.name, r.name]), state.recording, (v) => context.navigate(`#/signals/${part(state.dataset.id)}/${part(v)}`)) : null,
        state.info ? choice('stream', state.info.streams.map((s, i) => [i, `${s.name} (${s.kind}, ${s.rate_hz} Hz)`]), state.stream, (v) => ((state.stream = Number(v)), (state.first = 0), (state.selected = -1), showPickers(), showRecording())) : null,
      ].filter(Boolean),
    );
  };

  /** Shows what `route` names: `#/signals/{dataset}/{recording}?stream&t0&span`. */
  const show = async (route) => {
    context.setTitle('Signals');

    if (state.datasets.length === 0) {
      try {
        state.datasets = (await context.api.get('data')).datasets ?? [];
      } catch (error) {
        body.replaceChildren(el('div', { class: 'empty', role: 'alert' }, el('h2', { text: 'No datasets to read' }), el('p', { text: String(error?.message ?? error) })));
        return;
      }
    }

    if (state.datasets.length === 0) {
      body.replaceChildren(
        emptyState({
          title: 'No dataset is built in this store',
          body: 'Build one with `the ingest build --dataset <id>`, or from Operate; it shows here once it is pinned.',
          actions: [nextStep('Build a dataset', '#/ops/data')].filter(Boolean),
        }),
      );
      return;
    }

    const [datasetId, recordingName] = route.parts;
    state.dataset = state.datasets.find((d) => d.id === datasetId) ?? state.datasets[0];
    state.recording = state.dataset.recordings.some((r) => r.name === recordingName) ? recordingName : state.dataset.recordings[0]?.name;
    state.stream = Number(route.query.get('stream') ?? state.stream) || 0;
    state.t0 = Number(route.query.get('t0') ?? 0) || 0;
    state.span = Number(route.query.get('span') ?? 10) || 10;
    state.opened = { t0: state.t0, span: state.span };
    state.info = null;
    showPickers();
    await showRecording();
    showPickers();
  };

  const resized = new ResizeObserver(() => redraw());
  resized.observe(traces);
  await show(context.route);

  return {
    update: show,
    unmount() {
      clearTimeout(timer);
      readAbort?.abort();
      resized.disconnect();
      nav.destroy();
      spectro.reset();
      bands.destroy();
    },
  };
}
