// The two panels beside the waveform: one channel's spectrogram over the range shown, and the band power of every
// channel over the same range as a head (3D when the browser can, else a flat topomap), with a table of the values.
// Each panel aborts its read when a newer one starts, and a pan keeps the mounted head, only giving it new values.

import { getFrame } from '../../parts/binary.js';
import { el, iconSummary } from '../../parts/dom.js';
import { spectrogramFigure } from '../../parts/spectrogram.js';
import { dataTable } from '../../parts/table.js';
import { mountTopomap } from '../../parts/topomap.js';
import { panel } from '../run/data.js';

/** The windows a spectrogram offers, in samples. */
const WINDOWS = [64, 128, 256, 512, 1024];

/** The highest frequency a spectrogram shows, in Hz; `Infinity` is the stream's Nyquist frequency. */
const CEILINGS = [40, 100, Infinity];

/** The channel kinds a head can show. */
const NEURAL = ['eeg', 'meg_mag', 'meg_grad', 'ieeg'];

/** The rows a band power read measures at most (`the_view::MAX_BAND_ROWS`). */
const MAX_BAND_ROWS = 131072;

/** A `select` of `options` (`[value, label]`), set to `value`, calling `onchange(value)`. */
export function choice(label, options, value, onchange) {
  return el(
    'label',
    { class: 'row small' },
    el('span', { class: 'muted', text: label }),
    el(
      'select',
      { onchange: (event) => onchange(event.target.value) },
      options.map(([v, words]) => el('option', { value: v, selected: String(v) === String(value), text: words })),
    ),
  );
}

/** The spectrogram panel's state and its draw. */
export function spectrogramPanel(base) {
  const state = { nfft: 256, ceiling: 100 };
  const hint = () => el('p', { class: 'muted', text: 'Click a channel, or select one and press Enter, to see its spectrogram here.' });
  const body = el('div', { class: 'stack' }, hint());
  const node = panel('Spectrogram', body, true);
  let last = null;
  let reading = 0;
  let abort = null;

  const show = async (view) => {
    last = view;
    const mine = (reading += 1);
    abort?.abort();
    const controller = (abort = new AbortController());
    const { stream, channel, t0, t1 } = view;
    // The panel's own width, not the waveform's: the figure must not run past the panel's padding.
    const width = Math.max(320, Math.min(view.width, body.clientWidth || view.width));
    const controls = el(
      'div',
      { class: 'row' },
      choice('window', WINDOWS.map((w) => [w, `${w} samples`]), state.nfft, (v) => {
        state.nfft = Number(v);
        show(last);
      }),
      choice('up to', CEILINGS.map((c) => [c, Number.isFinite(c) ? `${c} Hz` : 'Nyquist']), state.ceiling, (v) => {
        state.ceiling = Number(v);
        show(last);
      }),
    );

    try {
      const frame = await getFrame(`${base()}/spectrogram?stream=${stream}&ch=${channel}&t0=${t0}&t1=${t1}&nfft=${state.nfft}&px=${Math.min(2048, Math.round(width))}`, { signal: controller.signal });

      if (mine === reading) {
        body.replaceChildren(controls, spectrogramFigure(frame, { width, maxHz: state.ceiling }));
      }
    } catch (error) {
      if (mine === reading) {
        body.replaceChildren(controls, el('p', { role: 'alert', text: `No spectrogram: ${error?.message ?? error}` }));
      }
    }
  };

  /** Forgets the channel shown, as when another recording opens. */
  const reset = () => {
    last = null;
    reading += 1;
    abort?.abort();
    body.replaceChildren(hint());
  };

  return { node, show, reset, again: () => last && show({ ...last }), move: (range) => last && show({ ...last, ...range }) };
}

/** The band power panel: a band and kind selector, the head or flat map, and the table. */
export function bandsPanel(base) {
  const state = { band: 2, kind: null, flat: false };
  const body = el('div', { class: 'stack' }, el('p', { class: 'muted', text: 'Reading band power…' }));
  const node = panel('Band power', body, true);
  let frame = null;
  let mounted = null;
  let shape = '';
  let reading = 0;
  let abort = null;
  // The map's own element: kept across draws while the map is, so a pan moves no canvas.
  let host = null;

  /** Removes the mounted map, if any. */
  const unmount = () => {
    mounted?.destroy();
    mounted = null;
    shape = '';
    host = null;
  };

  const draw = async () => {
    const { header, columns } = frame;
    const bands = header.bands;
    const kinds = NEURAL.filter((kind) => header.channels.some((c) => c.kind === kind));
    state.kind = kinds.includes(state.kind) ? state.kind : kinds[0] ?? null;

    const chosen = header.channels.filter((c) => c.kind === state.kind && c.status !== 'bad');
    const placed = chosen.filter((c) => Array.isArray(c.position));
    const valueOf = (c) => columns.log_power[c.index * bands.length + state.band];
    // What the mounted map shows besides its values: a change of any of it mounts a new one.
    const wanted = JSON.stringify([state.kind, state.flat, state.band, placed.map((c) => c.name)]);

    if (mounted && wanted !== shape) {
      unmount();
    }

    host ??= el('div', { style: { width: 'min(100%, 420px)' } });
    const controls = el(
      'div',
      { class: 'row' },
      choice('band', bands.map((b, i) => [i, `${b.name} (${b.low_hz} to ${b.high_hz} Hz)`]), state.band, (v) => {
        state.band = Number(v);
        draw();
      }),
      kinds.length > 1 ? choice('channels', kinds.map((k) => [k, k.replace('_', ' ')]), state.kind, (v) => {
        state.kind = v;
        draw();
      }) : null,
      choice('view', [['head', '3D head'], ['flat', 'flat map']], state.flat ? 'flat' : 'head', (v) => {
        state.flat = v === 'flat';
        draw();
      }),
    );
    const band = bands[state.band];
    const label = `log10 ${band?.name ?? ''} power`;
    const caption = el(
      'p',
      { class: 'muted small' },
      `Each channel's mean ${band?.name} power (${band?.low_hz} to ${band?.high_hz} Hz, the views' band-pass and envelope) from ${header.t0.toFixed(2)} s to ${(header.t0 + header.rows / header.rate_hz).toFixed(2)} s, as log10 of its unit squared; between electrodes the colour is interpolated, not measured.`,
    );
    const table = el(
      'details',
      null,
      iconSummary('table', 'The values as a table'),
      dataTable({
        caption: `Band power per channel (${header.unit})`,
        columns: [{ key: 'name', label: 'channel', numeric: false }, { key: 'kind', label: 'kind', numeric: false }, ...bands.map((b, i) => ({ key: `b${i}`, label: b.name, digits: 2 }))],
        rows: header.channels.map((c) => ({ name: c.name, kind: c.kind, ...Object.fromEntries(bands.map((_, i) => [`b${i}`, columns.log_power[c.index * bands.length + i]])) })),
      }),
    );

    body.replaceChildren(...[controls, host, caption, table].filter(Boolean));

    if (mounted) {
      mounted.update({ values: placed.map(valueOf) });
      return;
    }

    if (placed.length < 3) {
      host.replaceChildren();
      host.append(el('p', { class: 'muted', text: state.kind ? `The montage gives positions for ${placed.length} of the ${chosen.length} ${state.kind.replace('_', ' ')} channels: too few to map. The table below holds every value.` : 'No neural channel to map.' }));
      return;
    }

    const options = { positions: placed.map((c) => c.position), values: placed.map(valueOf), names: placed.map((c) => c.name), colormap: 'viridis', label, format: (v) => v.toFixed(2) };

    if (!state.flat) {
      try {
        const [{ hasWebGl2 }, { mountHead }] = await Promise.all([import('../../parts/gl/context.js'), import('../../parts/gl/head.js')]);

        // A draw that started later may have mounted the head while this one loaded it.
        if (mounted) {
          mounted.update({ values: options.values });
          return;
        }

        if (hasWebGl2()) {
          mounted = mountHead(host, options);
          shape = wanted;
          return;
        }
      } catch (error) {
        console.warn('the 3D head is not available; drawing the flat map', error);
      }
    }

    mounted = mountTopomap(host, options);
    shape = wanted;
  };

  const show = async ({ stream, t0, t1, rate }) => {
    const mine = (reading += 1);
    const end = Math.min(t1, t0 + MAX_BAND_ROWS / rate);
    abort?.abort();
    const controller = (abort = new AbortController());

    try {
      const read = await getFrame(`${base()}/bands?stream=${stream}&t0=${t0}&t1=${end}`, { signal: controller.signal });

      if (mine === reading) {
        frame = read;
        await draw();
      }
    } catch (error) {
      if (mine === reading) {
        unmount();
        body.replaceChildren(el('p', { role: 'alert', text: `No band power: ${error?.message ?? error}` }));
      }
    }
  };

  const destroy = () => {
    reading += 1;
    abort?.abort();
    unmount();
  };

  return { node, show, destroy };
}
