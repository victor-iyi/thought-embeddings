// Space: what the model learned, as a picture. A run's embeddings of one role (test by default, said on screen) laid
// out in 3D by `the lens` (PCA, or UMAP), coloured by subject, task, stimulus, word or sentence length, role, or
// whether each query was a top-10 hit. Hover names a point; a click lists its nearest rows by cosine in the full
// space; Shift-drag lassoes and counts. Beside it, the run's lens report: the five property cards, the probes, the
// semantic structure and what was run to break it. The picture is a picture, not evidence, and says so.

import { getFrame } from '../parts/binary.js';
import { get, startJob } from '../api.js';
import { el, count, emptyState, fixed, iconSummary, onTheme } from '../parts/dom.js';
import { nextStep } from './common.js';
import { controlOn, refusal } from '../parts/launch.js';
import { parseRgb } from '../parts/gl/colormap.js';
import { colour as themeColour } from '../parts/dom.js';
import { hasWebGl2 } from '../parts/gl/context.js';
import { adoptGlStyles, tooltip } from '../parts/gl/overlay.js';
import { DIMMED, NEIGHBOUR, PICKED, mountPoints } from '../parts/gl/points.js';
import { COLOUR_BY, HIT_WORDS, colouring } from './space/colour.js';
import { lassoCard, legend, neighbourCard, pointsTable } from './space/panels.js';
import { falsifiabilityPanel, noReport, probesPanel, propertyCards, readLensReport, roleWords, section, semanticPanel } from './space/report.js';
import { adoptSpaceStyles } from './space/style.js';

/** How often the page looks for a projection the lens job is making. */
const WAIT_MS = 3000;

/** How many looks before the page stops waiting and says so. */
const WAIT_LOOKS = 200;

/** Neighbours asked for on a click. */
const NEIGHBOURS = 12;

/** The page's address for `run` with `query`. */
function address(run, query) {
  const params = new URLSearchParams(Object.entries(query).filter(([, v]) => v !== null && v !== undefined && v !== ''));
  return `#/space/${encodeURIComponent(run)}${params.size ? `?${params}` : ''}`;
}

/** The finished runs, newest first: the ones that can have embeddings. */
function finishedRuns(context) {
  return [...context.stream.runs.values()].filter((row) => row.state === 'finished').sort((a, b) => (b.started_unix_ms ?? 0) - (a.started_unix_ms ?? 0));
}

/** The picker shown when the address names no run: runs the lens has projected first, marked, then the rest. */
function picker(context, projected = new Set()) {
  const runs = finishedRuns(context);

  if (!runs.length) {
    return emptyState({
      title: 'No finished run yet',
      body: 'A run has a space once it has finished and been scored; then the lens projects it here.',
      actions: [nextStep('Train a run', '#/ops/train'), nextStep('See every run', '#/runs', { kind: 'secondary', live: false })].filter(Boolean),
    });
  }

  const ready = runs.filter((row) => projected.has(row.key));
  const rest = runs.filter((row) => !projected.has(row.key));
  const line = (row, has) =>
    el(
      'li',
      null,
      el(
        'span',
        { style: { display: 'flex', gap: 'var(--space-2, 8px)', 'align-items': 'center' } },
        el('a', { href: address(row.key, {}), text: row.name }),
        has ? el('span', { class: 'chip plain', text: 'projected' }) : null,
      ),
      el('span', { class: 'muted small', text: `${row.experiment} / ${row.arm} / ${row.dataset} / seed ${row.seed}` }),
    );
  const list = (rows, has) => el('ul', { class: 'list-rows panel', style: { 'list-style': 'none', margin: 0 } }, rows.map((row) => line(row, has)));
  const lede = ready.length
    ? `${count(ready.length)} ${ready.length === 1 ? 'run is' : 'runs are'} projected by the lens; any other finished run can be, from Operate.`
    : 'No run is projected yet: pick a finished run, then run the lens on it.';

  return el(
    'div',
    { class: 'stack' },
    el('p', { class: 'lede', text: lede }),
    ready.length ? list(ready, true) : null,
    rest.length ? el('h3', { text: ready.length ? 'Not projected yet' : 'Finished runs' }) : null,
    rest.length ? list(rest, false) : null,
  );
}

/** The runs the lens has pinned anything for; empty when the answer cannot be read (a snapshot without it). */
async function projectedRuns() {
  try {
    return new Set((await get('space')).runs ?? []);
  } catch {
    return new Set();
  }
}

/** A segmented control of `choices` (`[value, words, disabled?]`), `current` pressed, `pick(value)` on a press. */
function segmented(label, choices, current, pick) {
  return el(
    'div',
    { class: 'segmented', role: 'group', 'aria-label': label },
    choices.map(([value, words, disabled]) => el('button', { type: 'button', 'aria-pressed': String(value === current), disabled: Boolean(disabled), text: words, onclick: () => pick(value) })),
  );
}

/** Mounts the Space page. */
export async function mount(root, context) {
  adoptGlStyles();
  adoptSpaceStyles();

  const view = { run: null, key: null, overview: null, frame: null, scene: null, colour: null, hidden: new Set(), picked: -1, lasso: null, wait: 0, looks: 0, offTheme: null, request: 0 };
  const side = { selection: el('div'), report: el('div', { class: 'stack' }) };

  const teardown = () => {
    clearTimeout(view.wait);
    view.scene?.destroy();
    view.scene = null;
    view.offTheme?.();
    view.offTheme = null;
  };

  /** The choices the address names, with their defaults. */
  const choices = (route) => ({
    role: route.query.get('role') || 'test',
    method: route.query.get('method') || 'pca',
    colour: route.query.get('colour') || 'subject',
    gallery: route.query.get('gallery') || view.overview?.galleries?.[0] || '',
  });

  const go = (change) => {
    const now = choices(context.route);
    context.navigate(address(view.run, { ...now, ...change }));
  };

  /** Recolours the points, after a change of colouring, a toggle or the theme. */
  const recolour = (mode) => {
    if (!view.frame) {
      return;
    }

    view.colour = colouring(view.frame, mode, view.hidden);
    view.scene?.setColours(view.colour.colours);
    view.scene?.setCodes(view.colour.codes);
    view.legend.replaceChildren(legend(view.colour, (key, alone) => {
      if (alone) {
        view.hidden = new Set(view.colour.classes.map((item) => item.key).filter((other) => other !== key));
      } else if (view.hidden.has(key)) {
        view.hidden.delete(key);
      } else {
        view.hidden.add(key);
      }

      recolour(mode);
    }));
  };

  /** Marks the picked point and its neighbours, or a lasso's points, or nothing. */
  const mark = (picked, neighbours = [], lassoed = null) => {
    if (!view.scene) {
      return;
    }

    const n = view.frame.columns.row.length;
    const flags = new Uint8Array(n);

    if (lassoed) {
      flags.fill(DIMMED);
      lassoed.forEach((i) => (flags[i] = 0));
    }

    const at = new Map(Array.from(view.frame.columns.row, (row, i) => [row, i]));

    for (const row of neighbours) {
      if (at.has(row)) {
        flags[at.get(row)] = NEIGHBOUR;
      }
    }

    if (picked >= 0) {
      flags[picked] = PICKED;
    }

    view.scene.setFlags(flags);
  };

  const hint = () =>
    el(
      'p',
      { class: 'muted small' },
      'Hover a point to name it; click it for its nearest rows in the full space; ',
      el('span', { class: 'kbd', text: 'Shift' }),
      '-drag to lasso. Drag turns, right-drag pans, scroll zooms, ',
      el('span', { class: 'kbd', text: '0' }),
      ' resets.',
    );

  const clearSelection = () => {
    view.picked = -1;
    view.lasso = null;
    mark(-1);
    side.selection.replaceChildren(hint());
  };

  /** Picks point `i` (an index into the frame) and reads its neighbours. */
  const pick = async (i) => {
    if (i < 0) {
      clearSelection();
      return;
    }

    view.picked = i;
    view.lasso = null;
    const row = view.frame.columns.row[i];
    const { role } = choices(context.route);
    side.selection.replaceChildren(el('p', { class: 'muted', text: 'Finding its neighbours…' }));

    try {
      const reply = await context.api.get(`space/${encodeURIComponent(view.key)}/neighbours?row=${row}&k=${NEIGHBOURS}&role=${role}`);

      if (view.picked !== i) {
        return;
      }

      mark(i, reply.neighbours.map((neighbour) => neighbour.row));
      side.selection.replaceChildren(neighbourCard(reply, {
        onOpen: (other) => {
          const index = Array.from(view.frame.columns.row).indexOf(other);

          if (index >= 0) {
            view.scene.focus(index);
            pick(index);
          }
        },
        onClear: clearSelection,
      }));
    } catch (error) {
      side.selection.replaceChildren(el('p', { class: 'refusal', text: String(error?.message ?? error) }));
    }
  };

  /** The side panel's report part: cards, probes, semantic structure and checklist, or the way to make them. */
  const drawReport = async (role) => {
    side.report.replaceChildren(el('p', { class: 'muted', text: 'Reading the lens report…' }));
    const read = await readLensReport(context.api, view.key, role).catch((error) => ({ error }));

    if (read?.error) {
      side.report.replaceChildren(el('p', { class: 'refusal', text: String(read.error?.message ?? read.error) }));
      return;
    }

    if (!read) {
      side.report.replaceChildren(noReport(view.key, role, controlOn(context) && role !== 'all' ? () => startLens(role, choices(context.route).method) : null));
      return;
    }

    const report = read.report;
    side.report.replaceChildren(
      section('Properties', propertyCards(report), roleWords(report.role)),
      section('Probes', probesPanel(report)),
      section('Semantic structure', semanticPanel(report), 'a read-out, not a property'),
      section('Tried to break it', falsifiabilityPanel(report)),
    );
  };

  /** Starts the lens job for `role` and `method`, then waits for its projection to appear. */
  const startLens = async (role, method) => {
    try {
      await startJob({ kind: 'lens_run', run: view.key, role, method });
      view.looks = 0;
      view.waiting.replaceChildren(el('p', { class: 'muted', role: 'status', text: 'The lens is running: this picture appears when it is stored. Its log is on the Operate page.' }));
      const look = async () => {
        view.looks += 1;
        const overview = await context.api.get(`space/${encodeURIComponent(view.key)}`).catch(() => null);
        const found = overview?.projections?.some((line) => line.role === role && line.method === method);

        if (found) {
          show(context.route, true);
        } else if (view.looks < WAIT_LOOKS) {
          view.wait = setTimeout(look, WAIT_MS);
        } else {
          view.waiting.replaceChildren(el('p', { class: 'muted', text: 'Still no projection: see the job on the Operate page.' }));
        }
      };
      view.wait = setTimeout(look, WAIT_MS);
    } catch (error) {
      view.waiting.replaceChildren(el('p', { class: 'refusal', text: refusal(error) }));
    }
  };

  /** The toolbar of the page's choices: run, role, method, colouring and, for hits, the gallery. */
  const toolbarOf = ({ role, method, colour, gallery }) => {
    const overview = view.overview;
    const runRow = context.stream.runs.get(view.key);
    const roleCounts = overview.embeddings.roles ?? {};
    const runs = finishedRuns(context);
    const runSelect = el(
      'select',
      { 'aria-label': 'Run', onchange: (event) => context.navigate(address(event.target.value, { role, method, colour })) },
      (runs.some((row) => row.key === view.key) ? runs : [{ key: view.key, name: runRow?.name ?? view.key.slice(0, 8) }, ...runs]).map((row) => el('option', { value: row.key, selected: row.key === view.key, text: row.name })),
    );
    const modes = COLOUR_BY.filter((mode) => (mode.value !== 'role' || role === 'all') && (mode.value !== 'hit' || overview.galleries.length));

    return el(
      'div',
      { class: 'space-toolbar' },
      el('label', null, 'run', runSelect),
      segmented('Role', overview.roles.map((r) => [r, r === 'all' ? 'all rows' : r, r !== 'all' && !roleCounts[r]]), role, (r) => go({ role: r })),
      segmented('Method', overview.methods.map((m) => [m, m.toUpperCase()]), method, (m) => go({ method: m })),
      el('label', null, 'colour by', el('select', { onchange: (event) => go({ colour: event.target.value }) }, modes.map((mode) => el('option', { value: mode.value, selected: mode.value === colour, text: mode.words })))),
      colour === 'hit' ? el('label', null, 'gallery', el('select', { onchange: (event) => go({ gallery: event.target.value }) }, overview.galleries.map((g) => el('option', { value: g, selected: g === gallery, text: g })))) : null,
    );
  };

  /** Draws the page the route names. */
  const show = async (route, again = false) => {
    const run = route.parts[0];
    const asked = choices(route);
    const same = view.scene && view.loaded && !again && run === view.run && ['role', 'method', 'gallery'].every((name) => view.loaded[name] === asked[name]);

    // A change of colour alone recolours the points in place: the camera, the selection and the side panel stay.
    if (same) {
      view.loaded.colour = asked.colour;
      view.toolbar.replaceWith((view.toolbar = toolbarOf(asked)));
      recolour(asked.colour);
      return;
    }

    const request = (view.request += 1);
    teardown();
    view.loaded = null;

    if (!run) {
      context.setTitle('Space');
      root.replaceChildren(el('div', { class: 'page' }, picker(context)));
      const projected = await projectedRuns();

      if (request === view.request && projected.size) {
        root.replaceChildren(el('div', { class: 'page' }, picker(context, projected)));
      }
      return;
    }

    if (run !== view.run || again) {
      view.run = run;
      view.overview = null;
      view.hidden = new Set();
    }

    root.replaceChildren(el('p', { class: 'muted', text: 'Reading the space…' }));

    try {
      view.overview ??= await context.api.get(`space/${encodeURIComponent(run)}`);
    } catch (error) {
      root.replaceChildren(el('div', { class: 'empty', role: 'alert' }, el('h2', { text: 'This run has no space to show' }), el('p', { text: String(error?.message ?? error) })));
      return;
    }

    if (request !== view.request) {
      return;
    }

    const overview = view.overview;
    view.key = overview.run;
    const { role, method, colour, gallery } = choices(route);
    context.setTitle(`Space · ${context.stream.runs.get(view.key)?.name ?? view.key.slice(0, 8)}`);

    const has = (r, m) => overview.projections.some((line) => line.role === r && line.method === m);
    view.toolbar = toolbarOf({ role, method, colour, gallery });

    view.legend = el('div');
    view.waiting = el('div');
    side.selection.replaceChildren(hint());
    const stage = el('div', { class: 'gl-stage' });
    const stats = el('div', { class: 'space-stats' });
    const table = el('details', null, iconSummary('table', 'The points as a table'));

    root.replaceChildren(
      el(
        'div',
        { class: 'page' },
        view.toolbar,
        el(
          'div',
          { class: 'space' },
          el('div', { class: 'space-main' }, stage, stats, view.legend, table),
          el('aside', { class: 'space-side', 'aria-label': 'What the space says' }, section('Selection', side.selection), side.report),
        ),
      ),
    );

    drawReport(role);

    if (!has(role, method)) {
      stage.replaceWith(
        el(
          'div',
          { class: 'space-empty' },
          el('h2', { text: `No ${method.toUpperCase()} picture of the ${role} rows yet` }),
          el('p', { text: 'Pictures are computed once by `the lens` and stored; the dashboard only reads them.' }),
          role === 'all' ? el('p', { class: 'muted small', text: 'Jobs started here read one role; a picture of every row comes from `the lens` in a shell.' }) : controlOn(context) ? el('button', { type: 'button', class: 'button primary', text: `Make the ${method.toUpperCase()} picture`, onclick: () => startLens(role, method) }) : el('p', { class: 'muted small', text: 'Control is off for this page: run the command in a shell.' }),
          el('code', { class: 'mono small', text: `the lens ${view.key} --role ${role} --method ${method}` }),
          view.waiting,
        ),
      );
      return;
    }

    let frame;

    try {
      frame = await getFrame(`space/${encodeURIComponent(view.key)}/points?role=${role}&method=${method}${overview.galleries.length ? `&gallery=${encodeURIComponent(gallery)}` : ''}`);
    } catch (error) {
      stage.replaceWith(el('div', { class: 'space-empty', role: 'alert' }, el('h2', { text: 'The points did not read' }), el('p', { class: 'mono', text: String(error?.message ?? error) })));
      return;
    }

    if (request !== view.request) {
      return;
    }

    view.frame = frame;
    view.loaded = { role, method, gallery, colour };
    const head = frame.header.head ?? {};
    const explained = head.explained ? head.explained.map((share, axis) => `${'xyz'[axis]} ${fixed(share * 100, 1)}%`).join(' · ') : null;
    // The native call writes a `null` child as the text "null", so the optional parts are dropped first.
    stats.replaceChildren(
      ...[
        el('span', null, el('b', { text: count(frame.columns.row.length) }), ` points of ${roleWords(head.role ?? role)}`),
        el('span', null, el('b', { text: overview.embeddings.dim }), ' dimensions shown in 3'),
        explained ? el('span', null, 'variance explained ', el('b', { text: explained })) : null,
        el('span', null, 'from ', el('b', { text: (frame.header.dicts?.dataset ?? []).join(', ') || 'unknown' })),
        frame.header.texts_left_out ? el('span', { text: `${count(frame.header.texts_left_out)} texts arrive on a click` }) : null,
      ].filter(Boolean),
    );
    stage.append(el('p', { class: 'gl-caption', title: head.caption ?? '', text: `a picture, not evidence · ${role === 'test' ? 'test rows' : `${role} rows (fit data)`}` }));
    table.append(pointsTable(frame));

    if (!hasWebGl2()) {
      stage.replaceWith(el('div', { class: 'space-empty' }, el('p', { text: 'This browser cannot draw WebGL2: the points are in the table below.' })));
      table.open = true;
      recolour(colour);
      return;
    }

    const tip = tooltip(stage);
    const texts = new Map(frame.header.texts ?? []);
    const { columns, header } = frame;
    view.colour = colouring(frame, colour, view.hidden);
    view.scene = mountPoints(stage, {
      positions: columns.position,
      codes: view.colour.codes,
      colours: view.colour.colours,
      label: `The ${role} rows of the run in three dimensions, coloured by ${colour}`,
      ring: () => parseRgb(themeColour('--text')),
      onHover: (i, x, y) => {
        if (i < 0) {
          tip.hide();
          return;
        }

        const word = columns.word_index[i] !== 0xffff ? `word ${columns.word_index[i] + 1}${columns.n_words[i] ? ` of ${columns.n_words[i]}` : ''}` : null;
        const hit = columns.hit ? HIT_WORDS[columns.hit[i]] : null;
        tip.show(
          x,
          y,
          el('b', { text: [header.dicts?.subject?.[columns.subject[i]], header.dicts?.task?.[columns.task[i]]].filter(Boolean).join(' · ') || `row ${columns.row[i]}` }),
          el('span', { class: 'gl-tip-text', text: texts.get(columns.content[i]) ?? 'text on click' }),
          el('span', { class: 'muted small', text: [word, hit, `row ${columns.row[i]}`].filter(Boolean).join(' · ') }),
        );
      },
      onPick: (i) => pick(i),
      onLasso: (indices) => {
        view.picked = -1;
        view.lasso = indices;
        mark(-1, [], indices);
        side.selection.replaceChildren(lassoCard(indices, view.colour, { onClear: clearSelection }));
      },
    });
    recolour(colour);

    view.scene.canvas.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') {
        clearSelection();
      }
    });
    view.offTheme = onTheme(() => {
      recolour(choices(context.route).colour);
      view.scene?.request();
    });
  };

  await show(context.route);

  return {
    update: (route) => show(route),
    unmount: teardown,
  };
}
