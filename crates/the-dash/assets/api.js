// The page's one way to the server: JSON reads, the one control request, and the one event stream per tab. Every value
// the API sends comes with its source: the stream's messages are checked here, and a view passes each reply that
// carries a value through `sourced` or `sourcedItems`, which reject one without. The run list, the counts and the
// heartbeat come from the stream's `runs` and `now` messages; nothing here polls on a timer. In a snapshot there is no
// server: every read is answered from the answers inlined in the page, a control request is refused, and the stream
// stays closed.

import { inlined } from './snapshot.js';

/** The placeholder the server replaces with its start-up control token; a page opened from a file still holds it. */
const PLACEHOLDER = ['__THE', 'CONTROL', 'TOKEN__'].join('_');

/** The most runs one stream carries, as the server bounds it. */
export const STREAM_RUNS = 32;

/** An answer of the API that is not a success: its status and the server's words. */
export class ApiError extends Error {
  constructor(status, message, path) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.path = path;
  }
}

/** A value the API sent without the source it was read from. */
export class NoSource extends Error {
  constructor(what) {
    super(`${what} came without its source`);
    this.name = 'NoSource';
  }
}

/** The control token the server wrote into the page, or `null` when control is not possible from this page. */
export function controlToken() {
  const content = document.querySelector('meta[name="the-control"]')?.getAttribute('content') ?? '';

  return content && content !== PLACEHOLDER ? content : null;
}

/** The answer's JSON, or an {@link ApiError} with the server's message. */
async function answer(response, path) {
  const text = await response.text();
  let body = null;

  try {
    body = text ? JSON.parse(text) : null;
  } catch {
    body = null;
  }

  if (!response.ok) {
    throw new ApiError(response.status, body?.error ?? (text || response.statusText), path);
  }

  return body;
}

/** `GET /api/<path>` as JSON, unchecked: a reply that carries values goes through {@link sourced} or {@link sourcedItems}. */
export async function get(path, { signal } = {}) {
  const snapshot = inlined();

  if (snapshot) {
    const found = snapshot.find(path);

    if (!found) {
      throw new ApiError(404, 'this snapshot does not hold that answer', path);
    }

    if (found.status !== 200) {
      throw new ApiError(found.status, found.body?.error ?? 'not found', path);
    }

    return found.body;
  }

  const url = `/api/${path.replace(/^\/+/, '')}`;
  const response = await fetch(url, { credentials: 'same-origin', headers: { Accept: 'application/json' }, signal });

  return answer(response, url);
}

/** `value` when it carries a source; otherwise throws {@link NoSource} naming `what`. */
export function sourced(value, what = 'a value') {
  if (!value || typeof value !== 'object' || !value.source || typeof value.source !== 'object') {
    throw new NoSource(what);
  }

  return value;
}

/** The items of `list` that carry a source, and how many did not (each is reported once on the console). */
export function sourcedItems(list, what = 'an item') {
  const kept = [];
  let rejected = 0;

  for (const item of list ?? []) {
    if (item && typeof item === 'object' && item.source && typeof item.source === 'object') {
      kept.push(item);
    } else {
      rejected += 1;
    }
  }

  if (rejected > 0) {
    console.warn(`${rejected} ${what}${rejected > 1 ? 's' : ''} came without a source and were left out`);
  }

  return { kept, rejected };
}

/**
 * Asks run `id` to `pause`, `resume`, `stop` or `seal`. Resolves to the server's answer (`did`: `acknowledged`,
 * `started` with the `job` and `command` of a resume admitted as a job, or `tier`); rejects with an {@link ApiError}
 * (403 when control is off, 409, 503, 504).
 */
export function control(id, request) {
  return postJson(`runs/${encodeURIComponent(id)}/control`, { request });
}

/** A run's short id, as the stream's message ids name it. */
function shortId(key) {
  return String(key).slice(0, 16);
}

/**
 * The tab's one event stream. It carries the runs a page shows (`watch`), and always the `runs`, `now`, `jobs` and
 * `job-log` messages. Events: `runs` (`{ changed, removed }`, the list in `runs` already updated), `now` (the
 * message, also in `now`), `line` (`{ run, seq, source, line }`, each line once), `jobs` (`{ jobs }`, also in `jobs`), `job-log`
 * (`{ id, to }`: job `id`'s log now ends at byte `to`), and `status` (`connecting`, `open` or `closed`).
 */
export class Stream extends EventTarget {
  constructor() {
    super();
    this.runs = new Map();
    this.now = null;
    this.jobs = [];
    this.status = 'closed';
    this.watched = [];
    this.seqs = new Map();
    this.source = null;
  }

  /** Opens the stream, or reopens it for the runs watched now, resuming each where it stood. */
  open() {
    this.source?.close();

    // A snapshot has no server to stream from; its pages were drawn from the answers it holds.
    if (inlined()) {
      this.source = null;
      this.setStatus('closed');
      return;
    }

    const params = new URLSearchParams();

    if (this.watched.length > 0) {
      params.set('runs', this.watched.join(','));
      const after = this.watched
        .filter((run) => this.seqs.has(run))
        .map((run) => `${shortId(run)}:${this.seqs.get(run)}`)
        .join(',');

      if (after) {
        params.set('after', after);
      }
    }

    const query = params.toString();
    const source = new EventSource(`/api/stream${query ? `?${query}` : ''}`, { withCredentials: true });
    this.source = source;
    this.setStatus('connecting');

    // A connection this stream has since replaced says nothing about the current one.
    source.addEventListener('open', () => this.source === source && this.setStatus('open'));
    source.addEventListener('error', () => this.source === source && this.setStatus(source.readyState === EventSource.CLOSED ? 'closed' : 'connecting'));
    source.addEventListener('runs', (event) => this.onRuns(event.data));
    source.addEventListener('now', (event) => this.onNow(event.data));
    source.addEventListener('line', (event) => this.onLine(event.data));

    for (const name of ['jobs', 'job-log']) {
      source.addEventListener(name, (event) => this.onMessage(name, event.data));
    }
  }

  /**
   * Carries `runs` (keys or ids; at most {@link STREAM_RUNS}), reopening the stream only when the set changed. `after`
   * maps a run to the newest `seq` the page already read of it, so the stream sends only what came after.
   */
  watch(runs, after = new Map()) {
    const next = [...new Set(runs)].slice(0, STREAM_RUNS);

    for (const [run, seq] of after) {
      if (next.includes(run) && typeof seq === 'number' && (this.seqs.get(run) ?? -1) < seq) {
        this.seqs.set(run, seq);
      }
    }

    if (runs.length > STREAM_RUNS) {
      console.warn(`one stream carries at most ${STREAM_RUNS} runs; the first ${STREAM_RUNS} are watched`);
    }

    if (next.length === this.watched.length && next.every((run, index) => run === this.watched[index])) {
      return;
    }

    this.watched = next;
    this.open();
  }

  /**
   * Carries each `[run, seq]` of `entries` on from its `seq`: a later attempt numbers its lines on from the last seal,
   * so lines the stream already passed come again, and the stream is opened anew, once for all of them, from each
   * run's newest line that still counts (from the open stretch's start when `seq` is below zero).
   */
  rewind(entries) {
    let moved = false;

    for (const [run, seq] of entries) {
      const key = this.watched.find((watched) => run.startsWith(watched) || watched.startsWith(shortId(run)));

      if (!key) {
        continue;
      }

      if (seq >= 0) {
        this.seqs.set(key, seq);
      } else {
        this.seqs.delete(key);
      }

      moved = true;
    }

    if (moved) {
      this.open();
    }
  }

  /** Closes the stream. */
  close() {
    this.source?.close();
    this.source = null;
    this.setStatus('closed');
  }

  /** Records and announces the connection's state. */
  setStatus(status) {
    if (status !== this.status) {
      this.status = status;
      this.dispatchEvent(new CustomEvent('status', { detail: status }));
    }
  }

  /** Fills the run list from the first answer of `GET /api/runs`, before the stream's first `runs` message. */
  seed(rows) {
    const { kept } = sourcedItems(rows, 'run row');

    for (const row of kept) {
      this.runs.set(row.key, row);
    }
  }

  /** A `runs` message: rows changed and keys removed. */
  onRuns(data) {
    const message = parse(data);

    if (!message) {
      return;
    }

    const { kept } = sourcedItems(message.changed, 'run row');

    for (const row of kept) {
      this.runs.set(row.key, row);
    }

    for (const key of message.removed ?? []) {
      this.runs.delete(key);
    }

    this.dispatchEvent(new CustomEvent('runs', { detail: { changed: kept, removed: message.removed ?? [] } }));
  }

  /** A `now` message. */
  onNow(data) {
    const message = parse(data);

    if (message) {
      this.now = message;
      this.dispatchEvent(new CustomEvent('now', { detail: message }));
    }
  }

  /** A `jobs` or `job-log` message, dispatched as it came. */
  onMessage(name, data) {
    const message = parse(data);

    if (message) {
      if (name === 'jobs') {
        this.jobs = message.jobs ?? [];
      }

      this.dispatchEvent(new CustomEvent(name, { detail: message }));
    }
  }

  /** A `line` message: dispatched once per run and `seq`, and only with its source. */
  onLine(data) {
    const message = parse(data);

    if (!message || !message.source || typeof message.seq !== 'number') {
      return;
    }

    const watched = this.watched.find((run) => message.run.startsWith(run) || run.startsWith(shortId(message.run)));
    const key = watched ?? message.run;

    if ((this.seqs.get(key) ?? -1) >= message.seq) {
      return;
    }

    this.seqs.set(key, message.seq);
    this.dispatchEvent(new CustomEvent('line', { detail: message }));
  }
}

/** JSON text as a value, or `null` (with a console note) when it does not read. */
function parse(data) {
  try {
    return JSON.parse(data);
  } catch (error) {
    console.warn('a stream message did not read', error);
    return null;
  }
}

// ---------------------------------------------------------------- operations: jobs the dashboard starts

/** The answer of a `POST /api/<path>` with `body` as JSON, carrying the control token as every POST must. */
export async function postJson(path, body = {}) {
  if (inlined()) {
    throw new ApiError(403, 'a snapshot starts nothing', path);
  }

  const token = controlToken();

  if (!token) {
    throw new ApiError(403, 'this page holds no control token: control is off here', path);
  }

  const url = `/api/${path.replace(/^\/+/, '')}`;
  const response = await fetch(url, {
    method: 'POST',
    credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json', 'X-The-Control': token },
    body: JSON.stringify(body),
  });

  return answer(response, url);
}

/** The `parts` of what the launch forms need, with this machine's defaults (`GET /api/ops/options`); every part when none is named. */
export function opsOptions(parts = []) {
  return get(parts.length > 0 ? `ops/options?parts=${parts.join(',')}` : 'ops/options');
}

/**
 * The command `action` runs, as the server would run it and checked as a start is (`GET /api/ops/command`): `{ label,
 * argv, free_bytes }`, the free bytes where a push writes only when `free` asks (a read of the mount); served with
 * control off too. Rejects with the server's refusal (400) for an action it refuses.
 */
export function opsCommand(action, { free = false } = {}) {
  return get(`ops/command?action=${encodeURIComponent(JSON.stringify(action))}${free ? '&free=true' : ''}`);
}

/** The jobs this server holds, newest first, and its limit (`GET /api/jobs`). */
export function listJobs() {
  return get('jobs');
}

/** A job's log from byte `from` on (`GET /api/jobs/{id}/log?from=N`). */
export function jobLog(id, from = 0) {
  return get(`jobs/${encodeURIComponent(id)}/log?from=${Math.max(0, Math.floor(from))}`);
}

/** Starts the job `action` describes (`POST /api/jobs`); resolves to the new job. */
export async function startJob(action) {
  const reply = await postJson('jobs', { action });

  return reply?.job ?? null;
}

/** Asks job `id` to `cancel`, `pause` or `resume`; resolves to the job as it now stands. */
export async function askJob(id, ask) {
  const reply = await postJson(`jobs/${encodeURIComponent(id)}/${ask}`);

  return reply?.job ?? null;
}
