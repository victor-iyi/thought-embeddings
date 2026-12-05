// Jobs: what Operate, Sync and Models share. The server's job list kept live from the stream (polling only while the
// stream is down and the page is shown), a job's row with its controls, and its log tail, read from the server as the
// stream announces where the log now ends, bounded in the page. Launching lives in `launch.js`.

import { askJob, jobLog, listJobs } from '../api.js';
import { jobStateChip } from './chips.js';
import { button, duration, el, iconSummary } from './dom.js';
import { commandBox, commandOf, confirmDialog, controlOn, refusal } from './launch.js';

/** The most characters of one job's log the page holds; older text is cut at a line break. */
export const LOG_KEEP = 64 * 1024;

/** The most job rows one list shows. */
export const JOBS_SHOWN = 40;

/** How often the job list and an open log are read while the stream is down. */
const POLL_MS = 3000;

/** The states of a job that has not ended. */
export const LIVE = new Set(['queued', 'running', 'paused']);

/** `bytes` in KiB or MiB, as a job row shows the size of its log. */
function logSize(bytes) {
  return bytes < 1 << 20 ? `${Math.ceil(bytes / 1024)} KiB` : `${(bytes / (1 << 20)).toFixed(1)} MiB`;
}

/** How far along a job in `state` is: waiting, under way, or ended. */
function stage(state) {
  return state === 'queued' ? 0 : LIVE.has(state) ? 1 : 2;
}

/**
 * The server's jobs, kept current: one read, then the stream's `jobs` messages; while the stream is down and the page
 * is shown it reads them again every few seconds. Events: `change` (the list in `jobs`). `onLog(id, fn)` hands `fn`
 * the end of job `id`'s log each time the stream announces it, and returns the function that stops it.
 */
export class JobFeed extends EventTarget {
  constructor(context) {
    super();
    this.context = context;
    this.jobs = [];
    this.limit = null;
    this.error = null;
    this.timer = null;
    this.logs = new Map();
    this.stops = [];
    this.schedule = this.schedule.bind(this);
  }

  /** Starts listening and reads the list once. */
  start() {
    const stream = this.context.stream;

    const jobs = (event) => this.take(event.detail);
    const logged = (event) => this.logs.get(event.detail?.id)?.forEach((fn) => fn(event.detail.to));
    // A stream that opens again may have missed messages: read the list once more.
    const reopened = (event) => event.detail === 'open' && this.read();

    stream.addEventListener('jobs', jobs);
    stream.addEventListener('job-log', logged);
    stream.addEventListener('status', reopened);
    stream.addEventListener('status', this.schedule);
    document.addEventListener('visibilitychange', this.schedule);
    this.stops.push(() => {
      stream.removeEventListener('jobs', jobs);
      stream.removeEventListener('job-log', logged);
      stream.removeEventListener('status', reopened);
      stream.removeEventListener('status', this.schedule);
      document.removeEventListener('visibilitychange', this.schedule);
    });

    this.read();
    this.schedule();

    return this;
  }

  /** Whether the stream carries jobs now; when it does not, logs and the list are read on a timer. */
  get live() {
    return this.context.stream.status === 'open';
  }

  /** Reads the list from the server. */
  async read() {
    try {
      this.take(await listJobs());
      this.error = null;
    } catch (error) {
      this.error = error;
      this.dispatchEvent(new CustomEvent('change'));
    }
  }

  /** A `jobs` message or answer: the whole list, newest first. */
  take(message) {
    if (!message || !Array.isArray(message.jobs)) {
      return;
    }

    this.jobs = message.jobs;
    this.limit = message.limit ?? this.limit;
    this.dispatchEvent(new CustomEvent('change'));
  }

  /**
   * Adds or replaces one job (a start's or a request's answer) ahead of the stream's message. A quick job can end and
   * be announced by the stream before the answer that started it arrives, so an answer never moves a job back.
   */
  put(job) {
    if (!job?.id) {
      return;
    }

    const known = this.find(job.id);

    if (known && stage(known.state) > stage(job.state)) {
      return;
    }

    const rest = this.jobs.filter((other) => other.id !== job.id);
    this.jobs = [job, ...rest].sort((a, b) => (b.started_unix_ms || Infinity) - (a.started_unix_ms || Infinity) || String(b.id).localeCompare(String(a.id), 'en', { numeric: true }));
    this.dispatchEvent(new CustomEvent('change'));
  }

  /** The job `id`, or `undefined`. */
  find(id) {
    return this.jobs.find((job) => job.id === id);
  }

  /** Polls while the stream is down and the page is shown, and only then. */
  schedule() {
    const wanted = !this.live && !document.hidden;

    if (wanted && !this.timer) {
      this.timer = setInterval(() => this.read(), POLL_MS);
    } else if (!wanted && this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
  }

  /** Hands `fn` each new end of job `id`'s log; returns the function that stops it. */
  onLog(id, fn) {
    const set = this.logs.get(id) ?? new Set();
    set.add(fn);
    this.logs.set(id, set);

    return () => {
      set.delete(fn);

      if (set.size === 0) {
        this.logs.delete(id);
      }
    };
  }

  /** Stops listening and polling. */
  stop() {
    this.stops.forEach((stop) => stop());
    this.stops = [];
    clearInterval(this.timer);
    this.timer = null;
    this.logs.clear();
  }
}

/**
 * A job's log as it grows: read once, then read on from the newest byte held each time the stream announces a new end
 * (or on a timer while the stream is down), at most {@link LOG_KEEP} characters held, scrolled to the end unless the
 * reader scrolled up.
 */
export class LogTail {
  constructor(feed, id) {
    this.feed = feed;
    this.id = id;
    this.next = 0;
    this.length = 0;
    this.reading = false;
    this.wanted = 0;
    this.timer = null;
    this.note = el('p', { class: 'muted small', hidden: true });
    this.pre = el('pre', { class: 'job-log logbox', tabindex: 0, 'aria-label': `Log of job ${id}`, 'aria-live': 'off' });
    this.node = el('div', { class: 'job-log-box' }, this.note, this.pre);
    this.stopLog = feed.onLog(id, (to) => this.take(to));
    this.tick = this.tick.bind(this);
    feed.addEventListener('change', this.tick);
    document.addEventListener('visibilitychange', this.tick);
    this.read();
    this.tick();
  }

  /** Reads the log from the newest byte held, and on while the stream announced more than one read brought. */
  async read() {
    if (this.reading) {
      return;
    }

    this.reading = true;

    try {
      do {
        const reply = await jobLog(this.id, this.next);

        if (reply.dropped_before > this.next) {
          this.note.hidden = false;
          this.note.textContent = `The first ${reply.dropped_before.toLocaleString('en-GB')} bytes of this log are no longer held.`;
        }

        if (reply.to <= this.next) {
          break;
        }

        this.append(reply.text ?? '');
        this.next = reply.to;
      } while (this.wanted > this.next);
    } catch (error) {
      this.note.hidden = false;
      this.note.textContent = `The log could not be read: ${error?.message ?? error}`;
    } finally {
      this.reading = false;
    }
  }

  /** The stream says the log now ends at byte `to`: what is not held yet is read. */
  take(to) {
    this.wanted = Math.max(this.wanted, to ?? 0);

    if (this.wanted > this.next) {
      this.read();
    }
  }

  /** Adds `text` at the end, keeping the view at the end if it was there, and cuts the oldest text past the bound. */
  append(text) {
    if (!text) {
      return;
    }

    const pre = this.pre;
    const stick = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 24;

    pre.append(text);
    this.length += text.length;

    // Cut in one go once the text is half again over the bound, so most appends touch one node.
    if (this.length > LOG_KEEP * 1.5) {
      const kept = pre.textContent.slice(-LOG_KEEP);
      const cut = kept.indexOf('\n');
      pre.textContent = cut >= 0 ? kept.slice(cut + 1) : kept;
      this.length = pre.textContent.length;
      this.note.hidden = false;
      this.note.textContent = `Showing the last ${Math.round(LOG_KEEP / 1024)} KiB of this log.`;
    }

    if (stick) {
      pre.scrollTop = pre.scrollHeight;
    }
  }

  /** Reads on a timer while the stream is down, the job lives and the page is shown; reads the end once a job ends. */
  tick() {
    const job = this.feed.find(this.id);
    const live = job ? LIVE.has(job.state) : false;
    const wanted = live && !this.feed.live && !document.hidden;

    if (job && !live && !this.ended) {
      this.ended = true;
      this.read();
    }

    if (wanted && !this.timer) {
      this.timer = setInterval(() => this.read(), POLL_MS);
    } else if (!wanted && this.timer) {
      clearInterval(this.timer);
      this.timer = null;
    }
  }

  /** Stops reading. */
  stop() {
    this.stopLog();
    this.feed.removeEventListener('change', this.tick);
    document.removeEventListener('visibilitychange', this.tick);
    clearInterval(this.timer);
    this.timer = null;
  }
}

/**
 * How long a job has run, its time paused left out, or that it waits, in words. `paused_ms` counts the pause up to
 * `received`, when the server sent it: a pause still on goes on growing until `now`, so the time stands still.
 */
function elapsed(job, received, now = Date.now()) {
  if (!job.started_unix_ms) {
    return job.state === 'queued' ? 'waiting' : '';
  }

  const paused = (job.paused_ms ?? 0) + (job.state === 'paused' ? Math.max(0, now - received) : 0);

  return duration(Math.max(0, (job.ended_unix_ms ?? now) - job.started_unix_ms - paused) / 1000);
}

/** The requests a job's state allows, with their words and glyphs. */
const ASKS = {
  pause: { label: 'Pause', glyph: 'pause', when: ['running'] },
  resume: { label: 'Resume', glyph: 'play', when: ['paused'] },
  cancel: { label: 'Stop', glyph: 'stop', when: ['queued', 'running', 'paused'] },
};

/** One job as a row: state, label, time, its process and log size, its run, its controls, and its log behind a disclosure. */
export class JobRow {
  constructor(feed, job, { open = false } = {}) {
    this.feed = feed;
    this.id = job.id;
    this.tail = null;
    this.state = el('span');
    this.label = el('span', { class: 'job-label' });
    this.time = el('span', { class: 'job-time muted small num' });
    this.facts = el('span', { class: 'muted small num' });
    this.run = el('span', { class: 'job-run' });
    this.actions = el('span', { class: 'job-actions row' });
    this.message = el('span', { class: 'job-message small', role: 'status', 'aria-live': 'polite' });
    this.command = commandBox('Command');
    this.details = el('details', { class: 'job-details' }, iconSummary('terminal', 'Log'));
    this.details.addEventListener('toggle', () => this.showLog(this.details.open));
    this.node = el(
      'li',
      { class: 'job-row', dataset: { job: job.id } },
      el('div', { class: 'job-head' }, this.state, this.label, this.time, this.facts, this.run, this.actions),
      this.message,
      this.details,
    );
    this.update(job);
    this.details.open = open;
  }

  /** Draws `job` as it now stands. */
  update(job) {
    const changed = this.job?.state !== job.state || this.job?.run !== job.run || this.job?.label !== job.label || this.job?.pid !== job.pid;
    this.job = job;
    this.received = Date.now();
    this.node.dataset.state = job.state;
    this.facts.textContent = [job.pid ? `pid ${job.pid}` : '', job.log_bytes ? `log ${logSize(job.log_bytes)}` : ''].filter(Boolean).join(' · ');
    this.tick();

    if (!changed) {
      return;
    }

    const command = job.argv ? commandOf(job.argv) : '—';
    this.state.replaceChildren(jobStateChip(job.state));
    this.label.textContent = job.label ?? job.kind;
    this.label.title = command;
    this.run.replaceChildren(job.run ? el('a', { href: `#/run/${encodeURIComponent(job.run)}`, text: 'Open run' }) : '');
    this.command.set([command]);

    const on = controlOn(this.feed.context);
    this.actions.replaceChildren(
      ...(on
        ? Object.entries(ASKS)
            .filter(([, ask]) => ask.when.includes(job.state))
            .map(([name, ask]) => button(ask.label, { small: true, icon: ask.glyph, class: name === 'cancel' ? 'danger-quiet' : null, onclick: (event) => this.ask(name, event.currentTarget) }))
        : []),
    );

    if (job.state === 'failed' && job.exit_code !== null && job.exit_code !== undefined) {
      this.message.textContent = `Exited with code ${job.exit_code}.`;
      this.message.dataset.tone = 'error';
    }
  }

  /** Rewrites the elapsed time. */
  tick(now = Date.now()) {
    this.time.textContent = elapsed(this.job, this.received, now);
  }

  /** Sends `ask` for this job; a training stop asks first. */
  async ask(name, target) {
    const job = this.job;

    if (name === 'cancel') {
      const training = job.group === 'train';
      const sure = await confirmDialog({
        title: training ? 'Stop this training run?' : 'Stop this job?',
        body: training
          ? `${job.label}. The trainer keeps its last state, so \`the train resume\` can carry it on later.`
          : `${job.label}. The process is ended; work it finished stays in the store.`,
        ok: 'Stop',
        danger: true,
      });

      if (!sure) {
        return;
      }
    }

    target.disabled = true;
    this.message.dataset.tone = '';
    this.message.textContent = `Asking to ${ASKS[name].label.toLowerCase()}…`;

    try {
      const next = await askJob(job.id, name);
      this.message.textContent = '';
      this.feed.put(next);
    } catch (error) {
      this.message.dataset.tone = 'error';
      this.message.textContent = refusal(error);
      target.disabled = false;
    }
  }

  /** Opens or closes the log tail; a closed log reads nothing. */
  showLog(open) {
    if (open && !this.tail) {
      this.tail = new LogTail(this.feed, this.id);
      this.details.append(this.tail.node, this.command.node);
    } else if (!open && this.tail) {
      this.tail.stop();
      this.tail.node.remove();
      this.tail = null;
    }
  }

  /** Stops the log. */
  stop() {
    this.tail?.stop();
    this.tail = null;
  }
}

/**
 * The feed's jobs that `filter` keeps, as rows, newest first and at most {@link JOBS_SHOWN}; elapsed times move once a
 * second while a job lives and the page is shown. `open(id)` opens a job's log.
 */
export function jobList(feed, { filter = () => true, empty = 'No jobs yet.', label = 'Jobs' } = {}) {
  const rows = new Map();
  const list = el('ul', { class: 'jobs', 'aria-label': label });
  const none = el('p', { class: 'muted', text: empty });
  const error = el('p', { class: 'ops-status', dataset: { tone: 'error' }, hidden: true });
  const node = el('div', { class: 'jobs-box' }, error, none, list);
  const opening = new Set();
  let timer = null;

  const tick = () => {
    const now = Date.now();
    rows.forEach((row) => row.tick(now));
  };

  const clock = () => {
    const wanted = !document.hidden && [...rows.values()].some((row) => LIVE.has(row.job.state));

    if (wanted && !timer) {
      timer = setInterval(tick, 1000);
    } else if (!wanted && timer) {
      clearInterval(timer);
      timer = null;
    }
  };

  const draw = () => {
    const shown = feed.jobs.filter(filter).slice(0, JOBS_SHOWN);
    const keep = new Set(shown.map((job) => job.id));

    for (const [id, row] of rows) {
      if (!keep.has(id)) {
        row.stop();
        row.node.remove();
        rows.delete(id);
      }
    }

    shown.forEach((job, index) => {
      let row = rows.get(job.id);

      if (row) {
        row.update(job);
      } else {
        row = new JobRow(feed, job, { open: opening.delete(job.id) });
        rows.set(job.id, row);
      }

      if (list.children[index] !== row.node) {
        list.insertBefore(row.node, list.children[index] ?? null);
      }
    });

    none.hidden = shown.length > 0;
    error.hidden = !feed.error;
    error.textContent = feed.error ? `The job list could not be read: ${refusal(feed.error)}` : '';
    clock();
  };

  feed.addEventListener('change', draw);
  document.addEventListener('visibilitychange', clock);
  draw();

  return {
    node,
    open(id) {
      const row = rows.get(id);

      if (row) {
        row.details.open = true;
      } else {
        opening.add(id);
      }
    },
    unmount() {
      feed.removeEventListener('change', draw);
      document.removeEventListener('visibilitychange', clock);
      clearInterval(timer);
      rows.forEach((row) => row.stop());
      rows.clear();
    },
  };
}

/** Calls `fn` when a job `filter` keeps, seen live on this page, ends; returns the function that stops it. */
export function onJobsEnded(feed, filter, fn) {
  const seen = new Set();
  const watch = () => {
    let ended = false;

    for (const job of feed.jobs) {
      if (!filter(job)) {
        continue;
      }

      if (LIVE.has(job.state)) {
        seen.add(job.id);
      } else if (seen.delete(job.id)) {
        ended = true;
      }
    }

    if (ended) {
      fn();
    }
  };

  feed.addEventListener('change', watch);
  watch();

  return () => feed.removeEventListener('change', watch);
}
