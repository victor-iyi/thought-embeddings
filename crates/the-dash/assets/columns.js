// Typed-array columns per run and metric: what the curves draw. A column is filled from a series reply (each point
// with its source) and grown in place by the stream's `scalars` lines; a line already held, by `seq`, is skipped. The
// points whose work a later attempt did again are kept apart, in the column's `lost`, each with the attempt that wrote
// it: they never join the line that counts. Every column and the set of runs are bounded, so a page left open for days
// holds a fixed amount.

/** The most points one column holds; past it, every other older point is dropped and the newest kept. */
export const MAX_POINTS = 8192;

/** The most runs whose columns a tab keeps; the one read longest ago goes first. */
export const MAX_RUNS = 32;

/** The first allocation of a column. */
const FIRST_CAPACITY = 256;

/**
 * One metric's points: x, y (`NaN` where the value is unknown), and each point's source; `lost` is `null`, or a column
 * of the points done again later, each with its attempt in `attempts`.
 */
export class Column {
  constructor() {
    this.x = new Float64Array(FIRST_CAPACITY);
    this.y = new Float64Array(FIRST_CAPACITY);
    this.sources = [];
    this.attempts = [];
    this.length = 0;
    this.lost = null;
  }

  /** Appends a point; `y` of `null` is kept as unknown, and `attempt` only where it is given. */
  push(x, y, source, attempt) {
    if (this.length === this.x.length) {
      if (this.length >= MAX_POINTS) {
        this.thin();
      } else {
        this.grow(Math.min(MAX_POINTS, this.length * 2));
      }
    }

    this.x[this.length] = x;
    this.y[this.length] = typeof y === 'number' ? y : Number.NaN;
    this.sources[this.length] = source;

    if (attempt !== undefined) {
      this.attempts[this.length] = attempt;
    }

    this.length += 1;
  }

  /** Appends a point whose work a later attempt did again, kept apart from the points that count. */
  pushLost(x, y, source, attempt) {
    this.lost ??= new Column();
    this.lost.push(x, y, source, attempt ?? 0);
  }

  /** Moves the points into arrays of `capacity`. */
  grow(capacity) {
    const x = new Float64Array(capacity);
    const y = new Float64Array(capacity);
    x.set(this.x.subarray(0, this.length));
    y.set(this.y.subarray(0, this.length));
    this.x = x;
    this.y = y;
  }

  /** Halves the points, keeping every other one from the start and always the newest. */
  thin() {
    const attempts = this.attempts.length > 0;
    let kept = 0;

    for (let index = 0; index < this.length; index += 1) {
      if (index % 2 === 0 || index === this.length - 1) {
        this.x[kept] = this.x[index];
        this.y[kept] = this.y[index];
        this.sources[kept] = this.sources[index];
        kept += 1;

        if (attempts) {
          this.attempts[kept - 1] = this.attempts[index];
        }
      }
    }

    this.sources.length = kept;
    this.attempts.length = attempts ? kept : 0;
    this.length = kept;
  }

  /** The newest point's value, or `null`. */
  last() {
    return this.length > 0 && Number.isFinite(this.y[this.length - 1]) ? this.y[this.length - 1] : null;
  }
}

/**
 * The columns of one run, by metric name, the newest `seq` they hold, and the names `filled` from a series reply: only
 * those hold the run's whole history. The stream's points for a name not yet filled wait apart, in `waiting`, for the
 * fill that may be on its way.
 */
export class RunColumns {
  constructor(run) {
    this.run = run;
    this.columns = new Map();
    this.filled = new Set();
    this.waiting = new Map();
    this.seq = -1;
  }

  /** The column of `name`, made empty when absent. */
  column(name) {
    if (!this.columns.has(name)) {
      this.columns.set(name, new Column());
    }

    return this.columns.get(name);
  }

  /**
   * Fills the columns from a series reply (`{ series: { name: [{ x, value, lost, attempt, source }] } }`), replacing
   * what they held; a lost point goes to the column's `lost`. The newest `seq` among the points that count becomes the
   * column set's position: a later attempt numbers its lines from where the last seal left off, so a lost line's `seq`
   * comes again. Points the stream added past the reply's newest `seq`, while the reply was on its way, are kept.
   */
  fill(reply) {
    const series = Object.entries(reply?.series ?? {});
    let newest = -1;

    for (const [, points] of series) {
      for (const point of points) {
        if (point?.source && !point.lost) {
          newest = Math.max(newest, point.source.seq ?? -1);
        }
      }
    }

    for (const [name, points] of series) {
      const column = new Column();

      for (const point of points) {
        if (!point?.source) {
          continue;
        }

        if (point.lost) {
          column.pushLost(point.x, point.value, point.source, point.attempt);
          continue;
        }

        column.push(point.x, point.value, point.source);
      }

      const held = this.filled.has(name) ? this.columns.get(name) : this.waiting.get(name);

      for (let index = 0; held && index < held.length; index += 1) {
        if ((held.sources[index]?.seq ?? -1) > newest) {
          column.push(held.x[index], held.y[index], held.sources[index]);
        }
      }

      this.columns.set(name, column);
      this.filled.add(name);
      this.waiting.delete(name);
    }

    this.seq = Math.max(this.seq, newest);
  }

  /**
   * Adds a stream `line` message's `scalars` event (`{ run, seq, source, line }`) on the units axis; returns the names
   * that grew. A line at or before the newest `seq` held is skipped, so a reconnect never adds a point twice. A name not
   * yet filled does not grow: its points wait for the fill, since points from the moment the page opened would read as
   * the whole run.
   */
  add(message) {
    const line = message?.line;

    if (!line || line.k !== 'scalars' || !message.source || message.seq <= this.seq) {
      return [];
    }

    this.seq = message.seq;
    const grown = [];

    for (const [name, value] of Object.entries(line.v ?? {})) {
      if (this.filled.has(name)) {
        this.column(name).push(line.u, value, message.source);
        grown.push(name);
      } else {
        if (!this.waiting.has(name)) {
          this.waiting.set(name, new Column());
        }

        this.waiting.get(name).push(line.u, value, message.source);
      }
    }

    return grown;
  }
}

/** The columns of the runs a tab shows, at most {@link MAX_RUNS}, the one read longest ago dropped first. */
export class ColumnStore {
  constructor(limit = MAX_RUNS) {
    this.limit = limit;
    this.runs = new Map();
  }

  /** The columns of `run`, made empty when absent; reading one makes it the most recent. */
  of(run) {
    let columns = this.runs.get(run);

    if (columns) {
      this.runs.delete(run);
    } else {
      columns = new RunColumns(run);
    }

    this.runs.set(run, columns);

    while (this.runs.size > this.limit) {
      this.runs.delete(this.runs.keys().next().value);
    }

    return columns;
  }

  /** Lets `run`'s columns go: the next reader of them asks the server again. */
  drop(run) {
    this.runs.delete(run);
  }

  /** Whether `run`'s columns are held, without touching their order. */
  has(run) {
    return this.runs.has(run);
  }

  /** Adds a stream `line` message to its run's columns when they are held; returns the names that grew. */
  add(message) {
    const columns = this.runs.get(message?.run);

    return columns ? columns.add(message) : [];
  }
}
