// The snapshot's side of the page. A snapshot is the dashboard's own page with the answers of the API inlined in one JSON
// block; `inlined()` finds that block and `find(path)` answers a request from it, so every page runs unchanged with no
// server. On a server the block is absent and `inlined()` is `null`. A request the block does not hold is not guessed:
// the caller is told it is not in the snapshot.

/** The `id` of the block that holds the answers. */
const BLOCK = 'the-snapshot';

/** What the page holds once it has read the block: `null` until read, `false` when there is none. */
let held = null;

/** The path segment that names a run or an artifact, per endpoint. */
const KEYED = new Set(['runs', 'artifacts']);

/** The query parameters whose values are run keys, separated by commas. */
const RUN_PARAMS = new Set(['runs', 'a', 'b']);

/** `path` in one spelling: segments and values decoded then encoded, parameters sorted, a run named by its full key. */
function canonical(path, known) {
  const [target, query = ''] = path.replace(/^\/+/, '').split('?');
  const parts = target.split('/').map((part) => decodeURIComponent(part));
  const resolve = (set) => (id) => {
    if (set.has(id)) {
      return id;
    }

    const matches = [...set].filter((key) => key.startsWith(id));

    return id.length >= 8 && matches.length === 1 ? matches[0] : id;
  };

  if (KEYED.has(parts[0]) && parts[1]) {
    parts[1] = resolve(known[parts[0]])(parts[1]);
  }

  const pairs = [...new URLSearchParams(query)].map(([name, value]) => [name, RUN_PARAMS.has(name) ? value.split(',').map(resolve(known.runs)).join(',') : value]);
  pairs.sort(([a, x], [b, y]) => (a === b ? (x < y ? -1 : x > y ? 1 : 0) : a < b ? -1 : 1));

  const text = pairs.map(([name, value]) => `${encodeURIComponent(name)}=${encodeURIComponent(value)}`).join('&');

  return `${parts.map(encodeURIComponent).join('/')}${text ? `?${text}` : ''}`;
}

/** Reads the block: the answers by their canonical path, and the keys they name. */
function read() {
  const block = document.getElementById(BLOCK);

  if (!block) {
    return false;
  }

  const data = JSON.parse(block.textContent);
  const known = { runs: new Set(), artifacts: new Set() };

  for (const answer of data.answers) {
    const [kind, key] = answer.path.split('?')[0].split('/');

    if (KEYED.has(kind) && key && /^[0-9a-f]{64}$/.test(key)) {
      known[kind].add(key);
    }
  }

  const answers = new Map(data.answers.map((answer) => [canonical(answer.path, known), answer]));

  return {
    data,
    /** The answer to `path`: `{ status, body }` as the server sent it, or `null` when the snapshot does not hold it. */
    find(path) {
      const answer = answers.get(canonical(path, known));

      return answer ? { status: answer.status, body: structuredClone(answer.body) } : null;
    },
  };
}

/** The snapshot this page holds, or `null` when it is served. */
export function inlined() {
  if (held === null) {
    held = read();
  }

  return held || null;
}

/** Links that point at the server or at files a snapshot does not carry, written as plain text. */
function neutralise(root) {
  for (const link of root.querySelectorAll('a[href^="/api/"], a[href$="kit.html"]')) {
    const text = document.createElement('span');
    text.className = 'muted';
    text.textContent = link.textContent;
    text.title = 'not in a snapshot';
    link.replaceWith(text);
  }
}

/** Tells the viewer what this page is, and keeps links to the server out of it. */
function mark() {
  const snapshot = inlined();

  if (!snapshot) {
    return;
  }

  const runs = snapshot.data.selection?.runs?.length ?? 0;
  const when = new Date(snapshot.data.taken_unix_ms).toLocaleString();
  const note = document.createElement('div');
  note.className = 'banner';
  note.setAttribute('role', 'note');
  note.textContent = `Snapshot of ${runs} run${runs === 1 ? '' : 's'}, taken ${when}. It is read-only and does not update; a page shows what the snapshot holds and says so where it does not.`;
  document.body.prepend(note);

  neutralise(document.body);
  new MutationObserver(() => neutralise(document.body)).observe(document.body, { childList: true, subtree: true });
}

if (typeof document !== 'undefined') {
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', mark, { once: true });
  } else {
    mark();
  }
}
