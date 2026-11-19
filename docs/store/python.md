# The store from Python

`the.Store` opens the same store the command line does. This page lists its calls and what `verify_many` returns.

```python
import tempfile

from the import Store, crates

store = Store(tempfile.mkdtemp())  # scratch store; Store() opens the real one
key, outcome = store.put_bytes('demo.note', 'note.txt', b'hello')  # 'created', then 'hit'
print(store.status())
print(crates())  # where every crate stands
```

`Store()` finds its root the way the command line does: an absolute `$THE_STORE`, else `res/store` in the workspace.
The workspace is found from the working directory or from the package itself. Outside a workspace you must pass a
root.

`Store(root, remote=dir)` attaches a directory as a remote tier. An artifact missing locally is then fetched from it
instead of being made again. `Store()` attaches none.

## The calls

| Call                       | Gives                                                                    |
| -------------------------- | ------------------------------------------------------------------------ |
| `put_bytes(kind, name, b)` | the key, and `'created'`, `'hit'`, `'fetched'` or `'raced'`              |
| `artifact(key)`            | the artifact, verified once: its `kind`, `files`, `dir` and `path(name)` |
| `path(key, name)`          | one file of it; verifies the artifact on every call                      |
| `verify(key)`              | `'stamped'` or `'hashed'`; a mismatch quarantines the artifact           |
| `verify_many(keys)`        | many at once: one `(key, how, error)` per key, past any failure          |
| `pin(name, key)`, `pins()` | names that `the store gc` keeps; Python has no `gc` of its own           |
| `keys()`                   | every artifact, oldest first; reads each manifest                        |
| `fingerprint(path)`        | the BLAKE3 of a file outside the store, cached                           |
| `group_hash(key, prefix)`  | the hash of one group of files, from the manifest alone: no file is read |
| `sweep_staging()`          | removes what interrupted producers left behind                           |
| `status()`, `root`         | counts (artifacts, bytes, pins, quarantine, staging); the store's folder |

## `verify_many`

`verify(key)` raises on the first bad artifact. `verify_many(keys)` checks several at a time and carries on.

```python
for key, how, error in store.verify_many(store.keys()):
    print(key[:8], how or error)
```

- You get one `(key, how, error)` per key, in the order you asked.
- For an artifact that passed, `how` is `'stamped'` or `'hashed'` and `error` is `None`.
- For one that did not, `how` is `None` and `error` says why. A file that does not match quarantines its artifact.
- `force=True` hashes every file, even one whose size and change time are unchanged.
- It runs on a worker thread, so Ctrl-C stops it before the next artifact.

A store opened inside the workspace but outside its `res/` folder raises a `UserWarning`: a store beside the code is
easy to lose track of.

For the rest of the package, see [Python](../guide/python.md). For what the calls do underneath, see
[The store](README.md).
