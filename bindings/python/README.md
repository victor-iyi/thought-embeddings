# zte (Python)

The Python API of [zte-rs](../../README.md). The Rust crates do the work; this package is a thin, typed layer over
them, so the Python API and the `zte-rs` command line never diverge.

```sh
uv sync          # builds the extension with maturin (Python 3.14+)
uv run python -m pytest
```

```python
import tempfile

from zte import Store, StoreError, crates

store = Store(tempfile.mkdtemp())  # a scratch store; Store() opens the real one
key, outcome = store.put_bytes('demo.note', 'note.txt', b'hello')  # 'created' the first time, then 'hit'
print(store.status())
print(crates())  # where every crate stands against the implementation plan
```

`zte.Store()` with no root opens the store `zte-rs` uses, from any folder: `$ZTE_STORE` (absolute), else
`res/store` in the enclosing checkout, else `zte-rs/store` in the user's data directory. A remote tier is always
passed explicitly. Store failures raise `StoreError`.

The distribution is `zte-rs` and the import name is `zte`. `status()` and `crates()` return typed objects
(`StoreStatus`, `CrateStatus`). [`examples/`](examples/README.md) has runnable walkthroughs of the store, the remote
tier, pins and errors.

Calls that touch the disk release the interpreter, and the module is marked safe for free-threaded Python. In
phase 0 the package exposes the store; each later phase adds its crate's API here.

## Layout and stubs

```text
src/lib.rs             the extension module `zte.zte` (PyO3)
python/zte/__init__.py re-exports it, so users write `from zte import Store`
python/zte/zte.pyi     its type stub: generated, never edited by hand
tools/stub-gen         writes the stub from the built extension
```

PyO3's `experimental-inspect` feature records every class, function, signature and docstring in the built library, and
`tools/stub-gen` reads them back (with `pyo3-introspection`) into `python/zte/zte.pyi`, formatted by ruff. Types and
docs therefore live once, in the Rust source. After changing the Rust API, regenerate and commit the stub:

```sh
uv run cargo run -p zte-stub-gen            # rewrite python/zte/*.pyi
uv run cargo run -p zte-stub-gen -- --check # what scripts/check.sh runs: fail if the stub is stale
```

A new export must be listed in `__init__.py` too. A Python type PyO3 cannot infer goes in the signature as text, for
example `#[pyo3(signature = (key) -> "typing.Literal['hashed', 'stamped']")]`.
