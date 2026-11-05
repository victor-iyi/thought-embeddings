# zte_rs (Python)

The Python API of [zte-rs](../../README.md). The Rust crates do the work; this package is a thin, typed layer over
them, so the Python API and the `zte-rs` command line never diverge.

```sh
uv sync          # builds the extension with maturin (Python 3.14+)
uv run pytest
```

```python
import zte_rs

store = zte_rs.Store('res/store')
key, outcome = store.put_bytes('demo.note', 'note.txt', b'hello')  # 'created' the first time, then 'hit'
print(store.status())
print(zte_rs.crates())  # where every crate stands against the implementation plan
```

Calls that touch the disk release the interpreter, and the module is marked safe for free-threaded Python. In
phase 0 the package exposes the store; each later phase adds its crate's API here.
