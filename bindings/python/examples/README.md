# Examples

Short scripts that show the `zte` Python API in use. Run them from `bindings/python` after `uv sync`:

```sh
uv run python examples/store_basics.py
```

| Script               | Shows                                                                                                                                                                                                                    |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `store_basics.py`    | Put bytes, get the same key back for the same recipe (`created`, then `hit`), read, verify, list, status. `--root DIR` keeps the store                                                                                   |
| `remote_tier.py`     | Two stores sharing a remote directory: the second `fetched`s what the first produced instead of recomputing it                                                                                                           |
| `pins_and_errors.py` | Pinning artifacts against garbage collection, and the `StoreError` raised for each kind of refusal                                                                                                                       |
| `ingest_corpus.py`   | Parse a ZuCo corpus into the store once (the test fixture by default, `--corpus` for the real one), see the rerun hit, read sentence and segment EEG as read-only memory maps, with Rust progress forwarded to `logging` |
| `crate_status.py`    | The version and where every crate stands against the implementation plan                                                                                                                                                 |

Every example works in a temporary directory and never writes to your real store. Each one is self-contained, so you
can copy it out. `tests/test_examples.py` runs them all, so they stay in step with the API.
