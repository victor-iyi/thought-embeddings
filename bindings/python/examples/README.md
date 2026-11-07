# Examples

Short, self-contained scripts using the `thought_embeddings` API. Run from `bindings/python` after `uv sync`; every
script takes `--help`.

| Script               | Shows                                                                                   | Run                                        |
| -------------------- | --------------------------------------------------------------------------------------- | ------------------------------------------ |
| `store_basics.py`    | put, `created` then `hit` for the same recipe, read, verify, list, status               | `uv run python examples/store_basics.py`   |
| `remote_tier.py`     | two stores sharing a remote: the second `fetched`s instead of recomputing               | `uv run python examples/remote_tier.py`    |
| `pins_and_errors.py` | pins against garbage collection, and the `StoreError` for each refusal                  | `uv run python examples/pins_and_errors.py`|
| `ingest_corpus.py`   | build ZuCo 1.0 once, see the rerun hit, read sentence and fixation EEG as memory maps    | `uv run python examples/ingest_corpus.py`  |
| `read_ir.py`         | any dataset as THE-IR: card, capabilities, streams, epochs, a text by content id        | `uv run python examples/read_ir.py`        |
| `crate_status.py`    | the version and where every crate stands                                                | `uv run python examples/crate_status.py`   |

Each works in a temporary store, deleted on exit, unless you pass `--root DIR`. `tests/test_examples.py` runs them
all, so they stay in step with the API.

```mermaid
flowchart LR
  run["run 1"] -- "created" --> store[("store")]
  run2["run 2, same recipe"] -- "hit" --> store
  other["another machine"] -- "fetched" --> remote[("remote tier")]
  store -. push .-> remote
```

## On real data

By default `ingest_corpus.py` and `read_ir.py` use the two-file synthetic fixture (about a second). Point them at the
real data to keep the store:

```sh
# ZuCo 1.0 extract: about a minute the first time, store hits after
uv run python examples/ingest_corpus.py --corpus "$THE_DATA/zuco1" --root /path/to/store --jobs 8

# any dataset by id
uv run python examples/read_ir.py --dataset zuco1 --source "$THE_DATA/zuco1" --root /path/to/store
```

Ctrl-C during a build stops within a sentence; finished files stay, and a rerun parses only the rest.
