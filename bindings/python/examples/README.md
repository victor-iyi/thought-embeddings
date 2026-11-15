# Examples

Short, self-contained scripts using the `thought_embeddings` API. Run from `bindings/python` after `uv sync`; every
script takes `--help`.

Every script, with its purpose, the data it reads and its command, is listed once, in
[Examples](../../../docs/guide/examples.md#python). This page adds the real-data commands.

Each works in a temporary store, deleted on exit, unless you pass `--root DIR` (`verify_parity.py --real` uses the
default store, so its build is kept). `tests/test_examples.py` runs them all, so they stay in step with the API.

```mermaid
flowchart LR
  run["run 1"] -- "created" --> store[("store")]
  run2["run 2, same recipe"] -- "hit" --> store
  other["another machine"] -- "fetched" --> remote[("remote tier")]
  store -. "the store push (CLI)" .-> remote
```

## Scoring embeddings

`verdict_scorecard.py` needs no data. It writes a synthetic `.npz` of embeddings, scores one held-out subject and then
every subject, and prints each number with its interval, chance level, basis and floors:

```sh
uv run python examples/verdict_scorecard.py --noise 0.8 --resamples 500
```

## On real data

By default the scripts that read a dataset use the two-file synthetic fixture in `tests/fixtures`. Point them at the
real data (`res/data/<id>` or `$THE_DATA/<id>`; `the ingest fetch --dataset <id>` downloads it) to keep the store:

```sh
# ZuCo 1.0 extract: about a minute the first time, store hits after
uv run python examples/ingest_corpus.py --corpus "$THE_DATA/zuco1" --root /path/to/store --jobs 8

# any dataset by id
uv run python examples/read_ir.py --dataset zuco1 --source "$THE_DATA/zuco1" --root /path/to/store

# one sentence of the pinned build: its text, its EEG, each word's fixation EEG
uv run python examples/sentence_eeg.py --real --dataset zuco1 --recording 0 --sentence 0

# one source file's schema (MAT v5; a v7.3 file is recognised and refused)
uv run python examples/probe_mat.py "$THE_DATA/zuco1/Matlab files/resultsZAB_NR.mat" --paths 40

# every unit against the reference digests in res/parity/<id> (or $THE_PARITY/<id>), in the default store
uv run python examples/verify_parity.py --real --dataset zuco1 --jobs 8
```

Ctrl-C during a build stops within a sentence; finished files stay, and a rerun parses only the rest.
