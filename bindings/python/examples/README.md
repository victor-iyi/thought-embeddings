# Examples

Short, self-contained scripts using the `thought_embeddings` API. Run from `bindings/python` after `uv sync`; every
script takes `--help`.

Each works in a temporary store, deleted on exit, unless you pass `--root DIR` (`verify_parity.py --real` uses the
default store, so its build is kept). `tests/test_examples.py` runs them all, so they stay in step with the API.

## Every script

One folder per area. Each script runs with no arguments from `bindings/python`: `uv run python examples/<folder>/<script>`.

### `host/`: The build and the machine

| Script | What it shows | Optional arguments |
| --- | --- | --- |
| `crate_status.py` | the version, and where every crate stands | none |
| `devices.py` | which devices this build can open, how a device is named, what a refused name says | `--device NAME` |

### `store/`: The store

| Script | What it shows | Optional arguments |
| --- | --- | --- |
| `pins_and_errors.py` | pin an artifact by name; the `StoreError` each refused call raises | `--root DIR` |
| `remote_tier.py` | two stores share a remote tier: the second fetches, it does not recompute | `--root DIR` |
| `store_basics.py` | put bytes, `created` then `hit` for one recipe, read, verify, pin, count | `--root DIR` |

### `data/`: Datasets and THE-IR

| Script | What it shows | Optional arguments |
| --- | --- | --- |
| `ingest_corpus.py` | build ZuCo 1.0 once (a rerun hits), read its L2 EEG without copying | `--corpus DIR --root DIR` |
| `probe_mat.py` | one MAT v5 file's header, variables and field paths; v7.3 is refused | `<file.mat> --paths N` |
| `read_ir.py` | any dataset as THE-IR: card, capabilities, streams, epochs, texts | `--dataset ID --source DIR` |
| `sentence_eeg.py` | one sentence: its text, its signal, each word's fixation samples | `--real --dataset ID` |
| `verify_parity.py` | the parity check per file, and the verdict, as `the ingest verify` does it | `--real --dataset ID` |

### `evaluation/`: Batches and scoring

| Script | What it shows | Optional arguments |
| --- | --- | --- |
| `train_batches.py` | a frame in one fold, a z-score and an alignment, batches as NumPy views | none |
| `verdict_scorecard.py` | an `.npz` of embeddings scored: interval, chance, basis and floors, LOSO | `--noise X --resamples N` |

### `training/`: Models and training

| Script | What it shows | Optional arguments |
| --- | --- | --- |
| `encoder_cost.py` | a recipe's parameters module by module and a batch's multiply-adds, from closed forms | none |
| `obtain_together.py` | `the.aio.obtain` awaited on the demo workspace: models obtained in one call, nothing downloaded | none |
| `swap_a_part.py` | one recipe field swapped (`loss.band`): a second run with its own key, both started at once and awaited together | none |
| `text_targets.py` | text targets of a demo dataset: built once, found after, a text embedded by hand | none |
| `train_scratch.py` | a recipe outside the catalogue trained on one fold, its held-out score printed with its basis | `--held-out S` |
| `weight_formats.py` | the weight containers as data, a safetensors file inspected and read back as arrays | none |

### `runs/`: Runs and the dashboard

| Script | What it shows | Optional arguments |
| --- | --- | --- |
| `await_a_run.py` | a run started without waiting, its first events followed with `async for`, then `await run` | `--lines N` |
| `dashboard_snapshot.py` | the dashboard served from Python and stopped, and a plan's snapshot as one offline HTML file | `--serve`, `--out FILE` |
| `log_to_tensorboard.py` | a run's events written as a TensorBoard event file, CSV and JSON from the store | `--out DIR` |
| `read_a_run.py` | a finished run read back: listing, events by kind, a curve, validation and held-out cards, lineage | none |
| `watch_a_run.py` | a run started without waiting, its loss followed as it trains, then paused, resumed and stopped | `--lines N` |

The five scripts in `data/` read a small committed ZuCo-shaped dataset unless a flag points them at real data.

## Scoring embeddings

`verdict_scorecard.py` needs no data. It writes a synthetic `.npz` of embeddings, scores one held-out subject and then
every subject, and prints each number with its interval, chance level, basis and floors:

```sh
uv run python examples/evaluation/verdict_scorecard.py --noise 0.8 --resamples 500
```

## On real data

By default the scripts that read a dataset use the two-file synthetic fixture in `tests/fixtures`. Point them at the
real data (`res/data/<id>` or `$THE_DATA/<id>`; `the ingest fetch --dataset <id>` downloads it) to keep the store:

```sh
# ZuCo 1.0 extract: about a minute the first time, store hits after
uv run python examples/data/ingest_corpus.py --corpus "$THE_DATA/zuco1" --root /path/to/store --jobs 8

# any dataset by id
uv run python examples/data/read_ir.py --dataset zuco1 --source "$THE_DATA/zuco1" --root /path/to/store

# one sentence of the pinned build: its text, its EEG, each word's fixation EEG
uv run python examples/data/sentence_eeg.py --real --dataset zuco1 --recording 0 --sentence 0

# one source file's schema (MAT v5; a v7.3 file is recognised and refused)
uv run python examples/data/probe_mat.py "$THE_DATA/zuco1/Matlab files/resultsZAB_NR.mat" --paths 40

# every unit against the reference digests in res/parity/<id> (or $THE_PARITY/<id>), in the default store
uv run python examples/data/verify_parity.py --real --dataset zuco1 --jobs 8
```

Ctrl-C during a build stops within a sentence; finished files stay, and a rerun parses only the rest.
