# The engine from Python

`the.ingest` runs the [ingest engine](README.md) from Python. Its calls do what the `the ingest` commands do, and
give the same answers.

## The calls

| Call                | Does                                                        | Returns                     |
| ------------------- | ----------------------------------------------------------- | --------------------------- |
| `fetch(store, id)`  | downloads the published files: parallel, resumable, checked | a `FetchSummary`            |
| `build(store, id)`  | parses and lowers once; a rerun does no work                | the `ir.Dataset` it pinned  |
| `verify(store, id)` | checks the native parse against an independent reader       | the `SourceIndex` it pinned |
| `source(store, id)` | reads the source index: one `Unit` per recording            | a `SourceIndex`, or `None`  |
| `probe(path)`       | reads a MAT v5 file's schema (a v7.3 file is refused)       | a `Probe`                   |

- The source folder defaults to `$THE_DATA/<id>`, else `res/data/<id>`. The reference folder for `verify` defaults to
  `$THE_PARITY/<id>`, else `res/parity/<id>`.
- `fetch`, `build` and `verify` run on a Rust worker thread, and so do the lookups behind `source` and `ir.dataset`.
  So **Ctrl-C works**: units that were running leave nothing behind, finished units stay, and a rerun does only the
  rest.
- `build` and `verify` return the index they just pinned. They do not read it back from the store.
- `verify` raises `IngestError` if a unit failed, or if a unit has no reference digest. Pass `allow_missing=True` to
  accept a partial check; the dataset then stays unverified. The rule and the message are the engine's, the same as
  `the ingest verify` ([Verify](verify.md)).
- `fetch(..., downloads=n)` and `build(..., fetch=True, downloads=n)` set how many files download at once: at most
  6, which is also the default.
- `fetch` no longer takes `jobs=`: the option is `downloads=`, and the old name raises `TypeError`. (The command
  line still reads `the ingest fetch --jobs` as `--downloads`.)
- `build(..., downloads=n)` without `fetch=True` raises `ValueError`, as `the ingest build --downloads` is refused
  without `--fetch`.

## `FetchSummary`

`fetch` returns a `FetchSummary`. It reads as the sequence of its files (`len`, indexing, iteration).

| Field         | Meaning                                                                                  |
| ------------- | ---------------------------------------------------------------------------------------- |
| `root`        | the source folder                                                                        |
| `files`       | every file the adapter reads, each with `path`, `bytes` and `outcome`                    |
| `downloaded`  | bytes of the files this run completed, the part a resumed file already had included      |
| `transferred` | bytes this run received from the hosts                                                   |
| `leftovers`   | partial downloads (`*.part` and the state beside one) that no fetched file will complete |
| `seconds`     | how long the fetch took                                                                  |

- An `outcome` is `'present'`, `'downloaded'` or `'resumed'`.
- `transferred` is less than `downloaded` when a file was resumed. It is more when a host would not resume and sent
  a file again from its start.
- `leftovers` are paths relative to `root`. They are reported, never removed.
- A rerun that found everything in place shows every outcome `'present'`, `downloaded == 0` and `transferred == 0`.

See [Fetching](fetch.md) for how the download works.

## The native build record

`the.ingest.build` wraps `the.ingest._native.build`, which returns a plain dict of what the run did:

| Key                        | Meaning                                                                        |
| -------------------------- | ------------------------------------------------------------------------------ |
| `dataset`, `key`, `source` | the dataset id, the dataset index's key, the source index's key                |
| `parsed`, `lowered`        | units parsed and lowered by this run                                           |
| `raced`                    | parses and lowerings done twice, because another run published the same first  |
| `nothing_done`             | true when every artifact was already in the store                              |
| `capabilities`, `unmet`    | what the data allows; what `datasets/registry.toml` expects and the data lacks |

`raced` is normally 0. A capability in `unmet` makes `build` emit a `UserWarning`.
