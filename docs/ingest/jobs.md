# The ingest engine: units, jobs and reruns

How the [engine](../glossary.md#engine) runs units in parallel, what a rerun skips, what the build leaves in the store
and the constants that bound it. Read [The ingest engine](README.md) first for the build, end to end.

- [Units and jobs](#units-and-jobs)
- [What a rerun skips](#what-a-rerun-skips)
- [Artifacts and pins](#artifacts-and-pins)
- [Constants](#constants)

## Units and jobs

[`jobs`](../glossary.md#jobs) is how many units run at once (`Options::jobs`, or `--jobs`).

- **Largest first.** Units are sorted by size, biggest first, ties by name. The longest unit starts at once, so it
  does not finish alone at the end.
- **A shared cursor.** Each worker takes the next unit from one counter, so units start strictly in that order (`run`
  in `crates/the-ingest/src/jobs/mod.rs`).
- **Whose threads.** A build and a verify run their units on the rayon pool they are called on. They never run more
  units at once than that pool has threads. A fetch brings threads of its own.
- **Inside a unit.** The store runs each unit's parse and lowering on a pool it lends to that unit. An adapter starts
  no threads itself; its parallel loops land on that pool.
- **Results.** They come back in unit order, whichever unit finished first. A cancel stops new units from starting.

The default number of jobs is every core, unless memory says fewer (`default_jobs`):

```math
\text{jobs} = \max\left(1,\ \min\left(\text{cores},\
  \left\lfloor \frac{\text{memory}/2}{\texttt{JOB\_MEMORY}} \right\rfloor\right)\right)
```

`JOB_MEMORY` is 640 MiB. For example, 8 cores and 16 GiB give $\lfloor 8\ \text{GiB} / 640\ \text{MiB} \rfloor = 12$,
so the cores win: 8 jobs. On Linux, "memory" is the limit of the process's control group when that is smaller than
the machine's memory (a container, a batch job). The reasoning behind 640 MiB is in the comment above `JOB_MEMORY`.

## What a rerun skips

Resuming is not a special mode. Every step asks the store first, so a rerun does only what is missing.

| What happened before                       | What the next build does                                                        |
| ------------------------------------------ | ------------------------------------------------------------------------------- |
| nothing changed                            | opens the two indexes and nothing else; `BuildSummary::nothing_done` is true    |
| the build was cancelled or a unit failed   | finished units are store hits; only the rest are parsed and lowered             |
| a unit was cancelled half-way              | that unit starts again from its first byte; its staging is swept at the start   |
| one source file changed                    | that unit is parsed again; it is lowered again only if a group it reads changed |
| fingerprints were lost (a copy, a remount) | those files are hashed, not parsed (see above)                                  |

A half-done unit cannot be picked up in the middle: a compressed stream has no restart point. So the unit is the
smallest thing that is saved.

`BuildSummary` says what a run did: `parsed()`, `lowered()`, `nothing_done()`, and `raced()`. `raced()` counts work
done twice because another run published the same artifact first. It is normally 0.

Parity survives a rebuild. A unit whose native artifact is unchanged keeps the result an earlier
[verify](verify.md) recorded (`native_record` in `crates/the-ingest/src/engine/records.rs`).

Try it: `cargo run -p the-ingest --example resume_build` cancels a build, then lets the next one finish it.

## Artifacts and pins

| Kind            | Made by                    | Holds                                      | Constant         |
| --------------- | -------------------------- | ------------------------------------------ | ---------------- |
| the adapter's   | the adapter's native parse | one unit's native artifact (ZuCo: L2)      | `Native::kind`   |
| `ir.recording`  | the adapter's lowering     | one THE-IR recording                       | `RECORDING_KIND` |
| `ingest.source` | `the-ingest/source`        | `source.json`: units, fingerprints, parity | `SOURCE_KIND`    |
| `ir.dataset`    | `the-ingest/dataset`       | the dataset index                          | `DATASET_KIND`   |
| `ingest.digest` | the adapter's parity       | `digest.json`                              | `DIGEST_KIND`    |
| `ingest.parity` | the adapter's parity       | `parity.json`: the comparison              | `PARITY_KIND`    |

`SOURCE_KIND` is in `crates/the-ingest/src/index/mod.rs`. The other constants are in
`crates/the-ingest/src/engine/mod.rs`.

Two pins name a dataset's current state:

| Pin            | Names                                             | Read it with                       |
| -------------- | ------------------------------------------------- | ---------------------------------- |
| `source.<id>`  | the [source index](../glossary.md#source-index)   | `pinned_source`, `verified_source` |
| `dataset.<id>` | the [dataset index](../glossary.md#dataset-index) | `pinned_index`, `pinned_dataset`   |

`pinned_index` reads the index alone. `pinned_dataset` also opens the dataset's texts. Both report a pin whose
artifact is gone as `IngestError::LostIndex`. A build or a verify that moves no pin rewrites none.

## Constants

| Constant       | Value        | Meaning                                                      |
| -------------- | ------------ | ------------------------------------------------------------ |
| `DEFAULT_JOBS` | 4            | jobs when the core count cannot be read                      |
| `JOB_MEMORY`   | 640 MiB      | memory budgeted per job                                      |
| `HASH_PIECE`   | 1 MiB        | bytes hashed between two looks at the cancel flag            |
| `SOURCE_STEP`  | 1 MiB        | step in which the bytes a parse skipped are read at the end  |
| `PARALLEL_MIN` | 128 KiB      | a read at least this long is hashed on several cores         |
| `DATA_ENV`     | `THE_DATA`   | root of the source folders; without it, `res/data/<id>`      |
| `PARITY_ENV`   | `THE_PARITY` | root of the reference folders; without it, `res/parity/<id>` |

Where they are defined:

- `crates/the-ingest/src/jobs/mod.rs`: `DEFAULT_JOBS`, `JOB_MEMORY`
- `crates/the-ingest/src/engine/sources.rs`: `HASH_PIECE`
- `crates/the-store/src/hashing/files.rs`: `SOURCE_STEP`
- `crates/the-store/src/hashing/mod.rs`: `PARALLEL_MIN`
- `crates/the-ingest/src/location/mod.rs`: `DATA_ENV`, `PARITY_ENV`

The fetch has its own table in [Fetching](fetch.md#constants). The format readers are described in
[MAT v5](../formats/mat-v5/README.md) and [MAT v7.3](../formats/mat-v73-hdf5/README.md). To write an adapter,
read [Adding a dataset](../datasets/adding-a-dataset.md). From Python, see [The engine from Python](python.md).
