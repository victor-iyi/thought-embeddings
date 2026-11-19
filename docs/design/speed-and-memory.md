# What the design does to be fast

This page lists what the code does to be fast and to use little memory. Each line names the file and the symbol
behind it. This page holds no timings. To measure, see [Performance](performance.md).

- [What makes it fast](#what-makes-it-fast)
- [What keeps memory small](#what-keeps-memory-small)
- [Bounds](#bounds)

## What makes it fast

**Do each piece of work once.**

- **Every costly result is an artifact.** A second run finds it in the store and does nothing
  (`crates/the-store/src/store/produce.rs`, `get_or_create`).
- **A source file is hashed while it is parsed.** That is one read of the file, not two
  (`crates/the-store/src/sources/reader.rs`, `SourceReader`).
- **Files are hashed while they are written.** Publishing does not read them back
  (`crates/the-store/src/npy/writer.rs`, `NpyWriter`).
- **A verified file gets a [stamp](../glossary.md#stamp).** Later reads trust the stamp and hash nothing
  (`crates/the-store/src/store/verify.rs`, `Stamp`).
- **[Early cutoff](../glossary.md#early-cutoff).** A new parse that writes the same bytes lowers nothing again
  (`crates/the-ingest/src/engine/recipes.rs`, `lowering_inputs`).
- **A view keeps its opened tables.** Asking for the same view again maps nothing. It keeps 16 of each kind
  (`crates/the-view/src/view.rs`, `KEPT`).

**Use every core.**

- **Files are worked on side by side**, the largest first (`crates/the-ingest/src/jobs/mod.rs`, `default_jobs`).
- **Hashing runs on all cores** for any input of 128 KiB or more
  (`crates/the-store/src/hashing/mod.rs`, `PARALLEL_MIN`).
- **HDF5 chunks inflate together.** A batch of 256 KiB or more is shared with the other threads
  (`crates/the-adapter/src/hdf5/dataset/inflate/mod.rs`, `PARALLEL_FROM`).
- **Sample conversion is split** for runs of 2^20 samples or more
  (`crates/the-adapter/src/samples/mod.rs`, `PARALLEL_SAMPLES`).
- **The reader decodes one item ahead.** The next item is decoded while the current one is used
  (`crates/the-adapter/src/ahead.rs`, `ahead`).
- **The NaN scan cuts a file into ranges.** Each 16 MiB range is one job, so one large file still uses every core
  (`crates/the-view/src/nan_runs/scan.rs`, `RANGE_BYTES`).
- **Downloads run together**, at most 6 at once, the largest first
  (`crates/the-ingest/src/fetch/mod.rs`, `MAX_DOWNLOADS`).

One limit to know: a compressed stream cannot be split across threads. Reading ahead and working on several files at
once are how the engine still keeps the cores busy.

## What keeps memory small

**Map files instead of loading them.**

- **Artifact files are memory-mapped.** A reader gets slices of the file; nothing is copied
  (`crates/the-store/src/mmap.rs`, `Mapped`).
- **A view stores rows, not samples.** An [epoch](../glossary.md#epoch) is a few numbers that point into the mapped
  file (`crates/the-view/src/lib.rs`).
- **A recording can adopt a file of samples.** The file is cloned copy-on-write where the filesystem can, and its
  hash is reused (`crates/the-ir/src/recording/writer/samples.rs`, `adopt_part`).

**Borrow instead of copy.**

- HDF5 metadata is read as a borrowed slice of a cached block
  (`crates/the-adapter/src/hdf5/io/mod.rs`, `bytes_ref`).
- HDF5 chunks inflate straight into the output array (`crates/the-adapter/src/hdf5/dataset/mod.rs`, `read_as`).
- A MAT shape of up to 4 dims lives inline, with no allocation
  (`crates/the-adapter/src/mat/types/dims.rs`, `INLINE_DIMS`).
- So does an HDF5 shape (`crates/the-adapter/src/hdf5/message/space.rs`, `INLINE_RANK`).
- An attribute name or value of up to 22 bytes lives inline
  (`crates/the-adapter/src/hdf5/message/attribute.rs`, `INLINE_BYTES`).

**Stream instead of hold.**

- A struct array is read one element at a time (`crates/the-adapter/src/mat/file/struct_array.rs`).
- ZuCo's parse writes each table through 64 KiB of staging
  (`crates/the-data/src/zuco/writer/rows.rs`, `STAGED_BYTES`).
- ZuCo's lowering converts doubles in batches sized by the thread pool: 2^18 values for each thread, and at most
  2^21 (`crates/the-data/src/zuco/lower/streams/mod.rs`, `batch_values`, `BATCH_VALUES`).
- A long span is written block by block (`crates/the-ir/src/recording/writer/written.rs`, `begin_span`).
- A view is built in batches of 2^18 rows, whatever the machine (`crates/the-view/src/batch/mod.rs`, `BATCH_ROWS`).

## Bounds

Every buffer, cache, batch and job count has a fixed limit. The main ones:

| Limit                       | Value             | Constant                                                            |
| --------------------------- | ----------------- | ------------------------------------------------------------------- |
| Memory planned per job      | 640 MiB           | `JOB_MEMORY` in `crates/the-ingest/src/jobs/mod.rs`                 |
| Downloads at once           | 6                 | `MAX_DOWNLOADS` in `crates/the-ingest/src/fetch/mod.rs`             |
| MAT v5 file read buffer     | 1 MiB             | `FILE_BUFFER` in `crates/the-adapter/src/mat/file/mod.rs`           |
| MAT v5 inflated buffer      | 256 KiB           | `STREAM_BUFFER` in `crates/the-adapter/src/mat/file/mod.rs`         |
| HDF5 metadata cache         | 256 blocks        | `MAX_BLOCKS` in `crates/the-adapter/src/hdf5/io/mod.rs`             |
| One HDF5 cache block        | 64 KiB            | `BLOCK` in `crates/the-adapter/src/hdf5/io/mod.rs`                  |
| HDF5 chunks held to inflate | 32 MiB            | `RAW_BATCH` in `crates/the-adapter/src/hdf5/scratch.rs`             |
| Largest HDF5 dataset        | 4 GiB             | `MAX_DATASET_BYTES` in `crates/the-adapter/src/hdf5/dataset/mod.rs` |
| Hashing a source file       | two 1 MiB buffers | `SOURCE_STEP` in `crates/the-store/src/hashing/files.rs`            |
| A hashing writer's step     | 1 MiB             | `STEP` in `crates/the-store/src/hashing/steps.rs`                   |
| NaN scan buffer, per thread | 1 MiB             | `BUFFER_BYTES` in `crates/the-view/src/nan_runs/scan.rs`            |
| Opened tables a view keeps  | 16 per kind       | `KEPT` in `crates/the-view/src/view.rs`                             |

How the job count is chosen: the number of cores, but no more jobs than half the machine's memory allows at
`JOB_MEMORY` each. On Linux a smaller control-group limit counts as the machine's memory
(`crates/the-ingest/src/jobs/mod.rs`, `default_jobs`).

The pages on each part list the rest of their constants: [the store](../store/writers.md#constants),
[the engine](../ingest/README.md), and the format readers under [formats/](../formats/).
