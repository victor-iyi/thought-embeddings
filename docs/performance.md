# Performance

Where the time and memory go when ingesting. Every number on this page was printed by a program in the repository, run
as shown, in a release build (`cargo build --release`, the workspace profile: thin LTO, `codegen-units = 1`) on an
Apple M5 with 10 cores and 24 GiB (`sysctl -n machdep.cpu.brand_string hw.ncpu hw.memsize`), one run each, on the
real files under `res/data`. Rerun the command to check a number on your machine; times vary by machine and run.
Commands to build and fetch are in [USAGE.md](USAGE.md); the pipeline itself is in [ingest.md](ingest.md).

- [A whole dataset](#a-whole-dataset)
- [One file](#one-file)
- [Where memory goes](#where-memory-goes)
- [Bounds](#bounds)

## A whole dataset

A first build of every file into a fresh store, which hashes each source byte in the pass that parses it:

```sh
THE_STORE="$PWD/res/tmp/perf/store" /usr/bin/time -l ./target/release/the ingest build --dataset zuco1
```

| Dataset            | Files | Source bytes   | Wall    | User CPU | Peak memory footprint |
| ------------------ | ----- | -------------- | ------- | -------- | --------------------- |
| `zuco1` (MAT v5)   | 36    | 29,723,647,188 | 23.33 s | 168.72 s | 699,515,984 B         |
| `zuco2` (MAT v7.3) | 36    | 67,336,279,353 | 89.07 s | 258.78 s | 1,206,372,128 B       |

A rerun on the same store parses nothing: every unit is a store hit.

## One file

The MAT v5 reader against the zlib ceiling (`--inflate-only` inflates every compressed element to nowhere, the most
any parse of the file could reach):

```sh
./target/release/examples/mat_stream "res/data/zuco1/Matlab files/resultsZKW_NR.mat" [--inflate-only]
```

| File (bytes)                        | parse                | inflate only         | parse vs ceiling |
| ----------------------------------- | -------------------- | -------------------- | ---------------- |
| `resultsZPH_TSR.mat` (368,773,059)  | 1.126 s, 328 MB/s in | 1.030 s, 358 MB/s in | 9% slower        |
| `resultsZKW_NR.mat` (1,421,554,292) | 3.966 s, 358 MB/s in | 3.831 s, 371 MB/s in | 4% slower        |

The MAT v7.3 reader, in order (what a first, hashing ingest does) and out of order (what a parse of a file whose
fingerprint is known does); both decode the same values:

```sh
./target/release/examples/mat73_read "res/data/zuco2/Matlab files/resultsYAC_NR.mat"
```

| File (bytes)                         | in order: read, time | out of order: read, time | bytes read per file byte |
| ------------------------------------ | -------------------- | ------------------------ | ------------------------ |
| `resultsYAC_NR.mat` (1,340,390,157)  | 2925.2 MB, 1.885 s   | 1585.1 MB, 1.697 s       | 2.18 / 1.18              |
| `resultsYDR_TSR.mat` (1,085,815,679) | 2362.4 MB, 1.766 s   | 1277.0 MB, 1.641 s       | 2.18 / 1.18              |

MATLAB puts the root's references near the end of a v7.3 file, so in order the first gap is most of the file, and the
parse's later reads behind it are served by the OS cache
([the reader's flow](formats/mat-v73-hdf5.md#the-readers-flow)).

One ZuCo 1.0 file parsed into its L2 artifact, with the report and digest printed after:

```sh
/usr/bin/time -l ./target/release/examples/zuco1_l2 --file "res/data/zuco1/Matlab files/resultsZPH_TSR.mat"
```

It parsed into L2 in 1.445 s; the whole run took 1.94 s with a peak memory footprint of 95,552,184 B.

Parallel inflate in the v7.3 reader uses `std::thread::scope` rather than rayon, because naming rayon in
`the-adapter` would change `Cargo.lock`, and with it the closure that keys every adapter artifact (`inflate_batch`,
`crates/the-adapter/src/hdf5/mod.rs:1058-1111`).

## Where memory goes

Reuse scratch:

- HDF5 `Scratch` keeps the header block list, visited set, inflaters, batch buffer and chunk buffers for the life of
  the file (`crates/the-adapter/src/hdf5/mod.rs:182-200`). The batch buffer shrinks back to `RAW_BATCH` after each
  dataset (`mod.rs:860-862`).
- The HDF5 reader's gap buffer and joined-metadata buffer are reused, and an evicted cache block's buffer is recycled
  for the next block (`crates/the-adapter/src/hdf5/io.rs:211-221`).
- ZuCo lowering uses one `f32` conversion buffer for every double run, EEG and gaze, which grows to the longest span
  (`crates/the-data/src/zuco/lower.rs:591-593`; `the_adapter::samples::to_f32_le` appends into it,
  `crates/the-adapter/src/samples.rs:76`).
- The gaze-rate step scan reserves its steps once, fused with the time-rounding scan (`lower.rs:379-414`).

Borrow instead of copy:

- HDF5 metadata reads return slices borrowed from the cached block (`Reader::bytes_ref`, `io.rs:114-158`).
- Chunks inflate straight into their rows of the output `Vec<T>` (`read_as`, `hdf5/mod.rs:725-745`; `inflate_batch`
  splits the output with `split_at_mut`, `mod.rs:1067-1080`).
- MAT v5 payloads are read into a typed `Vec<T>` through `bytemuck::cast_slice_mut` (`mat/stream.rs:335-372`).
- `Recording::spans()` builds its error path only on error, through `layout::SpansPath`
  (`crates/the-ir/src/layout.rs:102-116`).
- Group member names are borrowed from the local heap once every symbol is collected (`members`, `hdf5/mod.rs:565-597`).

Inline small arrays:

- `mat::Dims` holds up to 4 dims inline (`INLINE_DIMS`, `crates/the-adapter/src/mat/types.rs:475`). The matrix header
  decodes up to 4 dims from a stack buffer (`STACK_DIMS`, `mat/parse.rs:37`).
- `hdf5::Shape` holds up to 4 dims inline (`INLINE_RANK`, `hdf5/message.rs:130`). Attribute names and values of up to
  22 bytes are inline (`INLINE_BYTES`, `message.rs:414`).
- A struct's field-name width is read from the small-element tag, with no `Vec` (`mat/parse.rs:386-392`).
- ZuCo blocks of at most 64 B are deduplicated by their bytes, kept inline as a map key, instead of by BLAKE3
  (`SHORT_BLOCK`, `crates/the-data/src/zuco/writer.rs:1027`).

Width choices:

- Subjects are interned as `u16` in the dataset builder, and a text's readers are `Readers { first: u16, shared: bool }`
  (`crates/the-ir/src/dataset.rs:399-420`). A 65,537th distinct subject is an `IrError::Invalid`, not a wrap.
- `RecordingCounts::of` counts into fixed `[u64; N]` slots by code, and names them once
  (`crates/the-ir/src/recording.rs:1142-1150`); a compile-time check holds each code enum's `ALL` in code order
  (`crates/the-ir/src/layout.rs`, `text.rs`, just above their tests).
- The neural-stream set is a `Vec<bool>` indexed by stream (`dataset.rs:488`).
- Left wide on purpose: the `RecordingWriter` row arrays are the on-disk rows, written verbatim, so narrowing them
  would need a widened copy at finish.

Bound everything:

- ZuCo L2 tables stream to NPY through 64 KiB staging per table instead of being held whole (`STAGED_BYTES`,
  `writer.rs:1086`; the comment puts the held size at about 41 MB for the largest ZuCo file).

## Bounds

Every buffer, cache, batch and thread count is bounded by a constant, listed with its value and line on the page of
the code that owns it:

- MAT v5: the file and stream buffers ([mat-v5.md](formats/mat-v5.md#how-the-streaming-reader-walks-a-file)) and the
  largest allocation before bytes arrive ([bounds](formats/mat-v5.md#bounds-against-forged-files)).
- MAT v7.3 and HDF5: the metadata cache, gap piece, chunk batch and inflate threads
  ([bounds and constants](formats/mat-v73-hdf5.md#bounds-and-constants)).
- The engine: the memory budget per job and the source hashing chunk ([ingest.md](ingest.md#constants)).
- The store: its buffers and hashing chunk ([store.md](store.md#constants)).
