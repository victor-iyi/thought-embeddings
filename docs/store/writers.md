# Writers, readers and constants of the store

How the [store](README.md) writes a file and hashes it in the same pass, how it reads files back, and the constants
that fix its hashes and sizes. Read [Inside the store](internals.md) first for the steps of `get_or_create`.

- [Writers that hash as they write](#writers-that-hash-as-they-write)
- [Reading files back](#reading-files-back)
- [Constants](#constants)

## Writers that hash as they write

Normally the store hashes each file after the producer has written it. That reads every byte a second time. Four
writers avoid that: they hash the bytes on their way to disk and hand back the file's entry
([file entry](../glossary.md#file-entry)).

| Writer       | For                                                 | Where                                             |
| ------------ | --------------------------------------------------- | ------------------------------------------------- |
| `NpyWriter`  | an array, as an [NPY file](../glossary.md#npy-file) | `crates/the-store/src/npy/writer.rs`, `NpyWriter` |
| `BlobWriter` | compressed data, as a [blob](../glossary.md#blob)   | `crates/the-store/src/blob/mod.rs`, `BlobWriter`  |
| `FileWriter` | any other file that arrives in pieces               | `crates/the-store/src/file.rs`, `FileWriter`      |
| `write_file` | any other file whose bytes are already whole        | `crates/the-store/src/file.rs`, `write_file`      |

A producer returns those entries from `Store::get_or_create_prehashed`. The store then checks only the size of each
such file and does not read it back ([prehashed](../glossary.md#prehashed)). Files with no entry are hashed by the
store as usual. A forced verify reads every file again.

What they share:

- **Steps of 1 MiB.** A streaming writer holds at most one step of bytes (`STEP`). Each full step is hashed on every
  core while it is written to the file.
- **Any piece sizes.** You may call `write` with pieces of any size. The hash and the file depend only on the bytes,
  in order.
- **No sync.** `finish` hands the file to the operating system. The store flushes it to disk when it publishes.
- **Finish or nothing.** A writer dropped without `finish` leaves a broken file. That is harmless: it sits in
  staging, and staging that is not published is removed.

### NPY arrays

An [NPY file](../glossary.md#npy-file) is NumPy's array format. The store writes version 1.0, little-endian, in row
order, with the data starting at byte 4,096 (`crates/the-store/src/npy/mod.rs`, module docs). Python opens one with
`numpy.load(path, mmap_mode='r')`.

| Call                     | Use it for                                              |
| ------------------------ | ------------------------------------------------------- |
| `NpyWriter::create`      | rows that arrive over time: call `write`, then `finish` |
| `NpyWriter::write_array` | a whole array of a known shape, in one call             |
| `NpyWriter::write_rows`  | a whole table of fixed-width rows, in one call          |
| `NpyWriter::write_vec`   | a whole one-dimensional array, in one call              |

A streaming writer does not know the number of rows until the end. But the header, which holds that number, sits at
the start of the file. So the writer leaves the first 4,096 bytes empty, streams the data after them, and writes the
header last, in `finish`.

The hash still comes out right, with no second read. BLAKE3 hashes a file as a tree of 1 KiB chunks. The first four
chunks, which are exactly the header, form one complete branch of that tree. So the body can be hashed as it
streams, and the header's branch is joined in at the end. The result equals the hash of the finished file
(`crates/the-store/src/hashing/header_last.rs`, `HeaderLastHasher`).

The element types are 32- and 64-bit floats, the eight fixed-width integers, and a one-byte boolean
(`crates/the-store/src/npy/dtype.rs`, `Dtype`).

### Blobs

A [blob](../glossary.md#blob) is one zstd frame in one file: a single compressed stream. It is for data that is read
rarely. `BlobWriter` compresses what it is given and hashes the *compressed* bytes, the ones on disk.

The compression level is fixed (`BLOB_LEVEL`). It is part of a blob's bytes, and so of its hash: changing it would
change the hash of every blob.

### Plain files

`write_file` and `FileWriter` cover everything else: a JSON card, a text log. Use them when the file is large enough
that reading it back to hash it would cost something. For a tiny file, plain `std::fs::write` is fine: the store
hashes what it finds.

## Reading files back

| Type       | What it gives                                                           | Where                                            |
| ---------- | ----------------------------------------------------------------------- | ------------------------------------------------ |
| `Npy`      | a [memory-mapped](../glossary.md#mmap) array: its elements with no copy | `crates/the-store/src/npy/reader.rs`, `Npy`      |
| `NpyTable` | the same, with its row width and element type checked once              | `crates/the-store/src/npy/reader.rs`, `NpyTable` |
| `Blob`     | a reader that decompresses a blob as you read it                        | `crates/the-store/src/blob/mod.rs`, `Blob`       |

- `Artifact::npy` maps one of an artifact's arrays. `Npy::as_slice` gives the elements, and `Npy::rows` gives rows
  of a fixed width. Both check the element type; neither copies.
- A map is safe because a published file is never rewritten. Quarantine and garbage collection rename or unlink,
  which leaves open files and maps intact (`crates/the-store/src/store/artifact.rs`, `Artifact`).
- `Npy` also opens files that NumPy wrote: versions 1.0 to 3.0, little-endian, of a supported type.
- `Blob::read_exact_len` reads a whole blob of a known size into one buffer.
- `Artifact::path` gives the path of any other file. Read it any way you like.

## Constants

| Constant             | Value                                            | What it sets                                                           | Where                                   |
| -------------------- | ------------------------------------------------ | ---------------------------------------------------------------------- | --------------------------------------- |
| `KEY_CONTEXT`        | `thought-embeddings 2026-11 artifact key v1`     | the context of a key                                                   | `crates/the-store/src/key/mod.rs`       |
| `EXACT_F64`          | 2^53                                             | floats below it that are whole are written as integers                 | `crates/the-store/src/key/mod.rs`       |
| `CLOSURE_CONTEXT`    | `thought-embeddings 2026-11 producer closure v1` | the context of a closure                                               | `crates/the-store/src/lockfile/mod.rs`  |
| `OUTPUT_CONTEXT`     | `thought-embeddings 2026-11 artifact output v1`  | the context of an output hash                                          | `crates/the-store/src/manifest/mod.rs`  |
| `GROUP_CONTEXT`      | `thought-embeddings 2026-11 artifact group v1`   | the context of a group hash                                            | `crates/the-store/src/manifest/mod.rs`  |
| `MANIFEST`           | `manifest.json`                                  | the manifest's name; no artifact file may use it                       | `crates/the-store/src/manifest/mod.rs`  |
| `FORMAT`             | 1                                                | the manifest format written, and the only one read                     | `crates/the-store/src/manifest/mod.rs`  |
| `HEADER_LEN`         | 4,096 bytes (four BLAKE3 chunks)                 | the size of an NPY header, written last                                | `crates/the-store/src/hashing/mod.rs`   |
| `STEP`               | 1 MiB                                            | bytes hashed and written per step, by every writer                     | `crates/the-store/src/hashing/steps.rs` |
| `PARALLEL_MIN`       | 128 KiB                                          | the shortest input hashed on every core                                | `crates/the-store/src/hashing/mod.rs`   |
| `OVERLAP_MIN`        | 256 KiB                                          | the shortest run hashed and written at the same time                   | `crates/the-store/src/hashing/mod.rs`   |
| `SOURCE_STEP`        | 1 MiB                                            | bytes read per step when hashing a source file; two buffers take turns | `crates/the-store/src/hashing/files.rs` |
| `SOURCE_STEP_MIN`    | 64 KiB                                           | the smallest read buffer, for a short source file                      | `crates/the-store/src/hashing/files.rs` |
| `BLOB_LEVEL`         | 3                                                | the zstd level of every blob                                           | `crates/the-store/src/blob/mod.rs`      |
| `STORE_ENV`          | `THE_STORE`                                      | the variable that names the store's folder                             | `crates/the-store/src/location.rs`      |
| `WORKSPACE_MARKER`   | `experiments/catalog.toml`                       | the file that marks the workspace root                                 | `crates/the-store/src/location.rs`      |
| `RES_DIR`            | `res`                                            | the folder under the workspace that holds the store                    | `crates/the-store/src/location.rs`      |
| `GcOptions::default` | report only; staging 24 hours; artifacts 1 hour  | what garbage collection does when not told otherwise                   | `crates/the-store/src/store/gc.rs`      |

A [context](../glossary.md#context) is a fixed line of text mixed into a hash. Changing one changes every hash made
with it, so these four never change.

Measured costs are not quoted here. The `store` suite prints them for your machine:
`cargo bench -p the-bench --bench store`.
