# MAT v5: how the reader walks a file

This page is about the reader in `crates/the-adapter/src/mat`: how it moves through a file, what it checks, where
threads help, and what stops a forged file. The format itself is on [MAT v5](README.md). Read that first.

- [How the reader walks a file](#how-the-reader-walks-a-file)
- [What is checked, and when](#what-is-checked-and-when)
- [Speed and threads](#speed-and-threads)
- [Bounds against forged files](#bounds-against-forged-files)

## How the reader walks a file

Nothing is inflated whole. Three buffers sit between the file and the values, so a file of 1.4 GB (the largest of
ZuCo 1.0, by `stat`) streams through a fixed amount of memory.

```mermaid
flowchart LR
  file["file, or the engine's Source"] --> buf["read buffer, 1 MiB"]
  buf --> take["one element's stored bytes"]
  take --> zlib["zlib inflater, if compressed"]
  zlib --> sbuf["parse buffer, 256 KiB"]
  sbuf --> stream["Stream: offset, byte order, MATLAB path"]
  stream --> value["a Value tree, or one struct element at a time"]
```

The two sizes are `FILE_BUFFER` and `STREAM_BUFFER` in `crates/the-adapter/src/mat/file/mod.rs`.

A caller has two ways to read a variable.

```mermaid
sequenceDiagram
  participant A as caller
  participant F as MatFile
  participant V as Variable
  A->>F: MatFile::buffered(source) reads the 128-byte header
  A->>F: next_variable(), find(name) or struct_array(name)
  F->>V: reads the tag, then flags, dimensions and name
  F-->>A: Variable (header known, data unread)
  alt the whole value
    A->>V: read()
    V-->>A: one Value tree
  else a struct array
    A->>V: into_struct_array() reads the field names
    loop each element
      A->>V: next_element()
      V-->>A: one StructElement
    end
  end
  Note over A,F: a Variable dropped unread is skipped
```

| You want                                       | Call                                     | Memory held            |
| ---------------------------------------------- | ---------------------------------------- | ---------------------- |
| the names and shapes of every variable         | `MatFile::list`                          | headers only           |
| one variable by name                           | `MatFile::find`, then `Variable::read`   | the whole [value tree] |
| a large array of records, one record at a time | `MatFile::struct_array`, then iterate    | one element            |
| to know a file holds one variable and no more  | `Variable::name` and `Variable::is_last` | nothing extra          |

[value tree]: ../glossary.md#value-tree

Some details that matter:

- `find` opens the variable it returns once. It does not read that variable's headers a second time.
- A seek to the next tag keeps the 1 MiB read buffer when the target lies inside it
  (`crates/the-adapter/src/mat/file/variable.rs`, `seek_to`).
- An error names the byte offset and the MATLAB path, such as `trials(17).channel(3).samples{2}`.
- After an error a struct array reader yields nothing more. The position inside the element is no longer known.

How a payload is read (`crates/the-adapter/src/mat/stream/values.rs`, `read_values`):

- A small payload is copied out of the tag.
- A payload of at most 64 MiB gets one allocation of its final type, filled by one read. There is no byte buffer
  in between.
- A larger payload grows as its bytes arrive. So a forged length runs out of input before it runs out of memory.
- When the file's byte order is not the machine's, the values are swapped in place.

The reader is lossless. Each value keeps the [storage type](../../glossary.md#storage-type) it was read from. Floats
compare bit for bit. A zero-byte `[]` (`Value::Empty`) stays distinct from a typed `0x0` array.

## What is checked, and when

A zlib stream ends with a checksum. The inflater can only check it when it reaches the end of the stream.

| How the variable was used                   | Checksum                                               |
| ------------------------------------------- | ------------------------------------------------------ |
| `Variable::read`                            | verified before the value is returned                  |
| a struct array streamed to its last element | verified with the last element                         |
| a struct array with no elements             | verified when `into_struct_array` returns              |
| skipped, or dropped part way                | not verified: the stream was never inflated to its end |

- A wrong checksum is `MatError::Corrupt`. For a struct array it takes the place of the last element. A caller that
  stops at the first error never accepts altered bytes.
- MATLAB ends a compressed element with its matrix. The reader allows up to 1 MiB of extra inflated bytes after it.
  More is `Malformed::TrailingData`.

Both rules are in `crates/the-adapter/src/mat/stream/mod.rs`, `expect_end`.

## Speed and threads

- **One variable is one zlib stream.** A zlib stream cannot be split, so one variable inflates front to back on
  one thread.
- **The work on the values can run beside it.** `the_adapter::ahead` decodes the next struct element while the
  caller handles the current one, when the rayon pool has a free thread. It never holds more than two elements. Use
  `StructArrayReader::positioned` with it: each element then carries the file position with it
  (`crates/the-adapter/src/ahead.rs`, `ahead`).
- **Several files run at once.** The engine parses several source files side by side. See
  [The ingest engine](../../ingest/README.md).
- **The inflater is zlib-rs.** On x86-64 it picks its SIMD code paths at run time (the `flate2` entry in the
  workspace `Cargo.toml`).

To measure:

```sh
# Synthetic files, with heap use, compared against the previous run:
cargo bench -p the-bench --bench formats
# A real file against the zlib ceiling (no parse of the file can be faster than inflating it):
cargo run --release -p the-adapter --example mat_stream -- /abs/path/results.mat
```

## Bounds against forged files

A file controls its own lengths, so each one is bounded before it is trusted.

| Bound                                       | Value                              | Constant                 | File                                          |
| ------------------------------------------- | ---------------------------------- | ------------------------ | --------------------------------------------- |
| nesting depth                               | 32                                 | `MAX_DEPTH`              | `crates/the-adapter/src/mat/parse/mod.rs`     |
| elements of a struct array with no fields   | 2^20                               | `MAX_FIELDLESS_ELEMENTS` | `crates/the-adapter/src/mat/parse/mod.rs`     |
| children reserved before they are read      | 4096                               | `RESERVE_CHILDREN`       | `crates/the-adapter/src/mat/parse/mod.rs`     |
| one allocation before its bytes arrive      | 64 MiB                             | `WHOLE_ALLOCATION`       | `crates/the-adapter/src/mat/stream/values.rs` |
| payload read into the reused scratch buffer | 64 KiB                             | `SCRATCH_LIMIT`          | `crates/the-adapter/src/mat/stream/values.rs` |
| inflated bytes after a compressed matrix    | 1 MiB                              | `TRAILING_LIMIT`         | `crates/the-adapter/src/mat/stream/mod.rs`    |
| a child's length                            | at most what is left of its parent | (in `read_tag`)          | `crates/the-adapter/src/mat/stream/mod.rs`    |
