# MAT v5 (MATLAB `-v5`, `-v6`, `-v7`)

What a MAT v5 file looks like byte by byte, and how `the_adapter::mat` (`crates/the-adapter/src/mat`) streams it.
ZuCo 1.0's results files are MAT v5 (`crates/the-data/src/zuco1/mod.rs:218` opens them with `MatFile::buffered`). For
`-v7.3` files, which are HDF5, see [mat-v73-hdf5.md](mat-v73-hdf5.md). How the engine feeds a file to the reader is in
[ingest.md](../ingest.md#the-single-read-decision).

- [File map](#file-map)
- [The 128-byte header](#the-128-byte-header)
- [Tags](#tags)
- [miMATRIX: the array element](#mimatrix-the-array-element)
- [miCOMPRESSED](#micompressed)
- [How the streaming reader walks a file](#how-the-streaming-reader-walks-a-file)
- [Bounds against forged files](#bounds-against-forged-files)
- [Code](#code)

## File map

```text
offset 0     128                       128 + 8 + len (+ pad for miMATRIX)
       +-----+-------------------------+------------------------- ...
       | hdr | top-level element 1     | top-level element 2
       +-----+-------------------------+------------------------- ...
               tag (8) | payload (len)
```

A file is a header and then top-level data elements, one per variable. The reader skips an unread variable by seeking
to the next tag (`MatFile::next_variable`, `crates/the-adapter/src/mat/file.rs:251-341`).

A real file, `res/data/zuco1/Matlab files/resultsZAB_NR.mat` (666,425,687 bytes, `stat -f %z`), holds one variable:
its first tag reads dtype 15 (`miCOMPRESSED`), len 666,425,551, and $128 + 8 + 666{,}425{,}551 = 666{,}425{,}687$
(`xxd -s 128 -l 8` on the file).

## The 128-byte header

| Bytes        | Field                          | `resultsZAB_NR.mat`                                                            | Reader (`Header::parse`, `file.rs:68-99`)                                      |
| ------------ | ------------------------------ | ------------------------------------------------------------------------------ | ------------------------------------------------------------------------------ |
| `[0, 116)`   | descriptive text, space-padded | `MATLAB 5.0 MAT-file, Platform: PCWIN64, Created on: Wed May 30 15:27:47 2018` | trailing spaces and NULs trimmed; a zero byte in `[0, 4)` is refused as MAT v4 |
| `[116, 124)` | subsystem data offset          | `00 x 8`                                                                       | kept as stored                                                                 |
| `[124, 126)` | version                        | `00 01` (0x0100, read with the file's byte order)                              | anything else is `NotMat` (v7.3 says 0x0200)                                   |
| `[126, 128)` | endian indicator               | `IM`                                                                           | `IM` little-endian, `MI` big-endian, else `NotMat`                             |

`HEADER_LEN = 128` (`file.rs:22`). Every number after the header is in the byte order of `[126, 128)`.

## Tags

Every data element starts with a tag. A small element (payload of 1 to 4 bytes) packs its length into the upper 16 bits
of the first word and its payload into the second word.

![Normal and small tag layouts](../img/fmt-mat-v5-tags.svg)

The same, in text:

```text
normal:  | u32 dtype            | u32 len              | payload: len bytes ...      | pad to 8 |
          0                      4                      8                       8+len
small:   | u16 dtype | u16 len  | payload, 4 bytes     |
          0           2          4                      8        (no padding)
```

`read_tag` (`crates/the-adapter/src/mat/stream.rs:253-293`) decides with `small_len = word0 >> 16`. Non-zero means a
small element, and more than 4 is `Malformed::BadTag`. Otherwise `len` must fit in what is left of the enclosing
element, or the tag is `ElementBeyondParent`. The padding is $(-\text{len}) \bmod 8$ bytes, clamped to the parent's end,
because some writers end a parent without its last child's padding (`Stream::finish`, `stream.rs:310-317`).

Data type codes (`DataType`, `crates/the-adapter/src/mat/types.rs:87-142`):

| Code | Name       | Bytes | Code | Name           | Bytes |
| ---- | ---------- | ----- | ---- | -------------- | ----- |
| 1    | `miINT8`   | 1     | 9    | `miDOUBLE`     | 8     |
| 2    | `miUINT8`  | 1     | 12   | `miINT64`      | 8     |
| 3    | `miINT16`  | 2     | 13   | `miUINT64`     | 8     |
| 4    | `miUINT16` | 2     | 14   | `miMATRIX`     | -     |
| 5    | `miINT32`  | 4     | 15   | `miCOMPRESSED` | -     |
| 6    | `miUINT32` | 4     | 16   | `miUTF8`       | 1     |
| 7    | `miSINGLE` | 4     | 17   | `miUTF16`      | 2     |
|      |            |       | 18   | `miUTF32`      | 4     |

Codes 8, 10 and 11 are reserved, so `from_code` returns `None` for them.

## miMATRIX: the array element

Every non-empty `miMATRIX` opens with three sub-elements in a fixed order (`read_matrix_header`,
`crates/the-adapter/src/mat/parse.rs:69-129`), and then its class's payload:

```mermaid
flowchart LR
  tag["tag: miMATRIX, len"] --> flags["array flags: miUINT32, len 8"]
  flags --> dims["dimensions: miINT32, 4 bytes each"]
  dims --> name["name: miINT8"]
  name --> body{"class"}
  body -- numeric --> parts["real part, then imag if complex"]
  body -- char --> chars["char data: miUTF8/16/32, miUINT16, miUINT8 or miINT8"]
  body -- cell --> cells["numel child miMATRIX elements"]
  body -- struct --> fields["field-name width (miINT32), names (miINT8), then numel x fields child miMATRIX"]
```

The array flags are two `u32` words. Byte 0 of word 0 is the class and byte 1 holds the flags: `0x08` complex,
`0x04` global, `0x02` logical (`ArrayFlags`, `types.rs:445-451`). Class codes (`ArrayClass::from_code`,
`types.rs:244-257`, `NumericClass::from_code`, `types.rs:351-363`):

| Code   | Class                             | Code   | Class          |
| ------ | --------------------------------- | ------ | -------------- |
| 1      | cell                              | 6, 7   | double, single |
| 2      | struct                            | 8, 9   | int8, uint8    |
| 3      | object (refused)                  | 10, 11 | int16, uint16  |
| 4      | char                              | 12, 13 | int32, uint32  |
| 5      | sparse (refused)                  | 14, 15 | int64, uint64  |
| 16, 17 | function handle, opaque (refused) |        |                |

The start of `resultsZAB_NR.mat`'s element, inflated (Python `zlib` over the first 64 KiB after the outer tag):

```text
off  bytes (little-endian)            meaning
  0  0e000000 e0815c31                miMATRIX, len 828,146,144 inflated bytes
  8  06000000 08000000                array flags: miUINT32, 8 bytes
 16  02000000 00000000                class 2 = struct, no flags
 24  05000000 08000000                dims: miINT32, 8 bytes
 32  01000000 2c010000                1 x 300
 40  01000000 0c000000                name: miINT8, 12 bytes
 48  "sentenceData" 00000000          name + 4 bytes of padding
 64  05000400 0d000000                SMALL element: miINT32, len 4, value 13 (field-name width)
 72  01000000 1e010000                field names: miINT8, 286 bytes = 22 names x 13
 80  "content\0..." "rawData\0..."    content, rawData, mean_t1, ..., word, omissionRate, allFixations, wordbounds
```

The width of 13 arrives as a small element. The reader decodes it from the tag without an allocation
(`parse.rs:386-392`). Dims of up to 4 entries are decoded from a stack buffer into an inline `Dims`
(`STACK_DIMS`, `parse.rs:37`, `read_few_dims`, `parse.rs:144-163`; `INLINE_DIMS`, `types.rs:475`).

## miCOMPRESSED

```text
file:      | tag: 15, len = stored (compressed) bytes | zlib stream (len bytes, NOT padded) | next tag ...
inflated:  | tag: 14 (miMATRIX), len | flags | dims | name | payload ...                |
```

- The outer `len` counts compressed bytes. The next top-level tag starts right after them, unpadded
  (`file.rs:286`), while a plain `miMATRIX` is padded to 8 (`file.rs:282`).
- The zlib stream inflates to exactly one complete `miMATRIX` element, tag included. Anything else is
  `UnexpectedType` (`file.rs:304-312`).
- Offsets inside a compressed element count inflated bytes, so errors name both the element's file offset and the
  inflated offset (`Stream`, `stream.rs:88-109`).

## How the streaming reader walks a file

Nothing is inflated whole. The reader stacks three buffers, so a 1.4 GB file streams through a fixed amount of memory:

```mermaid
flowchart LR
  file["File or engine Source"] --> buf["BufReader, 1 MiB (FILE_BUFFER, file.rs:26)"]
  buf --> take["Take(stored_len): one element"]
  take --> zlib["ZlibDecoder (miCOMPRESSED) or plain"]
  zlib --> sbuf["BufReader, 256 KiB (STREAM_BUFFER, file.rs:29)"]
  sbuf --> stream["Stream: position, byte order, MATLAB path"]
  stream --> value["Value tree, or one StructElement at a time"]
```

```mermaid
sequenceDiagram
  participant A as adapter
  participant F as MatFile
  participant V as Variable
  participant S as Stream
  A->>F: MatFile::buffered(source) reads the 128-byte header
  A->>F: next_variable() or find(name)
  F->>F: seek to next tag, read 8 bytes, set next offset
  F->>S: Take + ZlibDecoder + 256 KiB BufReader
  S->>S: read inner miMATRIX tag, flags, dims, name
  F-->>A: Variable (header known, payload unread)
  alt whole value
    A->>V: read()
    V->>S: read_matrix_body, recursive up to MAX_DEPTH
  else struct array
    A->>V: into_struct_array() reads the field names
    loop each element
      A->>V: next_element()
      V->>S: one value per field
    end
  end
  Note over A,F: dropping a Variable unread skips it: the next call seeks past it
```

Payload reads (`read_values`, `stream.rs:335-372`):

- An inline (small) payload is copied out of the tag.
- A payload of at most 64 MiB is allocated once and read with one `read_exact` into a typed `Vec<T>`
  (`bytemuck::cast_slice_mut`), with no intermediate byte buffer. Large reads pass the 256 KiB buffer straight to the
  inflater.
- A larger payload grows in 64 MiB steps as bytes arrive, so a forged length runs out of input before it runs out of
  memory.
- When the file's byte order is not the machine's, values are swapped in place.

The reader is lossless. Each value keeps the storage type it was read from, floats compare bit for bit, and a zero-byte
`[]` (`Value::Empty`) stays distinct from a typed `0x0` (module doc, `crates/the-adapter/src/mat/mod.rs:8-10`).

## Bounds against forged files

| Bound                                     | Value                               | Where                           |
| ----------------------------------------- | ----------------------------------- | ------------------------------- |
| nesting depth                             | 32 (`MAX_DEPTH`)                    | `parse.rs:22`                   |
| elements of a struct array with no fields | $2^{20}$ (`MAX_FIELDLESS_ELEMENTS`) | `parse.rs:32`                   |
| children reserved before they are read    | 4096 (`RESERVE_CHILDREN`)           | `parse.rs:27`                   |
| one allocation before the bytes arrive    | 64 MiB (`WHOLE_ALLOCATION`)         | `stream.rs:15`                  |
| a child's length                          | at most what is left of its parent  | `read_tag`, `stream.rs:280-288` |

## Code

Stream a struct array element by element (the `mat` module doctest, `crates/the-adapter/src/mat/mod.rs:21-45`; it needs
the crate's `testing` feature for the in-memory writer):

```rust
use std::io::Cursor;

use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{Char, Dims, MatFile, Struct, Value};

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let trials = Value::Struct(Struct {
    dims: Dims::row(2),
    fields: vec!["content".into()],
    values: vec![Value::Char(Char::from_text("first")), Value::Char(Char::from_text("second"))],
  });
  let bytes = write_mat(&[("trials", &trials)], WriteOptions::default())?;

  let mut file = MatFile::from_reader(Cursor::new(bytes))?;
  let variable = file.find("trials")?.ok_or("the file holds it")?;
  let mut texts = Vec::new();
  for element in variable.into_struct_array()? {
    texts.push(element?.get("content").and_then(Value::as_char).map(Char::text));
  }
  assert_eq!(texts, [Some("first".to_owned()), Some("second".to_owned())]);
  Ok(())
}
```

Measure throughput on a file against the zlib ceiling: `crates/the-adapter/examples/mat_stream.rs` (run commands in
[examples.md](../examples.md#rust); `--synthetic 50` needs no data).
