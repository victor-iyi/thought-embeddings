# MAT v5 (MATLAB `-v5`, `-v6`, `-v7`)

This page shows what a [MAT v5](../../glossary.md#mat-v5) file looks like, byte by byte, and what the reader in
`crates/the-adapter/src/mat` does with each part. ZuCo 1.0's results files are MAT v5.

A `-v7.3` file is a different format (HDF5). It has its own page: [MAT v7.3](../mat-v73-hdf5/README.md).

This page is the format. How the reader walks a file, what it checks, how fast it is and what stops a forged file
are on [MAT v5 reader](reader.md).

- [The file at a glance](#the-file-at-a-glance)
- [The 128-byte header](#the-128-byte-header)
- [Tags](#tags)
- [miMATRIX: one array](#mimatrix-one-array)
- [miCOMPRESSED: one zipped array](#micompressed-one-zipped-array)
- [Code](#code)

Every real byte on this page is from one file, `res/data/zuco1/Matlab files/resultsZAB_NR.mat`. Each number names the
command that prints it.

## The file at a glance

A file is a 128-byte header, then one [data element](../../glossary.md#data-element) per variable.

```text
offset 0     128                       next tag
       +-----+-------------------------+------------------------- ...
       | hdr | variable 1              | variable 2
       +-----+-------------------------+------------------------- ...
               tag (8 bytes) | payload
```

Each element starts with an 8-byte [tag](../../glossary.md#tag): a type and a length. The length tells the reader where
the next element starts. So the reader can skip a variable without reading it: it seeks to the next tag.

The example file holds one variable.

| Fact                 | Value                 | Printed by               |
| -------------------- | --------------------- | ------------------------ |
| file size            | 666,425,687 bytes     | `stat -f %z <file>`      |
| first tag, type      | 15 (`miCOMPRESSED`)   | `xxd -s 128 -l 8 <file>` |
| first tag, length    | 666,425,551 bytes     | the same command         |
| header + tag + bytes | 128 + 8 + 666,425,551 | equals the file size     |

## The 128-byte header

| Bytes        | Field                 | In the example file                                                            |
| ------------ | --------------------- | ------------------------------------------------------------------------------ |
| `[0, 116)`   | text, padded          | `MATLAB 5.0 MAT-file, Platform: PCWIN64, Created on: Wed May 30 15:27:47 2018` |
| `[116, 124)` | subsystem data offset | eight zero bytes                                                               |
| `[124, 126)` | version               | `00 01`, which reads as `0x0100` in the file's byte order                      |
| `[126, 128)` | endian indicator      | `IM`                                                                           |

Printed by `xxd -l 128 <file>`.

The reader is `crates/the-adapter/src/mat/file/header.rs`, `Header::parse`. It does four things:

- `IM` means little-endian and `MI` means big-endian. Anything else is `MatError::NotMat`.
- The version must be `0x0100`. A v7.3 file says `0x0200` and is refused here.
- A zero byte in the first 4 bytes is refused. That is what a MAT v4 file looks like.
- The text loses its trailing spaces and NULs. The subsystem offset is kept as stored.

Every number after the header is in the byte order the indicator names. The first variable starts at byte 128
(`crates/the-adapter/src/mat/file/mod.rs`, `HEADER_LEN`).

## Tags

Every element starts with two 4-byte words. There are two layouts, a normal one and a
[small](../../glossary.md#small-data-element) one.

![Two rows of bytes on one ruler. The normal element is 24 bytes: type, length, a 12-byte payload that spells
sentenceData, and 4 bytes of padding. The small element is 8 bytes: type, length and payload, with no padding. Bytes 2
and 3 are highlighted in both rows, and an arrow carries their value to a table: 0 is a normal element, 1 to 4 a small
one, 5 or more is refused.](../../img/fmt-mat-v5-tags.svg)

A normal element puts its type in the first word and its length in the second. Then comes the payload, then padding
up to a multiple of 8. If the upper 16 bits of the first word are 1 to 4, the element is small: those bits are the
length, and the payload sits in the second word with no padding.

The bytes in the figure are real. They are the variable's name and the field-name width after it, at offsets 40 and
64 of the [inflated dump](#mimatrix-one-array) below. The file is little-endian, so the upper 16 bits are bytes 2
and 3. In a big-endian file they are bytes 0 and 1.

The reader is `crates/the-adapter/src/mat/stream/mod.rs`, `read_tag`:

| Upper 16 bits of the first word | Element | What the reader does                                                          |
| ------------------------------- | ------- | ----------------------------------------------------------------------------- |
| 0                               | normal  | the length must fit in what is left of the parent, else `ElementBeyondParent` |
| 1 to 4                          | small   | the payload is copied out of the tag                                          |
| 5 or more                       | none    | `Malformed::BadTag`                                                           |

The padding is `(-len) mod 8` bytes. The reader skips it without looking at it. Some writers end a parent without
its last child's padding, so the padding is cut to what is left of the parent (`finish` in the same file).

Type codes (`crates/the-adapter/src/mat/types/data_type.rs`, `DataType`):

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

Codes 8, 10 and 11 are reserved by the format. `from_code` returns `None` for them.

## miMATRIX: one array

An [`miMATRIX`](../../glossary.md#mimatrix) element is one MATLAB array. Every non-empty one opens with three small
parts, always in this order. Then comes the data, whose shape depends on the class.

```mermaid
flowchart LR
  tag["tag: miMATRIX, length"] --> flags["array flags"]
  flags --> dims["dimensions"]
  dims --> name["name"]
  name --> body{"class"}
  body -- numeric --> parts["real part, then imaginary part if complex"]
  body -- char --> chars["the text's code units"]
  body -- cell --> cells["one child miMATRIX per item"]
  body -- struct --> fields["name width, field names, then one child miMATRIX per element and field"]
```

The three opening parts are read by `crates/the-adapter/src/mat/parse/header.rs`, `read_matrix_header`:

| Part                                         | Stored as                        | Notes                                               |
| -------------------------------------------- | -------------------------------- | --------------------------------------------------- |
| [array flags](../../glossary.md#array-flags) | `miUINT32`, exactly 8 bytes      | byte 0 is the class, byte 1 holds the flag bits     |
| dimensions                                   | `miINT32`, 4 bytes per dimension | none, or a negative one, is `Malformed::BadDims`    |
| name                                         | `miINT8` (or `miUINT8`)          | decoded only for a top-level variable, else skipped |

The flag bits are `0x08` complex, `0x04` global and `0x02` logical
(`crates/the-adapter/src/mat/types/class.rs`, `ArrayFlags`). Class codes, from `ArrayClass` in the same file:

| Code   | Class                             | Code   | Class          |
| ------ | --------------------------------- | ------ | -------------- |
| 1      | cell                              | 6, 7   | double, single |
| 2      | struct                            | 8, 9   | int8, uint8    |
| 3      | object (refused)                  | 10, 11 | int16, uint16  |
| 4      | char                              | 12, 13 | int32, uint32  |
| 5      | sparse (refused)                  | 14, 15 | int64, uint64  |
| 16, 17 | function handle, opaque (refused) |        |                |

A refused class is `MatError::Unsupported`, with the place it was found.

Here is the start of the example file's one element, after inflating. It was printed with Python's `zlib` over the
first 64 KiB after the outer tag.

```text
off  bytes (little-endian)            meaning
  0  0e000000 e0815c31                miMATRIX, length 828,146,144 (inflated bytes)
  8  06000000 08000000                array flags: miUINT32, 8 bytes
 16  02000000 00000000                class 2 = struct, no flags
 24  05000000 08000000                dimensions: miINT32, 8 bytes
 32  01000000 2c010000                1 x 300
 40  01000000 0c000000                name: miINT8, 12 bytes
 48  "sentenceData" 00000000          the name, then 4 bytes of padding
 64  05000400 0d000000                SMALL element: miINT32, length 4, value 13 (the field-name width)
 72  01000000 1e010000                field names: miINT8, 286 bytes = 22 names x 13
 80  "content\0..." "rawData\0..."    content, rawData, mean_t1, ..., word, omissionRate, allFixations, wordbounds
```

So the variable is `sentenceData`, a `1 x 300` [struct array](../../glossary.md#struct-array) with 22 fields.

## miCOMPRESSED: one zipped array

An [`miCOMPRESSED`](../../glossary.md#micompressed) element is a tag and a zlib stream. The stream inflates to one whole
`miMATRIX` element, its own tag included.

![Two rows of cells. The top row is the file: a 128-byte header, a tag (type miCOMPRESSED, length 666,425,551) and a
zlib stream of 666,425,551 bytes that ends the file at byte 666,425,687. An arrow says the stream inflates to the whole
bottom row: one miMATRIX element made of a tag (length 828,146,144), array flags, dimensions, a name and the fields,
ending at inflated byte 828,146,152.](../../img/fmt-mat-v5-compressed.svg)

The outer tag's length counts the stream's bytes as they are stored, and nothing pads the stream. The inner tag's
length counts inflated bytes. The numbers are those of the example file. The cells are not drawn to scale: the two
long ones carry a break mark.

Three rules follow, all in `crates/the-adapter/src/mat/file/variable.rs`, `Variable`:

- The next top-level tag starts right after the stream. A plain `miMATRIX` at the top level is padded to 8 bytes; a
  compressed one is not.
- The stream must hold exactly one `miMATRIX`. Anything else is `Malformed::UnexpectedType`.
- Offsets inside a compressed element count inflated bytes. An error names both the element's offset in the file
  and the inflated offset.

## Code

Stream a struct array element by element. The file is written in memory by the crate's `testing` feature.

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
  let reader = file.struct_array("trials")?.ok_or("the file holds it")?;
  let mut texts = Vec::new();

  for element in reader {
    texts.push(element?.get("content").and_then(Value::as_char).map(Char::text));
  }

  assert_eq!(texts, [Some("first".to_owned()), Some("second".to_owned())]);

  Ok(())
}
```

Two runnable programs show more. Both need no data when run with no argument:

```sh
cargo run -p the-adapter --example mat_tree     # the tree of a file: class, dims and storage of each value
cargo run -p the-adapter --example mat_stream   # parse speed against the zlib ceiling
```

The full list of examples is in [Examples](../../guide/examples.md).
