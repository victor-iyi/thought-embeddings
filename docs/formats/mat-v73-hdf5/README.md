# MAT v7.3 (HDF5)

A MATLAB `-v7.3` file is an [HDF5](../../glossary.md#hdf5) file with a MATLAB text header in front. This page shows
what such a file looks like and how to read one. The readers are `the_adapter::hdf5` (the container) and
`the_adapter::mat73` (MATLAB's values on top). They use no C library. ZuCo 2.0's results files are v7.3.

`mat73` gives the same `mat::Value` trees as the [MAT v5 reader](../mat-v5/README.md). So everything after the reader
works on either format.

- [The file at a glance](#the-file-at-a-glance)
- [The 512-byte MATLAB header](#the-512-byte-matlab-header)
- [How MATLAB values sit on HDF5](#how-matlab-values-sit-on-hdf5)
- [Reading a file](#reading-a-file)
- [Code](#code)

Two more pages go deeper:

| Page                         | What it holds                                                            |
| ---------------------------- | ------------------------------------------------------------------------ |
| [MAT v7.3 layout](layout.md) | the HDF5 bytes: superblock, object headers, groups, chunks, filters      |
| [MAT v7.3 reader](reader.md) | how the reader moves through a file: read order, threads, memory, bounds |

Every real byte on these pages is from one file, `res/data/zuco2/Matlab files/resultsYAC_NR.mat` (1,340,390,157
bytes, by `stat -f %z`). Bytes were printed with `xxd`. Counts over the whole file were made with h5py, from the
environment of `tools/parity`.

## The file at a glance

Nothing in an HDF5 file is found by position. A reader starts at one known place and follows addresses.

![A bar of the file shows the MATLAB header, the superblock, the root group, one dataset header and its chunk B-tree at
their byte offsets, joined by arrows. Below it are the dataset header's messages and the dataset's 63 chunks, the last
of which is only partly inside the dataset.](../../img/fmt-hdf5-file-map.svg)

The path a reader follows:

1. It starts at the [superblock](../../glossary.md#superblock), which gives the address of the root group.
2. It goes through the group's B-tree, by name, to a dataset's header.
3. The header's layout message leads to a second B-tree, with one entry per [chunk](../../glossary.md#chunk).

This dataset has 4760 rows in chunks of 76. So 62 chunks are full, and the last one,
the edge chunk, holds only 48 rows of data.

HDF5 lists MATLAB's dims in reverse, so a row here is one MATLAB column. MATLAB sees this dataset as
`sentenceData(1).rawData`, 105 x 4760. MATLAB, and this project's reader, reach it through an
[object reference](../../glossary.md#object-reference) held by `sentenceData`. `/#refs#/Of` is the same object's HDF5
name, and following that name leads to the same header.

How to read the figure:

- The bar is not to scale.
- An address is a byte offset minus 512. The superblock gives 512 as the
  [base address](../../glossary.md#base-address).
- The strip draws all 63 chunks in groups of ten.

MATLAB writes these files in HDF5's oldest format. h5py reports `libver ('earliest', 'v200')` for the example file.
The reader accepts exactly that subset. Anything else that is well formed is refused with a typed
`Hdf5Error::Unsupported`. It is never guessed at.

## The 512-byte MATLAB header

HDF5 lets a file start with a [user block](../../glossary.md#user-block): bytes HDF5 itself ignores. MATLAB puts its
header there. The first 128 bytes look like a MAT v5 header.

| Bytes        | Field            | In the example file (`xxd -l 128 <file>`)                                                         |
| ------------ | ---------------- | ------------------------------------------------------------------------------------------------- |
| `[0, 116)`   | text             | `MATLAB 7.3 MAT-file, Platform: PCWIN64, Created on: Thu Nov 21 12:47:29 2019 HDF5 schema 1.00 .` |
| `[116, 124)` | subsystem offset | eight zero bytes                                                                                  |
| `[124, 126)` | version          | `00 02`, which reads as `0x0200`                                                                  |
| `[126, 128)` | endian           | `IM`                                                                                              |
| `[128, 512)` | padding          | (to the superblock at 512)                                                                        |

Opening a file (`crates/the-adapter/src/mat73/file.rs`, `open_with`) does three things:

1. It finds the superblock and reads it.
2. It reads the first 116 bytes of the user block, trims NULs and spaces, and checks that the text starts with
   `MATLAB 7.3 MAT-file` (`crates/the-adapter/src/mat73/mod.rs`, `MAGIC`). If not, the error is
   `Mat73Error::NotMat73`.
3. It reads the root group and keeps the names and addresses of its members.

So listing the variables afterwards reads nothing more.

## How MATLAB values sit on HDF5

Each variable is a member of the root group. An attribute named `MATLAB_class` says what it is.

```mermaid
flowchart TD
  member["root member, or the target of a reference"] --> cls{"MATLAB_class"}
  cls -- "double, single, int*, uint*" --> num["a dataset of that type: Numeric"]
  cls -- char --> chr["a dataset of uint16 code units: Char"]
  cls -- logical --> lg["a dataset of uint8: Logical"]
  cls -- cell --> cell["a dataset of object references: each target is decoded"]
  cls -- struct --> st{"a group"}
  st -- "1 x 1" --> one["its members are the field values"]
  st -- "array" --> arr["each field is a dataset of references, one per element"]
  cls -- "canonical empty" --> empty["Value::Empty (v5's zero-byte [])"]
```

| Rule               | What the file does                                                                                 |
| ------------------ | -------------------------------------------------------------------------------------------------- |
| dims               | HDF5 lists MATLAB's dims in reverse. So the bytes are already in MATLAB's column-major order.      |
| field order        | The `MATLAB_fields` attribute gives it. Its strings live in the [global heap].                     |
| referenced objects | They live in a hidden group, `#refs#`. Names starting with `#` are not listed as variables.        |
| an empty array     | A dataset marked `MATLAB_empty`. Its data holds the dims.                                          |
| a value never set  | One shared object of class `canonical empty`. Every unset struct field points at it.               |
| storage type       | The class's own type. A char is stored as `uint16` code units, so its storage reads as `miUINT16`. |

[global heap]: ../glossary.md#global-heap

What the reader refuses, as `Mat73Error::Unsupported` with the MATLAB path of the value
(`crates/the-adapter/src/mat73/value.rs`, `decode`):

- complex, sparse, object and function-handle values;
- a value marked `MATLAB_sparse` or `MATLAB_object_decode`.

Two guards stop a forged file:

- **A value budget.** References may share objects, so a few objects could decode as a huge number of values. A
  file of `len` bytes may decode at most `max(len / 16, 2^20)` values (`crates/the-adapter/src/mat73/file.rs`,
  `budget`).
- **A depth limit.** Values nest at most 32 deep, the same `MAX_DEPTH` as the v5 reader.

The classes in the example file, counted with h5py's `visititems`:

| `MATLAB_class`                      | Objects |
| ----------------------------------- | ------- |
| `double`                            | 431,852 |
| `cell`                              | 6,548   |
| `char`                              | 5,300   |
| `struct` (groups)                   | 501     |
| `canonical empty`                   | 1       |
| none (datasets of field references) | 24,022  |

## Reading a file

All of these are in `crates/the-adapter/src/mat73`.

| You want                                    | Call                                     | Notes                                         |
| ------------------------------------------- | ---------------------------------------- | --------------------------------------------- |
| to open bytes in memory, or a plain file    | `Mat73File::open`                        | reads only what the parse needs               |
| to open a unit's source inside an adapter   | `Mat73File::from_source`                 | picks the read order the source needs         |
| to pick the read order yourself             | `Mat73File::open_with(source, in_order)` | see [the reader page](reader.md)              |
| the variable names                          | `variables` or `list`                    | reads nothing: the names were read at open    |
| one variable, whole                         | `read(name)`                             | `None` if the file has no such variable       |
| a large struct array, one element at a time | `struct_array(name)`                     | an iterator; memory is bounded by one element |

About `struct_array` (`crates/the-adapter/src/mat73/structs.rs`, `StructArray`):

- The field references are read once. Each element's values are read only when it is asked for.
- It is an iterator. So `the_adapter::ahead` can decode the next element while the caller works on the current one.
- `skip_to(index)` reads nothing, because elements are found by address. A reader can start at any element.
- A variable of another class is `Mat73Error::WrongClass`.
- An empty struct array streams no element. It is not an error.

## Code

Read a v7.3 file written in memory. The crate's `testing` feature provides the writer.

```rust
use std::io::Cursor;

use the_adapter::mat::{Data, Numeric, Value};
use the_adapter::mat73::Mat73File;
use the_adapter::mat73::testing::{WriteOptions, write_mat73};

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let value = Value::Numeric(Numeric::new([2, 3], Data::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])));
  let bytes = write_mat73(&[("v", &value)], WriteOptions::default())?;

  // Nothing fingerprints a Cursor, so read only what the parse needs.
  let mut file = Mat73File::open(Cursor::new(bytes))?;

  assert!(file.header().starts_with("MATLAB 7.3 MAT-file"));
  assert_eq!(file.list()?, ["v"]);
  assert_eq!(file.read("v")?, Some(value));

  Ok(())
}
```

The doctest of `crates/the-adapter/src/hdf5/mod.rs` reads the same kind of file one level down, at the HDF5 level.
It shows the reversed shape: a MATLAB `1 x 3` is HDF5 `[3, 1]`.

Two runnable programs show more. Both need no data when run with no argument:

```sh
cargo run -p the-adapter --example hdf5_walk    # the superblock, then every group, dataset and attribute
cargo run -p the-adapter --example mat73_read   # reads a variable in order and as needed, and counts the bytes
```

The reader is also tested on a file it did not write: `crates/the-adapter/tests/fixtures/libhdf5.mat` was written by
libhdf5 through h5py, and `crates/the-adapter/tests/mat73_libhdf5.rs` reads it back.

The full list of examples is in [Examples](../../guide/examples.md).
