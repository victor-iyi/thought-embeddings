# MAT v7.3 (HDF5)

What a MATLAB `-v7.3` file looks like and how `the_adapter::hdf5` and `the_adapter::mat73` read it without the HDF5 C
library. ZuCo 2.0's results files are v7.3 (`crates/the-data/src/zuco2/mod.rs:238` opens them with
`Mat73File::open_with`). `mat73` yields the same `mat::Value` trees as the [MAT v5 reader](mat-v5.md), so everything
downstream reads either format.

- [File map](#file-map)
- [The 512-byte MATLAB header](#the-512-byte-matlab-header)
- [Superblock version 0](#superblock-version-0)
- [Object headers and their messages](#object-headers-and-their-messages)
- [Groups: symbol tables](#groups-symbol-tables)
- [Chunked layout and the chunk B-tree](#chunked-layout-and-the-chunk-b-tree)
- [Filters: deflate and shuffle](#filters-deflate-and-shuffle)
- [MATLAB on top: `MATLAB_class` and friends](#matlab-on-top-matlab_class-and-friends)
- [The reader's flow](#the-readers-flow)
- [Bounds and constants](#bounds-and-constants)
- [Code](#code)

Every real-file byte below is from `res/data/zuco2/Matlab files/resultsYAC_NR.mat` (1,340,390,157 bytes, `stat -f %z`),
read with `xxd`, and with h5py from `tools/parity`'s environment (`uv run --project tools/parity python -I ...`).

## File map

```text
0          512                608                              file end
+----------+------------------+-------- ... ----------------------+
| MATLAB   | superblock v0    | object headers, B-tree nodes,     |
| header   | (96 bytes here)  | local/global heaps, chunk data    |
+----------+------------------+-------- ... ----------------------+
            ^ base address: every HDF5 address is relative to 512
```

MATLAB writes its v7.3 files with HDF5's earliest format (h5py reports `libver ('earliest', 'v200')` for this file).
The reader accepts exactly that subset, and anything else well formed is a typed `Hdf5Error::Unsupported`
(module doc, `crates/the-adapter/src/hdf5/mod.rs:1-8`).

## The 512-byte MATLAB header

The header is HDF5's user block. Its first 128 bytes mirror a v5 header:

| Bytes        | Field            | `resultsYAC_NR.mat`                                                                               |
| ------------ | ---------------- | ------------------------------------------------------------------------------------------------- |
| `[0, 116)`   | text             | `MATLAB 7.3 MAT-file, Platform: PCWIN64, Created on: Thu Nov 21 12:47:29 2019 HDF5 schema 1.00 .` |
| `[116, 124)` | subsystem offset | `00 x 8`                                                                                          |
| `[124, 126)` | version          | `00 02` (0x0200)                                                                                  |
| `[126, 128)` | endian           | `IM`                                                                                              |
| `[128, 512)` | zero padding     |                                                                                                   |

`Mat73File::open_with` reads the user block (the bytes before the base address), takes at most 116 bytes, trims NULs
and spaces, and requires the prefix `MAGIC = "MATLAB 7.3 MAT-file"` (`crates/the-adapter/src/mat73/mod.rs:59`,
`mod.rs:164-178`).

## Superblock version 0

`Hdf5File::open_with` looks for the signature `\x89HDF\r\n\x1a\n` (`hdf5/mod.rs:57`) at 0, 512, 1024, 2048 and so on,
doubling, and accepts superblock versions 0 and 1 (`hdf5/mod.rs:374-427`). The bytes at 512 in the real file:

```text
off   bytes                     field                                  reader
  0   89 48 44 46 0d 0a 1a 0a   signature                              matched
  8   00                        superblock version 0                   0 or 1 only
  9   00 00 00                  free-space, root symbol, reserved      skipped
 12   00                        shared header version                  skipped
 13   08                        size of offsets: 8 bytes               2..=8
 14   08                        size of lengths: 8 bytes               2..=8
 15   00                        reserved
 16   04 00 | 10 00             group leaf K 4 | group internal K 16   skipped
 20   00 00 00 00               file consistency flags                 skipped
 24   0x200                     base address (512)                     every address is relative to it
 32   0xffff_ffff_ffff_ffff     free-space address: undefined          ignored
 40   0x4fe4_bb0d               end-of-file address (1,340,390,157)    ignored
 48   0xffff_ffff_ffff_ffff     driver information: undefined          ignored
 56   0x0                       root entry: link name offset           ignored
 64   0x60                      root entry: object header address      -> root group
 72   01 00 00 00 | 00 00 00 00 cache type 1, reserved                 skipped
 80   0x88 | 0x2a8              scratch: B-tree, local heap addresses  (read again from the header)
 96                             end (24 + 4x8 + 8 + 8 + 24 bytes)
```

The fixed part is 24 bytes for version 0 and 28 for version 1 (`fixed = 24 + if version == 1 { 4 } else { 0 }`,
`hdf5/mod.rs:403`).

## Object headers and their messages

Every group or dataset is a version 1 object header (`Hdf5File::object`, `hdf5/mod.rs:476-501`). A version 2 header
(`OHDR`) is refused.

```text
prefix (16 bytes): | ver=1 | rsvd | u16 message count | u32 refcount | u32 header size | pad to 16 |
message:           | u16 type | u16 body size | u8 flags | 3 reserved | body ... | pad to 8 |
```

`walk_header` (`hdf5/mod.rs:505-537`) reads messages from blocks. A continuation message adds a block, and the chain is
bounded by `MAX_DEPTH`. `Parts::message` (`hdf5/mod.rs:285-319`) interprets each message:

| Type      | Message                                                | Reader                                                          | Parser               |
| --------- | ------------------------------------------------------ | --------------------------------------------------------------- | -------------------- |
| `0x0001`  | dataspace                                              | shape (slowest first)                                           | `message.rs:261-282` |
| `0x0003`  | datatype                                               | int, IEEE float, string, reference, var-len; little-endian only | `message.rs:69-125`  |
| `0x0006`  | link (new-style group)                                 | refused: `Unsupported`                                          |                      |
| `0x0008`  | data layout v3                                         | compact, contiguous or chunked                                  | `message.rs:324-355` |
| `0x000b`  | filter pipeline v1/v2                                  | deflate (1) and shuffle (2); any other filter refused           | `message.rs:367-409` |
| `0x000c`  | attribute                                              | name, type, space, inline data                                  | `message.rs:545-581` |
| `0x0010`  | continuation                                           | adds a block to walk                                            | `mod.rs:525-530`     |
| `0x0011`  | symbol table                                           | B-tree and local heap: a group                                  | `mod.rs:300-305`     |
| `0x0015`  | attribute info (dense)                                 | refused                                                         |                      |
| any other | (fill value `0x0005`, modification time `0x0012`, ...) | skipped, unless flagged fail-if-unknown (`0x80`)                |                      |

A shared message (flag bit 1) on a dataspace, datatype, filter or attribute is refused, and MATLAB's files share none
(`mod.rs:287-293`).

The real header of `sentenceData.rawData{1}` (h5py address 0x1b0f0, plus the 512-byte base), decoded by a scratch
Python script, has 8 messages in 296 bytes:

| #   | Type                       | Body (decoded)                                                                  |
| --- | -------------------------- | ------------------------------------------------------------------------------- |
| 1   | `0x0001` dataspace         | version 1, rank 2, dims 4760 x 105 (MATLAB `105 x 4760`, reversed)              |
| 2   | `0x0003` datatype          | class 1 (float), size 8: IEEE double                                            |
| 3   | `0x0005` fill value        | skipped                                                                         |
| 4   | `0x000b` filters           | version 1, 1 filter: id 1 `deflate`, level 3                                    |
| 5   | `0x0008` layout            | version 3, class 2 (chunked), rank 3, B-tree 0x389e0, chunk 76 x 105, element 8 |
| 6   | `0x0012` modification time | skipped                                                                         |
| 7   | `0x000c` attribute         | `MATLAB_class` = `double`                                                       |
| 8   | `0x000c` attribute         | `H5PATH` = `/#refs#/Of`                                                         |

## Groups: symbol tables

```mermaid
flowchart LR
  oh["object header: symbol table msg (0x0011)"] --> tree["B-tree v1 node 'TREE', type 0"]
  oh --> heap["local heap 'HEAP': names"]
  tree -- "level > 0: children" --> tree
  tree -- "level 0: children" --> snod["symbol node 'SNOD': count entries"]
  snod --> entry["entry: name offset, object header address, 24 B cache/scratch"]
  entry -. "name offset" .-> heap
  entry --> child["member's object header"]
```

`members` (`hdf5/mod.rs:545-598`) collects every symbol node, then every (name offset, address) pair. Only then does it
borrow the heap's name bytes from the cache, so the names cost one heap read. In the real file the root header is one
symbol-table message (B-tree 0x88, heap 0x2a8), and the root B-tree node at 0x88 is `TREE`, type 0, level 0, 1 entry
(`xxd -s 0x288`). The root's members are `#refs#` and `sentenceData`.

## Chunked layout and the chunk B-tree

```text
layout message v3, class 2:
| ver=3 | class=2 | u8 rank+1 | B-tree address | u32 chunk dim x rank | u32 element size |

B-tree v1 node (type 1, chunks):
| "TREE" | type=1 | level | u16 entries | left sibling | right sibling |
| key 0 | child 0 | key 1 | child 1 | ... | key entries |
key: | u32 stored bytes | u32 filter mask | u64 offset x rank | u64 0 (element offset) |
```

The key length is $8 + 8\thinspace(\text{rank} + 1)$ bytes (`chunk_leaves`, `hdf5/mod.rs:675-705`). A node is visited once per
traversal, so a forged tree that loops is `Malformed` (`btree_head`, `hdf5/mod.rs:626-650`).

Each chunk must lie on the chunk grid and inside the dataset (`check_offsets`, `hdf5/mod.rs:1039-1054`), and no
offset may appear twice (`place_chunks`, `hdf5/mod.rs:877-940`). So distinct chunks never overlap, which is what lets
parallel inflation write disjoint ranges.

A chunk whose shape covers every dimension but the first is a run of whole rows: one contiguous byte range of the
output. In the real example, `rawData{1}` (4760 x 105 doubles, chunks of 76 x 105) has 63 chunks (h5py
`get_num_chunks`). The first chunk stores 61,581 bytes for $76 \times 105 \times 8 = 63{,}840$ inflated. The last
starts at row 4712, so only $4760 - 4712 = 48$ of its 76 rows are inside the dataset: it is an edge chunk.

Across the whole file (h5py `visititems`): 462,925 datasets are compact and 4,798 are chunked, all deflated, none
shuffled. 3,571 of the chunked ones have chunks spanning every dimension but the first. No dataset is contiguous.

## Filters: deflate and shuffle

Filters are undone in reverse write order, skipping those whose bit is set in the chunk's filter mask
(`pipeline`, `hdf5/mod.rs:231-248`):

| Pipeline            | Undo                                | Path                                                      |
| ------------------- | ----------------------------------- | --------------------------------------------------------- |
| `Plain`             | none                                | read straight into place                                  |
| `Deflate`           | zlib inflate (`flate2::Decompress`) | inflate straight into place (whole rows), or into scratch |
| `Shuffle(n)`        | unshuffle `n`-byte elements         | scratch, then copy                                        |
| `DeflateShuffle(n)` | inflate, then unshuffle             | scratch, then copy                                        |
| `Other`             | filter by filter (`unfilter`)       | general path                                              |

A shuffle of 1-byte elements is dropped as a no-op. Shuffle stores every element's byte 0, then every byte 1, and so on.
Unshuffling an $N$-element chunk of $s$-byte elements is

$$\text{out}[e \cdot s + b] = \text{data}[b \cdot N + e], \qquad 0 \le e < N,\ 0 \le b < s,$$

with any trailing bytes past the last whole element copied as they are (`unshuffle`, `hdf5/mod.rs:1213-1225`).

`inflate` (`hdf5/mod.rs:1123-1158`) requires the zlib stream to reach `StreamEnd` and fill its destination exactly.
A stream that inflates to more, or that is cut short, is `Malformed`.

## MATLAB on top: `MATLAB_class` and friends

```mermaid
flowchart TD
  member["root member or reference target"] --> cls{"MATLAB_class"}
  cls -- "double, single, int*, uint*" --> num["dataset of that HDF5 type -> Numeric"]
  cls -- char --> chr["uint16 code units -> Char (storage miUINT16)"]
  cls -- logical --> lg["uint8 -> Logical"]
  cls -- cell --> cell["dataset of object references -> each target decoded"]
  cls -- struct --> st{"group"}
  st -- "1 x 1" --> one["members are the field values"]
  st -- array --> arr["each field a dataset of references, one per element"]
  cls -- "canonical empty" --> empty["Value::Empty (v5's zero-byte [])"]
  num & chr & lg --> e{"MATLAB_empty != 0?"}
  e -- yes --> dims["data holds the dims: an empty array"]
```

- HDF5 lists MATLAB's dims in reverse, so the bytes are already column-major (`mat73/mod.rs:4-7`).
- `MATLAB_fields` gives the field order. It is a variable-length attribute whose strings live in the global heap
  (`GCOL` collections, read through `heap`, `hdf5/mod.rs:1003-1034`, at most `MAX_HEAPS` = 64 kept).
- Referenced objects live in the hidden `#refs#` group, which `list` hides (`mat73/mod.rs:203-212`).
- Complex, sparse, object and function-handle values are `Unsupported` (`mat73/mod.rs:283-288`).
- Classes are matched on the attribute's bytes, without allocating (`Class::from_name`, `mat73/mod.rs:593-612`).
- Values per file are budgeted at $\max(\text{len}/16,\ 2^{20})$, against shared-reference bombs (`budget`,
  `mat73/mod.rs:134-140`).

In the real file, classes counted by h5py: 431,852 `double`, 6,548 `cell`, 5,300 `char`, 1 `canonical empty`, and
24,022 datasets with no `MATLAB_class` (struct-array field reference datasets and the like).

## The reader's flow

```mermaid
flowchart TD
  open["Mat73File::open_with(source, in_order)"] --> mode{"in_order? (engine passes Source::is_hashing)"}
  mode -- "true: source is hashing" --> io1["every read past the frontier first reads the gap, in order, 8 MiB pieces"]
  mode -- "false: fingerprint known" --> io2["read only the bytes asked for"]
  io1 & io2 --> meta["metadata: 64 KiB blocks, LRU cache of 256 (16 MiB), served as borrowed slices"]
  meta --> ds["dataset: plan (B-tree leaves, size bound) -> one output Vec&lt;T&gt;"]
  ds --> leaf{"for each chunk, in leaf order"}
  leaf -- "whole rows + Plain" --> direct["read_into straight into its rows of the output"]
  leaf -- "whole rows + Deflate" --> batch["append stored bytes to the batch (raw), note its rows"]
  leaf -- "edge or shuffled" --> one["read into chunk_raw, decode into scratch, copy the clipped rows"]
  batch --> full{"batch over RAW_BATCH (32 MiB)?"}
  full -- yes --> infl
  full -- no --> leaf
  leaf -- "no more chunks" --> infl["inflate_batch"]
  infl --> par{"batch inflates to at least PARALLEL_FROM (1 MiB)?"}
  par -- yes --> thr["split_at_mut into disjoint row ranges; std::thread::scope, up to MAX_THREADS (8) inflaters"]
  par -- no --> seq["one reused inflater"]
  thr & seq --> into["each chunk inflates straight into its rows: no intermediate copy"]
```

In order vs out of order (`hdf5/io.rs:8-14`, `Reader::read_direct`, `io.rs:281-290`, `catch_up`, `io.rs:242-254`):

|                                                    | in order (`true`)                                                                                         | out of order (`false`)        |
| -------------------------------------------------- | --------------------------------------------------------------------------------------------------------- | ----------------------------- |
| when                                               | the engine's source is hashing (first ingest)                                                             | the fingerprint is cached     |
| a read past everything read so far                 | first reads the gap from the frontier, in up to 8 MiB pieces (each hashed on several cores by the source) | reads only its own bytes      |
| bytes read, `resultsYAC_NR.mat` (1,340,390,157 B)  | 2925.2 MB: 2.18 per file byte                                                                             | 1585.1 MB: 1.18 per file byte |
| bytes read, `resultsYDR_TSR.mat` (1,085,815,679 B) | 2362.4 MB: 2.18 per file byte                                                                             | 1277.0 MB: 1.18 per file byte |
| values decoded                                     | the same                                                                                                  | the same                      |

The bytes read are what `crates/the-adapter/examples/mat73_read.rs` prints for each file (`cargo run --release -p
the-adapter --example mat73_read -- <file>`). MATLAB puts the root's references near the end of the file, so in order
the first gap is most of the file. The parse's later reads behind it come back from the OS cache, or from disk once
more (`io.rs:10-14`).

Raw data never enters the metadata cache. `read_into` copies from cached blocks only when every block it touches is
already cached (`io.rs:163-190`).

Memory the flow reuses (`Scratch`, `hdf5/mod.rs:182-200`): header block list, B-tree visited set, one inflater per
thread, the batch buffer `raw` (shrunk back to `RAW_BATCH` after each dataset), the pending list, and three one-chunk
buffers. A parse allocates its working buffers once. `read_as::<T>` inflates into the final `Vec<T>` through
`bytemuck::cast_slice_mut`, so a sample matrix is never copied after inflation (`hdf5/mod.rs:725-745`).

## Bounds and constants

| Constant            | Value  | Where                 | Purpose                                                                                  |
| ------------------- | ------ | --------------------- | ---------------------------------------------------------------------------------------- |
| `MAX_DEPTH`         | 64     | `hdf5/mod.rs:85`      | deepest B-tree, longest continuation chain                                               |
| `MAX_DATASET_BYTES` | 4 GiB  | `hdf5/mod.rs:89`      | largest dataset decoded; also bounded by stored bytes x 1032                             |
| `MAX_HEAPS`         | 64     | `hdf5/mod.rs:92`      | global heap collections kept decoded                                                     |
| `RAW_BATCH`         | 32 MiB | `hdf5/mod.rs:97`      | stored chunk bytes held at once for inflating                                            |
| `PARALLEL_FROM`     | 1 MiB  | `hdf5/mod.rs:102`     | inflated bytes before a batch goes multi-threaded                                        |
| `MAX_THREADS`       | 8      | `hdf5/mod.rs:107`     | inflate threads per file (min with available parallelism), so up to 8 x jobs per process |
| `BLOCK`             | 64 KiB | `hdf5/io.rs:22`       | metadata cache block; longer reads bypass the cache                                      |
| `MAX_BLOCKS`        | 256    | `hdf5/io.rs:27`       | 16 MiB of cached metadata per open file                                                  |
| `GAP_PIECE`         | 8 MiB  | `hdf5/io.rs:32`       | largest in-order gap read                                                                |
| `INLINE_RANK`       | 4      | `hdf5/message.rs:130` | `Shape` dims held without allocating                                                     |
| `INLINE_BYTES`      | 22     | `hdf5/message.rs:414` | attribute names and values held inline                                                   |

## Code

Read a v7.3 file written in memory, out of order (the `testing` feature provides the writer):

```rust
use std::io::Cursor;

use the_adapter::mat::{Data, Numeric, Value};
use the_adapter::mat73::Mat73File;
use the_adapter::mat73::testing::{WriteOptions, write_mat73};

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let value = Value::Numeric(Numeric::new([2, 3], Data::F64(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])));
  let bytes = write_mat73(&[("v", &value)], WriteOptions::default())?;

  // Nothing fingerprints a Cursor, so read only what the parse needs.
  let mut file = Mat73File::open_with(Cursor::new(bytes), false)?;
  assert!(file.header().starts_with("MATLAB 7.3 MAT-file"));
  assert_eq!(file.list()?, ["v"]);
  assert_eq!(file.read("v")?, Some(value));
  Ok(())
}
```

The HDF5 level directly (the `hdf5` module doctest, `hdf5/mod.rs:16-38`) shows the reversed shape: a MATLAB `1 x 3`
is HDF5 `[3, 1]`.
