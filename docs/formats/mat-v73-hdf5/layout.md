# MAT v7.3: the HDF5 bytes

This page follows the bytes of a MAT v7.3 file, from the first one the reader looks for to the samples of one
dataset. Start with [MAT v7.3](README.md) if you have not read it: it has the map of the file. How
the reader schedules its reads is on [MAT v7.3 reader](reader.md).

- [The superblock](#the-superblock)
- [Object headers and their messages](#object-headers-and-their-messages)
- [Groups: finding a member by name](#groups-finding-a-member-by-name)
- [Chunks and the chunk B-tree](#chunks-and-the-chunk-b-tree)
- [Filters: deflate and shuffle](#filters-deflate-and-shuffle)

The example file is the same one: `res/data/zuco2/Matlab files/resultsYAC_NR.mat`. The code is in
`crates/the-adapter/src/hdf5`.

## The superblock

The [superblock](../../glossary.md#superblock) is where reading starts. It begins with an 8-byte signature. The reader
looks for the signature at byte 0, then 512, 1024, 2048 and so on, doubling
(`crates/the-adapter/src/hdf5/file.rs`, `open_with`). In a MATLAB file it is at 512, after the header.

The bytes at 512 in the example file (`xxd -s 512 -l 96 <file>`):

```text
off   bytes                     field                                  what the reader does
  0   89 48 44 46 0d 0a 1a 0a   signature                              must match
  8   00                        superblock version 0                   0 or 1 only
  9   00 00 00 00               four version and reserved bytes        skipped
 13   08                        size of an address: 8 bytes            must be 2 to 8
 14   08                        size of a length: 8 bytes              must be 2 to 8
 15   00                        reserved                               skipped
 16   04 00 | 10 00             group leaf K 4 | group internal K 16   skipped
 20   00 00 00 00               file consistency flags                 skipped
 24   0x200                     base address (512)                     every address is relative to it
 32   0xffff_ffff_ffff_ffff     free-space address: undefined          ignored
 40   0x4fe4_bb0d               end-of-file address (1,340,390,157)    ignored
 48   0xffff_ffff_ffff_ffff     driver information: undefined          ignored
 56   0x0                       root entry: link name offset           ignored
 64   0x60                      root entry: object header address      kept: the root group
 72   01 00 00 00 | 00 00 00 00 cache type 1, reserved                 not used
 80   0x88 | 0x2a8              scratch: B-tree and heap addresses     not used (the header says them again)
 96                             end
```

Two things to take from it:

- **The [base address](../../glossary.md#base-address) is 512.** Every address in the file is an offset from it. The
  root group's header is at address `0x60`, so at byte 608 of the file.
- **Addresses and lengths are 8 bytes each** in this file. The reader accepts 2 to 8.

A version 1 superblock has 4 more bytes before the base address. Versions 2 and 3 are refused.

## Object headers and their messages

Every group and every dataset is an [object header](../../glossary.md#object-header): a short prefix, then a list of
[messages](../../glossary.md#message). The messages say what the object is.

```text
prefix (16 bytes): | version 1 | reserved | u16 message count | u32 reference count | u32 header size | padding |
message:           | u16 type | u16 body size | u8 flags | 3 reserved | body ... | padding to 8 |
```

The reader is `crates/the-adapter/src/hdf5/object.rs`, `object`. A version 2 header (it starts with `OHDR`) is
refused. Each message is handled like this:

| Type      | Message                                        | What the reader does                                      | Parser                                             |
| --------- | ---------------------------------------------- | --------------------------------------------------------- | -------------------------------------------------- |
| `0x0001`  | dataspace                                      | reads the shape, slowest dimension first                  | `crates/the-adapter/src/hdf5/message/space.rs`     |
| `0x0003`  | datatype                                       | integer, IEEE float, string, object reference, var-length | `crates/the-adapter/src/hdf5/message/dtype.rs`     |
| `0x0006`  | link (a new-style group)                       | refused                                                   |                                                    |
| `0x0008`  | data layout, version 3                         | compact, contiguous or chunked                            | `crates/the-adapter/src/hdf5/message/layout.rs`    |
| `0x000b`  | filter pipeline, version 1 or 2                | deflate (id 1) and shuffle (id 2); any other is refused   | `crates/the-adapter/src/hdf5/message/filters.rs`   |
| `0x000c`  | attribute                                      | name, type, shape and the data, kept inline               | `crates/the-adapter/src/hdf5/message/attribute.rs` |
| `0x0010`  | continuation                                   | adds one more block of messages to read                   |                                                    |
| `0x0011`  | symbol table                                   | a B-tree and a heap: the object is a group                |                                                    |
| `0x0015`  | attribute info (dense attributes)              | refused                                                   |                                                    |
| any other | fill value `0x0005`, change time `0x0012`, ... | skipped, unless its flags say "fail if unknown" (`0x80`)  |                                                    |

More rules:

- A header's chain of continuation blocks is bounded by `MAX_DEPTH`, 64 (`crates/the-adapter/src/hdf5/btree.rs`).
- A shared message (flag bit 1) on a dataspace, datatype, filter or attribute is refused. MATLAB's files share none.
- An object with a symbol table is a group. An object with a dataspace, a datatype and a layout is a dataset.
  Anything else is `Hdf5Error::Malformed`.

A real one: the header of `sentenceData(1).rawData`. It is at address `0x1b0f0`, so at byte 111,344. A short Python
script decoded it. It has 8 messages in 296 bytes:

| #   | Type                 | Body, decoded                                                          |
| --- | -------------------- | ---------------------------------------------------------------------- |
| 1   | `0x0001` dataspace   | version 1, rank 2, dims 4760 x 105 (MATLAB's `105 x 4760`, reversed)   |
| 2   | `0x0003` datatype    | class 1 (float), size 8: an IEEE double                                |
| 3   | `0x0005` fill value  | skipped                                                                |
| 4   | `0x000b` filters     | version 1, one filter: id 1 `deflate`, level 3                         |
| 5   | `0x0008` layout      | version 3, chunked, B-tree at `0x389e0`, chunks of 76 x 105, element 8 |
| 6   | `0x0012` change time | skipped                                                                |
| 7   | `0x000c` attribute   | `MATLAB_class` = `double`                                              |
| 8   | `0x000c` attribute   | `H5PATH` = `/#refs#/Of`                                                |

## Groups: finding a member by name

A group in this old format is a [symbol table](../../glossary.md#symbol-table): a B-tree that lists the members, and a
[local heap](../../glossary.md#local-heap) that holds their names.

```mermaid
flowchart LR
  oh["object header: symbol table message"] --> tree["B-tree node 'TREE', type 0"]
  oh --> heap["local heap 'HEAP': the names"]
  tree -- "level above 0" --> tree
  tree -- "level 0" --> snod["symbol node 'SNOD'"]
  snod --> entry["entry: name offset, object address"]
  entry -. "name offset" .-> heap
  entry --> child["the member's object header"]
```

The reader is `crates/the-adapter/src/hdf5/group.rs`, `for_each_member`. It first collects every (name offset,
address) pair. Only then does it borrow the heap's name bytes. So all the names cost one heap read.

In the example file the root header holds one symbol-table message: B-tree at `0x88`, heap at `0x2a8`. The B-tree
node at `0x88` reads `TREE`, type 0, level 0, 1 entry (`xxd -s 0x288 -l 32 <file>`). The root's members are `#refs#`
and `sentenceData`.

A node is visited once per walk. A forged tree that loops back on itself is `Hdf5Error::Malformed`
(`crates/the-adapter/src/hdf5/btree.rs`, `btree_head`).

## Chunks and the chunk B-tree

A large [dataset](../../glossary.md#dataset-hdf5) is stored in [chunks](../../glossary.md#chunk): equal blocks, each
compressed alone. A second kind of B-tree, the [chunk B-tree](../../glossary.md#chunk-b-tree), says where each chunk is.

```text
layout message, version 3, class 2 (chunked):
| version 3 | class 2 | u8 rank + 1 | B-tree address | u32 chunk dim, one per dimension | u32 element size |

B-tree node, type 1 (chunks):
| "TREE" | type 1 | level | u16 entries | left sibling | right sibling |
| key 0 | child 0 | key 1 | child 1 | ... | last key |
key: | u32 stored bytes | u32 filter mask | u64 offset, one per dimension | u64 0 |
```

A key is `8 + 8 x (rank + 1)` bytes long (`crates/the-adapter/src/hdf5/dataset/chunked/mod.rs`, `chunk_leaves`).

The example dataset, `rawData{1}`, is 4760 x 105 doubles in chunks of 76 x 105.

| Fact                                  | Value                       | From                                  |
| ------------------------------------- | --------------------------- | ------------------------------------- |
| chunks                                | 63                          | the B-tree node's entry count; h5py   |
| chunk 0, stored                       | 61,581 bytes                | its key in the B-tree node            |
| chunk 0, inflated                     | 76 x 105 x 8 = 63,840 bytes | arithmetic                            |
| last chunk starts at row              | 62 x 76 = 4712              | arithmetic; h5py `get_chunk_info(62)` |
| rows of the last chunk in the dataset | 4760 - 4712 = 48 of 76      | arithmetic                            |

The last chunk is an edge chunk: it is stored whole, but 28 of its rows lie past the end of the dataset.

**The chunks must tile the dataset.** Before any chunk is read, `check_grid` in the same file checks three things:

- every chunk lies on the chunk grid and inside the dataset;
- no two chunks claim the same cell of the grid;
- every cell has a chunk.

A missing chunk would read as the fill value. The reader does not make values up, so that is
`Hdf5Error::Unsupported`. Two chunks in one cell, or a chunk off the grid, is `Hdf5Error::Malformed`.

Because chunks never overlap, several can be inflated at once, each into its own part of the output.

**Whole rows.** In this dataset a chunk spans every dimension but the first. Such a chunk is a run of whole rows, so
it is one unbroken byte range of the output. The reader inflates it straight into place, with no copy.

Across the whole example file (h5py `visititems`):

| Datasets                                | Count   |
| --------------------------------------- | ------- |
| compact (the data sits in the header)   | 462,925 |
| chunked                                 | 4,798   |
| of those, deflated                      | 4,798   |
| of those, shuffled                      | 0       |
| of those, chunks are runs of whole rows | 3,571   |
| contiguous                              | 0       |

## Filters: deflate and shuffle

A [filter](../../glossary.md#filter) changes a chunk's bytes before they are stored. The reader undoes the filters in
reverse order. Each chunk has a filter mask; a set bit means that filter was skipped for this chunk.

The reader names five cases (`crates/the-adapter/src/hdf5/dataset/unfilter.rs`, `Pipeline`):

| Case                | To undo it                  | How the chunk gets to its place            |
| ------------------- | --------------------------- | ------------------------------------------ |
| `Plain`             | nothing                     | whole rows: read straight into place       |
| `Deflate`           | zlib inflate                | whole rows: inflated straight into place   |
| `Shuffle(n)`        | unshuffle `n`-byte elements | decoded into a scratch buffer, then copied |
| `DeflateShuffle(n)` | inflate, then unshuffle     | decoded into a scratch buffer, then copied |
| `Other`             | filter by filter            | decoded into a scratch buffer, then copied |

A `Plain` or `Deflate` chunk that is not a run of whole rows is also decoded into scratch and copied. A shuffle of
1-byte elements changes nothing, so it is dropped.

**Shuffle** stores byte 0 of every element, then byte 1 of every element, and so on. To undo it for $N$ elements of
$s$ bytes each:

$$\text{out}[e \cdot s + b] = \text{data}[b \cdot N + e], \qquad 0 \le e < N,\ 0 \le b < s$$

Bytes after the last whole element are copied as they are (`unshuffle` in the same file).

**Deflate.** A chunk's zlib stream must end, and must give exactly the chunk's size. More bytes, fewer bytes or a
stream cut short is `Hdf5Error::Malformed` (`crates/the-adapter/src/hdf5/dataset/inflate/mod.rs`, `inflate`). For an
edge chunk the rows past the dataset are still inflated, so the checksum is still verified. Then they are dropped.
