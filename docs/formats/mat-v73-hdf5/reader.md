# MAT v7.3: how the reader moves through a file

This page is about the reader's strategy: in what order it reads, what it keeps in memory, where threads help, and
what stops a forged file. For the format itself see [MAT v7.3](README.md) (the map) and
[MAT v7.3 layout](layout.md) (the bytes).

- [The reader's flow](#the-readers-flow)
- [In order or by address](#in-order-or-by-address)
- [Threads](#threads)
- [Memory the reader reuses](#memory-the-reader-reuses)
- [Bounds and constants](#bounds-and-constants)

The code is in `crates/the-adapter/src/hdf5`.

## The reader's flow

There are two kinds of read, and they take different roads.

| Kind     | What it is                                         | Road                                                             |
| -------- | -------------------------------------------------- | ---------------------------------------------------------------- |
| metadata | object headers, B-tree nodes, heaps: small, spread | a cache of 64 KiB blocks; callers borrow slices of it            |
| raw data | a chunk, or a contiguous matrix                    | read straight into the caller's buffer; never put into the cache |

So samples never push metadata out of the cache (`crates/the-adapter/src/hdf5/io/mod.rs`, `Reader`).

Reading one dataset (`crates/the-adapter/src/hdf5/dataset/mod.rs`, `read_as`):

```mermaid
flowchart TD
  plan["plan: list the chunks, check the size bound"] --> out["allocate the output once, in its final type"]
  out --> grid["check the chunks tile the dataset"]
  grid --> leaf{"next chunk, in B-tree order"}
  leaf -- "whole rows, stored plain" --> direct["read into its rows of the output"]
  leaf -- "whole rows, deflated" --> batch["add its stored bytes to the batch"]
  leaf -- "shuffled, or narrower than a row" --> one["decode alone, copy into place"]
  batch --> full{"batch would pass 32 MiB?"}
  full -- yes --> infl["inflate the batch"]
  full -- no --> leaf
  direct --> leaf
  one --> leaf
  leaf -- "no chunk left" --> infl
```

Step by step:

1. **Plan.** The chunk B-tree is walked once. The dataset's size is checked before anything is allocated: it may
   not exceed 4 GiB, nor 1032 times its stored bytes (1032 is zlib's own limit for one stored byte).
2. **Allocate once.** The output is one `Vec<T>` of the final type. Chunks inflate into it, so a sample matrix is
   never copied after inflation.
3. **Check the grid.** The chunks must tile the dataset. The rule is on the
   [layout page](layout.md#chunks-and-the-chunk-b-tree).
4. **Read each chunk**, in the order the B-tree lists them. A deflated chunk of whole rows is not inflated at once.
   Its stored bytes join a batch.
5. **Inflate the batch.** Each chunk inflates straight into its rows. An edge chunk is inflated with the batch;
   its rows past the dataset are dropped. A batch is inflated early when adding a chunk would take it past 32 MiB of
   stored bytes.

A compact dataset is copied out of the metadata cache. A contiguous one is one raw read into the output.

## In order or by address

HDF5 is read by address: the reader jumps to wherever the next object lies. That clashes with one thing. The
engine [fingerprints](../../glossary.md#fingerprint) a source file while it is parsed, and a fingerprint needs every
byte, in order, once.

So the reader has two modes (`crates/the-adapter/src/hdf5/io/mod.rs`, `read_direct`):

|                                    | [in order](../../glossary.md#in-order)                  | by address                         |
| ---------------------------------- | ------------------------------------------------------- | ---------------------------------- |
| when                               | the source is fingerprinted in this same pass           | the fingerprint is already known   |
| a read past everything read so far | first reads the gap before it, in pieces of up to 8 MiB | reads only its own bytes           |
| bytes read, for a MATLAB file      | about twice the file's size                             | a little more than the file's size |
| values decoded                     | the same                                                | the same                           |

Why about twice: MATLAB puts the root's references near the end of the file. So the first jump is across most of
the file, and in order that whole gap is read first. The later reads behind that point come from the operating
system's cache, or from disk once more.

The furthest byte read in order so far is the [frontier](../../glossary.md#frontier).

Who picks the mode:

- `Mat73File::from_source` asks the source: `Source::is_hashing` means in order. An adapter cannot get it wrong.
- `Mat73File::open` reads by address.
- `Mat73File::open_with(source, in_order)` takes the choice as an argument.

To see the bytes read both ways, for any file:

```sh
cargo run --release -p the-adapter --example mat73_read -- "res/data/zuco2/Matlab files/resultsYAC_NR.mat"
```

It reads one variable in order and by address, prints the bytes read and the time for each, and checks that both
decoded the same values. Its last line says how the parse moved through the file. How the engine decides is in
[The ingest engine](../../ingest/README.md).

## Threads

One file is read through one reader, on the thread that calls it. One step spreads over threads: inflating the
chunks of a large dataset (`crates/the-adapter/src/hdf5/dataset/inflate/mod.rs`, `inflate_batch`).

| Batch inflates to | What happens                                                                        |
| ----------------- | ----------------------------------------------------------------------------------- |
| less than 256 KiB | inflated on the calling thread                                                      |
| 256 KiB or more   | split in halves again and again with `rayon::join`, down to tasks of 32 KiB or more |

Where the tasks run:

- On the caller's rayon pool, when it has two or more threads.
- When that pool has one thread, on one pool that every reader in the process shares. It is built the first time a
  file needs it. It has at most 8 threads, or as many as the machine has cores, whichever is fewer. So many files
  read at once add at most 8 inflating threads in all.
- If no such pool can be built (one core), on the calling thread.

The bytes written are the same in every case. Chunks never overlap, so each task owns its own part of the output.
If several chunks fail, the error reported is the one nearest the start of the dataset, whichever thread met it.

Each thread keeps one inflater for its whole life and resets it for each chunk.

The values of a cell, and the elements of a struct array, are decoded one after another: every read goes through
the file's one reader. To overlap decoding with your own work, stream a struct array through `the_adapter::ahead`
([main page](README.md#reading-a-file)).

## Memory the reader reuses

A parse allocates its working buffers once and reuses them (`crates/the-adapter/src/hdf5/scratch.rs`, `Scratch`).
Each list that a forged file could grow is cut back to a bound before the next read.

| Buffer                                              | Kept between reads                         |
| --------------------------------------------------- | ------------------------------------------ |
| the block list of the header being read             | its room                                   |
| B-tree nodes visited and still to visit             | room for 1,024 nodes                       |
| a group's member list                               | room for 4,096 entries                     |
| a dataset's chunk list, and the grid bitmap         | room for 4,096 chunks                      |
| the batch of stored chunk bytes                     | at most 32 MiB                             |
| three one-chunk buffers (stored, shuffled, decoded) | at most 32 MiB each                        |
| the metadata cache                                  | 256 blocks of 64 KiB: 16 MiB per open file |
| decoded global heap collections                     | 64 of them, and at most 4 MiB              |

The global heap cache drops the collection used longest ago when it is full
(`crates/the-adapter/src/hdf5/heap.rs`, `Heaps`).

## Bounds and constants

| Constant            | Value   | File                                                 | Purpose                                                                     |
| ------------------- | ------- | ---------------------------------------------------- | --------------------------------------------------------------------------- |
| `MAX_DEPTH`         | 64      | `crates/the-adapter/src/hdf5/btree.rs`               | deepest B-tree, longest chain of header continuation blocks                 |
| `KEPT_NODES`        | 1,024   | `crates/the-adapter/src/hdf5/btree.rs`               | B-tree nodes whose bookkeeping stays allocated between walks                |
| `MAX_DATASET_BYTES` | 4 GiB   | `crates/the-adapter/src/hdf5/dataset/mod.rs`         | largest dataset decoded                                                     |
| `DEFLATE_MAX_RATIO` | 1032    | `crates/the-adapter/src/hdf5/dataset/mod.rs`         | most bytes one stored byte of a deflated chunk can inflate to               |
| `RAW_BATCH`         | 32 MiB  | `crates/the-adapter/src/hdf5/scratch.rs`             | stored chunk bytes held at once for inflating                               |
| `KEPT_LEAVES`       | 4,096   | `crates/the-adapter/src/hdf5/scratch.rs`             | chunk entries kept allocated between reads                                  |
| `PARALLEL_FROM`     | 256 KiB | `crates/the-adapter/src/hdf5/dataset/inflate/mod.rs` | inflated bytes from which a batch is shared with other threads              |
| `TASK_BYTES`        | 32 KiB  | `crates/the-adapter/src/hdf5/dataset/inflate/mod.rs` | fewest inflated bytes in one task of a shared batch                         |
| `WASTE`             | 8 KiB   | `crates/the-adapter/src/hdf5/dataset/inflate/mod.rs` | room the dropped end of an edge chunk is inflated into, piece by piece      |
| `OWN_THREADS`       | 8       | `crates/the-adapter/src/hdf5/dataset/inflate/mod.rs` | most threads in the pool all readers share                                  |
| `KEPT_SYMBOLS`      | 4,096   | `crates/the-adapter/src/hdf5/group.rs`               | member entries kept allocated between listings                              |
| `MAX_HEAPS`         | 64      | `crates/the-adapter/src/hdf5/heap.rs`                | global heap collections kept decoded                                        |
| `MAX_HEAP_BYTES`    | 4 MiB   | `crates/the-adapter/src/hdf5/heap.rs`                | bytes of global heap collections kept decoded                               |
| `BLOCK`             | 64 KiB  | `crates/the-adapter/src/hdf5/io/mod.rs`              | one block of the metadata cache; a read this long or longer skips the cache |
| `MAX_BLOCKS`        | 256     | `crates/the-adapter/src/hdf5/io/mod.rs`              | blocks the cache holds before it drops the least recently used              |
| `GAP_PIECE`         | 8 MiB   | `crates/the-adapter/src/hdf5/io/mod.rs`              | largest piece a gap is read in                                              |
| `KEPT_JOINED`       | 256 KiB | `crates/the-adapter/src/hdf5/io/mod.rs`              | buffer kept for metadata reads that span blocks                             |
| `INLINE_RANK`       | 4       | `crates/the-adapter/src/hdf5/message/space.rs`       | dimensions a `Shape` holds without allocating                               |
| `INLINE_BYTES`      | 22      | `crates/the-adapter/src/hdf5/message/attribute.rs`   | bytes of an attribute's name or value held without allocating               |

One more bound lives a level up, in `crates/the-adapter/src/mat73/file.rs`: `budget`, the number of values a file
may decode ([main page](README.md#how-matlab-values-sit-on-hdf5)).

To measure the reader on synthetic files, with heap use, compared against the previous run:

```sh
cargo bench -p the-bench --bench formats
```
