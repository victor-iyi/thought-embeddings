# The ZuCo L2 layout

L2 is the canonical form of one ZuCo results file: lossless, generic and schema-driven. Every value of every field
keeps its MATLAB class, storage type, dims and presence (missing, a zero-byte `[]`, or a value); NaNs are kept bit for
bit. Both corpora write the same layout; only the sample columns' float width differs (`f32` for ZuCo 1.0, `f64` for
ZuCo 2.0). The layout is defined in `crates/the-data/src/zuco/layout.rs`, version `LAYOUT_VERSION = 2`
(`layout.rs:29`). How the corpora differ and how L2 is keyed is in [zuco.md](zuco.md).

- [The tree](#the-tree)
- [Sample columns](#sample-columns)
- [The index tables](#the-index-tables)
- [The value tree: fields/](#the-value-tree-fields)
- [Codes](#codes)
- [Where a fixation's EEG lives](#where-a-fixations-eeg-lives)
- [Reading it](#reading-it)

## The tree

One L2 artifact per results file. The sizes are those of `resultsZAB_NR.mat` (ZuCo 1.0, 666,425,687 bytes) and
`resultsYAC_NR.mat` (ZuCo 2.0, 1,340,390,157 bytes) in the pinned store, read from each artifact's `manifest.json`.

```text
<artifact>/                       zuco1 ZAB_NR       zuco2 YAC_NR    group
├── samples/                                                         samples/
│   ├── eeg.npy                   318,152,416 B      546,528,256 B
│   ├── eeg_own.npy                 4,535,896 B        4,019,296 B
│   ├── eeg_prefix.npy             14,222,356 B       51,328,096 B
│   └── et.npy                      9,775,744 B       17,627,072 B
├── index/                                                           index/
│   ├── sentences.npy                  11,296 B           12,472 B
│   └── segments.npy                  791,424 B          564,736 B
├── fields/                                                          fields/
│   ├── fields_index.npy           20,885,728 B       15,771,616 B
│   ├── fields_kinds.npy            3,266,851 B        2,467,771 B
│   ├── dims.npy                    4,705,880 B        3,557,704 B
│   ├── blocks.npy                  2,758,048 B        2,037,184 B
│   ├── fields.zst                 37,146,707 B       45,617,922 B   bulk value blocks, one zstd frame
│   ├── small.zst                      36,287 B           37,864 B   char and one-element blocks, one zstd frame
│   └── schema.json                    49,121 B           46,444 B
└── report.json                        26,380 B           26,557 B   counts (outside every group)
```

- Every `.npy` is NPY v1.0, little-endian, C order, data at byte 4096 (`crates/the-store/src/npy.rs:3`), so
  `numpy.load(path, mmap_mode='r')` opens any one alone. Check: ZAB_NR's `eeg.npy` holds 757,496 rows (its
  `summary.samples.eeg_rows`) and $4096 + 757{,}496 \times 105 \times 4 = 318{,}152{,}416$; YAC_NR's holds 650,624 rows
  and $4096 + 650{,}624 \times 105 \times 8 = 546{,}528{,}256$.
- The three groups (`GROUPS`, `layout.rs:103`) each get a group hash, so the lowering re-runs only when a group it
  reads changed ([store.md](../store.md#closures-output-and-group-hashes)).
- `schema.json` repeats every column name and code table, so a reader needs no Rust.

## Sample columns

All time-major: one row per time step, one column per channel, in the file's precision.

| File                     | Shape         | Holds                                                                      | Constant                     |
| ------------------------ | ------------- | -------------------------------------------------------------------------- | ---------------------------- |
| `samples/eeg.npy`        | `(rows, 105)` | every sentence's `rawData` (`105 x T`), transposed, in sentence order      | `EEG`, `layout.rs:55`        |
| `samples/eeg_own.npy`    | `(rows, 105)` | fixation EEG no sentence buffer holds (own segments), in segment order     | `EEG_OWN`, `layout.rs:59`    |
| `samples/eeg_prefix.npy` | `(rows, 105)` | prefix slices whole: head (repeats the end of a buffer, verified) and tail | `EEG_PREFIX`, `layout.rs:66` |
| `samples/et.npy`         | `(rows, 4)`   | every `rawET` segment: time (ms), gaze x, gaze y, pupil                    | `ET`, `layout.rs:69`         |

## The index tables

**`index/sentences.npy`**, `(sentences, 3)` `u64` (`layout.rs:129-141`):

| #   | Column      | Meaning                                                                                                          |
| --- | ----------- | ---------------------------------------------------------------------------------------------------------------- |
| 0   | `eeg_start` | first row of the sentence's EEG in `eeg.npy`                                                                     |
| 1   | `rows`      | rows of that EEG; 0 without one                                                                                  |
| 2   | `has_raw`   | 1 if `rawData` is a `105 x T` matrix of the file's precision held in `eeg.npy`, else 0 (kept as a generic value) |

**`index/segments.npy`**, `(segments, 16)` `i64`, one row per fixation slot (sentence, word, cell index)
(`layout.rs:144-201`). `-1` (`NONE`) marks an absent reference.

| #   | Column         | Meaning                                                                              |
| --- | -------------- | ------------------------------------------------------------------------------------ |
| 0   | `sentence`     | sentence index                                                                       |
| 1   | `word`         | word index in the sentence's `word` struct array                                     |
| 2   | `cell`         | index in the word's `rawEEG` / `rawET` cell                                          |
| 3   | `kind`         | `SegmentKind` code of the EEG segment                                                |
| 4   | `buffer`       | sentence whose buffer holds the segment's first rows, or `-1`                        |
| 5   | `start`        | first row in `eeg.npy`, or `-1`                                                      |
| 6   | `rows_in`      | rows read from `eeg.npy`                                                             |
| 7   | `own_start`    | first row in `eeg_own.npy` of an own segment, or `-1`                                |
| 8   | `own_rows`     | rows no buffer holds: all of an own segment's, or a prefix slice's tail; else 0      |
| 9   | `alignment`    | `buffer - sentence` (-1, 0 or +1) for a slice or prefix slice, else `i64::MIN`       |
| 10  | `et_kind`      | `EtKind` code of the eye-tracking segment                                            |
| 11  | `et_start`     | first row in `et.npy`, or `-1`                                                       |
| 12  | `et_rows`      | rows in `et.npy`                                                                     |
| 13  | `eeg_node`     | row of the EEG cell item in `fields_index.npy`, or `-1`                              |
| 14  | `et_node`      | row of the eye-tracking cell item in `fields_index.npy`, or `-1`                     |
| 15  | `prefix_start` | first row in `eeg_prefix.npy` of a prefix slice (`rows_in + own_rows` rows), or `-1` |

## The value tree: fields/

One row per value of the whole MATLAB tree, depth-first in file order, the root included. Rows of `fields_index.npy`
and `fields_kinds.npy` correspond one to one.

**`fields/fields_index.npy`**, `(values, 8)` `u32` (`layout.rs:204-235`); `u32::MAX` (`NO_REF`) marks none:

| #   | Column       | Meaning                                                            |
| --- | ------------ | ------------------------------------------------------------------ |
| 0   | `path`       | path pattern id, into `schema.json` `paths`                        |
| 1   | `parent`     | row of the enclosing struct or cell value; `NO_REF` for the root   |
| 2   | `sentence`   | top-level element index; `NO_REF` for the root                     |
| 3   | `element`    | struct element index for a field value, cell index for a cell item |
| 4   | `dims_start` | first entry of the value's dims in `dims.npy`                      |
| 5   | `ndims`      | number of dims; 0 only for a zero-byte `[]`                        |
| 6   | `ref`        | what `source` points at: block id, sentence index or segment row   |
| 7   | `aux`        | field set id of a struct, imaginary block id of a complex array    |

**`fields/fields_kinds.npy`**, `(values, 5)` `u8` (`layout.rs:238-257`):

| #   | Column         | Meaning                                                                        |
| --- | -------------- | ------------------------------------------------------------------------------ |
| 0   | `class`        | MATLAB class code: 1 cell, 2 struct, 4 char, 6..15 numeric; 0 a zero-byte `[]` |
| 1   | `flags`        | flag values 1 `logical`, 2 `complex`                                           |
| 2   | `storage`      | storage type the data had on disk (`miUINT8` = 2, ...), or 0                   |
| 3   | `imag_storage` | the same for the imaginary part, or 0                                          |
| 4   | `source`       | `Source` code: where the data lives                                            |

**`fields/dims.npy`**, `(n,)` `u32`: every value's dims concatenated; a value's are
`dims[dims_start .. dims_start + ndims]`.

**`fields/blocks.npy`**, `(blocks, 3)` `u64` (`layout.rs:115-126`): `offset` and `bytes` of each unique value block
inside its decompressed frame, and `frame` (0 bulk, 1 small). Identical bytes are stored once: blocks of at most 64 B
are deduplicated by their bytes, longer ones by BLAKE3 (`SHORT_BLOCK`, `zuco/writer.rs:1027`). ZAB_NR's
`report.json` counts 406,593 value blocks of 210,527,660 B, of which 114,748 unique (66,696,962 B), before zstd.

```text
fields_index row r ──► kinds[r].source = block ──► blocks[ref] = (offset, bytes, frame)
                                                        │
                                frame 0: fields/fields.zst ─┴─ frame 1: fields/small.zst
                                         (decompressed, then bytes[offset .. offset+bytes])
```

Small holds every char value and every one-element value (`Frame::of`, `layout.rs:356-358`), so a reader of text and
scalars, such as the lowering, decompresses the small frame alone: 36,287 B against 37,146,707 B for ZAB_NR.

## Codes

| Table                           | Codes                                                                                             | Source              |
| ------------------------------- | ------------------------------------------------------------------------------------------------- | ------------------- |
| `Source` (`kinds.source`)       | 0 `none`, 1 `block`, 2 `sentence` (rows in `eeg.npy`), 3 `segment` (a `segments.npy` row), 4 `et` | `layout.rs:263-275` |
| `Frame` (`blocks.frame`)        | 0 bulk (`fields.zst`), 1 small (`small.zst`)                                                      | `layout.rs:308-314` |
| `SegmentKind` (`segments.kind`) | 0 `absent`, 1 `slice`, 2 `prefix_slice`, 3 `own`, 4 `other`                                       | `layout.rs:382-393` |
| `EtKind` (`segments.et_kind`)   | 0 `absent`, 1 `samples`, 2 `other`                                                                | `layout.rs:443-450` |

Data held in a block: numbers in the class's own type, little-endian; logicals as `u8` 0/1; chars as UTF-16 code
units (`u16`), decoded by `the_adapter::mat::decode_utf16_le`.

## Where a fixation's EEG lives

ZuCo stores each fixation's EEG (`word.rawEEG{k}`) as its own copy, but most of it is a run of a sentence buffer.
While writing, `place` (`zuco/placement.rs`) searches the fixation's own sentence buffer, then the next, then the
previous (`zuco/writer.rs:657-666`), comparing bits (NaNs match themselves, `-0.0` stays apart from `0.0`):

```text
eeg.npy (sentence buffers, time-major)
        ┌──────── sentence s-1 ────────┬────────── sentence s ──────────┬───── sentence s+1 ─────┐
rows    │                              │      [=== slice ===]           │                        │
        │                              │                   [== head ==] │                        │
        └──────────────────────────────┴────────────────────────────────┴────────────────────────┘
                                                            prefix slice: head ends the buffer,
eeg_prefix.npy                                              [== head ==|== tail ==]  stored whole
eeg_own.npy      own segment: found in no buffer            [====== own ======]
```

| Kind         | `kind` | Samples are                                                                                        | ZAB_NR slots | YAC_NR slots |
| ------------ | ------ | -------------------------------------------------------------------------------------------------- | ------------ | ------------ |
| slice        | 1      | rows `start .. start + rows_in` of `eeg.npy`                                                       | 5,802        | 4,108        |
| prefix slice | 2      | `eeg_prefix.npy[prefix_start ..]`, `rows_in + own_rows` rows; the head repeats the end of a buffer | 237          | 221          |
| own          | 3      | `eeg_own.npy[own_start .. own_start + own_rows]`                                                   | 108          | 46           |
| other        | 4      | not a `105 x T` matrix of the file's precision (a `1 x 1` NaN, say): a generic value               | 4            | 5            |
| absent       | 0      | the slot has `rawET` but no `rawEEG`                                                               | 0            | 0            |

Counts from each unit's `summary.segments.eeg` in the pinned source indexes. Every slot is aligned 0 or has no
alignment in these two files (`alignment` `{"0": 6039, "none": 108}` and `{"0": 4329, "none": 46}`).

## Reading it

Rust: `the_data::zuco::L2File` maps the tables and checks them (`zuco/l2.rs:151`); `value_bytes`, `text`, `scalar`,
`eeg_bytes` and friends return borrowed bytes. Python: `the.data.zuco.L2File` maps the same columns read-only
(see [python.md](../python.md)):

```python
file = the.data.zuco1.corpus(store).file('ZAA', 'NR')
file.eeg().shape                       # (11, 105) float32 on the fixture
file.segment_kind(0), file.segment_eeg(0).shape   # ('slice', (3, 105)): a view into eeg()
```

`cargo run -p the-data --example zuco1_l2` prints every table of an L2 artifact with its shape and column names, the
value tree and the digest ([examples.md](../examples.md)).
