# ZuCo 1.0 and ZuCo 2.0

[ZuCo](../../glossary.md#zuco) is two corpora of people reading English sentences while 105-channel EEG and eye
tracking are recorded. Both come from the same lab and the same cap. Both publish one
[results file](../../glossary.md#results-file) per subject and task, `results<SUBJECT>_<TASK>.mat`, with the same
`sentenceData` layout inside.

So one module, `the_data::zuco`, parses, checks and lowers both. Each corpus's own module (`zuco1`, `zuco2`) keeps
only its identity and its file-format reader.

- [The two corpora side by side](#the-two-corpora-side-by-side)
- [Who owns what](#who-owns-what)
- [Code](#code)
- [How the totals were counted](#how-the-totals-were-counted)

Related pages:

| Page                          | What it holds                                                                |
| ----------------------------- | ---------------------------------------------------------------------------- |
| [ZuCo pipeline](pipeline.md)  | one file through a build, step by step, and what keys its artifacts          |
| [ZuCo L2](l2.md)              | the L2 layout: the files and tables one results file is parsed into          |
| [ZuCo parity](parity.md)      | the digest that checks the parse, and what rounding doubles to singles loses |
| [Data and the store](../../guide/data-and-store.md) | the commands that fetch, build and verify a dataset                          |

## The two corpora side by side

A bare symbol in the last column is in both `crates/the-data/src/zuco1.rs` and
`crates/the-data/src/zuco2.rs`.

|                        | ZuCo 1.0 (`zuco1`)                 | ZuCo 2.0 (`zuco2`)                            | Where it is stated                                           |
| ---------------------- | ---------------------------------- | --------------------------------------------- | ------------------------------------------------------------ |
| Card name, version     | `ZuCo 1.0`, `2018 release`         | `ZuCo 2.0`, `2019 release`                    | `card`                                                       |
| OSF project            | `q3zws`                            | `2urht`                                       | `OSF_PROJECT`                                                |
| File format            | [MAT v5], compressed               | [MAT v7.3] (HDF5)                             | `read`                                                       |
| Reader                 | `the_adapter::mat`                 | `the_adapter::mat73` over `the_adapter::hdf5` | `read`                                                       |
| Sample class           | `single`: L2 columns are `f32`     | `double`: L2 columns are `f64`                | `precision` of `ZUCO1`, `ZUCO2`                              |
| Tasks                  | SR, NR, TSR                        | NR, TSR                                       | `tasks` of `ZUCO1`, `ZUCO2`                                  |
| EEG channels           | 105                                | the same 105                                  | `crates/the-data/src/zuco/layout.rs`, `EEG_CHANNELS`         |
| EEG rate               | 500 Hz, from the data descriptor   | 500 Hz, from `EEG.srate`                      | `EEG_RATE_SOURCE`                                            |
| Gaze rate              | measured in each recording         | measured in each recording                    | `crates/the-data/src/zuco/lower/streams/mod.rs`, `scan_gaze` |
| Pipeline               | Automagic 1.4.6, notch at 49-51 Hz | Automagic 2.3.8, 50 Hz low-pass, no notch     | `card`                                                       |
| Reference              | common average                     | common average (recorded against Cz)          | `REFERENCE`                                                  |
| Citation id            | DOI `10.1038/sdata.2018.291`       | no DOI; arXiv:1912.00903                      | `card`                                                       |
| Licence                | CC BY 4.0                          | CC BY 4.0                                     | `card`                                                       |
| Independent reader     | scipy                              | h5py                                          | `tools/parity`                                               |
| Subject ids start with | `Z`                                | `Y` (YMH has no results file)                 | `datasets/registry.toml`                                     |

[MAT v5]: ../formats/mat-v5.md
[MAT v7.3]: ../formats/mat-v73-hdf5.md

Counts of the published files. [How the totals were counted](#how-the-totals-were-counted) has the commands.

|                             | ZuCo 1.0                      | ZuCo 2.0                        | Counted from                           |
| --------------------------- | ----------------------------- | ------------------------------- | -------------------------------------- |
| Results files               | 36 (12 per task)              | 36 (18 per task)                | file names in `Matlab files`           |
| Subjects                    | 12                            | 18                              | file names in `Matlab files`           |
| Bytes, all files            | 29,723,647,188                | 67,336,279,353                  | `stat` on each file                    |
| Bytes, smallest and largest | 368,773,059 and 1,421,554,292 | 1,085,815,679 and 3,011,751,829 | `stat` on each file                    |
| Sentences                   | 13,284                        | 13,302                          | reference digests in `res/parity/<id>` |
| Words                       | 256,454                       | 263,102                         | reference digests in `res/parity/<id>` |
| Digest patterns per file    | 127 to 161                    | 127 to 129                      | reference digests in `res/parity/<id>` |

Two more facts:

- Every channel's status is `Unknown`. Both pipelines interpolated bad channels, and the results files do not say
  which ones (`crates/the-data/src/zuco/montage.rs`, `channels`).
- Some texts appear in both corpora. A text's id is a hash of its normalised text, so the same sentence has the same
  id everywhere. `datasets/registry.toml` records 155 shared sentence texts and 2,568 shared word texts (the
  `adapter_notes` of `zuco2`).

## Who owns what

```mermaid
flowchart TB
  subgraph data["the-data"]
    z1["zuco1: identity, card, montage, MAT v5 reader"]
    z2["zuco2: identity, card, montage, MAT v7.3 reader"]
    z["zuco: Corpus, L2 writer and reader, place, digest, lowering, check, channel table"]
  end
  subgraph adapter["the-adapter"]
    mat["mat: MAT v5"]
    mat73["mat73 over hdf5: MAT v7.3"]
    shared["samples, parity, ahead, the adapter traits"]
  end
  ir["the-ir: RecordingWriter"]
  z1 --> z
  z2 --> z
  z1 --> mat
  z2 --> mat73
  z --> shared
  z --> ir
```

`zuco1` and `zuco2` never import each other. Everything a corpus owns is one field of a
[`Corpus`](../../glossary.md#corpus) value (`crates/the-data/src/zuco/adapter/mod.rs`, `Corpus`). There are two such
values, `ZUCO1` and `ZUCO2`, and `the_data::ADAPTERS` lists both.

| Field of `Corpus` | `ZUCO1`           | `ZUCO2`             |
| ----------------- | ----------------- | ------------------- |
| `dataset`         | `zuco1`           | `zuco2`             |
| `adapter`         | `the_data::zuco1` | `the_data::zuco2`   |
| `adapter_version` | 5                 | 5                   |
| `tasks`           | SR, NR, TSR       | NR, TSR             |
| `precision`       | `Single`          | `Double`            |
| `kind`            | `zuco1.l2`        | `zuco2.l2`          |
| `read`            | the MAT v5 reader | the MAT v7.3 reader |

The source tree:

```text
crates/the-data/src/
├── lib.rs            ADAPTERS, IMPLEMENTED, DEFAULT (= zuco1), adapter(id)
├── registry/         datasets/registry.toml, typed
├── zuco/             what both corpora share
│   ├── mod.rs        MATLAB_FILES, Task, parse_name
│   ├── adapter/      Corpus: the engine's adapter for any corpus of the family
│   ├── writer/       L2Writer: one results file into L2, a sentence at a time
│   ├── placement/    place(): is a fixation's EEG already in a sentence buffer?
│   ├── layout.rs     file names, table columns, codes, LAYOUT_VERSION
│   ├── l2/           L2File, the checked reader
│   ├── report.rs     FileReport (report.json)
│   ├── digest/       digest(), DIGEST_SPEC
│   ├── lower/        lower_file(): L2 into one THE-IR recording
│   ├── check.rs      check_recording(): a recording against its L2, sample for sample
│   ├── montage.rs    table_hash(), channels()
│   ├── chanlocs.csv  the 105 channels
│   └── testing.rs    small ZuCo-shaped values and files (feature `testing`)
├── zuco1.rs          identity, card, montage, the MAT v5 reader
└── zuco2.rs          identity, card, montage, the MAT v7.3 reader
```

## Code

Write a one-sentence results file, parse it into L2 as ZuCo 1.0 does, and digest it. The MAT writer comes from the
`testing` feature of `the-adapter`.

```rust
use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{Char, Data, Numeric, Struct, Value};
use the_data::zuco;
use the_data::zuco1::ZUCO1;
use the_store::Cancel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
  // One sentence: its text, and 2 samples of 105-channel EEG.
  let sentences = Value::Struct(Struct {
    dims: [1, 1].into(),
    fields: vec!["content".to_owned(), "rawData".to_owned()],
    values: vec![
      Value::Char(Char::from_text("Hello there")),
      Value::Numeric(Numeric::new([105, 2], Data::F32(vec![0.5; 210]))),
    ],
  });

  let work = tempfile::tempdir()?;
  let source = work.path().join("resultsZAB_NR.mat");
  let l2_dir = work.path().join("l2");
  std::fs::write(&source, write_mat(&[("sentenceData", &sentences)], WriteOptions::default())?)?;

  let report = ZUCO1.parse_file(&source, &l2_dir)?;
  assert_eq!((report.sentences, report.sentences_with_raw, report.samples.eeg_rows), (1, 1, 2));

  let digest = zuco::digest(&zuco::L2File::open(&l2_dir)?, &Cancel::new())?;
  assert_eq!(digest["sentenceData.rawData"].count, 1);

  Ok(())
}
```

Three ways to parse one file, all in `crates/the-data/src`:

| Call                                                          | Use it when                                                     |
| ------------------------------------------------------------- | --------------------------------------------------------------- |
| `ZUCO1.parse_file(source, dir)`                               | you have a path and want the report                             |
| `zuco1::write_l2(source, path, dir, cancel, progress)`        | the bytes are not a file, or you want to cancel or see progress |
| `zuco2::write_l2(source, order, path, dir, cancel, progress)` | the same for ZuCo 2.0; `order` is a `ReadOrder`                 |

Runnable programs, in `crates/the-data/examples`:

| Example            | What it shows                                                       | Needs data                    |
| ------------------ | ------------------------------------------------------------------- | ----------------------------- |
| `zuco_walkthrough` | a tiny file through every step of a build, each event with its rows | no                            |
| `zuco1_l2`         | one file's L2: report, tables, value tree, digest                   | no (a committed fixture)      |
| `zuco_parity`      | one file's parity check, pattern by pattern                         | no (a committed fixture)      |
| `ir_matches_l2`    | a real build checked: every recording against its L2                | yes: `the ingest build` first |

Run one with `cargo run -p the-data --example <name>`. The steps of a build are on
[ZuCo pipeline](pipeline.md). The full list of examples is in [Examples](../../guide/examples.md).

## How the totals were counted

**File counts and bytes** come from the files themselves. Run this in a dataset's `Matlab files` folder:

```sh
ls results*.mat | wc -l            # files
stat -f %z results*.mat            # bytes of each (macOS; on Linux: stat -c %s)
```

**Sentences, words and patterns** come from the reference digests, the JSON files `tools/parity` writes into
`res/parity/<id>`. Each one maps a path pattern to a hash and a count. Run this from the workspace root:

```python
import glob
import json

for dataset in ('zuco1', 'zuco2'):
    paths = [p for p in glob.glob(f'res/parity/{dataset}/results*.json') if not p.endswith('.source.json')]
    digests = [json.load(open(p)) for p in paths]
    print(dataset, len(digests), 'files,',
          sum(d['sentenceData.content']['count'] for d in digests), 'sentences,',
          sum(d['sentenceData.word.content']['count'] for d in digests), 'words,',
          min(map(len, digests)), 'to', max(map(len, digests)), 'patterns per file')
```

**After a build**, the pinned source index holds more for each file: sentences with EEG, EEG rows and fixation
slots by kind. This prints the sums, from the workspace root:

```python
import json

for dataset in ('zuco1', 'zuco2'):
    key = open(f'res/store/pins/source.{dataset}').read().strip()
    units = json.load(open(f'res/store/objects/{key[:2]}/{key}/source.json'))['units']
    print(dataset, len(units), 'units,', len({unit['subject'] for unit in units}), 'subjects,',
          sum(source['bytes'] for unit in units for source in unit['sources']), 'bytes,',
          sum(unit['summary']['sentences'] for unit in units), 'sentences,',
          sum(unit['summary']['sentences_with_raw'] for unit in units), 'with EEG,',
          sum(unit['summary']['words'] for unit in units), 'words,',
          sum(unit['summary']['samples']['eeg_rows'] for unit in units), 'EEG rows')
```

**Shared texts.** After both builds, run this from `bindings/python` with `uv run python`. It prints how many
sentence texts and word texts the two corpora share:

```python
import the

store = the.Store()
zuco1, zuco2 = the.ir.dataset(store, 'zuco1'), the.ir.dataset(store, 'zuco2')

for level in ('sentence', 'word'):
    ids = [{id for id, (unit_level, _) in d.texts().items() if unit_level == level} for d in (zuco1, zuco2)]
    print(level, len(ids[0] & ids[1]))
```

The native L2 artifacts of both corpora, read from Python: [ZuCo from Python](python.md).
