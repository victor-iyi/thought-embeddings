# ZuCo 1.0 and ZuCo 2.0

Two corpora of English sentence reading with simultaneous 105-channel EEG and eye tracking, from the same lab and
cap. They publish the same `sentenceData` schema in one `results<SUBJECT>_<TASK>.mat` file per subject and task, so
one module (`the_data::zuco`) parses, digests and lowers both. Each corpus's own module keeps only its identity and
its format reader.

- [The two corpora side by side](#the-two-corpora-side-by-side)
- [The module split](#the-module-split)
- [One file, end to end](#one-file-end-to-end)
- [Producers and what keys them](#producers-and-what-keys-them)
- [The digest](#the-digest)
- [Double to single: the rounding bound](#double-to-single-the-rounding-bound)
- [Code](#code)

The L2 layout both corpora parse into has its own page: [zuco-l2.md](zuco-l2.md). Fetching, building and verifying
them is in [USAGE.md](../USAGE.md#data-fetch-build-verify).

## The two corpora side by side

Code facts cite the adapters; corpus totals come from the pinned source indexes (`res/store/pins/source.zuco1` and
`source.zuco2`), summed over each `source.json` (36 units each, all `parity.state = "pass"`) by the snippet in
[How the totals were counted](#how-the-totals-were-counted).

|                                    | ZuCo 1.0 (`zuco1`)                            | ZuCo 2.0 (`zuco2`)                                         | Source                                                         |
| ---------------------------------- | --------------------------------------------- | ---------------------------------------------------------- | -------------------------------------------------------------- |
| Card name, version                 | `ZuCo 1.0`, `2018 release`                    | `ZuCo 2.0`, `2019 release`                                 | `zuco1/mod.rs:157-158`, `zuco2/mod.rs:171-172`                 |
| OSF project                        | `q3zws`                                       | `2urht`                                                    | `zuco1/mod.rs:71`, `zuco2/mod.rs:75`                           |
| File format                        | MAT v5 (`miCOMPRESSED`)                       | MAT v7.3 (HDF5 after a 512-byte user block)                | `zuco1/mod.rs:218`, `zuco2/mod.rs:238`, [formats](../formats/) |
| Reader                             | `the_adapter::mat`                            | `the_adapter::mat73` over `the_adapter::hdf5`              | same lines                                                     |
| Sample class                       | `single` -> L2 columns `f32`                  | `double` -> L2 columns `f64`                               | `zuco1/mod.rs:95`, `zuco2/mod.rs:104`                          |
| Tasks                              | SR, NR, TSR                                   | NR, TSR                                                    | `zuco1/mod.rs:93`, `zuco2/mod.rs:102`                          |
| Subjects (pinned)                  | 12                                            | 18                                                         | `source.json` units                                            |
| Results files (pinned)             | 36 (12 per task)                              | 36 (18 per task)                                           | `source.json` units                                            |
| Source bytes (pinned)              | 29,723,647,188 (368.8 MB to 1.42 GB per file) | 67,336,279,353 (1.09 to 3.01 GB per file)                  | `source.json` `sources[].bytes`                                |
| Sentences, with EEG                | 13,284, 12,470                                | 13,302, 12,503                                             | `source.json` `summary`                                        |
| Words                              | 256,454                                       | 263,102                                                    | `source.json` `summary`                                        |
| EEG rows (sentence buffers)        | 34,531,980                                    | 33,152,233                                                 | `summary.samples.eeg_rows`                                     |
| EEG channels                       | 105, one shared table                         | the same 105                                               | `zuco/montage.rs:28`, `zuco/layout.rs:36`                      |
| EEG rate                           | 500 Hz, declared by the descriptor            | 500 Hz, declared by `EEG.srate`                            | `zuco1/mod.rs:64-68`, `zuco2/mod.rs:68-72`                     |
| Gaze rate (measured per recording) | 500.0 Hz in all 36                            | 500.003 to 500.009 Hz                                      | `recording.json` streams of the pinned `dataset.<id>`          |
| Pipeline                           | Automagic 1.4.6, notch 49-51 Hz               | Automagic 2.3.8 on EEGLAB 14.1.2, 50 Hz low-pass, no notch | `zuco1/mod.rs:169-179`, `zuco2/mod.rs:183-197`                 |
| Reference                          | common average                                | common average (recorded against Cz)                       | `zuco1/mod.rs:114`, `zuco2/mod.rs:128-129`                     |
| Citation id                        | DOI `10.1038/sdata.2018.291`                  | no DOI; arXiv:1912.00903                                   | `zuco1/mod.rs:165`, `zuco2/mod.rs:176-179`                     |
| Licence                            | CC BY 4.0                                     | CC BY 4.0                                                  | `zuco1/mod.rs:166`, `zuco2/mod.rs:180`                         |
| Independent reader for parity      | scipy                                         | h5py                                                       | `tools/parity`                                                 |
| Digest patterns per file (pinned)  | 127 to 161                                    | 127 to 129                                                 | `source.json` `parity.patterns`                                |
| Subject ids                        | `Z..`                                         | `Y..` (YMH has no results file)                            | `datasets/registry.toml`                                       |

Every channel's status is `Unknown`: both pipelines interpolated bad channels and the results files do not say which
(`zuco1/mod.rs:116-120`).

### How the totals were counted

After both builds. The first, run from the repository root with any Python, sums the pinned source indexes; the second,
run from `bindings/python` with `uv run python`, intersects the pinned datasets' text ids and prints `sentence 155`
and `word 2568`:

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

```python
import the

store = the.Store()
zuco1, zuco2 = the.ir.dataset(store, 'zuco1'), the.ir.dataset(store, 'zuco2')
for level in ('sentence', 'word'):
    ids = [{id for id, (unit_level, _) in d.texts().items() if unit_level == level} for d in (zuco1, zuco2)]
    print(level, len(ids[0] & ids[1]))
```

## The module split

```mermaid
flowchart TB
  subgraph data["the-data"]
    z1["zuco1: DATASET, card(), montage(), write_l2 (MAT v5), static ZUCO1"]
    z2["zuco2: DATASET, card(), montage(), write_l2 (MAT v7.3), static ZUCO2"]
    z["zuco: Corpus, Task, L2Writer, L2File, place, digest, lower_file, montage table"]
  end
  subgraph adapter["the-adapter"]
    mat["mat: MAT v5 reader, decode_utf16_le"]
    mat73["mat73 over hdf5: MAT v7.3 reader"]
    samples["samples: Precision, to_f32_le, rounding_loss"]
    parity["parity: Digest, to_json, compare_json"]
    traits["Adapter, Native, Parity, Source"]
  end
  ir["the-ir: RecordingWriter, montage::channels_from_csv"]
  z1 --> z
  z2 --> z
  z1 --> mat
  z2 --> mat73
  z --> mat
  z --> samples
  z --> parity
  z --> traits
  z --> ir
```

`zuco1` and `zuco2` never import each other. Everything a corpus owns is one field of a `zuco::Corpus` value
(`zuco/adapter.rs:72-101`); the two values are `static ZUCO1` (`zuco1/mod.rs:84-103`) and `static ZUCO2`
(`zuco2/mod.rs:93-112`), listed in `the_data::ADAPTERS` (`lib.rs:32`).

```text
crates/the-data/src/
├── lib.rs           ADAPTERS, IMPLEMENTED, DEFAULT (= zuco1), adapter(id)
├── registry.rs      datasets/registry.toml, typed
├── zuco/            the results-file family, shared
│   ├── mod.rs       MATLAB_FILES, Task, parse_name
│   ├── adapter.rs   Corpus: one Adapter + Native + Parity impl; Producers, ReadL2, Summary
│   ├── writer.rs    L2Writer, the Sentences trait, write_sentences
│   ├── placement.rs place(): is a fixation's EEG already in a sentence buffer?
│   ├── layout.rs    file names, columns, codes, LAYOUT_VERSION
│   ├── l2.rs        L2File, the checked reader
│   ├── report.rs    FileReport (report.json)
│   ├── digest.rs    digest(), DIGEST_SPEC
│   ├── lower.rs     lower_file(): L2 -> one THE-IR recording
│   ├── montage.rs   table_hash(), channels()
│   └── chanlocs.csv the 105 channels, vendored
├── zuco1/mod.rs     identity, card, montage(), write_l2 over MatFile
└── zuco2/mod.rs     identity, card, montage(), write_l2 over Mat73File
```

| Field of `Corpus` | ZuCo 1.0                               | ZuCo 2.0                                 |
| ----------------- | -------------------------------------- | ---------------------------------------- |
| `dataset`         | `zuco1`                                | `zuco2`                                  |
| `adapter`         | `the_data::zuco1`                      | `the_data::zuco2`                        |
| `adapter_version` | 5                                      | 5                                        |
| `tasks`           | `Task::ALL`                            | `[Nr, Tsr]`                              |
| `precision`       | `Single`                               | `Double`                                 |
| `kind`            | `zuco1.l2`                             | `zuco2.l2`                               |
| `read`            | MAT v5 reader (`zuco1/mod.rs:232-241`) | MAT v7.3 reader (`zuco2/mod.rs:255-265`) |

## One file, end to end

```mermaid
flowchart LR
  file["results&lt;S&gt;_&lt;T&gt;.mat"] --> read{"Corpus.read"}
  read -->|"zuco1"| v5["MatFile + StructArrayReader"]
  read -->|"zuco2"| v73["Mat73File + StructArray"]
  v5 --> ws["write_sentences"]
  v73 --> ws
  ws --> l2[("L2 artifact, kind zuco1.l2 or zuco2.l2")]
  l2 --> dg["digest()"] --> cmp["parity::compare_json"]
  ref["tools/parity: scipy or h5py"] --> cmp
  l2 --> low["lower_file"] --> rec[("ir.recording")]
```

1. **Read.** Both readers stream the root struct array one sentence at a time behind the `Sentences` trait
   (`zuco/writer.rs:943`), so one loop, `write_sentences` (`zuco/writer.rs:979`), serves both. A file holding any
   variable besides `sentenceData` is refused, since L2 would not keep it.
2. **Order.** MAT v5 is read front to back. HDF5 is read by address; `zuco2` asks for an in-order read only while
   the engine is fingerprinting the source in the same pass (`Source::is_hashing`, `zuco2/mod.rs:262`).
3. **L2.** Lossless and generic: every value of every field keeps its class, storage type, dims and presence; see
   [zuco-l2.md](zuco-l2.md).
4. **Verify.** `digest()` hashes L2 per path pattern; `the_adapter::parity::compare_json` sets it beside
   `tools/parity`'s digest of the same `.mat` (`parity.rs:174`).
5. **Lower.** `lower_file` (`zuco/lower.rs:477`) writes one recording: sentence EEG whole, fixation EEG as views into
   it where L2 found it there (a prefix slice as two extents: its head in its buffer, its tail in its own span), gaze
   as a stream, sentences, words and fixations as events. Single columns are adopted
   as stream parts; double ones are rounded to `f32` and the rounding counted among the omissions.

## Producers and what keys them

Every row is part of a store key. The test
`the_producer_names_versions_and_params_of_both_corpora_are_the_ones_their_artifacts_are_keyed_by`
(`zuco/adapter.rs:411-447`) pins them, so a change is a deliberate edit of that test.

| Stage         | Producer name          | Version (constant)                                          | Params                                                                                      | Kind            |
| ------------- | ---------------------- | ----------------------------------------------------------- | ------------------------------------------------------------------------------------------- | --------------- |
| native parse  | `the-data/{id}-l2`     | 2 (`LAYOUT_VERSION`, `zuco/layout.rs:29`)                   | zuco1 `{"layout":2}`, zuco2 `{"layout":2,"precision":"double"}` (`zuco/adapter.rs:257-262`) | `{id}.l2`       |
| parity digest | `the-data/{id}-digest` | 2 (`DIGEST_SPEC`, `zuco/digest.rs:39`)                      | none                                                                                        | `ingest.digest` |
| lowering      | `the-data/{id}-lower`  | 5 (`ADAPTER_VERSION`, `zuco1/mod.rs:63`, `zuco2/mod.rs:67`) | `{"montage": table_hash()}` (`zuco/adapter.rs:212-214`)                                     | `ir.recording`  |

- ZuCo 1.0's native params omit `precision` on purpose: its recipe predates the field, and naming `single` would
  re-key and re-parse all of its L2 (`zuco/adapter.rs:255`).
- `table_hash()` is the BLAKE3 of `chanlocs.csv` (`zuco/montage.rs:40-42`), today
  `997096790fb67bae1a37f8f65e6d8100513b45cb072e007d83e2da787c740850` (pinned by the same test). A corrected table
  re-lowers whatever the version says.
- Every `producer!` here is written in `the-data`, so each key also carries `the-data`'s dependency closure. What
  else re-keys is in [architecture.md](../architecture.md#what-re-keys-the-store).

## The digest

`digest()` (`zuco/digest.rs:77-102`) is defined on MATLAB values, so any two readers that agree on every value agree
on every digest. Values are visited depth-first in file order (struct elements column-major, fields in the struct's
order, cell items column-major). Each value's path pattern, such as `sentenceData.word.rawEEG{}`, owns one plain
BLAKE3 hasher and a count.

With $\mathrm{le}_{64}$ the 8-byte little-endian encoding and $\Vert$ concatenation:

$$
\mathrm{dims}(d_1..d_k) = \mathrm{le}_{64}(k) \Vert \mathrm{le}_{64}(d_1) \Vert \cdots \Vert \mathrm{le}_{64}(d_k)
\qquad
\mathrm{tag}(c, d) = \mathrm{le}_{64}(|c|) \Vert c \Vert \mathrm{dims}(d)
$$

| Value                                    | Fed to           | Bytes fed                                                                                                                                            |
| ---------------------------------------- | ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| struct or cell with at least one element | `<pattern>#dims` | $\mathrm{dims}(d)$; its children feed their own patterns                                                                                             |
| zero elements, or a zero-byte `[]`       | `<pattern>`      | $\mathrm{tag}(\texttt{empty}, d)$, with $d = (1, 0)$ for `[]` (`EMPTY_DIMS`, `digest.rs:45`), as scipy loads it                                      |
| char                                     | `<pattern>`      | $\mathrm{tag}(\texttt{char}, d) \Vert \mathrm{le}_{64}(\lvert u\rvert) \Vert u$, $u$ its UTF-8 text in column-major order, lone surrogates as U+FFFD |
| logical                                  | `<pattern>`      | $\mathrm{tag}(\texttt{logical}, d)$, then one byte 0 or 1 per element                                                                                |
| numeric                                  | `<pattern>`      | $\mathrm{tag}(\mathit{class}, d)$, the real part in the class's own type (little-endian, column-major), then the imaginary part if complex           |

```math
\mathrm{digest}[p] = \big\{\ \texttt{blake3}: \mathrm{hex}\,\mathrm{BLAKE3}(\text{bytes fed to } p),\ \ \texttt{count}: \text{values fed to } p\ \big\}
```

The digest is written as JSON with sorted keys, two-space indentation and a trailing newline
(`the_adapter::parity::to_json`, `parity.rs:63-68`), byte for byte what `tools/parity` writes. A pattern matches when
hash and count both match; a comparison passes only if every pattern matches and there is at least one.

## Double to single: the rounding bound

THE-IR streams are `f32`. ZuCo 2.0's samples are `double`, so the lowering rounds each to nearest
(`the_adapter::samples::to_f32_le`, `samples.rs:76-86`); the doubles stay in L2. For a value $x$ in `f32`'s normal
range, with a 24-bit significand, rounding to nearest errs by at most half a unit in the last place:

$$
|x - \mathrm{fl}_{32}(x)| \le 2^{\lfloor \log_2 |x| \rfloor - 24}
$$

So a gaze timestamp of $t$ ms errs by at most $2^{\lfloor \log_2 t \rfloor - 24}$ ms: from $2^{22}$ ms (about 70 min
of tracker clock) up, the error can reach $2^{-2} = 0.25$ ms; from $2^{25}$ ms, 2 ms, one eye-tracker sample.

`rounding_loss` (`samples.rs:112-125`) counts the values whose rounding changes them and the largest change; the
lowering records it as omissions in each recording's provenance (`zuco/lower.rs:629-658`). The time omission is named
by $2^{\lceil \log_2 e_{\max} \rceil}$ (`lower.rs:647`), so recordings at one magnitude share one text.

**Measured** on the 36 pinned ZuCo 2.0 recordings (sum of `provenance.omissions` over every `recording.json` the
pinned `dataset.zuco2` lists; the pinned ZuCo 1.0 recordings have none, as their samples are already single):

| Omission                                                                                             | Recordings | Values        |
| ---------------------------------------------------------------------------------------------------- | ---------- | ------------- |
| IR stream values rounded to nearest single (every lowered EEG value, prefix heads, every gaze value) | 36         | 3,889,299,902 |
| gaze times, error up to 0.125 ms                                                                     | 1          | 236,561       |
| gaze times, error up to 0.25 ms                                                                      | 11         | 6,997,717     |
| gaze times, error up to 0.5 ms                                                                       | 16         | 14,546,736    |
| gaze times, error up to 1 ms                                                                         | 4          | 2,172,024     |
| gaze times, error up to 2 ms                                                                         | 4          | 2,859,207     |

The EEG rounding is counted, not measured: the omission records how many values were rounded, not the largest error.
`ir_matches_l2 zuco2` checks every IR sample against its L2 double rounded to single, bit for bit (see
[examples.md](../examples.md)).

## Code

A one-sentence file written with the MAT test writer, parsed into L2 as ZuCo 1.0 does, and digested. Abridged from
the module doctest at `zuco/mod.rs:25-59`; it needs the-adapter's `testing` feature for the in-memory writer:

```rust
use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{Char, Data, Numeric, Struct, Value};
use the_data::{zuco, zuco1};
use the_store::Cancel;

fn main() -> Result<(), Box<dyn std::error::Error>> {
  let sentences = Value::Struct(Struct {
    dims: [1, 1].into(),
    fields: vec!["content".to_owned(), "rawData".to_owned()],
    values: vec![
      Value::Char(Char::from_text("Hello there")),
      Value::Numeric(Numeric::new([105, 2], Data::F32(vec![0.5; 210]))),
    ],
  });
  let bytes = write_mat(&[("sentenceData", &sentences)], WriteOptions::default())?;
  let work = tempfile::tempdir()?;
  let l2_dir = work.path().join("l2");

  let (_entries, report) = zuco1::write_l2(
    std::io::Cursor::new(bytes), &work.path().join("resultsZAB_NR.mat"), &l2_dir, &Cancel::new(), &mut |_| {},
  )?;
  assert_eq!((report.sentences, report.sentences_with_raw, report.samples.eeg_rows), (1, 1, 2));

  let digest = zuco::digest(&zuco::L2File::open(&l2_dir)?, &Cancel::new())?;
  assert_eq!(digest["sentenceData.rawData"].count, 1);
  Ok(())
}
```

ZuCo 2.0's equivalent writes with `the_adapter::mat73::testing::write_mat73` and calls
`zuco2::write_l2(source, in_order, path, dir, cancel, progress)` (`zuco2/mod.rs:15-40`). Runnable programs:
`zuco_walkthrough`, `zuco1_l2`, `zuco_parity` and `ir_matches_l2` in [examples.md](../examples.md).
