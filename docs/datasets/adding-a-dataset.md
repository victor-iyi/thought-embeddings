# Adding a dataset

To add a dataset you write one [adapter](../glossary.md#adapter). The adapter says where the files are, how they split
into [units](../glossary.md#unit-source), and how to turn one unit into one THE-IR
[recording](../glossary.md#recording). The [engine](../glossary.md#engine) does everything else, the same way for every
dataset ([The ingest engine](../ingest/README.md)).

This page walks through the smallest complete adapter. The full list of what an adapter can implement is in
[The adapter contract](adapter-contract.md).

## The example

`crates/the-ingest/examples/csv_dataset.rs` is a whole adapter in one file. It needs no data:

```sh
cargo run -p the-ingest --example csv_dataset
```

Its dataset is a folder of `<subject>.csv` files. Each line is one sentence and the EEG samples recorded while it was
read, on one channel at 100 Hz:

```text
The cat sat.;1 2 3 4
A dog ran.;5 6 7
```

The example writes two such files, builds them, and builds them again. It prints:

```text
first build: 2 recordings lowered, 1 sentences shared across subjects, verified: false
  why: no independent reader of csv-demo's source exists to check the parse against
  S1.csv -> 38 bytes, BLAKE3 14ee532acd08d9992fcecb1b92af922306036f5b4d98eec2a5776023976ccfec
  S2.csv -> 21 bytes, BLAKE3 8de100fbb2fb44fe50145383e949d025d206adc873492dca2843cdc2dea12f68
second build: nothing done = true, same dataset index = true
```

The file marks each step with a comment that names it (`step 1: identity`, and so on). The code blocks below are
pieces of that file. They are fragments, so they do not compile alone.

## Step 1: identity

Give the dataset an id, a [card](../glossary.md#card) and one version number.

```rust,ignore
const DATASET: &str = "csv-demo";
const ADAPTER_VERSION: u32 = 1;

struct Csv;

impl Adapter for Csv {
  fn id(&self) -> &'static str {
    DATASET
  }

  fn card(&self) -> DatasetCard {
    DatasetCard {
      id: DATASET.to_owned(),
      name: "CSV demo".to_owned(),
      // ... licence, citation, modality, paradigm, languages ...
      preprocessing: vec![],
      adapter: DATASET.to_owned(),
      adapter_version: ADAPTER_VERSION,
    }
  }
  // ...
}
```

- The id names the two [pins](../glossary.md#pin) the build writes: `source.csv-demo` and `dataset.csv-demo`.
- `preprocessing` lists everything the source already did to the data. Here that is nothing.
- One `ADAPTER_VERSION` feeds the card, every recording's [provenance](../glossary.md#provenance) and the producer in
  step 3. They cannot disagree. Bump it whenever the lowering would write something else from the same file.

## Step 2: discovery

Tell the engine which files make up which unit. Here one file is one subject and one recording.

```rust,ignore
fn expected(&self) -> &'static str {
  "<subject>.csv"
}

fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
  let mut units = Vec::new();

  for entry in fs::read_dir(root).map_err(|source| IngestError::io(root, source))? {
    // ... `name` is the file's name; skip it unless it ends in `.csv`; `bytes` is its size ...

    units.push(Unit {
      subject: subject.to_owned(),
      session: None,
      task: Some("read".to_owned()),
      files: vec![name.clone()],
      bytes,
      name,
    });
  }

  Ok(units)
}
```

- Return the units in any order. The engine sorts them and starts the largest first.
- `expected()` is the text an error quotes when the folder holds no unit.
- `Unit::from_files(root, name, subject, files)` builds the same value and reads the sizes for you.

## Step 3: the producer

Name the code that writes recordings.

```rust,ignore
fn lowering(&self) -> Producer {
  producer!("example/csv-demo-lower", ADAPTER_VERSION)
}
```

The [producer](../glossary.md#producer)'s name and version are part of every recording's [key](../glossary.md#key). The
source's bytes are the other part. `producer!` also records the dependency [closure](../glossary.md#closure) of the
crate it is written in.

## Step 4: the lowering

Read the unit's file once and write one recording with `the_ir::RecordingWriter`. This adapter has no native parse,
so `sources` holds the unit's open file.

```rust,ignore
fn lower(
  &self,
  input: &Lowering<'_>,
  sources: &mut [Source],
  dir: &Path,
  job: &Job<'_>,
) -> Result<Vec<FileEntry>, IngestError> {
  // ... take the one source, describe the recording (id, provenance), open the writer, add one stream ...
  let mut writer = RecordingWriter::create(dir, id, SignalForm::Segmented, provenance, vec![])?;
  let eeg = writer.add_stream("eeg", StreamKind::Neural, RATE_HZ, "declared", montage)?;

  let mut reader = BufReader::new(source);

  loop {
    job.check()?;
    // ... read one line into `line`; stop at the end of the file ...
    job.progress(consumed);
    // ... split the line into `sentence` and `samples` ...

    let span = writer.append_span(eeg, &samples, None)?;
    let text = writer.text(Level::Sentence, sentence)?;

    let event = writer.add_event(Event {
      text: Some(text),
      ..Event::new(EventKind::Sentence)
    })?;

    writer.add_extent(event, eeg, span, 0, samples.len() as u64)?;
  }

  writer.finish()?;

  Ok(Vec::new())
}
```

What the loop does for each line:

| Call                                          | Makes                                                                 |
| --------------------------------------------- | --------------------------------------------------------------------- |
| `append_span(stream, samples, start_ns)`      | a [span](../glossary.md#span): the samples recorded over the sentence |
| `text(level, text)`                           | the sentence's text, by [content id](../glossary.md#content-id)       |
| `add_event(Event { .. })`                     | a sentence [event](../glossary.md#event)                              |
| `add_extent(event, stream, span, start, len)` | the [extent](../glossary.md#extent): which samples the event covers   |

Things to copy from this lowering:

- **Read front to back, once.** Reading the source is what fingerprints it.
- **Reuse buffers.** One line buffer and one sample buffer serve every line. Memory is bounded by the longest line,
  not by the file.
- **Call `job.check()` in the loop**, so a cancel stops a long unit.
- **Report `job.progress(total)`** with the running total of source bytes, not this line's share.
- **Return `Ok(Vec::new())`** unless you hashed files yourself while writing. The store hashes every file in `dir`.

For a span too long to hold in memory, use `begin_span(stream, start_ns)`, then `SpanWriter::write` piece by piece
and `finish`. Whatever the source holds and the lowering leaves out goes into `provenance.omissions`, with a count
and a reason. The model and the files of a recording are in [THE-IR](../ir/README.md).

## Build it

`main` in the example runs the adapter through the engine:

```rust,ignore
let store = Store::open(work.path().join("store"))?;

let first = build(&store, &Csv, &root, &Options::default())?;
assert_eq!((first.lowered(), first.index.shared_texts), (2, 1));

let again = build(&store, &Csv, &root, &Options::default())?;
assert!(again.nothing_done() && again.key == first.key);
```

- The first build reads each file once. It lowers it and hashes it in the same pass.
- `shared_texts` is 1 because both subjects read "The cat sat.". The same text gets the same id.
- The second build finds everything in the store and does nothing.
- The dataset is not [verified](../glossary.md#verified): no independent reader of this format exists.

## When the dataset needs more

| The dataset                                           | Add                                     | See                                                            |
| ----------------------------------------------------- | --------------------------------------- | -------------------------------------------------------------- |
| is published at a URL or on OSF                       | `remote`, `place`, perhaps `descend`    | `Corpus` in `crates/the-data/src/zuco/adapter/mod.rs`          |
| has a format that is hard to read                     | a `Native` parse                        | `TsvParse` in `crates/the/examples/pipeline/dataset.rs`        |
| has an independent reader of that format              | a `Parity` check, from `Native::parity` | `ValueParity` in `crates/the/examples/pipeline/dataset.rs`     |
| reads vendored data in its lowering (a channel table) | its hash in `lowering_params`           | `lowering_params` in `crates/the-data/src/zuco/adapter/mod.rs` |

Notes on each:

- **Remote.** ZuCo returns `Remote::Osf` and places only the results files, so a fetch lists a few folders and
  downloads only what the adapter reads ([Fetching](../ingest/fetch.md)).
- **Native parse.** It is a lossless copy of the source into easy files, cached per unit. The lowering then reads the
  native artifact, and `sources` is empty. `Source::single` takes the one file of a one-file unit. For MAT v7.3 use
  `Mat73File::from_source`; a variable of the wrong class is `Mat73Error::WrongClass`.
- **Parity.** `the_adapter::parity` gives `Digest`, `to_json` and `compare_json`, so a digest keyed by path pattern
  needs no comparison code. The reference digests come from an independent tool (`tools/parity` for ZuCo) and live in
  `res/parity/<id>`.
- **`lowering_params`.** A corrected table then lowers again, whatever the version says.

The real adapters are ZuCo's ([ZuCo](zuco/README.md)). Which change re-runs which stage is in
[Re-keying](../design/rekeying.md).

## Register it

1. Put the adapter in `crates/the-data/src/<id>/mod.rs` and declare the module in `crates/the-data/src/lib.rs`.
2. Add it to `ADAPTERS` and its id to `IMPLEMENTED` in the same file. The test
   `every_adapter_is_listed_once_under_its_own_id` checks the two lists agree.
3. In `datasets/registry.toml`, set `status = "implemented"` and `adapter = "the_data::<id>"`. The test
   `the_compiled_registry_parses_and_marks_every_adapter_implemented` in `crates/the-data/src/registry/tests.rs`
   checks that this equals the card's `adapter`.
4. Add a synthetic fixture test: write a tiny source with a test writer (`the_adapter::mat::testing`,
   `the_adapter::mat73::testing`) and build it. `crates/the-data/tests/synthetic/mod.rs` does this for ZuCo.
5. Add a parity check against an independent reader, where one exists.

Then build it for real:

```sh
the ingest build  --dataset <id> --source <folder>
the ingest verify --dataset <id>
```

## Checklist

- [ ] the adapter is in `the-data/src/<id>/`, and no dataset code is anywhere else
- [ ] the card lists every preprocessing step the source did
- [ ] `discover` and `expected`; `remote`, `place` and `descend` if the files are published
- [ ] `Native` when the format is hard to read; `Parity` when an independent reader exists
- [ ] one `ADAPTER_VERSION` for the card, the provenance and `producer!`
- [ ] every omission is counted, with its reason
- [ ] listed in `ADAPTERS` and `IMPLEMENTED`; `registry.toml` updated
- [ ] a synthetic fixture test; `scripts/check.sh` passes
