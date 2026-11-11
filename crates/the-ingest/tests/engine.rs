//! The engine with an adapter that is not ZuCo: a toy CSV dataset with no native parse, built from local files or
//! fetched from a local HTTP server. Every source byte is read once, every stage is cached, a rerun does nothing, and
//! a download resumes and is checked against its published checksum.

#![allow(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use sha2::{Digest, Sha256};
use the_ingest::{
  Adapter, Compared, IngestError, Job, Lowering, Native, Options, Parity, ParityStatus, Remote, RemoteFile, Source,
  Unit, build, fetch, pinned_dataset, pinned_source, verify,
};
use the_ir::{
  Access, Channel, ChannelKind, ChannelStatus, DatasetCard, Event, EventKind, Level, Modality, Montage, Paradigm,
  Provenance, RecordingId, RecordingWriter, SignalForm, StreamKind,
};
use the_store::{Artifact, Cancel, FileEntry, Key, Outcome, Producer, Store, producer};

/// A dataset of `<subject>.csv` files: one `sentence;sample sample ...` line per trial, one EEG channel.
struct Demo {
  remote: Option<Vec<RemoteFile>>,
}

impl Adapter for Demo {
  fn id(&self) -> &'static str {
    "demo"
  }

  fn card(&self) -> DatasetCard {
    DatasetCard {
      id: "demo".to_owned(),
      name: "Demo".to_owned(),
      version: "1".to_owned(),
      modality: Modality::Eeg,
      paradigm: Paradigm::NaturalReading,
      languages: vec!["en".to_owned()],
      citation: "none".to_owned(),
      doi: None,
      license: "CC0".to_owned(),
      access: Access::Open,
      url: "https://example.org".to_owned(),
      preprocessing: vec![],
      adapter: "demo".to_owned(),
      adapter_version: 1,
    }
  }

  fn remote(&self) -> Option<Remote> {
    self.remote.clone().map(Remote::Files)
  }

  fn expected(&self) -> &'static str {
    "<subject>.csv"
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    let mut units = Vec::new();

    for entry in fs::read_dir(root).map_err(|source| IngestError::io(root, source))? {
      let path = entry.map_err(|source| IngestError::io(root, source))?.path();
      let name = path.file_name().unwrap().to_string_lossy().into_owned();

      if let Some(subject) = name.strip_suffix(".csv") {
        units.push(Unit {
          subject: subject.to_owned(),
          session: None,
          task: Some("read".to_owned()),
          files: vec![name.clone()],
          bytes: fs::metadata(&path).unwrap().len(),
          name,
        });
      }
    }

    Ok(units)
  }

  fn lowering(&self) -> Producer {
    producer!("test/demo-lower", 1)
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    assert!(input.native.is_none(), "the demo has no native parse");

    let mut text = String::new();

    sources[0]
      .read_to_string(&mut text)
      .map_err(|source| IngestError::io(sources[0].path(), source))?;

    job.progress(sources[0].len());

    lower_text(input, &text, dir, job)
  }
}

/// Lowers the demo's text: one sentence event per line over its EEG samples.
fn lower_text(input: &Lowering<'_>, text: &str, dir: &Path, job: &Job<'_>) -> Result<Vec<FileEntry>, IngestError> {
  {
    let id = RecordingId {
      dataset: "demo".to_owned(),
      subject: input.unit.subject.clone(),
      session: None,
      task: "read".to_owned(),
      run: None,
      aggregate: false,
    };

    let provenance = Provenance {
      adapter: "demo".to_owned(),
      adapter_version: 1,
      source: input.unit.name.clone(),
      omissions: vec![],
      notes: vec![],
    };

    let mut writer = RecordingWriter::create(dir, id, SignalForm::Segmented, provenance, vec![])?;

    let montage = Montage {
      name: "one channel".to_owned(),
      frame: None,
      provenance: None,
      positions_source: "none".to_owned(),
      reference: None,
      channels: vec![Channel {
        name: "Cz".to_owned(),
        kind: ChannelKind::Eeg,
        unit: the_ir::Unit::Microvolt,
        position: None,
        orientation: None,
        status: ChannelStatus::Good,
      }],
    };

    let eeg = writer.add_stream("eeg", StreamKind::Neural, 100.0, "declared", montage)?;

    for line in text.lines() {
      job.check()?;

      let (sentence, samples) = line.split_once(';').unwrap();
      let samples: Vec<f32> = samples.split_whitespace().map(|v| v.parse().unwrap()).collect();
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
}

/// The demo with a native parse (a copy of each file) and a parity check whose digest spec can be bumped.
struct Checked {
  spec: u32,
}

impl Adapter for Checked {
  fn id(&self) -> &'static str {
    "demo"
  }

  fn card(&self) -> DatasetCard {
    local().card()
  }

  fn expected(&self) -> &'static str {
    "<subject>.csv"
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    local().discover(root)
  }

  fn native(&self) -> Option<&dyn Native> {
    Some(self)
  }

  fn lowering(&self) -> Producer {
    producer!("test/demo-lower", 1)
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    _: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let copy = input.native.unwrap().path("copy.csv")?;
    let text = fs::read_to_string(&copy).map_err(|source| IngestError::io(&copy, source))?;

    lower_text(input, &text, dir, job)
  }
}

impl Native for Checked {
  fn kind(&self) -> &'static str {
    "demo.copy"
  }

  fn producer(&self) -> Producer {
    producer!("test/demo-copy", 1)
  }

  fn parse(&self, _: &Unit, sources: &mut [Source], dir: &Path, _: &Job<'_>) -> Result<Vec<FileEntry>, IngestError> {
    let mut bytes = Vec::new();

    sources[0]
      .read_to_end(&mut bytes)
      .map_err(|source| IngestError::io(dir, source))?;

    fs::write(dir.join("copy.csv"), bytes).map_err(|source| IngestError::io(dir, source))?;

    Ok(Vec::new())
  }

  fn parity(&self) -> Option<&dyn Parity> {
    Some(self)
  }
}

impl Parity for Checked {
  fn producer(&self) -> Producer {
    producer!("test/demo-digest", self.spec)
  }

  fn digest(&self, native: &Artifact, _: &Cancel) -> Result<Vec<u8>, IngestError> {
    let copy = fs::read(native.path("copy.csv")?).map_err(|source| IngestError::io(&native.dir, source))?;
    Ok(blake3::hash(&copy).to_hex().as_bytes().to_vec())
  }

  fn compare(&self, ours: &[u8], theirs: &[u8]) -> Result<Compared, IngestError> {
    let pass = ours == theirs;

    let report = format!(
      r#"{{"pass": {pass}, "matched": {}, "mismatched": {}}}"#,
      u8::from(pass),
      u8::from(!pass)
    );

    Ok(Compared {
      pass,
      matched: u64::from(pass),
      mismatched: u64::from(!pass),
      report: report.into_bytes(),
    })
  }
}

#[test]
fn parity_is_carried_across_builds_until_the_digest_specification_changes() {
  let work = tempfile::tempdir().unwrap();
  let root = work.path().join("demo");
  let references = work.path().join("references");
  fs::create_dir_all(&root).unwrap();
  fs::create_dir_all(&references).unwrap();
  fs::write(root.join("S1.csv"), A).unwrap();

  fs::write(
    references.join("S1.json"),
    blake3::hash(A.as_bytes()).to_hex().as_bytes(),
  )
  .unwrap();

  let store = Store::open(work.path().join("store")).unwrap();

  let built = build(&store, &Checked { spec: 1 }, &root, &Options::default()).unwrap();
  assert!(!built.index.verified);

  let checked = verify(&store, &Checked { spec: 1 }, &references, &Options::default()).unwrap();
  assert!(checked.source.verified);

  assert!(
    pinned_dataset(&store, "demo").unwrap().unwrap().1.index().verified,
    "the dataset index follows"
  );

  // Same digest specification: the next build keeps the pass without digesting anything.
  let again = build(&store, &Checked { spec: 1 }, &root, &Options::default()).unwrap();
  assert!(again.source.verified && again.index.verified);
  assert_eq!(again.source_key, checked.source_key);

  // A new specification makes the old digest vouch for nothing: the pass is dropped, not carried.
  let bumped = build(&store, &Checked { spec: 2 }, &root, &Options::default()).unwrap();
  assert!(!bumped.source.verified && !bumped.index.verified);
  assert_eq!(bumped.source.units[0].parity, ParityStatus::Unchecked);
  assert_eq!(bumped.source.units[0].digest, None);
}

const A: &str = "The cat sat.;1 2 3 4\nA dog ran.;5 6 7\n";
const B: &str = "The cat sat.;9 8 7 6\n";

fn local() -> Demo {
  Demo { remote: None }
}

#[test]
fn an_adapter_without_a_native_parse_is_built_once_reading_each_source_once() {
  let work = tempfile::tempdir().unwrap();
  let root = work.path().join("demo");
  fs::create_dir(&root).unwrap();
  fs::write(root.join("S1.csv"), A).unwrap();
  fs::write(root.join("S2.csv"), B).unwrap();

  let store = Store::open(work.path().join("store")).unwrap();

  let first = build(&store, &local(), &root, &Options::default()).unwrap();

  assert_eq!(
    (first.parsed(), first.lowered()),
    (0, 2),
    "no native stage, two recordings"
  );

  assert_eq!(first.index.recordings.len(), 2);
  assert_eq!(first.index.shared_texts, 1, "both subjects read the cat sentence");
  assert!(!first.index.verified);

  assert!(
    first.index.verification.contains("no independent reader"),
    "{}",
    first.index.verification
  );

  // The lowering hashed each file in the same pass that read it, and recorded what it found.
  let source = &first.source;
  assert_eq!(source.native, None);

  for unit in &source.units {
    let path = root.join(&unit.sources[0].path);
    let bytes = fs::read(&path).unwrap();

    assert_eq!(unit.sources[0].blake3, Key::from(blake3::hash(&bytes)));
    assert_eq!(store.cached_fingerprint(&path).unwrap(), Some(unit.sources[0].blake3));
  }

  let again = build(&store, &local(), &root, &Options::default()).unwrap();
  assert!(again.nothing_done(), "{again:?}");
  assert_eq!((again.key, again.source_key), (first.key, first.source_key));
  assert_eq!(pinned_dataset(&store, "demo").unwrap().unwrap().0, first.key);
  assert_eq!(pinned_source(&store, "demo").unwrap().unwrap().0, first.source_key);

  // A changed file re-lowers that unit only.
  fs::write(root.join("S2.csv"), "Another one.;1 1\n").unwrap();

  let changed = build(&store, &local(), &root, &Options::default()).unwrap();
  assert_eq!(changed.lowered(), 1);
  assert_ne!(changed.key, first.key);
}

#[test]
fn an_empty_source_folder_and_a_cancelled_build_are_typed_errors() {
  let work = tempfile::tempdir().unwrap();
  let store = Store::open(work.path().join("store")).unwrap();
  let error = build(&store, &local(), work.path(), &Options::default()).unwrap_err();

  assert!(
    matches!(&error, IngestError::NoUnits { dataset, .. } if dataset == "demo"),
    "{error}"
  );

  fs::write(work.path().join("S1.csv"), A).unwrap();

  let options = Options::default();
  options.cancel.cancel();

  assert!(
    build(&store, &local(), work.path(), &options)
      .unwrap_err()
      .is_cancelled()
  );

  assert!(pinned_source(&store, "demo").unwrap().is_none());
}

/// Serves `files` over HTTP/1.1 on localhost, honouring `Range: bytes=N-`; counts the requests it answered.
fn serve(files: Vec<(&'static str, Vec<u8>)>) -> (String, Arc<AtomicUsize>) {
  let listener = TcpListener::bind("127.0.0.1:0").unwrap();
  let address = format!("http://{}", listener.local_addr().unwrap());
  let served = Arc::new(AtomicUsize::new(0));
  let count = Arc::clone(&served);

  std::thread::spawn(move || {
    for stream in listener.incoming() {
      let Ok(mut stream) = stream else { continue };

      let mut reader = BufReader::new(stream.try_clone().unwrap());
      let mut request = String::new();
      reader.read_line(&mut request).unwrap();

      let path = request.split_whitespace().nth(1).unwrap_or("/").to_owned();
      let mut start = 0;

      loop {
        let mut header = String::new();
        reader.read_line(&mut header).unwrap();

        if header.trim().is_empty() {
          break;
        }

        if let Some(range) = header.to_ascii_lowercase().strip_prefix("range: bytes=") {
          start = range.trim().trim_end_matches('-').parse().unwrap();
        }
      }

      count.fetch_add(1, Ordering::SeqCst);

      let Some((_, body)) = files.iter().find(|(name, _)| path == format!("/{name}")) else {
        let _ = stream.write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n");
        continue;
      };

      let (status, part) = if start > 0 {
        ("206 Partial Content", &body[start..])
      } else {
        ("200 OK", &body[..])
      };

      let head = format!(
        "HTTP/1.1 {status}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        part.len()
      );

      let _ = stream.write_all(head.as_bytes());
      let _ = stream.write_all(part);
    }
  });

  (address, served)
}

fn sha256(bytes: &[u8]) -> String {
  use std::fmt::Write as _;

  Sha256::digest(bytes).iter().fold(String::new(), |mut hex, b| {
    let _ = write!(hex, "{b:02x}");
    hex
  })
}

#[test]
fn a_fetch_downloads_checks_and_fingerprints_once_and_resumes_a_partial_file() {
  let (address, served) = serve(vec![("S1.csv", A.into()), ("S2.csv", B.into())]);

  let remote = |name: &str, body: &str, checksum: Option<String>| RemoteFile {
    path: name.to_owned(),
    url: format!("{address}/{name}"),
    bytes: Some(body.len() as u64),
    sha256: checksum,
  };

  let demo = Demo {
    remote: Some(vec![
      remote("S1.csv", A, Some(sha256(A.as_bytes()))),
      remote("S2.csv", B, Some(sha256(B.as_bytes()))),
    ]),
  };

  let work = tempfile::tempdir().unwrap();
  let root = work.path().join("demo");
  let store = Store::open(work.path().join("store")).unwrap();

  // S1 was half downloaded by an interrupted run.
  fs::create_dir_all(&root).unwrap();
  fs::write(root.join("S1.csv.part"), &A.as_bytes()[..10]).unwrap();
  // S2's partial is longer than the published file, so it cannot be a prefix of it: it is dropped and S2 refetched.
  fs::write(root.join("S2.csv.part"), [b'x'; 64]).unwrap();

  let fetched = fetch(&store, &demo, &root, &Options::default()).unwrap();
  let outcomes: Vec<_> = fetched.files.iter().map(|f| (f.path.as_str(), f.outcome)).collect();

  assert_eq!(
    outcomes,
    [
      ("S1.csv", the_ingest::Fetched::Resumed),
      ("S2.csv", the_ingest::Fetched::Downloaded)
    ]
  );

  assert_eq!(fs::read_to_string(root.join("S1.csv")).unwrap(), A);
  assert!(!root.join("S1.csv.part").exists());

  // Each file's fingerprint came from the download's bytes: the build reads each file once, to lower it.
  for (name, body) in [("S1.csv", A), ("S2.csv", B)] {
    let known = store.cached_fingerprint(root.join(name)).unwrap();
    assert_eq!(known, Some(Key::from(blake3::hash(body.as_bytes()))));
  }

  // A second fetch finds both present and asks the server nothing.
  let before = served.load(Ordering::SeqCst);
  let again = fetch(&store, &demo, &root, &Options::default()).unwrap();

  assert!(again.files.iter().all(|f| f.outcome == the_ingest::Fetched::Present));
  assert_eq!((again.downloaded, served.load(Ordering::SeqCst)), (0, before));

  let built = build(&store, &demo, &root, &Options::default()).unwrap();
  assert!(built.units.iter().all(|u| u.lowered == Outcome::Created));
}

#[test]
fn a_download_that_does_not_match_its_published_checksum_is_refused_and_removed() {
  let (address, _) = serve(vec![("S1.csv", A.into())]);

  let demo = Demo {
    remote: Some(vec![RemoteFile {
      path: "S1.csv".to_owned(),
      url: format!("{address}/S1.csv"),
      bytes: Some(A.len() as u64),
      sha256: Some(sha256(b"something else")),
    }]),
  };

  let work = tempfile::tempdir().unwrap();
  let store = Store::open(work.path().join("store")).unwrap();

  let error = fetch(&store, &demo, work.path(), &Options::default()).unwrap_err();

  let IngestError::Files { failures, .. } = &error else {
    panic!("expected the unit's failure, got {error}");
  };

  assert!(failures[0].1.contains("SHA-256"), "{failures:?}");
  assert!(!work.path().join("S1.csv").exists() && !work.path().join("S1.csv.part").exists());

  let none = Demo { remote: None };

  assert!(matches!(
    fetch(&store, &none, work.path(), &Options::default()),
    Err(IngestError::NoRemote(_))
  ));
}

/// The demo with a native parse that splits each file into the trials the lowering reads (`text/`, comment lines
/// dropped) and the raw bytes it does not (`raw/`); the lowering takes only `text/` as input.
struct Grouped;

impl Adapter for Grouped {
  fn id(&self) -> &'static str {
    "demo"
  }

  fn card(&self) -> DatasetCard {
    local().card()
  }

  fn expected(&self) -> &'static str {
    "<subject>.csv"
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    local().discover(root)
  }

  fn native(&self) -> Option<&dyn Native> {
    Some(self)
  }

  fn lowering(&self) -> Producer {
    producer!("test/demo-grouped-lower", 1)
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    _: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let trials = input.native.unwrap().path("text/trials.csv")?;
    let text = fs::read_to_string(&trials).map_err(|source| IngestError::io(&trials, source))?;

    lower_text(input, &text, dir, job)
  }
}

impl Native for Grouped {
  fn kind(&self) -> &'static str {
    "demo.grouped"
  }

  fn producer(&self) -> Producer {
    producer!("test/demo-grouped", 1)
  }

  fn groups(&self) -> &'static [&'static str] {
    &["text/"]
  }

  fn parse(&self, _: &Unit, sources: &mut [Source], dir: &Path, _: &Job<'_>) -> Result<Vec<FileEntry>, IngestError> {
    let mut raw = String::new();

    sources[0]
      .read_to_string(&mut raw)
      .map_err(|source| IngestError::io(dir, source))?;

    let trials: String = raw
      .split_inclusive('\n')
      .filter(|line| !line.starts_with('#'))
      .collect();

    for (folder, bytes) in [("text", trials), ("raw", raw)] {
      fs::create_dir_all(dir.join(folder)).map_err(|source| IngestError::io(dir, source))?;

      let name = if folder == "text" { "trials.csv" } else { "source.csv" };
      fs::write(dir.join(folder).join(name), bytes).map_err(|source| IngestError::io(dir, source))?;
    }

    Ok(Vec::new())
  }

  fn parity(&self) -> Option<&dyn Parity> {
    Some(self)
  }
}

impl Parity for Grouped {
  fn producer(&self) -> Producer {
    producer!("test/demo-grouped-digest", 1)
  }

  /// The BLAKE3 of the trials, comments dropped: what an independent reader of the trials would compute.
  fn digest(&self, native: &Artifact, _: &Cancel) -> Result<Vec<u8>, IngestError> {
    let trials = native.path("text/trials.csv")?;
    let bytes = fs::read(&trials).map_err(|source| IngestError::io(&trials, source))?;

    Ok(blake3::hash(&bytes).to_hex().as_bytes().to_vec())
  }

  fn compare(&self, ours: &[u8], theirs: &[u8]) -> Result<Compared, IngestError> {
    Checked { spec: 1 }.compare(ours, theirs)
  }
}

/// A unit list with every unit twice.
struct Doubled;

impl Adapter for Doubled {
  fn id(&self) -> &'static str {
    "demo"
  }

  fn card(&self) -> DatasetCard {
    local().card()
  }

  fn expected(&self) -> &'static str {
    "<subject>.csv"
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    let units = local().discover(root)?;
    Ok(units.iter().cloned().chain(units.iter().cloned()).collect())
  }

  fn lowering(&self) -> Producer {
    local().lowering()
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    local().lower(input, sources, dir, job)
  }
}

/// A source folder holding `files` and an empty reference folder, in a fresh temporary directory, with its store.
fn workspace(files: &[(&str, &str)]) -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf, Store) {
  let work = tempfile::tempdir().unwrap();
  let root = work.path().join("demo");
  let references = work.path().join("references");
  fs::create_dir_all(&root).unwrap();
  fs::create_dir_all(&references).unwrap();

  for (name, text) in files {
    fs::write(root.join(name), text).unwrap();
  }

  let store = Store::open(work.path().join("store")).unwrap();

  (work, root, references, store)
}

/// Writes the reference digest `Checked` expects of `text` for unit `<stem>.csv`.
fn reference(references: &Path, stem: &str, text: &str) {
  fs::write(
    references.join(format!("{stem}.json")),
    blake3::hash(text.as_bytes()).to_hex().as_bytes(),
  )
  .unwrap();
}

#[test]
fn verify_refuses_an_adapter_without_an_independent_reader_and_a_dataset_never_built() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);

  let unbuilt = verify(&store, &Checked { spec: 1 }, &references, &Options::default());

  assert!(
    matches!(&unbuilt, Err(IngestError::NotBuilt(dataset)) if dataset == "demo"),
    "{unbuilt:?}"
  );

  build(&store, &local(), &root, &Options::default()).unwrap();

  let unchecked = verify(&store, &local(), &references, &Options::default());

  assert!(
    matches!(&unchecked, Err(IngestError::NoParity(dataset)) if dataset == "demo"),
    "{unchecked:?}"
  );
}

#[test]
fn verify_refuses_a_reference_folder_that_is_missing_or_holds_no_reference_for_any_unit() {
  let (work, root, references, store) = workspace(&[("S1.csv", A)]);
  let built = build(&store, &Checked { spec: 1 }, &root, &Options::default()).unwrap();

  let missing = verify(
    &store,
    &Checked { spec: 1 },
    &work.path().join("nowhere"),
    &Options::default(),
  );

  assert!(
    matches!(&missing, Err(IngestError::NoReferences { reason, .. }) if reason.contains("not a directory")),
    "{missing:?}"
  );

  // A folder of digests for other units is as good as a mistyped path.
  reference(&references, "S9", A);

  let unrelated = verify(&store, &Checked { spec: 1 }, &references, &Options::default());

  assert!(
    matches!(&unrelated, Err(IngestError::NoReferences { reason, .. }) if reason.contains("any of the 1 units")),
    "{unrelated:?}"
  );

  assert_eq!(
    pinned_source(&store, "demo").unwrap().unwrap().0,
    built.source_key,
    "a refused verify publishes nothing"
  );
}

#[test]
fn a_reference_computed_from_another_source_is_refused_and_one_from_this_source_is_accepted() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);
  build(&store, &Checked { spec: 1 }, &root, &Options::default()).unwrap();
  reference(&references, "S1", A);

  let sidecar = references.join("S1.source.json");

  let other = Key::from(blake3::hash(B.as_bytes()));
  fs::write(&sidecar, format!(r#"{{"source_blake3": "{other}"}}"#)).unwrap();

  match verify(&store, &Checked { spec: 1 }, &references, &Options::default()) {
    Err(IngestError::StaleReference { file, theirs, ours, .. }) => {
      assert_eq!(file, "S1.csv");
      assert_eq!(theirs, other);
      assert_eq!(ours, Key::from(blake3::hash(A.as_bytes())));
    }
    result => panic!("expected a stale reference, got {result:?}"),
  }

  let ours = Key::from(blake3::hash(A.as_bytes()));
  fs::write(&sidecar, format!(r#"{{"source_blake3": "{ours}"}}"#)).unwrap();

  let checked = verify(&store, &Checked { spec: 1 }, &references, &Options::default()).unwrap();
  assert!(checked.source.verified);

  fs::write(&sidecar, b"{").unwrap();

  let unreadable = verify(&store, &Checked { spec: 1 }, &references, &Options::default());
  assert!(matches!(unreadable, Err(IngestError::Json { .. })), "{unreadable:?}");
}

#[test]
fn verify_reports_each_unit_as_passed_failed_or_missing_and_the_gate_follows() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A), ("S2.csv", B), ("S3.csv", A)]);
  build(&store, &Checked { spec: 1 }, &root, &Options::default()).unwrap();
  reference(&references, "S1", A);
  reference(&references, "S2", A);

  let checked = verify(&store, &Checked { spec: 1 }, &references, &Options::default()).unwrap();
  assert_eq!((checked.checked(), checked.failed()), (2, 1));
  assert_eq!(checked.missing(), ["S3.csv"]);

  let states: Vec<_> = checked
    .units
    .iter()
    .map(|u| (u.name.as_str(), u.status.state()))
    .collect();

  assert_eq!(
    states,
    [
      ("S1.csv", the_ingest::ParityState::Pass),
      ("S2.csv", the_ingest::ParityState::Fail),
      ("S3.csv", the_ingest::ParityState::Unchecked)
    ]
  );

  assert!(matches!(
    checked.units[1].status,
    ParityStatus::Fail {
      patterns: 1,
      mismatched: 1,
      ..
    }
  ));

  assert!(!checked.source.verified);

  match the_ingest::verified_source(&store, "demo") {
    Err(IngestError::Unverified { unchecked, failed }) => {
      assert_eq!(
        (unchecked, failed),
        (vec!["S3.csv".to_owned()], vec!["S2.csv".to_owned()])
      );
    }
    other => panic!("expected the gate to refuse, got {other:?}"),
  }

  // Fixing the source of the failure and adding the missing reference passes every unit.
  fs::write(root.join("S2.csv"), A).unwrap();
  build(&store, &Checked { spec: 1 }, &root, &Options::default()).unwrap();
  reference(&references, "S3", A);

  let fixed = verify(&store, &Checked { spec: 1 }, &references, &Options::default()).unwrap();
  assert_eq!((fixed.checked(), fixed.failed(), fixed.missing().len()), (3, 0, 0));

  let (key, index) = the_ingest::verified_source(&store, "demo").unwrap();
  assert_eq!((key, index.units.len()), (fixed.source_key, 3));
}

#[test]
fn a_lost_source_index_costs_only_the_parity_it_carried() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);
  build(&store, &Checked { spec: 1 }, &root, &Options::default()).unwrap();
  reference(&references, "S1", A);

  let checked = verify(&store, &Checked { spec: 1 }, &references, &Options::default()).unwrap();
  assert!(checked.source.verified);

  let artifact = store.get(&checked.source_key).unwrap().unwrap();
  fs::remove_dir_all(&artifact.dir).unwrap();

  let lost = pinned_source(&store, "demo");

  assert!(
    matches!(lost, Err(IngestError::LostIndex(key)) if key == checked.source_key),
    "{lost:?}"
  );

  let rebuilt = build(&store, &Checked { spec: 1 }, &root, &Options::default()).unwrap();
  assert_eq!(rebuilt.parsed(), 0, "the native artifact was not lost");
  assert_eq!(rebuilt.source.units[0].parity, ParityStatus::Unchecked);
  assert!(!rebuilt.index.verified);
}

#[test]
fn two_units_with_one_name_are_refused_before_any_work() {
  let (_work, root, _references, store) = workspace(&[("S1.csv", A)]);

  let error = build(&store, &Doubled, &root, &Options::default()).unwrap_err();

  assert!(
    matches!(&error, IngestError::Unrecognised { reason, .. } if reason.contains("two units are named \"S1.csv\"")),
    "{error}"
  );

  assert!(pinned_source(&store, "demo").unwrap().is_none());
}

#[test]
fn verify_republishes_the_dataset_index_only_if_it_was_lowered_from_the_verified_source() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A), ("S2.csv", B)]);
  let both = build(&store, &Checked { spec: 1 }, &root, &Options::default()).unwrap();

  assert_eq!(both.capabilities(), both.index.capabilities.as_slice());

  fs::remove_file(root.join("S2.csv")).unwrap();

  let one = build(&store, &Checked { spec: 1 }, &root, &Options::default()).unwrap();
  reference(&references, "S1", A);

  // The dataset pin is moved back to the two-unit index: it was not lowered from the one-unit source.
  store.pin(&the_ingest::dataset_pin("demo"), &both.key).unwrap();

  let checked = verify(&store, &Checked { spec: 1 }, &references, &Options::default()).unwrap();
  assert!(checked.source.verified);
  assert_eq!(checked.dataset, None);

  assert_eq!(
    pinned_dataset(&store, "demo").unwrap().unwrap().0,
    both.key,
    "the pin is left alone"
  );

  store.pin(&the_ingest::dataset_pin("demo"), &one.key).unwrap();

  let republished = verify(&store, &Checked { spec: 1 }, &references, &Options::default()).unwrap();
  let key = republished.dataset.unwrap();

  assert_ne!(key, one.key, "the verification is part of the index");

  let (pinned, dataset) = pinned_dataset(&store, "demo").unwrap().unwrap();
  assert_eq!(pinned, key);
  assert!(dataset.index().verified);
}

#[test]
fn a_cancelled_verify_changes_no_pin() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);
  let built = build(&store, &Checked { spec: 1 }, &root, &Options::default()).unwrap();
  reference(&references, "S1", A);

  let options = Options::default();
  options.cancel.cancel();

  assert!(
    verify(&store, &Checked { spec: 1 }, &references, &options)
      .unwrap_err()
      .is_cancelled()
  );

  assert_eq!(pinned_source(&store, "demo").unwrap().unwrap().0, built.source_key);
  assert_eq!(pinned_dataset(&store, "demo").unwrap().unwrap().0, built.key);
}

#[test]
fn a_source_change_outside_the_groups_the_lowering_reads_parses_again_but_does_not_lower_again() {
  let (_work, root, _references, store) = workspace(&[("S1.csv", A)]);
  let first = build(&store, &Grouped, &root, &Options::default()).unwrap();

  assert_eq!((first.parsed(), first.lowered()), (1, 1));

  let unit = &first.source.units[0];
  assert_eq!(unit.groups.keys().collect::<Vec<_>>(), ["text/"]);

  // A comment changes the source and so the native artifact, but not the trials the lowering reads.
  fs::write(root.join("S1.csv"), format!("# a comment\n{A}")).unwrap();

  let commented = build(&store, &Grouped, &root, &Options::default()).unwrap();
  assert_eq!((commented.parsed(), commented.lowered()), (1, 0));
  assert_eq!(commented.units[0].recording, first.units[0].recording);
  assert_ne!(commented.source.units[0].native, first.source.units[0].native);
  assert_eq!(commented.source.units[0].groups, first.source.units[0].groups);

  assert_eq!(
    commented.source.units[0].bytes.get("text/"),
    Some(&(A.len() as u64)),
    "a group's bytes are its own files', not the raw copy's"
  );

  fs::write(root.join("S1.csv"), B).unwrap();

  let changed = build(&store, &Grouped, &root, &Options::default()).unwrap();
  assert_eq!((changed.parsed(), changed.lowered()), (1, 1));
}

#[test]
fn verify_does_not_republish_a_dataset_index_lowered_from_other_bytes_of_the_same_files() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);
  let from_a = build(&store, &Checked { spec: 1 }, &root, &Options::default()).unwrap();
  fs::write(root.join("S1.csv"), B).unwrap();

  let from_b = build(&store, &Checked { spec: 1 }, &root, &Options::default()).unwrap();
  assert_ne!(from_a.key, from_b.key);

  // As a build interrupted between its two pins leaves it: the source pin is B's, the dataset pin still A's index,
  // whose one recording has the same subject and task as B's but was lowered from A.
  store.pin(&the_ingest::dataset_pin("demo"), &from_a.key).unwrap();
  reference(&references, "S1", B);

  let checked = verify(&store, &Checked { spec: 1 }, &references, &Options::default()).unwrap();
  assert!(checked.source.verified, "B's parse passes");
  assert_eq!(checked.dataset, None, "A's recordings are not vouched for by B's check");

  let (pinned, dataset) = pinned_dataset(&store, "demo").unwrap().unwrap();
  assert_eq!(pinned, from_a.key, "the pin is left alone");
  assert!(!dataset.index().verified);

  // Pointed at B's own index, the same verify republishes it, verified.
  store.pin(&the_ingest::dataset_pin("demo"), &from_b.key).unwrap();

  let republished = verify(&store, &Checked { spec: 1 }, &references, &Options::default()).unwrap();
  let key = republished.dataset.unwrap();

  assert_eq!(pinned_dataset(&store, "demo").unwrap().unwrap().0, key);

  assert_eq!(
    pinned_dataset(&store, "demo").unwrap().unwrap().1.index().recordings[0].key,
    from_b.units[0].recording
  );
}

#[test]
fn verify_republishes_an_index_whose_recordings_another_native_artifact_lowers_to_alike() {
  // Early cutoff: a comment changes the native artifact but not the group the lowering reads, so the recording, and
  // the index holding it, are exactly what the commented source lowers to.
  let (_work, root, references, store) = workspace(&[("S1.csv", A)]);
  let plain = build(&store, &Grouped, &root, &Options::default()).unwrap();
  fs::write(root.join("S1.csv"), format!("# a comment\n{A}")).unwrap();

  let commented = build(&store, &Grouped, &root, &Options::default()).unwrap();
  assert_ne!(commented.source.units[0].native, plain.source.units[0].native);
  assert_eq!(commented.units[0].recording, plain.units[0].recording);

  reference(&references, "S1", A);

  let checked = verify(&store, &Grouped, &references, &Options::default()).unwrap();
  assert!(checked.source.verified);

  let key = checked
    .dataset
    .expect("the index holds what the verified source lowers to");

  let (pinned, dataset) = pinned_dataset(&store, "demo").unwrap().unwrap();
  assert_eq!(pinned, key);
  assert!(dataset.index().verified);
}

/// `Checked`, whose digest cancels the run it belongs to and counts how often it ran.
struct Halting {
  /// Digests started so far.
  digests: AtomicUsize,
}

impl Adapter for Halting {
  fn id(&self) -> &'static str {
    "demo"
  }

  fn card(&self) -> DatasetCard {
    local().card()
  }

  fn expected(&self) -> &'static str {
    "<subject>.csv"
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    local().discover(root)
  }

  fn native(&self) -> Option<&dyn Native> {
    Some(self)
  }

  fn lowering(&self) -> Producer {
    Checked { spec: 1 }.lowering()
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    Checked { spec: 1 }.lower(input, sources, dir, job)
  }
}

impl Native for Halting {
  fn kind(&self) -> &'static str {
    Native::kind(&Checked { spec: 1 })
  }

  fn producer(&self) -> Producer {
    Native::producer(&Checked { spec: 1 })
  }

  fn parse(
    &self,
    unit: &Unit,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    Checked { spec: 1 }.parse(unit, sources, dir, job)
  }

  fn parity(&self) -> Option<&dyn Parity> {
    Some(self)
  }
}

impl Parity for Halting {
  fn producer(&self) -> Producer {
    Parity::producer(&Checked { spec: 1 })
  }

  fn digest(&self, native: &Artifact, cancel: &Cancel) -> Result<Vec<u8>, IngestError> {
    self.digests.fetch_add(1, Ordering::SeqCst);
    cancel.cancel();

    Checked { spec: 1 }.digest(native, cancel)
  }

  fn compare(&self, ours: &[u8], theirs: &[u8]) -> Result<Compared, IngestError> {
    Checked { spec: 1 }.compare(ours, theirs)
  }
}

#[test]
fn a_verify_cancelled_while_digesting_stops_the_other_units_and_changes_neither_pin() {
  let (_work, root, references, store) = workspace(&[("S1.csv", A), ("S2.csv", B), ("S3.csv", A)]);
  let built = build(&store, &Checked { spec: 1 }, &root, &Options::default()).unwrap();

  for stem in ["S1", "S2", "S3"] {
    reference(&references, stem, A);
  }

  let halting = Halting {
    digests: AtomicUsize::new(0),
  };

  let options = Options {
    jobs: 1,
    cancel: Cancel::new(),
  };

  let error = verify(&store, &halting, &references, &options).unwrap_err();
  assert!(error.is_cancelled(), "{error}");

  assert_eq!(
    halting.digests.load(Ordering::SeqCst),
    1,
    "no unit starts after the cancellation"
  );

  assert_eq!(pinned_source(&store, "demo").unwrap().unwrap().0, built.source_key);
  assert_eq!(pinned_dataset(&store, "demo").unwrap().unwrap().0, built.key);
}
