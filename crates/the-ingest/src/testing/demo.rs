//! The demo dataset: a folder of `<subject>.csv` files, read by the smallest adapter that lowers something.

use std::fs;
use std::io::Read as _;
use std::path::{Path, PathBuf};

use the_adapter::{Adapter, IngestError, Job, Lowering, Remote, RemoteFile, Source, Unit};
use the_ir::{
  Access, Channel, ChannelKind, ChannelStatus, DatasetCard, DatasetId, Event, EventKind, Level, Modality, Montage,
  Paradigm, Provenance, RecordingId, RecordingWriter, SignalForm, StreamKind, SubjectId, TaskId,
};
use the_store::{FileEntry, Producer, producer};

/// The sampling rate the demo declares for its one channel, in hertz.
const RATE_HZ: f64 = 100.0;

/// The demo adapter's version: in its card, in every recording's provenance and in its lowering's producer.
const VERSION: u32 = 1;

/// The task every demo recording belongs to.
const TASK: &str = "read";

/// A demo dataset that names no real one: a folder of `<subject>.csv` files.
///
/// Each line of a file is one sentence and the EEG samples recorded over it, on one channel at 100 Hz
/// (`The cat sat.;1 2 3 4`). A file is one unit and lowers to one recording of task `read`. A file name may carry a
/// prefix before its subject (`b_S1.csv` is subject `S1`), so unit names need not sort like subjects. The adapter
/// has no native parse: its lowering reads the source itself, in one pass.
///
/// # Examples
///
/// ```
/// use the_ingest::Adapter;
/// use the_ingest::testing::Demo;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// std::fs::write(root.path().join("S1.csv"), "The cat sat.;1 2 3 4\n")?;
/// std::fs::write(root.path().join("b_S2.csv"), "A dog ran.;5 6 7\n")?;
/// std::fs::write(root.path().join("notes.txt"), "not a unit")?;
///
/// let mut units = Demo::default().discover(root.path())?;
/// units.sort_by(|a, b| a.name.cmp(&b.name));
///
/// // One unit per `.csv` file. A prefix before the subject is not part of it.
/// let found: Vec<(&str, &str)> = units.iter().map(|unit| (unit.name.as_str(), unit.subject.as_str())).collect();
/// assert_eq!(found, [("S1.csv", "S1"), ("b_S2.csv", "S2")]);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default)]
pub struct Demo {
  /// Where the files are published, if anywhere: what [`Adapter::remote`] answers, as [`Remote::Files`].
  pub remote: Option<Vec<RemoteFile>>,
}

impl Demo {
  /// The dataset's id: its pins are `source.demo` and `dataset.demo`.
  pub const ID: &'static str = "demo";
}

impl Adapter for Demo {
  fn id(&self) -> &'static DatasetId {
    const { &DatasetId::from_static(Self::ID) }
  }

  fn card(&self) -> DatasetCard {
    DatasetCard {
      id: const { DatasetId::from_static(Self::ID) },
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
      adapter: Self::ID.to_owned(),
      adapter_version: VERSION,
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
      let entry = entry.map_err(|source| IngestError::io(root, source))?;
      let name = entry.file_name().to_string_lossy().into_owned();

      let Some(stem) = name.strip_suffix(".csv") else {
        continue;
      };

      // Whatever stands before the last `_` is a prefix, not part of the subject.
      let subject = stem.rsplit_once('_').map_or(stem, |(_, subject)| subject);

      let bytes = entry
        .metadata()
        .map_err(|source| IngestError::io(entry.path(), source))?
        .len();

      units.push(Unit {
        subject: subject.to_owned(),
        session: None,
        task: Some(TASK.to_owned()),
        files: vec![name.clone()],
        bytes,
        name,
      });
    }

    Ok(units)
  }

  fn lowering(&self) -> Producer {
    producer!("the-ingest/testing-demo-lower", VERSION)
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    sources: &mut [Source],
    dir: &Path,
    job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let [source] = sources else {
      return Err(IngestError::Unrecognised {
        path: dir.to_path_buf(),
        reason: format!("expected one source file, got {}", sources.len()),
      });
    };

    let path = source.path().to_path_buf();
    let mut text = String::new();

    // Reading the source is what fingerprints it, so it is read once, front to back.
    source
      .read_to_string(&mut text)
      .map_err(|error| IngestError::io(&path, error))?;

    job.progress(source.len());

    lower_text(input, &text, dir, job)
  }
}

/// Lowers the demo's text into one recording in `dir`: one sentence event per line, over the samples of that line.
///
/// [`Demo`] calls it with the text of its source file. An adapter built on the demo that gets the text another way
/// (from a native artifact, say) calls it too.
///
/// # Errors
///
/// [`IngestError::Unrecognised`] naming the unit and the line that has no `;` or holds a sample that is not a
/// number, [`IngestError::Ir`] if the recording cannot be written, [`IngestError::Cancelled`] if `job` says so.
///
/// # Examples
///
/// ```
/// use the_ingest::testing::lower_text;
/// use the_ingest::{Job, Lowering, Unit};
/// use the_ir::Recording;
/// use the_store::Cancel;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let unit = Unit {
///   name: "S1.csv".to_owned(),
///   subject: "S1".to_owned(),
///   session: None,
///   task: Some("read".to_owned()),
///   files: vec!["S1.csv".to_owned()],
///   bytes: 38,
/// };
///
/// let (cancel, progress) = (Cancel::new(), |_| {});
/// let job = Job::new(&cancel, &progress);
/// let dir = tempfile::tempdir()?;
///
/// let input = Lowering { unit: &unit, native: None };
/// lower_text(&input, "The cat sat.;1 2 3 4\nA dog ran.;5 6 7\n", dir.path(), &job)?;
///
/// // Two sentences, each with the samples of its own line.
/// let recording = Recording::open(dir.path())?;
/// assert_eq!(recording.events()?.len(), 2);
/// assert_eq!(recording.span_samples(0, 1)?, [5.0, 6.0, 7.0]);
/// # Ok(())
/// # }
/// ```
pub fn lower_text(input: &Lowering<'_>, text: &str, dir: &Path, job: &Job<'_>) -> Result<Vec<FileEntry>, IngestError> {
  let id = RecordingId {
    dataset: const { DatasetId::from_static(Demo::ID) },
    subject: SubjectId::new(input.unit.subject.clone()),
    session: None,
    task: TaskId::new(TASK),
    run: None,
    aggregate: false,
  };

  let provenance = Provenance {
    adapter: Demo::ID.to_owned(),
    adapter_version: VERSION,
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

  let eeg = writer.add_stream("eeg", StreamKind::Neural, RATE_HZ, "declared", montage)?;
  let mut samples = Vec::<f32>::new();

  for (number, line) in text.lines().enumerate() {
    job.check()?;

    let malformed = |reason: &str| IngestError::Unrecognised {
      path: PathBuf::from(&input.unit.name),
      reason: format!("line {}: {reason}", number + 1),
    };

    let (sentence, values) = line.split_once(';').ok_or_else(|| malformed("no `;`"))?;
    samples.clear();

    for value in values.split_whitespace() {
      samples.push(value.parse().map_err(|_| malformed("a sample is not a number"))?);
    }

    // A sentence event over the span of samples recorded while it was read.
    let span = writer.append_span(eeg, &samples, None)?;
    let sentence = writer.text(Level::Sentence, sentence)?;

    let event = writer.add_event(Event {
      text: Some(sentence),
      ..Event::new(EventKind::Sentence)
    })?;

    writer.add_extent(event, eeg, span, 0, samples.len() as u64)?;
  }

  writer.finish()?;

  // Every file in `dir` is hashed by the store; none was hashed while it was written.
  Ok(Vec::new())
}
