//! The corpus suite's builds, end to end, on a tiny synthetic stand-in for a real dataset.
//!
//! A corpus build runs in a child process, so this test has its own `main` (`harness = false`), as a bench target
//! does. It runs in three roles:
//!
//! 1. Started plainly, it writes the stand-in's source folder, then starts itself again with the folder's path in
//!    [`SOURCE_VAR`] and `.env` turned off, and removes the folder once that process is done.
//! 2. Started with [`SOURCE_VAR`] set, it is the parent: it runs the suite, which starts a child per build, and
//!    checks what comes back.
//! 3. Started with `--child`, it is the child: it builds once and reports, as any bench target's child does.

use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use the::adapter::{Adapter, IngestError, Job, Lowering, Source, Unit};
use the::ir::{
  Access, DatasetCard, DatasetId, Event, EventKind, Level, Modality, Paradigm, Provenance, RecordingId,
  RecordingWriter, SignalForm, StreamKind,
};
use the::store::{FileEntry, Producer, producer};
use the_bench::{BenchError, Options, Suite, Throughput, Tracking};

/// The counting allocator, as in a bench target: the child's heap figures come from it.
#[global_allocator]
static ALLOCATOR: Tracking = Tracking;

/// The variable that turns the workspace's `.env` off.
const NO_DOTENV: &str = "THE_NO_DOTENV";

/// The variable that hands the stand-in's source folder to the parent, and from it to each child.
const SOURCE_VAR: &str = "BENCH_CORPUS_STAND_IN";

/// The stand-in's dataset id.
const DATASET: &str = "stand-in";

/// The samples in each subject's file: three files of different sizes, so one is plainly the largest.
const SUBJECTS: [(&str, u16); 3] = [("S1", 1024), ("S2", 4096), ("S3", 2048)];

/// What a check returns.
type CheckResult = Result<(), Box<dyn std::error::Error>>;

/// The stand-in: one `<subject>.f32` file per subject, little-endian samples of one channel.
struct StandIn;

impl Adapter for StandIn {
  fn id(&self) -> &'static DatasetId {
    const { &DatasetId::from_static(DATASET) }
  }

  fn card(&self) -> DatasetCard {
    DatasetCard {
      id: const { the::ir::DatasetId::from_static(DATASET) },
      name: "Corpus stand-in".to_owned(),
      version: "1".to_owned(),
      modality: Modality::Eeg,
      paradigm: Paradigm::NaturalReading,
      languages: vec!["en".to_owned()],
      citation: "none: synthetic".to_owned(),
      doi: None,
      license: "CC0-1.0".to_owned(),
      access: Access::Open,
      url: "https://example.org".to_owned(),
      preprocessing: vec![],
      adapter: DATASET.to_owned(),
      adapter_version: 1,
    }
  }

  fn expected(&self) -> &'static str {
    "<subject>.f32"
  }

  fn discover(&self, root: &Path) -> Result<Vec<Unit>, IngestError> {
    let mut units = Vec::new();

    for entry in std::fs::read_dir(root).map_err(|source| IngestError::io(root, source))? {
      let entry = entry.map_err(|source| IngestError::io(root, source))?;
      let name = entry.file_name().to_string_lossy().into_owned();

      let Some(subject) = name.strip_suffix(".f32") else {
        continue;
      };

      let bytes = entry.metadata().map_err(|source| IngestError::io(root, source))?.len();

      units.push(Unit {
        subject: subject.to_owned(),
        session: None,
        task: None,
        files: vec![name.clone()],
        bytes,
        name,
      });
    }

    Ok(units)
  }

  fn lowering(&self) -> Producer {
    producer!("the-bench-test/stand-in", 1)
  }

  fn lower(
    &self,
    input: &Lowering<'_>,
    sources: &mut [Source],
    dir: &Path,
    _job: &Job<'_>,
  ) -> Result<Vec<FileEntry>, IngestError> {
    let [source] = sources else {
      return Err(IngestError::Unrecognised {
        path: dir.to_path_buf(),
        reason: format!("expected one source file, got {}", sources.len()),
      });
    };

    let path = source.path().to_path_buf();
    let mut bytes = Vec::new();

    std::io::Read::read_to_end(source, &mut bytes).map_err(|error| IngestError::io(&path, error))?;

    let (words, _) = bytes.as_chunks::<4>();
    let samples: Vec<f32> = words.iter().map(|word| f32::from_le_bytes(*word)).collect();

    let id = RecordingId {
      dataset: const { the::ir::DatasetId::from_static(DATASET) },
      subject: the::ir::SubjectId::new(input.unit.subject.clone()),
      session: None,
      task: the::ir::TaskId::new("read"),
      run: None,
      aggregate: false,
    };

    let provenance = Provenance {
      adapter: DATASET.to_owned(),
      adapter_version: 1,
      source: input.unit.name.clone(),
      omissions: vec![],
      notes: vec![],
    };

    let mut writer = RecordingWriter::create(dir, id, SignalForm::Segmented, provenance, vec![])?;
    let eeg = writer.add_stream("eeg", StreamKind::Neural, 100.0, "declared", montage())?;

    let span = writer.append_span(eeg, &samples, None)?;
    let text = writer.text(Level::Sentence, "the same sentence for everyone")?;

    let event = writer.add_event(Event {
      text: Some(text),
      ..Event::new(EventKind::Sentence)
    })?;

    writer.add_extent(event, eeg, span, 0, samples.len() as u64)?;
    writer.finish()?;

    Ok(Vec::new())
  }
}

/// One EEG channel without a position.
fn montage() -> the::ir::Montage {
  the::ir::Montage {
    name: "one channel".to_owned(),
    frame: None,
    provenance: None,
    positions_source: "none".to_owned(),
    reference: None,
    channels: vec![the::ir::Channel {
      name: "Cz".to_owned(),
      kind: the::ir::ChannelKind::Eeg,
      unit: the::ir::Unit::Microvolt,
      position: None,
      orientation: None,
      status: the::ir::ChannelStatus::Good,
    }],
  }
}

/// The stand-in's source folder, as the outermost process handed it on.
fn source() -> Result<PathBuf, BenchError> {
  std::env::var_os(SOURCE_VAR)
    .map(PathBuf::from)
    .ok_or_else(|| BenchError::other(format!("{SOURCE_VAR} is not set")))
}

/// The suite: the corpus suite's builds of the stand-in.
fn stand_in(suite: &mut Suite) -> Result<(), BenchError> {
  the_bench::suites::corpus::dataset(suite, &StandIn, &source()?)
}

/// Bytes of the files of `subjects`.
fn bytes_of(subjects: &[(&str, u16)]) -> u64 {
  subjects.iter().map(|&(_, samples)| u64::from(samples) * 4).sum()
}

/// The parent's side: a build of every unit and a build of the largest, each from a child with its own figures.
fn each_build_runs_in_a_child_and_reports_its_time_heap_max_rss_and_cpu_time() -> CheckResult {
  let run = the_bench::run("corpus", stand_in, &Options::quick())?;

  let [whole, largest] = &run.report.measurements[..] else {
    return Err(format!("expected two measurements, got {:?}", run.report.measurements).into());
  };

  assert_eq!(whole.name, "corpus/stand-in/build");
  assert_eq!(largest.name, "corpus/stand-in/largest-unit");

  assert_eq!(whole.throughput, Some(Throughput::Bytes(bytes_of(&SUBJECTS))));
  assert_eq!(largest.throughput, Some(Throughput::Bytes(bytes_of(&SUBJECTS[1..2]))));

  for measured in [whole, largest] {
    let usage = measured.process.ok_or("a child reports its usage")?;
    let heap = measured.heap.ok_or("a child counts its heap")?;

    assert_eq!(
      (measured.time.samples, measured.iterations),
      (1, 1),
      "{}",
      measured.name
    );

    assert!(measured.time.median_ns > 0.0, "{}", measured.name);
    assert!(heap.allocations > 0, "{}: {heap:?}", measured.name);

    assert!(
      usage.max_rss_bytes > 0 && usage.user_ns + usage.system_ns > 0,
      "{usage:?}"
    );
  }

  let table = run.table();

  assert!(table.contains("max RSS") && table.contains("cpu time"), "{table}");

  Ok(())
}

/// The outermost process: writes the source folder, runs the parent on it, and removes it.
fn outermost() -> CheckResult {
  let work = tempfile::tempdir_in(the::store::scratch_root()?)?;
  let folder = work.path().join(DATASET);
  std::fs::create_dir_all(&folder)?;

  for (subject, samples) in SUBJECTS {
    let bytes: Vec<u8> = (0..samples).flat_map(|n| f32::from(n).to_le_bytes()).collect();

    std::fs::write(folder.join(format!("{subject}.f32")), bytes)?;
  }

  // The variables cannot be set in this process (that is unsafe once threads exist), so the parent is a process
  // of its own that has them; its children inherit them.
  let status = Command::new(std::env::current_exe()?)
    .env(NO_DOTENV, "1")
    .env(SOURCE_VAR, &folder)
    .status()?;

  if status.success() {
    Ok(())
  } else {
    Err(format!("the parent ended with {status}").into())
  }
}

/// The child when started with `--child`, the parent when handed a source folder, the outermost process otherwise.
fn main() -> ExitCode {
  let is_child = std::env::args_os().any(|argument| argument == "--child");

  if is_child {
    return the_bench::main("corpus", stand_in);
  }

  let outcome = if std::env::var_os(SOURCE_VAR).is_none() {
    outermost()
  } else {
    each_build_runs_in_a_child_and_reports_its_time_heap_max_rss_and_cpu_time()
      .inspect(|()| println!("test each_build_runs_in_a_child_and_reports_its_time_heap_max_rss_and_cpu_time ... ok"))
  };

  match outcome {
    Ok(()) => ExitCode::SUCCESS,
    Err(error) => {
      eprintln!("{error}");

      ExitCode::FAILURE
    }
  }
}
