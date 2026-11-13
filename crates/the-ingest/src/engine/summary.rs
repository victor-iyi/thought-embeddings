//! What a build reports: the time each stage took, what each unit's job did, and the whole build's summary.

use std::path::PathBuf;
use std::time::Duration;

use the_ir::{Capability, DatasetIndex};
use the_store::{Key, Outcome};

use crate::index::SourceIndex;

/// Wall time a unit spent per stage; a stage that was a store hit costs only its lookup.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StageTimes {
  /// The native parse; zero when the adapter has none.
  ///
  /// It includes the hashing of the source, done in the same pass when its fingerprint was not cached.
  pub native: Duration,
  /// The lowering into a THE-IR recording.
  ///
  /// It includes the hashing of the source when the adapter has no native parse.
  pub lower: Duration,
}

impl std::ops::AddAssign for StageTimes {
  /// Adds `other`'s time to each stage.
  fn add_assign(&mut self, other: Self) {
    self.native += other.native;
    self.lower += other.lower;
  }
}

/// What one unit's job found or did.
#[derive(Debug, Clone)]
pub struct UnitOutcome {
  /// The unit's name, unique within the dataset (`sub-01_task-read.csv`).
  pub name: String,
  /// How the native artifact was obtained (a store hit or produced now), if the adapter parses natively.
  pub native: Option<Outcome>,
  /// Where the store holds the native artifact, as the build got it, if the adapter parses natively.
  pub native_dir: Option<PathBuf>,
  /// The THE-IR recording artifact.
  pub recording: Key,
  /// Where the store holds the recording, as the build got it.
  pub recording_dir: PathBuf,
  /// How the recording was obtained.
  pub lowered: Outcome,
  /// Wall time per stage.
  pub times: StageTimes,
}

/// What [`build`](crate::build) did.
///
/// [`build`](crate::build)'s example reads one after each of two builds. The `csv_dataset` and `resume_build` examples
/// print theirs: what that run lowered, what it found in the store, and that a build of an unchanged folder did
/// nothing.
#[derive(Debug, Clone)]
pub struct BuildSummary {
  /// The dataset id.
  pub dataset: String,
  /// Per unit, sorted by name.
  pub units: Vec<UnitOutcome>,
  /// The source index artifact, pinned as [`source_pin`](crate::source_pin).
  pub source_key: Key,
  /// The source index.
  pub source: SourceIndex,
  /// The dataset index artifact, pinned as [`dataset_pin`](crate::dataset_pin).
  pub key: Key,
  /// Where the store holds the dataset index artifact, as the build got it.
  ///
  /// With [`UnitOutcome::native_dir`] and [`UnitOutcome::recording_dir`], a caller that reads what was just built
  /// need not ask the store for each artifact again (a second lookup and check of every one).
  pub dir: PathBuf,
  /// How the dataset index was obtained.
  pub outcome: Outcome,
  /// The dataset index.
  pub index: DatasetIndex,
  /// Staging entries of interrupted runs removed from the store at the start.
  pub swept: usize,
  /// Wall time of the whole build.
  pub elapsed: Duration,
}

impl BuildSummary {
  /// Units whose native artifact was produced by this run, kept or not (see [`BuildSummary::raced`]).
  #[must_use]
  pub fn parsed(&self) -> usize {
    self.units.iter().filter(|u| u.native.is_some_and(produced)).count()
  }

  /// Recordings lowered by this run, kept or not (see [`BuildSummary::raced`]).
  #[must_use]
  pub fn lowered(&self) -> usize {
    self.units.iter().filter(|u| produced(u.lowered)).count()
  }

  // A build normally reports none: a source whose fingerprint was lost is hashed before anything is parsed. One
  // shows that another run published the same artifact while this one was producing it.
  /// Parses and lowerings this run did and then threw away: work done twice.
  ///
  /// The store held their artifact by the time they finished ([`Outcome::Raced`]).
  #[must_use]
  pub fn raced(&self) -> usize {
    self
      .units
      .iter()
      .flat_map(|u| u.native.into_iter().chain([u.lowered]))
      .filter(|outcome| *outcome == Outcome::Raced)
      .count()
  }

  /// Whether the run did no work at all: every artifact, both indexes included, was already in the store.
  #[must_use]
  pub fn nothing_done(&self) -> bool {
    self.parsed() == 0 && self.lowered() == 0 && self.outcome == Outcome::Hit
  }

  /// Time per stage, summed over units.
  #[must_use]
  pub fn times(&self) -> StageTimes {
    let mut total = StageTimes::default();

    for unit in &self.units {
      total += unit.times;
    }

    total
  }

  /// The capabilities the dataset index declares: what experiments may ask of this dataset.
  #[must_use]
  pub fn capabilities(&self) -> &[Capability] {
    &self.index.capabilities
  }
}

/// Whether `outcome` means this run produced the artifact (it created it, or lost a race to an identical one).
pub(super) fn produced(outcome: Outcome) -> bool {
  matches!(outcome, Outcome::Created | Outcome::Raced)
}
