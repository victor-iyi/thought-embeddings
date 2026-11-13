//! Builds a dataset index from lowered recordings, computing its capabilities from what they hold.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use the_store::{FileEntry, Key};

use super::capability::Capability;
use super::index::{DatasetIndex, RecordingEntry, StreamSummary, level_counts};
use crate::card::DatasetCard;
use crate::error::IrError;
use crate::json::write_json;
use crate::layout::{DATASET_JSON, EventKind, IR_VERSION, NO_TEXT, StreamKind, event, event_text};
use crate::recording::{Recording, RecordingId};
use crate::text::{ContentId, Level, TextTable};

/// Accumulates recordings into a [`DatasetIndex`], computing capabilities as it reads them.
///
/// [`add`](Self::add) each recording once, then [`finish`](Self::finish); capabilities that need the whole
/// dataset (shared stimuli, several subjects or tasks, complete positions) are settled on finish.
///
/// Reading a recording is the slow half of `add`, and it needs nothing from the builder. A caller with many
/// recordings can run that half on every core with [`scan`](Self::scan) and fold the results in with
/// [`add_scan`](Self::add_scan), in the order the index should be built in.
///
/// # Examples
///
/// ```
/// use the_ir::{Capability, Dataset, DatasetBuilder, Level, Recording, Requirement, StreamKind};
/// use the_store::{Determinism, Producer, Recipe, Store};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path().join("store"))?;
///
/// // One recording, one trial labelled "house" with EEG samples, published to the store.
/// let recipe = Recipe::new("doc.recording", Producer::built_in("doc", "1"));
/// let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
///   the_ir::testing::trial(dir, "S1", "T", "house", StreamKind::Neural)?;
///
///   Ok(Vec::new())
/// })?;
///
/// let mut builder = DatasetBuilder::new(the_ir::testing::card());
/// builder.add(recipe.key(), &Recording::open(&artifact.dir)?)?;
/// let out = root.path().join("dataset");
/// std::fs::create_dir_all(&out)?;
/// let (index, _) = builder.finish(&out, false, "no parity reader")?;
/// assert!(index.has(Capability::NeuralTrial) && index.has(Capability::TextLabel));
/// assert_eq!(index.missing(&[Capability::NeuralTrial, Capability::SubjectsMulti]), [Capability::SubjectsMulti]);
/// let unmet = [Requirement::parse("neural.fixation|neural.trial")?];
/// assert!(index.unmet(&unmet).is_empty());
///
/// let dataset = Dataset::open(&out)?;
/// assert_eq!((dataset.dir(), dataset.index()), (out.as_path(), &index));
/// assert_eq!(dataset.texts().count(Level::Label), 1);
/// let recording = dataset.recording(&store, &dataset.index().recordings[0])?;
/// assert_eq!(recording.meta().id.subject, "S1");
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct DatasetBuilder {
  /// The card, stated by the adapter.
  card: DatasetCard,
  /// One entry per recording added, in the order added (sorted on finish).
  entries: Vec<RecordingEntry>,
  // A set, so refusing a repeated identity is a search, not a scan of every recording added before.
  /// The identity of every recording added so far.
  identities: BTreeSet<RecordingId>,
  /// Every text of every recording, merged.
  texts: TextTable,
  // Only "two or more readers" is ever asked of a text, so each holds its first reader and whether another followed,
  // not a set of subject names; subjects are interned so a text's reader is two bytes, not a cloned String.
  /// Who has read each text that was presented with neural samples to a (non-aggregate) subject.
  ///
  /// Each text holds its first reader, as an index into `interned`, and whether a second subject has read it since.
  readers: BTreeMap<ContentId, Readers>,
  /// Every non-aggregate subject added so far, to its index in the order first seen.
  interned: BTreeMap<String, u16>,
  /// Subjects with neural samples for some event.
  subjects: BTreeSet<String>,
  /// Tasks of every recording.
  tasks: BTreeSet<String>,
  /// Capabilities found so far.
  found: Found,
  /// Whether every neural stream so far has complete positions.
  positions: bool,
}

/// Who has read one text with neural samples, as far as [`DatasetIndex::shared_texts`] needs to know.
#[derive(Debug, Clone, Copy)]
struct Readers {
  /// The first subject who read it, as an index into [`DatasetBuilder`]'s interned subjects.
  first: u16,
  /// Whether a subject other than `first` has read it too.
  shared: bool,
}

// One bit per capability: a scan adds to it once per event row, where a tree of capabilities would be searched.
/// A set of capabilities.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Found(u32);

impl Found {
  /// The bit that stands for `capability`: its place in [`Capability::ALL`].
  const fn bit(capability: Capability) -> u32 {
    1 << capability as u32
  }

  /// Adds `capability`.
  const fn insert(&mut self, capability: Capability) {
    self.0 |= Self::bit(capability);
  }

  /// Adds every capability of `other`.
  const fn extend(&mut self, other: Self) {
    self.0 |= other.0;
  }

  /// The capabilities held, in [`Capability::ALL`] order (their sort order).
  fn sorted(self) -> Vec<Capability> {
    Capability::ALL
      .into_iter()
      .filter(|&capability| self.0 & Self::bit(capability) != 0)
      .collect()
  }
}

/// What one recording brings to a dataset index, read from the recording once by [`DatasetBuilder::scan`].
///
/// It holds the recording's index entry, the capabilities its tables show, the texts it presents with neural samples
/// and its text table (the mapped files, shared with the recording, not a copy). It borrows nothing, so scans can be
/// made on many threads and handed to [`DatasetBuilder::add_scan`] one by one.
///
/// See the [`DatasetBuilder::scan`] example.
#[derive(Debug)]
pub struct RecordingScan {
  /// The recording's directory, named in errors.
  dir: PathBuf,
  /// The recording's entry in the index.
  entry: RecordingEntry,
  /// The recording's texts.
  texts: TextTable,
  /// The capabilities the recording shows by itself.
  found: Found,
  /// Whether some event has samples in a neural stream.
  any_neural: bool,
  /// Whether every neural stream has complete positions.
  positions: bool,
  /// The texts some sentence, fixation, word onset or trial presents with neural samples: sorted, each once.
  neural_texts: Vec<ContentId>,
}

impl DatasetBuilder {
  /// Starts an index for the dataset `card` describes; only recordings of `card.id` can be added.
  ///
  /// See the [`DatasetBuilder`] example.
  #[must_use]
  pub fn new(card: DatasetCard) -> Self {
    Self {
      card,
      entries: Vec::new(),
      identities: BTreeSet::new(),
      texts: TextTable::new(),
      readers: BTreeMap::new(),
      interned: BTreeMap::new(),
      subjects: BTreeSet::new(),
      tasks: BTreeSet::new(),
      found: Found::default(),
      positions: true,
    }
  }

  /// Adds `recording`, published as `key` (its artifact's store key, kept in the index).
  ///
  /// The same as [`scan`](Self::scan) followed by [`add_scan`](Self::add_scan).
  ///
  /// See the [`DatasetBuilder`] example.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if the recording belongs to another dataset or repeats an identity, or brings the dataset
  /// past 65,536 distinct subjects: the builder is then as it was. [`IrError::Collision`] if its texts collide with
  /// earlier ones: the builder must then be dropped, as [`add_scan`](Self::add_scan) explains. [`IrError::Store`] if
  /// a table cannot be read, which an opened recording has ruled out.
  pub fn add(&mut self, key: Key, recording: &Recording) -> Result<(), IrError> {
    self.add_scan(Self::scan(key, recording)?)
  }

  /// Reads from `recording`, published as `key`, everything an index needs of it.
  ///
  /// It takes no builder, so many recordings can be scanned at once. Each scan walks the recording's events and
  /// extents once.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] or [`IrError::Store`] if a table cannot be read, which an opened recording has ruled out.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::{Capability, DatasetBuilder, Recording};
  /// use the_store::Key;
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let mut scans = Vec::new();
  ///
  /// // Two subjects read the same sentence. With many recordings, this loop is the part to run on every core.
  /// for (n, subject) in ["S1", "S2"].into_iter().enumerate() {
  ///   let dir = root.path().join(subject);
  ///   std::fs::create_dir_all(&dir)?;
  ///   the_ir::testing::reading(&dir, subject, "Hello world", true)?;
  ///   scans.push(DatasetBuilder::scan(Key::from_bytes([u8::try_from(n)?; 32]), &Recording::open(&dir)?)?);
  /// }
  ///
  /// // The fold is cheap and runs in the order the scans are given.
  /// let mut builder = DatasetBuilder::new(the_ir::testing::card());
  ///
  /// for scan in scans {
  ///   builder.add_scan(scan)?;
  /// }
  ///
  /// let out = root.path().join("dataset");
  /// std::fs::create_dir_all(&out)?;
  /// let (index, _) = builder.finish(&out, false, "synthetic")?;
  /// assert!(index.has(Capability::StimuliShared) && index.has(Capability::SubjectsMulti));
  /// assert_eq!(index.shared_texts, 1);
  /// # Ok(())
  /// # }
  /// ```
  pub fn scan(key: Key, recording: &Recording) -> Result<RecordingScan, IrError> {
    let meta = recording.meta();
    let mut found = Found::default();

    let positions = meta
      .streams
      .iter()
      .filter(|stream| stream.kind == StreamKind::Neural)
      .all(|stream| stream.montage.positions_complete());

    if meta.streams.iter().any(|stream| stream.kind == StreamKind::Gaze) {
      found.insert(Capability::GazeStream);
    }

    if meta.features.iter().any(|feature| feature.event == EventKind::Word) {
      found.insert(Capability::GazeFeatures);
    }

    let events = recording.events()?;
    let texts = recording.event_texts()?;
    let has_neural = recording.neural_events()?;
    let mut any_neural = false;
    let mut neural_texts: Vec<ContentId> = Vec::new();

    for ((row, ids), &with_neural) in events.iter().zip(texts).zip(&has_neural) {
      let kind = event::kind(row);

      if kind == Some(EventKind::Word) {
        found.insert(Capability::EventsWord);
      }

      if !with_neural {
        continue;
      }

      any_neural = true;

      let capability = match kind {
        Some(EventKind::Sentence) => Capability::NeuralSentence,
        Some(EventKind::Fixation) => Capability::NeuralFixation,
        Some(EventKind::WordOnset) => Capability::NeuralWordOnset,
        Some(EventKind::Trial) => Capability::NeuralTrial,
        Some(EventKind::Word) | None => continue,
      };

      found.insert(capability);

      // A sentence and its fixations name one text row after row: a repeat of the last id is not kept, which leaves
      // the sort below one entry per run instead of one per event.
      let text = ContentId(ids[event_text::TEXT]);

      if text.0 != NO_TEXT && neural_texts.last() != Some(&text) {
        neural_texts.push(text);
      }
    }

    neural_texts.sort_unstable();
    neural_texts.dedup();

    Ok(RecordingScan {
      dir: recording.dir().to_path_buf(),
      entry: RecordingEntry {
        key,
        id: meta.id.clone(),
        streams: meta
          .streams
          .iter()
          .map(|stream| StreamSummary {
            name: stream.name.clone(),
            kind: stream.kind,
            rate_hz: stream.rate_hz,
            channels: stream.montage.channels.len() as u64,
            rows: stream.rows,
          })
          .collect(),
        events: meta.counts.events.clone(),
      },
      texts: recording.texts().clone(),
      found,
      any_neural,
      positions,
      neural_texts,
    })
  }

  /// Adds a recording from its [`scan`](Self::scan).
  ///
  /// The index is the same whatever order the scans were made in; it depends only on the order they are added in.
  ///
  /// See the [`scan`](Self::scan) example.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if the recording belongs to another dataset or repeats an identity, or brings the dataset
  /// past 65,536 distinct subjects: the builder is then as it was. [`IrError::Collision`] if its texts collide with
  /// earlier ones: some of its texts are then already merged, so the builder must be dropped.
  pub fn add_scan(&mut self, scan: RecordingScan) -> Result<(), IrError> {
    let id = &scan.entry.id;

    if id.dataset != self.card.id {
      return Err(IrError::invalid(
        &scan.dir,
        format!("a {} recording in {}", id.dataset, self.card.id),
      ));
    }

    if self.identities.contains(id) {
      return Err(IrError::invalid(&scan.dir, format!("recording {id:?} is added twice")));
    }

    // Refused before anything is interned, so a refusal leaves the builder as it was.
    if !id.aggregate && !self.interned.contains_key(&id.subject) && self.interned.len() > usize::from(u16::MAX) {
      return Err(IrError::invalid(
        &scan.dir,
        format!(
          "subject {} is past the {} subjects a dataset holds",
          id.subject,
          1 << 16
        ),
      ));
    }

    // The one step that can fail part of the way through; everything after it cannot fail.
    self.texts.merge(&scan.texts)?;

    self.identities.insert(id.clone());
    self.tasks.insert(id.task.clone());
    self.found.extend(scan.found);
    self.positions &= scan.positions;

    // An aggregate is no reader: its texts are shared with no one.
    if !id.aggregate {
      let reader = self.intern(&id.subject);

      for &text in &scan.neural_texts {
        self
          .readers
          .entry(text)
          .and_modify(|readers| readers.shared |= readers.first != reader)
          .or_insert(Readers {
            first: reader,
            shared: false,
          });
      }

      if scan.any_neural {
        self.subjects.insert(id.subject.clone());
      }
    }

    self.entries.push(scan.entry);

    Ok(())
  }

  /// The index of `subject`, interning it on first sight.
  ///
  /// The caller has checked that a new subject still fits in `u16`; one that does not would share the last index.
  fn intern(&mut self, subject: &str) -> u16 {
    if let Some(&index) = self.interned.get(subject) {
      return index;
    }

    let index = u16::try_from(self.interned.len()).unwrap_or(u16::MAX);
    self.interned.insert(subject.to_owned(), index);

    index
  }

  /// Writes [`DATASET_JSON`] and the merged text tables into `dir`, and returns the index with the files' entries.
  ///
  /// `dir` is the dataset artifact's directory, usually a store producer's staging directory. `verified` says
  /// whether the source's native parse passed its parity gate, and `verification` how it was verified or why it is
  /// not. Recordings are sorted by subject, session, task and run. Every file written has an entry.
  ///
  /// See the [`DatasetBuilder`] example.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for a dataset without recordings, [`IrError::Store`] or [`IrError::Io`] if a file
  /// cannot be written, and [`IrError::Json`] if the index cannot be serialised.
  pub fn finish(
    mut self,
    dir: &Path,
    verified: bool,
    verification: &str,
  ) -> Result<(DatasetIndex, Vec<FileEntry>), IrError> {
    if self.entries.is_empty() {
      return Err(IrError::invalid(
        dir,
        format!("dataset {} has no recordings", self.card.id),
      ));
    }

    let by_level = self.texts.level_counts();

    for (level, capability) in [
      (Level::Sentence, Capability::TextSentence),
      (Level::Word, Capability::TextWord),
      (Level::Label, Capability::TextLabel),
    ] {
      if by_level[usize::from(level.code())] > 0 {
        self.found.insert(capability);
      }
    }

    let shared_texts = self.readers.values().filter(|readers| readers.shared).count() as u64;

    if shared_texts > 0 {
      self.found.insert(Capability::StimuliShared);
    }

    if self.subjects.len() >= 2 {
      self.found.insert(Capability::SubjectsMulti);
    }

    if self.tasks.len() >= 2 {
      self.found.insert(Capability::TasksMulti);
    }

    if self.positions && !self.subjects.is_empty() {
      self.found.insert(Capability::MontagePositions);
    }

    self.entries.sort_by(|a, b| {
      (&a.id.subject, &a.id.session, &a.id.task, &a.id.run).cmp(&(&b.id.subject, &b.id.session, &b.id.task, &b.id.run))
    });

    let texts = level_counts(&self.texts);

    let index = DatasetIndex {
      ir_version: IR_VERSION,
      card: self.card,
      verified,
      verification: verification.to_owned(),
      recordings: self.entries,
      subjects: self.subjects.into_iter().collect(),
      tasks: self.tasks.into_iter().collect(),
      capabilities: self.found.sorted(),
      texts,
      shared_texts,
    };

    let mut entries = self.texts.write(dir)?;
    // Hashed from the bytes in memory, so the store does not read the index back to hash it.
    entries.push(write_json(dir, DATASET_JSON, &index)?);

    Ok((index, entries))
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn found_capabilities_come_back_sorted_and_each_once() {
    let mut found = Found::default();
    assert_eq!(found.sorted(), Vec::new());

    for capability in [
      Capability::TasksMulti,
      Capability::TextWord,
      Capability::TasksMulti,
      Capability::NeuralTrial,
    ] {
      found.insert(capability);
    }

    assert_eq!(
      found.sorted(),
      [Capability::TextWord, Capability::NeuralTrial, Capability::TasksMulti]
    );

    let mut all = Found::default();

    for capability in Capability::ALL {
      all.insert(capability);
    }

    assert_eq!(all.sorted(), Capability::ALL, "every capability has its own bit");

    let mut sorted = Capability::ALL;
    sorted.sort_unstable();

    assert_eq!(
      sorted,
      Capability::ALL,
      "ALL order is the sort order the index is written in"
    );

    let mut other = Found::default();
    other.insert(Capability::GazeStream);
    found.extend(other);

    assert!(found.sorted().contains(&Capability::GazeStream));
  }

  #[test]
  fn a_subject_past_the_limit_is_refused_before_anything_is_added() -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    // One trial labelled "house", read by subject S1.
    let recording = crate::testing::one_trial(dir.path())?;

    // A builder that has already seen every subject its two-byte reader index can name.
    let mut full = DatasetBuilder::new(crate::testing::card());
    full.interned = (0..=u16::MAX).map(|n| (format!("subject {n}"), n)).collect();

    let refused = full.add(Key::from_bytes([1; 32]), &recording);

    assert!(
      matches!(&refused, Err(IrError::Invalid { reason, .. }) if reason.contains("past the 65536 subjects")),
      "{refused:?}"
    );

    assert_eq!(full.interned.len(), 1 << 16, "no subject was interned");
    assert!(full.texts.is_empty() && full.entries.is_empty() && full.identities.is_empty());
    assert!(full.tasks.is_empty() && full.readers.is_empty() && full.found == Found::default());

    // A subject it already knows is no new subject, so the same recording is taken once S1 is one of them.
    let mut known = DatasetBuilder::new(crate::testing::card());

    known.interned = (0..u16::MAX)
      .map(|n| (format!("subject {n}"), n))
      .chain([("S1".to_owned(), u16::MAX)])
      .collect();

    known.add(Key::from_bytes([1; 32]), &recording)?;

    assert_eq!(
      (known.interned.len(), known.entries.len(), known.texts.len()),
      (1 << 16, 1, 1)
    );

    Ok(())
  }
}
