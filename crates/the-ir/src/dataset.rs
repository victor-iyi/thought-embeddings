//! A dataset in the IR: its card, every recording's key, the merged texts, and what the data can be used for.
//!
//! A [`DatasetBuilder`] reads each lowered [`Recording`] once and computes the dataset's [`Capability`] list from what
//! the tables hold; experiments state [`Requirement`]s against that list before anything runs.
//!
//! ```
//! use the_ir::{Capability, Requirement};
//!
//! # fn main() -> Result<(), the_ir::IrError> {
//! let requirement = Requirement::parse("neural.fixation|neural.word_onset")?;
//! assert!(requirement.met_by(&[Capability::NeuralWordOnset]));
//! assert!(!requirement.met_by(&[Capability::NeuralSentence]));
//! # Ok(())
//! # }
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use the_store::{FileEntry, Key, Store};

use crate::card::DatasetCard;
use crate::error::IrError;
use crate::layout::{DATASET_JSON, EventKind, IR_VERSION, NO_TEXT, StreamKind, event, event_text, extent};
use crate::recording::{Recording, RecordingId};
use crate::text::{ContentId, Level, TextTable};

/// What a dataset's contents allow, computed from the lowered data and never declared by hand.
///
/// Experiment recipes name the capabilities they need, so a recipe that cannot run on a dataset is refused before
/// any work starts, not discovered halfway through. Each serialises as its dotted [`name`](Self::name).
///
/// ```
/// use the_ir::Capability;
///
/// assert_eq!(Capability::from_name("stimuli.shared"), Some(Capability::StimuliShared));
/// assert_eq!(Capability::StimuliShared.name(), "stimuli.shared");
/// assert_eq!(Capability::from_name("telepathy"), None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Capability {
  /// Sentence texts exist.
  #[serde(rename = "text.sentence")]
  TextSentence,
  /// Word texts exist.
  #[serde(rename = "text.word")]
  TextWord,
  /// Trial labels exist.
  #[serde(rename = "text.label")]
  TextLabel,
  /// Some sentence events have neural samples.
  #[serde(rename = "neural.sentence")]
  NeuralSentence,
  /// Some fixation events have neural samples.
  #[serde(rename = "neural.fixation")]
  NeuralFixation,
  /// Some word-onset events have neural samples.
  #[serde(rename = "neural.word_onset")]
  NeuralWordOnset,
  /// Some trial events have neural samples.
  #[serde(rename = "neural.trial")]
  NeuralTrial,
  /// Word events exist (every word presented, fixated or not).
  #[serde(rename = "events.word")]
  EventsWord,
  /// A gaze stream exists.
  #[serde(rename = "gaze.stream")]
  GazeStream,
  /// Word events carry source features (eye-tracking measures).
  #[serde(rename = "gaze.features")]
  GazeFeatures,
  /// Every neural channel of every recording has a position in a stated frame.
  #[serde(rename = "montage.positions")]
  MontagePositions,
  /// At least two subjects have neural data (aggregate recordings count as none).
  #[serde(rename = "subjects.multi")]
  SubjectsMulti,
  /// At least one text was presented, with neural samples, to two or more subjects: the cross-subject positive.
  #[serde(rename = "stimuli.shared")]
  StimuliShared,
  /// At least two tasks.
  #[serde(rename = "tasks.multi")]
  TasksMulti,
}

impl Capability {
  /// Every capability, in declaration order (which is also their sort order).
  pub const ALL: [Self; 14] = [
    Self::TextSentence,
    Self::TextWord,
    Self::TextLabel,
    Self::NeuralSentence,
    Self::NeuralFixation,
    Self::NeuralWordOnset,
    Self::NeuralTrial,
    Self::EventsWord,
    Self::GazeStream,
    Self::GazeFeatures,
    Self::MontagePositions,
    Self::SubjectsMulti,
    Self::StimuliShared,
    Self::TasksMulti,
  ];

  /// The dotted name used in catalogues, in [`DATASET_JSON`] and on the command line.
  ///
  /// # Examples
  ///
  /// See the [`Capability`] example.
  #[must_use]
  pub const fn name(self) -> &'static str {
    match self {
      Self::TextSentence => "text.sentence",
      Self::TextWord => "text.word",
      Self::TextLabel => "text.label",
      Self::NeuralSentence => "neural.sentence",
      Self::NeuralFixation => "neural.fixation",
      Self::NeuralWordOnset => "neural.word_onset",
      Self::NeuralTrial => "neural.trial",
      Self::EventsWord => "events.word",
      Self::GazeStream => "gaze.stream",
      Self::GazeFeatures => "gaze.features",
      Self::MontagePositions => "montage.positions",
      Self::SubjectsMulti => "subjects.multi",
      Self::StimuliShared => "stimuli.shared",
      Self::TasksMulti => "tasks.multi",
    }
  }

  /// The capability with this dotted name, or `None` when no capability has it; names are matched exactly.
  ///
  /// # Arguments
  ///
  /// * `name` - a dotted name such as `neural.sentence`, without surrounding whitespace.
  ///
  /// # Examples
  ///
  /// See the [`Capability`] example.
  #[must_use]
  pub fn from_name(name: &str) -> Option<Self> {
    Self::ALL.into_iter().find(|capability| capability.name() == name)
  }
}

/// What an experiment or protocol needs from a dataset: one capability, or several of which any one will do,
/// written `a|b` in catalogues. It displays as it parses.
///
/// ```
/// use the_ir::Requirement;
///
/// # fn main() -> Result<(), the_ir::IrError> {
/// let requirement = Requirement::parse("text.word | text.label")?;
/// assert_eq!(requirement.to_string(), "text.word|text.label");
/// assert_eq!(requirement.options().len(), 2);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Requirement(Vec<Capability>);

impl Requirement {
  /// Parses `a` or `a|b|...`, each a capability's dotted name; whitespace around a name is ignored.
  ///
  /// # Arguments
  ///
  /// * `text` - the requirement as a catalogue writes it.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] naming the first part that is not a capability (an empty text or an empty option
  /// included).
  ///
  /// # Examples
  ///
  /// See the [`Requirement`] example.
  pub fn parse(text: &str) -> Result<Self, IrError> {
    text
      .split('|')
      .map(|name| {
        Capability::from_name(name.trim())
          .ok_or_else(|| IrError::invalid("requirement", format!("{name:?} in {text:?} is not a capability")))
      })
      .collect::<Result<Vec<_>, _>>()
      .map(Self)
  }

  /// Whether `capabilities` meet it: whether they hold any one of its options.
  ///
  /// # Arguments
  ///
  /// * `capabilities` - what a dataset has, such as [`DatasetIndex::capabilities`].
  ///
  /// # Examples
  ///
  /// See the [`Requirement`] example.
  #[must_use]
  pub fn met_by(&self, capabilities: &[Capability]) -> bool {
    self.0.iter().any(|option| capabilities.contains(option))
  }

  /// Its options, in the order written; any one meets it.
  ///
  /// # Examples
  ///
  /// See the [`Requirement`] example.
  #[must_use]
  pub fn options(&self) -> &[Capability] {
    &self.0
  }
}

impl std::fmt::Display for Requirement {
  /// Writes the options' dotted names joined by `|`, the form [`Requirement::parse`] reads back.
  ///
  /// # Arguments
  ///
  /// * `f` - the formatter written to.
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    let names: Vec<_> = self.0.iter().map(|capability| capability.name()).collect();

    f.write_str(&names.join("|"))
  }
}

/// One stream of a recording, as the index summarises it, so a listing needs no recording opened.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamSummary {
  /// The stream's name.
  pub name: String,
  /// What it carries.
  pub kind: StreamKind,
  /// Samples per second.
  pub rate_hz: f64,
  /// Channels: the montage's channel count.
  pub channels: u64,
  /// Sample rows covered by spans.
  pub rows: u64,
}

/// One recording of the index: its store key, identity, streams and event counts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordingEntry {
  /// The recording artifact's key in the store; open it with [`Dataset::recording`].
  pub key: Key,
  /// Who and what.
  pub id: RecordingId,
  /// Its streams.
  pub streams: Vec<StreamSummary>,
  /// Events by [`EventKind::name`].
  pub events: BTreeMap<String, u64>,
}

/// A dataset's index: the contents of [`DATASET_JSON`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetIndex {
  /// The IR version it was written with; [`Dataset::open`] reads only [`IR_VERSION`].
  pub ir_version: u32,
  /// What the dataset is.
  pub card: DatasetCard,
  /// Whether the source's native parse passed its parity gate against an independent reader (every unit's native
  /// digest against the reader's digest of the same file). The lowering itself is checked by each adapter's
  /// fixture tests, which compare every extent with the native reader bit for bit, not by this flag.
  pub verified: bool,
  /// How it was verified, or why it is not.
  pub verification: String,
  /// The recordings, sorted by subject, session, task and run.
  pub recordings: Vec<RecordingEntry>,
  /// Subjects with neural samples for some event, sorted; aggregate recordings add none.
  pub subjects: Vec<String>,
  /// Tasks of every recording, sorted.
  pub tasks: Vec<String>,
  /// What the data allows, computed from the contents, sorted.
  pub capabilities: Vec<Capability>,
  /// Distinct texts by [`Level::name`]; levels without texts are absent.
  pub texts: BTreeMap<String, u64>,
  /// Distinct texts presented with neural samples to two or more (non-aggregate) subjects.
  pub shared_texts: u64,
}

impl DatasetIndex {
  /// Whether the dataset has `capability`.
  ///
  /// # Arguments
  ///
  /// * `capability` - the capability asked about.
  ///
  /// # Examples
  ///
  /// See the [`DatasetBuilder`] example.
  #[must_use]
  pub fn has(&self, capability: Capability) -> bool {
    self.capabilities.contains(&capability)
  }

  /// The capabilities in `required` the dataset lacks, in the order given.
  ///
  /// # Arguments
  ///
  /// * `required` - every capability a recipe needs.
  ///
  /// # Examples
  ///
  /// See the [`DatasetBuilder`] example.
  #[must_use]
  pub fn missing(&self, required: &[Capability]) -> Vec<Capability> {
    required.iter().copied().filter(|c| !self.has(*c)).collect()
  }

  /// The requirements the dataset does not meet, in the order given; empty when it can run the recipe.
  ///
  /// # Arguments
  ///
  /// * `required` - every requirement a recipe states.
  ///
  /// # Examples
  ///
  /// See the [`DatasetBuilder`] example.
  #[must_use]
  pub fn unmet<'a>(&self, required: &'a [Requirement]) -> Vec<&'a Requirement> {
    required
      .iter()
      .filter(|requirement| !requirement.met_by(&self.capabilities))
      .collect()
  }
}

/// Accumulates recordings into a [`DatasetIndex`], computing capabilities as it reads them.
///
/// [`add`](Self::add) each recording once, then [`finish`](Self::finish); capabilities that need the whole
/// dataset (shared stimuli, several subjects or tasks, complete positions) are settled on finish.
///
/// # Examples
///
/// ```
/// # use the_ir::*;
/// # use the_store::{Determinism, Producer, Recipe, Store};
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # let channel = Channel { name: "Cz".into(), kind: ChannelKind::Eeg, unit: Unit::Microvolt, position: None,
/// #   orientation: None, status: ChannelStatus::Good };
/// # let montage = Montage { name: "cap".into(), frame: None, provenance: None, positions_source: "none".into(),
/// #   reference: None, channels: vec![channel] };
/// # let id = RecordingId { dataset: "demo".into(), subject: "S1".into(), session: None, task: "T".into(),
/// #   run: None, aggregate: false };
/// # let provenance = Provenance { adapter: "doc".into(), adapter_version: 1, source: "memory".into(),
/// #   omissions: vec![], notes: vec![] };
/// # let card = DatasetCard { id: "demo".into(), name: "Demo".into(), version: "1".into(), modality: Modality::Eeg,
/// #   paradigm: Paradigm::NaturalReading, languages: vec!["en".into()], citation: "none".into(), doi: None,
/// #   license: "CC0".into(), access: Access::Open, url: "https://example.org".into(), preprocessing: vec![],
/// #   adapter: "doc".into(), adapter_version: 1 };
/// let root = tempfile::tempdir()?;
/// let store = Store::open(root.path().join("store"))?;
///
/// // One recording, one trial labelled "house" with EEG samples, published to the store.
/// let recipe = Recipe::new("doc.recording", Producer::built_in("doc", "1"));
/// let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
///   let mut writer = RecordingWriter::create(dir, id, SignalForm::Continuous, provenance, vec![])
///     .map_err(|e| e.to_string())?;
///   let write = |writer: &mut RecordingWriter| -> Result<(), IrError> {
///     let eeg = writer.add_stream("eeg", StreamKind::Neural, 250.0, "header", montage)?;
///     let span = writer.append_span(eeg, &[0.0; 4], None)?;
///     let label = writer.text(Level::Label, "house")?;
///     let trial = writer.add_event(Event { text: Some(label), ..Event::new(EventKind::Trial) })?;
///     writer.add_extent(trial, eeg, span, 0, 4)
///   };
///   write(&mut writer).map_err(|e| e.to_string())?;
///   writer.finish().map_err(|e| e.to_string())?;
///   Ok(Vec::new())
/// })?;
///
/// let mut builder = DatasetBuilder::new(card);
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
  /// Every text of every recording, merged.
  texts: TextTable,
  // Only "two or more readers" is ever asked of a text, so each holds its first reader and whether another followed,
  // not a set of subject names; subjects are interned so a text's reader is two bytes, not a cloned String.
  /// For each text presented with neural samples to a (non-aggregate) subject: its first reader, as an index into
  /// `interned`, and whether a second subject has read it since.
  readers: BTreeMap<ContentId, Readers>,
  /// Every non-aggregate subject added so far, to its index in the order first seen.
  interned: BTreeMap<String, u16>,
  /// Subjects with neural samples for some event.
  subjects: BTreeSet<String>,
  /// Tasks of every recording.
  tasks: BTreeSet<String>,
  /// Capabilities found so far.
  found: BTreeSet<Capability>,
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

impl DatasetBuilder {
  /// Starts an index for the dataset `card` describes; only recordings of `card.id` can be added.
  ///
  /// # Arguments
  ///
  /// * `card` - the dataset's card, as its adapter states it; its `id` must match every recording added.
  ///
  /// # Examples
  ///
  /// See the [`DatasetBuilder`] example.
  #[must_use]
  pub fn new(card: DatasetCard) -> Self {
    Self {
      card,
      entries: Vec::new(),
      texts: TextTable::new(),
      readers: BTreeMap::new(),
      interned: BTreeMap::new(),
      subjects: BTreeSet::new(),
      tasks: BTreeSet::new(),
      found: BTreeSet::new(),
      positions: true,
    }
  }

  /// Adds the recording published as `key`.
  ///
  /// # Arguments
  ///
  /// * `key` - the recording artifact's store key, kept in the index.
  /// * `recording` - the recording, opened (and so checked).
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if the recording belongs to another dataset or repeats an identity, or brings the dataset
  /// past 65,536 distinct subjects; [`IrError::Collision`] if its texts collide with earlier ones, and
  /// [`IrError::Store`] if a table cannot be read.
  ///
  /// # Examples
  ///
  /// See the [`DatasetBuilder`] example.
  pub fn add(&mut self, key: Key, recording: &Recording) -> Result<(), IrError> {
    let meta = recording.meta();

    if meta.id.dataset != self.card.id {
      return Err(IrError::invalid(
        recording.dir(),
        format!("a {} recording in {}", meta.id.dataset, self.card.id),
      ));
    }

    if self.entries.iter().any(|entry| entry.id == meta.id) {
      return Err(IrError::invalid(
        recording.dir(),
        format!("recording {:?} is added twice", meta.id),
      ));
    }

    let reader = if meta.id.aggregate {
      None
    } else {
      Some(self.intern(recording.dir(), &meta.id.subject)?)
    };

    self.texts.merge(recording.texts())?;
    self.tasks.insert(meta.id.task.clone());

    // Indexed by an extent's stream column; a column naming no stream is not neural.
    let neural: Vec<bool> = meta
      .streams
      .iter()
      .map(|stream| stream.kind == StreamKind::Neural)
      .collect();

    for stream in meta.streams.iter().filter(|stream| stream.kind == StreamKind::Neural) {
      self.positions &= stream.montage.positions_complete();
    }

    if meta.streams.iter().any(|stream| stream.kind == StreamKind::Gaze) {
      self.found.insert(Capability::GazeStream);
    }

    if meta.features.iter().any(|feature| feature.event == EventKind::Word) {
      self.found.insert(Capability::GazeFeatures);
    }

    let events = recording.events()?;
    let texts = recording.event_texts()?;
    let mut has_neural = vec![false; events.len()];

    for row in recording.extents()? {
      if usize::try_from(row[extent::STREAM])
        .ok()
        .and_then(|stream| neural.get(stream))
        .is_some_and(|&neural| neural)
        && let Some(flag) = usize::try_from(row[extent::EVENT])
          .ok()
          .and_then(|e| has_neural.get_mut(e))
      {
        *flag = true;
      }
    }

    let mut any_neural = false;

    for ((row, ids), &with_neural) in events.iter().zip(texts).zip(&has_neural) {
      let kind = EventKind::from_code(row[event::KIND]);

      if kind == Some(EventKind::Word) {
        self.found.insert(Capability::EventsWord);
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

      self.found.insert(capability);

      if let Some(reader) = reader
        && ids[event_text::TEXT] != NO_TEXT
      {
        self
          .readers
          .entry(ContentId(ids[event_text::TEXT]))
          .and_modify(|readers| readers.shared |= readers.first != reader)
          .or_insert(Readers {
            first: reader,
            shared: false,
          });
      }
    }

    if any_neural && !meta.id.aggregate {
      self.subjects.insert(meta.id.subject.clone());
    }

    self.entries.push(RecordingEntry {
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
    });

    Ok(())
  }

  /// The index of `subject`, interning it on first sight.
  ///
  /// # Arguments
  ///
  /// * `dir` - the recording's directory, named in the error.
  /// * `subject` - a non-aggregate recording's subject code.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if `subject` would be the 65,537th distinct subject.
  fn intern(&mut self, dir: &Path, subject: &str) -> Result<u16, IrError> {
    if let Some(&index) = self.interned.get(subject) {
      return Ok(index);
    }

    let index = u16::try_from(self.interned.len()).map_err(|_| {
      IrError::invalid(
        dir,
        format!("subject {subject} is past the {} subjects a dataset holds", 1 << 16),
      )
    })?;

    self.interned.insert(subject.to_owned(), index);

    Ok(index)
  }

  /// Writes [`DATASET_JSON`] and the merged text tables into `dir`, and returns the index with the entries of the
  /// files it hashed as it wrote them.
  ///
  /// Recordings are sorted by subject, session, task and run.
  ///
  /// # Arguments
  ///
  /// * `dir` - the dataset artifact's directory, usually a store producer's staging directory.
  /// * `verified` - whether the source's native parse passed its parity gate.
  /// * `verification` - how it was verified, or why it is not.
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] for a dataset without recordings, [`IrError::Store`] or [`IrError::Io`] if a file
  /// cannot be written, and [`IrError::Json`] if the index cannot be serialised.
  ///
  /// # Examples
  ///
  /// See the [`DatasetBuilder`] example.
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

    for (level, capability) in [
      (Level::Sentence, Capability::TextSentence),
      (Level::Word, Capability::TextWord),
      (Level::Label, Capability::TextLabel),
    ] {
      if self.texts.count(level) > 0 {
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
      capabilities: self.found.into_iter().collect(),
      texts,
      shared_texts,
    };

    let entries = self.texts.write(dir)?;
    let path = dir.join(DATASET_JSON);

    let mut text = serde_json::to_vec_pretty(&index).map_err(|source| IrError::Json {
      path: path.clone(),
      source,
    })?;

    text.push(b'\n');
    fs::write(&path, text).map_err(|source| IrError::io(&path, source))?;

    Ok((index, entries))
  }
}

/// The pin naming dataset `dataset`'s current THE-IR index: `dataset.<dataset>`.
///
/// # Examples
///
/// ```
/// assert_eq!(the_ir::dataset_pin("alice-eeg"), "dataset.alice-eeg");
/// ```
#[must_use]
pub fn dataset_pin(dataset: &str) -> String {
  format!("dataset.{dataset}")
}

/// A dataset artifact, opened for reading: its index and merged texts; recordings open on demand from the store.
#[derive(Debug)]
pub struct Dataset {
  /// The artifact directory.
  dir: PathBuf,
  /// The parsed [`DATASET_JSON`].
  index: DatasetIndex,
  /// Every text of every recording.
  texts: TextTable,
}

impl Dataset {
  /// Opens the dataset artifact in `dir`, checking that its text tables hold what the index counts.
  ///
  /// # Arguments
  ///
  /// * `dir` - the dataset artifact's directory, holding [`DATASET_JSON`].
  ///
  /// # Errors
  ///
  /// [`IrError::Io`] or [`IrError::Json`] if [`DATASET_JSON`] cannot be read, [`IrError::Version`] for another IR
  /// version, [`IrError::Invalid`] or [`IrError::Store`] if the text tables do not read, and [`IrError::Invalid`]
  /// if they disagree with the index's per-level counts.
  ///
  /// # Examples
  ///
  /// See the [`DatasetBuilder`] example.
  pub fn open(dir: impl AsRef<Path>) -> Result<Self, IrError> {
    let dir = dir.as_ref();
    let path = dir.join(DATASET_JSON);
    let text = fs::read(&path).map_err(|source| IrError::io(&path, source))?;
    let index: DatasetIndex = serde_json::from_slice(&text).map_err(|source| IrError::Json { path, source })?;

    if index.ir_version != IR_VERSION {
      return Err(IrError::Version {
        at: dir.to_path_buf(),
        found: index.ir_version,
        expected: IR_VERSION,
      });
    }

    let texts = TextTable::read(dir)?;
    let counted = level_counts(&texts);

    if counted != index.texts {
      return Err(IrError::invalid(
        dir,
        format!("{DATASET_JSON} counts texts {:?}, the tables {counted:?}", index.texts),
      ));
    }

    Ok(Self {
      dir: dir.to_path_buf(),
      texts,
      index,
    })
  }

  /// The dataset's artifact directory.
  ///
  /// # Examples
  ///
  /// See the [`DatasetBuilder`] example.
  #[must_use]
  pub fn dir(&self) -> &Path {
    &self.dir
  }

  /// The index: card, recordings, capabilities and counts.
  ///
  /// # Examples
  ///
  /// See the [`DatasetBuilder`] example.
  #[must_use]
  pub fn index(&self) -> &DatasetIndex {
    &self.index
  }

  /// Every text of every recording, merged.
  ///
  /// # Examples
  ///
  /// See the [`DatasetBuilder`] example.
  #[must_use]
  pub fn texts(&self) -> &TextTable {
    &self.texts
  }

  /// Opens the dataset index pinned as [`dataset_pin`]`(dataset)` in `store`, with its key, or `None` if it was never
  /// built.
  ///
  /// # Arguments
  ///
  /// * `store` - the store holding the pin.
  /// * `dataset` - the dataset id.
  ///
  /// # Errors
  ///
  /// [`IrError::Lost`] if the pin names an artifact the store no longer holds, [`IrError::Store`] if the store fails,
  /// and as [`Dataset::open`] otherwise.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ir::Dataset;
  /// use the_store::Store;
  ///
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// assert!(Dataset::pinned(&store, "demo")?.is_none(), "never built");
  /// # Ok(())
  /// # }
  /// ```
  pub fn pinned(store: &Store, dataset: &str) -> Result<Option<(Key, Self)>, IrError> {
    let pin = dataset_pin(dataset);

    let Some(key) = store.pinned(&pin)? else {
      return Ok(None);
    };

    let artifact = store.get(&key)?.ok_or(IrError::Lost { pin, key })?;

    Ok(Some((key, Self::open(&artifact.dir)?)))
  }

  /// Opens recording `entry` of the index from `store`.
  ///
  /// # Arguments
  ///
  /// * `store` - the store that holds the recording artifacts (local, with any remote tier it was opened with).
  /// * `entry` - one of [`DatasetIndex::recordings`].
  ///
  /// # Errors
  ///
  /// [`IrError::Invalid`] if the store no longer holds it, [`IrError::Store`] if the store cannot be read, and as
  /// [`Recording::open`] otherwise.
  ///
  /// # Examples
  ///
  /// See the [`DatasetBuilder`] example.
  pub fn recording(&self, store: &Store, entry: &RecordingEntry) -> Result<Recording, IrError> {
    let artifact = store
      .get(&entry.key)?
      .ok_or_else(|| IrError::invalid(&self.dir, format!("recording {} is not in the store", entry.key)))?;

    Recording::open(artifact.dir)
  }
}

/// Units of `texts` by [`Level::name`], levels without units left out: the form [`DatasetIndex::texts`] stores.
///
/// # Arguments
///
/// * `texts` - the merged text units of a dataset.
fn level_counts(texts: &TextTable) -> BTreeMap<String, u64> {
  Level::ALL
    .into_iter()
    .map(|level| (level.name().to_owned(), texts.count(level) as u64))
    .filter(|(_, count)| *count > 0)
    .collect()
}
