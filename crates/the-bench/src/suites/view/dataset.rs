//! The dataset the views are made from: subjects reading sentences, one fixation at a time.
//!
//! Every subject reads in two tasks, and each task is one recording with one neural stream. The second task starts
//! half-way through the sentences of the first, so the two tasks share half of what they read. A sentence is one
//! span of the stream, and one sentence event over all of it. Under the sentence sits one event per word, and under
//! each word the fixations on it: none, one, two or three, in turn from word to word. A word that was looked at
//! several times gives a policy something to choose from. One sentence in four holds a run of NaN rows that covers
//! one fixation whole, so the NaN scan and the masks have something to find.
//!
//! The recordings are published in a scratch store and indexed as a dataset, which is pinned the way an ingest pins
//! one. The index names its recordings as its inputs. So when the store's garbage collection removes every view
//! ([`Readers::fresh`]), the dataset stays.

use std::path::Path;
use std::time::Duration;

use rayon::prelude::*;
use the::ir::{
  DatasetBuilder, Event, EventKind, IrError, Level, Recording, RecordingId, RecordingWriter, SignalForm, StreamKind,
  dataset_pin,
};
use the::store::{Determinism, FileEntry, GcOptions, Outcome, Producer, Recipe};
use the::view::{Epoch, View};

use crate::error::{BenchError, check};
use crate::scratch::{Scratch, ScratchStore};
use crate::suites::script::{Script, Sentence};
use crate::suites::signal::signal;
use crate::suites::synthetic::{self, provenance, subject_name};

/// The dataset's id.
pub(crate) const DATASET: &str = "bench-readers";

/// The name of the one stream of every recording.
pub(super) const STREAM: &str = "eeg";

/// The tasks every subject does, one recording each.
pub(crate) const TASKS: [&str; 2] = ["read", "listen"];

/// Samples per second of the stream.
const RATE_HZ: f64 = 500.0;

/// Rows of the stream that one word takes.
const WORD_ROWS: usize = 40;

/// Fixations on a word come round in this many steps: none, one, two, three, and none again.
const FIXATION_CYCLE: usize = 4;

/// Rows from the start of one fixation on a word to the start of the next.
const FIXATION_STEP: usize = 12;

/// Rows of the first fixation on a word.
const FIRST_FIXATION_ROWS: usize = 8;

// Longer than the first, and all the same: the longest fixation on a word is then a tie between the later ones,
// which a policy has to break.
/// Rows of each later fixation on a word.
const LATER_FIXATION_ROWS: usize = 10;

/// One sentence in this many has NaN rows, in every recording.
const NAN_EVERY: usize = 4;

/// The first NaN row of such a sentence: the first row of its second word.
const NAN_FIRST: usize = WORD_ROWS;

/// NaN rows of such a sentence: enough to cover the one fixation on its second word.
const NAN_ROWS: usize = 10;

/// Rows before a fixation's onset that a window around it takes.
const WINDOW_BEFORE: usize = 10;

/// Rows from a fixation's onset on that a window around it takes.
const WINDOW_AFTER: usize = 40;

/// Where the window around a fixation's onset starts, in nanoseconds from the onset: [`WINDOW_BEFORE`] rows early.
pub(super) const WINDOW_START_NS: i64 = -20_000_000;

/// Where that window ends, in nanoseconds from the onset: [`WINDOW_AFTER`] rows on.
pub(super) const WINDOW_END_NS: i64 = 80_000_000;

/// How many times word number `word` of a sentence is looked at.
fn fixations_on(word: usize) -> usize {
  word % FIXATION_CYCLE
}

/// The first row of fixation number `fixation` on word number `word`, counted from the start of the sentence.
fn fixation_onset(word: usize, fixation: usize) -> usize {
  word * WORD_ROWS + fixation * FIXATION_STEP
}

/// Rows of fixation number `fixation` on a word.
fn fixation_rows(fixation: usize) -> usize {
  if fixation == 0 {
    FIRST_FIXATION_ROWS
  } else {
    LATER_FIXATION_ROWS
  }
}

/// Whether the sentence a subject reads at `position` in a task has NaN rows.
fn has_nan(position: usize) -> bool {
  position % NAN_EVERY == 1
}

/// The size of the dataset.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
  /// Subjects: each does both tasks, so each has two recordings. A split needs four of them.
  pub(crate) subjects: usize,
  /// Sentences a subject reads in one task. At least two, so the tasks share some and differ in some.
  pub(crate) sentences: usize,
  /// Words in each sentence. At least two: the NaN rows lie on the second.
  pub(crate) words: usize,
  /// Channels of the stream.
  pub(crate) channels: usize,
}

impl Shape {
  /// A full run: sixteen recordings of about ten megabytes of samples and ten thousand events each.
  pub(crate) const FULL: Self = Self {
    subjects: 8,
    sentences: 240,
    words: 16,
    channels: 16,
  };

  /// A quick run: the fewest subjects a split takes, with a handful of short sentences.
  pub(crate) const QUICK: Self = Self {
    subjects: 4,
    sentences: 4,
    words: 5,
    channels: 2,
  };

  /// Recordings: one per subject and task.
  pub(super) fn recordings(self) -> usize {
    self.subjects * TASKS.len()
  }

  // The second task starts half-way through the sentences of the first.
  /// Distinct sentences over both tasks.
  fn stimuli(self) -> usize {
    self.sentences + self.sentences / 2
  }

  /// The sentences of `script` that a subject reads in task number `task`, in reading order.
  fn read_in(self, task: usize, script: &Script) -> &[Sentence] {
    let first = task * (self.sentences / 2);

    &script.sentences()[first..first + self.sentences]
  }

  /// Rows of the stream in one sentence's span.
  fn sentence_rows(self) -> usize {
    self.words * WORD_ROWS
  }

  /// Sentence events over every recording: the units a split places.
  pub(super) fn sentences_read(self) -> usize {
    self.recordings() * self.sentences
  }

  /// Word events over every recording: the units the masks are over.
  pub(super) fn words_read(self) -> usize {
    self.sentences_read() * self.words
  }

  /// Words with at least one fixation, over every recording.
  pub(super) fn fixated_words(self) -> usize {
    self.sentences_read() * (0..self.words).filter(|&word| fixations_on(word) > 0).count()
  }

  /// Every fixation on every word of a sentence, as (word, fixation).
  fn fixations_of_a_sentence(self) -> impl Iterator<Item = (usize, usize)> {
    (0..self.words).flat_map(|word| (0..fixations_on(word)).map(move |fixation| (word, fixation)))
  }

  /// Fixation events over every recording.
  pub(super) fn fixations(self) -> usize {
    self.sentences_read() * self.fixations_of_a_sentence().count()
  }

  // A window that would start before its sentence's span, or end after it, makes no epoch.
  /// Fixations whose window around the onset lies inside their sentence, over every recording.
  pub(super) fn windows(self) -> usize {
    let rows = self.sentence_rows();

    let inside = self
      .fixations_of_a_sentence()
      .map(|(word, fixation)| fixation_onset(word, fixation))
      .filter(|&onset| onset >= WINDOW_BEFORE && onset + WINDOW_AFTER <= rows)
      .count();

    self.sentences_read() * inside
  }

  /// Bytes of the samples of every recording.
  pub(super) fn sample_bytes(self) -> u64 {
    (self.sentences_read() * self.sentence_rows() * self.channels * size_of::<f32>()) as u64
  }

  /// Bytes of the samples that the fixations cover, over every recording.
  pub(super) fn fixation_bytes(self) -> u64 {
    let rows: usize = self
      .fixations_of_a_sentence()
      .map(|(_, fixation)| fixation_rows(fixation))
      .sum();

    (self.sentences_read() * rows * self.channels * size_of::<f32>()) as u64
  }

  /// Sentences with NaN rows, over every recording. Each holds one run of NaN.
  pub(super) fn nan_runs(self) -> u64 {
    let in_a_recording = (0..self.sentences).filter(|&position| has_nan(position)).count();

    (self.recordings() * in_a_recording) as u64
  }

  /// NaN samples over every recording.
  pub(super) fn nan_samples(self) -> u64 {
    self.nan_runs() * (NAN_ROWS * self.channels) as u64
  }

  // The NaN rows of a sentence cover the one fixation on its second word, and reach no other.
  /// NaN samples that lie inside a fixation, over every recording.
  pub(super) fn nan_samples_in_fixations(self) -> u64 {
    self.nan_runs() * (FIRST_FIXATION_ROWS * self.channels) as u64
  }
}

/// The dataset, built and pinned in a store of its own.
pub(crate) struct Readers {
  /// The store: the recordings, the dataset index, and whatever views the benchmarks make.
  store: ScratchStore,
  /// What the dataset holds.
  shape: Shape,
}

impl Readers {
  // Written and published on all cores: each publication waits on the disk, not on a core.
  /// Writes every recording of `shape` into a scratch store, then indexes and pins the dataset.
  pub(crate) fn write(scratch: &Scratch, shape: Shape) -> Result<Self, BenchError> {
    let store = scratch.store()?;
    let script = Script::new(shape.stimuli(), shape.words);

    let recordings = (0..shape.recordings())
      .into_par_iter()
      .map(|ordinal| {
        let recipe = Recipe::new("bench.recording", producer()).params(&ordinal)?;

        let (artifact, outcome) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
          Ok(write_recording(shape, &script, ordinal, dir)?)
        })?;

        check(outcome == Outcome::Created, "a fresh store holds nothing yet")?;

        Ok((artifact.key(), Recording::open(&artifact.dir)?))
      })
      .collect::<Result<Vec<_>, BenchError>>()?;

    let mut builder = DatasetBuilder::new(synthetic::card(
      const { the::ir::DatasetId::from_static(DATASET) },
      "Benchmark readers",
    ));
    let mut recipe = Recipe::new("bench.dataset", producer());

    // Named as inputs, so the pin on the index keeps the recordings through a garbage collection.
    for (key, recording) in &recordings {
      builder.add(*key, recording)?;
      recipe = recipe.input(*key);
    }

    let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
      let (_, entries) = builder.finish(dir, false, "synthetic recordings: there is no source to verify against")?;

      Ok(entries)
    })?;

    store.pin(
      &dataset_pin(&const { the::ir::DatasetId::from_static(DATASET) }),
      &artifact.key(),
    )?;

    Ok(Self { store, shape })
  }

  /// The store that holds the dataset and its views.
  #[cfg(any(test, feature = "fixtures"))]
  pub(crate) fn store(&self) -> &the::store::Store {
    &self.store
  }

  // No pin reaches a view, so a garbage collection that spares nothing for its age removes them all.
  /// Removes every view from the store, then opens the dataset as [`Readers::opened`] does: what a build starts from.
  pub(super) fn fresh(&self) -> Result<View, BenchError> {
    let everything = GcOptions {
      apply: true,
      min_age: Duration::ZERO,
      ..GcOptions::default()
    };

    self.store.gc(everything)?;

    self.opened()
  }

  // A view opens a recording when it first needs it. Asking for the sentence epochs needs them all, so what a
  // benchmark then measures is its own view, and not the opening of the recordings.
  /// A view of the dataset with every recording already open.
  pub(crate) fn opened(&self) -> Result<View, BenchError> {
    let view = View::open(&self.store, DATASET)?;
    let sentences = view.epochs(&Epoch::new(EventKind::Sentence, STREAM))?;

    check(
      sentences.len() == self.shape.sentences_read(),
      "every sentence has its samples",
    )?;

    Ok(view)
  }

  /// One line for the reader: what the dataset holds.
  pub(super) fn note(&self) -> String {
    let shape = self.shape;

    format!(
      "view: {} recordings ({} subjects in {} tasks) holding {} of samples, with {} sentences, {} words and {} \
       fixations.",
      shape.recordings(),
      shape.subjects,
      TASKS.len(),
      crate::table::bytes(shape.sample_bytes()),
      crate::table::count(shape.sentences_read() as u64),
      crate::table::count(shape.words_read() as u64),
      crate::table::count(shape.fixations() as u64),
    )
  }
}

/// The producer of every artifact this suite publishes itself.
fn producer() -> Producer {
  the::store::producer!("the-bench/view-suite", 1)
}

/// Writes recording number `ordinal` into `dir`: one subject in one task, sentence by sentence.
///
/// # Errors
///
/// Whatever the writer refuses or cannot write.
fn write_recording(shape: Shape, script: &Script, ordinal: usize, dir: &Path) -> Result<Vec<FileEntry>, IrError> {
  let (subject, task) = (ordinal / TASKS.len(), ordinal % TASKS.len());

  let id = RecordingId {
    dataset: const { the::ir::DatasetId::from_static(DATASET) },
    subject: the::ir::SubjectId::new(subject_name(subject)),
    session: None,
    task: the::ir::TaskId::new(TASKS[task]),
    run: None,
    aggregate: false,
  };

  let mut writer = RecordingWriter::create(dir, id, SignalForm::Segmented, provenance(), vec![])?;
  let cap = synthetic::cap(shape.channels);
  let eeg = writer.add_stream(STREAM, StreamKind::Neural, RATE_HZ, "set by the benchmark", cap)?;

  // Each span is a window of one buffer, one row further on than the span before: no two spans hold the same
  // samples, and only a span with NaN rows is copied to be written.
  let rows = shape.sentence_rows();
  let samples = signal((rows + shape.sentences) * shape.channels, ordinal as u64);
  let mut with_nan = Vec::new();

  for (position, sentence) in shape.read_in(task, script).iter().enumerate() {
    let window = &samples[position * shape.channels..(position + rows) * shape.channels];

    let span = if has_nan(position) {
      with_nan.clear();
      with_nan.extend_from_slice(window);
      with_nan[NAN_FIRST * shape.channels..(NAN_FIRST + NAN_ROWS) * shape.channels].fill(f32::NAN);

      writer.append_span(eeg, &with_nan, None)?
    } else {
      writer.append_span(eeg, window, None)?
    };

    let text = writer.text(Level::Sentence, &sentence.text)?;

    let event = writer.add_event(Event {
      text: Some(text),
      ..Event::new(EventKind::Sentence)
    })?;

    writer.add_extent(event, eeg, span, 0, rows as u64)?;

    for (index, word) in sentence.words.iter().enumerate() {
      let word_text = writer.text(Level::Word, word)?;

      let placed = Event {
        parent: Some(event),
        text: Some(text),
        word_index: u32::try_from(index).ok(),
        word: Some(word_text),
        ..Event::new(EventKind::Word)
      };

      let word_event = writer.add_event(placed)?;

      for fixation in 0..fixations_on(index) {
        let looked = writer.add_event(Event {
          kind: EventKind::Fixation,
          parent: Some(word_event),
          ordinal: u32::try_from(fixation).unwrap_or(u32::MAX),
          ..placed
        })?;

        let onset = fixation_onset(index, fixation) as u64;

        writer.add_extent(looked, eeg, span, onset, fixation_rows(fixation) as u64)?;
      }
    }
  }

  Ok(writer.finish()?.1)
}

#[cfg(test)]
mod tests;
