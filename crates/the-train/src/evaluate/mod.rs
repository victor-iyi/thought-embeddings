//! The held-out evaluation of a finished run: every reading of its fold embedded by the selected weights
//! (`train.embeddings`), one Verdict scorecard per gallery of `[eval]` with every default floor, the probes, and the
//! report (`train.report`) that ties them to the record they scored.
//!
//! It is a separate step on a [`FinishedRun`], which only the lifecycle makes: held-out numbers are never in a run's
//! event stream, and nothing here can reach training, the fit or selection.

mod embed;

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::value::RawValue;
use the_compute::{Compute, NUMERICS_EPOCH};
use the_runs::artifacts::report_recipe;
use the_store::{Artifact, Cancel, Determinism, Key, Outcome, Store};
use the_verdict::artifacts::report::{Report as VerdictReport, ReportNotes, read_report, write_report};
use the_verdict::{Embeddings, ModelFit, Normalised, Readings, Scorecard, VerdictError, length_probe_over};
use the_view::Role;

pub use embed::{EmbedRole, Embedded, StoredEmbeddings, embed, embed_with_readings};
pub(crate) use embed::{HeldOut, Next};

#[cfg(all(test, feature = "testing"))]
mod tests;

use crate::contrastive::{Ask, Inputs, Scorer};
use crate::error::TrainError;
use crate::lifecycle::FinishedRun;
use crate::parts::Probe;

/// The errors of the `evaluate` module.
///
/// # Examples
///
/// ```
/// use the_train::evaluate::EvaluateError;
///
/// let error = EvaluateError::Card { label: "sentences".into(), reason: "a NaN".into() };
///
/// assert_eq!(error.to_string(), "the card of gallery sentences cannot be written as JSON: a NaN");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum EvaluateError {
  /// The inputs rebuilt from the run's record make another run's key: this store's inputs are not the run's.
  #[error(
    "the inputs rebuilt for run {} make key {found}, not the run's: this store does not hold the run's inputs",
    the_runs::pins::id(.run)
  )]
  Inputs {
    /// The run's key.
    run: Key,
    /// The key the rebuilt inputs make.
    found: Key,
  },

  /// A card that does not serialise.
  #[error("the card of gallery {label} cannot be written as JSON: {reason}")]
  Card {
    /// The gallery's label.
    label: String,
    /// Why.
    reason: String,
  },

  /// The labels of the embedded rows could not be joined or published.
  #[error(transparent)]
  Labels(the_runs::RunsError),
}

// A fold that holds stimuli out keeps the training subjects' readings of them out of training. Never trained on, they
// are the only other readers of a held-out stimulus, so a reader gallery has positives only with them. The report
// holds both views, scoring the second only when a query keeps a positive, and the reader picks which to see.
/// Whether a held-out report's reader galleries count the fold's gallery-only readings among their candidates.
///
/// # Examples
///
/// ```
/// use the_train::evaluate::GalleryReadings;
///
/// assert_eq!(GalleryReadings::default(), GalleryReadings::On);
/// assert_eq!(GalleryReadings::On.label("cross_reader"), "cross_reader");
/// assert_eq!(GalleryReadings::Off.label("cross_reader"), "cross_reader (no gallery-only readings)");
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, the_store::Closed)]
#[closed(rename_all = "lowercase", kind = "gallery readings")]
pub enum GalleryReadings {
  /// Count them: a cross-reader gallery has the other readers of a held-out stimulus as positives.
  #[default]
  On,
  /// Leave them out: candidates are the fold's own readings only.
  Off,
}

/// What [`GalleryReadings::Off`] adds to a gallery's label.
const WITHOUT: &str = " (no gallery-only readings)";

impl GalleryReadings {
  /// The report's label of gallery `label` scored this way.
  #[must_use]
  pub fn label(self, label: &str) -> String {
    match self {
      Self::On => label.to_owned(),
      Self::Off => format!("{label}{WITHOUT}"),
    }
  }
}

// Every reader gallery's positive is another subject's reading of the query's stimulus (0 is no stimulus): with none
// among the candidates, a scoring would fill every score source only to rank nothing.
/// Whether some reading of `queries` has a reading of its stimulus by another subject among `candidates`.
fn any_positive(readings: &Readings, queries: &[usize], candidates: &[usize]) -> bool {
  let mut readers: HashMap<u64, HashSet<u32>> = HashMap::new();

  for &row in candidates {
    readers
      .entry(readings.stimulus(row))
      .or_default()
      .insert(readings.subject(row));
  }

  queries.iter().filter(|&&row| readings.stimulus(row) != 0).any(|&row| {
    readers
      .get(&readings.stimulus(row))
      .is_some_and(|subjects| subjects.iter().any(|&subject| subject != readings.subject(row)))
  })
}

/// A held-out report: Verdict's report, its artifact's key, and each card as the JSON it was written as.
#[derive(Debug)]
pub struct Report {
  /// Verdict's report.
  verdict: VerdictReport,
  /// The `train.report` artifact's key.
  key: Key,
  /// Whether the store already held it.
  outcome: Outcome,
  /// Each gallery's card, by label, as one line of JSON.
  cards: BTreeMap<String, Box<RawValue>>,
}

impl Report {
  /// Reads the report `artifact` holds.
  ///
  /// # Errors
  ///
  /// Verdict's error for a report that does not read, and [`EvaluateError::Card`] for a card that does not
  /// serialise.
  fn read(artifact: &Artifact, outcome: Outcome) -> Result<Self, TrainError> {
    Self::of(read_report(artifact)?, artifact.key(), outcome)
  }

  /// `report`, stored as the artifact `key`.
  ///
  /// # Errors
  ///
  /// [`EvaluateError::Card`] for a card that does not serialise.
  fn of(report: VerdictReport, key: Key, outcome: Outcome) -> Result<Self, TrainError> {
    let cards = report
      .cards
      .iter()
      .map(|(label, (_, card))| {
        let text = serde_json::to_string(card).map_err(|error| EvaluateError::Card {
          label: label.clone(),
          reason: error.to_string(),
        })?;
        let raw = RawValue::from_string(text).map_err(|error| EvaluateError::Card {
          label: label.clone(),
          reason: error.to_string(),
        })?;

        Ok((label.clone(), raw))
      })
      .collect::<Result<_, TrainError>>()?;

    Ok(Self {
      verdict: report,
      key,
      outcome,
      cards,
    })
  }

  /// One line: the first gallery's label and its first metric as Verdict prints it, basis included.
  #[must_use]
  pub fn headline(&self) -> String {
    self.headline_with(GalleryReadings::default())
  }

  /// [`headline`](Self::headline), with the first gallery scored as `readings` says. A gallery scored one way only (a
  /// text gallery, or any gallery of a fold without gallery-only readings) reads the same either way.
  ///
  /// # Examples
  ///
  /// ```no_run
  /// use the_train::evaluate::{GalleryReadings, Report};
  ///
  /// fn both(report: &Report) -> [String; 2] {
  ///   [report.headline(), report.headline_with(GalleryReadings::Off)]
  /// }
  /// ```
  #[must_use]
  pub fn headline_with(&self, readings: GalleryReadings) -> String {
    let report = &self.verdict;
    let without = &report.notes.without;
    let line = |label: &str, card: &Scorecard| match card.metrics.first() {
      Some(metric) => format!("{label}: {metric}"),
      None => format!("{label}: no metric"),
    };

    // The first gallery scored with every candidate: a scoring without the gallery-only readings is its gallery's.
    let Some((label, (_, card))) = report
      .cards
      .iter()
      .find(|(label, _)| !without.values().any(|other| other == *label))
    else {
      return "no gallery was scored".to_owned();
    };

    let Some(other) = without.get(label).filter(|_| readings == GalleryReadings::Off) else {
      return line(label, card);
    };

    match report.cards.get(other) {
      Some((_, card)) => line(other, card),
      None => format!("{other}: nothing to score, no query has a positive"),
    }
  }

  /// Gallery `label`'s card, as the JSON Verdict wrote.
  #[must_use]
  pub fn card(&self, label: &str) -> Option<&RawValue> {
    self.cards.get(label).map(AsRef::as_ref)
  }

  /// Verdict's report.
  #[must_use]
  pub const fn report(&self) -> &VerdictReport {
    &self.verdict
  }

  /// The `train.report` artifact's key, pinned as the run's report.
  #[must_use]
  pub const fn key(&self) -> Key {
    self.key
  }

  /// [`Outcome::Hit`] when the store already held the report.
  #[must_use]
  pub const fn outcome(&self) -> Outcome {
    self.outcome
  }
}

/// The held-out evaluation of `run`, done once: a store that holds its report answers at once.
///
/// Every reading of the fold's frame is embedded by the selected weights, on `compute`'s device, or on Flex when the
/// recipe's `exec.eval_device` says so. Each gallery of `[eval]` is scored with the held-out subject's readings as
/// queries, `eval.resamples` draws, every default floor (the gaze floor among them when the frame has a gaze route),
/// and the training and validation subjects declared as trained on. The probes are fitted on the training readings.
/// What could not be computed is a line of the report's notes.
///
/// # Errors
///
/// [`EvaluateError::Inputs`] when the store's inputs are not the run's, and the errors of the view, the model,
/// Verdict and the store.
pub fn evaluate(store: &Store, run: &FinishedRun, compute: &Compute, cancel: &Cancel) -> Result<Report, TrainError> {
  match embed_leg(store, run, compute, cancel, None)? {
    HeldOutLeg::Reported(report) => Ok(*report),
    HeldOutLeg::Embedded(held) => score_leg(store, run, *held, cancel),
  }
}

/// How far the device leg of a held-out evaluation got: the report the store already held, or every reading
/// embedded, for [`score_leg`] to score.
pub(crate) enum HeldOutLeg {
  /// The store held the run's report, now pinned.
  Reported(Box<Report>),
  /// The run's inputs rebuilt, its readings and their embeddings.
  Embedded(Box<HeldOut>),
}

/// The device leg of [`evaluate`]: the stored report when there is one (pinned), else every reading of the fold
/// embedded on the device. `next` runs once, on this thread, while the embedding's last read is queued (after a
/// stored embedding is found, or a stored report): `None` everywhere but a worker that builds its next run there.
///
/// # Errors
///
/// As [`evaluate`], less Verdict's scoring; the error of `next`.
pub(crate) fn embed_leg(
  store: &Store,
  run: &FinishedRun,
  compute: &Compute,
  cancel: &Cancel,
  next: Option<Next<'_>>,
) -> Result<HeldOutLeg, TrainError> {
  embed_leg_on(store, run, None, compute, cancel, next)
}

/// [`embed_leg`] on `given`, the inputs the caller trained `run` on, when it holds them: they are used, not rebuilt,
/// when they make the run's key (else the record's are rebuilt, as [`embed_leg`] does).
///
/// [`evaluate`] shows the leg from the outside; the unit test `held_out_inputs_handed_in_embed_as_rebuilt_ones`
/// shows `given`.
///
/// # Errors
///
/// As [`embed_leg`].
pub(crate) fn embed_leg_on(
  store: &Store,
  run: &FinishedRun,
  given: Option<Inputs>,
  compute: &Compute,
  cancel: &Cancel,
  next: Option<Next<'_>>,
) -> Result<HeldOutLeg, TrainError> {
  let recipe = report_recipe(&run.key(), NUMERICS_EPOCH)?;

  if let Some(found) = store.get(&recipe.key())? {
    the_runs::pins::reported(store, &run.key(), &found.key())?;

    if let Some(next) = next {
      next()?;
    }

    return Ok(HeldOutLeg::Reported(Box::new(Report::read(&found, Outcome::Hit)?)));
  }

  Ok(HeldOutLeg::Embedded(Box::new(embed::held_out(
    store, run, given, compute, cancel, next,
  )?)))
}

/// The host leg of [`evaluate`]: `held`, the run's embedded readings, scored on every gallery with its floors and
/// probes, and the report published and pinned. It reads no device.
///
/// # Errors
///
/// The errors of Verdict and the store.
pub(crate) fn score_leg(
  store: &Store,
  run: &FinishedRun,
  held: HeldOut,
  cancel: &Cancel,
) -> Result<Report, TrainError> {
  let recipe = report_recipe(&run.key(), NUMERICS_EPOCH)?;
  let spec = &held.inputs.spec;
  let scorer = Scorer::load(store, &held.inputs, held.readings, cancel)?;
  let readings = &scorer.readings;

  let queries = readings.with_role(Role::Test);
  let everyone = readings.readings.all_rows();
  let model = ModelFit::declared(scorer.subjects(&[Role::Train, Role::Validation]));
  let stored = &held.embeddings;
  let vectors = Embeddings::from_f32(&stored.vectors, stored.dim)?;

  let mut missing = scorer.missing();
  let mut probes = Vec::new();

  if spec.recipe.eval.probes.contains(&Probe::Length) {
    let train = readings.with_role(Role::Train);

    match length_probe_over(
      &vectors,
      &readings.readings,
      (&train, &queries),
      scorer.fit.held_out(),
      cancel,
    ) {
      Ok(probe) => probes.push(probe),
      Err(VerdictError::NotApplicable(reason)) => missing.push(format!("probe length: {reason}")),
      Err(error) => return Err(error.into()),
    }
  }

  // Every reading has its row, in unit order: the stored rows are the scored matrix as they are.
  let embeddings = Normalised::new(vectors);
  let mut cards = BTreeMap::new();

  // The rows with a role: everyone but the fold's gallery-only readings. A text gallery's candidates are texts, which
  // those readings add none of, so it is scored on these once; a reader gallery is scored with the gallery-only
  // readings among its candidates, and on these alone too when that leaves a query a positive.
  let roled: Vec<usize> = everyone
    .iter()
    .copied()
    .filter(|&row| readings.roles[row].is_some())
    .collect();

  let gallery_only = everyone.len() - roled.len();
  let positives_without = gallery_only > 0 && any_positive(&readings.readings, &queries, &roled);
  let mut without = BTreeMap::new();

  // One gallery after the other: Verdict's scoring of each already fills the pool.
  for &gallery in &spec.recipe.eval.galleries {
    let label = gallery.label();
    let mut ways = vec![(label.clone(), if gallery.is_text() { &roled } else { &everyone })];

    if gallery_only > 0 && !gallery.is_text() {
      let other = GalleryReadings::Off.label(&label);

      if positives_without {
        ways.push((other.clone(), &roled));
      }

      without.insert(label, other);
    }

    for (label, candidates) in ways {
      let ask = Ask {
        spec: gallery,
        queries: &queries,
        candidates,
        model: &model,
        resamples: spec.recipe.eval.resamples,
      };

      // A banded gallery may still leave no query a positive without the gallery-only readings: that scoring then
      // has no card, as the notes' pairing tells apart. The scoring the report stands on still fails loudly.
      match scorer.card(store, ask, &embeddings, cancel) {
        Ok(cached) => {
          cards.insert(label, (cached.key, cached.card));
        }
        Err(TrainError::Verdict(VerdictError::NothingScored { .. })) if without.values().any(|o| *o == label) => {}
        Err(error) => return Err(error),
      }
    }
  }

  let report = VerdictReport {
    record: (run.key(), run.artifact().manifest.output),
    cards,
    probes,
    model_fit: model,
    notes: ReportNotes {
      floors_missing: missing,
      gaze: scorer.gaze_note(),
      parity: held.inputs.text.card.clone(),
      gallery_only_readings: gallery_only,
      without,
    },
  };

  let (artifact, outcome) =
    store.get_or_create_prehashed(&recipe, Determinism::Recipe, |dir| Ok(write_report(dir, &report)?))?;

  the_runs::pins::reported(store, &run.key(), &artifact.key())?;

  Report::of(report, artifact.key(), outcome)
}
