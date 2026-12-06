//! The probes of a space: what a linear read-out of the rows of one role finds of who read, what they did and the
//! words read, each from Verdict's [`grouped_probe`] and, where brain-free features are given, the same probe on them.

use serde::{Deserialize, Serialize};
use the_runs::artifacts::labels::Labels;
use the_store::{Cancel, Store};
use the_verdict::{
  Embeddings, GroupedProbe, GroupedRequest, Grouping, Interval, PROBE_BOOTSTRAP, PROBE_LEVEL, ProbeLabels, ProbeMetric,
  ProbeTarget, VerdictError, grouped_probe, read_gaze,
};

use crate::LensError;
use crate::space::Space;

/// Frequency bands above "unseen in training": the seen word types are cut into this many bands of equal size.
pub const FREQUENCY_BANDS: usize = 3;

/// The probes a report runs, in order.
pub const TARGETS: [ProbeTarget; 6] = [
  ProbeTarget::Subject,
  ProbeTarget::Task,
  ProbeTarget::Characters,
  ProbeTarget::FrequencyBand,
  ProbeTarget::Fixation,
  ProbeTarget::Position,
];

/// Brain-free features of the space's rows (gaze, say): the floor each probe is run on as well.
#[derive(Clone, Debug)]
pub struct FloorFeatures {
  /// What the features are.
  pub name: String,
  /// One row per row of the space.
  pub values: Embeddings,
}

impl FloorFeatures {
  /// The brain-free features of `labels`' rows: the rows' gaze where the run stored it, else each row's text length
  /// in characters and its word index; `None` when the rows carry neither text nor a word index.
  ///
  /// A missing value (a word never fixated, a row with no word index) reads as 0, so every row has a full row.
  ///
  /// # Errors
  ///
  /// [`LensError::Verdict`] when the stored gaze does not read or has another number of rows, and the store's errors.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_lens::labels::{COLUMNS, Dicts, Labels, LabelsHead};
  /// use the_lens::probes::FloorFeatures;
  /// use the_store::{Key, Store};
  ///
  /// let root = tempfile::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// let labels = Labels {
  ///   head: LabelsHead {
  ///     schema: "the.lens.labels/1".into(),
  ///     embeddings: Key::from_bytes([1; 32]),
  ///     readings: Key::from_bytes([2; 32]),
  ///     dataset: vec!["demo".into()],
  ///     columns: COLUMNS.iter().map(|&name| name.to_owned()).collect(),
  ///     gaze: None,
  ///   },
  ///   rows: vec![[0, 2, 0, 0, 0, 1], [1, 2, 0, 0, 1, u32::MAX]].into(),
  ///   n_words: vec![3, 3],
  ///   first_fixation: None,
  ///   sentence: None,
  ///   dicts: Dicts {
  ///     content: vec![("1".into(), "cat".into()), ("2".into(), "sat".into())],
  ///     ..Dicts::default()
  ///   },
  /// };
  ///
  /// let floor = FloorFeatures::of(&store, &labels)?.ok_or("the rows carry text")?;
  /// assert_eq!(floor.name, "characters and position");
  /// assert_eq!(floor.values.as_slice(), &[3.0, 1.0, 3.0, 0.0]);
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  pub fn of(store: &Store, labels: &Labels) -> Result<Option<Self>, LensError> {
    let finite = |value: f64| if value.is_finite() { value } else { 0.0 };

    if let Some(key) = labels.head.gaze
      && let Some(artifact) = store.get(&key)?
    {
      let gaze = read_gaze(&artifact)?;

      if gaze.values.len() != labels.len() {
        return Err(LensError::Verdict(VerdictError::Shape(format!(
          "gaze {key} has {} rows for {} labelled rows",
          gaze.values.len(),
          labels.len()
        ))));
      }

      let values = gaze.values.as_slice().iter().map(|&value| finite(value)).collect();

      return Ok(Some(Self {
        name: "gaze".to_owned(),
        values: Embeddings::new(values, gaze.values.dim())?,
      }));
    }

    let rows = 0..labels.len();

    if rows
      .clone()
      .all(|row| labels.text(row).is_empty() && labels.word_index(row).is_none())
    {
      return Ok(None);
    }

    let values = rows
      .flat_map(|row| {
        [
          crate::as_f64(labels.text(row).chars().count()),
          labels.word_index(row).map_or(0.0, f64::from),
        ]
      })
      .collect();

    Ok(Some(Self {
      name: "characters and position".to_owned(),
      values: Embeddings::new(values, 2)?,
    }))
  }
}

/// One probe as a report carries it: the number with its interval, chance level, permutation p-value, the same probe
/// on the floor's features, and what it rests on.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Probe {
  /// The quantity probed.
  pub target: ProbeTarget,
  /// How it is scored.
  pub metric: ProbeMetric,
  /// The out-of-fold metric; `null` when the probe does not apply.
  pub value: Option<f64>,
  /// Its interval over resampled groups.
  pub ci: Option<Interval>,
  /// The metric of a read-out that ignores the rows.
  pub chance: Option<f64>,
  /// The permutation p-value.
  pub p_permutation: Option<f64>,
  /// The same probe on the floor's brain-free features; `null` when none were given.
  pub floor_value: Option<f64>,
  /// What each fold held out together.
  pub grouped_by: Grouping,
  /// The rows scored.
  pub rows: usize,
  /// Role, folds, groups, permutations and resamples behind the number.
  pub basis: String,
  /// Why there is no number, or what to read it with.
  #[serde(default, skip_serializing_if = "Option::is_none")]
  pub note: Option<String>,
}

/// The labels and groups a target reads from the space's rows, or why it cannot be probed there.
fn target_labels(space: &Space, target: ProbeTarget) -> Result<(ProbeLabels, Grouping), String> {
  let labels = &space.labels;
  let rows = 0..labels.len();

  match target {
    ProbeTarget::Subject => Ok((
      ProbeLabels::Classes(rows.map(|row| Some(labels.subject_code(row))).collect()),
      Grouping::Stimulus,
    )),
    ProbeTarget::Task => Ok((
      ProbeLabels::Classes(rows.map(|row| Some(labels.task_code(row))).collect()),
      Grouping::Stimulus,
    )),
    ProbeTarget::Characters => {
      if (0..labels.len()).all(|row| labels.text(row).is_empty()) {
        return Err("the rows carry no text".into());
      }

      Ok((
        ProbeLabels::Values(
          rows
            .map(|row| {
              Some(labels.text(row).chars().count())
                .filter(|&count| count > 0)
                .map(crate::as_f64)
            })
            .collect(),
        ),
        Grouping::WordType,
      ))
    }
    ProbeTarget::FrequencyBand => Ok((ProbeLabels::Classes(frequency_bands(space)), Grouping::WordType)),
    ProbeTarget::Position => {
      if (0..labels.len()).all(|row| labels.word_index(row).is_none()) {
        return Err("the units are not words of a sentence: no word index".into());
      }

      Ok((
        ProbeLabels::Values(rows.map(|row| labels.word_index(row).map(f64::from)).collect()),
        Grouping::WordType,
      ))
    }
    ProbeTarget::Fixation => {
      if labels.first_fixation.is_none() {
        return Err("the dataset has no gaze features: no fixation durations".into());
      }

      Ok((
        ProbeLabels::Values(rows.map(|row| labels.first_fixation(row).map(f64::from)).collect()),
        Grouping::WordType,
      ))
    }
    other => Err(format!("the report runs no {other} probe")),
  }
}

/// What a fold of `grouping` holds out together on `space`, as a basis names it: a word reading's stimulus is its
/// sentence.
fn group_name(space: &Space, grouping: Grouping) -> &'static str {
  match grouping {
    Grouping::Stimulus if space.labels.sentence.is_some() => "sentence",
    Grouping::Stimulus => "stimulus",
    Grouping::WordType => "word type",
  }
}

/// Each row's frequency band: 0 when its text never occurs among the training rows, else 1 to [`FREQUENCY_BANDS`]
/// by the training count of its text, the seen texts cut into bands of equal size (ties kept in one band).
fn frequency_bands(space: &Space) -> Vec<Option<u32>> {
  let labels = &space.labels;
  let contents = labels.dicts.content.len();
  let mut counts = vec![0_u64; contents];

  for row in labels.rows_of(Some("train")) {
    counts[labels.content(row) as usize] += 1;
  }

  let mut seen: Vec<u64> = counts.iter().copied().filter(|&count| count > 0).collect();
  seen.sort_unstable();

  let band_of = |count: u64| -> u32 {
    if count == 0 {
      return 0;
    }

    let below = seen.partition_point(|&other| other < count);
    let band = below * FREQUENCY_BANDS / seen.len().max(1);

    u32::try_from(band + 1).unwrap_or(u32::MAX)
  };

  (0..labels.len())
    .map(|row| {
      let content = labels.content(row) as usize;

      Some(band_of(counts.get(content).copied().unwrap_or(0)))
    })
    .collect()
}

/// The rows a probe reads, gathered: their values, and the label and group of each, so only these rows are held.
struct Scored {
  /// The rows' values.
  features: Embeddings,
  /// The rows' word-type groups: their content codes.
  words: Vec<u64>,
  /// The rows' stimulus groups: their sentences, which for a reading that is not a word is its own stimulus.
  sentences: Vec<u64>,
  /// Positions `0..rows`: every gathered row is read.
  positions: Vec<usize>,
}

impl Scored {
  /// Gathers `rows` of `space`.
  fn of(space: &Space, rows: &[usize]) -> Result<Self, LensError> {
    Ok(Self {
      features: Embeddings::new(space.gather(rows), space.dim)?,
      words: rows.iter().map(|&row| u64::from(space.labels.content(row))).collect(),
      sentences: rows.iter().map(|&row| space.labels.sentence(row)).collect(),
      positions: (0..rows.len()).collect(),
    })
  }

  /// A grouped probe of `labels` (one per gathered row) on `features` (the gathered rows' values, or a floor's).
  fn probe(
    &self,
    target: ProbeTarget,
    features: &Embeddings,
    labels: &ProbeLabels,
    grouping: Grouping,
    cancel: &Cancel,
  ) -> Result<GroupedProbe, VerdictError> {
    grouped_probe(
      &GroupedRequest {
        target,
        features,
        rows: &self.positions,
        labels,
        groups: match grouping {
          Grouping::Stimulus => &self.sentences,
          Grouping::WordType => &self.words,
        },
        grouping,
      },
      cancel,
    )
  }
}

/// `labels` (one per row of the space) of `rows` only, in order.
fn subset(labels: &ProbeLabels, rows: &[usize]) -> ProbeLabels {
  match labels {
    ProbeLabels::Classes(codes) => ProbeLabels::Classes(rows.iter().map(|&row| codes[row]).collect()),
    ProbeLabels::Values(values) => ProbeLabels::Values(rows.iter().map(|&row| values[row]).collect()),
  }
}

/// Runs every target of [`TARGETS`] on `rows` of `space` (and of `floor`, when given); the rows' role names the basis.
///
/// A target that does not apply to these rows (one subject, no text, no word index, no gaze features) is kept with no
/// number and a note saying why. Subject and task probes hold out whole sentences, so they cannot lean on what was
/// read.
///
/// # Errors
///
/// [`LensError::Cancelled`] when `cancel` fires, and Verdict's errors other than a probe not applying.
pub fn probes(
  space: &Space,
  rows: &[usize],
  role: Option<&str>,
  floor: Option<&FloorFeatures>,
  cancel: &Cancel,
) -> Result<Vec<Probe>, LensError> {
  let scored = Scored::of(space, rows)?;
  let floor_rows = floor
    .map(|floor| floor.values.gather(rows.iter().copied()))
    .transpose()?;
  let role = role.unwrap_or("every role");

  TARGETS
    .iter()
    .map(|&target| {
      cancel.check()?;

      let (labels, grouping) = match target_labels(space, target) {
        Ok((labels, grouping)) => (subset(&labels, rows), grouping),
        Err(reason) => return Ok(missing(target, Grouping::WordType, &reason, role)),
      };

      let probe = match scored.probe(target, &scored.features, &labels, grouping, cancel) {
        Ok(probe) => probe,
        Err(VerdictError::NotApplicable(reason)) => return Ok(missing(target, grouping, &reason, role)),
        Err(error) => return Err(error.into()),
      };
      let floor_value = match &floor_rows {
        Some(values) => match scored.probe(target, values, &labels, grouping, cancel) {
          Ok(found) => Some(found.value),
          Err(VerdictError::NotApplicable(_)) => None,
          Err(error) => return Err(error.into()),
        },
        None => None,
      };

      Ok(carried(&probe, floor_value, floor, role, group_name(space, grouping)))
    })
    .collect()
}

/// The subject probe of `rows` alone, with its resamples: what the invariance card tests.
///
/// # Errors
///
/// As [`probes`]; [`LensError::NotApplicable`] when the rows have one subject or one stimulus.
pub fn subject_probe(space: &Space, rows: &[usize], cancel: &Cancel) -> Result<GroupedProbe, LensError> {
  let scored = Scored::of(space, rows)?;
  let (labels, grouping) = target_labels(space, ProbeTarget::Subject).map_err(LensError::NotApplicable)?;

  match scored.probe(
    ProbeTarget::Subject,
    &scored.features,
    &subset(&labels, rows),
    grouping,
    cancel,
  ) {
    Ok(probe) => Ok(probe),
    Err(VerdictError::NotApplicable(reason)) => Err(LensError::NotApplicable(reason)),
    Err(error) => Err(error.into()),
  }
}

/// A probe's report entry.
fn carried(
  probe: &GroupedProbe,
  floor_value: Option<f64>,
  floor: Option<&FloorFeatures>,
  role: &str,
  groups: &str,
) -> Probe {
  let finite = |value: f64| Some(value).filter(|value| value.is_finite());
  let note = match floor {
    Some(floor) => format!("floor: the same probe on brain-free `{}` features", floor.name),
    None => "no brain-free features were given for this run: no floor".to_owned(),
  };

  Probe {
    target: probe.target,
    metric: probe.metric,
    value: finite(probe.value),
    ci: Some(probe.ci).filter(|ci| ci.low.is_finite() && ci.high.is_finite()),
    chance: finite(probe.chance),
    p_permutation: finite(probe.p_permutation),
    floor_value: floor_value.and_then(finite),
    grouped_by: probe.grouping,
    rows: probe.rows,
    basis: format!(
      "role {role}; {} folds over {} groups by {groups}; {} permutations; {PROBE_BOOTSTRAP} group resamples at \
       {PROBE_LEVEL}",
      probe.folds, probe.groups, probe.permutations
    ),
    note: Some(note),
  }
}

/// A probe that does not apply here: no number, the reason in its note.
fn missing(target: ProbeTarget, grouping: Grouping, reason: &str, role: &str) -> Probe {
  let metric = match target {
    ProbeTarget::Subject | ProbeTarget::Task | ProbeTarget::FrequencyBand => ProbeMetric::BalancedAccuracy,
    _ => ProbeMetric::R2,
  };

  Probe {
    target,
    metric,
    value: None,
    ci: None,
    chance: None,
    p_permutation: None,
    floor_value: None,
    grouped_by: grouping,
    rows: 0,
    basis: format!("role {role}"),
    note: Some(format!("not applicable: {reason}")),
  }
}
