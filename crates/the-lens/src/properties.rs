//! The five properties a thought embedding must meet, each as a card: a status, the measure behind it, and when there
//! is a number, its interval, chance level and basis. A card that cannot be tested here says why, with no number.

use serde::{Deserialize, Serialize};
use the_store::Closed;
use the_verdict::{GroupedProbe, Interval, MetricName};

/// The protocol the invariance test reads: whole subjects held out, several scored by one model.
pub const INVARIANCE_PROTOCOL: &str = "hold_out_groups";

/// The equivalence margin of the subject probe above (and below) its balanced chance.
pub const INVARIANCE_MARGIN: f64 = 0.05;

/// The level of each one-sided test of the equivalence (the 90% interval serves both).
pub const INVARIANCE_ALPHA: f64 = 0.05;

/// The power the equivalence test must have, at a true balanced accuracy of chance, for the card to pass.
pub const MIN_POWER: f64 = 0.8;

// Relative, so a space of unit-norm rows with a tiny jitter is collapsed however its rows are scaled: the probe
// standardises its features and would read the jitter back up.
/// Total variance of the rows over their mean squared norm below which the space is taken as collapsed.
pub const COLLAPSED_SHARE: f64 = 1e-9;

/// The one-sided 95% standard normal quantile.
const Z_95: f64 = 1.644_853_626_951_472_2;

/// What a card concludes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Status {
  /// The property holds on this basis.
  Pass,
  /// It does not.
  Fail,
  /// This data cannot test it.
  Untestable,
  /// Another run is needed to test it.
  Needs,
}

/// One property's card.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Property {
  /// The property.
  pub name: String,
  /// What the card concludes.
  pub status: Status,
  /// What was measured.
  pub measure: String,
  /// The number, when there is one.
  pub value: Option<f64>,
  /// Its interval.
  pub ci: Option<Interval>,
  /// Its chance level.
  pub chance: Option<f64>,
  /// What it rests on: role, rows, protocol.
  pub basis: String,
  /// How to read it.
  pub note: String,
}

impl Property {
  /// A card with no number.
  fn bare(name: &str, status: Status, measure: &str, basis: &str, note: &str) -> Self {
    Self {
      name: name.to_owned(),
      status,
      measure: measure.to_owned(),
      value: None,
      ci: None,
      chance: None,
      basis: basis.to_owned(),
      note: note.to_owned(),
    }
  }
}

/// One floor of the run's scorecard: what decodability is compared with.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloorLine {
  /// The gallery's label.
  pub gallery: String,
  /// The floor.
  pub floor: String,
  /// The floor's value of the metric.
  pub value: f64,
  /// Whether the score clears it.
  pub cleared: bool,
}

/// Decodability as the run's held-out report scored it: one metric per gallery, with every floor.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Decodability {
  /// Per gallery: label, metric name, value, interval, chance.
  pub scores: Vec<(String, String, f64, Interval, f64)>,
  /// Every floor of every gallery.
  pub floors: Vec<FloorLine>,
  /// The presentation the reader galleries' queries were shown in, as Verdict names it.
  pub presentation: Option<String>,
  /// Whether any reader gallery's queries are stimulus-and-position-locked.
  pub locked: bool,
}

impl Decodability {
  /// Top-10 (or the first metric) of every card of a held-out report, with its floors and presentation.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_lens::properties::Decodability;
  ///
  /// let empty = Decodability::from_cards(std::iter::empty());
  /// assert!(!empty.cleared(), "no score clears nothing");
  /// ```
  pub fn from_cards<'a>(cards: impl IntoIterator<Item = (&'a String, &'a the_verdict::Scorecard)>) -> Self {
    let mut found = Self::default();
    for (label, card) in cards {
      let metric = card.metric(MetricName::Top(10)).or_else(|| card.metrics.first());
      let Some(metric) = metric else { continue };

      found.scores.push((
        label.clone(),
        metric.name.name().into_owned(),
        metric.value,
        metric.ci,
        metric.chance,
      ));

      for outcome in &metric.floors {
        found.floors.push(FloorLine {
          gallery: label.clone(),
          floor: outcome.floor.to_string(),
          value: outcome.value,
          cleared: outcome.cleared,
        });
      }

      if let Some(presentation) = metric.basis.presentation {
        found.presentation = Some(presentation.to_string());
        // One locked gallery is enough for the caveat: its shared variance may be the lock's.
        found.locked |= presentation.is_locked();
      }
    }

    found
  }

  /// Whether there is a score and every floor of every gallery is cleared.
  #[must_use]
  pub fn cleared(&self) -> bool {
    !self.scores.is_empty() && !self.floors.is_empty() && self.floors.iter().all(|line| line.cleared)
  }
}

/// What the invariance card is computed from.
pub struct InvarianceInputs<'a> {
  /// The run's protocol.
  pub protocol: &'a str,
  /// The role of the rows read.
  pub role: Option<&'a str>,
  /// The subject probe of those rows, or why there is none.
  pub probe: Result<&'a GroupedProbe, String>,
  /// The total variance of those rows over their mean squared norm (0 for rows of no length).
  pub variance: f64,
  /// The run's decodability.
  pub decodability: &'a Decodability,
}

/// `ci` when both bounds are finite: an unknown interval is written as none.
fn finite(ci: Interval) -> Option<Interval> {
  Some(ci).filter(|ci| ci.low.is_finite() && ci.high.is_finite())
}

/// The standard normal distribution function, by the complementary error function's rational approximation
/// (Abramowitz and Stegun 7.1.26; absolute error below 1.5e-7).
fn normal_cdf(x: f64) -> f64 {
  let z = x.abs() / std::f64::consts::SQRT_2;
  let t = 1.0 / (1.0 + 0.327_591_1 * z);
  let poly =
    t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
  let tail = 0.5 * poly * (-z * z).exp();

  if x >= 0.0 { 1.0 - tail } else { tail }
}

/// The power of the two one-sided tests at margin `margin` with standard error `se`, when the truth is chance.
///
/// # Examples
///
/// ```
/// use the_lens::properties::equivalence_power;
///
/// assert!(equivalence_power(0.05, 0.01) > 0.99);
/// assert_eq!(equivalence_power(0.05, 0.05), 0.0);
/// ```
#[must_use]
pub fn equivalence_power(margin: f64, se: f64) -> f64 {
  if !(se.is_finite() && se > 0.0) {
    return 0.0;
  }

  (2.0 * normal_cdf(margin / se - Z_95) - 1.0).max(0.0)
}

/// The subject-invariance card.
///
/// Only test rows of a [`INVARIANCE_PROTOCOL`] run are read: under any other protocol one model scores one held-out
/// subject, and other roles were fitted on. The subject probe's balanced accuracy is tested for equivalence with its
/// chance within [`INVARIANCE_MARGIN`] (two one-sided tests at [`INVARIANCE_ALPHA`], read off the 90% interval over
/// resampled stimuli), and the test's power at chance is stated. The card passes only when the equivalence holds,
/// the power reaches [`MIN_POWER`], the space has not collapsed, and decodability clears every brain-free floor: a
/// space that ignores the brain is subject-invariant too. On stimulus-and-position-locked presentation, the note
/// says the shared variance is locked to both.
///
/// # Examples
///
/// ```
/// use the_lens::properties::{Decodability, InvarianceInputs, Status, subject_invariance};
///
/// let card = subject_invariance(&InvarianceInputs {
///   protocol: "loso",
///   role: Some("test"),
///   probe: Err("not run".into()),
///   variance: 1.0,
///   decodability: &Decodability::default(),
/// });
///
/// assert_eq!(card.status, Status::Needs);
/// assert!(card.note.contains("hold_out_groups"));
/// ```
#[must_use]
pub fn subject_invariance(inputs: &InvarianceInputs<'_>) -> Property {
  let name = "subject invariance";
  let measure = "subject-ID probe: ridge classifier, balanced accuracy, CV grouped by stimulus; TOST at margin 0.05";
  let basis = format!(
    "role {}; protocol {}",
    inputs.role.unwrap_or("every role"),
    inputs.protocol
  );

  if inputs.protocol != INVARIANCE_PROTOCOL || inputs.role != Some("test") {
    return Property::bare(
      name,
      Status::Needs,
      measure,
      &basis,
      "needs a hold_out_groups run, read on its test rows: under any other protocol one model scores one subject",
    );
  }

  let probe = match inputs.probe {
    Ok(probe) => probe,
    Err(ref reason) => {
      return Property::bare(
        name,
        Status::Untestable,
        measure,
        &basis,
        &format!("no subject probe: {reason}"),
      );
    }
  };

  let ci90 = probe.interval(1.0 - 2.0 * INVARIANCE_ALPHA);
  let power = equivalence_power(INVARIANCE_MARGIN, probe.standard_error());
  let equivalent = ci90.low > probe.chance - INVARIANCE_MARGIN && ci90.high < probe.chance + INVARIANCE_MARGIN;
  let carries = ci90.low >= probe.chance + INVARIANCE_MARGIN;
  let locked = if inputs.decodability.locked {
    "; shared variance is stimulus-and-position-locked"
  } else {
    ""
  };

  let (status, note) = if inputs.variance < COLLAPSED_SHARE {
    (
      Status::Fail,
      format!(
        "the space has collapsed (variance {:.3e}): a chance probe says nothing",
        inputs.variance
      ),
    )
  } else if carries {
    (
      Status::Fail,
      "the probe reads the subject above chance plus the margin".to_owned(),
    )
  } else if !equivalent {
    (
      Status::Untestable,
      format!("inconclusive: the 90% interval leaves the margin (power {power:.2})"),
    )
  } else if power < MIN_POWER {
    (
      Status::Untestable,
      format!("underpowered: power {power:.2} below {MIN_POWER}"),
    )
  } else if !inputs.decodability.cleared() {
    (
      Status::Fail,
      "equivalent to chance, but decodability does not clear every brain-free floor: a space that ignores the \
       brain is subject-invariant too"
        .to_owned(),
    )
  } else {
    (
      Status::Pass,
      format!("equivalent to chance within 0.05 (power {power:.2}){locked}"),
    )
  };

  Property {
    name: name.to_owned(),
    status,
    measure: measure.to_owned(),
    value: Some(probe.value).filter(|value| value.is_finite()),
    ci: finite(probe.ci),
    chance: Some(probe.chance),
    basis: format!(
      "{basis}; {} rows over {} stimuli, {} folds; 90% interval [{:.4}, {:.4}]; power {power:.2}",
      probe.rows, probe.groups, probe.folds, ci90.low, ci90.high
    ),
    note: format!("{note}{}", if status == Status::Pass { "" } else { locked }),
  }
}

/// The compositionality card: never a number on this data.
#[must_use]
pub fn compositionality(basis: &str) -> Property {
  Property::bare(
    "compositionality",
    Status::Untestable,
    "none",
    basis,
    "untestable on this data: needs a balanced-order corpus",
  )
}

/// The device and montage card: untestable on one montage, and no cross-device test is built.
#[must_use]
pub fn device_agnosticism(montages: &[String], basis: &str) -> Property {
  let mut distinct = montages.to_vec();
  distinct.sort();
  distinct.dedup();

  let note = if distinct.len() <= 1 {
    "untestable: one device in the data".to_owned()
  } else {
    format!(
      "untestable: {} montages, but no cross-device test is built",
      distinct.len()
    )
  };

  Property::bare(
    "device and montage agnosticism",
    Status::Untestable,
    "none",
    &format!("{basis}; montages {distinct:?}"),
    &note,
  )
}

/// The decodability card, read from the run's scorecard, not recomputed: it passes when every floor is cleared.
#[must_use]
pub fn decodability(found: &Decodability, basis: &str) -> Property {
  let Some((label, metric, value, ci, chance)) = found.scores.first() else {
    return Property::bare(
      "decodability",
      Status::Needs,
      "none",
      basis,
      "the run has no held-out report",
    );
  };

  let floors: Vec<String> = found
    .floors
    .iter()
    .map(|line| {
      format!(
        "{} on {}: {:.4} ({})",
        line.floor,
        line.gallery,
        line.value,
        if line.cleared { "cleared" } else { "not cleared" }
      )
    })
    .collect();

  Property {
    name: "decodability".to_owned(),
    status: if found.cleared() { Status::Pass } else { Status::Fail },
    measure: format!("{metric} on gallery {label}, from the run's held-out report"),
    value: Some(*value).filter(|value| value.is_finite()),
    ci: finite(*ci),
    chance: Some(*chance).filter(|chance| chance.is_finite()),
    basis: format!(
      "{basis}; presentation {}",
      found.presentation.as_deref().unwrap_or("unrecorded")
    ),
    note: if floors.is_empty() {
      "no floor was scored".to_owned()
    } else {
      floors.join("; ")
    },
  }
}

/// A control arm that can falsify a decodability claim.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Control {
  /// The window fixed in length: gaze duration cannot reach the encoder.
  Fixed,
  /// Targets shuffled over the training rows.
  Shuffled,
  /// Noise in place of the recording.
  Noise,
  /// EOG channels only: the eye-movement leak.
  EogOnly,
  /// A ridge from the flattened epoch to the target: the linear baseline.
  Ridge,
}

/// A run of a control arm that counts against a result: finished, with a held-out report, under the same protocol and
/// held-out set.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ArmRun {
  /// The arm.
  pub arm: String,
  /// The run's short id.
  pub run: String,
}

/// The falsifiability checklist: the floors scored and the control arms run against this result, and the rest.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Falsifiability {
  /// Floors scored and control arms run, each arm with the runs that count.
  pub run: Vec<String>,
  /// Control arms not run.
  pub not_run: Vec<String>,
}

impl Falsifiability {
  /// The checklist from the floors of `found` and the `arms` run against this result: finished runs of the same
  /// experiment, dataset, protocol and held-out set, each with a held-out report.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_lens::properties::{ArmRun, Decodability, Falsifiability};
  ///
  /// let fixed = ArmRun { arm: "fixed".into(), run: "3f2a9c1e00000000".into() };
  /// let base = ArmRun { arm: "base".into(), run: "aa00000000000000".into() };
  /// let list = Falsifiability::of(&Decodability::default(), &[base, fixed]);
  ///
  /// assert_eq!(list.run, ["arm fixed (run 3f2a9c1e00000000)"]);
  /// assert!(list.not_run.contains(&"arm shuffled".to_owned()));
  /// ```
  #[must_use]
  pub fn of(found: &Decodability, arms: &[ArmRun]) -> Self {
    let mut run: Vec<String> = found
      .floors
      .iter()
      .map(|line| format!("floor {}", line.floor))
      .collect();
    run.sort();
    run.dedup();

    let mut not_run = Vec::new();

    for control in Control::ALL {
      let mut ids: Vec<&str> = arms
        .iter()
        .filter(|arm| arm.arm == control.name())
        .map(|arm| arm.run.as_str())
        .collect();
      ids.sort_unstable();
      ids.dedup();

      if ids.is_empty() {
        not_run.push(format!("arm {}", control.name()));
      } else {
        let plural = if ids.len() == 1 { "" } else { "s" };
        run.push(format!("arm {} (run{plural} {})", control.name(), ids.join(", ")));
      }
    }

    Self { run, not_run }
  }
}
