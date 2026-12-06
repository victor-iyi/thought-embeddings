//! [`Fit`]: the rows anything fitted for a scoring saw, and the unit it holds out; [`ModelFit`]: the subjects the
//! scored model was trained on; each checked against what a scoring scores.

use std::collections::HashSet;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::{Gallery, Readings, VerdictError};

/// The rows a transform, a standardisation or a floor was fitted on before scoring.
///
/// A train split never contains a held-out subject (a subject the gallery queries); an enrollment may contain the
/// held-out subject's calibration readings; a train split over stimuli holds out sentences, so every subject trains
/// and none of a query's sentence's readings may. None may contain a scored query.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Fit {
  /// Nothing was fitted.
  #[default]
  None,
  /// Fitted on the training subjects' readings.
  TrainSplit {
    /// The reading rows fitted on.
    rows: Vec<usize>,
  },
  /// Fitted with the held-out subject's calibration readings.
  Enrollment {
    /// The reading rows fitted on.
    rows: Vec<usize>,
  },
  /// Fitted on the training stimuli's readings, every subject's: the split holds out stimuli (sentences), not
  /// subjects, and the model was trained on `rows` and selected on `validated`.
  TrainStimuli {
    /// The reading rows fitted (and trained) on.
    rows: Vec<usize>,
    /// The reading rows the model was selected on: their stimuli are no more held out than the training ones.
    validated: Vec<usize>,
  },
}

impl Fit {
  /// The rows fitted on (none for [`Fit::None`]).
  #[must_use]
  pub fn rows(&self) -> &[usize] {
    match self {
      Self::None => &[],
      Self::TrainSplit { rows } | Self::Enrollment { rows } | Self::TrainStimuli { rows, .. } => rows,
    }
  }

  /// The rows of a fit on the training readings: a train split, over subjects or over stimuli; `None` otherwise.
  #[must_use]
  pub fn train_rows(&self) -> Option<&[usize]> {
    match self {
      Self::TrainSplit { rows } | Self::TrainStimuli { rows, .. } => Some(rows),
      Self::None | Self::Enrollment { .. } => None,
    }
  }

  /// The unit the fit holds out: stimuli for [`Fit::TrainStimuli`], subjects for every other fit.
  #[must_use]
  pub const fn held_out(&self) -> HeldOut {
    if self.holds_out_stimuli() {
      HeldOut::Stimuli
    } else {
      HeldOut::Subjects
    }
  }

  /// Whether the fit holds out stimuli rather than subjects: then every query subject trained, and a model is
  /// checked by the stimuli it saw ([`Fit::check`]), not by the subjects ([`ModelFit::check`]).
  #[must_use]
  pub const fn holds_out_stimuli(&self) -> bool {
    matches!(self, Self::TrainStimuli { .. })
  }

  /// What a metric's basis records of the fit.
  #[must_use]
  pub fn basis(&self) -> FitBasis {
    match self {
      Self::None => FitBasis::None,
      Self::TrainSplit { rows } | Self::TrainStimuli { rows, .. } => FitBasis::TrainSplit { rows: rows.len() },
      Self::Enrollment { rows } => FitBasis::Enrollment {
        calibration: rows.len(),
      },
    }
  }

  /// Refuses a fit that saw a scored query (`scored`, reading rows), or a train split holding a reading of one of
  /// the gallery's query subjects.
  ///
  /// # Errors
  ///
  /// [`VerdictError::FitSawQueries`] naming the first offending row.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::{Fit, Gallery, GallerySpec, ReadingColumns, Readings, VerdictError};
  ///
  /// let readings = Readings::new(ReadingColumns {
  ///   subjects: vec!["A".into(), "B".into()],
  ///   tasks: vec!["read".into()],
  ///   subject: vec![0, 0, 1, 1],
  ///   task: vec![0; 4],
  ///   stimulus: vec![1, 2, 1, 2],
  ///   length: vec![0; 4],
  ///   recording: None,
  /// })?;
  /// let gallery = Gallery::cross_reader(GallerySpec::CrossReader, &readings, &[0], &readings.all_rows())?;
  ///
  /// assert!(Fit::TrainSplit { rows: vec![2, 3] }.check(&gallery, &readings, &[0]).is_ok());
  /// let leak = Fit::TrainSplit { rows: vec![1, 2] }.check(&gallery, &readings, &[0]);
  /// assert!(matches!(leak, Err(VerdictError::FitSawQueries(_))), "row 1 is the held-out subject's");
  /// # Ok::<(), VerdictError>(())
  /// ```
  pub fn check(&self, gallery: &Gallery, readings: &Readings, scored: &[u32]) -> Result<(), VerdictError> {
    let scored: HashSet<usize> = scored.iter().map(|&row| row as usize).collect();

    if let Some(row) = self.rows().iter().find(|row| scored.contains(row)) {
      return Err(VerdictError::FitSawQueries(format!("fit row {row} is a scored query")));
    }

    if let Self::TrainSplit { rows } = self {
      let held_out = gallery.query_subjects();

      for &row in rows {
        if row >= readings.len() {
          return Err(VerdictError::Readings(format!(
            "fit row {row} is past the {} readings",
            readings.len()
          )));
        }

        if held_out.binary_search(&readings.subject(row)).is_ok() {
          return Err(VerdictError::FitSawQueries(format!(
            "train-split row {row} is a reading of held-out subject `{}`",
            readings.subject_name(row)
          )));
        }
      }
    }

    if let Self::TrainStimuli { rows, validated } = self {
      check_stimuli(readings, rows, validated, &scored)?;
    }

    Ok(())
  }

  /// Refuses a fit that saw one of `gallery`'s queries, or (a train split) a gallery reading of a query subject.
  ///
  /// This needs only the gallery, so a floor checks its own fit before ranking; [`Fit::check`] with the readings
  /// also catches held-out readings the gallery does not hold.
  ///
  /// # Errors
  ///
  /// [`VerdictError::FitSawQueries`] naming the first offending row.
  pub fn check_gallery(&self, gallery: &Gallery) -> Result<(), VerdictError> {
    let rows: HashSet<usize> = self.rows().iter().copied().collect();

    if let Some(row) = gallery.query_rows().iter().find(|&&row| rows.contains(&(row as usize))) {
      return Err(VerdictError::FitSawQueries(format!(
        "fit row {row} is a query of the gallery"
      )));
    }

    if let Self::TrainSplit { .. } = self
      && !gallery.spec().is_text()
    {
      let held_out = gallery.query_subjects();

      for candidate in 0..gallery.universe_len() {
        let row = gallery.universe_rows()[candidate];

        if rows.contains(&(row as usize)) && held_out.binary_search(&gallery.universe_subject(candidate)).is_ok() {
          return Err(VerdictError::FitSawQueries(format!(
            "train-split row {row} is a reading of a held-out subject"
          )));
        }
      }
    }

    Ok(())
  }
}

/// The unit a split holds out, which decides what may not be fitted on beside a query: its subject's readings, or
/// its stimulus's ([`Readings::unit_stimulus`]).
///
/// # Examples
///
/// ```
/// use the_verdict::{Fit, HeldOut};
///
/// assert_eq!(Fit::TrainSplit { rows: vec![0] }.held_out(), HeldOut::Subjects);
/// assert_eq!(Fit::TrainStimuli { rows: vec![0], validated: vec![] }.held_out(), HeldOut::Stimuli);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HeldOut {
  /// Queries are held-out subjects' readings.
  #[default]
  Subjects,
  /// Queries are every subject's readings of held-out stimuli.
  Stimuli,
}

/// Refuses a scored query (a row of `scored`) whose unit stimulus ([`Readings::unit_stimulus`], a word reading's
/// sentence) is that of a reading of `rows` (trained on) or `validated` (selected on).
///
/// # Errors
///
/// [`VerdictError::Readings`] for a row past `readings`, [`VerdictError::FitSawQueries`] for the first such query.
fn check_stimuli(
  readings: &Readings,
  rows: &[usize],
  validated: &[usize],
  scored: &HashSet<usize>,
) -> Result<(), VerdictError> {
  let mut seen = HashSet::with_capacity(rows.len() + validated.len());

  for &row in rows.iter().chain(validated) {
    if row >= readings.len() {
      return Err(VerdictError::Readings(format!(
        "fit row {row} is past the {} readings",
        readings.len()
      )));
    }

    seen.insert(readings.unit_stimulus(row));
  }

  // Rows rising, so the refusal names the same query whatever the set's order.
  let mut queries: Vec<usize> = scored.iter().copied().collect();
  queries.sort_unstable();

  for row in queries {
    if row >= readings.len() {
      return Err(VerdictError::Readings(format!(
        "scored row {row} is past the {} readings",
        readings.len()
      )));
    }

    let stimulus = readings.unit_stimulus(row);

    if stimulus != 0 && seen.contains(&stimulus) {
      return Err(VerdictError::FitSawQueries(format!(
        "query row {row} reads stimulus {stimulus:016x}, which the model trained or was selected on"
      )));
    }
  }

  Ok(())
}

/// What the scored model (the encoder) was trained on, as the caller declares it.
///
/// An embeddings archive cannot prove which subjects its encoder saw, so the scorer says it: a declared training
/// set is checked against every scored query, and an undeclared one is printed loudly with every number.
///
/// # Examples
///
/// ```
/// use the_verdict::ModelFit;
///
/// let fit = ModelFit::declared(["B", "A", "B"]);
///
/// assert_eq!(fit, ModelFit::Declared { trained_on: vec!["A".into(), "B".into()] });
/// assert!(ModelFit::Undeclared.to_string().contains("model fit: undeclared"));
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelFit {
  /// Nobody said what the model was trained on.
  #[default]
  Undeclared,
  /// The model was trained on exactly these subjects (sorted, distinct).
  Declared {
    /// The subjects' names.
    trained_on: Vec<String>,
  },
}

impl ModelFit {
  /// A declared training set of `subjects`, sorted and without repeats.
  #[must_use]
  pub fn declared<S: Into<String>>(subjects: impl IntoIterator<Item = S>) -> Self {
    let mut trained_on: Vec<String> = subjects.into_iter().map(Into::into).collect();
    trained_on.sort_unstable();
    trained_on.dedup();

    Self::Declared { trained_on }
  }

  /// Whether the training set was declared.
  #[must_use]
  pub const fn is_declared(&self) -> bool {
    matches!(self, Self::Declared { .. })
  }

  /// Refuses scoring a query (`scored`, reading rows) whose subject the model was declared to be trained on.
  ///
  /// # Errors
  ///
  /// [`VerdictError::FitSawQueries`] naming the first such query; [`VerdictError::Readings`] for a row past
  /// `readings`.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_verdict::{ModelFit, ReadingColumns, Readings, VerdictError};
  ///
  /// let readings = Readings::new(ReadingColumns {
  ///   subjects: vec!["A".into(), "B".into()],
  ///   tasks: vec!["read".into()],
  ///   subject: vec![0, 1],
  ///   task: vec![0; 2],
  ///   stimulus: vec![1, 1],
  ///   length: vec![0; 2],
  ///   recording: None,
  /// })?;
  ///
  /// assert!(ModelFit::declared(["B"]).check(&readings, &[0]).is_ok());
  /// assert!(matches!(ModelFit::declared(["A"]).check(&readings, &[0]), Err(VerdictError::FitSawQueries(_))));
  /// # Ok::<(), VerdictError>(())
  /// ```
  pub fn check(&self, readings: &Readings, scored: &[u32]) -> Result<(), VerdictError> {
    let Self::Declared { trained_on } = self else {
      return Ok(());
    };

    for &row in scored {
      let row = row as usize;

      if row >= readings.len() {
        return Err(VerdictError::Readings(format!(
          "scored row {row} is past the {} readings",
          readings.len()
        )));
      }

      let subject = readings.subject_name(row);

      if trained_on.binary_search_by(|name| name.as_str().cmp(subject)).is_ok() {
        return Err(VerdictError::FitSawQueries(format!(
          "the model was trained on subject `{subject}`, and its reading row {row} is a scored query"
        )));
      }
    }

    Ok(())
  }
}

impl fmt::Display for ModelFit {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Undeclared => {
        f.write_str("model fit: undeclared (WARNING: nothing shows the model was not trained on the scored subjects)")
      }
      Self::Declared { trained_on } => write!(
        f,
        "model fit: trained on {} subjects ({})",
        trained_on.len(),
        trained_on.join(", ")
      ),
    }
  }
}

/// What a metric's basis says about the fit: its kind and how many rows it saw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FitBasis {
  /// Nothing was fitted.
  #[default]
  None,
  /// Fitted on a train split of `rows` readings.
  TrainSplit {
    /// Readings fitted on.
    rows: usize,
  },
  /// Fitted with `calibration` enrollment readings of the held-out subject.
  Enrollment {
    /// Calibration readings fitted on.
    calibration: usize,
  },
}

impl fmt::Display for FitBasis {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::None => f.write_str("no fit"),
      Self::TrainSplit { rows } => write!(f, "fitted on a train split of {rows} readings"),
      Self::Enrollment { calibration } => write!(f, "fitted with {calibration} enrollment readings"),
    }
  }
}

#[cfg(test)]
mod tests;
