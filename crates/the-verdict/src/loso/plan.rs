//! A plan's leave-one-subject-out summary per (arm, seed): [`plan_summary`] reads each run's report,
//! [`plan_summaries`] reads each once for several gallery labels, and [`plan_card`] with
//! [`plan_summary_from_cards`] summarise reports a host already read.

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_store::{Cancel, Key, Store};

use super::LosoSummary;
use crate::artifacts::report::{Report, read_report};
use crate::{Scorecard, VerdictError};

/// One cell of a plan: one run of an arm with a seed, holding one subject out, and its report once evaluated.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanCell {
  /// The arm's name.
  pub arm: String,
  /// The run's seed.
  pub seed: u64,
  /// The held-out subject.
  pub held_out: String,
  /// The run's `train.report` artifact; `None` until the run is evaluated.
  pub report: Option<Key>,
}

/// A plan's summary for one gallery label: one group per (arm, seed), in (arm, seed) order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanSummary {
  /// The gallery label every group summarises.
  pub label: String,
  /// The groups.
  pub groups: Vec<PlanGroup>,
}

/// One (arm, seed) of a plan: the leave-one-subject-out summary of its scored cells and every cell it lacks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanGroup {
  /// The arm.
  pub arm: String,
  /// The seed.
  pub seed: u64,
  /// The held-out subject of each fold of `summary`, in fold order.
  pub held_out: Vec<String>,
  /// The cells without a card of the label, each with why: counted, never skipped.
  pub missing: Vec<MissingCell>,
  /// The summary of the scored cells; `None` when none has a card.
  pub summary: Option<LosoSummary>,
  /// The card of each fold of `summary`, in the order of `held_out`, so a host lists them without reading the reports
  /// again. Not serialised: each card is stored in its run's report.
  #[serde(skip)]
  pub cards: Vec<Scorecard>,
}

/// A cell a summary lacks, and why.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MissingCell {
  /// The held-out subject.
  pub held_out: String,
  /// Why there is no card: no report yet, a report missing from the store, or no card of the label.
  pub reason: String,
  /// The same reason, as a closed set a host can branch on.
  pub why: MissingReason,
}

/// Why a cell of a plan has no card to summarise.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum MissingReason {
  /// The cell has no report: its run is not finished, or finished and not evaluated yet.
  NoReport,
  /// The cell names a report the store does not hold.
  ReportAbsent {
    /// The report's key.
    report: Key,
  },
  /// The cell's report has no card of the summary's label.
  NoCard {
    /// The report's key.
    report: Key,
  },
}

impl PlanSummary {
  /// Every cell the summary could not score, with its group, in group order and then cell order; empty when every
  /// cell of the plan is scored.
  pub fn unscored(&self) -> impl Iterator<Item = (&PlanGroup, &MissingCell)> {
    self
      .groups
      .iter()
      .flat_map(|group| group.missing.iter().map(move |cell| (group, cell)))
  }

  /// Whether every cell of the plan has a card of the label, so the summary covers the whole plan.
  #[must_use]
  pub fn is_complete(&self) -> bool {
    self.groups.iter().all(|group| group.missing.is_empty())
  }
}

impl PlanGroup {
  /// The group's cells: the scored ones and the missing ones.
  #[must_use]
  pub fn cells(&self) -> usize {
    self.held_out.len() + self.missing.len()
  }
}

/// Verdict's leave-one-subject-out summary per (arm, seed) of a plan for one gallery `label`: each cell's report read
/// with [`read_report`], its card of `label` taken ([`plan_card`]), and a [`LosoSummary`] built per group from them, in
/// cell order ([`plan_summary_from_cards`]).
///
/// A cell without a report, whose report the store lacks, or whose report has no card of `label` is counted in its
/// group's `missing` with the reason, never skipped silently.
///
/// # Errors
///
/// As [`read_report`] for a report that does not read, as [`LosoSummary::from_folds`] for a group whose cards were
/// not scored on one basis, [`VerdictError::Store`] when the store fails and [`VerdictError::Cancelled`] when
/// `cancel` fires.
pub fn plan_summary(
  store: &Store,
  cells: &[PlanCell],
  label: &str,
  cancel: &Cancel,
) -> Result<PlanSummary, VerdictError> {
  // Each report is read and parsed on its own: split over the pool, collected in cell order.
  let cards: Vec<Result<Scorecard, MissingReason>> = cells
    .par_iter()
    .map(|cell| {
      cancel.check()?;

      Ok(plan_card(cell, cell_report(store, cell)?, label))
    })
    .collect::<Result<_, VerdictError>>()?;

  plan_summary_from_cards(cells, cards, label)
}

/// [`plan_summary`] for each gallery label of `labels`, in the order given, with each cell's report read once.
///
/// Asking [`plan_summary`] for `n` labels reads every report `n` times; this reads each once and takes every label's
/// card from it. Each summary is the one [`plan_summary`] gives for its label. `seen` is told the key of each report
/// the store returned, once, on the thread that read it, so a host can log or count the reads; a report the store
/// lacks is not reported to it.
///
/// # Errors
///
/// As [`plan_summary`].
pub fn plan_summaries(
  store: &Store,
  cells: &[PlanCell],
  labels: &[String],
  seen: &(dyn Fn(&Key) + Sync),
  cancel: &Cancel,
) -> Result<Vec<PlanSummary>, VerdictError> {
  // Each report is read and parsed once, on the pool, in cell order; every label then takes its card from it.
  let mut reports: Vec<Option<Report>> = cells
    .par_iter()
    .map(|cell| {
      cancel.check()?;

      let Some(key) = cell.report else {
        return Ok(None);
      };

      let Some(artifact) = store.get(&key)? else {
        return Ok(None);
      };

      seen(&key);

      read_report(&artifact).map(Some)
    })
    .collect::<Result<_, VerdictError>>()?;

  let mut summaries = Vec::with_capacity(labels.len());

  // Sequential: a label's cards are taken out of reports already in memory, which is cheap beside the reads.
  for (at, label) in labels.iter().enumerate() {
    cancel.check()?;

    // A card is moved out of its report unless a later label asks for it again, when that one card is copied.
    let again = labels[at + 1..].contains(label);

    let cards = cells
      .iter()
      .zip(reports.iter_mut())
      .map(|(cell, report)| take_card(cell, report.as_mut(), label, again))
      .collect();

    summaries.push(plan_summary_from_cards(cells, cards, label)?);
  }

  Ok(summaries)
}

/// The report of `cell` as the store holds it: `None` when the cell names none or the store lacks it.
fn cell_report(store: &Store, cell: &PlanCell) -> Result<Option<Report>, VerdictError> {
  let Some(report) = cell.report else {
    return Ok(None);
  };

  store.get(&report)?.map(|artifact| read_report(&artifact)).transpose()
}

/// The card of `label` for `cell`, from `report`, the cell's report as its host already read it (`None` when the store
/// lacks it); or why there is none.
///
/// # Errors
///
/// [`MissingReason::NoReport`] when the cell names no report, [`MissingReason::ReportAbsent`] when `report` is `None`,
/// and [`MissingReason::NoCard`] when the report has no card of `label`.
///
/// # Examples
///
/// ```
/// use the_verdict::{MissingReason, PlanCell, plan_card};
///
/// let cell = PlanCell { arm: "base".into(), seed: 1, held_out: "S1".into(), report: None };
///
/// assert_eq!(plan_card(&cell, None, "cross_reader"), Err(MissingReason::NoReport));
/// ```
pub fn plan_card(cell: &PlanCell, mut report: Option<Report>, label: &str) -> Result<Scorecard, MissingReason> {
  take_card(cell, report.as_mut(), label, false)
}

/// [`plan_card`] on a report held in place: the card of `label` is moved out of it, or copied when `keep` asks that the
/// report still hold it, so no whole report is ever copied.
fn take_card(
  cell: &PlanCell,
  report: Option<&mut Report>,
  label: &str,
  keep: bool,
) -> Result<Scorecard, MissingReason> {
  let Some(key) = cell.report else {
    return Err(MissingReason::NoReport);
  };

  let Some(report) = report else {
    return Err(MissingReason::ReportAbsent { report: key });
  };

  let card = if keep {
    report.cards.get(label).map(|(_, card)| card.clone())
  } else {
    report.cards.remove(label).map(|(_, card)| card)
  };

  card.ok_or(MissingReason::NoCard { report: key })
}

/// A plan's summary for gallery `label` from each cell's card ([`plan_card`]), one per cell in cell order: one group
/// per (arm, seed), in (arm, seed) order, each summarising its scored cells in cell order and counting the others.
///
/// # Errors
///
/// [`VerdictError::Shape`] when `cards` is not one per cell, and as [`LosoSummary::from_folds`] for a group whose
/// cards were not scored on one basis.
pub fn plan_summary_from_cards(
  cells: &[PlanCell],
  cards: Vec<Result<Scorecard, MissingReason>>,
  label: &str,
) -> Result<PlanSummary, VerdictError> {
  if cards.len() != cells.len() {
    return Err(VerdictError::Shape(format!(
      "{} cards for {} cells of the plan",
      cards.len(),
      cells.len()
    )));
  }

  let mut groups: BTreeMap<(&str, u64), Gathered> = BTreeMap::new();

  for (cell, card) in cells.iter().zip(cards) {
    let group = groups.entry((cell.arm.as_str(), cell.seed)).or_default();

    match card {
      Ok(card) => {
        group.held_out.push(cell.held_out.clone());
        group.scored.push(card);
      }
      Err(why) => group.missing.push(MissingCell {
        held_out: cell.held_out.clone(),
        reason: why.describe(label),
        why,
      }),
    }
  }

  let groups = groups
    .into_iter()
    .map(
      |(
        (arm, seed),
        Gathered {
          held_out,
          scored,
          missing,
        },
      )| {
        let summary = if scored.is_empty() {
          None
        } else {
          Some(LosoSummary::from_folds(&scored)?)
        };

        Ok(PlanGroup {
          arm: arm.to_owned(),
          seed,
          held_out,
          missing,
          summary,
          cards: scored,
        })
      },
    )
    .collect::<Result<_, VerdictError>>()?;

  Ok(PlanSummary {
    label: label.to_owned(),
    groups,
  })
}

impl MissingReason {
  /// The reason in words, for a summary of gallery `label`.
  #[must_use]
  pub fn describe(&self, label: &str) -> String {
    match self {
      Self::NoReport => "no report: the run is not finished, or not evaluated yet".to_owned(),
      Self::ReportAbsent { report } => format!("report {report} is not in the store"),
      Self::NoCard { report } => format!("report {report} has no card `{label}`"),
    }
  }
}

/// One (arm, seed)'s cells as they are read: the scored ones' held-out subjects and cards, and the missing ones.
#[derive(Default)]
struct Gathered {
  /// The held-out subject of each scored cell, in cell order.
  held_out: Vec<String>,
  /// The card of each scored cell, in the same order.
  scored: Vec<Scorecard>,
  /// The cells without a card.
  missing: Vec<MissingCell>,
}
