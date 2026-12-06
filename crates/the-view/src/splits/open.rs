//! [`View::splits`]: builds or finds a split's artifact and opens it as [`Splits`].

use std::sync::Mutex;

use the_store::{Recipe, producer};

use super::members::Splits;
use super::plans::{read_plans, write_split};
use super::spec::{Fold, Protocol, Split};
use super::{FOLDS, SKIPPED, SPLITS_VERSION};
use crate::error::ViewError;
use crate::json::read_json;
use crate::produce::produce;
use crate::view::View;

impl View {
  /// The split `split` describes.
  ///
  /// It comes from one store artifact per (spec, units), built on all cores the first time and mapped after. Its
  /// units are another artifact, shared by every split of the unit kind. Each fold's promises are checked as it is
  /// built: [`Protocol`] lists them.
  ///
  /// # Errors
  ///
  /// Before any work: [`ViewError::Unmet`] if the dataset lacks `subjects.multi` (or `tasks.multi` for transfer), and
  /// [`ViewError::Request`] for no event of the unit kind, fewer than four subjects (held-out stimuli need one), a
  /// percent outside 1 to 99 (1 to 49 for held-out stimuli), or fewer than two held-out groups. In the build: fewer
  /// than four subjects with qualifying units (or than the groups asked for; one under held-out stimuli), no fold that
  /// could be built, or more than
  /// [`MAX_NEAR_CANDIDATES`] candidates or [`MAX_NEAR_PAIRS`] near-duplicates. Then as the store and the IR fail, and
  /// [`ViewError::Cancelled`] once the view's token fires.
  ///
  /// [`MAX_NEAR_CANDIDATES`]: super::MAX_NEAR_CANDIDATES
  /// [`MAX_NEAR_PAIRS`]: super::MAX_NEAR_PAIRS
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Protocol, Role, Split, View, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::readers(&store, "readers")?;
  ///
  /// let view = View::open(&store, "readers")?;
  /// let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Sentence))?;
  /// assert_eq!(splits.folds().len(), 6);
  /// assert_eq!(splits.members(0).role(Role::Test).len(), 9, "S1's 9 sentences with EEG");
  /// # Ok(())
  /// # }
  /// ```
  pub fn splits(&self, split: &Split) -> Result<Splits, ViewError> {
    self.cancel().check()?;

    let index = self.dataset().index();
    let stimuli_only = matches!(split.protocol, Protocol::HoldOutStimuli { .. });

    let missing = index.missing(&split.protocol.needs());

    if !missing.is_empty() {
      return Err(ViewError::Unmet {
        dataset: index.card.id.to_string(),
        missing,
      });
    }

    let unit = split.unit.name();

    if !index
      .recordings
      .iter()
      .any(|entry| entry.events.get(unit).is_some_and(|&n| n > 0))
    {
      return Err(ViewError::Request(format!(
        "dataset {} has no {unit} events",
        index.card.id
      )));
    }

    if index.subjects.len() < 4 && !stimuli_only {
      return Err(ViewError::Request(format!(
        "{} subjects: a fold needs one held out, two validating and at least one training",
        index.subjects.len()
      )));
    }

    if let Protocol::LosoStimulus { percent } | Protocol::Enrollment { percent } = split.protocol
      && !(1..=99).contains(&percent)
    {
      return Err(ViewError::Request(format!("a share of {percent}%: it must be 1 to 99")));
    }

    if let Protocol::HoldOutStimuli { percent } = split.protocol
      && !(1..=49).contains(&percent)
    {
      return Err(ViewError::Request(format!(
        "a share of {percent}%: held-out stimuli test one share and validate another, so it must be 1 to 49"
      )));
    }

    if let Protocol::HoldOutGroups { groups } = split.protocol
      && groups < 2
    {
      return Err(ViewError::Request(format!(
        "{groups} held-out groups: there must be at least two"
      )));
    }

    let table = self.split_units(split.unit)?;

    let recipe = Recipe::new("view.splits", producer!("the-view/splits", SPLITS_VERSION))
      .params(&(split, table.output.to_hex()))?;

    let (artifact, outcome) = produce(self.store(), &recipe, |dir| {
      write_split(&table, split, self.cancel(), dir)
    })?;

    let folds: Vec<Fold> = read_json(&artifact.dir, FOLDS)?;
    let plans = read_plans(&artifact.dir, &table, folds.len(), split.protocol)?;
    let qualifying = table.qualifying(split.protocol);
    let selected = self.selection();

    Ok(Splits {
      split: *split,
      key: artifact.key(),
      outcome,
      skipped: read_json(&artifact.dir, SKIPPED)?,
      last: Mutex::new(None),
      folds,
      table,
      plans,
      qualifying,
      everything: selected.iter().all(|&s| s),
      selected,
    })
  }
}
