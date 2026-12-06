//! The parts a recipe slots together: one closed enum per slot, each variant a part with typed fields, defaults, a
//! version and the IR capabilities it needs, and [`PARTS`], the one listing the parser, the command line, Python and
//! the docs read.
//!
//! | Slot | Parts |
//! | --- | --- |
//! | `eval` | `verdict` |
//! | `fit` | `euclidean` (only under the `enrollment` protocol), `none`, `zscore` |
//! | `loss` | `dsiglip`, `info_nce` |
//! | `model` | `brainmodule`, `encoder`, `windowed` |
//! | `optim` | `adamw` |
//! | `program` | `contrastive`, `ridge` |
//! | `sampler` | `length_bands`, `uniform` |
//! | `schedule` | `constant`, `warmup_cosine` |
//! | `select` | `balanced_top`, `rank_percentile` |
//! | `text` | `registry` |
//! | `view` | `fixation`, `trial` |

mod macros;
mod model;
mod score;
mod train;
mod view;

use std::fmt;

use serde::{Serialize, Serializer};
use serde_json::Value;
use the_ir::{AnyOf, Capability, Requirement};
use the_store::Closed;

pub(crate) use macros::{part, slot};
pub use model::ModelPart;
pub use score::{
  BalancedTop, Eval, Floors, Probe, Program, RankPercentile, Registry, SelectPart, TextPart, WORD_LAYER,
};
pub use train::{
  Adamw, Candidates, Constant, DSiglip, Decay, Euclidean, FitPart, GradCache, InfoNce, LengthBands, LossPart, NoFit,
  OptimPart, SamplerPart, SchedulePart, Uniform, Vicreg, WarmupCosine, ZScore,
};
pub use view::{FixationView, TrialView, Unit, ViewPart, ViewWindow};

/// A slot of a recipe: a table (or, for `program`, a string) that one part fills.
///
/// Declared in name order, so `ALL`, [`PARTS`] and every key list the slots alike; a slot's name is how a recipe
/// writes its table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, serde::Deserialize, Closed)]
#[serde(rename_all = "snake_case")]
pub enum Slot {
  /// How a run is scored.
  Eval,
  /// The transform fitted on the training readings.
  Fit,
  /// The loss.
  Loss,
  /// The model.
  Model,
  /// The optimiser.
  Optim,
  /// What a run does with its updates.
  Program,
  /// How batches are drawn.
  Sampler,
  /// The learning-rate schedule.
  Schedule,
  /// Which checkpoint is the result.
  Select,
  /// The frozen text encoder.
  Text,
  /// Which epochs a run reads.
  View,
}

/// The errors of the `parts` module.
///
/// # Examples
///
/// ```
/// use the_train::parts::{PartsError, Slot};
///
/// let error = PartsError::Unknown { slot: Slot::Loss, kind: "hinge".into(), known: "contrastive".into() };
///
/// assert_eq!(error.to_string(), "loss: no part is called `hinge`; choose one of contrastive");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum PartsError {
  /// No part of the slot has this kind.
  #[error("{slot}: no part is called `{kind}`; choose one of {known}")]
  Unknown {
    /// The slot.
    slot: Slot,
    /// The kind asked for.
    kind: String,
    /// The kinds the slot has, comma separated.
    known: String,
  },

  /// The part's table does not read: a field it does not have, or a value of the wrong type.
  #[error("the {slot} part does not read: {message}")]
  Table {
    /// The slot.
    slot: Slot,
    /// What serde said.
    message: String,
  },
}

/// What a part needs of a dataset: each entry one requirement, met by any one of its capabilities.
///
/// It lists as one `a` or `a|b` string per requirement, the form a catalogue writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Needs(pub &'static [&'static [Capability]]);

impl Needs {
  /// Needs nothing.
  pub const NONE: Self = Self(&[]);

  /// Whether it needs nothing.
  #[must_use]
  pub const fn is_empty(self) -> bool {
    self.0.is_empty()
  }

  /// Each requirement, as the IR checks it.
  pub fn requirements(self) -> impl Iterator<Item = Requirement> {
    self.0.iter().map(|options| Requirement::any_of(options))
  }
}

impl fmt::Display for Needs {
  /// Writes each requirement as `a|b`, the requirements joined by `, `.
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    for (index, options) in self.0.iter().enumerate() {
      if index > 0 {
        f.write_str(", ")?;
      }

      AnyOf(options).fmt(f)?;
    }

    Ok(())
  }
}

impl Serialize for Needs {
  /// Writes a list of `a|b` strings.
  fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_seq(self.0.iter().map(|options| AnyOf(options)))
  }
}

/// What the listing, the docs, the command line and Python know about one part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct PartInfo {
  /// The slot it fills.
  pub slot: Slot,
  /// Its kind, as a recipe names it.
  pub kind: &'static str,
  /// Its version: bumped by hand when what the part computes changes, so every key that reads it moves.
  pub version: u32,
  /// One line on what it does.
  pub summary: &'static str,
  /// Its fields, in the order they are declared.
  pub fields: &'static [FieldInfo],
  /// The IR capabilities it needs.
  pub requires: Needs,
}

/// One field of a part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct FieldInfo {
  /// Its name, as a recipe writes it.
  pub name: &'static str,
  /// Its Rust type.
  pub kind: &'static str,
  /// Its default, as TOML.
  pub default: &'static str,
  /// What it means.
  pub doc: &'static str,
}

/// A part as a key sees it: its slot, kind and version.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct PartRef {
  /// The slot.
  pub slot: Slot,
  /// The kind.
  pub kind: &'static str,
  /// The version.
  pub version: u32,
}

/// A table whose fields are listed: every part's payload.
pub trait Fields {
  /// The table's fields, in declaration order.
  const FIELDS: &'static [FieldInfo];
}

// Indexed by `Slot as usize`: the slots are declared in this order.
/// The rows of every slot, in [`Slot::ALL`] order.
const TABLES: [&[PartInfo]; Slot::ALL.len()] = [
  Eval::PARTS,
  FitPart::PARTS,
  LossPart::PARTS,
  ModelPart::PARTS,
  OptimPart::PARTS,
  Program::PARTS,
  SamplerPart::PARTS,
  SchedulePart::PARTS,
  SelectPart::PARTS,
  TextPart::PARTS,
  ViewPart::PARTS,
];

/// How many parts there are.
const COUNT: usize = {
  let mut count = 0;
  let mut slot = 0;

  while slot < TABLES.len() {
    count += TABLES[slot].len();
    slot += 1;
  }

  count
};

/// Every part of every slot, sorted by slot then kind.
pub const PARTS: &[PartInfo] = &concat();

/// [`TABLES`] laid end to end.
const fn concat() -> [PartInfo; COUNT] {
  let mut out = [Eval::PARTS[0]; COUNT];
  let (mut slot, mut at) = (0, 0);

  while slot < TABLES.len() {
    let mut row = 0;

    while row < TABLES[slot].len() {
      out[at] = TABLES[slot][row];
      at += 1;
      row += 1;
    }

    slot += 1;
  }

  out
}

/// The parts of `slot`, in kind order.
#[must_use]
pub const fn of_slot(slot: Slot) -> &'static [PartInfo] {
  TABLES[slot as usize]
}

/// The index of `kind`'s row in `parts`; evaluated as a constant, so a kind with no row fails the build.
pub(crate) const fn row_of(parts: &[PartInfo], kind: &str) -> usize {
  let mut index = 0;

  while index < parts.len() {
    if same(parts[index].kind.as_bytes(), kind.as_bytes()) {
      return index;
    }

    index += 1;
  }

  panic!("a slot's kind has no row in its listing")
}

/// Whether two byte strings are equal, as a constant.
const fn same(a: &[u8], b: &[u8]) -> bool {
  if a.len() != b.len() {
    return false;
  }

  let mut at = 0;

  while at < a.len() {
    if a[at] != b[at] {
      return false;
    }

    at += 1;
  }

  true
}

/// Reads one slot's table (or, for `program`, its kind string) into its typed part and writes it back: every
/// default filled, in the slot's canonical form.
///
/// # Errors
///
/// [`PartsError::Unknown`] for a kind the slot does not have, and [`PartsError::Table`] for a table that does not
/// read.
pub fn normalize(slot: Slot, value: Value) -> Result<Value, PartsError> {
  check_kind(slot, &value)?;

  match slot {
    Slot::Eval => round_trip::<Eval>(slot, value),
    Slot::Fit => round_trip::<FitPart>(slot, value),
    Slot::Loss => round_trip::<LossPart>(slot, value),
    Slot::Model => round_trip::<ModelPart>(slot, value),
    Slot::Optim => round_trip::<OptimPart>(slot, value),
    Slot::Program => round_trip::<Program>(slot, value),
    Slot::Sampler => round_trip::<SamplerPart>(slot, value),
    Slot::Schedule => round_trip::<SchedulePart>(slot, value),
    Slot::Select => round_trip::<SelectPart>(slot, value),
    Slot::Text => round_trip::<TextPart>(slot, value),
    Slot::View => round_trip::<ViewPart>(slot, value),
  }
}

/// The kind a slot's value names: its `kind` field, or the value itself for `program`.
fn kind_of(value: &Value) -> Option<&str> {
  match value {
    Value::String(kind) => Some(kind),
    Value::Object(table) => table.get("kind").and_then(Value::as_str),
    _ => None,
  }
}

/// Refuses a kind the slot does not have with the slot's list, before serde's own message.
///
/// # Errors
///
/// [`PartsError::Unknown`].
pub(crate) fn check_kind(slot: Slot, value: &Value) -> Result<(), PartsError> {
  let Some(kind) = kind_of(value) else {
    return Ok(());
  };

  let parts = of_slot(slot);

  if parts.iter().any(|part| part.kind == kind) {
    return Ok(());
  }

  Err(PartsError::Unknown {
    slot,
    kind: kind.to_owned(),
    known: parts.iter().map(|part| part.kind).collect::<Vec<_>>().join(", "),
  })
}

/// `value` read as `T` and written back.
///
/// # Errors
///
/// [`PartsError::Table`] with serde's message.
fn round_trip<T: serde::de::DeserializeOwned + Serialize>(slot: Slot, value: Value) -> Result<Value, PartsError> {
  let table = |error: serde_json::Error| PartsError::Table {
    slot,
    message: error.to_string(),
  };

  let typed: T = serde_json::from_value(value).map_err(table)?;

  serde_json::to_value(&typed).map_err(table)
}

/// The union of `needs` with every requirement that another one implies left out, sorted by their text:
/// `text.sentence` implies `text.sentence|text.label`, so the second goes.
#[must_use]
pub fn union(needs: impl IntoIterator<Item = Requirement>) -> Vec<Requirement> {
  let mut all: Vec<(String, Requirement)> = needs.into_iter().map(|need| (need.to_string(), need)).collect();
  all.sort_by(|a, b| a.0.cmp(&b.0));
  all.dedup_by(|a, b| a.0 == b.0);

  // A requirement is implied by another whose every option is one of its own: meeting that one meets it.
  let implied = |(text, mine): &(String, Requirement)| {
    all
      .iter()
      .any(|(other, theirs)| other != text && theirs.options().iter().all(|option| mine.options().contains(option)))
  };

  all
    .iter()
    .filter(|need| !implied(need))
    .map(|(_, need)| need.clone())
    .collect()
}

#[cfg(test)]
mod tests {
  use the_verdict::artifacts::text::TextLevel;

  use super::{PARTS, PartRef, Registry, Slot, TextPart, TrialView, Unit, ViewPart};

  #[test]
  fn every_slot_and_need_keeps_the_text_a_key_and_a_listing_hold() -> Result<(), serde_json::Error> {
    assert_eq!(
      Slot::NAMES,
      [
        "eval", "fit", "loss", "model", "optim", "program", "sampler", "schedule", "select", "text", "view"
      ]
    );

    for slot in Slot::ALL {
      assert_eq!(serde_json::to_value(slot)?, slot.name());
    }

    let part = PartRef {
      slot: Slot::Model,
      kind: "encoder",
      version: 2,
    };
    assert_eq!(
      serde_json::to_string(&part)?,
      r#"{"slot":"model","kind":"encoder","version":2}"#
    );

    let listed: Vec<String> = PARTS
      .iter()
      .filter(|part| !part.requires.is_empty())
      .map(|part| {
        Ok(format!(
          "{}.{} {}",
          part.slot,
          part.kind,
          serde_json::to_string(&part.requires)?
        ))
      })
      .collect::<Result<_, serde_json::Error>>()?;

    assert_eq!(
      listed,
      [
        r#"loss.dsiglip ["text.sentence|text.word|text.label"]"#,
        r#"loss.info_nce ["text.sentence|text.word|text.label"]"#,
        r#"model.brainmodule ["montage.positions"]"#,
        r#"model.encoder ["montage.positions"]"#,
        r#"model.windowed ["montage.positions"]"#,
        r#"program.contrastive ["subjects.multi","stimuli.shared"]"#,
        r#"program.ridge ["subjects.multi","stimuli.shared"]"#,
        r#"select.balanced_top ["text.word"]"#,
        r#"text.registry ["text.sentence|text.word|text.label"]"#,
        r#"view.fixation ["neural.fixation"]"#,
        r#"view.trial ["neural.trial|neural.sentence"]"#,
      ]
    );

    let trial = ViewPart::Trial(TrialView {
      unit: Unit::Trial,
      ..TrialView::default()
    });
    let label = TextPart::Registry(Registry {
      level: TextLevel::Label,
      ..Registry::default()
    });

    assert_eq!(trial.needs().to_string(), "neural.trial");
    assert_eq!(label.needs().to_string(), "text.label");
    assert_eq!(Unit::NAMES, ["sentence", "trial", "word"]);

    Ok(())
  }
}
