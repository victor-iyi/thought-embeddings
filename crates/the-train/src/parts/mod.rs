//! The parts a recipe slots together: one closed enum per slot, each variant a part with typed fields, defaults, a
//! version and the IR capabilities it needs, and [`PARTS`], the one listing the parser, the command line, Python and
//! the docs read.
//!
//! | Slot | Parts | Reserved (refused, naming the phase) |
//! | --- | --- | --- |
//! | `eval` | `verdict` | |
//! | `fit` | `euclidean` (only under the `enrollment` protocol), `none`, `zscore` | |
//! | `loss` | `info_nce` | `consensus`, `masked_latent` |
//! | `model` | `encoder`, `windowed` | `deep_convnet`, `eegnet` |
//! | `optim` | `adamw` | |
//! | `program` | `contrastive` | `bridge`, `policy` |
//! | `sampler` | `length_bands`, `uniform` | `hard_negatives` |
//! | `schedule` | `constant`, `warmup_cosine` | |
//! | `select` | `rank_percentile` | |
//! | `text` | `registry` | |
//! | `view` | `fixation`, `trial` | `onset` |

mod macros;
mod model;
mod score;
mod train;
mod view;

use serde::Serialize;
use serde_json::Value;
use the_ir::Requirement;

pub(crate) use macros::{part, slot};
pub use model::ModelPart;
pub use score::{Eval, Floors, Probe, Program, RankPercentile, Registry, SelectPart, TextPart};
pub use train::{
  Adamw, Constant, Decay, Euclidean, FitPart, GradCache, InfoNce, LengthBands, LossPart, NoFit, OptimPart, SamplerPart,
  SchedulePart, Uniform, Vicreg, WarmupCosine, ZScore,
};
pub use view::{FixationView, TrialView, Unit, ViewPart, ViewWindow};

/// The errors of the `parts` module.
#[derive(Debug, thiserror::Error)]
pub enum PartsError {
  /// No part of the slot has this kind.
  #[error("{slot}: no part is called `{kind}` (the parts are {known})")]
  Unknown {
    /// The slot.
    slot: String,
    /// The kind asked for.
    kind: String,
    /// The kinds the slot has, comma separated.
    known: String,
  },

  /// The kind is reserved for a later phase.
  #[error("{slot}.kind = \"{kind}\" is not built: {phase}")]
  Reserved {
    /// The slot.
    slot: &'static str,
    /// The kind.
    kind: &'static str,
    /// When it is built.
    phase: &'static str,
  },

  /// The part's table does not read: a field it does not have, or a value of the wrong type.
  #[error("{slot}: {message}")]
  Table {
    /// The slot.
    slot: String,
    /// What serde said.
    message: String,
  },
}

/// What the listing, the docs, the command line and Python know about one part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct PartInfo {
  /// The slot it fills.
  pub slot: &'static str,
  /// Its kind, as a recipe names it.
  pub kind: &'static str,
  /// Its version: bumped by hand when what the part computes changes, so every key that reads it moves.
  pub version: u32,
  /// One line on what it does.
  pub summary: &'static str,
  /// Its fields, in the order they are declared.
  pub fields: &'static [FieldInfo],
  /// The IR capabilities it needs, each `a` or `a|b` (either).
  pub requires: &'static [&'static str],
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
  pub slot: &'static str,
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

/// A kind a slot reserves for a later phase: parsing it is an error that names the phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct Reserved {
  /// The slot.
  pub slot: &'static str,
  /// The kind.
  pub kind: &'static str,
  /// When it is built.
  pub phase: &'static str,
}

/// Every reserved kind, sorted by slot then kind.
pub const RESERVED: &[Reserved] = &[
  reserved("loss", "consensus", "phase 5"),
  reserved("loss", "masked_latent", "phase 5 (stage-0 pretraining)"),
  reserved("model", "deep_convnet", "phase 5 (baselines)"),
  reserved("model", "eegnet", "phase 5 (baselines)"),
  reserved("program", "bridge", "phase 6 (decoder fine-tuning)"),
  reserved("program", "policy", "a later phase (reinforcement learning)"),
  reserved("sampler", "hard_negatives", "phase 5"),
  reserved(
    "view",
    "onset",
    "phase 5 (the onset view, with overlap-aware deconvolution)",
  ),
];

/// A [`Reserved`] row.
const fn reserved(slot: &'static str, kind: &'static str, phase: &'static str) -> Reserved {
  Reserved { slot, kind, phase }
}

/// Every slot with parts, in the order [`PARTS`] lists them.
pub const SLOTS: [&str; 11] = [
  "eval", "fit", "loss", "model", "optim", "program", "sampler", "schedule", "select", "text", "view",
];

/// The rows of every slot, in [`SLOTS`] order.
const TABLES: [&[PartInfo]; 11] = [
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

/// The parts of `slot`, in kind order; empty for a name that is not a slot.
#[must_use]
pub fn of_slot(slot: &str) -> &'static [PartInfo] {
  SLOTS
    .iter()
    .position(|name| *name == slot)
    .map_or(&[], |index| TABLES[index])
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

/// The reserved kind `kind` of `slot`, if it is one.
#[must_use]
pub fn reserved_kind(slot: &str, kind: &str) -> Option<&'static Reserved> {
  RESERVED.iter().find(|row| row.slot == slot && row.kind == kind)
}

/// Reads one slot's table (or, for `program`, its kind string) into its typed part and writes it back: every
/// default filled, in the slot's canonical form.
///
/// # Errors
///
/// [`PartsError::Reserved`] for a reserved kind, [`PartsError::Unknown`] for a kind the slot does not have or a name
/// that is not a slot, and [`PartsError::Table`] for a table that does not read.
pub fn normalize(slot: &str, value: Value) -> Result<Value, PartsError> {
  check_kind(slot, &value)?;

  match slot {
    "eval" => round_trip::<Eval>(slot, value),
    "fit" => round_trip::<FitPart>(slot, value),
    "loss" => round_trip::<LossPart>(slot, value),
    "model" => round_trip::<ModelPart>(slot, value),
    "optim" => round_trip::<OptimPart>(slot, value),
    "program" => round_trip::<Program>(slot, value),
    "sampler" => round_trip::<SamplerPart>(slot, value),
    "schedule" => round_trip::<SchedulePart>(slot, value),
    "select" => round_trip::<SelectPart>(slot, value),
    "text" => round_trip::<TextPart>(slot, value),
    "view" => round_trip::<ViewPart>(slot, value),
    _ => Err(PartsError::Unknown {
      slot: slot.to_owned(),
      kind: kind_of(&value).unwrap_or_default().to_owned(),
      known: SLOTS.join(", "),
    }),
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

/// Refuses a reserved kind with its phase, and an unknown kind with the slot's list, before serde's own message.
///
/// # Errors
///
/// [`PartsError::Reserved`] or [`PartsError::Unknown`].
pub(crate) fn check_kind(slot: &str, value: &Value) -> Result<(), PartsError> {
  let Some(kind) = kind_of(value) else {
    return Ok(());
  };

  if let Some(row) = reserved_kind(slot, kind) {
    return Err(PartsError::Reserved {
      slot: row.slot,
      kind: row.kind,
      phase: row.phase,
    });
  }

  let parts = of_slot(slot);

  if parts.is_empty() || parts.iter().any(|part| part.kind == kind) {
    return Ok(());
  }

  Err(PartsError::Unknown {
    slot: slot.to_owned(),
    kind: kind.to_owned(),
    known: parts.iter().map(|part| part.kind).collect::<Vec<_>>().join(", "),
  })
}

/// `value` read as `T` and written back.
///
/// # Errors
///
/// [`PartsError::Table`] with serde's message.
fn round_trip<T: serde::de::DeserializeOwned + Serialize>(slot: &str, value: Value) -> Result<Value, PartsError> {
  let table = |error: serde_json::Error| PartsError::Table {
    slot: slot.to_owned(),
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

// A table's needs are this crate's own constants, and the tests below read every one a part of any variant can name,
// so none fails in a build that passed them. Should one slip through, it is left out with a warning (and stops a debug
// build) rather than fail every recipe that uses the part.
/// The requirements `texts` name, as the IR reads them.
pub(crate) fn needs(texts: &[&str]) -> impl Iterator<Item = Requirement> {
  texts.iter().filter_map(|text| match Requirement::parse(text) {
    Ok(requirement) => Some(requirement),
    Err(error) => {
      tracing::warn!(need = text, %error, "a part's need does not read as a requirement and is left out");
      debug_assert!(false, "a part's need `{text}` does not read as a requirement: {error}");

      None
    }
  })
}

#[cfg(test)]
mod tests {
  use std::iter::successors;

  use the_ir::Requirement;
  use the_verdict::artifacts::text::TextLevel;

  use super::{FixationView, PARTS, Registry, TextPart, TrialView, Unit, ViewPart, needs};

  /// A trial view of `unit`.
  fn trial(unit: Unit) -> ViewPart {
    ViewPart::Trial(TrialView {
      unit,
      ..TrialView::default()
    })
  }

  /// A registry text part of `level`.
  fn registry(level: TextLevel) -> TextPart {
    TextPart::Registry(Registry {
      level,
      ..Registry::default()
    })
  }

  // The walks below have no wildcard arm: a new variant of `ViewPart`, `Unit`, `TextPart` or `TextLevel` does not
  // compile until it takes its place in the walk, so every need a part can name is read here.
  /// Every view part the type allows that names its needs by its fields: one per variant and unit.
  fn every_view() -> Vec<ViewPart> {
    successors(Some(ViewPart::Fixation(FixationView::default())), |view| match view {
      ViewPart::Fixation(_) => Some(trial(Unit::Sentence)),
      ViewPart::Trial(view) => match view.unit {
        Unit::Sentence => Some(trial(Unit::Trial)),
        Unit::Trial => None,
      },
    })
    .collect()
  }

  /// Every text part the type allows: one per variant and level.
  fn every_text() -> Vec<TextPart> {
    successors(Some(registry(TextLevel::Sentence)), |text| match text {
      TextPart::Registry(part) => match part.level {
        TextLevel::Sentence => Some(registry(TextLevel::Label)),
        TextLevel::Label => None,
      },
    })
    .collect()
  }

  #[test]
  fn every_need_a_part_of_any_variant_names_reads_as_a_requirement_of_the_ir() {
    let views = every_view();
    let texts = every_text();

    assert_eq!((views.len(), texts.len()), (3, 2), "the walks reach every variant");

    let named: Vec<&str> = PARTS
      .iter()
      .flat_map(|part| part.requires.iter().copied())
      .chain(views.iter().flat_map(ViewPart::needs))
      .chain(texts.iter().flat_map(TextPart::needs))
      .collect();

    for text in &named {
      assert!(
        Requirement::parse(text).is_ok(),
        "`{text}` does not read as a requirement"
      );
    }

    assert_eq!(needs(&named).count(), named.len(), "no need is left out");
  }
}
