//! Recipes: the typed value of a recipe file, one part per slot, with its canonical keyed form, its changes by dotted
//! path and its differences.
//!
//! The key is taken on the typed value, not the text: a recipe is parsed, its defaults filled, `[exec]` dropped, and
//! the rest serialised to the store's canonical JSON. So another table order, a default spelled out, or `1e-3`
//! written `0.001` give one key, and a typo is a parse error.
//!
//! # Examples
//!
//! ```
//! use the_train::recipe::Recipe;
//!
//! let base = Recipe::parse("program = \"contrastive\"\n[text]\nmodel = \"tiny-bert\"\n")?;
//! let spelled = Recipe::parse(
//!   "[loss]\nkind = \"info_nce\"\nband = 1\n[text]\nkind = \"registry\"\nmodel = \"tiny-bert\"\n",
//! )?;
//! assert_eq!(base.keyed(), spelled.keyed(), "a default spelled out is the default");
//!
//! let wider = base.with("loss.band", serde_json::json!(2))?;
//! let differences = base.diff(&wider);
//! assert_eq!(differences.len(), 1);
//! assert_eq!(differences[0].path, "/loss/band");
//!
//! assert!(Recipe::parse("[model]\nhiden = 64\n").is_err(), "a typo is refused");
//! # Ok::<(), the_train::recipe::RecipeError>(())
//! ```

mod control;
mod exec;
mod lower;
mod path;
mod slots;
mod text;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value};
use the_compute::Precision;
use the_ir::Requirement;
use the_runs::diff::Difference;
use the_verdict::artifacts::text::TextLevel;

pub use control::{Control, SHUFFLE_STREAM, shuffle, shuffle_rows};
pub use exec::{Budget, Checkpoint, DeviceName, EvalDevice, Exec, FeedMode, Keep, Ladder, MaskSource, WindowSteps};
pub use slots::{
  MAX_AUTO_SLOTS, RUN_PEAK_HEADROOM_PERCENT, SLOT_MEMORY_PERCENT, SLOT_RESERVE_BYTES, SlotReport, Slots,
};
pub use text::toml_text;

use crate::parts::{
  self, Decay, Eval, FitPart, LossPart, ModelPart, Needs, OptimPart, PartRef, PartsError, Program, SamplerPart,
  SchedulePart, SelectPart, Slot, TextPart, ViewPart, ViewWindow,
};

/// The recipe schema this build reads.
pub const RECIPE_SCHEMA: u32 = 1;

/// The errors of the `recipe` module.
///
/// # Examples
///
/// ```
/// use the_train::Recipe;
///
/// let error = Recipe::parse("colour = 3").unwrap_err();
///
/// assert!(error.to_string().starts_with("`colour` is not a recipe field; choose one of "), "{error}");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum RecipeError {
  /// The text is not TOML.
  #[error("the recipe is not valid TOML: {0}")]
  Toml(String),

  /// A recipe value cannot be written as TOML.
  #[error("the recipe cannot be written as TOML: {0}")]
  Unwritable(String),

  /// The recipe names a field no recipe has.
  #[error("`{field}` is not a recipe field; choose one of {known}")]
  Unknown {
    /// The field.
    field: String,
    /// The fields a recipe has, comma separated.
    known: String,
  },

  /// A plain field does not read.
  #[error("recipe field `{field}` does not read: {message}")]
  Field {
    /// The field.
    field: String,
    /// What serde said.
    message: String,
  },

  /// A slot does not read: a reserved or unknown kind, an unknown field, a value of the wrong type.
  #[error(transparent)]
  Part(#[from] PartsError),

  /// A field holds a value no run can be made from.
  #[error("`{field}` {reason}")]
  Invalid {
    /// The field, as a recipe names it.
    field: String,
    /// What is wrong with it.
    reason: String,
  },

  /// A dotted path names no field.
  #[error("cannot set `{path}` in the recipe: {reason}")]
  Path {
    /// The path.
    path: String,
    /// What exists there instead.
    reason: String,
  },
}

/// A recipe: one typed part per slot, the keyed plain fields, and `[exec]`.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Recipe {
  /// The recipe schema: [`RECIPE_SCHEMA`].
  pub schema: u32,
  /// What a run does with its updates.
  pub program: Program,
  /// The precision a model runs at; keyed, since it changes the numbers.
  pub precision: Precision,
  /// A keyed label that gives the same recipe a second key, for a deliberate repeat.
  pub replicate: String,
  /// The real pairing, or a control of it; left out of the keyed form when it is the real pairing.
  #[serde(skip_serializing_if = "Control::is_none")]
  pub control: Control,
  /// The epochs a run reads.
  pub view: ViewPart,
  /// The transform fitted on the training role.
  pub fit: FitPart,
  /// The model.
  pub model: ModelPart,
  /// The frozen text encoder.
  pub text: TextPart,
  /// Which readings share a batch.
  pub sampler: SamplerPart,
  /// The loss.
  pub loss: LossPart,
  /// The optimiser.
  pub optim: OptimPart,
  /// The learning rate schedule.
  pub schedule: SchedulePart,
  /// How long a run trains.
  pub budget: Budget,
  /// Which checkpoint is the run's result.
  pub select: SelectPart,
  /// The held-out evaluation.
  pub eval: Eval,
  /// How to run it: never keyed.
  pub exec: Exec,
}

/// Every top-level field of a recipe, in the order a recipe file writes them.
const FIELDS: [&str; 17] = [
  "schema",
  "program",
  "precision",
  "replicate",
  "control",
  "view",
  "fit",
  "model",
  "text",
  "sampler",
  "loss",
  "optim",
  "schedule",
  "budget",
  "select",
  "eval",
  "exec",
];

impl Recipe {
  /// Reads a recipe file's text.
  ///
  /// # Errors
  ///
  /// [`RecipeError::Toml`] if the text is not TOML, and every error of [`Recipe::from_value`].
  pub fn parse(text: &str) -> Result<Self, RecipeError> {
    let value: Value = toml::from_str(text).map_err(|error| RecipeError::Toml(error.to_string()))?;

    Self::from_value(value)
  }

  /// Reads a recipe given as a JSON value (a Python dict, a run's card): the same rules as a file.
  ///
  /// # Errors
  ///
  /// [`RecipeError::Unknown`] for a field no recipe has, [`RecipeError::Field`] or [`RecipeError::Part`] for one that
  /// does not read, and [`RecipeError::Invalid`] for a value no run can be made from.
  pub fn from_value(value: Value) -> Result<Self, RecipeError> {
    let Value::Object(mut table) = value else {
      return Err(RecipeError::Field {
        field: "recipe".to_owned(),
        message: "a recipe is a table".to_owned(),
      });
    };

    let recipe = Self {
      schema: field("schema", table.remove("schema"), RECIPE_SCHEMA)?,
      program: slot(&mut table, Slot::Program)?,
      precision: field("precision", table.remove("precision"), Precision::F32)?,
      replicate: field("replicate", table.remove("replicate"), String::new())?,
      control: field("control", table.remove("control"), Control::None)?,
      view: slot(&mut table, Slot::View)?,
      fit: slot(&mut table, Slot::Fit)?,
      model: slot(&mut table, Slot::Model)?,
      text: slot(&mut table, Slot::Text)?,
      sampler: slot(&mut table, Slot::Sampler)?,
      loss: slot(&mut table, Slot::Loss)?,
      optim: slot(&mut table, Slot::Optim)?,
      schedule: slot(&mut table, Slot::Schedule)?,
      budget: field("budget", table.remove("budget"), Budget::default())?,
      select: slot(&mut table, Slot::Select)?,
      eval: slot(&mut table, Slot::Eval)?,
      exec: field("exec", table.remove("exec"), Exec::default())?,
    };

    if let Some(name) = table.keys().next() {
      return Err(RecipeError::Unknown {
        field: name.clone(),
        known: FIELDS.join(", "),
      });
    }

    recipe.validate()?;

    Ok(recipe)
  }

  /// The same recipe with the value at a dotted path replaced (`"loss.band"` = 2, `"model.kind"` = `"windowed"`).
  ///
  /// Setting a `kind` swaps the part: its table takes the new part's defaults. Arms and `extends` vary a recipe this
  /// way and no other.
  ///
  /// # Errors
  ///
  /// [`RecipeError::Path`] for a path that names no field, and every error of [`Recipe::from_value`] for the result.
  pub fn with(&self, path: &str, value: Value) -> Result<Self, RecipeError> {
    let mut full = self.keyed_with_exec();

    // The real pairing is left out of the keyed form, but it is still a field a path can set.
    if let Value::Object(table) = &mut full {
      table
        .entry("control")
        .or_insert_with(|| Value::String("none".to_owned()));
    }

    // A field added at the path is one the recipe left at its default, or none at all: reading says which.
    match path::set(&mut full, path, value)? {
      None => Self::from_value(full),
      Some(unknown) => Self::from_value(full).map_err(|_| unknown),
    }
  }

  /// The canonical value a key reads: every slot and keyed field, defaults filled, without `[exec]`.
  #[must_use]
  pub fn keyed(&self) -> Value {
    let mut full = self.keyed_with_exec();

    if let Value::Object(table) = &mut full {
      table.remove("exec");
    }

    full
  }

  /// The whole recipe as a value, `[exec]` included: what a run's card records and what [`Recipe::diff`] compares.
  #[must_use]
  pub fn keyed_with_exec(&self) -> Value {
    // Every field is a plain table of numbers, strings and enums, so serialising cannot fail.
    serde_json::to_value(self).unwrap_or(Value::Object(Map::new()))
  }

  /// Every part of the recipe, in slot order.
  #[must_use]
  pub fn parts(&self) -> Vec<PartRef> {
    vec![
      self.eval.part(),
      self.fit.part(),
      self.loss.part(),
      self.model.part(),
      self.optim.part(),
      self.program.part(),
      self.sampler.part(),
      self.schedule.part(),
      self.select.part(),
      self.text.part(),
      self.view.part(),
    ]
  }

  /// What the recipe needs of a dataset: the union of its parts' needs, each one capability or a choice of several,
  /// sorted by their text, with every requirement another one implies left out.
  #[must_use]
  pub fn requires(&self) -> Vec<Requirement> {
    let needs = [
      self.program.info().requires,
      self.view.needs(),
      self.fit.info().requires,
      self.model.info().requires,
      self.text.needs(),
      self.sampler.info().requires,
      self.loss.info().requires,
      self.optim.info().requires,
      self.schedule.info().requires,
      self.select.info().requires,
      Eval::PARTS[0].requires,
    ];

    parts::union(needs.into_iter().flat_map(Needs::requirements))
  }

  /// The paths at which two recipes differ, `[exec]` included, in path order.
  #[must_use]
  pub fn diff(&self, other: &Self) -> Vec<Difference> {
    the_runs::diff::paths(&self.keyed_with_exec(), &other.keyed_with_exec())
  }

  /// Checks what no single table can: the schema, the model's sizes, and the rules between slots.
  ///
  /// # Errors
  ///
  /// [`RecipeError::Invalid`] naming the first field no run can be made from.
  fn validate(&self) -> Result<(), RecipeError> {
    check(
      self.schema == RECIPE_SCHEMA,
      "schema",
      &format!("is {}; this build reads {RECIPE_SCHEMA}", self.schema),
    )?;
    check(
      !self.text.model().is_empty(),
      "text.model",
      "must name a model of the registry",
    )?;

    // A channel count left to the frame is checked as one channel: every other size still has to build.
    let mut model = self.model.clone();

    match &mut model {
      ModelPart::BrainModule(config) if config.channels == 0 => config.channels = 1,
      ModelPart::Windowed(config) if config.channels == 0 => config.channels = 1,
      _ => {}
    }

    model.config().validate().map_err(|error| RecipeError::Invalid {
      field: "model".to_owned(),
      reason: error.to_string(),
    })?;

    let OptimPart::Adamw(optim) = &self.optim;

    // Every trainable parameter of the windowed model decays, norm gains and biases included, as in every model
    // today (`matrices` is reserved and refused when a run starts); this check keeps the kind at `all` even if
    // `matrices` is ever allowed.
    check(
      !matches!(self.model, ModelPart::Windowed(_) | ModelPart::BrainModule(_)) || optim.decay == Decay::All,
      "optim.decay",
      "must be \"all\" under model.kind = \"windowed\" or \"brainmodule\": the windowed model decays every parameter",
    )?;
    check(
      self.control != Control::Noise || matches!(self.model, ModelPart::Windowed(_) | ModelPart::BrainModule(_)),
      "control",
      "\"noise\" needs model.kind = \"windowed\" or \"brainmodule\": only the windowed layout replaces its windows",
    )?;
    check(optim.accumulate >= 1, "optim.accumulate", "must be at least 1")?;
    check(self.sampler.batch() >= 1, "sampler.batch", "must be at least 1")?;
    check(self.budget.epochs >= 1, "budget.epochs", "must be at least 1")?;
    check(
      self.view.rate_hz() >= 0.0,
      "view.rate_hz",
      "must be 0 (each recording's own rate) or a positive rate",
    )?;

    let words = self.view.unit().is_word();

    match &self.view {
      ViewPart::Fixation(view) => check(
        view.unit != parts::Unit::Trial,
        "view.unit",
        "must be \"sentence\" or \"word\" in a fixation view: a fixation is a word of a sentence",
      )?,
      ViewPart::Trial(view) => check(
        !view.unit.is_word(),
        "view.unit",
        "must be \"trial\" or \"sentence\" in a trial view: a word reading is a fixated word",
      )?,
    }

    // A word reading is decoded from its own slot of the windowed layout and learns toward its own word's vector.
    check(
      !words || matches!(self.model, ModelPart::Windowed(_) | ModelPart::BrainModule(_)),
      "view.unit",
      "\"word\" needs model.kind = \"windowed\" or \"brainmodule\": only the windowed layout decodes each word",
    )?;
    check(
      words == (self.text.level() == TextLevel::Word),
      "text.level",
      "must be \"word\" exactly when view.unit is \"word\": a word reading learns toward its word's vector",
    )?;

    if let ViewWindow::OnsetMs([start, end]) = self.view.window() {
      check(start < end, "view.window", "must end after it starts")?;
      lower::nanoseconds(start)?;
      lower::nanoseconds(end)?;
    }

    Ok(())
  }
}

impl<'de> Deserialize<'de> for Recipe {
  fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
    let value = Value::deserialize(deserializer)?;

    Self::from_value(value).map_err(serde::de::Error::custom)
  }
}

/// A slot's part, its default when the recipe leaves the slot out.
///
/// # Errors
///
/// [`RecipeError::Part`].
fn slot<T: DeserializeOwned + Serialize + Default>(
  table: &mut Map<String, Value>,
  slot: Slot,
) -> Result<T, RecipeError> {
  let Some(mut value) = table.remove(slot.name()) else {
    return Ok(T::default());
  };

  // A table that names no kind is the slot's default part, as a recipe that leaves the slot out is.
  if let Value::Object(table) = &mut value
    && !table.contains_key("kind")
    && let Ok(Value::Object(default)) = serde_json::to_value(T::default())
    && let Some(kind) = default.get("kind")
  {
    table.insert("kind".to_owned(), kind.clone());
  }

  parts::check_kind(slot, &value)?;

  serde_json::from_value(value).map_err(|error| {
    PartsError::Table {
      slot,
      message: error.to_string(),
    }
    .into()
  })
}

/// A plain field, `default` when the recipe leaves it out.
///
/// # Errors
///
/// [`RecipeError::Field`].
fn field<T: DeserializeOwned>(name: &str, value: Option<Value>, default: T) -> Result<T, RecipeError> {
  let Some(value) = value else {
    return Ok(default);
  };

  serde_json::from_value(value).map_err(|error| RecipeError::Field {
    field: name.to_owned(),
    message: error.to_string(),
  })
}

/// `Ok` when `holds`, else [`RecipeError::Invalid`] for `field`.
fn check(holds: bool, field: &str, reason: &str) -> Result<(), RecipeError> {
  if holds {
    return Ok(());
  }

  Err(RecipeError::Invalid {
    field: field.to_owned(),
    reason: reason.to_owned(),
  })
}
