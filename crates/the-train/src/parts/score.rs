//! The slots that decide what a run learns towards and how it is scored: `program`, `text`, `select` and `eval`.

use serde::{Deserialize, Serialize};
use the_verdict::GallerySpec;
use the_verdict::artifacts::text::TextLevel;

use the_ir::Capability;

use super::{Fields, Needs, PartInfo, PartRef, Slot, part, slot};

/// The `program` slot: what a run does with its updates. A recipe names it as a string, `program = "contrastive"`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Program {
  /// Contrastive training of the thought encoder against frozen text vectors.
  #[default]
  #[serde(rename = "contrastive")]
  Contrastive,
}

impl Program {
  /// One row per part of the slot, in kind order.
  pub const PARTS: &'static [PartInfo] = &[PartInfo {
    slot: Slot::Program,
    kind: "contrastive",
    version: 1,
    summary: "Contrastive training of the thought encoder against frozen text vectors",
    fields: &[],
    requires: Needs(&[&[Capability::SubjectsMulti], &[Capability::StimuliShared]]),
  }];

  /// The part's row in [`PARTS`](super::PARTS).
  #[must_use]
  pub const fn info(self) -> &'static PartInfo {
    match self {
      Self::Contrastive => &Self::PARTS[0],
    }
  }

  /// The part as a key sees it.
  #[must_use]
  pub const fn part(self) -> PartRef {
    let info = self.info();

    PartRef {
      slot: info.slot,
      kind: info.kind,
      version: info.version,
    }
  }
}

part! {
  /// A model of the text registry, by name, and the level of text it embeds.
  pub struct Registry {
    model: String = String::new(), "\"\"", "A model name of `models/registry.toml`; required";
    level: TextLevel = TextLevel::Sentence, "\"sentence\"", "Which text of a unit is embedded: sentence or label";
  }
}

slot! {
  /// The `text` slot: the frozen text encoder whose vectors a run learns towards.
  pub enum TextPart in Text {
    /// A model of the registry.
    Registry(Registry) = "registry", version 1, requires [TextSentence | TextLabel],
      "A model of the text registry, by name";
  }
}

impl Default for TextPart {
  fn default() -> Self {
    Self::Registry(Registry::default())
  }
}

impl TextPart {
  /// The registry model's name.
  #[must_use]
  pub fn model(&self) -> &str {
    match self {
      Self::Registry(registry) => &registry.model,
    }
  }

  /// The level of text embedded.
  #[must_use]
  pub const fn level(&self) -> TextLevel {
    match self {
      Self::Registry(registry) => registry.level,
    }
  }

  /// What this part needs of a dataset: texts at its level.
  #[must_use]
  pub const fn needs(&self) -> Needs {
    match self.level() {
      TextLevel::Sentence => Needs(&[&[Capability::TextSentence]]),
      TextLevel::Label => Needs(&[&[Capability::TextLabel]]),
    }
  }
}

part! {
  /// The checkpoint kept is the one whose validation rank percentile is best, on one gallery.
  pub struct RankPercentile {
    gallery: GallerySpec = GallerySpec::TextLengthBand { tol: 1 }, "{ kind = \"text_length_band\", tol = 1 }",
      "The validation gallery, in Verdict's vocabulary";
    every: u32 = 1, "1", "Epochs between two evaluations";
  }
}

slot! {
  /// The `select` slot: which checkpoint of a run is its result, chosen on the validation subjects only.
  pub enum SelectPart in Select {
    /// Rank percentile.
    RankPercentile(RankPercentile) = "rank_percentile", version 1, requires [],
      "The best validation rank percentile on one gallery";
  }
}

impl Default for SelectPart {
  fn default() -> Self {
    Self::RankPercentile(RankPercentile::default())
  }
}

/// Which floors each gallery is scored beside.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Floors {
  /// Verdict's default floors for each gallery, with the gaze floor when the view has a gaze route.
  Defaults,
}

/// A brain-free quantity measured on every embedding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Probe {
  /// The word count, regressed on the embedding.
  Length,
}

part! {
  /// The held-out evaluation: galleries, floors and probes in Verdict's own vocabulary. Its table has no `kind`.
  pub struct Eval {
    galleries: Vec<GallerySpec> = vec![
      GallerySpec::TextLengthBand { tol: 1 },
      GallerySpec::Text,
      GallerySpec::CrossReaderLengthBand { tol: 1 },
      GallerySpec::CrossReader,
    ],
      "[{ kind = \"text_length_band\", tol = 1 }, { kind = \"text\" }, \
       { kind = \"cross_reader_length_band\", tol = 1 }, { kind = \"cross_reader\" }]",
      "The galleries every held-out score is ranked in";
    floors: Floors = Floors::Defaults, "\"defaults\"", "Which floors each gallery is scored beside";
    probes: Vec<Probe> = vec![Probe::Length], "[\"length\"]", "The brain-free probes run on every embedding";
    resamples: u32 = 2000, "2000", "Bootstrap resamples of a held-out interval";
    monitor_resamples: u32 = 200, "200", "Bootstrap resamples of a validation interval";
  }
}

impl Eval {
  /// One row per part of the slot: the one evaluation.
  pub const PARTS: &'static [PartInfo] = &[PartInfo {
    slot: Slot::Eval,
    kind: "verdict",
    version: 1,
    summary: "Held-out galleries, floors and probes, in Verdict's own vocabulary",
    fields: <Self as Fields>::FIELDS,
    requires: Needs::NONE,
  }];

  /// The part as a key sees it.
  #[must_use]
  pub const fn part(&self) -> PartRef {
    let info = &Self::PARTS[0];

    PartRef {
      slot: info.slot,
      kind: info.kind,
      version: info.version,
    }
  }
}
