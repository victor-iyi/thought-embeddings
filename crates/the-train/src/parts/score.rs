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
  /// The linear baseline: each conditioned epoch flattened and mapped to its target by ridge regression.
  #[serde(rename = "ridge")]
  Ridge,
}

impl Program {
  /// One row per part of the slot, in kind order.
  pub const PARTS: &'static [PartInfo] = &[
    PartInfo {
      slot: Slot::Program,
      kind: "contrastive",
      version: 1,
      summary: "Contrastive training of the thought encoder against frozen text vectors",
      fields: &[],
      requires: Needs(&[&[Capability::SubjectsMulti], &[Capability::StimuliShared]]),
    },
    PartInfo {
      slot: Slot::Program,
      kind: "ridge",
      version: 1,
      summary: "The linear baseline: each conditioned epoch flattened and mapped to its target by ridge regression",
      fields: &[],
      requires: Needs(&[&[Capability::SubjectsMulti], &[Capability::StimuliShared]]),
    },
  ];

  /// The part's row in [`PARTS`](super::PARTS).
  #[must_use]
  pub const fn info(self) -> &'static PartInfo {
    match self {
      Self::Contrastive => &Self::PARTS[0],
      Self::Ridge => &Self::PARTS[1],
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

/// The hidden layer word targets are read at by default: the middle of a twelve-layer base model.
pub const WORD_LAYER: u32 = 6;

/// Whether `layer` is [`WORD_LAYER`]: the default is left out of a recipe's keyed form, so every key made before the
/// field existed stands.
#[expect(
  clippy::trivially_copy_pass_by_ref,
  reason = "serde's `skip_serializing_if` passes the field by reference"
)]
const fn is_word_layer(layer: &u32) -> bool {
  *layer == WORD_LAYER
}

part! {
  /// A model of the text registry, by name, the level of text it embeds, and for words the hidden layer read.
  pub struct Registry {
    model: String = String::new(), "\"\"", "A model name of `models/registry.toml`; required";
    level: TextLevel = TextLevel::Sentence, "\"sentence\"",
      "Which text of a unit is embedded: sentence, label, or word (each word alone, at `layer`)";
    #[serde(skip_serializing_if = "is_word_layer")]
    layer: u32 = WORD_LAYER, "6", "The hidden layer a word is read at, under `level = \"word\"`";
  }
}

slot! {
  /// The `text` slot: the frozen text encoder whose vectors a run learns towards.
  pub enum TextPart in Text {
    /// A model of the registry.
    Registry(Registry) = "registry", version 1, requires [TextSentence | TextWord | TextLabel],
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

  /// The hidden layer word targets are read at.
  #[must_use]
  pub const fn layer(&self) -> u32 {
    match self {
      Self::Registry(registry) => registry.layer,
    }
  }

  /// What this part needs of a dataset: texts at its level.
  #[must_use]
  pub const fn needs(&self) -> Needs {
    match self.level() {
      TextLevel::Sentence => Needs(&[&[Capability::TextSentence]]),
      TextLevel::Label => Needs(&[&[Capability::TextLabel]]),
      TextLevel::Word => Needs(&[&[Capability::TextWord]]),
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

part! {
  /// The checkpoint kept is the one whose validation top-K, each word weighted once, is best on one word gallery:
  /// a frequent word cannot carry it.
  pub struct BalancedTop {
    gallery: GallerySpec = GallerySpec::Vocab { top: 250 }, "{ kind = \"vocab\", top = 250 }",
      "The validation gallery, a word gallery in Verdict's vocabulary";
    k: u32 = 10, "10", "The cut-off: a hit when the word is among the first `k`";
    every: u32 = 1, "1", "Epochs between two evaluations";
  }
}

slot! {
  /// The `select` slot: which checkpoint of a run is its result, chosen on the validation readings only.
  pub enum SelectPart in Select {
    /// Balanced top-K.
    BalancedTop(BalancedTop) = "balanced_top", version 1, requires [TextWord],
      "The best validation top-K on one word gallery, each word weighted once";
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

impl SelectPart {
  /// The validation gallery.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::parts::{BalancedTop, SelectPart};
  /// use the_verdict::GallerySpec;
  ///
  /// let select = SelectPart::BalancedTop(BalancedTop::default());
  ///
  /// assert_eq!(select.gallery(), GallerySpec::Vocab { top: 250 });
  /// assert_eq!((select.every(), select.balanced_k()), (1, Some(10)));
  /// assert_eq!(SelectPart::default().balanced_k(), None, "rank percentile weights every query alike");
  /// ```
  #[must_use]
  pub const fn gallery(&self) -> GallerySpec {
    match self {
      Self::BalancedTop(select) => select.gallery,
      Self::RankPercentile(select) => select.gallery,
    }
  }

  /// Epochs between two evaluations.
  #[must_use]
  pub const fn every(&self) -> u32 {
    match self {
      Self::BalancedTop(select) => select.every,
      Self::RankPercentile(select) => select.every,
    }
  }

  /// The cut-off of a balanced top-K selection; `None` when the run selects by rank percentile.
  #[must_use]
  pub const fn balanced_k(&self) -> Option<u32> {
    match self {
      Self::BalancedTop(select) => Some(select.k),
      Self::RankPercentile(_) => None,
    }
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
