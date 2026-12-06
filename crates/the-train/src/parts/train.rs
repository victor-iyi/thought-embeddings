//! The slots that decide how a model is fitted: `fit`, `sampler`, `loss`, `optim` and `schedule`.

use serde::{Deserialize, Serialize};
use the_view::Per;

use super::{part, slot};

part! {
  /// No fitted transform: the samples as the view reads them.
  pub struct NoFit {}
}

/// Whether `value` is zero: a clamp left unset stays out of a recipe's keyed form, so every key made before the field
/// existed stands.
#[expect(
  clippy::trivially_copy_pass_by_ref,
  reason = "serde's `skip_serializing_if` passes the field by reference"
)]
fn no_clamp(value: &f64) -> bool {
  *value == 0.0
}

/// Whether `per` pools subjects: the default, kept out of a recipe's keyed form so every older key stands.
#[expect(
  clippy::trivially_copy_pass_by_ref,
  reason = "serde's `skip_serializing_if` passes the field by reference"
)]
fn pooled(per: &Per) -> bool {
  *per == Per::Pool
}

part! {
  /// Per channel, the mean and deviation of the training role's samples, pooled over subjects or per subject, and an
  /// optional clamp.
  pub struct ZScore {
    #[serde(skip_serializing_if = "no_clamp")]
    clamp: f64 = 0.0, "0.0",
      "Every standardised value is held within plus or minus this many deviations; 0 clamps nothing";
    #[serde(skip_serializing_if = "pooled")]
    per: Per = Per::Pool, "\"pool\"",
      "`pool`, or `subject`: each subject's own, from its training rows (pooled unless every subject trains)";
  }
}

part! {
  /// Euclidean alignment per subject, each subject's own epochs included: only under the `enrollment` protocol.
  pub struct Euclidean {
    shrinkage: f64 = 0.0, "0.0",
      "How far each mean covariance is pulled toward its mean eigenvalue, from 0 (not at all) to 1";
  }
}

slot! {
  /// The `fit` slot: the transform fitted on the training role and applied in the run's frame.
  pub enum FitPart in Fit {
    /// Euclidean alignment.
    Euclidean(Euclidean) = "euclidean", version 1, requires [],
      "Euclidean alignment per subject; only under the enrollment protocol";
    /// No transform.
    NoFit(NoFit) = "none", version 1, requires [], "No fitted transform";
    /// A pooled z-score.
    ZScore(ZScore) = "zscore", version 1, requires [],
      "Per channel z-score, fitted on the training role only";
  }
}

impl Default for FitPart {
  fn default() -> Self {
    Self::ZScore(ZScore::default())
  }
}

part! {
  /// Batches of one task and a narrow run of lengths, each anchor's negatives matched to it in length.
  pub struct LengthBands {
    batch: u32 = 128, "128", "Readings per batch";
    readers: u32 = 4, "4", "Readings of one stimulus a batch may hold";
    jitter: f64 = 1.0, "1.0", "How far, in words, the band edges move from epoch to epoch";
  }
}

part! {
  /// Batches of one task drawn without regard to length.
  pub struct Uniform {
    batch: u32 = 128, "128", "Readings per batch";
  }
}

slot! {
  /// The `sampler` slot: which readings share a batch.
  pub enum SamplerPart in Sampler {
    /// Length bands.
    LengthBands(LengthBands) = "length_bands", version 1, requires [],
      "Batches of one task and a narrow run of lengths";
    /// Uniform batches.
    Uniform(Uniform) = "uniform", version 1, requires [], "Batches of one task, drawn without regard to length";
  }
}

impl Default for SamplerPart {
  fn default() -> Self {
    Self::LengthBands(LengthBands::default())
  }
}

impl SamplerPart {
  /// Readings per batch.
  #[must_use]
  pub const fn batch(&self) -> u32 {
    match self {
      Self::LengthBands(sampler) => sampler.batch,
      Self::Uniform(sampler) => sampler.batch,
    }
  }
}

part! {
  /// The weights of the variance and covariance terms added to the contrastive loss.
  pub struct Vicreg {
    variance: f64 = 1.0, "1.0", "The weight of the variance term";
    covariance: f64 = 1.0, "1.0", "The weight of the covariance term";
  }
}

part! {
  /// Symmetric multi-positive InfoNCE, each anchor's negatives within its length band and task.
  pub struct InfoNce {
    temperature: f64 = 0.07, "0.07", "The starting temperature";
    max_scale: f64 = 100.0, "100.0", "The largest logit scale the learned temperature may reach";
    band: u32 = 1, "1", "How far, in words, a negative's length may be from its anchor's";
    same_task: bool = true, "true", "Whether negatives come from the anchor's own task only";
    min_candidates: u32 = 8, "8", "The fewest candidates an anchor needs to count";
    vicreg: Vicreg = Vicreg::default(), "{ variance = 1.0, covariance = 1.0 }",
      "The variance and covariance terms";
  }
}

part! {
  /// D-SigLIP: a sigmoid loss on every pair of a reading and a unique text of its batch, with a learned temperature
  /// and bias; a word repeated in a batch is one column, so it is never a negative of its own readings.
  pub struct DSiglip {
    temperature: f64 = 0.1, "0.1", "The starting temperature: the logit scale starts at its inverse";
    bias: f64 = -10.0, "-10.0", "The starting logit bias";
    max_scale: f64 = 100.0, "100.0", "The largest logit scale the learned temperature may reach";
    band: u32 = 1, "1", "How far, in words, a negative's length may be from its anchor's";
    same_task: bool = true, "true", "Whether negatives come from the anchor's own task only";
    min_candidates: u32 = 8, "8", "The fewest candidates an anchor needs to count";
    vicreg: Vicreg = Vicreg { variance: 0.0, covariance: 0.0 }, "{ variance = 0.0, covariance = 0.0 }",
      "The variance and covariance terms; off by default";
  }
}

slot! {
  /// The `loss` slot: what training minimises.
  pub enum LossPart in Loss {
    /// D-SigLIP.
    DSiglip(DSiglip) = "dsiglip", version 1, requires [TextSentence | TextWord | TextLabel],
      "A sigmoid loss on every reading-text pair, learned temperature and bias, repeated words never negatives";
    /// InfoNCE.
    InfoNce(InfoNce) = "info_nce", version 1, requires [TextSentence | TextWord | TextLabel],
      "Symmetric multi-positive InfoNCE with per-anchor length bands";
  }
}

impl Default for LossPart {
  fn default() -> Self {
    Self::InfoNce(InfoNce::default())
  }
}

/// Which texts of a step an anchor is scored against: what the planner draws the loss masks from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Candidates {
  /// How far, in words, a negative's length may be from its anchor's.
  pub band: u32,
  /// Whether negatives come from the anchor's own task only.
  pub same_task: bool,
  /// The fewest candidates an anchor needs to count.
  pub min_candidates: u32,
}

impl LossPart {
  /// The candidates every anchor of a step is scored against, whatever the loss.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::parts::{DSiglip, LossPart};
  ///
  /// let candidates = LossPart::DSiglip(DSiglip { band: 3, ..DSiglip::default() }).candidates();
  ///
  /// assert_eq!((candidates.band, candidates.same_task, candidates.min_candidates), (3, true, 8));
  /// ```
  #[must_use]
  pub const fn candidates(&self) -> Candidates {
    match self {
      Self::DSiglip(loss) => Candidates {
        band: loss.band,
        same_task: loss.same_task,
        min_candidates: loss.min_candidates,
      },
      Self::InfoNce(loss) => Candidates {
        band: loss.band,
        same_task: loss.same_task,
        min_candidates: loss.min_candidates,
      },
    }
  }
}

/// Which parameters weight decay reaches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decay {
  /// Every parameter, norms and biases included.
  All,
  /// Weight matrices only: no norm gain and no bias.
  Matrices,
}

part! {
  /// `GradCache`: a batch's gradient computed a chunk of readings at a time.
  pub struct GradCache {
    chunk: u32 = 0, "0", "Readings per chunk; 0 is off";
  }
}

part! {
  /// `AdamW` with global-norm clipping and gradient accumulation.
  pub struct Adamw {
    lr: f64 = 3e-4, "0.0003", "The peak learning rate";
    weight_decay: f64 = 0.01, "0.01", "The decoupled weight decay";
    decay: Decay = Decay::All, "\"all\"", "Which parameters decay: all, or matrices";
    betas: [f64; 2] = [0.9, 0.999], "[0.9, 0.999]", "The two moment decays";
    eps: f64 = 1e-8, "1e-8", "The denominator's floor";
    clip_norm: f64 = 1.0, "1.0", "The global gradient norm a step is clipped to; 0 is off";
    accumulate: u32 = 1, "1", "Batches whose gradients make one update";
    grad_cache: GradCache = GradCache::default(), "{ chunk = 0 }", "`GradCache`";
  }
}

slot! {
  /// The `optim` slot: how a gradient becomes an update.
  pub enum OptimPart in Optim {
    /// `AdamW`.
    Adamw(Adamw) = "adamw", version 1, requires [], "AdamW with global-norm clipping and accumulation";
  }
}

impl Default for OptimPart {
  fn default() -> Self {
    Self::Adamw(Adamw::default())
  }
}

part! {
  /// A linear warm-up, then a cosine down to a floor.
  pub struct WarmupCosine {
    warmup: f64 = 0.1, "0.1", "The share of all updates spent warming up";
    floor: f64 = 0.01, "0.01", "The last learning rate, as a share of the peak";
  }
}

part! {
  /// The peak learning rate throughout.
  pub struct Constant {}
}

slot! {
  /// The `schedule` slot: the learning rate at each update.
  pub enum SchedulePart in Schedule {
    /// Constant.
    Constant(Constant) = "constant", version 1, requires [], "The peak learning rate throughout";
    /// Warm-up and cosine.
    WarmupCosine(WarmupCosine) = "warmup_cosine", version 1, requires [],
      "A linear warm-up, then a cosine down to a floor";
  }
}

impl Default for SchedulePart {
  fn default() -> Self {
    Self::WarmupCosine(WarmupCosine::default())
  }
}
