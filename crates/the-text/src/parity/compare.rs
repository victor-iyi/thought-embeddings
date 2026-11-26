//! The comparisons of the parity gate: one batch against the reference, the negative controls, the verdict.

use burn::tensor::{Device, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use the_compute::{Compute, FloatKind};
use the_hub::ModelEntry;
use the_hub::source::Pooling;
use the_store::Cancel;

use super::{RefBatch, TOLERANCES};
use crate::TextError;
use crate::bert::{BertFamily, Defect};
use crate::encoder::{open_bert, pool, to_f64};
use crate::load::ModelFiles;
use crate::tokenize::{Encoded, TextTokenizer};

/// How one batch of ours differs from the reference's.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BatchDiff {
  /// The batch's number in the reference.
  pub batch: usize,
  /// `[rows, seq]`.
  pub shape: [usize; 2],
  /// Whether some row is padded.
  pub padded: bool,
  /// The longest row, in tokens.
  pub longest: usize,
  /// Whether our ids and mask equal the reference's.
  pub ids_equal: bool,
  /// The largest f64 hidden-state difference.
  pub hidden_f64: f64,
  /// The largest f64 pooled difference.
  pub pooled_f64: f64,
  /// The largest f32 hidden-state difference.
  pub hidden_f32: f64,
  /// The largest f32 pooled difference.
  pub pooled_f32: f64,
}

/// One negative control: a defect built in, and how far it moved the f64 hidden state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Control {
  /// The defect, written by its name (`tanh_gelu`).
  pub defect: Defect,
  /// The largest f64 hidden-state difference with the defect.
  pub hidden_f64: f64,
  /// Whether it missed the reference by at least the control factor times the f64 tolerance.
  pub passed: bool,
}

/// The largest absolute difference of two equally long sequences; infinite when their lengths differ.
#[must_use]
pub fn max_abs(left: &[f64], right: &[f64]) -> f64 {
  if left.len() != right.len() {
    return f64::INFINITY;
  }

  left.iter().zip(right).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

/// Runs `module` on the ids `ids` with `mask` (`shape` `[rows, seq]`, one segment) and returns the last hidden state
/// and the pooled vectors, widened to f64.
///
/// # Errors
///
/// [`TextError::Shape`] when an output cannot be read back.
pub fn run_batch(
  module: &BertFamily,
  ids: &[i64],
  mask: &[i64],
  shape: [usize; 2],
  device: &Device,
  pooling: Pooling,
) -> Result<(Vec<f64>, Vec<f64>), TextError> {
  let tensor = |values: &[i64]| Tensor::<2, Int>::from_data(TensorData::new(values.to_vec(), shape), device);
  let mask = tensor(mask);
  let hidden = module.forward(tensor(ids), mask.clone(), tensor(&vec![0; ids.len()]));
  let pooled = pool(hidden.clone(), mask, pooling);

  Ok((to_f64(hidden)?, to_f64(pooled)?))
}

/// Our padded ids of a reference batch, from its texts with `prefix`.
fn our_batch(
  batch: &RefBatch,
  texts: &[String],
  prefix: &str,
  tokenizer: &TextTokenizer,
) -> Result<crate::tokenize::Batch, TextError> {
  let rows = batch
    .rows
    .iter()
    .map(|&row| tokenizer.encode(&format!("{prefix}{}", texts[row])))
    .collect::<Result<Vec<Encoded>, TextError>>()?;

  Ok(tokenizer.pad(&rows))
}

/// Compares one reference batch with ours: the ids, then the f64 and f32 outputs on the reference's own ids, so a
/// token difference does not hide a numeric one.
///
/// # Errors
///
/// The errors of tokenising the texts and of [`run_batch`].
#[expect(
  clippy::too_many_arguments,
  reason = "each argument is a distinct part of one comparison"
)]
pub fn compare_batch(
  number: usize,
  batch: &RefBatch,
  texts: &[String],
  prefix: &str,
  tokenizer: &TextTokenizer,
  module_f64: &BertFamily,
  module_f32: &BertFamily,
  compute: &Compute,
  pooling: Pooling,
) -> Result<BatchDiff, TextError> {
  let ours = our_batch(batch, texts, prefix, tokenizer)?;
  let device = compute.device();

  let (hidden_f64, pooled_f64) = run_batch(module_f64, &batch.ids, &batch.mask, batch.shape, device, pooling)?;
  let (hidden_f32, pooled_f32) = run_batch(module_f32, &batch.ids, &batch.mask, batch.shape, device, pooling)?;

  Ok(BatchDiff {
    batch: number,
    shape: batch.shape,
    padded: batch.mask.contains(&0),
    longest: (0..ours.shape[0]).map(|row| ours.len(row)).max().unwrap_or(0),
    ids_equal: ours.ids == batch.ids && ours.mask == batch.mask && ours.shape == batch.shape,
    hidden_f64: max_abs(&hidden_f64, &batch.hidden_f64),
    pooled_f64: max_abs(&pooled_f64, &batch.pooled_f64),
    hidden_f32: max_abs(&hidden_f32, &batch.hidden_f32),
    pooled_f32: max_abs(&pooled_f32, &batch.pooled_f32),
  })
}

/// What the batch differences fail, against [`TOLERANCES`] and the reference's `sdpa_f32`.
#[must_use]
pub fn failures(batches: &[BatchDiff], sdpa_f32: f64) -> Vec<String> {
  let bound = TOLERANCES.hidden_f32_over_sdpa * sdpa_f32;
  let mut failed = Vec::new();

  for diff in batches {
    let checks = [
      (diff.ids_equal, "ids differ".to_owned()),
      (
        diff.hidden_f64 <= TOLERANCES.hidden_f64,
        format!("f64 hidden {:.3e}", diff.hidden_f64),
      ),
      (
        diff.pooled_f64 <= TOLERANCES.pooled_f64,
        format!("f64 pooled {:.3e}", diff.pooled_f64),
      ),
      (
        diff.pooled_f32 <= TOLERANCES.pooled_f32,
        format!("f32 pooled {:.3e}", diff.pooled_f32),
      ),
      (
        diff.hidden_f32 <= bound,
        format!("f32 hidden {:.3e} above {bound:.3e}", diff.hidden_f32),
      ),
    ];

    failed.extend(
      checks
        .into_iter()
        .filter(|(held, _)| !held)
        .map(|(_, what)| format!("batch {}: {what}", diff.batch)),
    );
  }

  failed
}

/// The four negative controls, in f64 on `batch` (its own ids, as the batch comparison runs): each defect's module
/// must miss the reference hidden state by at least the control factor times the f64 tolerance. They run one after
/// another, each with its own module.
///
/// # Errors
///
/// The errors of building and running a module, and [`TextError::Cancelled`] when `cancel` fires.
pub fn controls(
  entry: &ModelEntry,
  files: &ModelFiles,
  compute: &Compute,
  batch: &RefBatch,
  pooling: Pooling,
  cancel: &Cancel,
) -> Result<Vec<Control>, TextError> {
  let floor = TOLERANCES.control_factor * TOLERANCES.hidden_f64;

  // Sequential on purpose: each control builds a full f64 module, and four at once would hold four copies of the model.
  Defect::CONTROLS
    .iter()
    .map(|&defect| {
      cancel.check()?;

      let (module, _, _) = open_bert(entry, files, compute, FloatKind::F64, defect)?;
      let (hidden, _) = run_batch(&module, &batch.ids, &batch.mask, batch.shape, compute.device(), pooling)?;
      let difference = max_abs(&hidden, &batch.hidden_f64);

      Ok(Control {
        defect,
        hidden_f64: difference,
        passed: difference >= floor,
      })
    })
    .collect()
}

#[cfg(test)]
mod tests {
  use super::{Control, Defect};

  // A parity record names each control by the text `Defect` once spelled by hand; records already stored must read.
  #[test]
  fn a_control_writes_its_defect_by_the_name_a_record_holds() -> Result<(), serde_json::Error> {
    assert_eq!(
      Defect::NAMES,
      ["none", "tanh_gelu", "swapped_epsilon", "inverted_mask", "no_mask"]
    );

    let control = Control {
      defect: Defect::SwappedEpsilon,
      hidden_f64: 0.5,
      passed: true,
    };
    let json = r#"{"defect":"swapped_epsilon","hidden_f64":0.5,"passed":true}"#;

    assert_eq!(serde_json::to_string(&control)?, json);
    assert_eq!(serde_json::from_str::<Control>(json)?, control);
    assert_eq!(control.defect.to_string(), "swapped_epsilon");

    Ok(())
  }
}
