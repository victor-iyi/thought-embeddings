//! `lens.compare`: linear CKA between two runs' full embeddings on the units both hold in one role, with its chance
//! level from rows shuffled against each other. A similarity of two spaces, not evidence about either.
//!
//! ```text
//! compare.json   { schema, a, b, a_labels, b_labels, readings, role, value, chance, p_permutation, permutations,
//!                  rows, shared, basis, caption }
//! ```

use std::collections::HashMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use the_store::{Artifact, Cancel, Determinism, Key, Outcome, Recipe, Store, producer};
use the_verdict::{Stream, gemm_abt};

use crate::LensError;
use crate::files::{read_json, write_json};
use crate::space::Space;

/// The comparison's kind.
pub const COMPARE_KIND: &str = "lens.compare";

/// The schema `compare.json` names.
pub const COMPARE_SCHEMA: &str = "the.lens.compare/1";

/// The version of the comparison's producer.
pub const COMPARE_VERSION: u32 = 1;

// Linear CKA costs `n d²` from its Gram products: 20 000 rows of 1 024 values is a few seconds of the pool's work per
// product, and the f64 copies of both sides stay under half a gigabyte.
/// The most shared rows CKA reads; above it, an even stride through them in unit order.
pub const MAX_CKA_ROWS: usize = 20_000;

// Each shuffle costs one more cross product, so the count is small: enough for a chance level and a coarse p.
/// The shuffles of one side's rows that give CKA's chance level.
pub const CKA_PERMUTATIONS: usize = 19;

/// The seed of the shuffles.
const SHUFFLE_SEED: u64 = 0xc4a;

/// What every comparison says of itself.
pub const COMPARE_CAPTION: &str = "a similarity, not evidence: CKA is dominated by high-variance directions";

/// `compare.json`.
const FILE: &str = "compare.json";

/// Linear CKA of two spaces on their shared units, with its chance level.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Comparison {
  /// [`COMPARE_SCHEMA`].
  pub schema: String,
  /// Run a's `train.embeddings`.
  pub a: Key,
  /// Run b's `train.embeddings`.
  pub b: Key,
  /// Run a's `lens.labels`.
  pub a_labels: Key,
  /// Run b's `lens.labels`.
  pub b_labels: Key,
  /// The `verdict.readings` both runs' labels were joined from: the key rows are matched by.
  pub readings: Key,
  /// The role read; `null` for every row.
  pub role: Option<String>,
  /// Linear CKA in `[0, 1]`; `null` when it cannot be read (fewer than two rows, a constant side).
  pub value: Option<f64>,
  /// The mean CKA over [`CKA_PERMUTATIONS`] shuffles of b's rows against a's: what unrelated rows give.
  pub chance: Option<f64>,
  /// The share of shuffles (the observed one counted) at or above the value.
  pub p_permutation: Option<f64>,
  /// The shuffles run.
  pub permutations: usize,
  /// The rows CKA read.
  pub rows: usize,
  /// The shared units before the cap.
  pub shared: usize,
  /// How rows were matched and what was compared.
  pub basis: String,
  /// [`COMPARE_CAPTION`].
  pub caption: String,
}

/// The recipe of the comparison of `a` and `b` on their rows of `role`.
///
/// # Errors
///
/// [`LensError::Store`] when the parameters do not serialise.
///
/// # Examples
///
/// ```
/// use the_lens::compare::{COMPARE_KIND, compare_recipe};
/// use the_store::Key;
///
/// let keys = [1, 2, 3, 4].map(|byte| Key::from_bytes([byte; 32]));
/// let recipe = compare_recipe([keys[0], keys[1]], [keys[2], keys[3]], Some("test"))?;
/// assert_eq!((recipe.kind.as_str(), recipe.inputs.len()), (COMPARE_KIND, 4));
/// # Ok::<(), the_lens::LensError>(())
/// ```
pub fn compare_recipe(a: [Key; 2], b: [Key; 2], role: Option<&str>) -> Result<Recipe, LensError> {
  Ok(
    Recipe::new(COMPARE_KIND, producer!("the-lens/compare", COMPARE_VERSION))
      .params(&serde_json::json!({
        "role": role,
        "max_rows": MAX_CKA_ROWS,
        "permutations": CKA_PERMUTATIONS,
      }))?
      .inputs(a)
      .inputs(b),
  )
}

/// The comparison of `a` and `b` on their rows of `role`: found in the store, or computed and stored.
///
/// Rows are matched by unit, which names the same reading only when both runs' labels were joined from the same
/// `verdict.readings`; runs whose readings differ are refused.
///
/// # Errors
///
/// [`LensError::Unmatched`] when the runs' readings or datasets differ; [`LensError::NotApplicable`] when they share
/// fewer than two units; [`LensError::Cancelled`] when `cancel` fires; the store's errors.
///
/// # Examples
///
/// ```
/// use the_lens::compare::compare;
/// # use the_lens::space::Space;
/// # fn demo(store: &the_store::Store, a: &Space, b: &Space) -> Result<(), the_lens::LensError> {
/// let (found, _) = compare(store, a, b, Some("test"), &the_store::Cancel::new())?;
/// assert!(found.value.is_none_or(|value| (0.0..=1.0 + 1e-9).contains(&value)));
/// # Ok(())
/// # }
/// ```
pub fn compare(
  store: &Store,
  a: &Space,
  b: &Space,
  role: Option<&str>,
  cancel: &Cancel,
) -> Result<(Comparison, Outcome), LensError> {
  matching(a, b)?;

  let recipe = compare_recipe([a.embeddings, a.labels_key], [b.embeddings, b.labels_key], role)?;

  // The work runs inside the store's producer, under the key's lock, so it is never done twice at once.
  let mut made: Option<Comparison> = None;
  let mut failed: Option<LensError> = None;

  let (artifact, outcome) = store
    .get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
      let built = match build(a, b, role, cancel) {
        Ok(built) => built,
        Err(error) => {
          let reason = error.to_string();
          failed = Some(error);

          return Err(reason.into());
        }
      };
      let entries = vec![write_json(dir, FILE, &built)?];
      made = Some(built);

      Ok(entries)
    })
    .map_err(|error| failed.take().unwrap_or_else(|| error.into()))?;

  let found = match made {
    Some(found) => found,
    None => read_comparison(&artifact)?,
  };

  Ok((found, outcome))
}

/// Refuses two spaces whose rows do not index the same readings.
fn matching(a: &Space, b: &Space) -> Result<(), LensError> {
  if a.labels.head.dataset != b.labels.head.dataset {
    return Err(LensError::Unmatched(format!(
      "run a read {:?} and run b read {:?}: units of different datasets name different readings",
      a.labels.head.dataset, b.labels.head.dataset
    )));
  }

  if a.labels.head.readings != b.labels.head.readings {
    return Err(LensError::Unmatched(format!(
      "run a's rows are readings {} and run b's are readings {}: a unit names the same reading only under one key",
      a.labels.head.readings, b.labels.head.readings
    )));
  }

  Ok(())
}

/// Each unit's first row among `rows` of `space`.
fn by_unit(space: &Space, rows: &[usize]) -> HashMap<u32, usize> {
  let mut out = HashMap::with_capacity(rows.len());

  for &row in rows {
    out.entry(space.labels.unit(row)).or_insert(row);
  }

  out
}

/// At most `cap` of `items`, by an even stride, in order.
fn strided<T: Copy>(items: &[T], cap: usize) -> Vec<T> {
  if items.len() <= cap {
    return items.to_vec();
  }

  (0..cap).map(|at| items[at * items.len() / cap]).collect()
}

/// Computes the comparison of `a` and `b` on their rows of `role`, storing nothing.
fn build(a: &Space, b: &Space, role: Option<&str>, cancel: &Cancel) -> Result<Comparison, LensError> {
  let b_rows = by_unit(b, &b.labels.rows_of(role));
  let mut pairs: Vec<(u32, usize, usize)> = a
    .labels
    .rows_of(role)
    .into_iter()
    .filter_map(|row| {
      let unit = a.labels.unit(row);

      b_rows.get(&unit).map(|&other| (unit, row, other))
    })
    .collect();
  pairs.sort_unstable();
  pairs.dedup_by_key(|pair| pair.0);

  if pairs.len() < 2 {
    return Err(LensError::NotApplicable(format!(
      "the two runs share {} units of role {}; two or more are needed",
      pairs.len(),
      role.unwrap_or("any")
    )));
  }

  let shared = pairs.len();
  let pairs = strided(&pairs, MAX_CKA_ROWS);
  let (a_rows, b_rows): (Vec<usize>, Vec<usize>) = pairs.iter().map(|&(_, x, y)| (x, y)).unzip();

  cancel.check()?;

  let (x, y) = rayon::join(|| a.gather(&a_rows), || b.gather(&b_rows));
  let cka = Cka::new(&x, a.dim, &y, b.dim);
  let value = cka.as_ref().and_then(Cka::value);
  let mut permuted = Vec::with_capacity(CKA_PERMUTATIONS);

  // Shuffles run one after another: each holds a shuffled copy of b's columns, and the product inside is parallel.
  if let (Some(cka), Some(_)) = (&cka, value) {
    for shuffle in 0..CKA_PERMUTATIONS {
      cancel.check()?;
      permuted.push(cka.shuffled(shuffle as u64));
    }
  }

  let chance = (!permuted.is_empty()).then(|| permuted.iter().sum::<f64>() / crate::as_f64(permuted.len()));
  let p_permutation = value.map(|value| {
    let above = permuted.iter().filter(|&&other| other >= value).count();

    crate::as_f64(1 + above) / crate::as_f64(1 + permuted.len())
  });

  Ok(Comparison {
    schema: COMPARE_SCHEMA.to_owned(),
    a: a.embeddings,
    b: b.embeddings,
    a_labels: a.labels_key,
    b_labels: b.labels_key,
    readings: a.labels.head.readings,
    role: role.map(str::to_owned),
    value,
    chance,
    p_permutation,
    permutations: permuted.len(),
    rows: pairs.len(),
    shared,
    basis: format!(
      "linear CKA of the full embeddings on the units both runs hold in role {}, matched by unit of readings {}; \
       chance: b's rows shuffled against a's",
      role.unwrap_or("any"),
      a.labels.head.readings
    ),
    caption: COMPARE_CAPTION.to_owned(),
  })
}

/// The comparison a stored `lens.compare` holds.
///
/// # Errors
///
/// [`LensError::Malformed`] for another schema, and the errors of reading the file.
///
/// # Examples
///
/// See [`compare`].
pub fn read_comparison(artifact: &Artifact) -> Result<Comparison, LensError> {
  let found: Comparison = read_json(artifact, FILE)?;

  if found.schema != COMPARE_SCHEMA {
    return Err(LensError::Malformed {
      key: artifact.key(),
      kind: COMPARE_KIND,
      reason: format!("schema {} is not {COMPARE_SCHEMA}", found.schema),
    });
  }

  Ok(found)
}

/// Linear CKA's parts over centred columns: both sides transposed (`dim x n`) and their self-similarities.
struct Cka {
  /// a's centred columns, `dx x n`.
  xt: Vec<f64>,
  /// b's centred columns, `dy x n`.
  yt: Vec<f64>,
  /// Rows.
  n: usize,
  /// `||Xᵀ X||_F ||Yᵀ Y||_F`.
  denominator: f64,
}

impl Cka {
  /// The parts of linear CKA between `x` and `y` (`n` rows of `dx` and `dy` values, row `i` the same reading);
  /// `None` for fewer than two rows.
  fn new(x: &[f64], dx: usize, y: &[f64], dy: usize) -> Option<Self> {
    let n = x.len().checked_div(dx).unwrap_or(0);

    if n < 2 || dy == 0 || y.len() != n * dy {
      return None;
    }

    let (xt, yt) = rayon::join(|| centred_columns(x, dx), || centred_columns(y, dy));
    let (xx, yy) = rayon::join(|| frobenius_squared(&xt, &xt, n), || frobenius_squared(&yt, &yt, n));

    Some(Self {
      xt,
      yt,
      n,
      denominator: (xx * yy).sqrt(),
    })
  }

  /// `||Yᵀ X||² / (||Xᵀ X|| ||Yᵀ Y||)`; `None` for a constant side.
  fn value(&self) -> Option<f64> {
    (self.denominator > 0.0).then(|| frobenius_squared(&self.yt, &self.xt, self.n) / self.denominator)
  }

  /// CKA with b's rows shuffled by shuffle `index` of [`SHUFFLE_SEED`]: the norms are unchanged, only the cross term.
  fn shuffled(&self, index: u64) -> f64 {
    let n = self.n;
    let mut order: Vec<usize> = (0..n).collect();
    let mut stream = Stream::new(SHUFFLE_SEED, index);

    for at in (1..n).rev() {
      order.swap(at, stream.index(at + 1));
    }

    let shuffled: Vec<f64> = self
      .yt
      .par_chunks(n)
      .flat_map_iter(|column| order.iter().map(|&row| column[row]))
      .collect();

    frobenius_squared(&shuffled, &self.xt, n) / self.denominator
  }
}

/// `rows` (`n x dim`, row-major) with each column centred, transposed: `dim x n`.
fn centred_columns(rows: &[f64], dim: usize) -> Vec<f64> {
  let n = rows.len() / dim;
  let mut out = vec![0.0; dim * n];

  out.par_chunks_mut(n.max(1)).enumerate().for_each(|(column, line)| {
    let mean = rows.iter().skip(column).step_by(dim).sum::<f64>() / crate::as_f64(n.max(1));

    for (value, row) in line.iter_mut().zip(rows.chunks_exact(dim)) {
      *value = row[column] - mean;
    }
  });

  out
}

/// The squared Frobenius norm of `a bᵀ` (`a` is `p x n`, `b` is `q x n`), by one product.
fn frobenius_squared(a: &[f64], b: &[f64], n: usize) -> f64 {
  let mut product = vec![0.0; (a.len() / n) * (b.len() / n)];
  gemm_abt(a, b, n, &mut product);

  product.iter().map(|value| value * value).sum()
}

#[cfg(test)]
mod tests {
  use super::Cka;

  /// `rows` flattened, row-major.
  fn flat(rows: &[Vec<f64>]) -> Vec<f64> {
    rows.iter().flatten().copied().collect()
  }

  #[test]
  fn cka_is_one_for_a_rotated_copy_and_its_chance_is_well_below() {
    let x: Vec<Vec<f64>> = (0..60_u8)
      .map(|i| {
        let t = f64::from(i);
        vec![t.sin(), (t * 0.7).cos(), (t * 1.3).sin()]
      })
      .collect();
    let y: Vec<Vec<f64>> = x
      .iter()
      .map(|r| vec![3.0 * r[1], -3.0 * r[0], 3.0 * r[2], 1.0])
      .collect();

    let cka = Cka::new(&flat(&x), 3, &flat(&y), 4).expect("two or more rows");
    let same = cka.value().expect("no constant side");
    let chance: f64 = (0..19).map(|shuffle| cka.shuffled(shuffle)).sum::<f64>() / 19.0;

    assert!((same - 1.0).abs() < 1e-9, "{same}");
    assert!(chance < 0.5, "{chance}");
  }

  #[test]
  fn cka_of_a_constant_side_is_unreadable() {
    let x = [1.0, 2.0, 3.0, 4.0];
    let y = [5.0, 5.0, 5.0, 5.0];

    assert!(Cka::new(&x, 1, &y, 1).and_then(|cka| cka.value()).is_none());
  }
}
