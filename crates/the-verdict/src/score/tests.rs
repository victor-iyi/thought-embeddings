//! Tests of the matrix helpers that need the private storage.

use super::*;

#[test]
fn a_gather_allocates_exactly_the_rows_it_returns() -> Result<(), VerdictError> {
  let all = Embeddings::new((0..60).map(f64::from).collect(), 6)?;
  let rows = [9, 0, 4];

  let gathered = all.gather(rows.iter().copied())?;

  assert_eq!(gathered.len(), 3);
  assert_eq!(gathered.data.capacity(), 18, "no doubling past what was asked for");
  assert_eq!(gathered.row(0), all.row(9));

  Ok(())
}

#[test]
fn normalising_in_place_gives_what_a_copy_gives() -> Result<(), VerdictError> {
  let vectors = Embeddings::new(vec![3.0, 4.0, 0.0, 0.0, -1.0, 1.0], 2)?;

  let copy = vectors.normalised(NORM_EPSILON);
  let pointer = vectors.data.as_ptr();
  let in_place = vectors.normalise(NORM_EPSILON);

  assert_eq!(copy, in_place);
  assert_eq!(in_place.data.as_ptr(), pointer, "the same storage, not a new matrix");
  assert!(
    in_place.row(1).iter().all(|&value| value == 0.0),
    "a zero row stays zero"
  );

  Ok(())
}

#[test]
fn a_batched_digest_is_the_digest_of_one_value_at_a_time() -> Result<(), VerdictError> {
  // More values than one batch (3.5 batches and 21 values), so the last batch is not full.
  let values: Vec<f64> = (0..7 * (DIGEST_BATCH / 2 + 3))
    .map(|at| f64::from(u32::try_from(at).unwrap_or(u32::MAX)).sin())
    .collect();
  let table = Embeddings::new(values, 7)?;

  let mut one_at_a_time = blake3::Hasher::new();
  one_at_a_time.update(&(table.dim() as u64).to_le_bytes());

  for value in table.as_slice() {
    one_at_a_time.update(&value.to_bits().to_le_bytes());
  }

  let mut batched = blake3::Hasher::new();
  table.hash_into(&mut batched);

  assert_eq!(batched.finalize(), one_at_a_time.finalize());
  assert_eq!(table.digest(), one_at_a_time.finalize().to_hex().to_string());

  Ok(())
}
