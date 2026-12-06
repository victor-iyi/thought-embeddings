//! The text table holds the stored f32 rows as they are: the scoring copy's f64 values narrowed back, bit for bit.

use the_store::{Cancel, Store};
use the_verdict::artifacts::unit_readings;
use the_view::testing;

use super::text_values;
use crate::contrastive::{Scorer, Text, prepare};
use crate::guard::TrainFrame;
use crate::recipe::Recipe;
use crate::testing::{DEMO_RECIPE, HashedText, scratch_spec};

/// The tasks of the readers fixture.
const TASKS: [&str; 2] = ["listen", "read"];

#[test]
fn the_text_table_holds_the_stored_rows_bit_for_bit() -> Result<(), Box<dyn std::error::Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_readers(&store, "demo")?;

  let cancel = Cancel::new();
  let spec = scratch_spec(&store, "demo", &TASKS, Recipe::parse(DEMO_RECIPE)?, 0, 1)?;
  let inputs = prepare(&store, &spec, Text::Provider(&HashedText), &cancel)?;
  let stored = unit_readings(&store, &inputs.view, &inputs.frame, &cancel)?;
  let scorer = Scorer::load(&store, &inputs, stored, &cancel)?;
  let frame = TrainFrame::new(inputs.frame.clone(), &inputs.splits)?;

  let values = text_values(&inputs, &frame, &scorer)?;

  // The reference: the conversion the table made before, the scoring copy narrowed row by row.
  let stimuli = inputs.splits.stimuli();
  let dim = scorer.vectors.vectors.dim();
  let mut narrowed = vec![0.0_f32; stimuli.len().max(1) * dim];
  let mut placed = 0;

  for (row, &id) in stimuli.iter().enumerate() {
    if let Ok(at) = scorer.text_row(id) {
      #[expect(
        clippy::cast_possible_truncation,
        reason = "the stored vectors are f32 widened to f64"
      )]
      for (into, &value) in narrowed[row * dim..(row + 1) * dim]
        .iter_mut()
        .zip(scorer.vectors.vectors.row(at))
      {
        *into = value as f32;
      }

      placed += 1;
    }
  }

  let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<u32>>();

  println!("{placed} of {} rows hold a text vector, {dim} wide", stimuli.len());
  assert!(placed > 0, "the fold reads texts");
  assert_eq!(
    bits(&values),
    bits(&narrowed),
    "the same bits as the narrowed scoring copy"
  );

  // At one thread the table is the same.
  let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build()?;
  let single = pool.install(|| text_values(&inputs, &frame, &scorer))?;

  assert_eq!(bits(&single), bits(&values), "the same at any thread count");

  Ok(())
}
