//! `HashedText` gives each text of a view one unit vector, the same every time.

use the_store::{Cancel, Store};
use the_train::testing::{HASHED_DIM, HashedText};
use the_verdict::artifacts::text::{TextLevel, TextProvider, read_text_vectors};
use the_view::View;

#[test]
fn hashed_text_gives_each_text_of_a_view_one_unit_vector_the_same_every_time() -> Result<(), the_store::BoxError> {
  let root = the_view::testing::tempdir()?;
  let store = Store::open(root.path())?;
  the_view::testing::cap_readers(&store, "demo")?;
  let view = View::open(&store, "demo")?;

  let handle = HashedText.resolve(&store, &view, "hashed", TextLevel::Sentence, &Cancel::new())?;
  let again = HashedText.resolve(&store, &view, "hashed", TextLevel::Sentence, &Cancel::new())?;
  assert_eq!(
    (handle.targets, handle.vectors),
    (again.targets, again.vectors),
    "one key, one content"
  );
  assert_eq!(handle.dim, HASHED_DIM);

  let artifact = store.get(&handle.targets)?.ok_or("the targets")?;
  let texts = read_text_vectors(&artifact)?;
  assert!(!texts.ids.is_empty(), "the view's sentences have vectors");

  for (row, id) in texts.ids.iter().enumerate() {
    let wanted: Vec<f64> = HashedText::vector(*id).iter().copied().map(f64::from).collect();
    assert_eq!(texts.vectors.row(row), wanted.as_slice(), "the vector of text {id}");

    // Eight f32 components, each rounded once after the division: at most 8 x 2^-24 (about 4.8e-7) off unit length.
    let norm = wanted.iter().map(|value| value * value).sum::<f64>().sqrt();
    assert!((norm - 1.0).abs() < 1e-6, "text {id} has a unit vector: {norm}");
  }

  Ok(())
}
