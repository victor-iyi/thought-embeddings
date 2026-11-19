//! Text vectors and piece counts written by the layout module read back equal, and bad tables are refused.

mod common;

use common::fold::TestResult;
use the_store::{Determinism, Recipe, Store, producer};
use the_verdict::artifacts::text::{
  PIECES, TEXT_IDS, TEXT_VECTORS, read_pieces, read_text_vectors, write_pieces, write_text_vectors,
};
use the_verdict::{Embeddings, SignatureKind};
use the_view::testing;

#[test]
fn text_vectors_and_pieces_written_by_the_layout_module_read_back_equal() -> TestResult {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  let ids = [5_u64, 9, 70, 1_000];
  let vectors: Vec<f32> = (0..12_u16).map(|at| f32::from(at) / 7.0 - 0.5).collect();
  let pieces: Vec<u16> = vec![1, 2, 0, 3, 1, 1, 2, 0, 0, 1, 1, 1];

  let recipe = Recipe::new("text.vectors", producer!("units-test/text", 1));
  let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    Ok(write_text_vectors(dir, &ids, &vectors, 3)?)
  })?;
  let texts = read_text_vectors(&artifact)?;

  assert!(artifact.path(TEXT_IDS)?.exists() && artifact.path(TEXT_VECTORS)?.exists());
  assert_eq!(texts.ids, ids);
  assert_eq!(texts.vectors, Embeddings::from_f32(&vectors, 3)?);

  let recipe = Recipe::new("text.pieces", producer!("units-test/text", 1));
  let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    Ok(write_pieces(dir, &ids, &pieces, 3)?)
  })?;
  let counts = read_pieces(&artifact)?;
  let direct = the_verdict::PieceCounts::from_rows(&ids, &pieces, 3);

  assert!(artifact.path(PIECES)?.exists());
  assert_eq!(counts.len(), ids.len());
  assert_eq!(counts.counts(5), Some(&[1, 2][..]));
  assert_eq!(counts.counts(1_000), Some(&[1, 1, 1][..]));

  for id in ids {
    assert_eq!(counts.counts(id), direct.counts(id));
    assert_eq!(
      counts.signature(id, SignatureKind::Profile),
      direct.signature(id, SignatureKind::Profile)
    );
  }

  let dir = testing::tempdir()?;
  assert!(
    write_text_vectors(dir.path(), &[9, 5], &[0.0; 4], 2).is_err(),
    "ids must rise"
  );
  assert!(
    write_text_vectors(dir.path(), &[0, 5], &[0.0; 4], 2).is_err(),
    "0 is no text"
  );
  assert!(write_pieces(dir.path(), &[5, 9], &[1; 5], 3).is_err(), "rows of three");

  Ok(())
}
