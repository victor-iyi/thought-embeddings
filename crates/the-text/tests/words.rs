//! Word targets: one vector per word, each word encoded alone at a hidden layer, centred on every word and made unit
//! length, with the uncentred vectors and their mean kept; the layer is keyed, a second call is a hit, and a word
//! encoded inside a batch has the vector it has alone; the provider resolves a dataset's words at a layer.

mod common;

use common::{TestResult, compute, store_with_tiny_bert};
use the_compute::FloatKind;
use the_hub::{ModelEntry, Registry};
use the_store::{Cancel, Outcome, Store};
use the_text::bert::{BertFamily, Defect};
use the_text::encoder::open_bert;
use the_text::load::ModelFiles;
use the_text::tokens::Texts;
use the_text::words::{CARD, RAW, word_targets, word_vectors};
use the_text::{Provider, TextTokenizer};
use the_verdict::artifacts::text::{TextLevel, TextProvider as _, read_text_vectors};
use the_view::View;

/// A few words, ids rising, one repeated in another case so two rows differ only there.
fn words() -> Texts {
  let texts = ["reading", "the", "brain", "Brain", "unbelievable"];

  Texts {
    ids: (1..=5).collect(),
    texts: texts.iter().map(|&text| text.to_owned()).collect(),
  }
}

#[test]
fn word_targets_are_centred_unit_rows_with_their_raw_form_kept_and_the_layer_keyed() -> TestResult {
  let (_root, store, entry) = store_with_tiny_bert()?;
  let texts = words();
  let cancel = Cancel::new();

  let first = word_targets(&store, &entry, &texts, 1, &compute(), &cancel)?;
  let again = word_targets(&store, &entry, &texts, 1, &compute(), &cancel)?;
  let deeper = word_targets(&store, &entry, &texts, 2, &compute(), &cancel)?;

  assert_eq!((first.outcome, again.outcome), (Outcome::Created, Outcome::Hit));
  assert_ne!(first.key(), deeper.key(), "the layer is keyed");

  // The same words, encoded here outside the producer: their mean is the card's, and each stored row is its raw
  // row minus that mean, made unit length.
  let (module, tokenizer) = opened(&store, &entry)?;
  let words: Vec<&str> = texts.texts.iter().map(String::as_str).collect();
  let raw = word_vectors(&module, &tokenizer, &words, 1, &compute(), &cancel)?;
  let dim = raw.len() / texts.len();
  let mean: Vec<f64> = (0..dim)
    .map(|column| {
      (0..texts.len())
        .map(|row| f64::from(raw[row * dim + column]))
        .sum::<f64>()
        / 5.0
    })
    .collect();

  let card: serde_json::Value = serde_json::from_slice(&std::fs::read(first.artifact.path(CARD)?)?)?;
  let stored_mean: Vec<f64> = serde_json::from_value(card["mean"].clone())?;
  let vectors = read_text_vectors(&first.artifact)?;

  assert_eq!(card["layer"], 1);
  assert_eq!(
    (vectors.ids.as_slice(), vectors.vectors.dim()),
    (texts.ids.as_slice(), first.dim)
  );
  assert!(first.artifact.manifest.files.iter().any(|file| file.path == RAW));
  assert!(
    mean.iter().zip(&stored_mean).all(|(a, b)| (a - b).abs() < 1e-6),
    "the card holds the mean"
  );

  for row in 0..texts.len() {
    let centred: Vec<f64> = (0..dim).map(|d| f64::from(raw[row * dim + d]) - mean[d]).collect();
    let norm = centred.iter().map(|value| value * value).sum::<f64>().sqrt();
    let stored = vectors.vectors.row(row);

    for (want, got) in centred.iter().map(|value| value / norm).zip(stored) {
      assert!((want - got).abs() < 1e-5, "row {row}: {want} against {got}");
    }
  }

  Ok(())
}

/// The tiny BERT and its tokeniser, opened from `store` in f32.
fn opened(store: &Store, entry: &ModelEntry) -> TestResult<(BertFamily, TextTokenizer)> {
  let files = ModelFiles::open(store, entry)?;
  let (module, tokenizer, _) = open_bert(entry, &files, &compute(), FloatKind::F32, Defect::None)?;

  Ok((module, tokenizer))
}

#[test]
fn a_word_in_a_batch_has_the_vector_it_has_alone() -> TestResult {
  let (_root, store, entry) = store_with_tiny_bert()?;
  let (module, tokenizer) = opened(&store, &entry)?;
  let cancel = Cancel::new();

  let together = word_vectors(&module, &tokenizer, &["the", "unbelievable"], 2, &compute(), &cancel)?;
  let alone = word_vectors(&module, &tokenizer, &["unbelievable"], 2, &compute(), &cancel)?;
  let dim = alone.len();

  assert_eq!(together.len(), 2 * dim);

  for (a, b) in together[dim..].iter().zip(&alone) {
    assert!((a - b).abs() < 1e-5, "padding changes nothing: {a} {b}");
  }

  Ok(())
}

#[test]
fn word_targets_resolve_through_the_provider_at_their_layer() -> TestResult {
  let (_root, store, entry) = store_with_tiny_bert()?;
  the_view::testing::reading(&store, "reading")?;

  let view = View::open(&store, "reading")?;
  let provider = Provider::new(Registry::from_entries(vec![entry.clone()])?).with_compute(compute());
  let cancel = Cancel::new();

  let handle = provider.resolve_words(&store, &view, "tiny-bert", 1, &cancel)?;
  let texts = Texts::of_view(&view, TextLevel::Word);
  let stored = word_targets(&store, &entry, &texts, 1, &compute(), &cancel)?;
  let deeper = provider.resolve_words(&store, &view, "tiny-bert", 2, &cancel)?;

  assert_eq!(
    stored.outcome,
    Outcome::Hit,
    "the provider built them; asking again finds them"
  );
  assert_eq!((handle.targets, handle.vectors), (stored.key(), stored.vectors()));
  assert_ne!(handle.targets, deeper.targets, "another layer is another artifact");
  assert_eq!(
    read_text_vectors(&stored.artifact)?.ids,
    texts.ids,
    "one vector per word of the dataset"
  );

  Ok(())
}
