//! Targets are keyed without the fold, a second call is a hit, ids rise, vectors are unit length, and the bytes are
//! the same at one thread and at all cores; `text.tokens` is exact, and a rebuilt one with the same ids leaves the
//! targets' key alone, and a hit opens no tokeniser; the targets' key does not contain the crate's closure. Every
//! target here is built the way a host builds it: the tiny BERT's `entry.toml`, its files measured and added to a
//! store, and [`Provider`]. Every text level is listed and named as it serialises.

mod common;

use common::{TestResult, compute, store_with_tiny_bert};
use the_hub::Registry;
use the_store::{Cancel, Determinism, DirTier, Outcome, Producer, Store};
use the_text::encoder::spec;
use the_text::load::ModelFiles;
use the_text::targets::{targets, targets_producer, targets_recipe, tokenizer_of};
use the_text::tokens::{Texts, tokens, tokens_producer};
use the_text::{Provider, TextError, TextTokenizer};
use the_verdict::artifacts::text::{TEXT_VECTORS, TextLevel, TextProvider as _};
use the_view::View;

/// A store holding the tiny BERT and the `readers` dataset, and the provider over the tiny BERT.
fn setup() -> TestResult<(tempfile::TempDir, Store, Provider)> {
  let (root, store, entry) = store_with_tiny_bert()?;

  the_view::testing::readers(&store, "readers")?;

  let provider = Provider::new(Registry::from_entries(vec![entry])?).with_compute(compute());

  Ok((root, store, provider))
}

#[test]
fn the_provider_builds_unit_length_targets_with_rising_ids_and_a_second_call_is_a_hit() -> TestResult {
  let (_root, store, provider) = setup()?;
  let view = View::open(&store, "readers")?;
  let cancel = Cancel::new();

  let handle = provider.resolve(&store, &view, "tiny-bert", TextLevel::Sentence, &cancel)?;
  let entry = provider.registry().get("tiny-bert")?;
  let texts = Texts::of_view(&view, TextLevel::Sentence);
  let stored = targets(&store, entry, &texts, TextLevel::Sentence, &compute(), &cancel)?;
  let vectors = stored.read()?;

  assert_eq!(
    stored.outcome,
    Outcome::Hit,
    "the provider built them; asking again finds them"
  );
  assert_eq!(
    (handle.targets, handle.vectors, handle.dim),
    (stored.key(), stored.vectors(), 64)
  );
  assert_eq!(handle.spec, spec(entry)?);
  assert_eq!(handle.card["name"], "tiny-bert");
  assert!(handle.card["parity"].is_null(), "no parity record is cited yet");
  assert_eq!(handle.card["load"]["applied"], 37);

  assert!(!texts.is_empty());
  assert_eq!(vectors.ids, texts.ids, "one vector per sentence of the dataset");
  assert!(vectors.ids.windows(2).all(|pair| pair[0] < pair[1]), "ids rise");

  for row in 0..vectors.ids.len() {
    let norm = vectors
      .vectors
      .row(row)
      .iter()
      .map(|value| value * value)
      .sum::<f64>()
      .sqrt();

    assert!((norm - 1.0).abs() <= 1e-6, "row {row} has length {norm}");
  }

  let pieces = handle
    .pieces
    .ok_or("the tiny BERT has a tokeniser, so it has piece counts")?;
  assert!(store.contains(&pieces));

  let again = provider.resolve(&store, &view, "tiny-bert", TextLevel::Sentence, &cancel)?;
  assert_eq!(
    (again.targets, again.vectors, again.pieces),
    (handle.targets, handle.vectors, handle.pieces)
  );

  Ok(())
}

#[test]
fn the_targets_are_keyed_without_the_fold_or_the_tasks_a_view_selects() -> TestResult {
  let (_root, store, provider) = setup()?;
  let cancel = Cancel::new();

  let whole = View::open(&store, "readers")?;
  let read = View::open(&store, "readers")?.tasks(&["read"])?;

  let a = provider.resolve(&store, &whole, "tiny-bert", TextLevel::Sentence, &cancel)?;
  let b = provider.resolve(&store, &read, "tiny-bert", TextLevel::Sentence, &cancel)?;

  assert_eq!(
    a.targets, b.targets,
    "one set of targets per dataset and encoder, whatever a view or fold selects"
  );

  let entry = provider.registry().get("tiny-bert")?;
  let texts = Texts::of_view(&whole, TextLevel::Sentence);
  let stored = targets(&store, entry, &texts, TextLevel::Sentence, &compute(), &cancel)?;
  let params = stored.artifact.manifest.recipe.params.to_string();

  assert!(!params.contains("fold") && !params.contains("subject"), "{params}");
  assert_eq!(stored.artifact.manifest.determinism, Determinism::Recipe);

  Ok(())
}

#[test]
fn the_bytes_are_the_same_at_one_thread_and_at_all_cores() -> TestResult {
  let cancel = Cancel::new();
  let mut vectors = Vec::new();

  // Enough sentences for several batches, so the batches run side by side at all cores.
  let size = the_view::testing::CohortSize {
    subjects: 1,
    sentences: 100,
    words: 6,
    channels: 1,
  };

  for threads in [1, 0] {
    let (_root, store, provider) = setup()?;
    the_view::testing::cohort(&store, "cohort", size)?;

    let view = View::open(&store, "cohort")?;
    assert!(
      Texts::of_view(&view, TextLevel::Sentence).len() > 2 * 64,
      "more than two batches of texts"
    );

    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;

    let handle = pool.install(|| provider.resolve(&store, &view, "tiny-bert", TextLevel::Sentence, &cancel))?;
    let artifact = store.get(&handle.targets)?.ok_or("the targets are stored")?;

    vectors.push((
      handle.targets,
      handle.vectors,
      std::fs::read(artifact.path(TEXT_VECTORS)?)?,
    ));
  }

  assert_eq!(
    vectors[0], vectors[1],
    "key, group hash and bytes agree between one thread and every core"
  );

  Ok(())
}

#[test]
fn a_rebuilt_token_artifact_with_the_same_ids_leaves_the_targets_key_alone() -> TestResult {
  let (_root, store, provider) = setup()?;
  let view = View::open(&store, "readers")?;
  let entry = provider.registry().get("tiny-bert")?;
  let cancel = Cancel::new();

  let (tokenizer, file, token_spec) = tokenizer_of(&store, entry)?;
  let texts = Texts::of_view(&view, TextLevel::Sentence);
  let build = |closure: &str| {
    let producer = Producer::with_closure("the-text/tokens", "1", closure);

    tokens(
      &store,
      file,
      || Ok(&tokenizer),
      &token_spec,
      TextLevel::Sentence,
      &texts,
      producer,
      &cancel,
    )
  };

  let before = build("closure-before-an-upgrade")?;
  let after = build("closure-after-an-upgrade")?;

  assert_ne!(
    before.artifact.key(),
    after.artifact.key(),
    "a new closure rebuilds the token ids"
  );
  assert_eq!(before.content(), after.content(), "with the same ids");
  assert_eq!(before.artifact.manifest.determinism, Determinism::Exact);

  let files = ModelFiles::keys_of(entry)?;
  let keyed = spec(entry)?;
  let key = |content| targets_recipe(&files, &keyed, TextLevel::Sentence, content).map(|recipe| recipe.key());

  assert_eq!(
    key(before.content())?,
    key(after.content())?,
    "so the targets keep their key"
  );

  let real = tokens(
    &store,
    file,
    || Ok(&tokenizer),
    &token_spec,
    TextLevel::Sentence,
    &texts,
    tokens_producer(),
    &cancel,
  )?;
  let stored = targets(&store, entry, &texts, TextLevel::Sentence, &compute(), &cancel)?;

  assert_eq!(
    stored.key(),
    key(real.content())?,
    "the stored targets take the content of the real token ids"
  );
  assert_eq!(real.content(), before.content());

  // A hit opens no tokeniser: an opener that fails is never called.
  let found = tokens(
    &store,
    file,
    || -> Result<&TextTokenizer, TextError> {
      Err(TextError::Spec {
        name: entry.name.clone(),
        reason: "a hit opens no tokeniser".to_owned(),
      })
    },
    &token_spec,
    TextLevel::Sentence,
    &texts,
    tokens_producer(),
    &cancel,
  )?;
  assert_eq!(found.artifact.key(), real.artifact.key());
  assert_eq!(found.outcome, Outcome::Hit);

  Ok(())
}

#[test]
fn the_targets_key_does_not_contain_the_crates_closure() -> TestResult {
  let (_root, store, provider) = setup()?;
  let view = View::open(&store, "readers")?;
  let entry = provider.registry().get("tiny-bert")?;

  let texts = Texts::of_view(&view, TextLevel::Sentence);
  let stored = targets(&store, entry, &texts, TextLevel::Sentence, &compute(), &Cancel::new())?;
  let closure = &stored.artifact.manifest.recipe.producer.closure;

  assert_eq!(closure, the_compute::NUMERICS_EPOCH);
  assert_eq!(targets_producer().closure, the_compute::NUMERICS_EPOCH);
  assert_ne!(Some(closure.as_str()), the_store::closure("the-text"));
  assert_eq!(
    stored.tokens.artifact.manifest.recipe.producer.closure,
    the_store::closure("the-text").ok_or("the crate has a closure")?,
    "the token ids are exact and keyed by the crate's closure"
  );

  Ok(())
}

#[test]
fn a_model_whose_files_are_not_in_the_store_names_the_fetch_command() -> TestResult {
  let root = the_view::testing::tempdir()?;
  let store = Store::open(root.path())?;
  the_view::testing::readers(&store, "readers")?;

  let provider = Provider::new(Registry::from_entries(vec![common::tiny_bert()?])?).with_compute(compute());
  let view = View::open(&store, "readers")?;

  let refused = provider.resolve(&store, &view, "tiny-bert", TextLevel::Sentence, &Cancel::new());
  let message = refused.err().ok_or("nothing is fetched")?.to_string();

  assert!(message.contains("the models fetch tiny-bert"), "{message}");

  Ok(())
}

#[test]
fn a_store_sharing_only_the_tier_is_served_the_targets_it_holds_without_any_model_file() -> TestResult {
  let (_root, store, provider) = setup()?;
  let tier_root = the_view::testing::tempdir()?;
  let cancel = Cancel::new();

  // The first store builds the targets and hands them, with the token ids they are keyed on and the piece counts, to
  // the tier; never a model file.
  let view = View::open(&store, "readers")?;
  let built = provider.resolve(&store, &view, "tiny-bert", TextLevel::Sentence, &cancel)?;
  let entry = provider.registry().get("tiny-bert")?;
  let texts = Texts::of_view(&view, TextLevel::Sentence);
  let tokens_key = targets(&store, entry, &texts, TextLevel::Sentence, &compute(), &cancel)?
    .tokens
    .artifact
    .key();
  let pieces_key = built.pieces.ok_or("the tiny BERT has piece counts")?;

  let sharing = store.clone().with_remote(DirTier::open(tier_root.path())?);

  for key in [tokens_key, built.targets, pieces_key] {
    sharing.push_one(&key)?;
  }

  // A second store holds the dataset and shares only the tier.
  let other_root = the_view::testing::tempdir()?;
  let other = Store::open(other_root.path())?.with_remote(DirTier::open(tier_root.path())?);
  the_view::testing::readers(&other, "readers")?;

  let other_view = View::open(&other, "readers")?;
  let served = provider.resolve(&other, &other_view, "tiny-bert", TextLevel::Sentence, &cancel)?;
  let files = ModelFiles::keys_of(entry)?;

  assert_eq!(
    (served.targets, served.vectors, served.dim, served.pieces),
    (built.targets, built.vectors, built.dim, built.pieces),
    "the very targets and piece counts the first store built"
  );
  assert_eq!(served.card, built.card);
  assert!(
    files.iter().all(|(_, key)| !other.without_tier().contains(key)),
    "no model file was asked for or fetched"
  );

  // With neither the targets nor the model's files, the error is the fetch command, as ever.
  let bare_root = the_view::testing::tempdir()?;
  let bare = Store::open(bare_root.path())?;
  the_view::testing::readers(&bare, "readers")?;

  let bare_view = View::open(&bare, "readers")?;

  match provider.handle(&bare, &bare_view, "tiny-bert", TextLevel::Sentence, &cancel) {
    Err(TextError::NotFetched { name, .. }) => assert_eq!(name, "tiny-bert"),
    other => return Err(format!("not the fetch command: {other:?}").into()),
  }

  Ok(())
}

#[test]
fn piece_counts_are_exact_and_count_every_word() -> TestResult {
  let (_root, store, provider) = setup()?;
  let view = View::open(&store, "readers")?;
  let entry = provider.registry().get("tiny-bert")?;
  let cancel = Cancel::new();

  let texts = Texts::of_view(&view, TextLevel::Sentence);
  let stored = the_text::pieces(&store, entry, &texts, TextLevel::Sentence, &cancel)?;
  let counts = stored.read()?;

  assert_eq!(stored.artifact.manifest.determinism, Determinism::Exact);
  assert_eq!(
    the_text::pieces(&store, entry, &texts, TextLevel::Sentence, &cancel)?.outcome,
    Outcome::Hit
  );

  let (id, text) = texts
    .ids
    .iter()
    .zip(&texts.texts)
    .find(|(_, text)| text.as_str() == the_view::testing::STIMULI[0])
    .ok_or("the first stimulus is a sentence of the dataset")?;
  let profile = counts
    .signature(*id, the_verdict::SignatureKind::Profile)
    .ok_or("the sentence has counts")?;

  assert_eq!(
    profile.len(),
    text.split_whitespace().count(),
    "one count per word: {profile:?}"
  );

  Ok(())
}

#[test]
fn label_level_targets_embed_the_class_labels_of_a_trial_dataset() -> TestResult {
  let (_root, store, provider) = setup()?;
  the_view::testing::trials(&store, "trials")?;

  let view = View::open(&store, "trials")?;
  let handle = provider.resolve(&store, &view, "tiny-bert", TextLevel::Label, &Cancel::new())?;
  let vectors = store.get(&handle.targets)?.ok_or("the targets are stored")?;
  let texts = Texts::of_view(&view, TextLevel::Label);

  let mut labels = texts.texts.clone();
  labels.sort();
  let mut expected = the_view::testing::LABELS.map(str::to_owned).to_vec();
  expected.sort();

  assert_eq!(labels, expected, "one target per class label, and no sentence");
  assert_eq!(
    the_verdict::artifacts::text::read_text_vectors(&vectors)?.ids,
    texts.ids
  );

  Ok(())
}

#[test]
fn every_text_level_is_listed_and_named_as_it_serialises() -> TestResult {
  for level in TextLevel::ALL {
    assert_eq!(serde_json::to_value(level)?, level.name());
    assert_eq!(
      level.ir_level().name(),
      level.name(),
      "the texts of a level are THE-IR's of the same name"
    );
  }

  assert_eq!(TextLevel::NAMES, ["sentence", "label", "word"]);
  assert_eq!(
    serde_json::to_string(&TextLevel::ALL)?,
    r#"["sentence","label","word"]"#
  );

  Ok(())
}
