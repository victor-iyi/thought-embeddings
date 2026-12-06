//! Builds text targets for a synthetic dataset's sentences with the tiny test encoder, as a host does: the tiny
//! model's entry, its files added to a scratch store, then the provider.

use the_compute::{Compute, DeviceSpec, Settings};
use the_hub::Registry;
use the_store::Cancel;
use the_text::Provider;
use the_text::testing::store_with_tiny_bert;
use the_text::tokens::Texts;
use the_verdict::artifacts::text::{TextLevel, TextProvider as _, read_text_vectors};
use the_view::View;

/// Builds the targets, prints what the provider hands to training and how alike the sentences are.
fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
  // The entry has no file lines: they are measured from the bytes, as a demo workspace writes them.
  let (_root, store, entry) = store_with_tiny_bert()?;

  the_view::testing::reading(&store, "reading")?;

  let compute = Compute::resolve(
    Some(DeviceSpec::FLEX),
    &Settings::in_dir(store.local(the_store::Area::Compute)?),
  )?;
  let provider = Provider::new(Registry::from_entries(vec![entry])?).with_compute(compute);
  let view = View::open(&store, "reading")?;

  let handle = provider.resolve(&store, &view, "tiny-bert", TextLevel::Sentence, &Cancel::new())?;
  let vectors = read_text_vectors(&store.get(&handle.targets)?.ok_or("the targets are stored")?)?;
  let texts = Texts::of_view(&view, TextLevel::Sentence);

  println!("targets  {}", handle.targets.to_hex());
  println!("vectors  {}", handle.vectors.to_hex());
  println!(
    "pieces   {}",
    handle.pieces.map_or_else(|| "none".to_owned(), |key| key.to_hex())
  );
  println!("dim      {}", handle.dim);
  println!("spec     {}", handle.spec);
  println!(
    "card     name={} license={} parity={}",
    handle.card["name"], handle.card["license"], handle.card["parity"]
  );

  for (row, sentence) in texts.texts.iter().enumerate() {
    let others: Vec<String> = (0..texts.len())
      .map(|other| {
        let cosine: f64 = vectors
          .vectors
          .row(row)
          .iter()
          .zip(vectors.vectors.row(other))
          .map(|(a, b)| a * b)
          .sum();

        format!("{cosine:+.3}")
      })
      .collect();

    println!("{:<22} cosine with each: {}", format!("{sentence:?}"), others.join(" "));
  }

  Ok(())
}
