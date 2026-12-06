//! Prints the default encoder's parameters by module and its multiply-adds over a length histogram, from the closed
//! forms alone: nothing is built and no device is opened.
//!
//! The histogram is synthetic: windows at the default policy's median, 99th percentile and longest length (121, 318
//! and 770 samples) and readings at its median, 99th percentile and most words (11, 28 and 37), at 105 channels.

use the_nn::config::EncoderConfig;
use the_nn::cost::{ClosedForm, CostShape};

/// Channels of the frame.
const CHANNELS: u32 = 105;

/// The text encoder's width (E5's).
const TEXT_DIM: u64 = 768;

/// Window lengths in samples.
const WINDOWS: [u32; 3] = [121, 318, 770];

/// Words per reading.
const READINGS: [u32; 3] = [11, 28, 37];

/// `part` as a percentage of `whole`, to one decimal.
fn percent(part: u64, whole: u64) -> String {
  // Integer arithmetic, rounded half up: thousandths of the whole.
  let thousandths = (part * 1000 + whole / 2) / whole;

  format!("{}.{}%", thousandths / 10, thousandths % 10)
}

/// Prints every table.
fn main() {
  let config = EncoderConfig::default();
  let closed = config.with_text(TEXT_DIM);
  let params = closed.params_by_module();

  println!("the-nn cost: the default encoder, d_e = {TEXT_DIM}, closed forms only");
  println!();
  println!("{:<16} {:>12}", "module", "parameters");

  for (name, count) in [
    ("projection", params.projection),
    ("stem", params.stem),
    ("temporal", params.temporal),
    ("word_pool", params.word_pool),
    ("words", params.words),
    ("sentence_pool", params.sentence_pool),
    ("head", params.head),
    ("total", params.total()),
  ] {
    println!("{name:<16} {count:>12}");
  }

  println!();
  println!("per window at C = {CHANNELS} (synthetic lengths: the default policy's median, 99th percentile, longest)");
  println!(
    "{:>8} {:>7} {:>12} {:>12} {:>14} {:>14} {:>9} {:>13} {:>10}",
    "samples", "tokens", "projection", "stem", "blocks linear", "blocks quad", "pool", "total MACs", "quadratic"
  );

  for samples in WINDOWS {
    let window = closed.window(u64::from(CHANNELS), u64::from(samples));

    println!(
      "{samples:>8} {:>7} {:>12} {:>12} {:>14} {:>14} {:>9} {:>13} {:>10}",
      window.tokens,
      window.projection,
      window.stem,
      window.linear,
      window.quadratic,
      window.pool,
      window.macs(),
      percent(window.quadratic, window.macs()),
    );
  }

  println!();
  println!("per reading (synthetic lengths: the default policy's median, 99th percentile, most words)");
  println!(
    "{:>8} {:>14} {:>14} {:>14} {:>13} {:>10}",
    "words", "blocks linear", "blocks quad", "pool and head", "total MACs", "quadratic"
  );

  for words in READINGS {
    let reading = closed.reading(u64::from(words));

    println!(
      "{words:>8} {:>14} {:>14} {:>14} {:>13} {:>10}",
      reading.linear,
      reading.quadratic,
      reading.pool_and_head,
      reading.macs(),
      percent(reading.quadratic, reading.macs()),
    );
  }

  // One synthetic step: 128 median readings, every word a median window.
  let window_samples = vec![WINDOWS[0]; 128 * READINGS[0] as usize];
  let words_per_reading = vec![READINGS[0]; 128];
  let cost = closed.forward(&CostShape {
    channels: CHANNELS,
    window_samples: &window_samples,
    words_per_reading: &words_per_reading,
  });

  println!();
  println!(
    "one step of 128 readings of {} words, every word {} samples: {} forward MACs ({} of them the step's filters), \
     {} training MACs, {} element operations",
    READINGS[0],
    WINDOWS[0],
    cost.macs,
    closed.filters(u64::from(CHANNELS)),
    cost.train(),
    cost.elementwise,
  );
}
