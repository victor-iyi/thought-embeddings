//! Writes the made-up dataset's source files, and an independent reader's digest of each, as a download would
//! leave them.

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde_json::json;

use crate::dataset::CHANNELS;

// Four subjects, because a split needs that many: one held out, two validating and at least one training.
/// What each subject read, and how many sample rows were recorded: `(subject, [(sentence, rows)])`.
///
/// All four read the first sentence, and two each of the others, so the dataset index finds every text shared across
/// subjects.
pub(super) const SUBJECTS: [(&str, &[(&str, u16)]); 4] = [
  ("S01", &[("The cat sat on the mat.", 5), ("A dog ran home.", 3)]),
  ("S02", &[("The cat sat on the mat.", 4), ("A dog ran home.", 3)]),
  ("S03", &[("The cat sat on the mat.", 6), ("Birds sing at dawn.", 4)]),
  ("S04", &[("The cat sat on the mat.", 5), ("Birds sing at dawn.", 3)]),
];

/// The made-up samples of `subject`'s `sentence`-th sentence at time step `row` on `channel`, in microvolts.
fn sample(subject: usize, sentence: usize, row: u16, channel: usize) -> f32 {
  let offset = u16::try_from(100 * subject + 10 * sentence + channel).unwrap_or(u16::MAX);

  f32::from(offset) + f32::from(row) / 4.0
}

/// Writes each subject's `.tsv` into `root`, and the independent reader's digest of it into `references`; returns
/// the bytes of `.tsv` written.
///
/// The reader shares no code with the native parse: it knows the values from how they were made. It writes them as
/// `<stem>.json`, the name `verify` looks for.
///
/// # Errors
///
/// Any error writing a file.
pub(super) fn write_source(root: &Path, references: &Path) -> Result<u64, Box<dyn Error>> {
  let mut bytes = 0;

  for (subject, (name, sentences)) in SUBJECTS.iter().enumerate() {
    let (mut text, mut texts, mut samples) = (String::new(), Vec::new(), Vec::new());

    for (sentence, (words, rows)) in sentences.iter().enumerate() {
      let values: Vec<f32> = (0..*rows)
        .flat_map(|row| (0..CHANNELS.len()).map(move |channel| sample(subject, sentence, row, channel)))
        .collect();

      let line: Vec<String> = values.iter().map(f32::to_string).collect();
      writeln!(text, "{words}\t{}", line.join(" "))?;
      texts.push(*words);
      samples.extend(values);
    }

    fs::write(root.join(format!("{name}.tsv")), &text)?;

    fs::write(
      references.join(format!("{name}.json")),
      serde_json::to_vec(&json!({ "texts": texts, "samples": samples }))?,
    )?;

    bytes += text.len() as u64;
  }

  Ok(bytes)
}
