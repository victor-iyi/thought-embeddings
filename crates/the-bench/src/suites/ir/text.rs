//! The text table: interning texts, and reading a table back.
//!
//! Interning a text normalises it, hashes it into its id and looks the id up. A new text is then stored; a known one
//! is only compared. A recording's writer interns the word of every word event, and most words have been seen
//! before, so both paths have a benchmark. Reading a table hashes every text again to check it against its id.

use the::ir::{Level, TextTable};

use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::script::{Script, word};

/// Distinct words in a full run.
const WORDS: usize = 16_384;

/// Sentences in a full run.
const SENTENCES: usize = 2048;

/// Words in each sentence.
const SENTENCE_WORDS: usize = 12;

/// Distinct words and sentences in a quick run.
const QUICK: usize = 16;

/// The text benchmarks: `text/*`.
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  let texts = texts(suite.sized(SENTENCES, QUICK), suite.sized(WORDS, QUICK));
  let count = texts.len();

  suite.bench("text/intern/new", |b| {
    b.throughput_items(count as u64);

    // An empty table for each iteration, handed back so it is dropped after the clock has stopped.
    b.try_iter_with_setup(
      || Ok(TextTable::new()),
      |mut table| {
        intern(&mut table, &texts)?;
        check(table.len() == count, "every text is new to the table")?;

        Ok(table)
      },
    )
  })?;

  suite.bench("text/intern/known", |b| {
    let mut table = TextTable::new();
    intern(&mut table, &texts)?;

    b.throughput_items(count as u64);

    b.try_iter(|| {
      intern(&mut table, &texts)?;
      check(table.len() == count, "no known text is stored again")?;

      Ok(table.len())
    })
  })?;

  suite.bench("text/read", |b| {
    let dir = b.scratch_dir()?;
    let mut table = TextTable::new();

    intern(&mut table, &texts)?;
    table.write(dir.path())?;

    b.throughput_items(count as u64);

    b.try_iter(|| {
      let read = TextTable::read(dir.path())?;
      check(read.len() == count, "every text is read")?;

      Ok(read)
    })
  })
}

/// `sentences` sentences and `words` words, each with its level: no text comes twice.
fn texts(sentences: usize, words: usize) -> Vec<(Level, String)> {
  let script = Script::new(sentences, SENTENCE_WORDS);
  let sentences = script.texts().map(|text| (Level::Sentence, text.to_owned()));
  let words = (0..words as u64).map(|index| (Level::Word, word(index)));

  sentences.chain(words).collect()
}

/// Adds every text to `table`.
fn intern(table: &mut TextTable, texts: &[(Level, String)]) -> Result<(), BenchError> {
  for (level, text) in texts {
    table.insert(*level, text)?;
  }

  Ok(())
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::testing::TestResult;

  #[test]
  fn the_texts_are_all_different_and_interning_them_twice_adds_nothing() -> TestResult {
    let texts = texts(40, 300);
    let mut table = TextTable::new();

    intern(&mut table, &texts)?;

    assert_eq!(table.len(), 340);
    assert_eq!((table.count(Level::Sentence), table.count(Level::Word)), (40, 300));

    intern(&mut table, &texts)?;

    assert_eq!(table.len(), 340);

    Ok(())
  }
}
