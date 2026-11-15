//! What the subjects of a synthetic dataset read: sentences of made-up words.
//!
//! A reading study shows every subject the same sentences, and a word comes up more than once in them. A [`Script`]
//! has both properties, and no two of its sentences are the same text. It is made before any clock starts, and it is
//! the same on every machine and every run.

use crate::suite::mix;

/// Letters a word starts with before the letters that number it.
const WORD_PREFIX: usize = 3;

/// One sentence of a script: its text and the words in it.
#[derive(Debug)]
pub(crate) struct Sentence {
  /// The words joined by spaces, with a full stop.
  pub(crate) text: String,
  /// The words, in reading order.
  pub(crate) words: Vec<String>,
}

/// What every subject reads: the sentences and their words.
#[derive(Debug)]
pub(crate) struct Script {
  /// The sentences, in reading order.
  sentences: Vec<Sentence>,
}

impl Script {
  /// A script of `sentences` sentences of `words` words each. No two sentences are the same text.
  pub(crate) fn new(sentences: usize, words: usize) -> Self {
    // A word comes up about four times in the script, as words repeat in any text.
    let vocabulary = (sentences * words / 4).max(1) as u64;

    let sentences = (0..sentences)
      .map(|sentence| {
        let position = (sentence * words) as u64;

        // The first word is the sentence's own, from outside the vocabulary: that alone makes the sentence unique.
        let words: Vec<String> = (0..words as u64)
          .map(|word| match word {
            0 => self::word(vocabulary + sentence as u64),
            _ => self::word(mix(position + word) % vocabulary),
          })
          .collect();

        Sentence {
          text: format!("{}.", words.join(" ")),
          words,
        }
      })
      .collect();

    Self { sentences }
  }

  /// The sentences, in reading order.
  pub(crate) fn sentences(&self) -> &[Sentence] {
    &self.sentences
  }

  /// The text of every sentence, in reading order.
  pub(crate) fn texts(&self) -> impl Iterator<Item = &str> {
    self.sentences.iter().map(|sentence| sentence.text.as_str())
  }
}

// The prefix has a fixed length, so two words are equal only if their numbers are: no word is made twice.
/// Word number `index`: a few letters picked by the number's hash, then the number itself written in letters.
pub(crate) fn word(index: u64) -> String {
  let mut word = String::with_capacity(WORD_PREFIX + 4);
  let mut hash = mix(index);

  for _ in 0..WORD_PREFIX {
    word.push(letter(hash));
    hash /= 26;
  }

  let mut rest = index;

  loop {
    word.push(letter(rest));
    rest /= 26;

    if rest == 0 {
      break;
    }
  }

  word
}

/// The letter numbered `number % 26`, from `a`.
fn letter(number: u64) -> char {
  char::from(b'a' + u8::try_from(number % 26).unwrap_or(0))
}

#[cfg(test)]
mod tests {
  use std::collections::HashSet;

  use super::*;

  #[test]
  fn no_word_is_made_twice_and_every_word_is_lower_case_letters() {
    let words: HashSet<String> = (0..20_000).map(word).collect();

    assert_eq!(words.len(), 20_000);

    assert!(
      words
        .iter()
        .all(|word| word.bytes().all(|byte| byte.is_ascii_lowercase()))
    );
  }

  #[test]
  fn a_script_has_the_sentences_and_words_asked_for_and_repeats_no_sentence() {
    let script = Script::new(50, 7);
    let texts: HashSet<&str> = script.texts().collect();

    assert_eq!(texts.len(), 50);
    assert!(script.sentences().iter().all(|sentence| sentence.words.len() == 7));

    assert!(
      script
        .texts()
        .all(|text| text.split(' ').count() == 7 && text.ends_with('.'))
    );
  }

  #[test]
  fn a_script_is_the_same_every_time_and_a_longer_one_repeats_words() {
    let script = Script::new(40, 8);
    let again = Script::new(40, 8);

    assert!(script.texts().eq(again.texts()));

    let words: HashSet<&str> = script
      .sentences()
      .iter()
      .flat_map(|sentence| sentence.words.iter().map(String::as_str))
      .collect();

    assert!(words.len() < 40 * 8, "{} distinct words", words.len());
  }
}
