//! Tokenisers with their truncation and padding set from the registry entry, never from `tokenizer.json`.
//!
//! A `tokenizer.json` carries `null` for both, so the encoder sets them: truncation `LongestFirst` on the right at
//! the entry's maximum length, and padding to the longest row of a batch, on the right, with the model's pad id.
//! Texts are encoded one by one on the caller's rayon pool; the tokeniser's own batch encoding, and its thread pool,
//! are never used.

use std::path::Path;

use rayon::prelude::*;
use the_store::Cancel;
use tokenizers::{EncodeInput, Encoding, Tokenizer, TruncationDirection, TruncationParams, TruncationStrategy};

use crate::TextError;

/// A tokeniser with its truncation, special tokens and pad id fixed.
#[derive(Clone, Debug)]
pub struct TextTokenizer {
  /// The tokeniser, with truncation set when a maximum length is.
  inner: Tokenizer,
  /// The id padding fills a row with.
  pad_id: u32,
  /// Whether the special tokens (`[CLS]`, `[SEP]`) are added.
  special: bool,
}

/// The ids of a set of texts padded into one batch, row-major `[rows, width]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
  /// The token ids, the pad id after each row's end.
  pub ids: Vec<i64>,
  /// One for a real token, zero for padding.
  pub mask: Vec<i64>,
  /// The segment of each token: zero for a single text, one for a pair's second text.
  pub types: Vec<i64>,
  /// `[rows, width]`.
  pub shape: [usize; 2],
}

impl Batch {
  /// The real tokens of row `row`.
  #[must_use]
  pub fn len(&self, row: usize) -> usize {
    let width = self.shape[1];

    self.mask[row * width..(row + 1) * width]
      .iter()
      .filter(|&&real| real != 0)
      .count()
  }

  /// Whether some row is shorter than the batch: a batch on which a mask bug shows.
  #[must_use]
  pub fn padded(&self) -> bool {
    self.mask.contains(&0)
  }
}

/// One encoded text: its ids and segment ids, before padding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoded {
  /// The token ids.
  pub ids: Vec<u32>,
  /// The segment of each token.
  pub types: Vec<u32>,
}

impl From<Encoding> for Encoded {
  fn from(encoding: Encoding) -> Self {
    Self {
      ids: encoding.get_ids().to_vec(),
      types: encoding.get_type_ids().to_vec(),
    }
  }
}

impl TextTokenizer {
  /// Reads `tokenizer.json` at `path`; `max_length` truncates when given, `special` adds the special tokens.
  ///
  /// # Errors
  ///
  /// [`TextError::Tokenizer`] when the file is not a tokeniser, the truncation is refused, or `pad_id` is not in
  /// its vocabulary.
  pub fn open(path: &Path, max_length: Option<usize>, pad_id: u32, special: bool) -> Result<Self, TextError> {
    let mut inner =
      Tokenizer::from_file(path).map_err(|error| TextError::tokenizer(format!("{}: {error}", path.display())))?;

    // Explicit, because the file's own truncation is `null` and a default would be a silent choice.
    let truncation = max_length.map(|max_length| TruncationParams {
      direction: TruncationDirection::Right,
      max_length,
      strategy: TruncationStrategy::LongestFirst,
      stride: 0,
    });

    inner.with_truncation(truncation).map_err(TextError::tokenizer)?;
    inner.with_padding(None);

    if inner.id_to_token(pad_id).is_none() {
      return Err(TextError::tokenizer(format!(
        "{}: the pad id {pad_id} is not in the vocabulary",
        path.display()
      )));
    }

    Ok(Self { inner, pad_id, special })
  }

  /// The pad id.
  #[must_use]
  pub const fn pad_id(&self) -> u32 {
    self.pad_id
  }

  /// The number of ids the tokeniser can produce, added tokens included.
  #[must_use]
  pub fn vocab_size(&self) -> usize {
    self.inner.get_vocab_size(true)
  }

  /// The ids of `text`, truncated, with the special tokens when this tokeniser adds them.
  ///
  /// # Errors
  ///
  /// [`TextError::Tokenizer`] when the tokeniser fails on the text.
  pub fn encode(&self, text: &str) -> Result<Encoded, TextError> {
    self.encode_input(EncodeInput::Single(text.into()))
  }

  /// The ids of the pair `(first, second)`, truncated longest first.
  ///
  /// # Errors
  ///
  /// [`TextError::Tokenizer`] when the tokeniser fails on the texts.
  pub fn encode_pair(&self, first: &str, second: &str) -> Result<Encoded, TextError> {
    self.encode_input(EncodeInput::Dual(first.into(), second.into()))
  }

  /// Encodes one input.
  fn encode_input(&self, input: EncodeInput<'_>) -> Result<Encoded, TextError> {
    self
      .inner
      .encode(input, self.special)
      .map(Encoded::from)
      .map_err(TextError::tokenizer)
  }

  /// The ids of every text, in order, each text prefixed with `prefix`; encoded in parallel on the caller's pool.
  ///
  /// # Errors
  ///
  /// [`TextError::Tokenizer`] for a text that fails, and [`TextError::Cancelled`] when `cancel` fires.
  pub fn encode_all<S: AsRef<str> + Sync>(
    &self,
    prefix: &str,
    texts: &[S],
    cancel: &Cancel,
  ) -> Result<Vec<Vec<u32>>, TextError> {
    texts
      .par_iter()
      .map(|text| {
        cancel.check()?;

        Ok(self.encode(&format!("{prefix}{}", text.as_ref()))?.ids)
      })
      .collect()
  }

  /// Pads `rows` to the longest one, on the right, with the pad id.
  #[must_use]
  pub fn pad(&self, rows: &[Encoded]) -> Batch {
    pad(rows, self.pad_id)
  }

  /// The number of pieces of each whitespace-separated word of `text`, in order, without special tokens.
  ///
  /// A token belongs to the first word its byte span overlaps; a token that overlaps none (a lone space) is not
  /// counted. A count above `u16::MAX` is held at it.
  ///
  /// # Errors
  ///
  /// [`TextError::Tokenizer`] when the tokeniser fails on the text.
  pub fn pieces(&self, text: &str) -> Result<Vec<u16>, TextError> {
    let encoding = self.inner.encode(text, false).map_err(TextError::tokenizer)?;
    let words = word_spans(text);
    let mut counts = vec![0_u16; words.len()];

    for &(start, end) in encoding.get_offsets() {
      // Words are sorted and disjoint: the first one ending after `start` is the only candidate.
      let word = words.partition_point(|&(_, to)| to <= start);

      if word < words.len() && words[word].0 < end.max(start + 1) {
        counts[word] = counts[word].saturating_add(1);
      }
    }

    Ok(counts)
  }
}

/// Pads `rows` to the longest one, on the right, with `pad_id`, mask zero and segment zero.
#[must_use]
pub fn pad(rows: &[Encoded], pad_id: u32) -> Batch {
  let width = rows.iter().map(|row| row.ids.len()).max().unwrap_or(0);
  let cells = rows.len() * width;
  let (mut ids, mut mask, mut types) = (
    Vec::with_capacity(cells),
    Vec::with_capacity(cells),
    Vec::with_capacity(cells),
  );

  for row in rows {
    let fill = width - row.ids.len();

    ids.extend(row.ids.iter().map(|&id| i64::from(id)));
    ids.extend(std::iter::repeat_n(i64::from(pad_id), fill));
    mask.extend(std::iter::repeat_n(1, row.ids.len()));
    mask.extend(std::iter::repeat_n(0, fill));
    types.extend(row.types.iter().map(|&kind| i64::from(kind)));
    types.extend(std::iter::repeat_n(0, fill));
  }

  Batch {
    ids,
    mask,
    types,
    shape: [rows.len(), width],
  }
}

/// The byte spans of the whitespace-separated words of `text`.
fn word_spans(text: &str) -> Vec<(usize, usize)> {
  let mut spans = Vec::new();
  let mut start = None;

  for (at, character) in text.char_indices() {
    match (character.is_whitespace(), start) {
      (true, Some(from)) => {
        spans.push((from, at));
        start = None;
      }
      (false, None) => start = Some(at),
      _ => {}
    }
  }

  if let Some(from) = start {
    spans.push((from, text.len()));
  }

  spans
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn words_are_the_runs_between_whitespace() {
    assert_eq!(word_spans(" ab  c\td "), [(1, 3), (5, 6), (7, 8)]);
    assert_eq!(word_spans("   "), []);
  }

  #[test]
  fn padding_fills_on_the_right_and_masks_the_fill() {
    let rows = [
      Encoded {
        ids: vec![5, 6, 7],
        types: vec![0, 0, 0],
      },
      Encoded {
        ids: vec![8],
        types: vec![0],
      },
    ];

    let batch = pad(&rows, 1);

    assert_eq!(batch.shape, [2, 3]);
    assert_eq!(batch.ids, [5, 6, 7, 8, 1, 1]);
    assert_eq!(batch.mask, [1, 1, 1, 1, 0, 0]);
    assert_eq!((batch.len(0), batch.len(1)), (3, 1));
    assert!(batch.padded());
  }
}
