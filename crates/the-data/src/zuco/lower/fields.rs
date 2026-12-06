//! What the lowering reads from the fields index: the word measures it keeps, the field groups it leaves in L2, and
//! each sentence's text and words.

use std::collections::BTreeMap;

use the_adapter::IngestError;
use the_adapter::mat::ArrayClass;
use the_store::Cancel;

use crate::zuco::l2::L2File;
use crate::zuco::layout::{self, node};

/// One per-word eye-tracking measure ZuCo supplies.
pub(super) struct Measure {
  /// The field name under `sentenceData.word`, and the feature's name.
  pub(super) name: &'static str,
  /// The feature's unit.
  pub(super) unit: &'static str,
  /// What it measures.
  pub(super) description: &'static str,
}

// Meanings as the ZuCo 1.0 descriptor defines them (ZuCo 2.0's results files hold the same fields); a field absent
// from a file's schema is not declared for it.
/// The word measures lowered as word features, in feature order.
pub(super) const MEASURES: [Measure; 12] = [
  Measure {
    name: "nFixations",
    unit: "count",
    description: "number of fixations on the word",
  },
  Measure {
    name: "FFD",
    unit: "ms",
    description: "first fixation duration: the duration of the first fixation on the word",
  },
  Measure {
    name: "TRT",
    unit: "ms",
    description: "total reading time: the sum of all fixation durations on the word, regressions included",
  },
  Measure {
    name: "GD",
    unit: "ms",
    description: "gaze duration: the sum of the word's fixations in the first pass, before the eyes leave it",
  },
  Measure {
    name: "GPT",
    unit: "ms",
    description: "go-past time: the sum of fixations from first entering the word until the eyes move past it to \
      the right, regressions to earlier words included",
  },
  Measure {
    name: "SFD",
    unit: "ms",
    description: "single fixation duration: the duration of the word's fixation when it was fixated exactly once in \
      the first pass",
  },
  Measure {
    name: "meanPupilSize",
    unit: "arbitrary",
    description: "mean pupil size over all fixations on the word",
  },
  Measure {
    name: "FFD_pupilsize",
    unit: "arbitrary",
    description: "pupil size during the first fixation (FFD)",
  },
  Measure {
    name: "TRT_pupilsize",
    unit: "arbitrary",
    description: "mean pupil size over the fixations of the total reading time (TRT)",
  },
  Measure {
    name: "GD_pupilsize",
    unit: "arbitrary",
    description: "mean pupil size over the fixations of the gaze duration (GD)",
  },
  Measure {
    name: "GPT_pupilsize",
    unit: "arbitrary",
    description: "mean pupil size over the fixations of the go-past time (GPT)",
  },
  Measure {
    name: "SFD_pupilsize",
    unit: "arbitrary",
    description: "pupil size during the single fixation (SFD)",
  },
];

/// What the lowering does with the values of one path pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
  /// Lowered through the sample and segment tables (rawData, rawEEG, rawET and their containers).
  Samples,
  /// `sentenceData.content`.
  SentenceText,
  /// `sentenceData.word`.
  Words,
  /// `sentenceData.word.content`.
  WordText,
  /// A word measure, by index into [`MEASURES`].
  Measure(usize),
  /// Not lowered; the index into [`OMITTED`], or past its end for a pattern no group names.
  Omitted(usize),
}

/// A group of fields left in L2, with why.
pub(super) struct Omitted {
  /// What a pattern must be (or start with) to belong.
  matches: fn(&str) -> bool,
  /// The group, as a reader sees it.
  pub(super) what: &'static str,
  /// Why it is not lowered.
  pub(super) reason: &'static str,
}

/// The frequency bands ZuCo names: theta, alpha, beta and gamma, each split in two.
const BANDS: [&str; 8] = ["t1", "t2", "a1", "a2", "b1", "b2", "g1", "g2"];

/// Whether word field `name` is a band power (`FFD_t1`, `TRT_g2_diff`): its last `_` part, after any `_diff`, is a
/// [`BANDS`] name.
fn band_power(name: &str) -> bool {
  let name = name.strip_suffix("_diff").unwrap_or(name);
  name.rsplit_once('_').is_some_and(|(_, band)| BANDS.contains(&band))
}

/// The groups of fields the lowering leaves in L2, each with its reason.
pub(super) const OMITTED: [Omitted; 6] = [
  Omitted {
    matches: |p| p.strip_prefix("sentenceData.mean_").is_some(),
    what: "sentence band power (sentenceData.mean_*)",
    reason: "per-sentence EEG band power the ZuCo authors derived from rawData; recomputable from the eeg stream",
  },
  Omitted {
    matches: |p| p.strip_prefix("sentenceData.word.").is_some_and(band_power),
    what: "word band power (sentenceData.word.{FFD,TRT,GD,GPT,SFD}_{t,a,b,g}{1,2}[_diff])",
    reason: "per-word EEG band power the ZuCo authors derived from the fixation EEG; recomputable from the eeg stream",
  },
  Omitted {
    matches: |p| p == "sentenceData.word.fixPositions",
    what: "fixation order (sentenceData.word.fixPositions)",
    reason: "each of a word's fixations' position in the sentence's fixation sequence; fixation events keep the cell \
      order instead",
  },
  Omitted {
    matches: |p| p.starts_with("sentenceData.allFixations"),
    what: "sentence fixation sequence (sentenceData.allFixations)",
    reason: "every fixation of the sentence in reading order, with positions and durations",
  },
  Omitted {
    matches: |p| p == "sentenceData.wordbounds",
    what: "word boxes (sentenceData.wordbounds)",
    reason: "each word's bounding box on screen",
  },
  Omitted {
    matches: |p| p == "sentenceData.omissionRate",
    what: "omission rate (sentenceData.omissionRate)",
    reason: "the fraction of the sentence's words never fixated; recomputable from word and fixation events",
  },
];

/// What the lowering does with the values of path `pattern`: samples, text, words, a measure, or an omission.
fn role(pattern: &str) -> Role {
  match pattern {
    "sentenceData"
    | "sentenceData.rawData"
    | "sentenceData.word.rawEEG"
    | "sentenceData.word.rawEEG{}"
    | "sentenceData.word.rawET"
    | "sentenceData.word.rawET{}" => Role::Samples,
    "sentenceData.content" => Role::SentenceText,
    "sentenceData.word" => Role::Words,
    "sentenceData.word.content" => Role::WordText,
    _ => {
      if let Some(field) = pattern.strip_prefix("sentenceData.word.")
        && let Some(index) = MEASURES.iter().position(|m| m.name == field)
      {
        return Role::Measure(index);
      }

      Role::Omitted(
        OMITTED
          .iter()
          .position(|o| (o.matches)(pattern))
          .unwrap_or(OMITTED.len()),
      )
    }
  }
}

/// One word's text and measures, as the fields index holds them.
#[derive(Debug, Clone)]
pub(super) struct Word {
  /// The word's `content` when it is a stimulus ([`stimulus`]), else `None`.
  pub(super) text: Option<String>,
  /// Each measure's value, when the source holds a scalar (NaN included, bit for bit); `None` reads as NaN.
  pub(super) measures: [Option<f32>; MEASURES.len()],
}

/// One sentence's text and words.
#[derive(Debug, Clone, Default)]
pub(super) struct Sentence {
  /// The sentence's `content` when it is a stimulus ([`stimulus`]), else `None`.
  pub(super) text: Option<String>,
  /// Its words, in struct-array order.
  pub(super) words: Vec<Word>,
  /// Whether its `word` field is a struct array.
  pub(super) word_struct: bool,
}

/// Everything read from `fields/` before any file is written.
pub(super) struct Fields {
  /// Every sentence, by index.
  pub(super) sentences: Vec<Sentence>,
  /// Measures whose pattern the file's schema has, by index into [`MEASURES`].
  pub(super) measures: Vec<usize>,
  /// Values per group of [`OMITTED`], in its order.
  pub(super) omitted: Vec<u64>,
  /// Values of patterns no group names, by pattern.
  pub(super) unnamed: BTreeMap<String, u64>,
  /// Measure values with more than one element (not a scalar), left NaN.
  pub(super) non_scalar: u64,
  /// Word struct arrays that claim elements but have no fields: no word events.
  pub(super) fieldless_words: u64,
}

// Polled this often while scanning the fields index.
/// Fields-index rows between two cancellation checks.
const CANCEL_EVERY: usize = 1 << 14;

/// Reads the texts and measures of `sentences` sentences from the fields index of `l2`, counting every value it
/// skips; polls `cancel` every [`CANCEL_EVERY`] rows. Values of sentences past `sentences` are ignored.
///
/// # Errors
///
/// [`IngestError::Layout`] if a row names a path, dims, block or word count the artifact does not hold, and a
/// cancellation error if `cancel` fires.
pub(super) fn read_fields(l2: &L2File, sentences: usize, cancel: &Cancel) -> Result<Fields, IngestError> {
  let roles: Vec<Role> = l2.patterns().iter().map(|p| role(p)).collect();

  let mut measures: Vec<usize> = roles
    .iter()
    .filter_map(|role| match role {
      Role::Measure(index) => Some(*index),
      _ => None,
    })
    .collect();

  measures.sort_unstable();
  measures.dedup();

  let mut fields = Fields {
    sentences: vec![Sentence::default(); sentences],
    measures,
    omitted: vec![0; OMITTED.len()],
    unnamed: BTreeMap::new(),
    non_scalar: 0,
    fieldless_words: 0,
  };

  // Counted by path id while scanning, so no pattern is copied per value; named once at the end.
  let mut unnamed = vec![0_u64; roles.len()];

  let nodes = l2.nodes();

  // One row at a time: nearly every row is only counted (band powers) or skipped (samples), too little to pay for a
  // hand-off to another thread, and a sentence's rows fill one `Sentence` in order.
  for (index, (row, kinds)) in nodes.iter().zip(l2.kinds()).enumerate() {
    if index % CANCEL_EVERY == 0 {
      cancel.check()?;
    }

    let path = row[node::PATH] as usize;

    let role = *roles
      .get(path)
      .ok_or_else(|| l2.layout(format!("path id {path} out of range")))?;

    if let Role::Omitted(group) = role {
      match fields.omitted.get_mut(group) {
        Some(count) => *count += 1,
        None => unnamed[path] += 1,
      }

      continue;
    }

    let Some(sentence) = fields.sentences.get_mut(row[node::SENTENCE] as usize) else {
      continue;
    };

    let element = row[node::ELEMENT] as usize;

    match role {
      Role::SentenceText => sentence.text = stimulus(l2.text(row, *kinds)?),
      Role::Words if kinds[layout::kind::CLASS] == ArrayClass::Struct.code() => {
        let Some(words) = word_count(l2, index, row)? else {
          // No field values means no word to read, whatever the dims claim: nothing is allocated for them.
          if l2.dims_of(row)?.iter().all(|&d| d > 0) && row[node::NDIMS] > 0 {
            fields.fieldless_words += 1;
          }

          sentence.word_struct = true;

          continue;
        };

        sentence.words = vec![
          Word {
            text: None,
            measures: [None; MEASURES.len()],
          };
          words
        ];

        sentence.word_struct = true;
      }
      Role::WordText => {
        if let Some(word) = sentence.words.get_mut(element) {
          word.text = stimulus(l2.text(row, *kinds)?);
        }
      }
      Role::Measure(measure) => {
        let Some(word) = sentence.words.get_mut(element) else {
          continue;
        };

        match l2.scalar(row, *kinds)? {
          #[expect(clippy::cast_possible_truncation, reason = "features are stored as f32")]
          Some(value) => word.measures[measure] = Some(value as f32),
          None if l2.dims_of(row)?.iter().all(|&d| d > 0) && row[node::NDIMS] > 0 => fields.non_scalar += 1,
          None => {}
        }
      }
      Role::Words | Role::Samples | Role::Omitted(_) => {}
    }
  }

  fields.unnamed = l2
    .patterns()
    .iter()
    .zip(unnamed)
    .filter(|&(_, count)| count > 0)
    .map(|(pattern, count)| (pattern.clone(), count))
    .collect();

  Ok(fields)
}

// The dims column is data read from disk: a damaged one must be refused, not multiplied into an allocation. A struct
// array with fields stores at least one value per element, each a row after its own, so the rows left bound its
// elements. A struct without fields has no rows to bound its dims by, so it has no words: nothing can be read from
// it, and its claimed size is never allocated.
/// The elements of the word struct array at fields-index row `index` (`row`): the product of its dims; `None` for a
/// struct without fields.
///
/// # Errors
///
/// [`IngestError::Layout`] if the dims overflow, or the struct has field values and claims more elements than the
/// fields index has rows after it.
fn word_count(l2: &L2File, index: usize, row: &[u32; node::WIDTH]) -> Result<Option<usize>, IngestError> {
  let nodes = l2.nodes();

  let has_values = nodes
    .get(index + 1)
    .is_some_and(|next| next[node::PARENT] as usize == index);

  if !has_values {
    return Ok(None);
  }

  let dims = l2.dims_of(row)?;

  let words = dims
    .iter()
    .try_fold(1_usize, |n, &d| n.checked_mul(d as usize))
    .ok_or_else(|| l2.layout(format!("word struct dims {dims:?} of row {index} overflow")))?;

  let left = nodes.len().saturating_sub(index + 1);

  if words > left {
    return Err(l2.layout(format!(
      "the word struct at row {index} claims {words} elements, but only {left} rows follow it"
    )));
  }

  Ok(Some(words))
}

// Decided once, where the text is read: the omission counts and the events then take the answer as it is, and the IR
// normalises a text only when it stores it.
/// `text` if it is a stimulus: not missing, and not empty or whitespace once normalised ([`the_ir::normalize`]).
fn stimulus(text: Option<String>) -> Option<String> {
  text.filter(|t| !the_ir::normalize(t).is_empty())
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn band_power_fields_are_recognised_by_their_band_suffix_only() {
    for name in ["FFD_t1", "TRT_g2", "GD_a1_diff", "SFD_b2_diff", "GPT_t2"] {
      assert!(band_power(name), "{name} is a band power");
    }

    for name in [
      "FFD",
      "FFD_pupilsize",
      "nFixations",
      "TRT_x1",
      "t1",
      "FFD_t3",
      "FFD_t1_diff_diff",
    ] {
      assert!(!band_power(name), "{name} is not a band power");
    }
  }

  #[test]
  fn every_pattern_gets_the_role_its_name_gives_it() {
    let omitted = |what: &str| OMITTED.iter().position(|o| o.what.contains(what)).map(Role::Omitted);

    assert_eq!(role("sentenceData.rawData"), Role::Samples);
    assert_eq!(role("sentenceData.word.rawET{}"), Role::Samples);
    assert_eq!(role("sentenceData.content"), Role::SentenceText);
    assert_eq!(role("sentenceData.word"), Role::Words);
    assert_eq!(role("sentenceData.word.content"), Role::WordText);
    assert_eq!(role("sentenceData.word.nFixations"), Role::Measure(0));

    assert_eq!(
      role("sentenceData.word.SFD_pupilsize"),
      Role::Measure(MEASURES.len() - 1)
    );

    assert_eq!(Some(role("sentenceData.mean_t1")), omitted("sentence band power"));
    assert_eq!(Some(role("sentenceData.word.TRT_g2_diff")), omitted("word band power"));
    assert_eq!(Some(role("sentenceData.word.fixPositions")), omitted("fixation order"));

    assert_eq!(
      Some(role("sentenceData.allFixations.x")),
      omitted("sentence fixation sequence")
    );

    assert_eq!(Some(role("sentenceData.wordbounds")), omitted("word boxes"));
    assert_eq!(Some(role("sentenceData.omissionRate")), omitted("omission rate"));
    // A measure name outside `word`, and anything unknown, is an unnamed omission.
    assert_eq!(role("sentenceData.FFD"), Role::Omitted(OMITTED.len()));
    assert_eq!(role("sentenceData.word.newField"), Role::Omitted(OMITTED.len()));
  }

  #[test]
  fn a_whitespace_or_missing_text_is_no_stimulus() {
    let text = |s: &str| Some(s.to_owned());

    assert_eq!(stimulus(text("cat")), text("cat"));

    assert_eq!(
      stimulus(text(" cat ")),
      text(" cat "),
      "kept as read: the IR normalises what it stores"
    );

    assert_eq!(stimulus(text(" \t ")), None);
    assert_eq!(stimulus(text("")), None);
    assert_eq!(stimulus(None), None);
  }
}
