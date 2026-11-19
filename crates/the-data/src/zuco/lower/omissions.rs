//! Counts what a recording leaves in L2 and says why: the omissions of its provenance, and the note on fixation
//! segments that sit in a neighbouring sentence's buffer.

use the_adapter::samples::{Precision, RoundingLoss};
use the_ir::Omission;

use super::fields::{Fields, OMITTED};
use super::plan::Plan;
use crate::zuco::layout::{self, ET_CHANNELS, sentence};

/// Every L2 content the recording leaves out, each as `<count> <what and why>`. A count of 0 is left out.
///
/// The omitted field groups come first, then each kind of value or slot the events cannot carry. `has_raw` says
/// whether a sentence has EEG. `orphans` counts the fixation slots outside any word. `unmeasured_gaze` says that the
/// tracker's rate could not be measured.
pub(super) fn omissions(
  fields: &Fields,
  sentences: usize,
  plan: &Plan<'_>,
  has_raw: &dyn Fn(usize) -> bool,
  orphans: usize,
  unmeasured_gaze: bool,
  precision: Precision,
) -> Vec<Omission> {
  let class = precision.class_name();
  let kept = "kept in L2";
  let mut out = Vec::new();

  for (group, &values) in OMITTED.iter().zip(&fields.omitted) {
    if values > 0 {
      out.push(Omission {
        count: values,
        what: format!("values of {} not lowered: {}; {kept}", group.what, group.reason),
      });
    }
  }

  for (pattern, values) in &fields.unnamed {
    out.push(Omission {
      count: *values,
      what: format!("values of {pattern} not lowered: this adapter version does not read it; {kept}"),
    });
  }

  let no_raw = (0..sentences).filter(|&s| !has_raw(s)).count();

  let no_text = fields.sentences.iter().filter(|s| s.text.is_none()).count();

  let no_words = fields.sentences.iter().filter(|s| !s.word_struct).count();

  let empty_words = fields
    .sentences
    .iter()
    .flat_map(|s| &s.words)
    .filter(|w| w.text.is_none())
    .count();

  let (eeg_other, et_other, et_samples) = (plan.eeg_other, plan.et_other, plan.et.len());

  for (n, what) in [
    (
      no_raw,
      format!(
        "sentences whose rawData is not a 105 x T {class} matrix (a NaN placeholder, say): their sentence events \
         have no EEG extent; the value is kept in L2"
      )
      .as_str(),
    ),
    (
      no_text,
      "sentences whose content is missing, empty or whitespace: their events carry no text",
    ),
    (
      no_words,
      "sentences whose word field is not a struct array: they have no word or fixation events; the value is kept \
       in L2",
    ),
    (
      usize::try_from(fields.fieldless_words).unwrap_or(usize::MAX),
      "word structs without fields: no word events",
    ),
    (
      empty_words,
      "words whose content is missing, empty or whitespace: their word and fixation events carry no word id",
    ),
    (
      eeg_other,
      format!(
        "fixation EEG cells that are not a 105 x T {class} matrix (a NaN placeholder, say): their fixation events \
         have no EEG extent; the value is kept in L2"
      )
      .as_str(),
    ),
    (
      et_other,
      format!(
        "fixation eye-tracking cells that are not a 4 x T {class} matrix: their fixation events have no gaze \
         extent; the value is kept in L2"
      )
      .as_str(),
    ),
    (
      usize::try_from(fields.non_scalar).unwrap_or(usize::MAX),
      "word measure values with more than one element: left NaN; the value is kept in L2",
    ),
    (
      orphans,
      "fixation slots outside any word of the word struct array: no event; kept in L2",
    ),
    (
      if unmeasured_gaze { et_samples } else { 0 },
      "eye-tracking segments: no segment has two samples to measure the tracker's rate from, so no gaze stream; \
       kept in L2",
    ),
  ] {
    if n > 0 {
      out.push(Omission {
        count: n as u64,
        what: what.to_owned(),
      });
    }
  }

  out
}

/// The omissions a double-precision file's lowering adds; none for a single-precision file.
///
/// They are the values it rounds to single and, with a gaze stream, the gaze time values that rounding changes.
/// `gaze` is what rounding the time column loses; `sentence_rows` is the sentence table.
pub(super) fn rounding_omissions(
  sentence_rows: &[[u64; sentence::WIDTH]],
  plan: &Plan<'_>,
  precision: Precision,
  gaze: Option<RoundingLoss>,
) -> Vec<Omission> {
  let mut omissions = Vec::new();
  let (rounded, time_error) = rounded_values(sentence_rows, plan, precision, gaze);

  if rounded > 0 {
    omissions.push(Omission {
      count: rounded,
      what: "IR stream values rounded to nearest single from the double samples of L2 (every lowered EEG value, a \
        prefix slice's head with its slice, and every gaze value): THE-IR streams are f32; the doubles are kept in L2"
        .to_owned(),
    });
  }

  if let Some((times, error)) = time_error.filter(|&(_, error)| error > 0.0) {
    // Named by its power-of-two bound (half the f32 step at the largest time), so recordings at the same magnitude
    // share one omission text and a summary over recordings stays one line per magnitude.
    let error = 2_f64.powf(error.log2().ceil());

    omissions.push(Omission {
      count: times,
      what: format!(
        "gaze time values (ms, the tracker's clock: millions of ms) whose single rounding loses precision: it errs \
         by up to {error} ms (an eye-tracker sample is 2 ms); the doubles are kept in L2"
      ),
    });
  }

  omissions
}

/// How many values the lowering rounds from double to single, and what that does to the gaze times.
///
/// The count is 0 for a single-precision file. Else it is every EEG value the lowering writes and, with a gaze stream,
/// every eye-tracking value. With a gaze stream (`gaze` is what rounding its time column loses), the second value is
/// the time values whose rounding changes them, and the largest change in ms.
fn rounded_values(
  sentence_rows: &[[u64; sentence::WIDTH]],
  plan: &Plan<'_>,
  precision: Precision,
  gaze: Option<RoundingLoss>,
) -> (u64, Option<(u64, f64)>) {
  if precision == Precision::Single {
    return (0, None);
  }

  let buffer_rows: u64 = sentence_rows
    .iter()
    .filter(|r| r[sentence::HAS_RAW] == 1)
    .map(|r| r[sentence::ROWS])
    .sum();

  let eeg_rows = buffer_rows + plan.own_rows + plan.prefix_rows;
  let et_rows = if gaze.is_some() { plan.et_rows } else { 0 };
  let values = eeg_rows * layout::EEG_CHANNELS as u64 + et_rows * ET_CHANNELS as u64;

  (values, gaze.map(|loss| (loss.changed, loss.max_abs)))
}

/// A note on the fixation segments ZuCo stores in a neighbouring sentence's buffer (L2's alignment column); empty
/// when none are.
///
/// A view that pairs a sentence's text with EEG reads it to know which sentences' fixations sit one buffer away.
/// `shifted` is the sentence and alignment of each such segment.
pub(super) fn shifted_note(shifted: &[(i64, i64)]) -> Vec<String> {
  if shifted.is_empty() {
    return Vec::new();
  }

  let sentences: std::collections::BTreeSet<i64> = shifted.iter().map(|&(sentence, _)| sentence).collect();
  let next = shifted.iter().filter(|&&(_, alignment)| alignment == 1).count();
  let list: Vec<String> = sentences.iter().map(i64::to_string).collect();

  vec![format!(
    "{} fixation EEG segments lie in a neighbouring sentence's buffer as ZuCo stores them ({next} in the next one, \
     {} in the previous one), in {} sentences (ordinals {}): each fixation's EEG extent lies in that buffer's span (a \
     prefix slice's head there and its tail in a span of its own), while the sentence event keeps its own buffer, so \
     a view pairing these sentences' text with their own buffer must decide how to treat them",
    shifted.len(),
    shifted.len() - next,
    sentences.len(),
    list.join(", ")
  )]
}

#[cfg(test)]
mod tests {
  use super::*;
  use crate::zuco::layout::segment;

  #[test]
  fn the_shifted_note_counts_each_direction_and_lists_each_sentence_once() {
    let row = |sentence: i64, alignment: i64| {
      let mut row = [layout::NONE; segment::WIDTH];
      row[segment::SENTENCE] = sentence;
      row[segment::ALIGNMENT] = alignment;

      row
    };

    let unshifted = [row(0, 0), row(1, layout::ALIGNMENT_NONE)];

    assert_eq!(shifted_note(&Plan::of(&unshifted).shifted), Vec::<String>::new());

    let rows = [row(7, 1), row(7, 1), row(3, -1), row(4, 0)];
    let note = shifted_note(&Plan::of(&rows).shifted);

    assert_eq!(note.len(), 1);
    assert!(note[0].starts_with("3 fixation EEG segments"), "{}", note[0]);

    assert!(
      note[0].contains("(2 in the next one, 1 in the previous one), in 2 sentences (ordinals 3, 7)"),
      "{}",
      note[0]
    );
  }
}
