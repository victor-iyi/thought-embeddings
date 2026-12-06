//! What a source value holds, read the way the lowering must have read it, and the check of a recording against it.

use std::collections::BTreeMap;

use the_adapter::mat::{Data, Struct, Value};
use the_ir::layout::{NO_TEXT, event, event_text, extent};
use the_ir::{ContentId, EventKind, Recording, normalize};

/// Field `name` of element `element` of the struct array `s`, if it has that field.
pub fn field<'a>(s: &'a Struct, element: usize, name: &str) -> Option<&'a Value> {
  let index = s.fields.iter().position(|f| f == name)?;
  s.values.get(element * s.fields.len() + index)
}

/// `value` as a struct array, if it is one.
pub fn as_struct(value: &Value) -> Option<&Struct> {
  match value {
    Value::Struct(s) => Some(s),
    _ => None,
  }
}

/// The bits of the `f32` samples THE-IR must hold for a `channels x T` sample matrix, time-major (the column-major
/// MAT data as it is): a single matrix's own, a double matrix's rounded to nearest; `None` for anything else.
pub fn singles(value: Option<&Value>, channels: u32) -> Option<Vec<u32>> {
  match value? {
    Value::Numeric(n) if n.dims.len() == 2 && n.dims[0] == channels => match &n.real {
      Data::F32(data) if !data.is_empty() => Some(bits(data)),
      #[expect(clippy::cast_possible_truncation, reason = "the rounding under test")]
      Data::F64(data) if !data.is_empty() => Some(data.iter().map(|&v| (v as f32).to_bits()).collect()),
      _ => None,
    },
    _ => None,
  }
}

/// Item `index` of the cell `value`, if `value` is a cell that long.
pub fn cell_item(value: Option<&Value>, index: usize) -> Option<&Value> {
  match value? {
    Value::Cell(c) => c.items.get(index),
    _ => None,
  }
}

/// The feature value THE-IR must hold for a word measure: a `1 x 1` double as `f32`, NaN for anything else.
pub fn scalar(value: Option<&Value>) -> f32 {
  match value {
    Some(Value::Numeric(n)) if n.dims.iter().all(|&d| d == 1) => match &n.real {
      #[expect(clippy::cast_possible_truncation, reason = "features are f32")]
      Data::F64(data) => data[0] as f32,
      _ => f32::NAN,
    },
    _ => f32::NAN,
  }
}

/// The text of a char `value` when it is a stimulus: not empty or whitespace once normalised.
pub fn content(value: Option<&Value>) -> Option<String> {
  match value? {
    Value::Char(c) => Some(c.text()).filter(|t| !normalize(t).is_empty()),
    _ => None,
  }
}

/// A table value as an index; it must not be negative.
pub fn idx(value: i64) -> usize {
  usize::try_from(value).unwrap()
}

/// The bits of each sample, so NaNs compare equal to themselves.
pub fn bits(samples: &[f32]) -> Vec<u32> {
  samples.iter().map(|v| v.to_bits()).collect()
}

/// Checks one recording against the MAT value it was lowered from, bit for bit.
pub fn check_against_source(recording: &Recording, value: &Value) {
  let sentences = as_struct(value).unwrap();
  let events = recording.events().unwrap();
  let texts = recording.event_texts().unwrap();
  let eeg = recording.stream_index("eeg").unwrap();
  let gaze = recording.stream_index("gaze").unwrap();
  // An event's extents in one stream, in table order (a prefix slice's head, then its tail), read end to end.
  let mut extents: BTreeMap<(usize, usize), Vec<[i64; extent::WIDTH]>> = BTreeMap::new();

  for row in recording.extents().unwrap() {
    let key = (idx(row[extent::EVENT]), idx(row[extent::STREAM]));
    extents.entry(key).or_default().push(*row);
  }

  let samples = |event: usize, stream: usize| {
    extents.get(&(event, stream)).map(|rows| {
      rows
        .iter()
        .flat_map(|row| bits(recording.extent_samples(row).unwrap()))
        .collect::<Vec<_>>()
    })
  };

  let text_of = |id: u64| (id != NO_TEXT).then(|| recording.texts().get(ContentId(id)).unwrap().1.to_owned());
  let features = recording.features().unwrap().unwrap();
  let names: Vec<&str> = recording.meta().features.iter().map(|f| f.name.as_str()).collect();

  assert_eq!(
    names,
    ["nFixations", "FFD"],
    "the measures the schema has, in declaration order"
  );

  let (mut seen_sentences, mut seen_fixations) = (0, 0);

  for (row, (event_row, ids)) in events.iter().zip(texts).enumerate() {
    let kind = EventKind::from_code(event_row[event::KIND]).unwrap();
    let parent = usize::try_from(event_row[event::PARENT]).ok();

    // The sentence index: the event's own ordinal, or its ancestors'.
    let sentence_of = |mut row: usize| loop {
      if events[row][event::KIND] == EventKind::Sentence.code() {
        break idx(events[row][event::ORDINAL]);
      }

      row = idx(events[row][event::PARENT]);
    };

    let s = sentence_of(row);
    assert_eq!(text_of(ids[event_text::TEXT]), content(field(sentences, s, "content")));

    match kind {
      EventKind::Sentence => {
        seen_sentences += 1;

        let raw = singles(field(sentences, s, "rawData"), 105);
        assert_eq!(samples(row, eeg), raw, "sentence {s}");
      }
      EventKind::Word => {
        let w = idx(event_row[event::WORD_INDEX]);
        let words = as_struct(field(sentences, s, "word").unwrap()).unwrap();

        assert_eq!(text_of(ids[event_text::WORD]), content(field(words, w, "content")));

        let values = &features[row * 2..row * 2 + 2];
        let expected = [scalar(field(words, w, "nFixations")), scalar(field(words, w, "FFD"))];

        assert_eq!(bits(values), bits(&expected), "measures of sentence {s} word {w}");
      }
      EventKind::Fixation => {
        seen_fixations += 1;

        let (w, c) = (idx(event_row[event::WORD_INDEX]), idx(event_row[event::ORDINAL]));
        assert_eq!(events[parent.unwrap()][event::KIND], EventKind::Word.code());

        let words = as_struct(field(sentences, s, "word").unwrap()).unwrap();
        assert_eq!(text_of(ids[event_text::WORD]), content(field(words, w, "content")));

        let eeg_cell = singles(cell_item(field(words, w, "rawEEG"), c), 105);
        assert_eq!(samples(row, eeg), eeg_cell, "EEG of sentence {s} word {w} cell {c}");

        let et_cell = singles(cell_item(field(words, w, "rawET"), c), 4);
        assert_eq!(samples(row, gaze), et_cell, "gaze of sentence {s} word {w} cell {c}");
      }
      EventKind::WordOnset | EventKind::Trial => panic!("ZuCo has no {kind:?} events"),
    }
  }

  assert_eq!(seen_sentences, 6);
  assert_eq!(seen_fixations, 11, "every fixation slot of every word, EEG or not");
}
