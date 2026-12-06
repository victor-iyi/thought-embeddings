//! The windowed model's stated rules, each against the model itself: samples past a window's end and masked slots
//! change nothing, a zero-padded window equals its twin recorded at the values the fit maps to zero, a window's
//! recorded length is an input, readings are encoded on their own and with any batch-mates (in training, up to the
//! word stack's dropout, which is keyed over the slot count), the fallback of a sentence with no fixated word is
//! live, and the word mask follows its rule on every pattern.

use burn::tensor::{Int, Tensor, TensorData};
use the_nn::batch::{FitOp, FitScale, FitTables};
use the_nn::config::ModelConfig;
use the_nn::dropout::{MaskSource, Mode};
use the_nn::model::Model;
use the_nn::windowed::WindowedBatch;

use super::common::{self, RATE_HZ, compute, flags, ints, montage, read, uniform};
use super::{CHANNELS, SLOTS, TEXT_DIM, WINDOW, tiny};

/// The slot counts a reading is padded to in the batch-mate test.
const PADDED: [usize; 3] = [5, 9, 37];

/// The encoder's bound for a reading's vector in two placements, of the largest value.
const SAME: f64 = 1e-6;

/// One reading of the property tests: its sentence's words, which were fixated and how many samples each window
/// recorded, its row id, and the stream its samples are drawn from.
#[derive(Clone, Debug)]
struct Reading {
  /// Per word of the sentence, whether it was fixated.
  fixated: Vec<bool>,
  /// Per word, the samples its window recorded (0 for none).
  recorded: Vec<usize>,
  /// The reading's dropout row id; its windows' ids follow from it.
  key: i32,
  /// The seed of its samples.
  stream: u64,
}

impl Reading {
  /// A reading of `fixated.len()` words, every window recorded in full but the unfixated words'.
  fn new(fixated: &[bool], key: i32, stream: u64) -> Self {
    Self {
      fixated: fixated.to_vec(),
      recorded: fixated.iter().map(|seen| if *seen { WINDOW } else { 0 }).collect(),
      key,
      stream,
    }
  }
}

/// A batch of the property tests as plain values: `[B * L, T, C]` samples and their validity, the slot flags and
/// the dropout ids.
#[derive(Clone, Debug)]
struct Case {
  /// `[B * L, T, C]` raw samples.
  samples: Vec<f64>,
  /// `[B * L, T]`: the recorded samples.
  valid: Vec<bool>,
  /// `[B, L]`: the slots that hold a word.
  slots: Vec<bool>,
  /// `[B, L]`: the slots whose word was fixated.
  fixated: Vec<bool>,
  /// `[B * L]`: each window's dropout id, its reading's id times 100 plus its slot.
  window_keys: Vec<i32>,
  /// `[B]`: the readings' dropout ids.
  keys: Vec<i32>,
  /// Word slots per reading, `L`.
  words: usize,
}

impl Case {
  /// `readings` padded to `words` slots each; a word's samples depend on its reading and slot alone.
  fn new(readings: &[Reading], words: usize) -> Self {
    let size = WINDOW * CHANNELS;
    let mut case = Self {
      samples: vec![0.0; readings.len() * words * size],
      valid: vec![false; readings.len() * words * WINDOW],
      slots: vec![false; readings.len() * words],
      fixated: vec![false; readings.len() * words],
      window_keys: Vec::new(),
      keys: readings.iter().map(|reading| reading.key).collect(),
      words,
    };

    for (row, reading) in readings.iter().enumerate() {
      for slot in 0..words {
        let at = row * words + slot;
        let key = reading.key * 100 + i32::try_from(slot).expect("few slots");

        case.window_keys.push(key);

        let Some(seen) = reading.fixated.get(slot) else {
          continue;
        };
        let recorded = reading.recorded[slot];
        let drawn = common::rounded(&uniform(reading.stream, slot as u64, recorded * CHANNELS, 2.0));

        case.slots[at] = true;
        case.fixated[at] = *seen;
        case.samples[at * size..at * size + recorded * CHANNELS].copy_from_slice(&drawn);
        case.valid[at * WINDOW..at * WINDOW + recorded].fill(true);
      }
    }

    case
  }

  /// The batch on the compute device.
  fn batch(&self) -> WindowedBatch {
    let device = compute().device();
    let rows = self.keys.len();
    let windows = rows * self.words;

    WindowedBatch {
      samples: Tensor::from_data(
        TensorData::new(self.samples.clone(), [windows, WINDOW, CHANNELS]),
        device,
      ),
      valid: flags(self.valid.clone(), [windows, WINDOW], device),
      class: Tensor::<1, Int>::zeros([windows], device),
      window_keys: ints(self.window_keys.clone(), device),
      slots: flags(self.slots.clone(), [rows, self.words], device),
      fixated: flags(self.fixated.clone(), [rows, self.words], device),
      keys: ints(self.keys.clone(), device),
      rows,
      words: self.words,
      update: 4,
      seed: 9,
      masks: MaskSource::Device,
    }
  }

  /// Fills window `slot` of reading `row` with large values, every sample marked recorded when `recorded`.
  fn garbage(&mut self, row: usize, slot: usize, recorded: bool) {
    let at = row * self.words + slot;
    let size = WINDOW * CHANNELS;
    let values = uniform(77, at as u64, size, 1000.0);

    self.samples[at * size..(at + 1) * size].copy_from_slice(&common::rounded(&values));
    self.valid[at * WINDOW..(at + 1) * WINDOW].fill(recorded);
  }
}

/// The small model of the property tests, on the training device as a run builds it.
fn property_model() -> Model {
  Model::build(
    &ModelConfig::Windowed(tiny()),
    &montage(CHANNELS, 2),
    RATE_HZ,
    TEXT_DIM,
    5,
    compute(),
  )
  .expect("the model builds")
}

/// A z-score fit of one class whose shift and scale are far from the identity, every channel good.
fn zscore_tables() -> FitTables {
  let narrow = |values: Vec<f64>| -> Vec<f32> {
    #[expect(clippy::cast_possible_truncation, reason = "fit tables are f32")]
    let narrowed = values.into_iter().map(|value| value as f32).collect();

    narrowed
  };

  FitTables {
    shift: narrow(uniform(31, 0, CHANNELS, 0.7)),
    scale: FitScale::Diagonal(narrow(
      uniform(31, 1, CHANNELS, 0.5).iter().map(|value| 1.0 + value).collect(),
    )),
    good: vec![1; CHANNELS],
    class_group: vec![0],
    class_recording: vec![0],
    channels: CHANNELS,
    clamp: None,
  }
}

/// The vectors `[B, d_e]` of `case` under `fit` in `mode`.
fn vectors(model: &Model, case: &Case, fit: &FitOp, mode: Mode) -> Vec<f64> {
  read(model.encode(&case.batch(), fit, mode))
}

/// Row `row` of a `[rows, TEXT_DIM]` table.
fn row(vectors: &[f64], row: usize) -> &[f64] {
  &vectors[row * TEXT_DIM..(row + 1) * TEXT_DIM]
}

/// The three readings most property tests start from: a sentence of four words whose second was not fixated, one
/// of three words none of which was, and one of five fixated words.
fn three_readings() -> Vec<Reading> {
  let mut first = Reading::new(&[true, false, true, true], 1, 101);
  let mut second = Reading::new(&[false, false, false], 2, 102);

  // A window cut short, and the unfixated sentence's windows recorded all the same.
  first.recorded[2] = 13;
  second.recorded = vec![WINDOW; 3];

  vec![first, second, Reading::new(&[true; 5], 3, 103)]
}

#[test]
fn samples_past_a_windows_end_change_nothing_whatever_they_hold() {
  let model = property_model();
  let fit = common::fit_op(&zscore_tables());
  let case = Case::new(&three_readings(), SLOTS);
  let mut twin = case.clone();

  // Every unrecorded sample of every window holds a large value.
  for (at, recorded) in case.valid.iter().enumerate() {
    if !recorded {
      let value = common::rounded(&uniform(78, at as u64, CHANNELS, 1000.0));

      twin.samples[at * CHANNELS..(at + 1) * CHANNELS].copy_from_slice(&value);
    }
  }

  assert_ne!(twin.samples, case.samples, "the twin holds other samples");
  assert_eq!(
    vectors(&model, &twin, &fit, Mode::Evaluate),
    vectors(&model, &case, &fit, Mode::Evaluate),
    "the same vectors, bit for bit"
  );
}

#[test]
fn a_zero_padded_window_equals_its_twin_whose_extra_samples_fit_to_zero() {
  let model = property_model();
  let tables = zscore_tables();
  let fit = common::fit_op(&tables);
  let case = Case::new(&three_readings(), SLOTS);
  let mut twin = case.clone();

  // Reading 0's third window recorded 13 samples; its twin records the other 8 at each channel's shift, which the
  // fit maps to zero exactly: `(shift - shift) * scale`.
  let at = 2;
  for sample in 13..WINDOW {
    let start = (at * WINDOW + sample) * CHANNELS;

    for channel in 0..CHANNELS {
      twin.samples[start + channel] = f64::from(tables.shift[channel]);
    }

    twin.valid[at * WINDOW + sample] = true;
  }

  assert_eq!(
    vectors(&model, &twin, &fit, Mode::Evaluate),
    vectors(&model, &case, &fit, Mode::Evaluate),
    "the same vectors, bit for bit: nothing masks time"
  );
}

#[test]
fn a_shorter_recorded_window_gives_another_vector() {
  let model = property_model();
  let fit = common::fit_op(&zscore_tables());
  let case = Case::new(&three_readings(), SLOTS);
  let mut shorter = case.clone();

  // Reading 2's first window cut from 21 recorded samples to 15.
  let at = 2 * SLOTS;
  for sample in 15..WINDOW {
    shorter.samples[(at * WINDOW + sample) * CHANNELS..(at * WINDOW + sample + 1) * CHANNELS].fill(0.0);
    shorter.valid[at * WINDOW + sample] = false;
  }

  let base = vectors(&model, &case, &fit, Mode::Evaluate);
  let cut = vectors(&model, &shorter, &fit, Mode::Evaluate);

  assert_ne!(row(&cut, 2), row(&base, 2), "the epoch's length is an input");
  assert_eq!(row(&cut, 0), row(&base, 0), "the other readings keep their vectors");
}

#[test]
fn an_unfixated_slot_of_a_sentence_with_a_fixated_word_changes_nothing() {
  let model = property_model();
  let fit = common::fit_op(&zscore_tables());
  let case = Case::new(&three_readings(), SLOTS);
  let mut twin = case.clone();

  twin.garbage(0, 1, true);

  assert_eq!(
    row(&vectors(&model, &twin, &fit, Mode::Evaluate), 0),
    row(&vectors(&model, &case, &fit, Mode::Evaluate), 0),
    "the same vector, bit for bit"
  );
}

#[test]
fn a_slot_past_the_sentences_end_changes_nothing() {
  let model = property_model();
  let fit = common::fit_op(&zscore_tables());
  let case = Case::new(&three_readings(), SLOTS);
  let mut twin = case.clone();

  twin.garbage(0, 4, true);
  twin.garbage(1, 3, true);

  let (got, want) = (
    vectors(&model, &twin, &fit, Mode::Evaluate),
    vectors(&model, &case, &fit, Mode::Evaluate),
  );

  assert_eq!(row(&got, 0), row(&want, 0), "the same vector, bit for bit");
  assert_eq!(row(&got, 1), row(&want, 1), "the same vector, bit for bit");
}

#[test]
fn each_reading_is_encoded_on_its_own() {
  let model = property_model();
  let fit = common::fit_op(&zscore_tables());
  let case = Case::new(&three_readings(), SLOTS);
  let mut twin = case.clone();

  for slot in 0..SLOTS {
    twin.garbage(1, slot, true);
  }

  let (got, want) = (
    vectors(&model, &twin, &fit, Mode::Evaluate),
    vectors(&model, &case, &fit, Mode::Evaluate),
  );

  assert_eq!(row(&got, 0), row(&want, 0), "reading 0, bit for bit");
  assert_eq!(row(&got, 2), row(&want, 2), "reading 2, bit for bit");
  assert_ne!(row(&got, 1), row(&want, 1), "reading 1 itself changed");
}

/// Prints and checks that `got` is `want` within `bound` of the largest value.
fn same(what: &str, got: &[f64], want: &[f64], bound: f64) -> f64 {
  let gap = common::relative(got, want);
  println!("{what}: relative difference {gap:e}");

  assert!(
    got.iter().all(|value| value.is_finite()),
    "{what}: a value that is not finite"
  );
  assert!(gap < bound, "{what}: relative difference {gap} is not below {bound}");

  gap
}

#[test]
fn a_reading_gives_the_same_vector_with_any_batch_mates_and_slot_counts() {
  // The largest differences seen were 1.4e-7 (evaluate, among batch-mates; 0 alone at 9 or 37 slots against 5) and
  // 2.0e-7 (train, among batch-mates at one slot count) of the largest value, f32 rounding as the encoder's test of
  // the same promise sees. Between slot counts in training the vector moved by 0.62 to 0.63 of the
  // largest value: the word stack draws its attention-weight dropout over `L`.
  let model = property_model();
  let fit = common::fit_op(&zscore_tables());
  let reading = Reading::new(&[true, false, true], 7, 104);
  let mates = [
    Reading::new(&[true, true], 50, 105),
    Reading::new(&[false, true, true, true, true, true, true, true, true], 51, 106),
  ];

  // (slots, the batch's readings): alone and among mates, at 5, 9 and 37 slots.
  let batches: Vec<(usize, Vec<Reading>, usize)> = PADDED
    .iter()
    .flat_map(|slots| {
      let among = if *slots == 5 {
        vec![mates[0].clone(), reading.clone()]
      } else {
        vec![mates[0].clone(), reading.clone(), mates[1].clone()]
      };

      [(*slots, vec![reading.clone()], 0), (*slots, among, 1)]
    })
    .collect();

  for mode in [Mode::Evaluate, Mode::Train] {
    let mut by_slots: Vec<(usize, Vec<f64>)> = Vec::new();

    for (slots, readings, at) in &batches {
      let got = row(&vectors(&model, &Case::new(readings, *slots), &fit, mode), *at).to_vec();
      let what = format!("{mode:?}, among {} at {slots} slots", readings.len());

      match by_slots.iter().find(|(count, _)| count == slots) {
        Some((_, first)) => {
          same(&what, &got, first, SAME);
        }
        None => by_slots.push((*slots, got)),
      }
    }

    let alone = &by_slots[0].1;

    for (slots, got) in &by_slots[1..] {
      let gap = common::relative(got, alone);
      println!("{mode:?}, {slots} slots against 5: relative difference {gap:e}");

      if mode == Mode::Evaluate {
        assert!(gap < SAME, "{mode:?}: {slots} slots against 5 differ by {gap}");
      } else {
        assert!(
          gap > SAME,
          "{mode:?}: the word stack's dropout is keyed over the slot count, yet {gap}"
        );
      }
    }
  }

  // In training, garbage in a masked slot changes nothing: an unfixated word's window and a slot past the end.
  let case = Case::new(&[reading], 5);
  let mut twin = case.clone();

  twin.garbage(0, 1, true);
  twin.garbage(0, 4, true);

  assert_eq!(
    vectors(&model, &twin, &fit, Mode::Train),
    vectors(&model, &case, &fit, Mode::Train),
    "training, bit for bit"
  );
}

#[test]
fn in_a_sentence_with_no_fixated_word_every_word_reaches_the_vector() {
  let model = property_model();
  let fit = common::fit_op(&zscore_tables());
  let case = Case::new(&three_readings(), SLOTS);
  let base = vectors(&model, &case, &fit, Mode::Evaluate);

  for slot in 0..3 {
    let mut twin = case.clone();

    twin.garbage(1, slot, true);

    assert_ne!(
      row(&vectors(&model, &twin, &fit, Mode::Evaluate), 1),
      row(&base, 1),
      "word {slot} of the unfixated sentence reaches its vector"
    );
  }
}

#[test]
fn the_word_mask_follows_its_rule_on_every_pattern() {
  // Every sentence length 0 to 4 in 4 slots, under each of the 16 fixation patterns, one reading each.
  let words = 4;
  let mut slots = Vec::new();
  let mut fixated = Vec::new();

  for length in 0..=words {
    for pattern in 0..16_u32 {
      for slot in 0..words {
        slots.push(slot < length);
        fixated.push(pattern >> slot & 1 == 1);
      }
    }
  }

  let rows = slots.len() / words;
  let mut want = Vec::with_capacity(slots.len());

  for reading in 0..rows {
    let range = reading * words..(reading + 1) * words;
    let any = range.clone().any(|at| slots[at] && fixated[at]);

    for at in range {
      want.push(if any { slots[at] && fixated[at] } else { slots[at] });
    }
  }

  let case = Case {
    samples: vec![0.0; rows * words * WINDOW * CHANNELS],
    valid: vec![false; rows * words * WINDOW],
    slots,
    fixated,
    window_keys: (0..i32::try_from(rows * words).expect("few")).collect(),
    keys: (0..i32::try_from(rows).expect("few")).collect(),
    words,
  };
  let got: Vec<bool> = case.batch().word_mask().into_data().try_to_vec().expect("bool data");

  assert_eq!(got, want);
}
