//! The loss in both forms against the oracle, a near-duplicate is never a negative, and short bands are counted.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

use std::error::Error;
use std::sync::Arc;

use burn::module::{Module, Param};
use burn::tensor::{Tensor, TensorData};
use serde::de::DeserializeOwned;
use the_kernels::oracle;
use the_store::Store;
use the_train::feed::{Feed, FeedMode, FeedOptions, FeedSource, MaskSource, StepPlan};
use the_train::guard::TrainFrame;
use the_train::objective::{Objective, StepMasks, Terms};
use the_train::optim::{Stepper, ring};
use the_train::parts::{DSiglip, InfoNce, LengthBands, LossPart, OptimPart, SamplerPart, SchedulePart};
use the_train::sampler::sampler;
use the_train::testing::flex_compute;
use the_view::{Epoch, Policy, Protocol, Signal, Split, UNSET, View, testing};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// The width of the vectors in the hand-made batches.
const DIM: usize = 8;

/// The largest difference allowed between a device loss (f32) and the oracle (f64). The random cases below measure
/// at most 8.1e-7 here (the oracle test prints it); the bound leaves room for another machine's float order.
const TOLERANCE: f64 = 1e-5;

/// A counter-based generator: the same draws for the same seed.
struct Draws(u64);

impl Draws {
  /// The next 64 random bits.
  fn next(&mut self) -> u64 {
    self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);

    let mut z = self.0;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);

    z ^ (z >> 31)
  }

  /// A value in `0..n`.
  fn below(&mut self, n: usize) -> usize {
    usize::try_from(self.next() % n as u64).expect("a small count")
  }

  /// `n` values in `[-1, 1)`, rounded to f32.
  fn floats(&mut self, n: usize) -> Vec<f32> {
    (0..n)
      .map(|_| {
        #[expect(clippy::cast_precision_loss, reason = "24 bits convert to f32 exactly")]
        let unit = (self.next() >> 40) as f32 / 16_777_216.0;

        2.0 * unit - 1.0
      })
      .collect()
  }
}

/// `rows` rows of `DIM` values scaled to unit length, rounded to f32.
fn unit_rows(values: &[f32]) -> Vec<f32> {
  values
    .as_chunks::<DIM>()
    .0
    .iter()
    .flat_map(|row| {
      let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();

      row.iter().map(move |v| v / norm)
    })
    .collect()
}

/// A float tensor's values, widened.
fn read<const D: usize>(tensor: Tensor<D>) -> Result<Vec<f64>> {
  let values: Vec<f32> = tensor
    .into_data()
    .convert::<f32>()
    .try_to_vec()
    .map_err(|e| format!("{e:?}"))?;

  Ok(values.into_iter().map(f64::from).collect())
}

/// A one-element tensor's value.
fn scalar(tensor: &Tensor<1>) -> Result<f64> {
  Ok(read(tensor.clone())?[0])
}

/// `values` as a `[rows, DIM]` tensor on the run's device.
fn matrix(values: &[f32]) -> Tensor<2> {
  Tensor::from_data(
    TensorData::new(values.to_vec(), [values.len() / DIM, DIM]),
    flex_compute().expect("Flex resolves").device(),
  )
}

/// The default InfoNCE objective, with `temperature` in place of the default when given.
fn objective(temperature: Option<f64>) -> Result<Objective> {
  let mut loss = InfoNce::default();

  if let Some(temperature) = temperature {
    loss.temperature = temperature;
  }

  Ok(Objective::new(&LossPart::InfoNce(loss), flex_compute()?)?)
}

/// A random step plan: two to six texts, one to four readers each, up to two padding rows, in a shuffled order.
/// Candidacy depends on the texts alone (a band class per text and near-duplicate pairs), as the planner draws it.
fn random_plan(draws: &mut Draws) -> StepPlan {
  let texts = 2 + draws.below(5);
  let readers: Vec<usize> = (0..texts).map(|_| 1 + draws.below(4)).collect();
  let class: Vec<usize> = (0..texts).map(|_| draws.below(2)).collect();
  let near: Vec<bool> = (0..texts * texts)
    .map(|at| {
      let (a, b) = (at / texts, at % texts);

      a < b && class[a] == class[b] && draws.below(5) == 0
    })
    .collect();
  let near = |a: usize, b: usize| near[a.min(b) * texts + a.max(b)];

  let mut rows: Vec<Option<usize>> = (0..texts)
    .flat_map(|text| std::iter::repeat_n(Some(text), readers[text]))
    .collect();
  rows.extend(std::iter::repeat_n(None, draws.below(3)));

  for at in (1..rows.len()).rev() {
    rows.swap(at, draws.below(at + 1));
  }

  let mut plan = StepPlan::default();

  for (reading, row) in rows.iter().enumerate() {
    let Some(own) = *row else {
      plan.units.push(UNSET);
      plan.column.push(UNSET);
      plan.text.push(UNSET);
      plan.candidate.extend(std::iter::repeat_n(0, texts));
      plan.count.extend(std::iter::repeat_n(0, texts));
      continue;
    };

    plan.units.push(u32::try_from(reading).expect("few rows"));
    plan.column.push(u32::try_from(own).expect("few texts"));
    plan.text.push(u32::try_from(100 + own).expect("few texts"));

    for text in 0..texts {
      let kept = text == own || (class[text] == class[own] && !near(own, text));

      plan.candidate.push(u8::from(kept));
      plan.count.push(if kept {
        u16::try_from(readers[text]).expect("few readers")
      } else {
        0
      });
    }
  }

  plan
}

/// The oracle's inputs for a plan: the `[B, U]` masks as the oracle takes them (padding rows at column 0 with no
/// count), and the `[B, B]` positive and candidate masks.
struct OracleMasks {
  /// `[B]`.
  column: Vec<u32>,
  /// `[B, U]`.
  candidate: Vec<bool>,
  /// `[B, U]`.
  count: Vec<u16>,
  /// `[B, B]`.
  positive: Vec<bool>,
  /// `[B, B]`.
  pairs: Vec<bool>,
}

/// The oracle's view of `plan`.
fn oracle_masks(plan: &StepPlan) -> OracleMasks {
  let (rows, texts) = (plan.rows(), plan.texts());
  let real = |i: usize| plan.column[i] != UNSET;
  let column = |i: usize| plan.column[i] as usize;

  let mut positive = vec![false; rows * rows];
  let mut pairs = vec![false; rows * rows];

  for i in (0..rows).filter(|&i| real(i)) {
    for j in (0..rows).filter(|&j| real(j)) {
      positive[i * rows + j] = column(i) == column(j);
      pairs[i * rows + j] = plan.candidate[i * texts + column(j)] != 0;
    }
  }

  OracleMasks {
    column: plan.column.iter().map(|&c| if c == UNSET { 0 } else { c }).collect(),
    candidate: plan.candidate.iter().map(|&flag| flag != 0).collect(),
    count: plan.count.clone(),
    positive,
    pairs,
  }
}

/// `z`'s rows scaled to unit length in f64.
fn normalised(z: &[f32]) -> Vec<f64> {
  z.as_chunks::<DIM>()
    .0
    .iter()
    .flat_map(|row| {
      let row: Vec<f64> = row.iter().map(|&v| f64::from(v)).collect();
      let norm = row.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);

      row.into_iter().map(move |v| v / norm)
    })
    .collect()
}

/// The device terms of `z` against `texts` under `plan`.
fn terms(objective: &Objective, z: &[f32], texts: &[f32], plan: &StepPlan) -> Result<Terms> {
  let masks = StepMasks::new(plan, flex_compute()?.device())?;

  Ok(objective.forward(matrix(z), matrix(texts), &masks))
}

#[test]
fn the_loss_equals_the_oracle_in_both_forms_and_the_variance_terms_too() -> Result<()> {
  let objective = objective(None)?;
  let mut draws = Draws(21);
  let mut worst: [f64; 3] = [0.0; 3];

  for _ in 0..40 {
    let plan = random_plan(&mut draws);
    let (rows, texts) = (plan.rows(), plan.texts());
    let z = draws.floats(rows * DIM);
    let t = unit_rows(&draws.floats(texts * DIM));
    let terms = terms(&objective, &z, &t, &plan)?;

    let scale = scalar(&terms.scale)?;
    let unique_t: Vec<f64> = t.iter().map(|&v| f64::from(v)).collect();
    let repeated_t: Vec<f64> = plan
      .column
      .iter()
      .flat_map(|&c| (0..DIM).map(move |d| (c, d)))
      .map(|(c, d)| {
        if c == UNSET {
          0.0
        } else {
          unique_t[c as usize * DIM + d]
        }
      })
      .collect();
    let masks = oracle_masks(&plan);
    let zn = normalised(&z);

    let unique = oracle::info_nce_unique(
      &zn,
      &unique_t,
      DIM,
      scale,
      &masks.column,
      &masks.candidate,
      &masks.count,
    );
    let full = oracle::info_nce(&zn, &repeated_t, DIM, scale, &masks.positive, &masks.pairs);

    let real: Vec<f64> = (0..rows)
      .filter(|&i| plan.column[i] != UNSET)
      .flat_map(|i| z[i * DIM..(i + 1) * DIM].iter().map(|&v| f64::from(v)))
      .collect();
    let (var, cov) = oracle::vicreg(&real, DIM);

    let contrastive = f64::midpoint(scalar(&terms.e2t)?, scalar(&terms.t2e)?);
    let total = contrastive + var + cov;

    for (at, error) in [
      (contrastive - unique).abs(),
      (contrastive - full).abs(),
      (scalar(&terms.var)? - var).abs().max((scalar(&terms.cov)? - cov).abs()),
    ]
    .into_iter()
    .enumerate()
    {
      worst[at] = worst[at].max(error);
    }

    assert!(
      (unique - full).abs() < 1e-12,
      "the oracle's two forms agree: {unique} {full}"
    );
    assert!(
      (scalar(&terms.total)? - total).abs() < TOLERANCE,
      "the total is the sum of its terms"
    );
  }

  println!(
    "largest |device - oracle|: unique form {:.3e}, [B, B] form {:.3e}, variance and covariance {:.3e}",
    worst[0], worst[1], worst[2]
  );
  assert!(
    worst.iter().all(|&error| error < TOLERANCE),
    "within {TOLERANCE}: {worst:?}"
  );

  Ok(())
}

#[test]
fn a_text_read_under_two_tasks_with_candidates_one_way_only_scores_the_same_in_both_forms() -> Result<()> {
  // Text 0 is read under two tasks: reading 0 shares a task with text 1's reader, reading 1 does not. So reading 1
  // keeps text 1 out of its candidates while text 1's reader keeps text 0: the relation holds one way only. The
  // text-to-EEG direction reads the candidate mask by column in both forms, so they still agree.
  let mut plan = StepPlan::default();

  for (reading, (column, candidate, count)) in
    [(0_u32, [1_u8, 1], [2_u16, 1]), (0, [1, 0], [2, 0]), (1, [1, 1], [2, 1])]
      .into_iter()
      .enumerate()
  {
    plan.units.push(u32::try_from(reading)?);
    plan.column.push(column);
    plan.text.push(100 + column);
    plan.candidate.extend(candidate);
    plan.count.extend(count);
  }

  let objective = objective(None)?;
  let mut draws = Draws(9);
  let z = draws.floats(plan.rows() * DIM);
  let t = unit_rows(&draws.floats(plan.texts() * DIM));
  let terms = terms(&objective, &z, &t, &plan)?;
  let scale = scalar(&terms.scale)?;

  let zn = normalised(&z);
  let unique_t: Vec<f64> = t.iter().map(|&v| f64::from(v)).collect();
  let repeated_t: Vec<f64> = plan
    .column
    .iter()
    .flat_map(|&c| unique_t[c as usize * DIM..(c as usize + 1) * DIM].to_vec())
    .collect();
  let masks = oracle_masks(&plan);

  let unique = oracle::info_nce_unique(
    &zn,
    &unique_t,
    DIM,
    scale,
    &masks.column,
    &masks.candidate,
    &masks.count,
  );
  let full = oracle::info_nce(&zn, &repeated_t, DIM, scale, &masks.positive, &masks.pairs);
  let device = f64::midpoint(scalar(&terms.e2t)?, scalar(&terms.t2e)?);

  assert!(
    (unique - full).abs() < 1e-12,
    "the oracle's two forms agree: {unique} {full}"
  );
  assert!(
    (device - full).abs() < TOLERANCE,
    "the device loss equals them: {device} {full}"
  );

  Ok(())
}

/// D-SigLIP's loss in f64, written out: every kept pair of a real row, its own text positive and every other
/// negative, `-sum log sigmoid(sign (s cos + b)) / anchors`.
fn siglip_oracle(zn: &[f64], texts: &[f64], plan: &StepPlan, (scale, bias): (f64, f64)) -> f64 {
  let (rows, count) = (plan.rows(), plan.texts());
  let mut sum = 0.0;
  let mut anchors = 0.0;

  for i in (0..rows).filter(|&i| plan.column[i] != UNSET) {
    anchors += 1.0;

    for u in 0..count {
      let own = plan.column[i] as usize == u;

      if !own && plan.candidate[i * count + u] == 0 {
        continue;
      }

      let cos: f64 = (0..DIM).map(|d| zn[i * DIM + d] * texts[u * DIM + d]).sum();
      let logit = scale * cos + bias;
      let signed = if own { logit } else { -logit };

      sum += -(1.0 + (-signed).exp()).ln();
    }
  }

  -sum / anchors
}

#[test]
fn the_sigmoid_loss_equals_its_oracle_and_is_the_whole_total() -> Result<()> {
  let loss = DSiglip::default();
  let objective = Objective::new(&LossPart::DSiglip(loss.clone()), flex_compute()?)?;
  let mut draws = Draws(33);
  let mut worst: f64 = 0.0;

  for _ in 0..40 {
    let plan = random_plan(&mut draws);
    let z = draws.floats(plan.rows() * DIM);
    let t = unit_rows(&draws.floats(plan.texts() * DIM));
    let terms = terms(&objective, &z, &t, &plan)?;

    let scale = scalar(&terms.scale)?;
    let texts: Vec<f64> = t.iter().map(|&v| f64::from(v)).collect();
    let want = siglip_oracle(&normalised(&z), &texts, &plan, (scale, loss.bias));

    worst = worst.max((scalar(&terms.e2t)? - want).abs());

    assert_eq!(scalar(&terms.t2e)?, 0.0, "the sigmoid loss has one direction");
    assert_eq!(
      scalar(&terms.total)?.to_bits(),
      scalar(&terms.e2t)?.to_bits(),
      "with no variance terms the total is the sigmoid loss itself, not half of it"
    );
  }

  println!("largest |device - oracle| of the sigmoid loss: {worst:.3e}");
  assert!(worst < TOLERANCE, "within {TOLERANCE}: {worst}");

  Ok(())
}

#[test]
fn a_padding_row_takes_no_part_in_the_loss() -> Result<()> {
  let objective = objective(None)?;
  let mut draws = Draws(5);
  let plan = loop {
    let plan = random_plan(&mut draws);

    if plan.column.contains(&UNSET) {
      break plan;
    }
  };
  let padding = plan.column.iter().position(|&c| c == UNSET).ok_or("a padding row")?;

  let z = draws.floats(plan.rows() * DIM);
  let t = unit_rows(&draws.floats(plan.texts() * DIM));
  let mut moved = z.clone();
  moved[padding * DIM..(padding + 1) * DIM].fill(7.5);

  let before = scalar(&terms(&objective, &z, &t, &plan)?.total)?;
  let after = scalar(&terms(&objective, &moved, &t, &plan)?.total)?;

  assert_eq!(
    before.to_bits(),
    after.to_bits(),
    "a padding row's vector changes nothing"
  );

  Ok(())
}

#[test]
fn the_scale_starts_at_one_over_the_temperature_and_stops_at_its_largest() -> Result<()> {
  let start = scalar(&objective(Some(0.07))?.scale())?;
  let capped = objective(Some(0.001))?;

  assert!((start - 1.0 / 0.07).abs() < 1e-5, "exp(ln(1 / 0.07)) in f32: {start}");
  assert_eq!(
    scalar(&capped.scale())?,
    100.0,
    "1 / 0.001 is capped at the largest scale"
  );

  Ok(())
}

/// A batch of real readings from the feed: two whose sentences are near-duplicates, and one of a third sentence, all
/// of one task. Returns its plan.
fn near_duplicate_plan() -> Result<(tempfile::TempDir, Arc<StepPlan>)> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path())?;
  testing::cap_readers(&store, "data")?;

  let view = View::open(&store, "data")?;
  let stream = view.stream(kind("neural")?)?.to_owned();
  let epochs = view.epochs(&Epoch::new(kind("sentence")?, stream).policy(Policy::Largest))?;
  let masks = view.masks(&epochs, kind("sentence")?)?;
  let splits = view.splits(&Split::new(Protocol::Loso, kind("sentence")?))?;
  let frame = view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?;
  let train = Arc::new(TrainFrame::new(frame, &splits)?);

  let part = SamplerPart::LengthBands(LengthBands {
    batch: 8,
    readers: 2,
    jitter: 1.0,
  });
  let options = FeedOptions {
    mode: FeedMode::Stream,
    threads: 2,
    prefetch: 1,
    masks: MaskSource::Device,
    ..FeedOptions::default()
  };
  let mut feed = Feed::start(
    FeedSource::new(Arc::clone(&train), None)?,
    sampler(&train, &part, 42)?,
    (0, 0),
    &options,
    flex_compute()?,
  )?;

  let infos: Vec<_> = train
    .train()
    .iter()
    .filter_map(|&unit| Some((unit, train.unit(unit)?)))
    .collect();
  let (a, b) = infos
    .iter()
    .flat_map(|x| infos.iter().map(move |y| (x, y)))
    .find(|(x, y)| x.1.task == y.1.task && train.near(x.1.stimulus, y.1.stimulus))
    .ok_or("the fixture has near-duplicate training readings")?;
  let c = infos
    .iter()
    .find(|z| z.1.task == a.1.task && z.1.stimulus != a.1.stimulus && z.1.stimulus != b.1.stimulus)
    .ok_or("a third sentence")?;

  let (_, plan) = feed.batch_of(&[a.0, b.0, c.0])?;

  Ok((root, plan))
}

/// The IR's value named `name` (an event or stream kind): this crate reaches the IR through the view.
fn kind<K: DeserializeOwned>(name: &str) -> Result<K> {
  Ok(serde_json::from_value(serde_json::Value::String(name.to_owned()))?)
}

/// The gradient of the total loss with respect to `z`, as f64.
fn gradient_of_z(objective: &Objective, z: &[f32], texts: &[f32], plan: &StepPlan) -> Result<Vec<f64>> {
  let masks = StepMasks::new(plan, flex_compute()?.device())?;
  let leaf = matrix(z).autodiff().require_grad();
  let terms = objective.forward(leaf.clone(), matrix(texts), &masks);
  let grads = terms.total.backward();

  read(leaf.grad(&grads).ok_or("z has a gradient")?)
}

#[test]
fn a_near_duplicate_is_never_a_negative() -> Result<()> {
  let (_root, plan) = near_duplicate_plan()?;
  let objective = objective(None)?;
  let mut draws = Draws(9);
  let z = draws.floats(3 * DIM);
  let t = unit_rows(&draws.floats(3 * DIM));
  let column = |reading: usize| plan.column[reading] as usize;

  // Moving the near-duplicate's text vector leaves the anchor's gradient exactly as it was: its logit is masked in
  // both directions. Moving a true negative's text changes it.
  let anchor = gradient_of_z(&objective, &z, &t, &plan)?;
  let moved = |reading: usize| -> Result<Vec<f64>> {
    let mut texts = t.clone();
    let at = column(reading) * DIM;
    texts[at..at + DIM].copy_from_slice(&unit_rows(&draws_row(reading))[..]);

    gradient_of_z(&objective, &z, &texts, &plan)
  };
  let near = moved(1)?;
  let negative = moved(2)?;
  let difference = |other: &[f64]| (0..DIM).map(|d| (anchor[d] - other[d]).abs()).fold(0.0, f64::max);

  assert_eq!(difference(&near), 0.0, "the near-duplicate does not reach the anchor");
  assert!(
    difference(&negative) > 1e-4,
    "a true negative does: {}",
    difference(&negative)
  );

  // And the loss is the oracle's on the plan's masks, which differs from the loss with the pair let back in.
  let terms = terms(&objective, &z, &t, &plan)?;
  let masks = oracle_masks(&plan);
  let zn = normalised(&z);
  let tt: Vec<f64> = t.iter().map(|&v| f64::from(v)).collect();
  let scale = scalar(&terms.scale)?;
  let want = oracle::info_nce_unique(&zn, &tt, DIM, scale, &masks.column, &masks.candidate, &masks.count);
  let widened: Vec<bool> = vec![true; masks.candidate.len()];
  let counts: Vec<u16> = vec![1; masks.count.len()];
  let wrong = oracle::info_nce_unique(&zn, &tt, DIM, scale, &masks.column, &widened, &counts);
  let got = f64::midpoint(scalar(&terms.e2t)?, scalar(&terms.t2e)?);

  assert!((got - want).abs() < TOLERANCE, "{got} against the oracle's {want}");
  assert!((got - wrong).abs() > 1e-3, "letting the pair back in changes the loss");

  Ok(())
}

/// A text vector unlike any the generator gave, for row `reading`.
fn draws_row(reading: usize) -> Vec<f32> {
  Draws(1000 + reading as u64).floats(DIM)
}

/// A module of one parameter, `z`: a stand-in for an encoder whose output is its weight.
#[derive(Module, Debug)]
struct Vectors {
  /// `[B, DIM]`.
  z: Param<Tensor<2>>,
}

#[test]
fn a_short_band_is_counted_not_widened() -> Result<()> {
  let (_root, plan) = near_duplicate_plan()?;
  let objective = objective(None)?;
  let mut draws = Draws(13);
  let z = draws.floats(3 * DIM);
  let t = unit_rows(&draws.floats(3 * DIM));

  // Three readings hold at most three candidates, below the default fewest of 8: every anchor is short.
  let masks = StepMasks::new(&plan, flex_compute()?.device())?;
  assert_eq!((plan.short_band, masks.short_band, masks.anchors), (3, 3, 3));

  // Every short anchor stays in: the loss is the oracle's mean over all three, on the plan's own narrow masks.
  let vectors = Vectors {
    z: Param::initialized(
      the_nn::init::param_id("z"),
      Tensor::from_data(TensorData::new(z.clone(), [3, DIM]), &flex_compute()?.training()).require_grad(),
    ),
  };
  let terms = objective.forward(vectors.z.val(), matrix(&t), &masks);
  let oracle_masks = oracle_masks(&plan);
  let zn = normalised(&z);
  let tt: Vec<f64> = t.iter().map(|&v| f64::from(v)).collect();
  let want = oracle::info_nce_unique(
    &zn,
    &tt,
    DIM,
    scalar(&terms.scale)?,
    &oracle_masks.column,
    &oracle_masks.candidate,
    &oracle_masks.count,
  );

  assert!((f64::midpoint(scalar(&terms.e2t)?, scalar(&terms.t2e)?) - want).abs() < TOLERANCE);

  // The counter goes out with the step's scalars.
  let mut stepper = Stepper::new(&OptimPart::default(), &SchedulePart::default(), flex_compute()?, 10)?;
  let _ = stepper.step(vectors, objective, terms, 0, 10);
  let scalars = stepper.drain()?;

  assert_eq!(scalars.len(), 1);
  assert_eq!(scalars[0].1.get(ring::BATCH_SHORT_BAND), Some(&3.0));
  assert_eq!(scalars[0].1.get(ring::BATCH_ANCHORS), Some(&3.0));

  Ok(())
}
