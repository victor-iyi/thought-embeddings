//! Tests of the bits bound: the closed-form maximum against feasible laws, coverage by simulation with fixed seeds
//! on valid cluster setups at 6, 10 and 36 clusters, the pooled form under its own assumption, the refusal of a
//! leave-one-subject-out setup whose naive bound misses, and the bound a scorecard carries.

use rayon::prelude::*;
use the_store::Cancel;

use super::bound::{cdf_lows, cuts_below, majorant_bits, plug_in_bits};
use super::*;
use crate::stats::Stream;
use crate::{
  Cosine, Embeddings, Fit, FloorInputs, Gallery, GallerySpec, ModelFit, ReadingColumns, Readings, Scorecard,
  ScoringContext, VerdictError, evaluate,
};

/// The gallery size of every simulation.
const N: u32 = 512;

/// The nominal miss rate, and the slack a simulation of [`REPS`] runs allows above it (about three standard errors).
const ALPHA: f64 = 0.05;

/// The tolerance on a simulated miss rate.
const TOLERANCE: f64 = 0.035;

/// Runs per simulated setting.
const REPS: u64 = 400;

/// A rank law on `1..=N`: its probabilities and its CDF.
#[derive(Clone, Debug)]
struct Law {
  /// `P(R = r)` at index `r - 1`.
  pmf: Vec<f64>,
  /// `P(R <= r)` at index `r - 1`.
  cdf: Vec<f64>,
}

impl Law {
  /// A truncated geometric law, `P(R = r)` proportional to `exp(-(r - 1) / scale)`; a huge scale is near uniform.
  fn geometric(scale: f64) -> Self {
    let weights: Vec<f64> = (0..N).map(|r| (-f64::from(r) / scale).exp()).collect();

    Self::of(&weights)
  }

  /// The uniform law: a ranking that knows nothing.
  fn uniform() -> Self {
    Self::of(&vec![1.0; N as usize])
  }

  /// The law with probabilities proportional to `weights`.
  fn of(weights: &[f64]) -> Self {
    let total: f64 = weights.iter().sum();
    let pmf: Vec<f64> = weights.iter().map(|w| w / total).collect();
    let mut running = 0.0;

    let cdf = pmf
      .iter()
      .map(|p| {
        running += p;

        running
      })
      .collect();

    Self { pmf, cdf }
  }

  /// The mixture `sum w_i laws_i`.
  fn mixture(parts: &[(f64, &Law)]) -> Self {
    let weights: Vec<f64> = (0..N as usize)
      .map(|r| parts.iter().map(|(w, law)| w * law.pmf[r]).sum())
      .collect();

    Self::of(&weights)
  }

  /// The exact bits of the law, `log2 N - H(R)`.
  fn bits(&self) -> f64 {
    let entropy: f64 = self.pmf.iter().filter(|&&p| p > 0.0).map(|p| -p * p.log2()).sum();

    f64::from(N).log2() - entropy
  }

  /// One rank drawn by inverting the CDF.
  fn draw(&self, stream: &mut Stream) -> u32 {
    let u = stream.unit();
    let at = self.cdf.partition_point(|&c| c <= u).min(N as usize - 1);

    u32::try_from(at + 1).unwrap_or(N)
  }
}

/// Simulated queries: each one's rank and cluster.
#[derive(Default)]
struct Sample {
  /// Each query's rank.
  ranks: Vec<u32>,
  /// Each query's cluster.
  cluster: Vec<u32>,
}

impl Sample {
  /// Appends `count` queries of cluster `c`, each rank drawn from `law`, or one rank repeated when `repeat`.
  fn push(&mut self, c: u32, count: usize, law: &Law, repeat: bool, stream: &mut Stream) {
    let first = law.draw(stream);

    for _ in 0..count {
      self.ranks.push(if repeat { first } else { law.draw(stream) });
      self.cluster.push(c);
    }
  }

  /// The bound of the sample, every cluster scored by the model `models` names.
  fn bound(&self, clusters: usize, models: &[&str]) -> Bits {
    let cuts = cuts_below(N);
    let hit_at: Vec<Vec<f64>> = cuts
      .iter()
      .map(|&cut| self.ranks.iter().map(|&r| if r <= cut { 1.0 } else { 0.0 }).collect())
      .collect();
    let candidates = vec![N; self.ranks.len()];

    debug_assert_eq!(models.len(), clusters);

    bits_lower_bound(
      &ClusteredHits {
        key: ClusterKey::Subject,
        cluster: &self.cluster,
        models,
        candidates: &candidates,
        ks: &cuts,
        hit_at: &hit_at,
        chance: None,
      },
      ALPHA,
    )
  }
}

/// The cluster form's lower bound of a computed bound.
fn lower(bits: &Bits) -> f64 {
  bits.bound().map_or(f64::NAN, |bound| bound.cluster.lower)
}

#[test]
fn the_closed_form_maximum_is_feasible_and_beats_every_sampled_feasible_law() {
  let cuts = cuts_below(N);
  let mut stream = Stream::new(7, 0);

  for _ in 0..50 {
    // Lower bounds on a CDF: rising draws below 1.
    let mut lows: Vec<f64> = (0..cuts.len()).map(|_| stream.unit() * 0.9).collect();
    lows.sort_unstable_by(f64::total_cmp);

    let best = majorant_bits(&lows, &cuts, N);

    // A feasible law on the cut partition: masses whose running sums clear every low.
    for _ in 0..200 {
      let mut cdf: Vec<f64> = lows.iter().map(|&low| low + (1.0 - low) * stream.unit()).collect();

      for at in 1..cdf.len() {
        cdf[at] = cdf[at].max(cdf[at - 1]);
      }

      assert!(
        plug_in_bits(&cdf, &cuts, N) + 1e-12 >= best,
        "a feasible law has more entropy than the maximum"
      );
    }
  }

  // A uniform ranking's CDF is K / N: no bits, and the bound of the exact CDF is the plug-in.
  let uniform: Vec<f64> = cuts.iter().map(|&cut| f64::from(cut) / f64::from(N)).collect();
  assert!(plug_in_bits(&uniform, &cuts, N).abs() < 1e-12);
  assert!(majorant_bits(&uniform, &cuts, N).abs() < 1e-12);

  // A law that ranks every positive first: every bit, and its low bounds give fewer.
  let certain = vec![1.0; cuts.len()];
  assert!((plug_in_bits(&certain, &cuts, N) - 9.0).abs() < 1e-12);
  assert!(majorant_bits(&cdf_lows(&certain, 6, ALPHA), &cuts, N) < 9.0);
}

/// The miss rate of the cluster form over [`REPS`] runs of `clusters` clusters: each cluster's law drawn from
/// `laws`, its size from 5 to 80, and half the clusters repeating one rank (the worst within-cluster dependence).
fn valid_miss(clusters: usize, seed: u64) -> (f64, Vec<f64>) {
  let laws: Vec<Law> = [2.0, 8.0, 32.0, 128.0].map(Law::geometric).to_vec();
  let parts: Vec<(f64, &Law)> = laws.iter().map(|law| (0.25, law)).collect();
  let truth = Law::mixture(&parts).bits();
  let models = vec!["one model"; clusters];

  let bounds: Vec<f64> = (0..REPS)
    .into_par_iter()
    .map(|rep| {
      let mut stream = Stream::new(seed, rep);
      let mut sample = Sample::default();

      for c in 0..clusters {
        let law = &laws[stream.index(laws.len())];
        let size = 5 + stream.index(76);
        let repeat = stream.coin();

        sample.push(u32::try_from(c).unwrap_or(0), size, law, repeat, &mut stream);
      }

      lower(&sample.bound(clusters, &models))
    })
    .collect();

  let misses = bounds.iter().filter(|&&bound| bound > truth + 1e-9).count();

  (
    crate::stats::as_f64(misses) / crate::stats::as_f64(bounds.len()),
    bounds,
  )
}

#[test]
fn the_cluster_form_covers_random_effects_and_dependent_queries_at_six_ten_and_thirty_six_clusters() {
  for (clusters, seed) in [(6, 61), (10, 101), (36, 361)] {
    let (miss, mut bounds) = valid_miss(clusters, seed);
    let median = crate::stats::median(&mut bounds);

    println!("C = {clusters}: miss rate {miss}, median bound {median:.3}");

    assert!(miss <= ALPHA + TOLERANCE, "C = {clusters}: miss rate {miss}");

    if clusters == 36 {
      assert!(median > 0.0, "36 clusters certify some bits: median {median}");
    }
  }
}

#[test]
fn the_pooled_form_covers_its_own_estimand_when_queries_are_independent_given_their_cluster() {
  let laws: Vec<Law> = [2.0, 8.0, 32.0, 128.0].map(Law::geometric).to_vec();
  let clusters = 10;
  let models = vec!["one model"; clusters];

  let misses: usize = (0..REPS)
    .into_par_iter()
    .map(|rep| {
      let mut stream = Stream::new(23, rep);
      let mut sample = Sample::default();
      let mut parts: Vec<(f64, &Law)> = Vec::with_capacity(clusters);

      for c in 0..clusters {
        let law = &laws[stream.index(laws.len())];
        let size = 5 + stream.index(76);

        sample.push(u32::try_from(c).unwrap_or(0), size, law, false, &mut stream);
        parts.push((crate::stats::as_f64(size), law));
      }

      // The conditional estimand: the query-weighted law of these clusters.
      let total: f64 = parts.iter().map(|(w, _)| w).sum();
      let weighted: Vec<(f64, &Law)> = parts.iter().map(|&(w, law)| (w / total, law)).collect();
      let truth = Law::mixture(&weighted).bits();
      let pooled = sample
        .bound(clusters, &models)
        .bound()
        .map_or(f64::NAN, |bound| bound.pooled.lower);

      usize::from(pooled > truth + 1e-9)
    })
    .sum();

  let miss = crate::stats::as_f64(misses) / crate::stats::as_f64(usize::try_from(REPS).unwrap_or(usize::MAX));
  println!("pooled form at 10 clusters: miss rate {miss}");
  assert!(miss <= ALPHA + TOLERANCE, "pooled miss rate {miss}");
}

#[test]
fn a_leave_one_subject_out_setup_misses_when_read_as_one_model_and_is_refused_when_its_models_are_named() {
  // Each fold's model trains on the other 35 subjects and works only if at most 30% of them are poor readers; a
  // subject is poor with probability 0.3. Folds share their training outcome, so they are not independent.
  let (clusters, poor_share, queries) = (36_usize, 0.3_f64, 50);
  let cap: u32 = 10;
  let (good, poor, chance) = (Law::geometric(16.0), Law::geometric(128.0), Law::uniform());

  // P(a model works): at most `cap` poor among 35, binomial at 0.3.
  let others = u32::try_from(clusters - 1).unwrap_or(0);
  let works: f64 = (0..=cap)
    .map(|k| {
      let choose: f64 = (1..=k).map(|i| f64::from(others - k + i) / f64::from(i)).product();

      choose
        * poor_share.powi(i32::try_from(k).unwrap_or(0))
        * (1.0 - poor_share).powi(i32::try_from(others - k).unwrap_or(0))
    })
    .sum();
  let truth = Law::mixture(&[
    (works * (1.0 - poor_share), &good),
    (works * poor_share, &poor),
    (1.0 - works, &chance),
  ])
  .bits();

  let one = vec!["one model"; clusters];
  let folds: Vec<String> = (0..clusters).map(|c| format!("fold {c}")).collect();
  let named: Vec<&str> = folds.iter().map(String::as_str).collect();

  let outcomes: Vec<(bool, bool)> = (0..REPS / 2)
    .into_par_iter()
    .map(|rep| {
      let mut stream = Stream::new(52, rep);
      let poor_readers: Vec<bool> = (0..clusters).map(|_| stream.unit() < poor_share).collect();
      let total = poor_readers.iter().filter(|&&p| p).count();
      let mut sample = Sample::default();

      for (c, &is_poor) in poor_readers.iter().enumerate() {
        let trained_poor = total - usize::from(is_poor);
        let law = match (u32::try_from(trained_poor).is_ok_and(|n| n <= cap), is_poor) {
          (false, _) => &chance,
          (true, true) => &poor,
          (true, false) => &good,
        };

        sample.push(u32::try_from(c).unwrap_or(0), queries, law, false, &mut stream);
      }

      let naive = lower(&sample.bound(clusters, &one)) > truth + 1e-9;
      let refused = matches!(
        sample.bound(clusters, &named),
        Bits::Refused(BitsRefusal {
          kind: BitsRefusalKind::ModelsDiffer,
          ..
        })
      );

      (naive, refused)
    })
    .collect();

  let missed = outcomes.iter().filter(|(naive, _)| *naive).count();
  let miss = crate::stats::as_f64(missed) / crate::stats::as_f64(outcomes.len());
  println!("leave-one-subject-out read as one model at 36 clusters: miss rate {miss}, truth {truth:.3}");

  assert!(
    miss > 0.25,
    "read as one model, the folds' bound misses far above 0.05: {miss} (truth {truth})"
  );
  assert!(
    outcomes.iter().all(|(_, refused)| *refused),
    "named fold models are always refused"
  );
}

#[test]
fn a_scorecard_bounds_held_out_subjects_of_one_declared_model_and_refuses_one_subject()
-> Result<(), Box<dyn std::error::Error>> {
  // Four subjects read sixteen texts; every reading points at its text, so retrieval is perfect.
  const TEXTS: u32 = 16;

  let rows = 4 * TEXTS;
  let readings = Readings::new(ReadingColumns {
    subjects: ["A", "B", "C", "D"].map(String::from).to_vec(),
    tasks: vec!["read".into()],
    subject: (0..rows).map(|row| row / TEXTS).collect(),
    task: vec![0; rows as usize],
    stimulus: (0..rows).map(|row| u64::from(row % TEXTS) + 1).collect(),
    length: vec![5; rows as usize],
    recording: None,
  })?;
  let values: Vec<f64> = (0..rows)
    .flat_map(|row| (0..TEXTS).map(move |d| if d == row % TEXTS { 1.0 } else { 0.0 }))
    .collect();
  let embeddings = Embeddings::new(values, TEXTS as usize)?;
  let texts: Vec<u64> = (1..=u64::from(TEXTS)).collect();
  let lengths = Gallery::text_lengths(&readings, &texts);

  let card_fitted = |queries: &[usize], model: ModelFit, fit: Fit| -> Result<Scorecard, VerdictError> {
    let gallery = Gallery::text(GallerySpec::Text, &readings, queries, &texts, &lengths)?;
    let source = Cosine::new(&gallery, &embeddings, &embeddings)?;
    let context = ScoringContext {
      dataset: "toy".into(),
      model,
      fit,
      ..ScoringContext::default()
    };

    evaluate(
      &gallery,
      &readings,
      &source,
      &[],
      &FloorInputs::default(),
      &context,
      &Cancel::new(),
    )
  };
  let card = |queries: &[usize], model: ModelFit| card_fitted(queries, model, Fit::None);

  // A and B held out, one model trained on C and D: two clusters on a gallery of sixteen texts.
  let held_out: Vec<usize> = (0..2 * TEXTS as usize).collect();
  let bounded = card(&held_out, ModelFit::declared(["C", "D"]))?;
  let bound = bounded.bits.bound().ok_or("a bound")?;

  assert_eq!(
    (bound.basis.clusters, bound.basis.n, bound.basis.cuts.as_slice()),
    (2, 16, &[1, 4][..])
  );
  assert!(bound.cluster.point > 3.99, "every positive first: log2 16 bits");
  assert!(
    bound.cluster.lower > 0.0 && bound.cluster.lower < bound.cluster.point,
    "{}",
    bounded.bits
  );
  assert!(
    bounded.to_string().contains("never compared across galleries"),
    "{bounded}"
  );
  assert!(
    bound.basis.estimand.contains("saw none of them"),
    "{}",
    bound.basis.estimand
  );

  // Under held-out stimuli every subject trained, on the other half of the texts: the claim says so.
  let (first, second): (Vec<usize>, Vec<usize>) = (0..rows as usize).partition(|&row| (row % TEXTS as usize) < 8);
  let stimuli = card_fitted(
    &first,
    ModelFit::declared(["A", "B", "C", "D"]),
    Fit::TrainStimuli {
      rows: second,
      validated: Vec::new(),
    },
  )?;
  let estimand = &stimuli.bits.bound().ok_or("a bound")?.basis.estimand;

  assert!(
    estimand.contains("trained on them but not on these sentences") && !estimand.contains("saw none"),
    "{estimand}"
  );

  // One subject is one cluster; an undeclared model is no model the bound can name.
  let one = card(&held_out[..TEXTS as usize], ModelFit::declared(["B", "C", "D"]))?;
  let undeclared = card(&held_out, ModelFit::Undeclared)?;

  for (card, kind) in [
    (&one, BitsRefusalKind::TooFewClusters),
    (&undeclared, BitsRefusalKind::ModelUndeclared),
  ] {
    assert!(
      matches!(&card.bits, Bits::Refused(refusal) if refusal.kind == kind),
      "{}",
      card.bits
    );
    assert!(card.to_string().contains("bits lower bound: refused"), "{card}");
  }

  // The stored form reads back, and a card stored before the bound reads as not computed.
  let json = serde_json::to_string(&bounded)?;
  assert_eq!(serde_json::from_str::<Scorecard>(&json)?, bounded);

  let old: Scorecard = serde_json::from_str(&json.replacen(r#","bits":"#, r#","old_bits":"#, 1))?;
  assert!(matches!(
    old.bits,
    Bits::Refused(BitsRefusal {
      kind: BitsRefusalKind::NotComputed,
      ..
    })
  ));

  Ok(())
}
