//! Tests of the whole-subject sign flip: exact counts against a brute force, the same on one thread as on many, its
//! size under the null with fixed seeds, its power, the design residual, the Monte Carlo path, and the readings and
//! refusals of the paired test.

use rayon::prelude::*;
use the_store::Cancel;

use super::*;
use crate::ModelFit;
use crate::floor::fixture::on_threads;
use crate::stats::{Stream, as_f64};

/// Subject names `S1..`.
fn names(subjects: usize) -> Vec<String> {
  (1..=subjects).map(|s| format!("S{s}")).collect()
}

/// `subjects x stimuli x dim` values: each subject an offset, a symmetric random walk over the stimuli (dependence
/// inside a block that keeps it sign-symmetric), symmetric noise, and `shared` times a pattern every subject shares.
fn blocks(subjects: usize, stimuli: usize, dim: usize, shared: f64, seed: u64, rep: u64) -> Vec<f64> {
  let pattern: Vec<f64> = (0..stimuli * dim).map(|at| (as_f64(at * 7 % 11) - 5.0) / 5.0).collect();

  (0..subjects)
    .flat_map(|s| {
      let mut stream = Stream::new(seed, rep * 1000 + s as u64);
      let offset = 3.0 * stream.unit();
      let mut walk = vec![0.0; dim];
      let mut out = Vec::with_capacity(stimuli * dim);

      for i in 0..stimuli {
        for (d, step) in walk.iter_mut().enumerate() {
          *step += stream.unit() - 0.5;
          out.push(offset + *step + (2.0 * stream.unit() - 1.0) + shared * pattern[i * dim + d]);
        }
      }

      out
    })
    .collect()
}

/// The test of `values` under `residual`.
fn flip(values: &[f64], subjects: &[String], stimuli: usize, dim: usize, residual: &Residual) -> SubjectFlip {
  let blocks = SubjectBlocks {
    subjects,
    stimuli,
    dim,
    values,
  };

  subject_sign_flip(&blocks, residual, &FlipOptions::default(), &Cancel::new())
    .unwrap_or_else(|error| panic!("{error}"))
}

/// The share of `reps` runs that reject at 0.05.
fn rejection_rate(subjects: usize, shared: f64, residual: &Residual, seed: u64, reps: u64) -> f64 {
  let names = names(subjects);
  let rejected: usize = (0..reps)
    .into_par_iter()
    .map(|rep| usize::from(flip(&blocks(subjects, 20, 3, shared, seed, rep), &names, 20, 3, residual).p <= 0.05))
    .sum();

  as_f64(rejected) / as_f64(usize::try_from(reps).unwrap_or(usize::MAX))
}

#[test]
fn the_exact_count_is_every_pattern_counted_by_brute_force() {
  for subjects in [3, 6, 9, 12] {
    let names = names(subjects);
    let values = blocks(subjects, 7, 2, 0.3, 5, subjects as u64);
    let test = flip(&values, &names, 7, 2, &Residual::Mean);

    // Brute force: centre each block, form every pattern's sum from scratch.
    let mut centred = values.clone();

    for block in centred.as_chunks_mut::<14>().0 {
      for d in 0..2 {
        let mean = (0..7).map(|i| block[i * 2 + d]).sum::<f64>() / 7.0;

        for i in 0..7 {
          block[i * 2 + d] -= mean;
        }
      }
    }

    let inner = |a: usize, b: usize| -> f64 { (0..14).map(|at| centred[a * 14 + at] * centred[b * 14 + at]).sum() };
    let sum = |signs: &[f64]| -> f64 {
      (0..subjects)
        .flat_map(|a| (0..subjects).filter(move |&b| b != a).map(move |b| (a, b)))
        .map(|(a, b)| signs[a] * signs[b] * inner(a, b))
        .sum()
    };

    let observed = sum(&vec![1.0; subjects]);
    let patterns = 1_usize << (subjects - 1);
    let reaching = (0..patterns)
      .filter(|&pattern| {
        let signs: Vec<f64> = (0..subjects)
          .map(|s| {
            if s > 0 && pattern >> (s - 1) & 1 == 1 {
              -1.0
            } else {
              1.0
            }
          })
          .collect();

        sum(&signs) >= observed - 1e-9
      })
      .count();

    assert!((test.observed - observed).abs() < 1e-9, "S = {subjects}");
    assert_eq!(test.p, as_f64(reaching) / as_f64(patterns), "S = {subjects}");
    assert_eq!(test.min_p, 1.0 / as_f64(patterns));
    assert!(test.exact && test.patterns == patterns as u64);
  }
}

#[test]
fn the_test_is_the_same_on_one_thread_as_on_many() {
  let sixteen = names(16);
  let values = blocks(16, 12, 4, 0.1, 9, 0);
  let drawn = names(22);
  let many = blocks(22, 12, 4, 0.1, 9, 1);
  let options = FlipOptions {
    draws: 999,
    ..FlipOptions::default()
  };

  let run = || {
    let exact = flip(&values, &sixteen, 12, 4, &Residual::Mean);
    let blocks = SubjectBlocks {
      subjects: &drawn,
      stimuli: 12,
      dim: 4,
      values: &many,
    };
    let monte = subject_sign_flip(&blocks, &Residual::Mean, &options, &Cancel::new());

    (exact, monte.unwrap_or_else(|error| panic!("{error}")))
  };

  let alone = on_threads(1, run);

  assert_eq!(alone, on_threads(6, run));
  assert!(!alone.1.exact && alone.1.patterns == 999, "22 subjects are drawn");
  assert_eq!(alone.1.min_p, 1.0 / 1000.0, "the +1 correction");
  assert!(alone.1.p >= alone.1.min_p);
}

#[test]
fn under_the_null_the_rejection_rate_stays_at_or_below_alpha_and_a_shared_mean_is_found() {
  // The attainable size is floor(0.05 2^(S-1)) / 2^(S-1): 1/32 at 6 subjects, 6/128 at 8. 3000 runs: a standard
  // error near 0.004.
  for (subjects, seed, attainable) in [(6, 3, 1.0 / 32.0), (8, 4, 6.0 / 128.0)] {
    let rate = rejection_rate(subjects, 0.0, &Residual::Mean, seed, 3000);

    println!("{subjects} subjects under the null: rejection rate {rate} (attainable size {attainable})");
    assert!(rate <= attainable + 0.012, "{subjects} subjects: {rate}");
  }

  let power = rejection_rate(8, 1.0, &Residual::Mean, 5, 200);

  println!("8 subjects with a shared mean: rejection rate {power}");
  assert!(power > 0.9, "a shared mean is found: {power}");
}

#[test]
fn a_design_residual_removes_a_shared_drift_in_its_span_and_refuses_a_dependent_basis() {
  let (subjects, stimuli, dim) = (8, 20, 3);
  let names = names(subjects);
  let drift: Vec<f64> = (0..stimuli).map(|i| as_f64(i) / as_f64(stimuli)).collect();
  let design = Residual::Design {
    name: "ordinal position".into(),
    basis: drift.clone(),
    columns: 1,
  };

  let rejected = |residual: &Residual| -> usize {
    (0..200_u64)
      .into_par_iter()
      .map(|rep| {
        let mut values = blocks(subjects, stimuli, dim, 0.0, 8, rep);

        // A shared linear drift over position, in every subject and dimension.
        for (at, value) in values.iter_mut().enumerate() {
          *value += 2.0 * drift[(at / dim) % stimuli];
        }

        usize::from(flip(&values, &names, stimuli, dim, residual).p <= 0.05)
      })
      .sum()
  };

  assert!(
    rejected(&Residual::Mean) > 180,
    "centring leaves the drift: a shared mean"
  );
  assert!(rejected(&design) <= 16, "the drift lies in the basis: the null holds");

  let label = flip(
    &blocks(subjects, stimuli, dim, 0.0, 8, 0),
    &names,
    stimuli,
    dim,
    &design,
  )
  .residual;
  assert!(label.to_string().contains("single-order data cannot test"), "{label}");

  // A constant column is the constant again; a basis of the wrong length is the wrong shape.
  let values = blocks(subjects, stimuli, dim, 0.0, 8, 0);
  let blocks = SubjectBlocks {
    subjects: &names,
    stimuli,
    dim,
    values: &values,
  };
  let constant = Residual::Design {
    name: "constant".into(),
    basis: vec![2.0; stimuli],
    columns: 1,
  };
  let short = Residual::Design {
    name: "short".into(),
    basis: vec![1.0; 3],
    columns: 1,
  };
  let options = FlipOptions::default();

  assert!(matches!(
    subject_sign_flip(&blocks, &constant, &options, &Cancel::new()),
    Err(VerdictError::NotApplicable(_))
  ));
  assert!(matches!(
    subject_sign_flip(&blocks, &short, &options, &Cancel::new()),
    Err(VerdictError::Shape(_))
  ));
}

/// The paired test of a shared-pattern group of `subjects` against the floor `values`, the floor named `floor`.
fn paired(subjects: usize, floor: &str, values: &[f64]) -> SharedMean {
  let (stimuli, dim) = (20, 3);
  let names = names(subjects);
  let brain = blocks(subjects, stimuli, dim, 1.0, 11, 0);
  let encoders = vec!["group encoder"; subjects];
  let trained_on = ModelFit::declared(["T1", "T2", "T3"]);
  let request = SharedMeanRequest {
    brain: SubjectBlocks {
      subjects: &names,
      stimuli,
      dim,
      values: &brain,
    },
    floor: SubjectBlocks {
      subjects: &names,
      stimuli,
      dim,
      values,
    },
    floor_name: floor,
    encoders: &encoders,
    trained_on: &trained_on,
    residual: &Residual::Mean,
    options: FlipOptions::default(),
  };

  shared_mean_test(&request, &Cancel::new()).unwrap_or_else(|error| panic!("{error}"))
}

/// The reading of a paired test, `None` when it was refused.
fn reading(shared: &SharedMean) -> Option<FlipReading> {
  match shared {
    SharedMean::Tested(report) => Some(report.reading),
    SharedMean::Refused(_) => None,
  }
}

#[test]
fn the_paired_test_reads_a_floor_that_rejects_as_design_shared() {
  let (subjects, stimuli, dim) = (8, 20, 3);
  let lengths = blocks(subjects, stimuli, dim, 1.0, 13, 0);

  // An arm that keeps the design's shared structure (epoch lengths) rejects as well.
  let design = paired(subjects, "noise EEG, word-length epochs", &lengths);

  assert_eq!(reading(&design), Some(FlipReading::DesignShared), "{design}");
  assert!(design.to_string().contains("design-shared structure"), "{design}");
}

#[test]
fn a_silent_floor_is_read_only_when_it_is_fine_enough_and_never_as_about_brains() {
  // Eight subjects: the floor's smallest p, 1/128, is above a tenth of alpha, so its silence is not read.
  let coarse = paired(8, "noise EEG", &blocks(8, 20, 3, 0.0, 12, 0));

  assert_eq!(reading(&coarse), Some(FlipReading::FloorTooCoarse), "{coarse}");
  assert!(coarse.to_string().contains("smallest attainable 7.8125e-3"), "{coarse}");

  // Ten subjects: 1/512 is within a tenth of alpha, and the silent floor rules out only what it carries.
  let fine = paired(10, "noise EEG", &blocks(10, 20, 3, 0.0, 12, 0));

  assert_eq!(reading(&fine), Some(FlipReading::NotFromFloor), "{fine}");
  assert!(fine.to_string().contains("necessary, not sufficient"), "{fine}");
  assert!(!fine.to_string().contains("about brains:"), "{fine}");
  assert!(
    FLIP_CLAIM.contains("brain-free floor"),
    "the claim carries the floor sentence"
  );
}

#[test]
fn the_paired_test_refuses_what_breaks_its_claim_each_with_its_kind() {
  let (subjects, stimuli, dim) = (8, 20, 3);
  let names = names(subjects);
  let brain = blocks(subjects, stimuli, dim, 1.0, 11, 0);
  let noise = blocks(subjects, stimuli, dim, 0.0, 12, 0);
  let encoders = vec!["group encoder"; subjects];
  let trained_on = ModelFit::declared(["T1", "T2", "T3"]);

  let base = SharedMeanRequest {
    brain: SubjectBlocks {
      subjects: &names,
      stimuli,
      dim,
      values: &brain,
    },
    floor: SubjectBlocks {
      subjects: &names,
      stimuli,
      dim,
      values: &noise,
    },
    floor_name: "noise EEG",
    encoders: &encoders,
    trained_on: &trained_on,
    residual: &Residual::Mean,
    options: FlipOptions::default(),
  };
  let folds: Vec<String> = (0..subjects).map(|s| format!("fold {s}")).collect();
  let fold_names: Vec<&str> = folds.iter().map(String::as_str).collect();
  let saw = ModelFit::declared(["S3", "T1"]);
  let fewer = &names[..subjects - 1];

  for (broken, kind) in [
    (
      SharedMeanRequest {
        trained_on: &ModelFit::Undeclared,
        ..base
      },
      FlipRefusalKind::EncoderUndeclared,
    ),
    (
      SharedMeanRequest {
        encoders: &fold_names,
        ..base
      },
      FlipRefusalKind::EncodersDiffer,
    ),
    (
      SharedMeanRequest {
        trained_on: &saw,
        ..base
      },
      FlipRefusalKind::EncoderSawGroup,
    ),
    (
      SharedMeanRequest {
        floor: SubjectBlocks {
          subjects: fewer,
          ..base.floor
        },
        ..base
      },
      FlipRefusalKind::FloorMismatch,
    ),
  ] {
    let refused = shared_mean_test(&broken, &Cancel::new()).unwrap_or_else(|error| panic!("{error}"));

    assert!(
      matches!(&refused, SharedMean::Refused(refusal) if refusal.kind == kind),
      "{refused}"
    );
  }
}
