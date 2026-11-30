//! Every Verdict number on the committed synthetic cases equals a brute-force count written here from the
//! definitions: the tied-block law, the chance level, the reader and text galleries, the floors and the bootstrap.
//!
//! No expectation calls the gallery, ranking, kernel or floor code it checks; the archives are read with `Npz` and
//! `NpzReadings` only.

#[path = "brute_force/archive.rs"]
mod archive;
#[path = "brute_force/block.rs"]
mod block;
#[path = "brute_force/galleries.rs"]
mod galleries;
#[path = "brute_force/kernel.rs"]
mod kernel;

use archive::{Archive, CASES, Tally, TestResult, cosine, percentile, rank_query, within};
use block::{Block, EXACT_MAX, block_of, by_binomials, by_enumeration, by_survival, real_usize, survival};
use galleries::{
  READER_GALLERIES, TEXT_GALLERIES, brute_bootstrap, exchangeable, floor_queries, same_bin, signature, stimulus_median,
  text_query,
};
use kernel::{compare_kernel, hand_cases, realise};
use the_store::Cancel;
use the_verdict::{
  Bootstrap, Cosine, Fit, FloorInputs, FloorSpec, Gallery, GallerySpec, KS, SignatureKind, Stream, bootstrap_ci,
  chance_rank_percentile, floor_ranking, rank,
};

#[test]
fn a_tied_block_gives_the_mean_over_every_ordering() -> TestResult {
  let ks: Vec<u32> = (1..=10).collect();
  let mut tally = Tally::default();

  for tied in 1..=7 {
    for positives in 1..=tied {
      for ahead in 0..=3 {
        let block = Block { ahead, tied, positives };
        let (scores, flags) = realise(block);
        let every_ordering = by_enumeration(block, &ks);

        assert_eq!(
          block_of(&scores, &flags),
          Some(block),
          "the realised scores form the block"
        );
        compare_kernel(&mut tally, &scores, &flags, &ks, &every_ordering, &format!("{block:?}"))?;

        // The closed form the other tests use is the same law.
        let binomials = by_binomials(block, &ks).ok_or("a small block fits")?;
        compare_kernel(
          &mut tally,
          &scores,
          &flags,
          &ks,
          &binomials,
          &format!("{block:?} (binomials)"),
        )?;
        tally.close(binomials.rank, every_ordering.rank, 1e-12, &|| {
          format!("{block:?}: binomial rank")
        });
      }
    }
  }

  println!("compared {} values", tally.compared);
  assert!(tally.compared > 0);

  Ok(())
}

#[test]
fn survival_products_equal_the_exact_binomials_up_to_sixty() -> TestResult {
  let ks = [1, 2, 3, 5, 10, 30, 60, 70];
  let mut tally = Tally::default();

  for tied in 1..=EXACT_MAX {
    for positives in 1..=tied {
      for ahead in [0, 3] {
        let block = Block { ahead, tied, positives };
        let exact = by_binomials(block, &ks).ok_or_else(|| format!("{block:?} must fit a u128"))?;
        let products = by_survival(block, &ks);
        let what = || format!("{block:?}");

        tally.close(products.rank, exact.rank, 1e-12 * exact.rank, &what);
        tally.close(products.reciprocal, exact.reciprocal, 1e-12, &what);

        for (found, wanted) in products.hits.iter().zip(&exact.hits) {
          tally.close(*found, *wanted, 1e-12, &what);
        }
      }
    }
  }

  println!("compared {} values", tally.compared);
  assert!(tally.compared > 0);

  Ok(())
}

#[test]
fn large_tied_blocks_equal_the_survival_products() -> TestResult {
  let mut tally = Tally::default();

  for (tied, positives) in [(200, 1), (200, 3), (1000, 40)] {
    for ahead in [0, 5] {
      let block = Block { ahead, tied, positives };
      let (scores, flags) = realise(block);
      let what = format!("{block:?}");

      compare_kernel(&mut tally, &scores, &flags, &KS, &by_survival(block, &KS), &what)?;

      // The binomial oracle holds wherever `C(t, k)` fits, whatever `t` is.
      if let Some(exact) = by_binomials(block, &KS) {
        compare_kernel(&mut tally, &scores, &flags, &KS, &exact, &format!("{what} (binomials)"))?;
      }
    }
  }

  println!("compared {} values", tally.compared);
  assert!(tally.compared > 0);

  Ok(())
}

#[test]
fn the_hand_tie_cases_rank_as_every_ordering_says() -> TestResult {
  let mut tally = Tally::default();

  // Read from the f64 arithmetic: 5e-7 either side of 0.5 ties; 2e-6 above is ahead; and `(0.5 + 1e-6) - 0.5` is
  // 1.0000000000287557e-06, above the tolerance, while `0.5 + 1e-6 > 0.5 + 1e-6` is false, so that candidate is
  // neither tied nor ahead: it ranks behind the positive.
  let pinned = [
    ("tie_inside_tolerance", (0, 3, 1)),
    ("tie_just_outside_tolerance", (1, 1, 1)),
    ("tolerance_edge_exact", (0, 1, 1)),
    ("all_nan", (0, 5, 1)),
  ];
  let cases = hand_cases();

  assert_eq!(cases.len(), 17);

  for (name, scores, flags, ks) in &cases {
    let block = block_of(scores, flags).ok_or("every hand case has a positive")?;
    let want = if block.tied <= 7 {
      by_enumeration(block, ks)
    } else {
      by_binomials(block, ks).ok_or("a 200-wide block fits")?
    };

    if let Some((_, (ahead, tied, positives))) = pinned.iter().find(|(pinned, _)| pinned == name) {
      assert_eq!(
        block,
        Block {
          ahead: *ahead,
          tied: *tied,
          positives: *positives
        },
        "{name}"
      );
      tally.compared += 1;
    }

    compare_kernel(&mut tally, scores, flags, ks, &want, name)?;
  }

  println!("compared {} values", tally.compared);
  assert!(tally.compared > 0);

  Ok(())
}

#[test]
fn chance_rank_percentile_is_the_mean_over_every_placement_of_the_positives() {
  let mut compared = 0;

  for n in 1..=10_usize {
    for k in 1..=n {
      // Every set of `k` positive positions among `n`, counted by its first positive (the lowest set bit).
      let mut firsts = vec![0_u32; n];

      for mask in 0_u32..1 << n {
        if mask.count_ones() as usize == k {
          firsts[mask.trailing_zeros() as usize] += 1;
        }
      }

      let placements: u32 = firsts.iter().sum();
      let mean: f64 = (1..)
        .zip(&firsts)
        .map(|(first, &count)| f64::from(count) * percentile(real_usize(first), n))
        .sum::<f64>()
        / f64::from(placements);
      let found = chance_rank_percentile(n, k);

      assert!((found - mean).abs() <= 1e-15, "n {n}, k {k}: {found} against {mean}");
      compared += 1;
    }
  }

  println!("compared {compared} values");
  assert!(compared > 0);
}

#[test]
fn chance_rank_percentile_at_large_galleries_is_the_sum_over_first_positions() {
  let mut compared = 0;

  for n in [100, 700, 8_400_usize] {
    for k in [1, 2, 5, 11, n / 2, n] {
      let mean: f64 = (1..=n + 1 - k)
        .map(|first| {
          let probability = survival(n, k, first - 1) - survival(n, k, first);

          probability * percentile(real_usize(first), n)
        })
        .sum();
      let found = chance_rank_percentile(n, k);

      assert!((found - mean).abs() <= 1e-12, "n {n}, k {k}: {found} against {mean}");
      compared += 1;
    }
  }

  println!("compared {compared} values");
  assert!(compared > 0);
}

#[test]
fn chance_rank_percentile_without_a_positive_is_pinned() {
  // Never scored: a query with no candidate or no positive is excluded. These are the values the formula gives.
  let pinned = [
    ((0, 0), 1.0),
    ((0, 1), 1.5),
    ((0, 3), 1.75),
    ((1, 0), 0.0),
    ((10, 0), -1.0 / 9.0),
  ];

  for ((n, k), want) in pinned {
    let found = chance_rank_percentile(n, k);

    assert!((found - want).abs() <= 1e-15, "n {n}, k {k}: {found}");
  }

  println!("compared {} values", pinned.len());
}

#[test]
fn every_holdout_of_both_cases_ranks_as_a_brute_force_count_says() -> TestResult {
  let cancel = Cancel::new();
  let mut total = 0;

  for name in CASES {
    let case = Archive::open(name)?;
    let readings = &case.read.readings;
    let mut tally = Tally::default();
    let medians: Vec<f64> = (0..case.len())
      .map(|row| stimulus_median(&case, case.content_id[row]))
      .collect();

    for subject in case.subjects() {
      let rows = case.rows_of(&subject);
      let index = readings.subject_index(&subject).ok_or("the subject is read")?;

      assert_eq!(readings.rows_of(index), rows, "{name} {subject}: the same queries");

      for spec in READER_GALLERIES {
        let gallery = Gallery::cross_reader(spec, readings, &rows, &readings.all_rows())?;
        let source = Cosine::new(&gallery, &case.read.embeddings, &case.read.embeddings)?;
        let ranking = rank(&gallery, &source, &KS, &cancel)?;

        let (mut queries, mut excluded) = (Vec::new(), 0);

        for &query in &rows {
          let (mut scores, mut positives) = (Vec::new(), Vec::new());
          let (mut subjects, mut stimuli) = (Vec::new(), Vec::new());

          for candidate in 0..case.len() {
            let other = case.subject[candidate] != subject;
            let in_bin = spec
              .band()
              .is_none_or(|tol| same_bin(medians[query], medians[candidate], tol));

            if other && in_bin {
              scores.push(cosine(&case.embeddings[query], &case.embeddings[candidate]));
              positives.push(case.content_id[candidate] == case.content_id[query]);
              subjects.push(case.subject[candidate].as_str());
              stimuli.push(case.content_id[candidate]);
            }
          }

          match rank_query(query, &scores, &positives, 1, &KS) {
            Some(mut ranked) => {
              ranked.chance = exchangeable(&subjects, &stimuli, &scores, case.content_id[query]);
              queries.push(ranked);
            }
            None => excluded += 1,
          }
        }

        tally.ranking(&ranking, &queries, excluded, &format!("{name} {subject} {spec}"));
      }
    }

    if name == "case-ties.npz" {
      assert!(tally.tied_blocks > 0, "the tie case ties: {} blocks", tally.tied_blocks);
    }

    println!(
      "{name}: compared {} values, {} tied blocks",
      tally.compared, tally.tied_blocks
    );
    total += tally.compared;
  }

  assert!(total > 0);

  Ok(())
}

#[test]
fn text_galleries_rank_as_a_brute_force_count_says() -> TestResult {
  let cancel = Cancel::new();
  let mut total = 0;

  for name in CASES {
    let case = Archive::open(name)?;
    let readings = &case.read.readings;
    let texts = case.read.texts.as_ref().ok_or("the case has a text table")?;
    let lengths = case.median_lengths();
    let mut tally = Tally::default();

    assert_eq!(lengths, case.text_median, "{name}: the medians the archive records");
    assert_eq!(texts.ids, case.text_ids);

    for subject in case.subjects() {
      let rows = case.rows_of(&subject);

      for spec in TEXT_GALLERIES {
        let gallery = Gallery::text(spec, readings, &rows, &case.text_ids, &lengths)?;
        let source = Cosine::new(&gallery, &case.read.embeddings, &texts.vectors)?;
        let ranking = rank(&gallery, &source, &KS, &cancel)?;

        let (mut queries, mut excluded) = (Vec::new(), 0);

        for &query in &rows {
          let score = |text: usize| cosine(&case.embeddings[query], &case.text_vectors[text]);

          match text_query(&case, &lengths, spec.band(), query, &score) {
            Some(ranked) => queries.push(ranked),
            None => excluded += 1,
          }
        }

        tally.ranking(&ranking, &queries, excluded, &format!("{name} {subject} {spec}"));
      }
    }

    println!(
      "{name}: compared {} values, {} tied blocks",
      tally.compared, tally.tied_blocks
    );
    total += tally.compared;
  }

  assert!(total > 0);

  Ok(())
}

#[test]
fn floors_on_both_cases_equal_a_brute_force_count() -> TestResult {
  let cancel = Cancel::new();
  let mut total = 0;
  let mut fractional = 0;

  for name in CASES {
    let case = Archive::open(name)?;
    let readings = &case.read.readings;
    let rows = readings.all_rows();
    let pieces = case.read.pieces.as_ref().ok_or("the case has word pieces")?;
    let inputs = FloorInputs {
      pieces: Some(pieces),
      features: Vec::new(),
    };
    let mut tally = Tally::default();

    let medians = case.median_lengths();
    fractional += medians.iter().filter(|length| length.fract() != 0.0).count();

    let unit_lengths: [(&str, Vec<f64>); 2] = [("first reading", case.first_reading_lengths()), ("median", medians)];

    for (unit, lengths) in &unit_lengths {
      let gallery = Gallery::text(GallerySpec::Text, readings, &rows, &case.text_ids, lengths)?;

      for tol in 0..=2 {
        let ranking = floor_ranking(&FloorSpec::Length { tol }, &gallery, &inputs, &Fit::None, &cancel)?;
        let own = |query: usize| {
          case
            .text_ids
            .iter()
            .position(|&text| text == case.content_id[query])
            .map(|text| lengths[text])
            .filter(|length| length.is_finite())
            .unwrap_or_else(|| case.length(query))
        };
        let (queries, excluded) = floor_queries(&case, &|query, text| within(own(query), lengths[text], tol));

        tally.ranking(&ranking, &queries, excluded, &format!("{name} length +-{tol} ({unit})"));
      }
    }

    let gallery = Gallery::text(
      GallerySpec::Text,
      readings,
      &rows,
      &case.text_ids,
      &case.median_lengths(),
    )?;

    for kind in SignatureKind::ALL {
      let ranking = floor_ranking(&FloorSpec::Signature { kind }, &gallery, &inputs, &Fit::None, &cancel)?;
      let signatures: Vec<Option<Vec<u32>>> = case.text_ids.iter().map(|&text| signature(&case, text, kind)).collect();
      let (queries, excluded) = floor_queries(&case, &|query, text| {
        let own = signature(&case, case.content_id[query], kind);

        own.is_some() && signatures[text] == own
      });

      tally.ranking(&ranking, &queries, excluded, &format!("{name} signature {kind}"));
    }

    println!(
      "{name}: compared {} values, {} tied blocks",
      tally.compared, tally.tied_blocks
    );
    total += tally.compared;
  }

  assert!(fractional > 0, "a median between two counts is ranked");
  assert!(total > 0);

  Ok(())
}

#[test]
fn a_bootstrap_interval_is_the_percentile_of_the_resample_means_its_stream_draws() {
  let mut uniform = Stream::new(7, 0);
  let values: Vec<f64> = (0..300).map(|_| uniform.unit()).collect();
  let mut tally = Tally::default();

  for sample in [Vec::new(), vec![0.37], values.clone()] {
    for level in [0.95, 0.90] {
      let options = Bootstrap {
        resamples: 2000,
        level,
        seed: 3,
      };
      let interval = bootstrap_ci(&sample, &options);
      let (low, high) = brute_bootstrap(&sample, &options);
      let what = || format!("{} values at {level}", sample.len());

      tally.close(interval.low, low, 1e-15, &what);
      tally.close(interval.high, high, 1e-15, &what);
    }
  }

  let wide = bootstrap_ci(&values, &Bootstrap::default());
  let narrow = bootstrap_ci(
    &values,
    &Bootstrap {
      level: 0.90,
      ..Bootstrap::default()
    },
  );

  assert!(
    narrow.low > wide.low && narrow.high < wide.high,
    "{narrow} inside {wide}"
  );

  println!("compared {} values", tally.compared);
  assert!(tally.compared > 0);
}
