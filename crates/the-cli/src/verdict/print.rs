//! Printing floors: one table per gallery with its basis above it, and one spread per floor over folds.

use the::store::Outcome;
use the::verdict::{CachedScorecard, FloorInputs, FloorSpec, GallerySpec, LosoSummary, MetricName, Scorecard};

/// The basis shared by every floor of one gallery, then a table of each floor's pooled metrics with the chance level
/// beneath.
///
/// Every floor ranked the same queries among the same candidates, so one basis line serves them all. Intervals and
/// binomial tails are in the JSON form.
pub(super) fn floor_table(cards: &[(FloorSpec, Scorecard)]) {
  let Some((_, first)) = cards.first() else {
    println!("  no floors asked for");

    return;
  };

  let Some(basis) = first.metrics.first().map(|metric| &metric.basis) else {
    return;
  };

  println!("  basis: {basis}");

  let names: Vec<MetricName> = first.metrics.iter().map(|metric| metric.name).collect();
  let width = cards
    .iter()
    .map(|(spec, _)| spec.to_string().len())
    .max()
    .unwrap_or(0)
    .max("chance".len());

  print!("  {:<width$}", "floor");

  for name in &names {
    print!("  {:>15}", name.to_string());
  }

  println!();

  for (spec, card) in cards {
    print!("  {:<width$}", spec.to_string());

    for name in &names {
      print!(
        "  {:>15}",
        card
          .metric(*name)
          .map_or_else(|| "-".to_owned(), |metric| format!("{:.4}", metric.value))
      );
    }

    println!();
  }

  print!("  {:<width$}", "chance");

  for name in &names {
    print!(
      "  {:>15}",
      first
        .metric(*name)
        .map_or_else(|| "-".to_owned(), |metric| format!("{:.4}", metric.chance))
    );
  }

  println!();
}

/// Where a floor came from, for the line under a table.
pub(super) fn cache_line(found: usize, made: usize) -> String {
  format!("  floors: {found} found in the store, {made} made")
}

/// Where a scorecard came from, for the line under it: found whole, or made with its floors found or made.
pub(super) fn scorecard_line(cached: &CachedScorecard) -> String {
  if cached.outcome == Outcome::Hit {
    "  scorecard: found in the store".to_owned()
  } else {
    format!(
      "  scorecard: made; {}",
      cache_line(cached.floors_found, cached.floors_made).trim_start()
    )
  }
}

/// The floors a command runs: those `asked` for, else the defaults without the ones `gallery` makes vacuous.
///
/// A floor that every candidate passes ties them all and equals chance. The defaults leave it out and say so; an
/// explicit request for one is kept, and the text form says what it is.
pub(super) fn chosen_floors(
  asked: &[FloorSpec],
  gallery: GallerySpec,
  inputs: &FloorInputs<'_>,
  json: bool,
) -> Vec<FloorSpec> {
  let defaults = FloorSpec::defaults(inputs);
  let chosen = if asked.is_empty() {
    FloorSpec::defaults_for(gallery, inputs)
  } else {
    asked.to_vec()
  };

  if !json {
    let notes: Vec<String> = if asked.is_empty() {
      defaults
        .iter()
        .filter(|floor| !chosen.contains(floor))
        .map(|floor| vacuous_line(floor, gallery, true))
        .collect()
    } else {
      chosen
        .iter()
        .filter(|floor| floor.is_vacuous_on(gallery))
        .map(|floor| vacuous_line(floor, gallery, false))
        .collect()
    };

    for note in notes {
      println!("{note}");
    }
  }

  chosen
}

/// A line saying why a floor tells nothing on `gallery`, for a floor `left_out` of the defaults or kept as asked.
///
/// A length floor that every candidate passes ties them all, so it scores the uniform chance of a full tie; that is
/// not the chance a reader gallery reports beside a metric, which is taken under the model's own scores. Any other
/// vacuous floor scores a kind of candidate the gallery does not hold.
///
/// # Examples
///
/// Private to the binary; `a_vacuous_line_says_a_tie_scores_uniform_chance_and_a_missing_candidate_kind_scores_none`
/// in this file's tests shows it.
pub(super) fn vacuous_line(floor: &FloorSpec, gallery: GallerySpec, left_out: bool) -> String {
  let action = if left_out { "left out" } else { "kept as asked" };
  let reason = match floor {
    FloorSpec::Length { .. } => {
      "every candidate is already within its tolerance, so it ties them all and scores the \
                                 uniform chance of a full tie"
    }
    _ if gallery.is_text() => "its candidates are texts, not readings, so it has no candidate to score",
    _ => "its candidates are readings, not texts, so it has no candidate to score",
  };

  format!("{floor}: {action}; on a {gallery} gallery {reason}")
}

/// One floor's spread over folds, a line per metric.
pub(super) fn spread(spec: &FloorSpec, summary: &LosoSummary) {
  println!("{spec}: {summary}");
}

/// `found` or `made`, for JSON.
pub(super) fn outcome_word(outcome: Outcome) -> &'static str {
  if outcome == Outcome::Hit { "found" } else { "made" }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn a_vacuous_line_says_a_tie_scores_uniform_chance_and_a_missing_candidate_kind_scores_none() {
    let band = GallerySpec::CrossReaderLengthBand { tol: 1 };
    let tied = vacuous_line(&FloorSpec::Length { tol: 2 }, band, true);

    assert!(tied.starts_with("length +-2: left out;"), "{tied}");
    assert!(tied.ends_with("uniform chance of a full tie"), "{tied}");

    let position = vacuous_line(&FloorSpec::Position, GallerySpec::Text, false);

    assert!(position.contains("kept as asked"), "{position}");
    assert!(
      position.ends_with("texts, not readings, so it has no candidate to score"),
      "{position}"
    );
  }
}
