//! `the verdict score`: an archive of embeddings scored on a gallery, with every floor beside every metric.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use color_eyre::eyre::{Result, eyre};
use serde::Serialize;
use the::store::{Cancel, Store};
use the::verdict::{
  Cosine, FLOOR_FORMS, FloorInputs, FloorSpec, GallerySpec, LosoSummary, ModelFit, Normalised, Npz, NpzReadings,
  Readings, Scorecard, ScorecardRequest, ScoringContext, cached_scorecard, column_readings,
};

use super::{Sampling, galleries, print, spec};
use crate::output::emit;

/// The options of `the verdict score`.
#[derive(Debug, clap::Args)]
pub struct Args {
  /// The archive of embeddings (`.npz`: `embeddings` and the reading columns `the embed` writes): one row per reading.
  #[arg(long, value_name = "FILE.npz")]
  embeddings: PathBuf,
  /// The gallery: cross-reader, cross-reader-band:TOL, text or text-band:TOL (text galleries read `text_vectors`).
  #[arg(long, value_parser = spec::gallery, default_value = "cross-reader", value_name = "GALLERY")]
  gallery: GallerySpec,
  /// Score this subject's readings as the queries [default: every reading, pooled].
  #[arg(long, conflicts_with = "loso", value_name = "SUBJECT")]
  holdout: Option<String>,
  /// Score each subject's readings in turn, then summarise the folds.
  #[arg(long)]
  loso: bool,
  /// The floors, comma-separated; the help text is [`floors_help`], built from [`FLOOR_FORMS`].
  #[arg(long, value_parser = spec::floor, value_delimiter = ',', value_name = "FLOOR,..", help = floors_help())]
  floors: Vec<FloorSpec>,
  /// The subjects the encoder that made the archive was trained on, comma-separated; scoring a query of one of them is
  /// refused. Without this or `--trained-on-all-but-holdout` the model fit is printed as undeclared.
  #[arg(
    long,
    value_delimiter = ',',
    value_name = "SUBJECT,..",
    conflicts_with = "trained_on_all_but_holdout"
  )]
  trained_on: Vec<String>,
  /// Declare that the model was trained on every subject except the one whose readings are the queries (an archive
  /// exported from the checkpoint that held that subject out); needs `--holdout` or `--loso`.
  #[arg(long)]
  trained_on_all_but_holdout: bool,
  /// How intervals are resampled.
  #[command(flatten)]
  sampling: Sampling,
}

/// The help of `--floors` for `the verdict score` and `the verdict floors`: the forms [`FloorSpec`] reads, taken
/// from [`FLOOR_FORMS`], and the defaults.
///
/// # Examples
///
/// Private to the binary; `the_floors_help_names_every_form_and_the_position_default` in this file's tests shows it.
pub(super) fn floors_help() -> String {
  format!(
    "The floors, comma-separated: {FLOOR_FORMS} [default: length at 0, 1 and 2, position, and each signature when the \
     word pieces are known (an archive's `word_pieces`), leaving out any that a banded or text gallery makes vacuous]"
  )
}

/// One scoring, as `--json` prints it.
#[derive(Debug, Serialize)]
struct Scored {
  /// The held-out subject, or `all` when every reading is a query.
  queries: String,
  /// The scorecard.
  scorecard: Scorecard,
}

/// The whole document `--json` prints.
#[derive(Debug, Serialize)]
struct Document {
  /// The archive scored.
  embeddings: PathBuf,
  /// The gallery.
  gallery: GallerySpec,
  /// Each scoring.
  scored: Vec<Scored>,
  /// The folds summarised, with `--loso`.
  loso: Option<LosoSummary>,
}

/// The query sets of a run: one per subject for `--loso`, the held-out subject's for `--holdout`, else all readings.
///
/// # Errors
///
/// An error naming the subjects when `--holdout` names none of them.
///
/// Note:
///     The pooled set has no name (`None`), so a subject that is itself called `all` is still a held-out subject.
fn scopes(readings: &Readings, args: &Args) -> Result<Vec<(Option<String>, Vec<usize>)>> {
  let subject_rows = |subject: usize| -> Result<(Option<String>, Vec<usize>)> {
    let name = readings.subjects()[subject].clone();
    let row = u32::try_from(subject)?;

    Ok((Some(name), readings.rows_of(row)))
  };

  if args.loso {
    return (0..readings.subjects().len()).map(subject_rows).collect();
  }

  match &args.holdout {
    Some(name) => {
      let subject = readings
        .subjects()
        .iter()
        .position(|known| known == name)
        .ok_or_else(|| {
          eyre!(
            "no subject `{name}` in the archive; it has {}",
            readings.subjects().join(", ")
          )
        })?;

      Ok(vec![subject_rows(subject)?])
    }
    None => Ok(vec![(None, readings.all_rows())]),
  }
}

/// The name of the dataset a number's basis gives: the archive's file name without its extension.
fn dataset_name(path: &Path) -> String {
  path.file_stem().map_or_else(
    || path.display().to_string(),
    |stem| stem.to_string_lossy().into_owned(),
  )
}

/// What the model is declared to have been trained on when `held_out` is the subject whose readings are the queries
/// (`None` when every reading is).
///
/// # Errors
///
/// An error when `--trained-on` names a subject the archive lacks, or `--trained-on-all-but-holdout` has no held-out
/// subject to leave out.
fn model_fit(readings: &Readings, args: &Args, held_out: Option<&str>) -> Result<ModelFit> {
  if args.trained_on_all_but_holdout {
    let held_out = held_out.ok_or_else(|| eyre!("--trained-on-all-but-holdout needs --holdout or --loso"))?;

    return Ok(ModelFit::declared(
      readings.subjects().iter().filter(|name| name.as_str() != held_out),
    ));
  }

  if args.trained_on.is_empty() {
    return Ok(ModelFit::Undeclared);
  }

  if let Some(unknown) = args.trained_on.iter().find(|name| !readings.subjects().contains(name)) {
    return Err(eyre!(
      "--trained-on names `{unknown}`, which the archive lacks; it has {}",
      readings.subjects().join(", ")
    ));
  }

  Ok(ModelFit::declared(args.trained_on.iter().cloned()))
}

/// Scores the archive on the gallery, for every query set the options name, and prints each scorecard.
///
/// # Errors
///
/// An error when the archive cannot be read or lacks `text_vectors` for a text gallery, the holdout is unknown, a
/// floor cannot run on the readings, the store fails, or the run is cancelled.
pub(super) fn run(store: &Store, args: &Args, json: bool, cancel: &Cancel) -> Result<ExitCode> {
  let NpzReadings {
    readings,
    embeddings,
    pieces,
    texts,
  } = NpzReadings::from_npz(&Npz::open(&args.embeddings)?)?;

  let inputs = FloorInputs {
    pieces: pieces.as_ref(),
    features: Vec::new(),
  };

  let floors = print::chosen_floors(&args.floors, args.gallery, &inputs, json);

  // The archive's vectors are normalised once and shared by every fold; the raw matrix is not kept.
  let vectors = Normalised::new(embeddings);
  let text_table = if args.gallery.is_text() {
    let texts = texts.ok_or_else(|| {
      eyre!(
        "a text gallery ranks `text_vectors` (with `text_content_id`), and {} has none",
        args.embeddings.display()
      )
    })?;

    Some((texts.ids, Normalised::new(texts.vectors)))
  } else {
    None
  };
  let (text_ids, universe) = match &text_table {
    Some((ids, table)) => (Some(ids.as_slice()), table),
    None => (None, &vectors),
  };

  let context = ScoringContext {
    dataset: dataset_name(&args.embeddings),
    bootstrap: args.sampling.bootstrap(),
    ..ScoringContext::default()
  };

  let (readings_key, _) = column_readings(store, &readings)?;
  let scopes = scopes(&readings, args)?;

  let mut scored = Vec::with_capacity(scopes.len());

  // One query set at a time: the ranking, each floor and each bootstrap already run on all cores, and a finished
  // scorecard is in the store, so a rerun of a stopped sweep does only the folds that are left.
  for (name, queries) in scopes {
    let held_out = name.as_deref();
    let context = ScoringContext {
      model: model_fit(&readings, args, held_out)?,
      ..context.clone()
    };
    let gallery = galleries::build(args.gallery, &readings, &queries, text_ids)?;
    let request = ScorecardRequest {
      readings_key,
      gallery: &gallery,
      readings: &readings,
      query_vectors: vectors.digest(),
      universe_vectors: universe.digest(),
      floors: &floors,
      inputs: &inputs,
      context: &context,
    };

    let cached = cached_scorecard(
      store,
      &request,
      || Cosine::from_normalised(&gallery, &vectors, universe),
      cancel,
    )?;

    if !json {
      println!("queries: {}", name.as_deref().unwrap_or("all"));
      println!("{}", cached.card);
      println!("{}", print::scorecard_line(&cached));
    }

    scored.push(Scored {
      queries: name.unwrap_or_else(|| "all".to_owned()),
      scorecard: cached.card,
    });
  }

  let loso = args
    .loso
    .then(|| {
      let cards: Vec<Scorecard> = scored.iter().map(|one| one.scorecard.clone()).collect();

      LosoSummary::from_folds(&cards)
    })
    .transpose()?;

  if json {
    emit(&Document {
      embeddings: args.embeddings.clone(),
      gallery: args.gallery,
      scored,
      loso,
    })?;
  } else if let Some(summary) = &loso {
    println!("{summary}");
  }

  Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
mod tests;
