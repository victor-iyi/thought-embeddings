//! `the weights import`: a checkpoint loaded into the model a recipe builds over a dataset's montage.
//!
//! The model's sizes come from the recipe, its electrode basis and sampling rate from the dataset's frame, and the
//! width of its head from the recipe's text model, as a run would build it. The file is checked against all of
//! that: a tensor the model lacks, or one the file has no place for, is an error unless `--partial` says otherwise.
//! A checkpoint of the Python system (`zte`) is the Python-equivalent arm's, and nothing else's.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::ValueEnum;
use clap::builder::PossibleValuesParser;
use color_eyre::eyre::{Result, WrapErr as _, bail, ensure};
use serde::Serialize;
use the::formats::FormatKind;
use the::hub::source::ModelSpec;
use the::nn::config::ModelConfig;
use the::nn::model::Model;
use the::nn::weights::{self, Format, LoadOptions, LoadReport, SaveOptions};
use the::store::{Cancel, Key};
use the::train::Recipe;
use the::train::contrastive::model_for;

use super::NamingArg;
use super::check::{self, Checked, Fold};
use crate::Cli;
use crate::embed::RoleArg;
use crate::host::open_local_store;
use crate::output::emit;
use crate::train::compute;

/// Where a checkpoint comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum Origin {
  /// A checkpoint of the Python system: a pickled dict whose `model` key holds the state dict.
  Zte,
  /// A `PyTorch` state dict.
  Torch,
  /// A safetensors file, with Burn's names or `PyTorch`'s.
  Safetensors,
}

/// `the weights import FILE --from zte|torch|safetensors --model KIND --recipe FILE --dataset ID ...`.
#[derive(Debug, clap::Args)]
pub struct ImportArgs {
  /// The checkpoint.
  file: PathBuf,
  /// Where it comes from.
  #[arg(long = "from", value_enum)]
  source: Origin,
  /// The kind of model it is loaded into: the recipe's `model.kind`.
  #[arg(long, value_parser = PossibleValuesParser::new(ModelConfig::KINDS))]
  model: String,
  /// The recipe that sizes the model.
  #[arg(long, value_name = "FILE")]
  recipe: PathBuf,
  /// The dataset whose montage and sampling rate the model is built over, by id.
  #[arg(long)]
  dataset: String,
  /// The names the file's tensors carry [default: what the file says, else `PyTorch`'s for a `torch` file].
  #[arg(long, value_enum)]
  naming: Option<NamingArg>,
  /// Allow tensors the file lacks (they keep their initial values).
  #[arg(long)]
  partial: bool,
  /// Write the loaded model as a burnpack to this file.
  #[arg(long, value_name = "PATH")]
  out: Option<PathBuf>,
  /// The device that builds the model [default: flex].
  #[arg(long)]
  device: Option<String>,
  /// Compare the imported model's embeddings with the Python system's, from this `.npz`: the dataset's units are
  /// embedded with the model and each is compared with the file's. Exits 1 when a value is off by more than 1e-4.
  #[arg(long, value_name = "FILE.npz", requires = "held_out")]
  check: Option<PathBuf>,
  /// With `--check`: the held-out subject of the fold the file was made on.
  #[arg(long, value_name = "SUBJECT", requires = "check")]
  held_out: Option<String>,
  /// With `--check`: the catalogue protocol that splits the fold [default: the only one].
  #[arg(long, requires = "check")]
  protocol: Option<String>,
  /// With `--check`: the run seed the embeddings are keyed with. It does not choose the fold: the split comes from
  /// the `--protocol`'s own split seed.
  #[arg(long, default_value_t = 0, requires = "check")]
  seed: u64,
  /// With `--check`: which readings of the fold are compared.
  #[arg(long, value_enum, default_value_t = RoleArg::All, requires = "check")]
  role: RoleArg,
}

/// What `import --json` prints.
#[derive(Debug, Serialize)]
struct Printed {
  /// The checkpoint.
  file: PathBuf,
  /// Where it came from.
  from: &'static str,
  /// How many tensors applied.
  applied: usize,
  /// The model's tensors the file lacked.
  missing: Vec<String>,
  /// The file's tensors the model has no place for.
  unused: Vec<String>,
  /// The weights digest of the loaded model.
  digest: Key,
  /// The burnpack written with `--out`.
  out: Option<PathBuf>,
  /// What `--check` found.
  #[serde(skip_serializing_if = "Option::is_none")]
  check: Option<Checked>,
}

/// Loads the checkpoint into the model and reports what applied.
///
/// # Errors
///
/// A `--check` file that does not read or a fold that cannot be made; a recipe of another model kind than `--model`;
/// a dataset that is not built or has no electrode positions; a text model that embeds nothing; a file that is not the
/// container `--from` names; and the library's errors for tensors that do not fit.
pub fn import(cli: &Cli, args: &ImportArgs, cancel: &Cancel) -> Result<ExitCode> {
  let text = std::fs::read_to_string(&args.recipe)
    .wrap_err_with(|| format!("cannot read the recipe {}", args.recipe.display()))?;
  let recipe = Recipe::parse(&text).wrap_err_with(|| format!("the recipe {}", args.recipe.display()))?;
  let config = recipe.model.config();

  ensure!(
    config.kind() == args.model,
    "the recipe builds the {} model, not the {} one",
    config.kind(),
    args.model
  );
  check_container(args)?;

  let store = open_local_store(cli)?;
  let compute = compute(&store, Some(args.device.as_deref().unwrap_or("flex")))?;

  let text_dim = text_dim(recipe.text.model())?;
  let model = model_for(&store, &recipe, &args.dataset, text_dim, 0, &compute, cancel)?.model;

  let (model, report) = match (args.source, model) {
    (Origin::Zte, Model::Legacy(arm)) => {
      let (arm, report) = the::nn::legacy::import_zte(arm, &args.file, &compute)?;

      (Model::Legacy(arm), report)
    }
    (Origin::Zte, Model::Encoder(_)) => {
      bail!("a checkpoint of the Python system is the Python-equivalent arm's: use `--model legacy`")
    }
    (_, model) => {
      let options = LoadOptions {
        naming: args.naming.map(Into::into),
        partial: args.partial,
        ..LoadOptions::default()
      };

      weights::load(model, &args.file, &options, &compute)?
    }
  };

  let digest = weights::digest(&model)?;

  if let Some(out) = &args.out {
    weights::save_staged(out, |staged| {
      weights::save(&model, None, staged, Format::Bpk, &SaveOptions::default())
    })?;
  }

  let checked = match (&args.check, &args.held_out) {
    (Some(file), Some(held_out)) => {
      let fold = Fold {
        dataset: &args.dataset,
        held_out,
        protocol: args.protocol.as_deref(),
        seed: args.seed,
        roles: &args.role.roles(),
      };

      Some(check::run(&store, &recipe, &model, &compute, &fold, file, cancel)?)
    }
    _ => None,
  };
  let within = checked.as_ref().is_none_or(|checked| checked.within_tolerance);
  let printed = printed(args, &report, digest, checked);

  if cli.json {
    emit(&printed)?;
  } else {
    anstream::println!(
      "{}: {} tensor(s) applied, {} missing, {} not used; weights digest {}",
      args.file.display(),
      printed.applied,
      printed.missing.len(),
      printed.unused.len(),
      printed.digest
    );

    for name in &printed.missing {
      anstream::println!("  missing {name}");
    }

    for name in &printed.unused {
      anstream::println!("  not used {name}");
    }

    if let Some(out) = &printed.out {
      anstream::println!("wrote {}", out.display());
    }

    if let Some(checked) = &printed.check {
      check::print(checked);
    }
  }

  Ok(if within { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

/// The document `--json` prints, from what the load reported.
fn printed(args: &ImportArgs, report: &LoadReport, digest: Key, check: Option<Checked>) -> Printed {
  Printed {
    file: args.file.clone(),
    from: match args.source {
      Origin::Zte => "zte",
      Origin::Torch => "torch",
      Origin::Safetensors => "safetensors",
    },
    applied: report.applied.len(),
    missing: report.missing.clone(),
    unused: report.unused.clone(),
    digest,
    out: args.out.clone(),
    check,
  }
}

/// Refuses a file that is not the container `--from` names.
///
/// # Errors
///
/// The file does not inspect, or is another container.
fn check_container(args: &ImportArgs) -> Result<()> {
  let kind = the::formats::inspect(&args.file)
    .wrap_err_with(|| format!("cannot read {}", args.file.display()))?
    .format;

  let expected = match args.source {
    Origin::Zte | Origin::Torch => FormatKind::Torch,
    Origin::Safetensors => FormatKind::Safetensors,
  };

  ensure!(
    kind == expected,
    "{} is {kind:?}, not the {expected:?} file `--from` names",
    args.file.display()
  );

  Ok(())
}

/// The width of the vectors the recipe's text model makes: the width of the model's head.
///
/// # Errors
///
/// The model is not in the registry, or embeds nothing.
fn text_dim(model: &str) -> Result<usize> {
  let registry = the::hub::Registry::find()?;
  let entry = registry.get(model)?;

  match entry.spec {
    ModelSpec::TextEncoder { dim, .. } | ModelSpec::StaticEmbedding { dim, .. } => Ok(dim as usize),
    _ => bail!("{model} embeds no text, so a model has no head width to match"),
  }
}
