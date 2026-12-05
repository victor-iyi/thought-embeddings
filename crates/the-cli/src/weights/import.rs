//! `the weights import`: a checkpoint is loaded into the model a recipe builds over a dataset's montage.
//!
//! The model's sizes come from the recipe, its electrode basis and sampling rate from the dataset's frame, and the
//! width of its head from the recipe's text model, as a run would build it. The file is checked against all of
//! that: a tensor the model lacks, or one the file has no place for, is an error unless `--partial` says otherwise.

use std::path::PathBuf;
use std::process::ExitCode;

use color_eyre::eyre::{Result, WrapErr as _, bail, ensure, eyre};
use serde::Serialize;
use the::compute::DeviceSpec;
use the::compute::burn::module::Module as _;
use the::hub::source::ModelSpec;
use the::nn::config::ModelKind;
use the::nn::weights::{self, Format, LoadOptions, LoadReport, Naming, SaveOptions};
use the::store::{Cancel, Key};
use the::train::Recipe;
use the::train::catalog::ProtocolName;
use the::train::contrastive::model_for;

use super::check::{self, Checked, Fold};
use crate::Cli;
use crate::closed::{closed, device, one_of};
use crate::host::open_local_store;
use crate::output::emit;
use crate::report::Hint as _;
use crate::train::compute;
use the::train::EmbedRole;

/// `the weights import FILE --from torch|safetensors --model KIND --recipe FILE --dataset ID ...`.
#[derive(Debug, clap::Args)]
pub struct ImportArgs {
  /// The checkpoint.
  file: PathBuf,
  /// Where it comes from: a `PyTorch` state dict, or a safetensors file with Burn's names or `PyTorch`'s.
  #[arg(long = "from", value_parser = one_of(&[Format::Torch, Format::Safetensors]))]
  source: Format,
  /// The kind of model it is loaded into: the recipe's `model.kind`.
  #[arg(long, value_parser = closed::<ModelKind>())]
  model: ModelKind,
  /// The recipe that sizes the model.
  #[arg(long, value_name = "FILE")]
  recipe: PathBuf,
  /// The dataset whose montage and sampling rate the model is built over, by id.
  #[arg(long)]
  dataset: String,
  /// The names the file's tensors carry [default: what the file says, else `PyTorch`'s for a `torch` file].
  #[arg(long, value_parser = closed::<Naming>())]
  naming: Option<Naming>,
  /// Allow tensors the file lacks (they keep their initial values).
  #[arg(long)]
  partial: bool,
  /// Write the loaded model as a burnpack to this file.
  #[arg(long, value_name = "FILE")]
  out: Option<PathBuf>,
  /// The device that builds the model, as `the devices ls` names it [default: flex].
  #[arg(long, value_parser = device::<DeviceSpec>())]
  device: Option<DeviceSpec>,
  /// Compare the imported model's embeddings with a reference `.npz` (one `the embed` wrote), unit by unit: the
  /// dataset's units are embedded with the model and each is compared with the file's. Exits 1 when a value is off
  /// by more than 1e-4.
  #[arg(long, value_name = "FILE.npz", requires = "held_out")]
  check: Option<PathBuf>,
  /// With `--check`: the held-out subject of the fold the file was made on.
  #[arg(long, value_name = "SUBJECT", requires = "check")]
  held_out: Option<String>,
  /// With `--check`: the catalogue protocol that splits the fold [default: the only one].
  #[arg(long, requires = "check", value_parser = closed::<ProtocolName>())]
  protocol: Option<ProtocolName>,
  /// With `--check`: the run seed the embeddings are keyed with. It does not choose the fold: the split comes from
  /// the `--protocol`'s own split seed.
  #[arg(long, default_value_t = 0, requires = "check")]
  seed: u64,
  /// With `--check`: which readings of the fold are compared.
  #[arg(long, value_parser = closed::<EmbedRole>(), default_value_t = EmbedRole::All, requires = "check")]
  role: EmbedRole,
  /// With `--check`: the tasks the run was split over [default: the tasks the reference's rows carry, else every task
  /// of the dataset]. Name them when the reference holds only some of the run's tasks.
  #[arg(long, value_delimiter = ',', value_name = "TASK,..", requires = "check")]
  tasks: Option<Vec<String>>,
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
  let compute = compute(&store, Some(args.device.unwrap_or(DeviceSpec::FLEX)))?;

  let text_dim = text_dim(recipe.text.model())?;
  let model = model_for(&store, &recipe, &args.dataset, text_dim, 0, &compute, cancel)?.model;

  let options = LoadOptions {
    naming: args.naming,
    partial: args.partial,
    ..LoadOptions::default()
  };
  let (model, report) = weights::load(model, &args.file, &options, &compute)?;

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
        protocol: args.protocol.map(ProtocolName::name),
        seed: args.seed,
        roles: args.role.roles(),
        tasks: args.tasks.as_deref(),
      };

      // Embedded as a run's held-out rows are, by a copy that records no graph: the model as built records one on the
      // training device, whose forward does not reproduce those rows bit for bit.
      Some(check::run(
        &store,
        &recipe,
        &model.valid(),
        &compute,
        &fold,
        file,
        cancel,
      )?)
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
    from: args.source.name(),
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

  let found = Format::of(kind);

  if found != args.source {
    return Err(eyre!(
      "{} is a {} file, not the {} file `--from {}` names",
      args.file.display(),
      found.name(),
      args.source.name(),
      args.source.name()
    ))
    .hint(format!(
      "`the weights inspect {}` shows what the file holds",
      args.file.display()
    ));
  }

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
