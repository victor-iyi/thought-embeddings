//! `the runs pin|unpin|rm|prune`: keeping and forgetting runs. Forgetting clears pins and removes live folders; it
//! never deletes an artifact. What a collection would then free is printed, and `the store gc --apply` frees it.

use std::process::ExitCode;
use std::time::{Duration, SystemTime};

use color_eyre::eyre::{Result, bail, ensure};
use the::compute::{Settings, runtime::tuning_dir};
use the::runs::pins::{self, PruneOptions};
use the::store::Store;

use crate::output::{emit, human_bytes};

/// `the runs pin RUN --as NAME`.
#[derive(Debug, clap::Args)]
pub struct PinArgs {
  /// The run: a key, a unique prefix, a name, `PLAN#index` or a `keep.<name>` pin.
  run: String,
  /// The name it is kept under, as `keep.<name>`.
  #[arg(long = "as", value_name = "NAME")]
  name: String,
}

/// `the runs unpin NAME`.
#[derive(Debug, clap::Args)]
pub struct UnpinArgs {
  /// The name, without `keep.`.
  name: String,
}

/// `the runs rm (RUN | --plan PLAN) [--apply]`.
#[derive(Debug, clap::Args)]
pub struct RmArgs {
  /// The run: a key, a unique prefix, a name, `PLAN#index` or a `keep.<name>` pin.
  #[arg(required_unless_present = "plan", conflicts_with = "plan")]
  run: Option<String>,
  /// A plan's pin to clear, by name (`plan.<experiment>.<dataset>.<protocol>`).
  #[arg(long)]
  plan: Option<String>,
  /// Change pins and remove the live folder; otherwise only say what would go.
  #[arg(long)]
  apply: bool,
}

/// `the runs prune [--scratch] [--failed] [--older-than 7d] [--local] [--apply]`.
#[derive(Debug, clap::Args)]
#[expect(
  clippy::struct_excessive_bools,
  reason = "each is a flag of the command line, as clap reads it"
)]
pub struct PruneArgs {
  /// Forget scratch runs.
  #[arg(long)]
  scratch: bool,
  /// Forget failed runs.
  #[arg(long)]
  failed: bool,
  /// Only runs last updated longer ago than this: a number and a unit, `s`, `m`, `h` or `d` (`7d`).
  #[arg(long, value_parser = parse_age, value_name = "AGE")]
  older_than: Option<Duration>,
  /// Also remove old tuning folders no device of this machine reports, and old partial downloads.
  #[arg(long)]
  local: bool,
  /// Change pins and remove folders; otherwise only report.
  #[arg(long)]
  apply: bool,
}

/// Keeps a run as `keep.<name>`.
///
/// # Errors
///
/// An unknown run, and the store's error for a name a pin cannot have.
pub fn pin(store: &Store, args: &PinArgs, json: bool) -> Result<ExitCode> {
  let key = the::runs::list::resolve(store, &args.run)?;
  pins::keep(store, &args.name, &key)?;

  let name = format!("{}{}", pins::KEEP_PREFIX, args.name);

  if json {
    emit(&serde_json::json!({ "pin": name, "run": key }))?;
  } else {
    anstream::println!("pinned {name} -> {key}");
  }

  Ok(ExitCode::SUCCESS)
}

/// Clears `keep.<name>`.
///
/// # Errors
///
/// The store's errors.
pub fn unpin(store: &Store, args: &UnpinArgs, json: bool) -> Result<ExitCode> {
  let cleared = pins::unkeep(store, &args.name)?;
  let name = format!("{}{}", pins::KEEP_PREFIX, args.name);

  if json {
    emit(&serde_json::json!({ "pin": name, "cleared": cleared }))?;
  } else if cleared {
    anstream::println!("cleared {name}");
  } else {
    anstream::println!("no pin {name}");
  }

  Ok(ExitCode::SUCCESS)
}

/// Forgets a run, or a plan's pin; without `--apply` only says what would go.
///
/// # Errors
///
/// An unknown run, a run a trainer holds, and the store's errors.
pub fn rm(store: &Store, args: &RmArgs, json: bool) -> Result<ExitCode> {
  if let Some(plan) = &args.plan {
    let name = if plan.starts_with(pins::PLAN_PREFIX) {
      plan.clone()
    } else {
      format!("{}{plan}", pins::PLAN_PREFIX)
    };

    ensure!(store.pinned(&name)?.is_some(), "no plan is pinned as {name}");

    if args.apply {
      pins::forget_plan(store, &name)?;
    }

    if json {
      emit(&serde_json::json!({ "plan": name, "applied": args.apply }))?;
    } else {
      anstream::println!("{} {name}", if args.apply { "cleared" } else { "would clear" });
    }

    return Ok(ExitCode::SUCCESS);
  }

  let Some(run) = &args.run else {
    bail!("name a run, or a plan with --plan");
  };
  let key = the::runs::list::resolve(store, run)?;

  let (pins, live) = if args.apply {
    let forgot = pins::forget(store, &key)?;

    (forgot.pins, forgot.live)
  } else {
    let pins = pins::of_run(store, &key)?.into_iter().map(|(name, _)| name).collect();

    (pins, the::runs::live::folder(store, &key)?.exists())
  };

  if json {
    emit(&serde_json::json!({ "run": key, "pins": pins, "live": live, "applied": args.apply }))?;

    return Ok(ExitCode::SUCCESS);
  }

  let verb = if args.apply { "cleared" } else { "would clear" };

  for name in &pins {
    anstream::println!("{verb} {name}");
  }

  if live {
    anstream::println!(
      "{} the live folder",
      if args.apply { "removed" } else { "would remove" }
    );
  }

  anstream::println!(
    "the artifacts stay until a collection: the same command that started the run finds its segments by their keys"
  );

  Ok(ExitCode::SUCCESS)
}

/// Prunes runs and folders, with `--local` the old local folders too; reports only, unless `--apply`.
///
/// # Errors
///
/// The store's errors and those of listing or removing folders.
pub fn prune(store: &Store, args: &PruneArgs, json: bool) -> Result<ExitCode> {
  let local = if args.local {
    let settings = Settings::in_dir(store.local(the::store::Area::Compute)?);
    let current = tuning_dir(&settings);

    Some(
      current
        .file_name()
        .map_or_default(|name| vec![name.to_string_lossy().into_owned()]),
    )
  } else {
    None
  };

  let options = PruneOptions {
    scratch: args.scratch,
    failed: args.failed,
    older_than: args.older_than,
    local,
    apply: args.apply,
    now: SystemTime::now(),
  };
  let report = pins::prune(store, &options)?;

  if json {
    emit(&report)?;

    return Ok(ExitCode::SUCCESS);
  }

  let verb = if report.applied { "forgot" } else { "would forget" };

  for run in &report.runs {
    anstream::println!("{verb} {} ({}, {})", run.name, run.state, the::runs::pins::id(&run.run));
  }

  for (what, paths) in [
    ("stale live folder", &report.stale),
    ("old tuning folder", &report.tuning),
    ("old partial download", &report.downloads),
  ] {
    for path in paths {
      anstream::println!(
        "{} {what} {}",
        if report.applied { "removed" } else { "would remove" },
        path.display()
      );
    }
  }

  for (area, bytes) in &report.areas {
    anstream::println!("local/{area}: {}", human_bytes(*bytes));
  }

  match &report.collectable {
    Some(gc) => anstream::println!(
      "`the store gc --apply` would now free {}",
      human_bytes(gc.unreachable_bytes)
    ),
    None => anstream::println!("nothing changed: pass --apply"),
  }

  Ok(ExitCode::SUCCESS)
}

/// An age such as `7d`, `12h`, `30m` or `45s`.
///
/// # Errors
///
/// A text that is not a whole number followed by one of those units, or an age too large to hold.
fn parse_age(text: &str) -> Result<Duration, String> {
  let unit = text.chars().last().ok_or("an age such as 7d")?;
  let number: u64 = text[..text.len() - unit.len_utf8()]
    .parse()
    .map_err(|_| format!("`{text}` is not an age such as 7d, 12h, 30m or 45s"))?;

  let seconds = match unit {
    's' => Some(number),
    'm' => number.checked_mul(60),
    'h' => number.checked_mul(3600),
    'd' => number.checked_mul(86_400),
    _ => None,
  };

  seconds
    .map(Duration::from_secs)
    .ok_or_else(|| format!("`{text}` is not an age such as 7d, 12h, 30m or 45s"))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn an_age_is_a_whole_number_and_a_unit() {
    assert_eq!(parse_age("7d"), Ok(Duration::from_hours(7 * 24)));
    assert_eq!(parse_age("12h"), Ok(Duration::from_hours(12)));
    assert_eq!(parse_age("30m"), Ok(Duration::from_mins(30)));
    assert_eq!(parse_age("45s"), Ok(Duration::from_secs(45)));

    for wrong in ["", "7", "d", "7w", "1.5d", "-1d", "99999999999999999999d"] {
      assert!(parse_age(wrong).is_err(), "{wrong}");
    }
  }
}
