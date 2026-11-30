//! How a failed command is shown: `error:` with what went wrong, `caused by:` for each cause that adds something, and
//! `hint:` lines with the next step; with `--json`, one JSON object on stderr instead.
//!
//! A hint comes from one of two places. A command attaches one where it fails ([`Hint::hint`]), or the error is one
//! the CLI knows a next step for ([`known`]: an unknown run, a dataset not built, a device that is not there).

use std::error::Error as StdError;
use std::fmt::{self, Write as _};
use std::sync::atomic::{AtomicBool, Ordering};

use anstyle::{AnsiColor, Style};
use color_eyre::eyre::{self, Report};
use serde::Serialize;
use the::store::WithCauses;

/// Whether the failure is printed as JSON: what `--json` asked, set once the command line is parsed.
static JSON: AtomicBool = AtomicBool::new(false);

/// The style of the `error:` label.
const ERROR: Style = AnsiColor::Red.on_default().bold();

/// The style of the `hint:` label.
const HINT: Style = AnsiColor::Cyan.on_default().bold();

/// A failure with the next steps its command attached: shown as the failure it wraps, with `hint:` lines.
///
/// It reads as the error it wraps: its message is that error's, and its cause is that error's cause, so the chain
/// shows each line once.
///
/// # Examples
///
/// [`Hint::hint`] makes one; the test `a_hint_rides_on_the_report_through_wrapping` shows it.
#[derive(Debug)]
struct Hinted {
  /// The failure.
  failure: Report,
  /// The next steps, in the order they were attached.
  hints: Vec<String>,
}

impl fmt::Display for Hinted {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    fmt::Display::fmt(&self.failure, f)
  }
}

impl StdError for Hinted {
  fn source(&self) -> Option<&(dyn StdError + 'static)> {
    self.failure.source()
  }
}

/// Prints failures as JSON from now on, as `--json` asks.
///
/// # Examples
///
/// `main` calls it with `--json` once the command line is parsed.
pub(crate) fn print_json(json: bool) {
  JSON.store(json, Ordering::Relaxed);
}

/// Attaches a next step to a failure: `.hint("run `the ingest build --dataset zuco1` first")?`.
///
/// # Examples
///
/// ```text
/// store.pin(name, key).hint("`the store ls` lists the artifacts with their keys")?;
/// ```
///
/// The test `a_hint_rides_on_the_report_through_wrapping` attaches one.
pub(crate) trait Hint<T> {
  /// The result, its error carrying `hint` as a line of its own.
  ///
  /// # Errors
  ///
  /// The error it was called on, with the hint.
  fn hint(self, hint: impl fmt::Display) -> eyre::Result<T>;
}

impl<T, E: Into<Report>> Hint<T> for Result<T, E> {
  fn hint(self, hint: impl fmt::Display) -> eyre::Result<T> {
    self.map_err(|error| {
      // A failure hinted twice keeps one wrapper, its hints in order.
      let mut hinted = match error.into().downcast::<Hinted>() {
        Ok(hinted) => hinted,
        Err(failure) => Hinted {
          failure,
          hints: Vec::new(),
        },
      };

      hinted.hints.push(hint.to_string());

      Report::new(hinted)
    })
  }
}

/// A failure as it is shown: the message, the causes that add something, and the next steps.
///
/// # Examples
///
/// The test `a_cause_the_message_already_says_is_not_repeated` builds one.
#[derive(Debug, Serialize)]
struct Failure {
  /// What went wrong, about what.
  message: String,
  /// Why, outermost first; a cause the line before already ends with is left out.
  causes: Vec<String>,
  /// What to do next.
  hints: Vec<String>,
}

impl Failure {
  /// The failure of `error`, with the hints its commands attached and those [`known`] adds.
  ///
  /// Its lines are [`WithCauses::lines`], so a failure shows the same causes here as in any other place that keeps an
  /// error as text.
  ///
  /// # Examples
  ///
  /// The test `two_and_three_causes_keep_a_cause_that_is_only_inside_the_line_before` shows two chains.
  fn of(error: &(dyn StdError + 'static)) -> Self {
    let mut hints = Vec::new();

    for error in std::iter::successors(Some(error), |&error| error.source()) {
      // A hinted failure reads as the failure it wraps, which the chain then skips: its own next step is read here.
      if let Some(hinted) = error.downcast_ref::<Hinted>() {
        hints.extend(hinted.hints.iter().cloned());
        hints.extend(known(hinted.failure.as_ref()));
      }

      if let Some(hint) = known(error)
        && !hints.contains(&hint)
      {
        hints.push(hint);
      }
    }

    let mut lines = WithCauses(error).lines();

    Self {
      message: lines.next().unwrap_or_default(),
      causes: lines.collect(),
      hints,
    }
  }

  /// The failure as text, its labels styled when `styled`.
  fn text(&self, styled: bool) -> String {
    let paint = |style: Style, label: &str| {
      if styled {
        format!("{style}{label}{style:#}")
      } else {
        label.to_owned()
      }
    };

    let mut text = format!("{} {}\n", paint(ERROR, "error:"), self.message);

    for cause in &self.causes {
      let _ = writeln!(text, "  caused by: {cause}");
    }

    for hint in &self.hints {
      let _ = writeln!(text, "{} {hint}", paint(HINT, "hint:"));
    }

    text
  }
}

/// Prints `report` on stderr, as text or, after `--json`, as `{"error": {"message", "causes", "hints"}}`.
///
/// The labels are coloured as `--color` and `NO_COLOR` decide for stderr.
///
/// # Examples
///
/// `main` calls it for the error a command returned; the test `a_failure_prints_as_json_with_its_parts` shows the
/// JSON form.
pub(crate) fn print(report: &Report) {
  let failure = Failure::of(report.as_ref());

  if JSON.load(Ordering::Relaxed) {
    let document = serde_json::json!({ "error": failure });

    anstream::eprintln!("{document}");
  } else {
    // anstream strips the styles when stderr is not to be coloured.
    anstream::eprint!("{}", failure.text(true));
  }
}

/// The next step the CLI knows for `error`, by what the error is.
///
/// # Examples
///
/// The test `an_unknown_run_and_a_dataset_not_built_get_their_next_step` shows two.
fn known(error: &(dyn StdError + 'static)) -> Option<String> {
  use the::compute::ComputeError;
  use the::runs::RunsError;
  use the::store::StoreError;
  use the::view::ViewError;

  if let Some(error) = error.downcast_ref::<RunsError>() {
    return match error {
      RunsError::UnknownRun { .. } => Some("`the runs ls` lists the runs this store knows".to_owned()),
      RunsError::AmbiguousRun { .. } => Some("give more of the key; `the runs ls` lists the runs' keys".to_owned()),
      RunsError::NotLive { .. } => {
        Some("only a run training on this machine takes requests; `the runs ls --state running` lists them".to_owned())
      }
      RunsError::LiveRun { run } => Some(format!("stop it first: `the runs stop {}`", the::runs::pins::id(run))),
      _ => None,
    };
  }

  if let Some(ViewError::NotBuilt(dataset)) = error.downcast_ref::<ViewError>() {
    return Some(format!(
      "build it first: `the ingest build --dataset {dataset}` (add `--fetch` to download its files)"
    ));
  }

  if let Some(ComputeError::NoDevice(_)) = error.downcast_ref::<ComputeError>() {
    return Some("`the devices ls` lists the devices this build can open".to_owned());
  }

  if let Some(the::hub::HubError::Unknown { .. }) = error.downcast_ref::<the::hub::HubError>() {
    return Some("`the models ls` lists the registry's models".to_owned());
  }

  if let Some(StoreError::NoDefaultRoot) = error.downcast_ref::<StoreError>() {
    return Some("pass `--store DIR`, or set `THE_STORE` to an absolute path".to_owned());
  }

  None
}

#[cfg(test)]
mod tests {
  use color_eyre::eyre::{WrapErr as _, eyre};
  use the::runs::RunsError;
  use the::view::ViewError;

  use super::*;

  #[test]
  fn a_hint_rides_on_the_report_through_wrapping() {
    let failed: eyre::Result<()> = Err(eyre!("no floor was asked for"))
      .hint("name one with `--floors length:1`")
      .hint("`the verdict floors --help` lists the floors");
    let report = failed
      .wrap_err("cannot score")
      .err()
      .unwrap_or_else(|| eyre!("it failed"));
    let failure = Failure::of(report.as_ref());

    assert_eq!(failure.message, "cannot score");
    assert_eq!(failure.causes, ["no floor was asked for"]);
    assert_eq!(
      failure.hints,
      [
        "name one with `--floors length:1`",
        "`the verdict floors --help` lists the floors"
      ]
    );
  }

  #[test]
  fn a_cause_the_message_already_says_is_not_repeated() {
    let io = std::io::Error::new(std::io::ErrorKind::NotFound, "no such file");
    let report = Report::new(io)
      .wrap_err("cannot read x.npz: no such file")
      .wrap_err("cannot score x.npz");
    let failure = Failure::of(report.as_ref());

    assert_eq!(failure.message, "cannot score x.npz");
    assert_eq!(failure.causes, ["cannot read x.npz: no such file"]);

    let text = failure.text(false);

    assert_eq!(
      text,
      "error: cannot score x.npz\n  caused by: cannot read x.npz: no such file\n"
    );
    assert!(!text.contains("Location") && !text.contains("Report"), "{text}");
  }

  #[test]
  fn two_and_three_causes_keep_a_cause_that_is_only_inside_the_line_before() {
    let io = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied");
    let two = Report::new(io)
      .wrap_err("the folder denied/ is not a store")
      .wrap_err("cannot open the store");
    let failure = Failure::of(two.as_ref());

    assert_eq!(failure.message, "cannot open the store");
    assert_eq!(failure.causes, ["the folder denied/ is not a store", "denied"]);

    let io = std::io::Error::new(std::io::ErrorKind::NotFound, "no such file");
    let three = Report::new(io)
      .wrap_err("cannot read x.npz: no such file")
      .wrap_err("cannot load the embeddings")
      .wrap_err("cannot score x.npz");
    let failure = Failure::of(three.as_ref());

    assert_eq!(failure.message, "cannot score x.npz");
    assert_eq!(
      failure.causes,
      ["cannot load the embeddings", "cannot read x.npz: no such file"]
    );
    assert_eq!(
      failure.causes.join(": "),
      WithCauses(three.as_ref())
        .lines()
        .skip(1)
        .collect::<Vec<_>>()
        .join(": "),
      "the CLI and every other reader of a chain keep the same lines"
    );
  }

  #[test]
  fn an_unknown_run_and_a_dataset_not_built_get_their_next_step() {
    let unknown = Report::new(RunsError::UnknownRun { id: "nope".to_owned() });
    let failure = Failure::of(unknown.as_ref());

    assert!(failure.message.contains("`nope`"), "{failure:?}");
    assert_eq!(failure.hints, ["`the runs ls` lists the runs this store knows"]);

    let unbuilt = Report::new(ViewError::NotBuilt("zuco1".into())).wrap_err("cannot rank the floors");
    let failure = Failure::of(unbuilt.as_ref());

    assert_eq!(failure.causes, ["dataset zuco1 is not built in this store"]);
    assert!(
      failure
        .hints
        .iter()
        .any(|hint| hint.contains("the ingest build --dataset zuco1")),
      "{failure:?}"
    );
  }

  #[test]
  fn a_failure_prints_as_json_with_its_parts() -> Result<(), serde_json::Error> {
    let failure = Failure {
      message: "no run is known as `nope`".to_owned(),
      causes: Vec::new(),
      hints: vec!["`the runs ls` lists the runs this store knows".to_owned()],
    };
    let document = serde_json::to_value(serde_json::json!({ "error": failure }))?;

    assert_eq!(document["error"]["message"], "no run is known as `nope`");
    assert_eq!(
      document["error"]["hints"][0],
      "`the runs ls` lists the runs this store knows"
    );
    assert!(document["error"]["causes"].as_array().is_some_and(Vec::is_empty));

    Ok(())
  }
}
