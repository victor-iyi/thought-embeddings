//! The command line of a bench target: which benchmarks run, how, and what happens to the result.
//!
//! `cargo bench` starts a bench target with `--bench` and whatever follows `--`; `cargo test --benches` starts it
//! with nothing. So a run without `--bench` is a quick run: a smoke test, not a measurement.
//!
//! ```
//! use the_bench::Options;
//!
//! let options = Options::parse(["--bench", "--no-save", "blake3"].map(String::from))?;
//! assert!(!options.quick && !options.save);
//! assert!(options.matches("blake3/one-core") && !options.matches("publish/12x1MiB/plain"));
//!
//! let smoke = Options::parse(Vec::new())?;
//! assert!(smoke.quick && !smoke.save, "without --bench every benchmark runs once and nothing is saved");
//! # Ok::<(), the_bench::BenchError>(())
//! ```

use serde::{Deserialize, Serialize};

use crate::error::BenchError;

/// What `--help` prints, and what follows a command-line error.
pub const USAGE: &str = "\
usage: cargo bench -p the-bench [--bench <suite>] -- [options] [filter ...]

  filter         run only the benchmarks whose name contains one of these
  --quick        run every benchmark once on tiny inputs; save and compare nothing
  --no-save      measure and print, record nothing
  --json         print the report as JSON instead of a table
  --corpus <id>  let the corpus suite build this dataset (may be repeated)
  --hash-beside-parse  build the corpus with a source hashed beside a parse that reads by address
  --help         print this text";

/// How one run of a suite behaves. Saved in the report, so a report says how it was measured.
#[expect(
  clippy::struct_excessive_bools,
  reason = "independent command-line flags, not the states of one machine"
)]
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Options {
  /// Run only the benchmarks whose name contains one of these; empty runs them all.
  pub filters: Vec<String>,
  /// Run every benchmark once on tiny inputs, with no warm-up: proof that it runs, not a measurement.
  pub quick: bool,
  /// Save the report to the store and move the `bench-history` and `bench-latest` pins to it. Never set in quick mode.
  pub save: bool,
  /// Print the report as JSON instead of a table.
  pub json: bool,
  /// The datasets the corpus suite may build from their real source folders.
  pub corpus: Vec<String>,
  /// Build the corpus with the engine's `hash_beside_parse` option on.
  #[serde(default)]
  pub hash_beside_parse: bool,
  /// Set in the child of a process benchmark: the one benchmark this process runs.
  #[serde(skip)]
  pub child: Option<String>,
  /// Set in the child that counts the heap of a process benchmark; the other child times it, with counting off.
  #[serde(skip)]
  pub child_heap: bool,
  /// `--help` was given: print [`USAGE`] and measure nothing.
  #[serde(skip)]
  pub help: bool,
  /// A filter must be a benchmark's whole name, not a part of it: what a test that runs one row sets, so the rows
  /// whose names hold that name do not run too.
  #[serde(skip)]
  pub exact: bool,
}

impl Options {
  /// A full run, as `cargo bench` starts one: every benchmark, measured, saved and compared.
  #[must_use]
  pub fn full() -> Self {
    Self {
      save: true,
      ..Self::default()
    }
  }

  /// A quick run, as `cargo test --benches` starts one: every benchmark once, nothing saved.
  #[must_use]
  pub fn quick() -> Self {
    Self {
      quick: true,
      ..Self::default()
    }
  }

  /// Reads the arguments of a bench target (the program name already skipped).
  ///
  /// # Errors
  ///
  /// [`BenchError::Usage`] for an option the harness does not know, or one that lacks its value.
  pub fn parse(args: impl IntoIterator<Item = String>) -> Result<Self, BenchError> {
    let mut options = Self::default();
    let (mut started_by_cargo_bench, mut quick, mut no_save) = (false, false, false);
    let mut args = args.into_iter();

    while let Some(arg) = args.next() {
      match arg.as_str() {
        "--bench" => started_by_cargo_bench = true,
        "--quick" => quick = true,
        "--no-save" => no_save = true,
        "--json" => options.json = true,
        "--help" | "-h" => options.help = true,
        "--corpus" => options.corpus.push(value_of("--corpus", args.next())?),
        "--hash-beside-parse" => options.hash_beside_parse = true,
        "--child" => options.child = Some(value_of("--child", args.next())?),
        "--child-heap" => options.child_heap = true,
        option if option.starts_with('-') => return Err(BenchError::Usage(format!("unknown option {option:?}"))),
        _ => options.filters.push(arg),
      }
    }

    options.quick = quick || !started_by_cargo_bench;
    // A child only measures; its parent owns the report.
    options.save = !no_save && !options.quick && options.child.is_none();

    Ok(options)
  }

  /// [`Options::parse`] over this process's own arguments.
  ///
  /// # Errors
  ///
  /// As [`Options::parse`].
  pub fn from_env() -> Result<Self, BenchError> {
    Self::parse(
      std::env::args_os()
        .skip(1)
        .map(|arg| arg.to_string_lossy().into_owned()),
    )
  }

  /// Whether the filters let the benchmark `name` run.
  #[must_use]
  pub fn matches(&self, name: &str) -> bool {
    self.filters.is_empty()
      || self.filters.iter().any(|filter| {
        if self.exact {
          name == filter
        } else {
          name.contains(filter.as_str())
        }
      })
  }

  /// The arguments that make this executable run only the process benchmark `name`, in the same mode as this run:
  /// timed, or with `counted` its heap counted.
  pub(crate) fn child_args(&self, name: &str, counted: bool) -> Vec<String> {
    let mode = if self.quick { "--quick" } else { "--bench" };
    let mut args = vec![mode.to_owned(), "--child".to_owned(), name.to_owned()];

    if counted {
      args.push("--child-heap".to_owned());
    }

    for id in &self.corpus {
      args.extend(["--corpus".to_owned(), id.clone()]);
    }

    if self.hash_beside_parse {
      args.push("--hash-beside-parse".to_owned());
    }

    args
  }
}

/// The value that must follow `option`.
fn value_of(option: &str, value: Option<String>) -> Result<String, BenchError> {
  value.ok_or_else(|| BenchError::Usage(format!("{option} needs a value")))
}

#[cfg(test)]
mod tests {
  use super::*;

  /// Parses a command line written as words.
  fn parse(words: &[&str]) -> Result<Options, BenchError> {
    Options::parse(words.iter().map(|&word| word.to_owned()))
  }

  #[test]
  fn a_run_is_quick_unless_cargo_bench_started_it() -> Result<(), BenchError> {
    assert!(parse(&[])?.quick, "cargo test --benches passes nothing");
    assert!(!parse(&["--bench"])?.quick);
    assert!(parse(&["--bench", "--quick"])?.quick, "--quick wins");

    Ok(())
  }

  #[test]
  fn a_quick_run_never_saves_and_a_full_one_saves_unless_told_not_to() -> Result<(), BenchError> {
    assert!(parse(&["--bench"])?.save);
    assert!(!parse(&["--bench", "--no-save"])?.save);
    assert!(!parse(&["--bench", "--quick"])?.save);
    assert!(!parse(&[])?.save);

    assert_eq!(parse(&["--bench"])?, Options::full());
    assert_eq!(parse(&[])?, Options::quick());

    Ok(())
  }

  #[test]
  fn the_filter_keeps_benchmarks_whose_name_contains_any_of_its_words() -> Result<(), BenchError> {
    let all = parse(&["--bench"])?;
    assert!(all.matches("blake3/one-core") && all.matches("anything"));

    let some = parse(&["--bench", "blake3", "publish/12x"])?;
    assert_eq!(some.filters, ["blake3", "publish/12x"]);
    assert!(some.matches("blake3/all-cores"));
    assert!(some.matches("publish/12x1MiB/plain"));
    assert!(!some.matches("publish/64x64KiB/plain"));
    assert!(!some.matches("BLAKE3/one-core"), "the match is case-sensitive");

    Ok(())
  }

  #[test]
  fn flags_and_their_values_are_read_in_any_order() -> Result<(), BenchError> {
    let options = parse(&[
      "--corpus",
      "zuco1",
      "--json",
      "--bench",
      "--corpus",
      "zuco2",
      "--child",
      "corpus/build",
    ])?;

    assert!(options.json);
    assert_eq!(options.corpus, ["zuco1", "zuco2"]);
    assert_eq!(options.child.as_deref(), Some("corpus/build"));
    assert!(parse(&["-h"])?.help && parse(&["--help"])?.help);

    Ok(())
  }

  #[test]
  fn an_unknown_option_or_a_missing_value_is_a_usage_error_that_shows_the_usage() {
    for words in [&["--nope"][..], &["--corpus"], &["--bench", "--child"]] {
      let error = parse(words).err().map_or_default(|error| error.to_string());

      assert!(error.contains("usage: cargo bench"), "{words:?}: {error}");
    }
  }

  #[test]
  fn a_child_is_started_in_its_parents_mode_with_its_parents_datasets() -> Result<(), BenchError> {
    let full = parse(&["--bench", "--corpus", "zuco1", "--json", "filter"])?;

    assert_eq!(
      full.child_args("corpus/build", false),
      ["--bench", "--child", "corpus/build", "--corpus", "zuco1"]
    );

    let quick = parse(&[])?;
    assert_eq!(quick.child_args("a/b", false), ["--quick", "--child", "a/b"]);
    assert_eq!(
      quick.child_args("a/b", true),
      ["--quick", "--child", "a/b", "--child-heap"]
    );

    let child = Options::parse(full.child_args("corpus/build", false))?;
    assert_eq!(child.child.as_deref(), Some("corpus/build"));
    assert!(!child.quick && child.filters.is_empty() && !child.child_heap);
    assert!(!child.save, "a child measures; its parent saves");

    let counting = Options::parse(full.child_args("corpus/build", true))?;
    assert!(counting.child_heap && !counting.save);

    Ok(())
  }

  #[test]
  fn the_child_and_help_flags_are_not_part_of_a_saved_report() -> Result<(), Box<dyn std::error::Error>> {
    let options = parse(&["--bench", "--child", "x", "--child-heap", "--help", "blake3"])?;
    let saved: Options = serde_json::from_str(&serde_json::to_string(&options)?)?;

    assert_eq!(saved.child, None);
    assert!(!saved.child_heap);
    assert!(!saved.help);
    assert_eq!(saved.filters, ["blake3"]);

    Ok(())
  }
}
