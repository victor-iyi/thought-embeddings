//! Tests of `the bench`: which suites run, what is saved and how an interrupt or a failed suite ends the run.

use the_bench::{BenchError, Suite};

use super::*;

/// A suite of one benchmark that does nothing.
fn nothing(suite: &mut Suite) -> Result<(), BenchError> {
  suite.bench("nothing/at-all", |b| b.iter(|| 0_u8))
}

/// A quick run of [`nothing`] in a scratch store.
fn quick_run(named: Named) -> Result<Run> {
  let root = tempfile::tempdir()?;
  let home = Home::in_store(Store::open(root.path())?);

  Ok(the_bench::run_in(
    &home,
    named.name.name(),
    named.run,
    &Options::quick(),
  )?)
}

#[test]
fn every_suite_of_the_build_but_corpus_runs_by_default_and_can_be_named() {
  let names: Vec<SuiteName> = suites().map(|named| named.name).collect();

  assert!(
    names.contains(&SuiteName::Store) && names.contains(&SuiteName::View),
    "{names:?}"
  );
  assert!(!names.contains(&SuiteName::Corpus));
  assert_eq!(names.len() + 1, the_bench::suites::built().count());

  for name in names {
    assert_eq!(suite(name.name()).map(|named| named.name), Ok(name));
  }
}

#[test]
fn a_suite_this_command_leaves_out_is_refused_with_the_command_that_runs_it() {
  let corpus = suite("corpus").err().unwrap_or_default();

  assert!(
    corpus.contains("cargo bench -p the-bench --bench corpus -- --corpus <id>"),
    "{corpus}"
  );

  for fixture in SuiteName::ALL.into_iter().filter(|name| name.needs_fixtures()) {
    let name = fixture.name();
    // The refusal's words, checked whatever features this build has.
    let why = left_out(name);

    assert!(
      why.contains(&format!("cargo bench -p the-bench --bench {name}")),
      "{why}"
    );
    assert!(why.contains("--features fixtures"), "{why}");
    assert!(why.contains(&format!("bench --suite {name}")), "{why}");

    // A build with the-bench's `fixtures` feature has the suite; any other refuses it with those words.
    match suite(name) {
      Ok(named) => assert_eq!(named.name, fixture),
      Err(refused) => assert_eq!(refused, why),
    }
  }

  let unknown = suite("nope").err().unwrap_or_default();
  assert!(
    unknown.contains("no such suite") && unknown.contains("store"),
    "{unknown}"
  );
}

#[test]
fn a_full_run_saves_unless_told_not_to_and_a_quick_run_never_saves() {
  let args = |quick, no_save| Args {
    suites: Vec::new(),
    quick,
    no_save,
    filters: vec!["blake3".to_owned()],
  };

  assert_eq!(
    options(&args(false, false), false),
    Options {
      filters: vec!["blake3".to_owned()],
      ..Options::full()
    }
  );

  assert!(!options(&args(false, true), false).save);
  assert!(!options(&args(false, true), false).quick, "--no-save still measures");

  let quick = options(&args(true, false), true);
  assert!(quick.quick && !quick.save && quick.json);
}

#[test]
fn only_a_measuring_run_of_a_debug_build_is_told_that_it_measures_a_debug_build() {
  let note = debug_note(true, false).unwrap_or_default();

  assert!(note.contains("debug build") && note.contains("--quick"), "{note}");
  assert_eq!(debug_note(true, true), None, "a quick run measures nothing");
  assert_eq!(
    debug_note(false, false),
    None,
    "a release build is what a measurement wants"
  );
  assert_eq!(debug_note(false, true), None);
}

#[test]
fn suites_run_in_order_and_an_interrupt_starts_no_further_suite() -> Result<()> {
  let three = [SuiteName::Store, SuiteName::Io, SuiteName::Ir].map(|name| Named { name, run: nothing });
  let cancel = Cancel::new();
  let mut started = Vec::new();

  // The second suite is interrupted while it runs: it finishes, and the third never starts.
  let runs = measure(&three, &cancel, |named| {
    started.push(named.name);

    if named.name == SuiteName::Io {
      cancel.cancel();
    }

    quick_run(named)
  })?;

  assert_eq!(started, [SuiteName::Store, SuiteName::Io]);

  assert_eq!(
    runs.iter().map(|run| run.report.suite.as_str()).collect::<Vec<_>>(),
    ["store", "io"]
  );

  Ok(())
}

#[test]
fn a_failed_suite_ends_the_run_with_its_error() {
  let two = [SuiteName::Store, SuiteName::Io].map(|name| Named { name, run: nothing });
  let mut started = 0;

  let failed = measure(&two, &Cancel::new(), |_| {
    started += 1;

    Err(color_eyre::eyre::eyre!("the first suite failed"))
  });

  assert!(failed.is_err());
  assert_eq!(started, 1, "no suite runs after a failure");
}

#[test]
fn a_suite_flag_lists_the_suites_of_this_build() {
  /// A command with the bench's arguments.
  #[derive(Debug, clap::Parser)]
  struct Probe {
    /// The bench's arguments.
    #[command(flatten)]
    args: Args,
  }

  let help = <Probe as clap::CommandFactory>::command()
    .render_long_help()
    .to_string();

  assert!(help.contains("store") && help.contains("view"), "{help}");
  assert!(!help.contains("corpus"), "{help}");
}
