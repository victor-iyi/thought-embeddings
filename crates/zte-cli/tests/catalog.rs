//! The experiment catalogue stays consistent: unique names, accounted configs, and every number with its basis.

use std::collections::HashSet;

use toml::{Table, Value};

type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Basis fields a retrieval number must carry, or name in `unrecorded` when its source does not print them.
const RETRIEVAL_BASIS: [&str; 4] = ["gallery_size", "queries", "positives", "chance"];

/// String fields every evidence record carries.
const EVIDENCE_TEXT: [&str; 8] = [
  "kind",
  "metric",
  "gallery",
  "fit",
  "floor",
  "floor_verdict",
  "source",
  "locator",
];

/// What an evidence record measures; a retrieval number must carry its basis.
const EVIDENCE_KINDS: [&str; 2] = ["retrieval", "probe"];

/// Boolean labels every evidence record carries.
const EVIDENCE_FLAGS: [&str; 3] = ["stale", "test_selected", "verified"];

fn catalogue() -> Result<Table, Box<dyn std::error::Error>> {
  let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../experiments/catalog.toml");

  Ok(std::fs::read_to_string(path)?.parse()?)
}

fn experiments(catalogue: &Table) -> Result<&Vec<Value>, &'static str> {
  catalogue["experiment"].as_array().ok_or("experiment must be an array")
}

fn text<'a>(table: &'a Table, key: &str) -> Option<&'a str> {
  table
    .get(key)
    .and_then(Value::as_str)
    .filter(|value| !value.trim().is_empty())
}

fn evidence(experiment: &Table) -> impl Iterator<Item = &Table> {
  experiment
    .get("evidence")
    .and_then(Value::as_array)
    .into_iter()
    .flatten()
    .filter_map(Value::as_table)
}

fn number(table: &Table, key: &str) -> Option<f64> {
  #[expect(clippy::cast_precision_loss, reason = "catalogue counts are far below 2^52")]
  let integer = |n: i64| n as f64;

  table
    .get(key)
    .and_then(|value| value.as_float().or_else(|| value.as_integer().map(integer)))
}

#[test]
fn names_are_unique_and_honour_someone() -> TestResult {
  let catalogue = catalogue()?;
  let experiments = experiments(&catalogue)?;

  let names: HashSet<&str> = experiments.iter().filter_map(|e| e["name"].as_str()).collect();
  assert_eq!(names.len(), experiments.len(), "experiment names must be unique");
  assert_eq!(
    experiments.len(),
    18,
    "13 entries on legacy configs (birbaumer has three), 4 new experiments and 1 study"
  );

  for experiment in experiments.iter().filter_map(Value::as_table) {
    let name = text(experiment, "name").ok_or("every experiment has a name")?;
    for field in ["honours", "change", "role", "status"] {
      assert!(text(experiment, field).is_some(), "{name}: `{field}` must be non-empty");
    }
  }

  let default = catalogue["default_objective"]
    .as_table()
    .ok_or("default_objective must be a table")?;
  assert_eq!(
    text(default, "name"),
    Some("luck"),
    "the default objective is named `luck`"
  );
  assert!(
    !names.contains("luck"),
    "`luck` is the default objective, not an experiment"
  );
  Ok(())
}

/// Every carried `legacy` YAML path, relative to the Python repository's `experiments/`.
fn legacy_configs(catalogue: &Table) -> Result<Vec<&str>, &'static str> {
  Ok(
    experiments(catalogue)?
      .iter()
      .flat_map(|e| e["legacy"].as_array().into_iter().flatten())
      .filter_map(Value::as_str)
      .filter(|path| {
        std::path::Path::new(path)
          .extension()
          .is_some_and(|ext| ext.eq_ignore_ascii_case("yaml"))
      })
      .collect(),
  )
}

/// Every skipped YAML path, relative to the Python repository's `experiments/`, with its reason.
fn skipped_configs(catalogue: &Table) -> Result<Vec<(&str, &str)>, &'static str> {
  let skipped = catalogue["skipped"].as_table().ok_or("skipped must be a table")?;
  let mut paths = Vec::new();
  for (reason, files) in skipped {
    let files = files.as_array().ok_or("each skip reason lists its YAML paths")?;
    assert!(!files.is_empty(), "skip reason `{reason}` lists no config");
    for file in files {
      paths.push((reason.as_str(), file.as_str().ok_or("skipped paths are strings")?));
    }
  }

  Ok(paths)
}

/// The Python checkout, as the CLI finds it: `ZTE_PYTHON_ROOT`, else a `zte` directory beside this checkout.
fn python_checkout() -> Option<std::path::PathBuf> {
  let root = std::env::var_os("ZTE_PYTHON_ROOT").map_or_else(
    || std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../zte"),
    std::path::PathBuf::from,
  );

  root.join("experiments").is_dir().then_some(root)
}

/// Every `*.yaml` under `dir`, as `/`-joined paths relative to `base`.
fn yaml_files(base: &std::path::Path, dir: &std::path::Path, out: &mut Vec<String>) -> std::io::Result<()> {
  for entry in std::fs::read_dir(dir)? {
    let path = entry?.path();
    if path.is_dir() {
      yaml_files(base, &path, out)?;
    } else if path.extension().is_some_and(|ext| ext == "yaml") {
      let relative = path.strip_prefix(base).map_err(std::io::Error::other)?;
      let parts: Vec<String> = relative
        .iter()
        .map(|part| part.to_string_lossy().into_owned())
        .collect();
      out.push(parts.join("/"));
    }
  }

  Ok(())
}

#[test]
fn legacy_and_skipped_configs_account_for_every_python_config() -> TestResult {
  let catalogue = catalogue()?;
  let legacy = legacy_configs(&catalogue)?;
  let skipped = skipped_configs(&catalogue)?;

  let carried: HashSet<&str> = legacy.iter().copied().collect();
  assert_eq!(
    carried.len(),
    legacy.len(),
    "a config is carried by one experiment only"
  );
  assert_eq!(carried.len(), 15, "15 of Python's configs are carried forward");

  let mut every: HashSet<&str> = carried.clone();
  for (reason, path) in &skipped {
    assert!(
      every.insert(path),
      "{path} ({reason}) is listed twice, or both carried and skipped"
    );
  }
  let total = catalogue["python_configs"]
    .as_integer()
    .ok_or("python_configs must be an integer")?;
  assert_eq!(total, 81);
  assert_eq!(
    i64::try_from(every.len())?,
    total,
    "carried plus skipped must be every config"
  );

  // Checked against the real files whenever the Python checkout is present (CI has none).
  if let Some(root) = python_checkout() {
    let experiments = root.join("experiments");
    let mut found = Vec::new();
    yaml_files(&experiments, &experiments, &mut found)?;
    let found: HashSet<&str> = found.iter().map(String::as_str).collect();

    let missing: Vec<&&str> = found.difference(&every).collect();
    let stale: Vec<&&str> = every.difference(&found).collect();
    assert!(
      missing.is_empty(),
      "Python configs neither carried nor skipped: {missing:?}"
    );
    assert!(
      stale.is_empty(),
      "catalogue names configs the Python checkout lacks: {stale:?}"
    );
  }
  Ok(())
}

#[test]
fn the_baseline_is_berger_token_with_its_failed_verdict() -> TestResult {
  let catalogue = catalogue()?;
  let experiments = experiments(&catalogue)?;

  let baselines: Vec<&Table> = experiments
    .iter()
    .filter_map(Value::as_table)
    .filter(|e| text(e, "role") == Some("baseline"))
    .collect();
  assert_eq!(baselines.len(), 1, "exactly one baseline");
  let baseline = baselines[0];
  assert_eq!(text(baseline, "name"), Some("berger-token"));

  // The leak-free full-gallery verdict is quoted as printed, even though it fails.
  assert!(
    evidence(baseline).any(
      |record| record.get("test_selected").and_then(Value::as_bool) == Some(false)
        && text(record, "gallery") == Some("full")
        && text(record, "floor_verdict") == Some("NO -- below a brain-free floor")
    ),
    "berger-token must carry its leak-free 'below a brain-free floor' verdict"
  );
  Ok(())
}

#[test]
fn every_number_carries_a_source_and_its_basis() -> TestResult {
  let catalogue = catalogue()?;
  let sources = catalogue["sources"].as_table().ok_or("sources must be a table")?;

  for (key, source) in sources {
    let source = source.as_table().ok_or("each source is a table")?;
    assert!(text(source, "path").is_some(), "source {key} has a path");
    assert!(
      text(source, "drive_id").is_some() || text(source, "repository").is_some(),
      "source {key} names a Drive file or a repository"
    );
  }

  let mut records = 0;
  for experiment in experiments(&catalogue)?.iter().filter_map(Value::as_table) {
    let name = text(experiment, "name").unwrap_or("?");

    for record in evidence(experiment) {
      records += 1;
      let metric = text(record, "metric").unwrap_or("?");
      let at = format!("{name}: {metric}");

      for field in EVIDENCE_TEXT {
        assert!(text(record, field).is_some(), "{at}: `{field}` must be non-empty");
      }
      for flag in EVIDENCE_FLAGS {
        assert!(
          record.get(flag).and_then(Value::as_bool).is_some(),
          "{at}: `{flag}` must be a boolean"
        );
      }
      assert!(number(record, "value").is_some(), "{at}: `value` must be a number");

      let source = text(record, "source").unwrap_or_default();
      assert!(
        sources.contains_key(source),
        "{at}: source `{source}` must be listed in [sources]"
      );

      let unrecorded: HashSet<&str> = record
        .get("unrecorded")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
      for field in &unrecorded {
        assert!(
          RETRIEVAL_BASIS.contains(field),
          "{at}: only numeric basis fields may be `unrecorded`, not `{field}`"
        );
        assert!(
          !record.contains_key(*field),
          "{at}: `{field}` is both given and listed as unrecorded"
        );
      }

      let kind = text(record, "kind").unwrap_or_default();
      assert!(EVIDENCE_KINDS.contains(&kind), "{at}: unknown kind `{kind}`");

      // The kind is explicit, and a metric that reads as retrieval cannot be labelled out of the basis check.
      let lower = metric.to_lowercase();
      if ["top-", "rank", "percentile", "anchor"]
        .iter()
        .any(|word| lower.contains(word))
      {
        assert_eq!(kind, "retrieval", "{at}: a ranking metric is `kind = \"retrieval\"`");
      }

      if kind == "retrieval" {
        for field in RETRIEVAL_BASIS {
          assert!(
            record.contains_key(field) || unrecorded.contains(field),
            "{at}: retrieval numbers carry `{field}` or name it in `unrecorded`"
          );
        }

        // Python scores a held-out reading against every other reader's readings, so its positives are the
        // ~11 cross-subject readings of the sentence: a single positive would misstate the basis.
        if let Some(positives) = number(record, "positives") {
          assert!(
            positives > 1.0,
            "{at}: Python's cross-subject galleries hold more than one positive"
          );
        }
      }

      if record.get("verified").and_then(Value::as_bool) == Some(false) {
        assert!(
          text(record, "note").is_some(),
          "{at}: an unverified number says why in `note`"
        );
      }
    }
  }
  assert!(records > 0, "the catalogue carries evidence");
  Ok(())
}

#[test]
fn hit_rates_and_chance_agree_with_their_counts() -> TestResult {
  let catalogue = catalogue()?;

  for experiment in experiments(&catalogue)?.iter().filter_map(Value::as_table) {
    let name = text(experiment, "name").unwrap_or("?");

    for record in evidence(experiment) {
      let metric = text(record, "metric").unwrap_or("?");
      let is_hit_rate = metric.starts_with("held-out Top-1") && !metric.contains("lift");

      // A Top-1 rate is its hit count over its queries, to the four decimals quoted.
      if let (true, Some(value), Some(hits), Some(queries)) = (
        is_hit_rate,
        number(record, "value"),
        number(record, "hits"),
        number(record, "queries"),
      ) {
        assert!(
          (value - hits / queries).abs() < 5e-5,
          "{name}: {metric}: {value} != {hits}/{queries}"
        );
      }

      // On a full gallery, Top-1 chance is positives over gallery size; a gallery given without its positives is
      // the effective one Python prints (1/chance, in sentence-equivalents).
      let full = text(record, "gallery").is_some_and(|gallery| gallery.starts_with("full"));
      if let (true, true, Some(chance), Some(size)) = (
        is_hit_rate,
        full,
        number(record, "chance"),
        number(record, "gallery_size"),
      ) {
        let positives = number(record, "positives").unwrap_or(1.0);
        assert!(
          (chance - positives / size).abs() < 5e-5,
          "{name}: {metric}: chance {chance} != {positives}/{size}"
        );
      }
    }
  }
  Ok(())
}
