//! The held-out subject is never seen by selection, and a mistake is refused.
//!
//! - The poison test: a run on a store whose held-out subject's samples are garbage (the bytes replaced under the same
//!   keys) publishes the same states and the same selection history as a run on a clean store, while its held-out
//!   evaluation does read the garbage.
//! - A training frame has no held-out unit, and the feed refuses one.
//! - A run that validates on its held-out subject is refused, naming it; a run whose validators are not its fold's
//!   is refused too. (That Verdict refuses a held-out card whose fit declares the held-out subject is a unit test of
//!   the evaluation, which builds the card itself.)
//! - The `frozen` line's `packed_before_selection` is 0 for the held-out roles, and counts validation's readings.
//! - A full state holds every part's files; a weights state only the model's.
//! - What a host calls on a finished run: `find_finished` finds a trained run and neither an unstarted nor a failed
//!   one; embeddings come with one reading per row, in the same order; a loaded model embeds a batch to the stored
//!   values; every export format reads back, and a refused one writes nothing (a windowed run's ONNX export is refused
//!   from its record, before any input is read); `warm` runs one pass per distinct shape and, once the run trained,
//!   adds no artifact.
//! - A model that is not a run's: a run's selected weights loaded into the model the recipe describes embed the fold
//!   to the run's stored rows, under their own kind and key, and a second call finds them.
//!
//! The `compile_fail` doctests on `the_train::guard::HeldOutFrame` prove the missing accessors.

use std::collections::BTreeMap;
use std::error::Error;
use std::io::{Seek, SeekFrom, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use the_compute::NUMERICS_EPOCH;
use the_nn::weights::{Format, LoadOptions, Naming, digest, load, load_state};
use the_runs::RunReader;
use the_runs::artifacts::{CARD, RUN_KIND, SelectionRecord, StatePart, publish_inputs, read_json};
use the_runs::event::Event;
use the_store::{Cancel, Key, Store};
use the_train::contrastive::{
  ContrastiveError, MODEL_EMBEDDINGS_KIND, Weights, embed_with, load_model, model_for, run_key, run_with,
};
use the_train::error::TrainError;
use the_train::export::{ExportError, ExportOptions};
use the_train::feed::{Feed, FeedMode, FeedOptions, FeedSource};
use the_train::guard::TrainFrame;
use the_train::keys::RunSpec;
use the_train::lifecycle::{FinishedRun, LifecycleError, Outcome, Point};
use the_train::recipe::{Checkpoint, EvalDevice, Exec, Keep, Recipe};
use the_train::sampler::sampler;
use the_train::testing::{DEMO_RECIPE, HASHED_DIM, HashedText, scratch_spec, test_compute};
use the_train::{embed, embed_with_readings, export, find_finished, warm};
use the_view::{Protocol, Role, Split, View, testing};

type TestResult = Result<(), Box<dyn Error>>;

/// The tasks of the readers fixture.
const TASKS: [&str; 2] = ["listen", "read"];

/// A store holding `cap_readers` as `demo`, and the scratch spec of its first fold.
fn demo() -> Result<(tempfile::TempDir, Store, RunSpec), Box<dyn Error>> {
  let root = testing::tempdir()?;
  let store = Store::open(root.path().join("store"))?;
  testing::cap_readers(&store, "demo")?;

  let spec = scratch_spec(&store, "demo", &TASKS, Recipe::parse(DEMO_RECIPE)?, 0, 1)?;

  Ok((root, store, spec))
}

/// Runs `spec` to its end with a state at every update.
fn train(store: &Store, spec: &RunSpec) -> Result<FinishedRun, Box<dyn Error>> {
  train_under(store, spec, &Exec::default())
}

/// [`train`] under `exec`.
fn train_under(store: &Store, spec: &RunSpec, exec: &Exec) -> Result<FinishedRun, Box<dyn Error>> {
  let compute = test_compute()?;
  let cancel = Cancel::new();

  match the_train::contrastive::run_with(store, spec, &compute, exec, &HashedText, &cancel, |lifecycle| {
    lifecycle.with_unit_cadence(1)
  })? {
    Outcome::Finished(run) => Ok(run),
    other => Err(format!("the run ended {other:?}").into()),
  }
}

/// Every state's weights digest by (unit, part), the selection history, and the `frozen` line's counts.
type Trace = (BTreeMap<(u64, String), Key>, SelectionRecord, [u64; 4]);

/// The name a state part goes by in a trace.
fn part_name(part: StatePart) -> &'static str {
  match part {
    StatePart::Full => "full",
    StatePart::Weights => "weights",
  }
}

/// Every state `run`'s log names, as (part, state key).
fn states(store: &Store, run: &FinishedRun) -> Result<Vec<(&'static str, Key)>, Box<dyn Error>> {
  let reader = RunReader::open(store, &run.key(), NUMERICS_EPOCH)?;

  Ok(
    reader
      .lines()
      .iter()
      .filter_map(|read| match &read.line.event {
        Event::State { state, part, .. } => Some((part_name(*part), *state)),
        _ => None,
      })
      .collect(),
  )
}

/// What `run`'s log and record say of its states and its selection.
fn trace(store: &Store, run: &FinishedRun) -> Result<Trace, Box<dyn Error>> {
  let reader = RunReader::open(store, &run.key(), NUMERICS_EPOCH)?;
  let mut states = BTreeMap::new();
  let mut packed = None;

  for read in reader.lines() {
    match &read.line.event {
      Event::State {
        weights, unit, part, ..
      } => {
        states.insert((*unit, part_name(*part).to_owned()), *weights);
      }
      Event::Frozen {
        packed_before_selection,
        ..
      } => packed = Some(*packed_before_selection),
      _ => {}
    }
  }

  let selection: SelectionRecord = read_json(run.artifact(), "selection.json")?;

  Ok((states, selection, packed.ok_or("the log has a frozen line")?))
}

/// Replaces every EEG sample of `subject` in `store` with garbage, under the same keys: each recording's sample files
/// are rewritten in place, and the store's stamp of each is refreshed so the store serves the new bytes as its own.
fn poison(store: &Store, root: &std::path::Path, subject: &str) -> Result<usize, Box<dyn Error>> {
  let view = View::open(store, "demo")?;
  let mut poisoned = 0;

  for entry in view
    .dataset()
    .index()
    .recordings
    .iter()
    .filter(|entry| entry.id.subject == subject)
  {
    let artifact = store.get(&entry.key)?.ok_or("the recording is in the store")?;
    let stamp_path = root.join("stamps").join(format!("{}.json", entry.key));
    let mut stamp: serde_json::Value = serde_json::from_slice(&std::fs::read(&stamp_path)?)?;

    for file in artifact
      .manifest
      .files
      .iter()
      .filter(|file| file.path.starts_with("streams/eeg/part-"))
    {
      let path = artifact.path(&file.path)?;
      let mut permissions = std::fs::metadata(&path)?.permissions();
      #[expect(
        clippy::permissions_set_readonly_false,
        reason = "the test writes into a store file on purpose"
      )]
      permissions.set_readonly(false);
      std::fs::set_permissions(&path, permissions)?;

      let bytes = std::fs::read(&path)?;
      let header = 10 + usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
      let values = (bytes.len() - header) / 4;
      #[expect(clippy::cast_precision_loss, reason = "garbage needs no precision")]
      let garbage: Vec<u8> = (0..values)
        .flat_map(|index| ((index as f32 * 0.37).sin() * 1.0e4 + 7.0).to_le_bytes())
        .collect();

      let mut handle = std::fs::OpenOptions::new().write(true).open(&path)?;
      handle.seek(SeekFrom::Start(header as u64))?;
      handle.write_all(&garbage)?;
      handle.sync_all()?;
      drop(handle);

      let meta = std::fs::metadata(&path)?;
      let mtime_ns = meta.modified()?.duration_since(std::time::UNIX_EPOCH)?.as_nanos();
      let ctime_ns = i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec());

      for entry in stamp["files"].as_array_mut().ok_or("a stamp lists files")? {
        if entry["path"] == file.path.as_str() {
          entry["mtime_ns"] = serde_json::json!(mtime_ns);
          entry["ctime_ns"] = serde_json::json!(ctime_ns);
        }
      }

      poisoned += 1;
    }

    std::fs::write(&stamp_path, serde_json::to_vec(&stamp)?)?;
    assert!(
      store.get(&entry.key)?.is_some(),
      "the store serves the poisoned recording"
    );
  }

  Ok(poisoned)
}

#[test]
fn a_poisoned_held_out_subject_changes_no_state_and_no_selection() -> TestResult {
  let (_clean_root, clean, spec) = demo()?;
  let (poisoned_root, poisoned, poisoned_spec) = demo()?;

  assert_eq!(spec, poisoned_spec, "both stores plan the same run");

  let files = poison(&poisoned, &poisoned_root.path().join("store"), &spec.held_out)?;
  assert!(files > 0, "the held-out subject has samples to poison");

  let clean_run = train(&clean, &spec)?;
  let poisoned_run = train(&poisoned, &spec)?;

  assert_eq!(
    clean_run.key(),
    poisoned_run.key(),
    "the bytes changed under the same keys"
  );

  let (clean_states, clean_selection, packed) = trace(&clean, &clean_run)?;
  let (poisoned_states, poisoned_selection, _) = trace(&poisoned, &poisoned_run)?;

  println!(
    "{} states and {} evaluations compared; packed before selection by role {packed:?}",
    clean_states.len(),
    clean_selection.evaluations.len()
  );
  assert!(clean_states.len() > 3, "a state at every update");
  assert_eq!(clean_states, poisoned_states, "every state's weights are the same");
  assert_eq!(
    clean_selection, poisoned_selection,
    "the whole selection history is the same"
  );
  assert_eq!(
    &packed[Role::Test as usize..],
    &[0, 0],
    "no held-out reading was packed before selection"
  );
  assert!(packed[Role::Train as usize] > 0);
  assert!(
    packed[Role::Validation as usize] >= clean_selection.evaluations.len() as u64,
    "every evaluation packed its validation readings"
  );

  // The poison was real: the held-out evaluation reads the held-out samples, and its rows differ.
  let compute = test_compute()?;
  let cancel = Cancel::new();
  let clean_held = the_train::embed(&clean, &clean_run, &[Role::Test], &compute, &cancel)?;
  let poisoned_held = the_train::embed(&poisoned, &poisoned_run, &[Role::Test], &compute, &cancel)?;
  let clean_train = the_train::embed(&clean, &clean_run, &[Role::Train], &compute, &cancel)?;
  let poisoned_train = the_train::embed(&poisoned, &poisoned_run, &[Role::Train], &compute, &cancel)?;

  assert_ne!(clean_held.units, Vec::<u32>::new(), "the held-out subject has readings");
  assert_ne!(
    clean_held.vectors, poisoned_held.vectors,
    "the held-out rows read the garbage"
  );
  assert_eq!(
    clean_train.vectors, poisoned_train.vectors,
    "the training rows did not change"
  );

  Ok(())
}

#[test]
fn a_training_frame_has_no_held_out_unit_and_the_feed_refuses_one() -> TestResult {
  let (_root, store, spec) = demo()?;
  let recipe = &spec.recipe;
  let view = View::open(&store, "demo")?;
  let epochs = view.epochs(&recipe.epoch("eeg")?)?;
  let masks = view.masks(&epochs, recipe.unit_kind())?;
  let splits = view.splits(&Split::new(Protocol::Loso, recipe.unit_kind()))?;
  let folded = view.frame(&epochs, &recipe.signal())?.fold(&masks, &splits, 0)?;
  let members = splits.members(0);
  let held_out = members.role(Role::Test);

  let frame = Arc::new(TrainFrame::new(folded, &splits)?);

  assert_ne!(held_out, &[] as &[u32], "the fold holds a subject out");
  assert!(
    held_out
      .iter()
      .all(|&unit| frame.unit(unit).is_none() && frame.members(unit).is_empty())
  );

  let source = FeedSource::new(Arc::clone(&frame), None)?;
  let plans = sampler(&frame, &recipe.sampler, 1)?;
  let compute = test_compute()?;
  let mut feed = Feed::start(source, plans, (0, 0), &FeedOptions::from_recipe(recipe, 1), &compute)?;

  let refused = feed.batch_of(&held_out[..1]);
  assert!(
    matches!(refused, Err(TrainError::Guard(_))),
    "a held-out unit is refused: {refused:?}"
  );
  assert!(
    feed.batch_of(&frame.validation()[..1]).is_ok(),
    "a validation unit is not"
  );

  Ok(())
}

#[test]
fn a_run_that_validates_on_its_held_out_subject_is_refused_naming_it() -> TestResult {
  let (_root, store, spec) = demo()?;
  let doctored = RunSpec {
    validation: vec![spec.held_out.clone(), spec.validation[0].clone()],
    ..spec.clone()
  };

  let compute = test_compute()?;
  let refused = the_train::run(
    &store,
    &doctored,
    &compute,
    &Exec::default(),
    &HashedText,
    None,
    &Cancel::new(),
  );

  match refused {
    Err(TrainError::Contrastive(ContrastiveError::HeldOutValidates { subject })) => {
      println!("refused: validates on {subject}");
      assert_eq!(subject, spec.held_out, "the refusal names the held-out subject");
    }
    Err(other) => return Err(format!("refused for another reason: {other}").into()),
    Ok(outcome) => return Err(format!("a doctored fold ran: {outcome:?}").into()),
  }

  Ok(())
}

#[test]
fn a_run_whose_validators_are_not_its_folds_is_refused() -> TestResult {
  let (_root, store, spec) = demo()?;
  let view = View::open(&store, "demo")?;
  let others: Vec<String> = view
    .dataset()
    .index()
    .recordings
    .iter()
    .map(|entry| entry.id.subject.to_string())
    .filter(|subject| *subject != spec.held_out && !spec.validation.contains(subject) && subject != "grand")
    .take(1)
    .collect();
  let doctored = RunSpec {
    validation: others.clone(),
    ..spec
  };

  assert_eq!(others.len(), 1, "a subject that neither validates nor is held out");

  let refused = the_train::contrastive::run_key(&store, &doctored, &HashedText, &Cancel::new());

  match refused {
    Err(TrainError::Contrastive(ContrastiveError::Validators { spec, .. })) => assert_eq!(spec, others),
    other => return Err(format!("not refused as another fold's validators: {other:?}").into()),
  }

  Ok(())
}

#[test]
fn a_full_state_holds_every_part_and_a_weights_state_only_the_model() -> TestResult {
  let (_root, store, spec) = demo()?;
  let run = train(&store, &spec)?;
  let mut seen = BTreeMap::new();

  for (part, key) in states(&store, &run)? {
    let state = store.get(&key)?.ok_or("the state is in the store")?;
    let mut files: Vec<String> = state.manifest.files.iter().map(|file| file.path.clone()).collect();
    files.sort();

    seen.entry(part).or_insert(files);
  }

  println!("{seen:?}");
  assert_eq!(
    seen.get("full").map(Vec::as_slice),
    Some(
      &[
        "card.json",
        "cursor.json",
        "model.bpk",
        "montage.json",
        "montage/basis.npy",
        "objective.bpk",
        "optim.bpk"
      ]
      .map(str::to_owned)[..]
    ),
    "a full state holds the model, the logit scale, the optimiser, the montage, and the lifecycle's card and cursor"
  );
  assert_eq!(
    seen.get("weights").map(Vec::as_slice),
    Some(&["card.json", "cursor.json", "model.bpk"].map(str::to_owned)[..]),
    "a weights state holds the model, the card and the cursor, and no optimiser tensor"
  );

  Ok(())
}

#[test]
fn the_record_names_the_eval_device_the_run_was_started_with() -> TestResult {
  let (_root, store, spec) = demo()?;
  let exec = Exec {
    eval_device: EvalDevice::Flex,
    ..Exec::default()
  };
  let run = train_under(&store, &spec, &exec)?;
  let card: serde_json::Value = read_json(run.artifact(), "card.json")?;
  let device = &card["spec"]["recipe"]["exec"]["eval_device"];

  println!("the card's eval device: {device}");
  assert_eq!(
    device, "flex",
    "the held-out evaluation reads the run's own `eval_device`"
  );
  assert_ne!(
    serde_json::to_value(spec.recipe.exec.eval_device)?,
    *device,
    "the recipe file said otherwise"
  );

  Ok(())
}

/// A store holding `demo`, and its first fold's run trained with `exec.checkpoint.keep = "last"`, so its record keeps
/// its last state.
fn trained_keeping_last() -> Result<(tempfile::TempDir, Store, FinishedRun), Box<dyn Error>> {
  let (root, store, spec) = demo()?;
  let exec = Exec {
    checkpoint: Checkpoint {
      keep: Keep::Last,
      ..Checkpoint::default()
    },
    ..Exec::default()
  };
  let run = train_under(&store, &spec, &exec)?;

  Ok((root, store, run))
}

/// A hook that fails the attempt once its first state is published.
#[expect(
  clippy::result_large_err,
  reason = "a lifecycle hook returns the crate's `TrainError`, as `Lifecycle::with_hook` takes it"
)]
fn fail_at_a_state(point: Point) -> Result<(), TrainError> {
  match point {
    Point::StatePublished { .. } => Err(LifecycleError::Unbuilt.into()),
    _ => Ok(()),
  }
}

#[test]
fn find_finished_finds_a_trained_run_and_neither_an_unstarted_nor_a_failed_one() -> TestResult {
  let (_root, store, spec) = demo()?;
  let compute = test_compute()?;
  let cancel = Cancel::new();
  let exec = Exec::default();
  let key = run_key(&store, &spec, &HashedText, &cancel)?;

  assert!(
    find_finished(&store, &key)?.is_none(),
    "a run not started is not finished"
  );

  // An attempt that fails at its first state leaves the run unfinished.
  let failed = run_with(&store, &spec, &compute, &exec, &HashedText, &cancel, |lifecycle| {
    lifecycle.with_unit_cadence(1).with_hook(Box::new(fail_at_a_state))
  });

  assert!(failed.is_err(), "the hook failed the attempt");
  assert!(find_finished(&store, &key)?.is_none(), "a failed run is not finished");

  let run = train(&store, &spec)?;
  let found = find_finished(&store, &key)?.ok_or("the trained run is found")?;

  assert_eq!(found.key(), run.key());
  assert_eq!(found.artifact().manifest.output, run.artifact().manifest.output);

  let (bill, _) = publish_inputs(&store, &[])?;

  match find_finished(&store, &bill.key()) {
    Err(TrainError::Lifecycle(LifecycleError::NotARecord { kind, .. })) => {
      assert_eq!(kind, "train.inputs", "the refusal names the artifact's kind");
    }
    other => return Err(format!("a bill was taken for a record: {other:?}").into()),
  }

  Ok(())
}

#[test]
#[expect(
  clippy::result_large_err,
  reason = "a lifecycle hook returns the crate's `TrainError`, as `Lifecycle::with_hook` takes it"
)]
fn an_interrupt_while_the_resident_arena_is_built_stops_the_run_before_its_first_update() -> TestResult {
  let (_root, store, spec) = demo()?;
  let compute = test_compute()?;
  let cancel = Cancel::new();
  let exec = Exec {
    feed: FeedMode::Resident,
    ..Exec::default()
  };
  let interrupt = cancel.clone();

  // The interrupt lands once the attempt has started, before the program's feed builds its arena of the fold.
  let outcome = run_with(&store, &spec, &compute, &exec, &HashedText, &cancel, |lifecycle| {
    lifecycle.with_hook(Box::new(move |point| {
      if point == Point::Started {
        interrupt.cancel();
      }

      Ok(())
    }))
  })?;

  match outcome {
    Outcome::Stopped { unit, .. } => assert_eq!(unit, 0, "the build answered the interrupt: no update ran"),
    other => return Err(format!("the interrupt did not stop the run: {other:?}").into()),
  }

  Ok(())
}

#[test]
fn embeddings_come_with_their_readings_and_a_loaded_model_embeds_a_batch_to_the_stored_values() -> TestResult {
  let (_root, store, run) = trained_keeping_last()?;
  let compute = test_compute()?;
  let cancel = Cancel::new();

  let roles = [Role::Train, Role::Test];
  let embedded = embed_with_readings(&store, &run, &roles, &compute, &cancel)?;
  let (rows, readings) = (&embedded.embeddings, &embedded.readings);

  assert_ne!(rows.units.len(), 0, "the fold has training and held-out readings");
  assert_eq!(readings.readings.len(), rows.units.len(), "one reading per row");
  assert_eq!(readings.units, rows.units, "in the rows' order");
  assert_eq!(readings.roles, rows.roles);
  assert!(
    rows
      .roles
      .iter()
      .all(|role| role.is_some_and(|role| roles.contains(&role)))
  );
  assert_eq!(
    embed(&store, &run, &roles, &compute, &cancel)?.vectors,
    rows.vectors,
    "the same rows as `embed`"
  );

  // The stored rows were embedded a recipe batch at a time from the first unit: the same first batch, embedded again.
  let all = embed(&store, &run, &Role::ALL, &compute, &cancel)?;
  let mut loaded = load_model(&store, &run, Weights::Selected, &compute, &cancel)?;
  let batch = (loaded.spec().recipe.sampler.batch() as usize).min(all.units.len());
  let again = loaded.embed(&all.units[..batch], &cancel)?;
  let stored = &all.vectors[..batch * all.dim];

  let worst = again
    .iter()
    .zip(stored)
    .map(|(a, b)| (a - b).abs())
    .fold(0.0_f32, f32::max);

  println!("{batch} readings embedded again, largest difference {worst}");
  assert_eq!(again.len(), stored.len());
  assert!(worst <= 1e-6, "the loaded model embeds as the stored rows: {worst}");
  assert_eq!(
    loaded.units(),
    &all.units[..],
    "the loaded model holds every unit of the fold"
  );

  Ok(())
}

/// The card an export writes beside the weight file `path`.
fn card_of(path: &Path) -> PathBuf {
  PathBuf::from(format!("{}.export.json", path.display()))
}

/// Checks the ONNX export at `path`: its card beside it names the format and the weights `digest`, and the file itself,
/// read by the formats crate, is a graph that checks and carries the same card.
fn onnx_reads_back(path: &Path, card_path: &Path, digest: &str) -> TestResult {
  let card: serde_json::Value = serde_json::from_slice(&std::fs::read(card_path)?)?;

  assert_eq!(card["format"], "onnx");
  assert_eq!(card["weights_digest"], digest);

  let contents = the_formats::inspect(path)?;
  let graph = the_formats::onnx::check(&std::fs::read(path)?)?;
  let carried: serde_json::Value = serde_json::from_str(
    contents
      .metadata
      .get(the_nn::onnx::CARD_KEY)
      .ok_or("the ONNX file carries no card")?,
  )?;

  assert_eq!(contents.format, the_formats::FormatKind::Onnx);
  assert_eq!(
    contents.graph.as_ref(),
    Some(&graph),
    "inspect and check read the same graph"
  );
  assert!(graph.nodes > 0 && !graph.outputs.is_empty(), "{graph:?}");
  assert_eq!(carried, card, "the file carries the card written beside it");

  Ok(())
}

#[test]
fn every_export_format_reads_back_and_a_refused_one_writes_nothing() -> TestResult {
  let (root, store, run) = trained_keeping_last()?;
  let compute = test_compute()?;
  let cancel = Cancel::new();
  let out = root.path().join("exports");
  std::fs::create_dir_all(&out)?;

  let selected = load_model(&store, &run, Weights::Selected, &compute, &cancel)?;
  let last = load_model(&store, &run, Weights::Last, &compute, &cancel)?;

  let asked = [
    (Format::Bpk, Naming::Burn, false),
    (Format::Bpk, Naming::Burn, true),
    (Format::Safetensors, Naming::Burn, false),
    (Format::Safetensors, Naming::Torch, false),
    (Format::Safetensors, Naming::Burn, true),
    (Format::Torch, Naming::Torch, false),
    (Format::Onnx, Naming::Burn, false),
  ];

  let mut written = Vec::new();

  for (format, naming, state) in asked {
    let path = out.join(format!(
      "{}-{}-{state}.{}",
      format.name(),
      naming.name(),
      format.extension()
    ));
    written.push(path.clone());
    let options = ExportOptions {
      format,
      naming,
      state,
      ..ExportOptions::default()
    };
    let report = export(&store, &run, &path, &options, &compute, &cancel)?;

    println!("{}: {} bytes, {:?}", path.display(), report.bytes, report.left_out);
    assert_eq!(report.bytes, std::fs::metadata(&path)?.len());
    assert_eq!(report.files.first(), Some(&path), "the weight file comes first");
    assert!(report.files.iter().all(|file| file.is_file()));

    let model = if state { &last } else { &selected };
    assert_eq!(report.weights, model.weights(), "a state rides with the last weights");

    if format == Format::Onnx {
      onnx_reads_back(&path, &card_of(&path), &report.digest.to_hex())?;
      continue;
    }

    let (read, applied) = load(model.model().clone(), &path, &LoadOptions::default(), &compute)?;

    assert!(applied.missing.is_empty() && !applied.applied.is_empty(), "{applied:?}");
    assert_eq!(
      digest(&read)?,
      report.digest,
      "the file holds the weights the report names"
    );
    assert_eq!(
      load_state(&read, &path)?.is_some(),
      state,
      "the optimiser state rides along only when asked"
    );
  }

  // Every export shares one folder, and each keeps a card of its own that names its file.
  for path in &written {
    let card: serde_json::Value = serde_json::from_slice(&std::fs::read(card_of(path))?)?;

    assert_eq!(
      card["file"].as_str(),
      path.file_name().and_then(|name| name.to_str()),
      "{}: its own card",
      path.display()
    );
  }

  let refused = [
    (Format::Onnx, Naming::Burn, true),
    (Format::Torch, Naming::Torch, true),
    (Format::Bpk, Naming::Torch, false),
    (Format::Torch, Naming::Burn, false),
  ];

  for (format, naming, state) in refused {
    let path = out.join(format!("refused.{}", format.extension()));
    let options = ExportOptions {
      format,
      naming,
      state,
      ..ExportOptions::default()
    };

    match export(&store, &run, &path, &options, &compute, &cancel) {
      Err(TrainError::Export(ExportError::Refused { format: named, limit })) => {
        println!("refused: {named}: {limit}");
        assert_eq!(named, format.name());
      }
      other => return Err(format!("{format:?} {naming:?} {state} was not refused: {other:?}").into()),
    }

    assert!(!path.exists(), "a refused export writes nothing");
  }

  let left: Vec<String> = std::fs::read_dir(&out)?
    .map(|entry| Ok(entry?.file_name().to_string_lossy().into_owned()))
    .collect::<Result<_, std::io::Error>>()?;
  assert!(
    left.iter().all(|name| !name.starts_with('.')),
    "no staging folder is left: {left:?}"
  );

  Ok(())
}

#[test]
fn a_windowed_run_is_refused_an_onnx_export_from_its_record_before_any_input_is_read() -> TestResult {
  let (root, store, spec) = demo()?;
  let trained = train(&store, &spec)?;
  let compute = test_compute()?;
  let path = root.path().join("windowed.onnx");

  // The demo has no fixated words, which the windowed model needs to train: a record whose card names it is enough
  // here, since the refusal reads the card and nothing else.
  let windowed = RunSpec {
    recipe: spec.recipe.with("model.kind", serde_json::json!("windowed"))?,
    ..spec
  };
  let mut card: serde_json::Value = read_json(trained.artifact(), CARD)?;
  card["spec"] = serde_json::to_value(&windowed)?;

  let recipe = the_store::Recipe::new(RUN_KIND, the_store::Producer::built_in("heldout-windowed-record", "1"));
  let (record, _) = store.get_or_create(&recipe, the_store::Determinism::Exact, |dir| {
    std::fs::write(dir.join(CARD), serde_json::to_vec(&card)?)?;

    Ok(())
  })?;
  let run = find_finished(&store, &record.key())?.ok_or("the made record is a finished run")?;

  // Without the dataset's pin the run's inputs cannot be rebuilt: only a refusal read from the record can answer.
  store.unpin("dataset.demo")?;
  let before = store.keys()?;
  let options = ExportOptions {
    format: Format::Onnx,
    ..ExportOptions::default()
  };

  match export(&store, &run, &path, &options, &compute, &Cancel::new()) {
    Err(TrainError::Export(ExportError::Refused { format, limit })) => {
      assert_eq!(format, "onnx");
      assert!(limit.contains("thought encoder only"), "{limit}");
    }
    other => return Err(format!("a windowed ONNX export was not refused: {other:?}").into()),
  }

  assert_eq!(store.keys()?, before, "a refused export adds no artifact");
  assert!(!path.exists(), "a refused export writes nothing");

  Ok(())
}

#[test]
fn warm_runs_one_pass_per_distinct_shape_and_adds_no_artifact_once_the_run_trained() -> TestResult {
  let (_root, store, spec) = demo()?;
  let compute = test_compute()?;
  let cancel = Cancel::new();
  let run = train(&store, &spec)?;

  let before = store.keys()?;
  let report = warm(&store, &spec, &compute, &Exec::default(), &HashedText, &cancel)?;
  let after = store.keys()?;

  println!(
    "{} shapes in {} steps, {:.1} ms: {:?}",
    report.count, report.steps, report.total_ms, report.shapes
  );
  assert_eq!(
    before, after,
    "warming a trained run adds no artifact: no state, segment or record"
  );
  assert_eq!(report.key, run.key(), "the run warmed is the one trained");
  assert_eq!(report.count, report.shapes.len());
  assert!(report.count >= 1 && report.count as u64 <= report.steps);

  let distinct: std::collections::BTreeSet<_> = report
    .shapes
    .iter()
    .map(|shape| (shape.tiles.clone(), shape.words, shape.rows, shape.texts))
    .collect();
  assert_eq!(distinct.len(), report.count, "one row per distinct shape");

  let again = warm(&store, &spec, &compute, &Exec::default(), &HashedText, &cancel)?;
  let shapes = |report: &the_train::WarmReport| -> Vec<_> {
    report
      .shapes
      .iter()
      .map(|shape| (shape.tiles.clone(), shape.words, shape.rows, shape.texts))
      .collect()
  };
  assert_eq!(shapes(&again), shapes(&report), "the same epoch has the same shapes");

  Ok(())
}

#[test]
fn a_runs_selected_weights_as_a_plain_model_embed_to_its_stored_rows_and_are_found_the_second_time() -> TestResult {
  let (_root, store, spec) = demo()?;
  let run = train(&store, &spec)?;
  let compute = test_compute()?;
  let cancel = Cancel::new();

  let stored = embed_with_readings(&store, &run, &Role::ALL, &compute, &cancel)?;

  // The model the recipe describes over the dataset, with the run's selected weights loaded into it.
  let built = model_for(&store, &spec.recipe, &spec.dataset, HASHED_DIM, 0, &compute, &cancel)?;
  let bytes = std::fs::read(run.artifact().path(the_runs::artifacts::SELECTED_MODEL)?)?;
  let (model, _) = the_nn::weights::from_bpk(built.model, &bytes, &compute)?;
  let model = burn::module::Module::valid(&model);

  let first = embed_with(&store, &model, &spec, &Role::ALL, &compute, &cancel)?;
  let rows = &first.embeddings;

  assert_eq!(rows.outcome, the_store::Outcome::Created);
  assert_eq!(
    rows.units, stored.embeddings.units,
    "every unit of the fold, in unit order"
  );
  assert_eq!(rows.roles, stored.embeddings.roles);
  assert_eq!(rows.dim, stored.embeddings.dim);
  assert_eq!(first.readings.units, stored.readings.units);
  assert_eq!(
    first.readings.readings, stored.readings.readings,
    "the readings beside the rows"
  );
  assert_eq!(first.weights, digest(&model)?);

  let worst = rows
    .vectors
    .iter()
    .zip(&stored.embeddings.vectors)
    .map(|(a, b)| (a - b).abs())
    .fold(0.0_f32, f32::max);

  println!(
    "{} rows embedded by the plain model, largest difference {worst}",
    rows.units.len()
  );
  assert_eq!(rows.vectors.len(), stored.embeddings.vectors.len());
  assert!(
    worst <= 1e-6,
    "the plain model embeds as the run's stored rows: {worst}"
  );

  // Its own kind and key: never the run's, nor the run's embeddings'.
  let manifest = store.manifest(&rows.key)?.ok_or("the rows are stored")?;
  assert_eq!(manifest.recipe.kind, MODEL_EMBEDDINGS_KIND);
  assert_ne!(rows.key, run.key());
  assert_ne!(rows.key, stored.embeddings.key);

  // A second call finds them: nothing new is stored.
  let before = store.keys()?;
  let second = embed_with(&store, &model, &spec, &[Role::Test], &compute, &cancel)?;

  assert_eq!(store.keys()?, before, "a second call adds no artifact");
  assert_eq!(second.embeddings.outcome, the_store::Outcome::Hit);
  assert_eq!(second.embeddings.key, rows.key);
  assert!(second.embeddings.roles.iter().all(|role| *role == Some(Role::Test)));
  assert_eq!(second.readings.units, second.embeddings.units);

  Ok(())
}
