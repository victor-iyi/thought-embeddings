//! Weight files: `.bpk` keeps ids, safetensors in both namings, `PyTorch` state dicts load with nothing missing, and
//! the optimiser follows the weights.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

mod common;

use std::collections::BTreeMap;
use std::path::Path;
use std::process::Command;

use burn::module::Module;
use burn::nn::{LayerNorm, Linear};
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::store::burn_pack::Reader;
use burn::store::{BurnpackStore, ModuleSnapshot};
use burn::tensor::{Bool, Device, Int, Tensor, TensorData};
use serde_json::json;
use the_formats::{Dtype, TensorView, torch};
use the_nn::blocks::{AttentivePool, RotaryBlock, key_mask};
use the_nn::dropout::{DropCx, Group, MaskSource, Mode, upload_keys};
use the_nn::error::NnError;
use the_nn::init::{by_role, fill, param_id};
use the_nn::precision::{lin, linear_layer, norm_layer};
use the_nn::weights::{
  Format, LoadOptions, LoadReport, Naming, SIDECAR, SaveOptions, Saved, TrainState, WeightsError, digest, from_bpk,
  load, load_state, save, tensors, to_bpk, to_bpk_with_digest,
};

use common::compute;

// Printed by `our_pt_equals_the_committed_golden_bytes_and_reads_back_with_nothing_missing` (with `--nocapture`)
// when it was set. The bytes are a function of the archive writer, of the module's paths and of its initial weights
// (`init::fill` at seed 11), so a change to any of the three changes them.
/// The BLAKE3 of the `.pt` of the tiny module at seed 11.
const GOLDEN_PT_BLAKE3: &str = "1458531ea1c59e6f3831d7afed677e403c149af0d31e6feb5c34bfc06ab28a66";

/// The length of that file, in bytes.
const GOLDEN_PT_BYTES: u64 = 9049;

/// The variable that turns this binary into the child of the `BURN_DEVICE` test: the safetensors file to load.
const CHILD: &str = "NN_WEIGHTS_CHILD_FILE";

/// The model width of the tiny module.
const WIDTH: usize = 8;

/// Windows in a batch.
const WINDOWS: usize = 2;

/// Tokens in a window.
const TOKENS: usize = 5;

/// The learning rate of every step.
const RATE: f64 = 1e-2;

/// A module built from the shared blocks: one rotary block, an attentive pool and a linear head.
#[derive(Module, Debug)]
struct Tiny {
  /// The block.
  block: RotaryBlock,
  /// The pool over its tokens.
  pool: AttentivePool,
  /// The head.
  head: Linear,
}

impl Tiny {
  /// The module with Burn's zeros and ones and Burn's random parameter ids.
  fn new(device: &Device) -> Self {
    Self {
      block: RotaryBlock::new(WIDTH, 2, 2 * WIDTH, 0.1, 0, device).expect("a valid block"),
      pool: AttentivePool::new(WIDTH, device),
      head: linear_layer(WIDTH, 3, device),
    }
  }

  /// The module with its initial weights at `seed` and path-derived ids.
  fn filled(seed: u64, device: &Device) -> Self {
    fill(Self::new(device), seed, &by_role).expect("the module fills")
  }

  /// The mean square of the head's output for the batch of update `update`, training with dropout.
  fn loss(&self, update: u64, device: &Device) -> Tensor<1> {
    let count = WINDOWS * TOKENS * WIDTH;
    let values: Vec<f32> = (0..count as u64)
      .map(|at| {
        let mixed = (at * 37 + update * 11) % 23;

        #[expect(clippy::cast_precision_loss, reason = "a small integer, exact in f32")]
        let value = mixed as f32 / 23.0 - 0.5;

        value
      })
      .collect();
    let x = Tensor::<3>::from_data(TensorData::new(values, [WINDOWS, TOKENS, WIDTH]), device);

    #[expect(clippy::cast_precision_loss, reason = "a token index, exact in f32")]
    let positions: Vec<f32> = (0..WINDOWS * TOKENS).map(|at| (at % TOKENS) as f32).collect();
    let positions = Tensor::<2>::from_data(TensorData::new(positions, [WINDOWS, TOKENS]), device);
    let valid: Vec<bool> = (0..WINDOWS * TOKENS).map(|at| at != WINDOWS * TOKENS - 1).collect();
    let mask = key_mask(Tensor::<2, Bool>::from_data(
      TensorData::new(valid, [WINDOWS, TOKENS]),
      device,
    ));

    let keys: Tensor<1, Int> = upload_keys(&[4, 9], device);
    let source = MaskSource::Device;
    let cx = DropCx {
      mode: Mode::Train,
      seed: 7,
      update,
      keys: &keys,
      source: &source,
      group: Group::Tile(0),
    };
    let tokens = self.block.forward(x, &positions, &mask, &cx);

    lin(&self.head, self.pool.forward(tokens, &mask))
      .powf_scalar(2.0)
      .mean()
  }
}

/// `model` after one `AdamW` step per update in `updates`.
fn train(mut model: Tiny, optimizer: &mut ModuleOptimizer, updates: std::ops::Range<u64>, device: &Device) -> Tiny {
  for update in updates {
    let grads = GradientsParams::from_grads(model.loss(update, device).backward(), &model);
    model = optimizer.step(RATE, model, grads);
  }

  model
}

/// A module of a norm and a map, the shapes a hand-written `PyTorch` state dict covers.
#[derive(Module, Debug)]
struct Small {
  /// The norm: `gamma`/`beta` here, `weight`/`bias` in `PyTorch`.
  norm: LayerNorm,
  /// The map: `[in, out]` here, `[out, in]` in `PyTorch`.
  map: Linear,
}

impl Small {
  /// A norm over 2 and a map from 2 to 3, at Burn's zeros and ones.
  fn new(device: &Device) -> Self {
    Self {
      norm: norm_layer(2, device),
      map: linear_layer(2, 3, device),
    }
  }
}

/// Save options for `naming`, without state or metadata.
fn named(naming: Naming) -> SaveOptions {
  SaveOptions {
    naming,
    ..SaveOptions::default()
  }
}

/// Each tensor of `model` by path: its bytes.
fn values<M: Module>(model: &M) -> BTreeMap<String, Vec<u8>> {
  tensors(model)
    .expect("readable tensors")
    .into_iter()
    .map(|tensor| (tensor.path, tensor.bytes.to_vec()))
    .collect()
}

/// A report with nothing missing and nothing unused.
fn assert_whole(report: &LoadReport, what: &str) {
  assert!(
    report.missing.is_empty() && report.unused.is_empty() && !report.applied.is_empty(),
    "{what}: {report:?}"
  );
}

#[test]
fn a_bpk_keeps_the_ids_and_the_same_module_gives_the_same_bytes() {
  let device = compute().device();
  let model = Tiny::filled(5, device);

  let once = to_bpk(&model).expect("burnpack bytes");
  let twice = to_bpk(&model).expect("burnpack bytes");
  assert_eq!(once, twice, "to_bpk twice");
  assert_eq!(
    once,
    to_bpk(&Tiny::filled(5, device)).expect("bytes"),
    "a second module of the same seed"
  );

  let fresh = Tiny::new(device);
  let (loaded, report) = from_bpk(fresh, &once, compute()).expect("the bytes load");

  assert_whole(&report, "from_bpk");
  assert_eq!(values(&loaded), values(&model));
  for tensor in loaded.collect(None, None, false) {
    assert_eq!(tensor.param_id, Some(param_id(&tensor.name).val()), "{}", tensor.name);
  }
}

/// Each parameter of `model` by path: its id.
fn ids<M: Module>(model: &M) -> BTreeMap<String, Option<u64>> {
  model
    .collect(None, None, false)
    .into_iter()
    .map(|tensor| (tensor.name.clone(), tensor.param_id))
    .collect()
}

#[test]
fn a_load_from_a_container_without_ids_gives_path_ids_and_the_same_bpk_bytes() {
  let scratch = tempfile::tempdir().expect("a scratch folder");
  let device = compute().device();
  let model = Tiny::filled(8, device);
  let (want, want_digest) = to_bpk_with_digest(&model).expect("burnpack bytes and their digest");
  assert_eq!(
    want_digest,
    digest(&model).expect("a digest"),
    "the digest read from the bytes"
  );

  let (first, second) = (Tiny::new(device), Tiny::new(device));
  assert_ne!(
    ids(&first),
    ids(&second),
    "Burn gives each fresh module its own random ids"
  );
  assert_eq!(
    to_bpk(&first).expect("bytes"),
    to_bpk(&second).expect("bytes"),
    "the same weights under random ids give the same bytes"
  );

  for (name, format, naming) in [
    ("tiny.safetensors", Format::Safetensors, Naming::Burn),
    ("torch.safetensors", Format::Safetensors, Naming::Torch),
    ("tiny.pt", Format::Torch, Naming::Torch),
  ] {
    let path = scratch.path().join(name);
    save(&model, None, &path, format, &named(naming)).expect("the save writes");

    let loads = [Tiny::new(device), Tiny::new(device)].map(|fresh| {
      load(fresh, &path, &LoadOptions::default(), compute())
        .expect("the file loads")
        .0
    });

    for loaded in &loads {
      for (path, id) in ids(loaded) {
        assert_eq!(id, Some(param_id(&path).val()), "{name}: {path}");
      }

      assert_eq!(
        to_bpk(loaded).expect("bytes"),
        want,
        "{name}: the loaded module's .bpk bytes"
      );
    }
  }
}

#[test]
fn a_bpk_burn_wrote_with_random_ids_loads_with_path_ids() {
  let scratch = tempfile::tempdir().expect("a scratch folder");
  let device = compute().device();
  let foreign = Tiny::new(device);
  let path = scratch.path().join("foreign.bpk");

  // Burn's own writer, with the random ids Burn gave the fresh module.
  let mut store = BurnpackStore::from_file(&path).auto_extension(false);
  foreign.save_into(&mut store).expect("Burn writes the file");
  let bytes = std::fs::read(&path).expect("the file");
  assert!(
    ids(&foreign).iter().any(|(path, id)| *id != Some(param_id(path).val())),
    "the file holds ids that are not the paths' ones"
  );

  let (from_file, report) = load(Tiny::new(device), &path, &LoadOptions::default(), compute()).expect("the file loads");
  assert_whole(&report, "load");
  let (from_bytes, report) = from_bpk(Tiny::new(device), &bytes, compute()).expect("the bytes load");
  assert_whole(&report, "from_bpk");

  for (what, loaded) in [("load", &from_file), ("from_bpk", &from_bytes)] {
    for (path, id) in ids(loaded) {
      assert_eq!(id, Some(param_id(&path).val()), "{what}: {path}");
    }
  }
}

#[test]
fn a_bpk_export_refuses_an_optimiser_record_not_keyed_by_the_paths_ids() {
  let scratch = tempfile::tempdir().expect("a scratch folder");
  let device = compute().training();
  let mut optimizer = AdamWConfig::new().init();
  let model = train(Tiny::new(&device), &mut optimizer, 0..1, &device);
  let record = optimizer.into_bytes().expect("the optimiser's record");
  let cursor = json!({});
  let options = SaveOptions {
    state: true,
    ..SaveOptions::default()
  };

  let refused = save(
    &model,
    Some(&TrainState {
      optimizer: &record,
      cursor: &cursor,
    }),
    &scratch.path().join("tiny.bpk"),
    Format::Bpk,
    &options,
  );

  assert!(
    matches!(&refused, Err(NnError::Weights(WeightsError::State { .. }))),
    "{refused:?}"
  );
  let written: Vec<_> = std::fs::read_dir(scratch.path()).expect("the folder").collect();
  assert!(written.is_empty(), "nothing was written: {written:?}");
}

#[test]
fn the_digest_is_the_same_in_every_container() {
  let scratch = tempfile::tempdir().expect("a scratch folder");
  let model = Tiny::filled(9, compute().device());
  let want = digest(&model).expect("a digest");

  let cases = [
    ("model.bpk", Format::Bpk, Naming::Burn),
    ("burn.safetensors", Format::Safetensors, Naming::Burn),
    ("torch.safetensors", Format::Safetensors, Naming::Torch),
    ("model.pt", Format::Torch, Naming::Torch),
  ];

  for (name, format, naming) in cases {
    let dir = scratch.path().join(name);
    let path = dir.join(name);
    let saved = save(&model, None, &path, format, &named(naming)).expect("the save writes");
    assert_eq!(saved.digest, want, "{name}: the saved digest");
    assert_eq!(saved.sidecar["weights_digest"], want.to_hex(), "{name}: export.json");
    assert_eq!(saved.sidecar["resumable"], false, "{name}: no state rode along");
    assert!(
      dir.join(format!("{name}{SIDECAR}")).is_file(),
      "{name}: the card beside the file"
    );

    let (loaded, report) =
      load(Tiny::new(compute().device()), &path, &LoadOptions::default(), compute()).expect("the file loads");
    assert_whole(&report, name);
    assert_eq!(digest(&loaded).expect("a digest"), want, "{name}: loaded back");
  }

  // A Burn-named safetensors file holds the module's tensors as they are, so its own tensor digest is the weights'.
  let file = std::fs::read(scratch.path().join("burn.safetensors/burn.safetensors")).expect("the file");
  let header = the_formats::safetensors::header(&file).expect("a header");
  assert_eq!(the_formats::digest::tensors(header.views(&file).expect("views")), want);

  // PyTorch names: norms as `weight`/`bias`, maps transposed to `[out, in]`.
  let torch = the_formats::inspect(&scratch.path().join("torch.safetensors/torch.safetensors")).expect("a header");
  let shape = |name: &str| {
    torch
      .tensors
      .iter()
      .find(|tensor| tensor.name == name)
      .map(|tensor| tensor.shape.clone())
  };
  assert_eq!(shape("block.norm1.weight"), Some(vec![WIDTH as u64]));
  assert_eq!(shape("block.norm1.gamma"), None);
  assert_eq!(shape("head.weight"), Some(vec![3, WIDTH as u64]));
  assert_eq!(torch.metadata.get("the.naming").map(String::as_str), Some("torch"));
}

#[test]
fn our_pt_equals_the_committed_golden_bytes_and_reads_back_with_nothing_missing() {
  let scratch = tempfile::tempdir().expect("a scratch folder");
  let model = Tiny::filled(11, compute().device());
  let path = scratch.path().join("tiny.pt");

  let saved: Saved = save(&model, None, &path, Format::Torch, &named(Naming::Torch)).expect("the .pt writes");
  let entry = &saved.files[0];
  println!("tiny .pt: {} bytes, blake3 {}", entry.bytes, entry.blake3.to_hex());

  assert_eq!(entry.path, "tiny.pt");
  assert_eq!(
    (entry.bytes, entry.blake3.to_hex().as_str()),
    (GOLDEN_PT_BYTES, GOLDEN_PT_BLAKE3),
    "the committed golden"
  );

  let again = scratch.path().join("again.pt");
  save(&model, None, &again, Format::Torch, &named(Naming::Torch)).expect("a second .pt");
  assert_eq!(
    std::fs::read(&path).ok(),
    std::fs::read(&again).ok(),
    "two saves, the same bytes"
  );

  let (loaded, report) =
    load(Tiny::new(compute().device()), &path, &LoadOptions::default(), compute()).expect("PytorchStore reads it");
  assert_whole(&report, "our .pt");
  assert_eq!(values(&loaded), values(&model));
}

#[test]
fn a_synthetic_pytorch_state_dict_loads_and_a_missing_tensor_is_an_error_unless_partial() {
  let scratch = tempfile::tempdir().expect("a scratch folder");
  let f32s = |values: &[f32]| values.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<u8>>();
  let (weight, bias, map, map_bias) = (
    f32s(&[2.0, 3.0]),
    f32s(&[0.5, -0.5]),
    f32s(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
    f32s(&[7.0, 8.0, 9.0]),
  );

  // PyTorch's layout: the map's weight is `[out, in]`, and a training wrapper put `module.` before every name.
  let all = [
    TensorView {
      name: "module.norm.weight",
      dtype: Dtype::F32,
      shape: &[2],
      bytes: &weight,
    },
    TensorView {
      name: "module.norm.bias",
      dtype: Dtype::F32,
      shape: &[2],
      bytes: &bias,
    },
    TensorView {
      name: "module.map.weight",
      dtype: Dtype::F32,
      shape: &[3, 2],
      bytes: &map,
    },
    TensorView {
      name: "module.map.bias",
      dtype: Dtype::F32,
      shape: &[3],
      bytes: &map_bias,
    },
  ];
  let write = |name: &str, tensors: &[TensorView<'_>], extra: Option<&torch::Plain>| {
    let path = scratch.path().join(name);
    let file = std::fs::File::create(&path).expect("a file");
    torch::write_state_dict(file, tensors, extra).expect("a state dict");

    path
  };
  let checkpoint = torch::Plain::from_json(&json!({ "epoch": 3, "note": "synthetic" }));
  let whole = write("whole.pt", &all, Some(&checkpoint));
  let without_bias: Vec<TensorView<'_>> = all
    .iter()
    .copied()
    .filter(|tensor| tensor.name != "module.norm.bias")
    .collect();
  let short = write("short.pt", &without_bias, None);

  let options = LoadOptions {
    top_level_key: Some(torch::STATE_DICT_KEY.to_owned()),
    remap: vec![(r"^module\.".to_owned(), String::new())],
    ..LoadOptions::default()
  };
  let (small, report) = load(Small::new(compute().device()), &whole, &options, compute()).expect("it loads");
  assert_whole(&report, "a synthetic checkpoint");

  let read = |tensor: Tensor<2>| tensor.into_data().try_to_vec::<f32>().expect("f32 data");
  let read1 = |tensor: Tensor<1>| tensor.into_data().try_to_vec::<f32>().expect("f32 data");
  assert_eq!(
    read(small.map.weight.val()),
    [1.0, 3.0, 5.0, 2.0, 4.0, 6.0],
    "transposed to [in, out]"
  );
  assert_eq!(read1(small.norm.gamma.val()), [2.0, 3.0], "weight -> gamma");
  assert_eq!(
    small.norm.beta.as_ref().map(|beta| read1(beta.val())),
    Some(vec![0.5, -0.5]),
    "bias -> beta"
  );

  let plain = LoadOptions {
    remap: options.remap.clone(),
    ..LoadOptions::default()
  };
  let refused = load(Small::new(compute().device()), &short, &plain, compute());
  assert!(
    matches!(&refused, Err(NnError::Weights(WeightsError::Missing { missing, .. })) if missing == &["norm.beta"]),
    "{:?}",
    refused.err()
  );

  let partial = LoadOptions { partial: true, ..plain };
  let (small, report) = load(Small::new(compute().device()), &short, &partial, compute()).expect("a partial load");
  assert_eq!(report.missing, ["norm.beta"]);
  assert_eq!(report.applied.len(), 3);
  assert_eq!(
    small.norm.beta.as_ref().map(|beta| read1(beta.val())),
    Some(vec![0.0, 0.0]),
    "the module keeps its own value"
  );
}

#[test]
fn an_optimiser_state_follows_weights_through_safetensors() {
  let device = compute().training();

  let mut optimizer = AdamWConfig::new().init();
  let straight = values(&train(Tiny::filled(3, &device), &mut optimizer, 0..6, &device));

  for naming in [Naming::Burn, Naming::Torch] {
    let scratch = tempfile::tempdir().expect("a scratch folder");
    let path = scratch.path().join("state.safetensors");
    let cursor = json!({ "schema": "the.cursor/1", "units": { "unit": "update", "done": 3, "total": 6 } });

    let mut optimizer = AdamWConfig::new().init();
    let model = train(Tiny::filled(3, &device), &mut optimizer, 0..3, &device);
    let record = optimizer.into_bytes().expect("the optimiser's record");
    let state = TrainState {
      optimizer: &record,
      cursor: &cursor,
    };
    let options = SaveOptions {
      naming,
      state: true,
      ..SaveOptions::default()
    };
    let saved = save(&model, Some(&state), &path, Format::Safetensors, &options).expect("the save writes");
    assert_eq!(saved.sidecar["resumable"], true);
    drop((model, optimizer));

    // A fresh module with Burn's random ids: the load sets its ids from its paths, and the record is rebuilt for
    // them by path.
    let fresh = Tiny::new(&device);
    let (model, report) = load(fresh, &path, &LoadOptions::default(), compute()).expect("the weights load");
    assert_whole(&report, "weights with a state");

    let loaded = load_state(&model, &path).expect("the state reads").expect("a state");
    assert_eq!(loaded.cursor, cursor);

    let mut optimizer = AdamWConfig::new()
      .init()
      .from_bytes(loaded.optimizer)
      .expect("the record loads");
    let resumed = values(&train(model, &mut optimizer, 3..6, &device));
    assert_eq!(resumed, straight, "{naming:?}: 3 + 3 steps equal 6, bit for bit");

    // The state mattered: the same weights with a fresh optimiser end elsewhere.
    let (model, _) = load(Tiny::new(&device), &path, &LoadOptions::default(), compute()).expect("the weights load");
    let forgetful = values(&train(model, &mut AdamWConfig::new().init(), 3..6, &device));
    assert_ne!(forgetful, straight, "{naming:?}: without the state");
  }
}

#[test]
fn a_bpk_export_with_state_keeps_the_optimiser_record_beside_it() {
  let scratch = tempfile::tempdir().expect("a scratch folder");
  let device = compute().training();
  let mut optimizer = AdamWConfig::new().init();
  let model = train(Tiny::filled(4, &device), &mut optimizer, 0..2, &device);
  let record = optimizer.into_bytes().expect("the optimiser's record");
  let cursor = json!({ "units": { "done": 2 } });
  let path = scratch.path().join("tiny.bpk");

  let options = SaveOptions {
    state: true,
    ..SaveOptions::default()
  };
  let saved = save(
    &model,
    Some(&TrainState {
      optimizer: &record,
      cursor: &cursor,
    }),
    &path,
    Format::Bpk,
    &options,
  )
  .expect("the save writes");

  let names: Vec<&str> = saved.files.iter().map(|file| file.path.as_str()).collect();
  assert_eq!(names, ["tiny.bpk", "tiny.optim.bpk", "tiny.bpk.export.json"]);

  let loaded = load_state(&model, &path).expect("the state reads").expect("a state");
  assert_eq!(&*loaded.optimizer, &*record, "the record as it was given");
  assert_eq!(loaded.cursor, cursor);
}

#[test]
fn a_bpk_beside_another_saves_optimiser_record_is_refused() {
  let scratch = tempfile::tempdir().expect("a scratch folder");
  let device = compute().training();
  let options = SaveOptions {
    state: true,
    ..SaveOptions::default()
  };
  let path = scratch.path().join("tiny.bpk");
  let cursor = json!({ "units": { "done": 2 } });

  let mut optimizer = AdamWConfig::new().init();
  let model = train(Tiny::filled(4, &device), &mut optimizer, 0..2, &device);
  let record = optimizer.into_bytes().expect("the optimiser's record");
  let state = TrainState {
    optimizer: &record,
    cursor: &cursor,
  };
  save(&model, Some(&state), &path, Format::Bpk, &options).expect("the save writes");

  // A later save's record lands beside the earlier weights and cursor, as a move cut short between the two leaves it.
  let mut later = AdamWConfig::new().init();
  let _ = train(Tiny::filled(4, &device), &mut later, 0..3, &device);
  let other = later.into_bytes().expect("the later record");
  assert_ne!(&*other, &*record, "the two saves' records differ");
  std::fs::write(scratch.path().join("tiny.optim.bpk"), &*other).expect("the later record is written");

  let refused = load_state(&model, &path);

  assert!(
    matches!(refused, Err(NnError::Weights(WeightsError::State { .. }))),
    "a record that is not the save's own is refused: {refused:?}"
  );
}

#[test]
fn a_load_with_burn_device_set_to_nonsense_lands_on_the_compute_device() {
  if let Some(path) = std::env::var_os(CHILD) {
    in_the_child(Path::new(&path));
    return;
  }

  let scratch = tempfile::tempdir().expect("a scratch folder");
  let device = compute().training();
  let mut optimizer = AdamWConfig::new().init();
  let model = train(Tiny::filled(6, &device), &mut optimizer, 0..1, &device);
  let record = optimizer.into_bytes().expect("the optimiser's record");
  let path = scratch.path().join("state.safetensors");
  let options = SaveOptions {
    state: true,
    ..SaveOptions::default()
  };
  let cursor = json!({});
  save(
    &model,
    Some(&TrainState {
      optimizer: &record,
      cursor: &cursor,
    }),
    &path,
    Format::Safetensors,
    &options,
  )
  .expect("the save writes");
  std::fs::write(scratch.path().join("record.bpk"), &*record).expect("the record");

  let child = Command::new(std::env::current_exe().expect("this test binary"))
    .args([
      "--exact",
      "a_load_with_burn_device_set_to_nonsense_lands_on_the_compute_device",
      "--test-threads",
      "1",
    ])
    .env(CHILD, &path)
    .env("BURN_DEVICE", "nonsense")
    .env("THE_NO_DOTENV", "1")
    .output()
    .expect("the child runs");
  let stdout = String::from_utf8_lossy(&child.stdout);

  assert!(
    child.status.success(),
    "the child: {}\n{stdout}\n{}",
    child.status,
    String::from_utf8_lossy(&child.stderr)
  );

  // A filter that matches no test also exits 0: the child must have run this one test.
  assert!(
    stdout.contains("test result: ok. 1 passed;"),
    "the child ran exactly one test:\n{stdout}"
  );
}

/// The child's checks: weights and state load without Burn's default device, and the state is the record saved.
fn in_the_child(path: &Path) {
  // Burn's default device panics on this value; nothing below may ask for it.
  assert_eq!(std::env::var("BURN_DEVICE").ok().as_deref(), Some("nonsense"));

  let fresh = Tiny::filled(1, compute().device());
  let (model, report) = load(fresh, path, &LoadOptions::default(), compute()).expect("the weights load");
  assert_whole(&report, "in the child");
  assert!(
    model.devices().iter().all(|device| device == compute().device()),
    "every tensor is on the compute's device"
  );

  let loaded = load_state(&model, path).expect("the state reads").expect("a state");
  let record = std::fs::read(path.with_file_name("record.bpk")).expect("the record");
  let original = Reader::from_bytes(burn::tensor::Bytes::from_bytes_vec(record)).expect("burnpack");
  let rebuilt = Reader::from_bytes(loaded.optimizer).expect("burnpack");

  let mut names = original.tensor_names();
  names.sort_unstable();
  assert_eq!(
    names,
    rebuilt.tensor_names(),
    "the same ids and fields: the module's ids are path-derived"
  );
  for name in names {
    assert_eq!(
      original.tensor_data(name).ok(),
      rebuilt.tensor_data(name).ok(),
      "{name}"
    );
  }

  assert_eq!(original.scalars(), rebuilt.scalars());
  assert_eq!(original.metadata(), rebuilt.metadata());
}

#[test]
fn a_save_the_container_cannot_hold_is_refused_before_anything_is_written() {
  let scratch = tempfile::tempdir().expect("a scratch folder");
  let model = Tiny::filled(2, compute().device());
  let record = to_bpk(&model).expect("any burnpack bytes");
  let cursor = json!({});
  let state = TrainState {
    optimizer: &record,
    cursor: &cursor,
  };
  let with_state = SaveOptions {
    naming: Naming::Torch,
    state: true,
    ..SaveOptions::default()
  };
  let reserved = SaveOptions {
    metadata: BTreeMap::from([("the.cursor".to_owned(), "{}".to_owned())]),
    ..SaveOptions::default()
  };

  let refusals = [
    save(
      &model,
      None,
      &scratch.path().join("m.onnx"),
      Format::Onnx,
      &SaveOptions::default(),
    ),
    save(
      &model,
      Some(&state),
      &scratch.path().join("m.pt"),
      Format::Torch,
      &with_state,
    ),
    save(
      &model,
      None,
      &scratch.path().join("m.pt"),
      Format::Torch,
      &named(Naming::Burn),
    ),
    save(
      &model,
      None,
      &scratch.path().join("m.bpk"),
      Format::Bpk,
      &named(Naming::Torch),
    ),
    save(
      &model,
      Some(&state),
      &scratch.path().join("m.bpk"),
      Format::Bpk,
      &SaveOptions::default(),
    ),
    save(&model, None, &scratch.path().join("m.bpk"), Format::Bpk, &reserved),
  ];

  for refusal in refusals {
    assert!(
      matches!(
        refusal,
        Err(NnError::Weights(
          WeightsError::Unsupported { .. } | WeightsError::Naming { .. } | WeightsError::Reserved { .. }
        ))
      ),
      "{refusal:?}"
    );
  }

  let written: Vec<_> = std::fs::read_dir(scratch.path()).expect("the folder").collect();
  assert!(written.is_empty(), "nothing was written: {written:?}");

  let onnx = scratch.path().join("graph.onnx");
  std::fs::write(&onnx, b"\x08\x09").expect("a file");
  assert!(load(Tiny::new(compute().device()), &onnx, &LoadOptions::default(), compute()).is_err());
}

#[test]
fn every_naming_is_listed_and_read_back_from_its_name() {
  for naming in Naming::ALL {
    assert_eq!(Naming::from_name(naming.name()), Some(naming));
    assert_eq!(serde_json::to_value(naming).ok(), Some(json!(naming.name())));
  }

  assert_eq!(Naming::ALL.map(Naming::name), ["burn", "torch"]);
  assert_eq!(Naming::from_name("pytorch"), None);
}
