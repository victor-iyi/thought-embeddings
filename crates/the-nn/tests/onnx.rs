//! The ONNX export: the graph passes `check` with the documented inputs, output and operators and carries the model's
//! weights and its card; two exports are byte-identical; the windowed model is refused; and under `onnx-run`, `tract`
//! computes what the Flex forward does on tiles of two shapes through one plan.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

mod common;

use std::collections::BTreeMap;
use std::path::Path;

use burn::module::Module;
use the_formats::onnx::{self, Dim, OPERATORS};
use the_nn::batch::{FitScale, FitTables};
use the_nn::config::{EncoderConfig, ModelConfig, WindowedConfig};
use the_nn::error::NnError;
use the_nn::harmonics::MontageBasis;
use the_nn::model::Model;
use the_nn::onnx::{AXES, CARD_KEY, INPUTS, OUTPUT, OnnxError, OnnxOptions, export};
use the_nn::weights::{self, Saved};

use common::{RATE_HZ, SEED, TEXT_DIM, compute, montage, small, tables, uniform};

/// The channels of the small model's montage.
const CHANNELS: usize = 28;

/// A model of `config` over `channels` channels, its weights drawn under `seed`, recording no graph.
fn model(config: &EncoderConfig, channels: usize, seed: u64) -> Model {
  Model::build(
    &ModelConfig::Encoder(config.clone()),
    &montage(channels, config.degree),
    RATE_HZ,
    TEXT_DIM,
    seed,
    compute(),
  )
  .expect("the model builds")
  .valid()
}

/// A Euclidean-alignment fit over `channels` channels and three classes: each group's matrix near the identity.
fn full(channels: usize) -> FitTables {
  let diagonal = tables(channels, 3);
  let noise = uniform(SEED, 73, 3 * channels * channels, 0.1);

  #[expect(clippy::cast_possible_truncation, reason = "fit tables are f32")]
  let matrix = noise
    .iter()
    .enumerate()
    .map(|(at, value)| {
      let (row, column) = ((at / channels) % channels, at % channels);

      (f64::from(u8::from(row == column)) + value) as f32
    })
    .collect();

  FitTables {
    scale: FitScale::Full(matrix),
    ..diagonal
  }
}

/// The montage the small model is built over.
fn small_montage() -> MontageBasis {
  montage(CHANNELS, small().degree)
}

/// Exports `model`, built over `trained`, with `fit` into `dir` as `encoder.onnx`; returns what was saved and the
/// file's bytes.
fn export_into(dir: &Path, model: &Model, trained: &MontageBasis, fit: &FitTables) -> (Saved, Vec<u8>) {
  let options = OnnxOptions {
    metadata: BTreeMap::from([("the.run".to_owned(), "a test run".to_owned())]),
    montage: Some(trained.clone()),
  };
  let path = dir.join("encoder.onnx");
  let saved = export(model, fit, &path, &options).expect("the encoder exports");
  let bytes = std::fs::read(&path).expect("the export is readable");

  (saved, bytes)
}

#[test]
fn the_graph_passes_check_with_the_documented_inputs_output_operators_weights_and_card() {
  let dir = tempfile::tempdir().expect("a temporary folder");
  let model = model(&small(), CHANNELS, 3);
  let trained = small_montage();
  let (saved, bytes) = export_into(dir.path(), &model, &trained, &tables(CHANNELS, 3));

  let info = onnx::check(&bytes).expect("the export passes the checker");

  eprintln!(
    "{} nodes, {} initializers, operators {:?}",
    info.nodes, info.initializers, info.operators
  );
  assert_eq!((info.opset, info.ir_version), (20, 9));
  assert!(
    info.operators.keys().all(|op| OPERATORS.contains(&op.as_str())),
    "every operator is in the allowed set"
  );

  let [windows, samples, batch, words] = AXES.map(Dim::param);
  let declared: Vec<(&str, &str, Vec<Dim>)> = vec![
    (INPUTS[0], "f32", vec![windows.clone(), samples, Dim::Fixed(28)]),
    (INPUTS[1], "i64", vec![windows.clone()]),
    (INPUTS[2], "i64", vec![windows]),
    (INPUTS[3], "i64", vec![batch.clone(), words.clone()]),
    (INPUTS[4], "bool", vec![batch.clone(), words]),
  ];
  let found: Vec<(&str, &str, Vec<Dim>)> = info
    .inputs
    .iter()
    .map(|input| {
      (
        input.name.as_str(),
        input.dtype.name(),
        input.dims.clone().expect("declared"),
      )
    })
    .collect();

  assert_eq!(found, declared, "the inputs, in order, with their dynamic axes");
  assert_eq!(info.outputs.len(), 1);
  assert_eq!(info.outputs[0].name, OUTPUT);
  assert_eq!(info.outputs[0].dtype, the_formats::Dtype::F32);
  assert_eq!(
    info.outputs[0].dims,
    Some(vec![batch, Dim::Fixed(768)]),
    "the output's shape is inferred through the whole graph"
  );

  // Every initializer under the model's paths holds the model's tensor, byte for byte.
  let tensors: BTreeMap<String, weights::OwnedTensor> = weights::tensors(&model)
    .expect("the tensors read back")
    .into_iter()
    .map(|tensor| (tensor.path.clone(), tensor))
    .collect();
  let initializers = onnx::initializers(&bytes).expect("the initializers decode");
  let params: Vec<_> = initializers
    .iter()
    .filter(|init| tensors.contains_key(&init.name))
    .collect();

  assert!(params.len() > 10, "the weights are initializers named by their paths");
  for init in params {
    let tensor = &tensors[&init.name];
    assert_eq!(
      (init.shape.as_slice(), init.bytes),
      (tensor.shape.as_slice(), &tensor.bytes[..]),
      "{}",
      init.name
    );
  }

  // The card rides in the file and beside it.
  let contents = the_formats::inspect(&dir.path().join("encoder.onnx")).expect("inspect reads the export");
  let card: serde_json::Value = serde_json::from_str(&contents.metadata[CARD_KEY]).expect("the card is JSON");
  let beside: serde_json::Value =
    serde_json::from_slice(&std::fs::read(dir.path().join("encoder.onnx.export.json")).expect("the card"))
      .expect("JSON");

  assert_eq!(card, saved.sidecar);
  assert_eq!(beside, saved.sidecar);
  assert_eq!(card["format"], "onnx");
  assert_eq!(card["resumable"], false);
  assert_eq!(card["metadata"]["the.run"], "a test run");
  assert_eq!(card["graph"]["call"], "one tile per call; the caller pads");

  // The card names the channels of the `C` axis in order, with their positions and the basis the filters came from.
  let named = &card["graph"]["montage"];
  let channels: Vec<&str> = named["channels"]
    .as_array()
    .expect("the montage's channels")
    .iter()
    .map(|name| name.as_str().expect("a channel name"))
    .collect();

  assert_eq!(channels, trained.channels, "the channels, in the order of the `C` axis");
  assert_eq!(
    card["graph"]["inputs"][0]["dims"][2],
    channels.len(),
    "one name per channel of `windows`"
  );
  assert_eq!(named["xyz"], serde_json::json!(trained.xyz));
  assert_eq!(named["degree"], small().degree);
  assert_eq!(named["basis"]["dims"], serde_json::json!([CHANNELS, trained.width()]));
  assert_eq!(named["basis"]["digest"].as_str().map(str::len), Some(64));
  assert_eq!(
    card["weights_digest"],
    weights::digest(&model).expect("a digest").to_hex()
  );
  assert_eq!(saved.digest, weights::digest(&model).expect("a digest"));
  assert_eq!(
    saved.files.iter().map(|file| file.path.as_str()).collect::<Vec<_>>(),
    ["encoder.onnx", "encoder.onnx.export.json"]
  );
}

#[test]
fn a_euclidean_alignment_fit_exports_and_passes_the_checker() {
  let dir = tempfile::tempdir().expect("a temporary folder");
  let model = model(&small(), CHANNELS, 3);
  let (saved, bytes) = export_into(dir.path(), &model, &small_montage(), &full(CHANNELS));

  onnx::check(&bytes).expect("the export passes the checker");
  assert_eq!(saved.sidecar["graph"]["fit"]["scale"], "full");
}

#[test]
fn two_exports_of_one_model_are_byte_identical() {
  let (first, second) = (
    tempfile::tempdir().expect("a folder"),
    tempfile::tempdir().expect("a folder"),
  );
  let model = model(&small(), CHANNELS, 3);
  let fit = tables(CHANNELS, 3);
  let trained = small_montage();

  let (saved_first, bytes_first) = export_into(first.path(), &model, &trained, &fit);
  let (saved_second, bytes_second) = export_into(second.path(), &model, &trained, &fit);

  assert!(bytes_first == bytes_second, "the graphs differ");
  assert_eq!(
    saved_first.files, saved_second.files,
    "the files and their hashes are the same"
  );
}

#[test]
fn an_export_of_the_windowed_model_is_refused_before_anything_is_written() {
  let dir = tempfile::tempdir().expect("a temporary folder");
  let config = WindowedConfig::default();
  let model = Model::build(
    &ModelConfig::Windowed(config.clone()),
    &montage(config.channels as usize, config.degree),
    RATE_HZ,
    TEXT_DIM,
    5,
    compute(),
  )
  .expect("the model builds");

  let result = export(
    &model,
    &tables(config.channels as usize, 1),
    &dir.path().join("windowed.onnx"),
    &OnnxOptions::default(),
  );

  let Err(NnError::Onnx(OnnxError::Unsupported { kind })) = result else {
    panic!("the windowed model is refused, not {result:?}");
  };
  assert_eq!(kind, the_nn::config::ModelKind::Windowed);
  assert_eq!(
    std::fs::read_dir(dir.path()).expect("the folder lists").count(),
    0,
    "nothing is written"
  );
}

#[test]
fn an_export_without_its_training_montage_or_with_another_is_refused_before_anything_is_written() {
  let dir = tempfile::tempdir().expect("a temporary folder");
  let model = model(&small(), CHANNELS, 3);
  let fit = tables(CHANNELS, 3);
  let trained = small_montage();

  // The same names over other positions make another basis; so does another degree.
  let moved: Vec<[f64; 3]> = trained.xyz.iter().map(|[x, y, z]| [*y, *x, *z]).collect();
  let others = [
    None,
    Some(MontageBasis::from_positions(&trained.channels, &moved, trained.degree).expect("a montage")),
    Some(montage(CHANNELS, trained.degree + 1)),
    Some(montage(CHANNELS - 1, trained.degree)),
  ];

  for other in others {
    let given = other.is_some();
    let result = export(
      &model,
      &fit,
      &dir.path().join("encoder.onnx"),
      &OnnxOptions {
        montage: other,
        ..OnnxOptions::default()
      },
    );

    let Err(NnError::Onnx(OnnxError::Montage { reason })) = result else {
      panic!("a montage that is not the encoder's is refused, not {result:?}");
    };
    eprintln!("refused (montage given: {given}): {reason}");
  }

  assert_eq!(
    std::fs::read_dir(dir.path()).expect("the folder lists").count(),
    0,
    "nothing is written"
  );
}

/// One tile and its readings, as the graph takes them and as the Flex forward does.
#[cfg(feature = "onnx-run")]
struct Case {
  /// Tokens per window of the tile.
  tokens: usize,
  /// Each window's valid samples and class; `None` is a padding window.
  windows: Vec<Option<(usize, usize)>>,
  /// The table row of every word slot, reading by reading; the window count is the zero row.
  place: Vec<Vec<usize>>,
}

/// The two tile shapes: 4 windows of 31 tokens (one a padding window) in 2 readings of 2 slots, and 5 windows of 80
/// tokens in 3 readings of 3 slots; each has readings with padding words.
#[cfg(feature = "onnx-run")]
fn cases() -> [Case; 2] {
  [
    Case {
      tokens: 31,
      windows: vec![Some((121, 0)), Some((60, 1)), None, Some((3, 2))],
      place: vec![vec![1, 0], vec![3, 4]],
    },
    Case {
      tokens: 80,
      windows: vec![
        Some((318, 2)),
        Some((200, 0)),
        Some((77, 1)),
        Some((5, 1)),
        Some((290, 0)),
      ],
      place: vec![vec![4, 2, 0], vec![1, 5, 5], vec![3, 5, 5]],
    },
  ]
}

/// The variable naming a folder the run test writes each export (`model-{C}.onnx`) and each tile's inputs and Flex
/// outputs (`io-{C}-{case}.json`) into, for an independent ONNX runtime to check; unset, nothing is written.
#[cfg(feature = "onnx-run")]
const DUMP: &str = "THE_ONNX_DUMP";

/// The largest difference between `tract`'s output and the Flex forward over both cases, run through one plan of the
/// export of `model` (built over `trained`) with `fit`, and the largest value.
#[cfg(feature = "onnx-run")]
fn tract_against_flex(model: &Model, trained: &MontageBasis, fit: &FitTables, channels: usize) -> (f64, f64) {
  use the_nn::batch::DeviceBatch;
  use the_nn::dropout::{MaskSource, Mode};
  use tract_onnx::prelude::{Framework, InferenceModelExt, IntoRunnable, TValue, Tensor as Value, tvec};

  use common::{Window, fit_op, flags, ints, read, tile};

  let dir = tempfile::tempdir().expect("a temporary folder");
  let (_, bytes) = export_into(dir.path(), model, trained, fit);
  let dump = the_store::env_var(DUMP).map(std::path::PathBuf::from);

  if let Some(dump) = &dump {
    std::fs::create_dir_all(dump).expect("the dump folder");
    std::fs::write(dump.join(format!("model-{channels}.onnx")), &bytes).expect("the export is dumped");
  }

  let plan = tract_onnx::onnx()
    .model_for_read(&mut bytes.as_slice())
    .expect("tract reads the export")
    .into_optimized()
    .expect("tract optimises the export")
    .into_runnable()
    .expect("tract plans the export");
  let device = compute().device().clone();
  let fit_op = fit_op(fit);
  let (mut error, mut peak) = (0.0_f64, 0.0_f64);

  for (at, case) in cases().iter().enumerate() {
    let windows: Vec<Option<Window>> = case
      .windows
      .iter()
      .enumerate()
      .map(|(index, window)| {
        window.map(|(len, class)| Window::new(len, channels, 100 + 10 * at as u64 + index as u64, class))
      })
      .collect();
    let refs: Vec<Option<&Window>> = windows.iter().map(Option::as_ref).collect();
    let tile = tile(&refs, case.tokens, channels, &device);
    let (rows, slots) = (case.place.len(), case.place[0].len());
    let place: Vec<usize> = case.place.concat();
    let mask: Vec<bool> = place.iter().map(|row| *row != case.windows.len()).collect();
    let samples: Vec<f32> = tile.samples.clone().into_data().try_to_vec().expect("f32 samples");
    let [count, length, _] = tile.samples.dims();

    let batch = DeviceBatch {
      tiles: vec![tile],
      place: ints(place.iter().map(|row| small_int(*row)).collect(), &device),
      word_mask: flags(mask.clone(), [rows, slots], &device),
      keys: ints((0..rows).map(small_int).collect(), &device),
      rows,
      words: slots,
      update: 0,
      seed: 0,
      masks: MaskSource::Device,
    };
    let want = read(model.encode(&batch, &fit_op, Mode::Evaluate));

    let int64 = |values: Vec<usize>, shape: &[usize]| -> TValue {
      let values: Vec<i64> = values.into_iter().map(|value| i64::from(small_int(value))).collect();

      Value::from_shape(shape, &values).expect("an int64 tensor").into()
    };
    let lengths: Vec<usize> = case
      .windows
      .iter()
      .map(|window| window.map_or(0, |(len, _)| len))
      .collect();
    let classes: Vec<usize> = case
      .windows
      .iter()
      .map(|window| window.map_or(0, |(_, class)| class))
      .collect();
    let inputs = tvec![
      Value::from_shape(&[count, length, channels], &samples)
        .expect("the samples")
        .into(),
      int64(lengths.clone(), &[count]),
      int64(classes.clone(), &[count]),
      int64(place.clone(), &[rows, slots]),
      Value::from_shape(&[rows, slots], &mask).expect("the mask").into(),
    ];
    if let Some(dump) = &dump {
      let io = serde_json::json!({
        "shape": [count, length, channels], "samples": samples, "lengths": lengths, "classes": classes,
        "place": place, "rows": rows, "slots": slots, "mask": mask, "want": want,
      });

      std::fs::write(dump.join(format!("io-{channels}-{at}.json")), io.to_string()).expect("the tile is dumped");
    }

    let outputs = plan.run(inputs).expect("tract runs the export");
    let got: Vec<f64> = outputs[0]
      .to_plain_array_view::<f32>()
      .expect("f32 embeddings")
      .iter()
      .map(|value| f64::from(*value))
      .collect();

    assert_eq!(outputs[0].shape(), &[rows, TEXT_DIM]);
    assert!(got.iter().all(|value| value.is_finite()), "every value is finite");

    let case_error = got
      .iter()
      .zip(&want)
      .fold(0.0_f64, |error, (a, b)| error.max((a - b).abs()));
    let case_peak = want.iter().fold(0.0_f64, |peak, value| peak.max(value.abs()));
    eprintln!(
      "tile of {count} windows x {length} samples, {rows} readings x {slots} slots: largest |tract - flex| = \
       {case_error:e}, values up to {case_peak}"
    );
    (error, peak) = (error.max(case_error), peak.max(case_peak));
  }

  (error, peak)
}

/// A small count or index as an `i32`.
#[cfg(feature = "onnx-run")]
fn small_int(value: usize) -> i32 {
  i32::try_from(value).expect("a small count")
}

#[cfg(feature = "onnx-run")]
#[test]
fn tract_computes_what_the_flex_forward_does_on_two_tile_shapes_through_one_plan() {
  // The default encoder over 105 channels with a z-score fit, and the small one with Euclidean alignment.
  let runs = [
    (
      "default encoder, z-score fit",
      model(&EncoderConfig::default(), 105, 7),
      montage(105, EncoderConfig::default().degree),
      tables(105, 3),
      105,
    ),
    (
      "small encoder, Euclidean alignment",
      model(&small(), CHANNELS, 3),
      small_montage(),
      full(CHANNELS),
      CHANNELS,
    ),
  ];

  for (what, model, trained, fit, channels) in &runs {
    let (error, peak) = tract_against_flex(model, trained, fit, *channels);

    eprintln!("{what}: largest |tract - flex| = {error:e}, values up to {peak}");
    // Both in f32, the same graph in another order of operations: 1.3e-6 was the largest difference seen, against
    // values up to 0.77.
    assert!(error < 1e-5, "{what}: the largest difference is {error:e}");
  }
}
