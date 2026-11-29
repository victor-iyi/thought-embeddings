//! The ONNX export of the thought encoder: every module emits itself into a graph beside its `forward`, and
//! [`export`] writes the inference graph of one tile, the fit and the training montage baked in.
//!
//! ```text
//! windows [N, T, C], window_lengths [N], window_class [N]      the fit       -> fitted [N, T, C], gain [N]
//! fitted, gain, window_lengths, place [B, L], word_mask [B, L]  the encoder   -> embeddings [B, d_e]
//! ```
//!
//! The graph is opset 20, IR version 9, with the weights as initializers named by their paths in the model. Dropout is
//! absent. It is checked by [`the_formats::onnx::check`] when written, and its numbers against the Flex forward
//! through `tract-onnx` under the `onnx-run` feature, which only the tests turn on.

mod blocks;
mod encoder;
mod graph;

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{Value as Json, json};
use the_formats::onnx::Dim;
use the_formats::{Dtype, TensorView};
use the_store::FileWriter;

pub use graph::Graph;
pub use the_formats::onnx::Value;

use crate::batch::{FitScale, FitTables};
use crate::config::ModelKind;
use crate::encoder::Encoder;
use crate::error::NnError;
use crate::harmonics::MontageBasis;
use crate::model::Model;
use crate::weights::{self, Export, Format, Naming, OwnedTensor, Saved, WeightsError};

/// The errors of the `onnx` module.
///
/// # Examples
///
/// ```
/// use the_nn::onnx::OnnxError;
///
/// let error = OnnxError::Channels { fit: 104, montage: 105 };
///
/// assert_eq!(error.to_string(), "the fit covers 104 channels, but the encoder's montage has 105");
/// ```
#[derive(Debug, thiserror::Error)]
pub enum OnnxError {
  /// A model kind the export does not hold.
  #[error("an ONNX export holds only the thought encoder, not the `{kind}` model")]
  Unsupported {
    /// The kind refused.
    kind: ModelKind,
  },

  /// A fit over another channel count than the encoder's montage.
  #[error("the fit covers {fit} channels, but the encoder's montage has {montage}")]
  Channels {
    /// The fit's channels.
    fit: usize,
    /// The montage's channels.
    montage: usize,
  },

  /// No training montage was given, or the one given is not the montage the encoder's basis was made from.
  #[error("the training montage is refused: {reason}")]
  Montage {
    /// What is wrong, in words.
    reason: String,
  },

  /// A tensor the graph needs that the model does not hold, or cannot give as f32.
  #[error("cannot put tensor `{path}` in the graph: {reason}")]
  Tensor {
    /// Its path.
    path: String,
    /// What is wrong, in words.
    reason: String,
  },

  /// A module emitted with another number of inputs than it takes.
  #[error("`{module}` takes {expected} inputs, but was given {found}")]
  Inputs {
    /// The module.
    module: &'static str,
    /// The inputs it takes.
    expected: usize,
    /// The inputs it was given.
    found: usize,
  },
}

/// A module that writes its inference computation into an ONNX graph, beside its `forward`.
///
/// Each implementation documents the inputs it reads and the outputs it returns. Parameters are read from the graph
/// by the module's path, which the caller sets with [`Graph::scoped`]; an error is recorded in the graph and reported
/// by [`Graph::finish`].
pub trait Emit {
  /// Emits the module into `graph`, reading `inputs`, and returns its outputs.
  fn emit(&self, graph: &mut Graph<'_>, inputs: &[Value]) -> Vec<Value>;
}

/// The default domain's opset of every export.
pub const OPSET: i64 = 20;

/// The IR version of every export.
pub const IR_VERSION: i64 = 9;

/// The graph inputs, in order: raw samples, valid sample counts, fit classes, word slots' table rows, word mask.
pub const INPUTS: [&str; 5] = ["windows", "window_lengths", "window_class", "place", "word_mask"];

/// The graph output: the sentence vectors, not normalised.
pub const OUTPUT: &str = "embeddings";

/// The dynamic axes: windows `N`, samples per window `T`, readings `B`, word slots per reading `L`.
pub const AXES: [&str; 4] = ["windows", "samples", "batch", "words"];

/// The metadata property that carries the export's card, the content of the card file beside the graph.
pub const CARD_KEY: &str = "the.card";

/// What an export records beyond the graph.
///
/// The whole graph is exported: every axis of [`AXES`] is dynamic, and nothing is narrowed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OnnxOptions {
  /// The caller's metadata, carried verbatim in the card: the run, the state, the recipe, the text encoder, the
  /// licence chain.
  pub metadata: BTreeMap<String, String>,
  /// The training montage, required: its channels name the `C` axis of `windows` in order, and the card carries
  /// them with their positions, the degree and the digest of the basis. [`export`] refuses a montage whose basis is
  /// not the one the encoder holds.
  pub montage: Option<MontageBasis>,
}

/// Writes the inference graph of `model`, with the fit `fit` baked in, to `path`, and its card beside it
/// ([`sidecar_name`](crate::weights::sidecar_name)).
///
/// The graph takes **one tile per call; the caller pads**: `windows [N, T, C]` raw samples (the fit not applied)
/// whose valid rows are `window_lengths [N]` rows after the stem's lead (`(k - s) / 2` rows), zero elsewhere, with `T
/// = s n + k - s` for `n` tokens; `window_class [N]`, each window's row of the fit's classes; `place [B, L]`, the
/// window each word slot takes, or `N` for an empty slot (the zero row); `word_mask [B, L]`, the slots that hold a
/// word, packed from slot 0. It returns `embeddings [B, d_e]`, not normalised. `C` is the training montage's channel
/// count, fixed; `N`, `T`, `B` and `L` are dynamic. A window longer than the encoder's `max_tokens` is not refused by
/// the graph: the caller refuses it, as the feed does.
///
/// The card (the file beside the graph, also the metadata property [`CARD_KEY`]) holds the weights digest, the
/// caller's metadata, the format's limits and this contract, with the training montage: the channel names in the
/// order of the `C` axis, their positions, the harmonic degree and the digest of the basis `Y [C, H]` the filters
/// were made from.
///
/// # Errors
///
/// [`OnnxError::Unsupported`] for a windowed model, before anything is written (the ONNX graph is written for the
/// thought encoder only); the errors of [`FitTables::check`]; [`OnnxError::Channels`] for a fit over another channel
/// count than the montage; [`OnnxError::Montage`] when `options` names no montage or one whose basis is not the
/// encoder's; [`WeightsError::Path`] for a path with no file name; the errors of reading the model's tensors, of
/// [`Graph::finish`], and of writing the files.
pub fn export(model: &Model, fit: &FitTables, path: &Path, options: &OnnxOptions) -> Result<Saved, NnError> {
  let Model::Encoder(encoder) = model else {
    return Err(
      OnnxError::Unsupported {
        kind: ModelKind::Windowed,
      }
      .into(),
    );
  };

  fit.check()?;

  let channels = encoder.projection.channels();
  if fit.channels != channels {
    return Err(
      OnnxError::Channels {
        fit: fit.channels,
        montage: channels,
      }
      .into(),
    );
  }

  let montage = montage_entry(encoder, options.montage.as_ref())?;

  let (Some(dir), Some(name)) = (path.parent(), path.file_name().and_then(|name| name.to_str())) else {
    return Err(WeightsError::Path { path: path.to_owned() }.into());
  };

  // One read of the model's tensors gives both the weights digest and the initializers.
  let tensors = weights::tensors(model)?;
  let digest = the_formats::digest::tensors(tensors.iter().map(OwnedTensor::view));
  let count = tensors.len();
  let by_path: BTreeMap<String, OwnedTensor> = tensors
    .into_iter()
    .map(|tensor| (tensor.path.clone(), tensor))
    .collect();

  let mut card = Export {
    file: name,
    format: Format::Onnx,
    naming: Naming::Burn,
    digest: &digest,
    tensors: count,
    state: None,
    metadata: &options.metadata,
  }
  .json();
  card["graph"] = contract(encoder, fit, &montage);

  let compact = serde_json::to_string(&card).map_err(|error| WeightsError::Sidecar {
    reason: error.to_string(),
  })?;

  // The graph is built in order, node by node: emitting is sequential by nature.
  let mut graph = Graph::new(OPSET, IR_VERSION, &by_path, "");
  let [windows, lengths, class, place, word_mask] = declare(&mut graph, channels);
  let valid = self::encoder::sample_valid(&mut graph, &encoder.stem, &windows, &lengths);
  let fitted = fit.emit(&mut graph, &[windows, class, valid]);
  let [fitted, gain] = graph.take::<2>("FitTables", &fitted);
  let embeddings = model.emit(&mut graph, &[fitted, gain, lengths, place, word_mask]);
  let embeddings = graph.single("Model", &embeddings);

  graph.builder().graph_name("thought-encoder");
  graph.builder().output(&embeddings, OUTPUT);
  graph.builder().metadata(CARD_KEY, &compact);

  // The builder checks the graph before it writes a byte, then streams it, initializers straight from its own
  // copies, into the file as it is hashed: no third copy of the weights is held.
  let mut file = FileWriter::create(dir, name)?;

  if let Err(error) = graph.finish(&mut file) {
    drop(file);
    // A graph refused by the check leaves no empty or partial file behind.
    let _ = std::fs::remove_file(path);

    return Err(error);
  }

  let files = vec![file.finish()?, weights::write_card(dir, name, &card)?];

  Ok(Saved {
    files,
    digest,
    sidecar: card,
  })
}

/// Declares the graph inputs, in the order of [`INPUTS`].
fn declare(graph: &mut Graph<'_>, channels: usize) -> [Value; 5] {
  let [windows, samples, batch, words] = AXES.map(Dim::param);
  let channels = Dim::Fixed(blocks::to_i64(channels));
  let builder = graph.builder();

  [
    builder.input(INPUTS[0], Dtype::F32, &[windows.clone(), samples, channels]),
    builder.input(INPUTS[1], Dtype::I64, std::slice::from_ref(&windows)),
    builder.input(INPUTS[2], Dtype::I64, &[windows]),
    builder.input(INPUTS[3], Dtype::I64, &[batch.clone(), words.clone()]),
    builder.input(INPUTS[4], Dtype::Bool, &[batch, words]),
  ]
}

/// The card's `montage` entry for `montage`, once it is checked to be the montage the encoder's basis was made from.
///
/// # Errors
///
/// [`OnnxError::Montage`] when there is none, or its channel count, degree or rounded basis differ from the
/// encoder's; [`OnnxError::Tensor`] when the encoder's basis cannot be read as f32.
fn montage_entry(encoder: &Encoder, montage: Option<&MontageBasis>) -> Result<Json, NnError> {
  let refused = |reason: String| -> NnError { OnnxError::Montage { reason }.into() };
  let montage =
    montage.ok_or_else(|| refused("none was given; the card must name the channels of the `C` axis".to_owned()))?;
  let projection = &encoder.projection;

  if montage.len() != projection.channels() || montage.degree != projection.degree {
    return Err(refused(format!(
      "{} channels to degree {}, for an encoder of {} channels to degree {}",
      montage.len(),
      montage.degree,
      projection.channels(),
      projection.degree
    )));
  }

  let path = "Encoder.projection.basis";
  let held: Vec<f32> = projection
    .basis
    .clone()
    .try_into_vec_as::<f32>()
    .map_err(|error| OnnxError::Tensor {
      path: path.to_owned(),
      reason: error.to_string(),
    })?;

  // The encoder holds the basis rounded once to f32 from the montage's f64 harmonics; the same rounding of the
  // given montage must give it bit for bit.
  #[expect(
    clippy::cast_possible_truncation,
    reason = "the encoder's basis is the f64 basis rounded once to f32"
  )]
  let given = montage.y.iter().map(|value| *value as f32);

  if held.len() != montage.y.len() || !held.iter().zip(given).all(|(a, b)| a.to_bits() == b.to_bits()) {
    return Err(refused(
      "its harmonic basis is not the one the encoder holds".to_owned(),
    ));
  }

  let shape = [montage.len() as u64, montage.width() as u64];
  let bytes: Vec<u8> = held.iter().flat_map(|value| value.to_le_bytes()).collect();
  let digest = the_formats::digest::tensors([TensorView {
    name: path,
    dtype: Dtype::F32,
    shape: &shape,
    bytes: &bytes,
  }]);

  Ok(json!({
    "channels": montage.channels,
    "xyz": montage.xyz,
    "degree": montage.degree,
    "basis": { "name": path, "dtype": "f32", "dims": shape, "digest": digest.to_hex() },
  }))
}

/// The card's `graph` entry: the inputs, the output, how a caller lays out a tile, and the training montage.
fn contract(encoder: &Encoder, fit: &FitTables, montage: &Json) -> Json {
  let stem = &encoder.stem;
  let [windows, samples, batch, words] = AXES;
  let width = encoder.head.fc2.weight.dims()[1];
  let scale = match fit.scale {
    FitScale::Diagonal(_) => "diagonal",
    FitScale::Full(_) => "full",
  };

  json!({
    "opset": OPSET,
    "ir_version": IR_VERSION,
    "inputs": [
      { "name": INPUTS[0], "dtype": "f32", "dims": [windows, samples, fit.channels] },
      { "name": INPUTS[1], "dtype": "i64", "dims": [windows] },
      { "name": INPUTS[2], "dtype": "i64", "dims": [windows] },
      { "name": INPUTS[3], "dtype": "i64", "dims": [batch, words] },
      { "name": INPUTS[4], "dtype": "bool", "dims": [batch, words] },
    ],
    "output": { "name": OUTPUT, "dtype": "f32", "dims": [batch, width] },
    "call": "one tile per call; the caller pads",
    "layout": {
      "channels": "the C axis of windows holds montage.channels, in that order",
      "valid_rows": "window_lengths[i] rows from the stem's lead; every other row is zero",
      "samples": "s * tokens + k - s",
      "empty_slot": "place = windows (the zero row), word_mask = false",
    },
    "montage": montage,
    "stem": { "kernel": stem.kernel, "stride": stem.stride, "lead": stem.lead() },
    "rate_hz": encoder.rate_hz,
    "fit": {
      "scale": scale,
      "groups": fit.groups(),
      "recordings": fit.recordings(),
      "classes": fit.classes(),
    },
    "dropout": "absent",
  })
}
