//! The inspector reads every container, and the digest is the same across containers.

mod common;

use std::collections::BTreeMap;

use proptest::prelude::*;
use the_formats::onnx::{self, Builder, Dim, OpType};
use the_formats::{
  Dtype, FormatKind, FormatsError, TensorView, bpk, digest, inspect, inspect_bytes, safetensors, torch,
};

use common::{TestResult, fixture, fixture_case, fixture_path, mutate, refused};

/// Every fixture, with the container it is.
const FIXTURES: [(&str, FormatKind); 7] = [
  ("burn_model.bpk", FormatKind::Bpk),
  ("burn_optim.bpk", FormatKind::Bpk),
  ("burn_model.safetensors", FormatKind::Safetensors),
  ("rust_state.pt", FormatKind::Torch),
  ("torch_state.pt", FormatKind::Torch),
  ("block_hand.onnx", FormatKind::Onnx),
  ("burn_mlp.onnx", FormatKind::Onnx),
];

#[test]
fn every_fixture_is_told_by_its_first_bytes() -> TestResult {
  for (name, kind) in FIXTURES {
    let contents = inspect(&fixture_path(name))?;

    assert_eq!(contents.format, kind, "{name}");
    assert_eq!(
      inspect_bytes(&fixture(name)?)?,
      contents,
      "{name}: a file and its bytes read the same"
    );
  }

  Ok(())
}

#[test]
fn a_burnpack_burn_wrote_reads_with_its_parameter_ids_metadata_and_aligned_tensors() -> TestResult {
  let file = fixture("burn_model.bpk")?;

  let header = bpk::header(&file)?;

  assert_eq!(header.version, 1);
  assert_eq!(header.metadata.get("producer").map(String::as_str), Some("burn"));
  assert_eq!(header.metadata.get("step").map(String::as_str), Some("42"));
  assert_eq!(header.tensors.len(), 6);
  assert!(
    header
      .tensors
      .iter()
      .all(|tensor| tensor.param_id.is_some() && tensor.offset % 256 == 0)
  );
  assert!(header.data_start + header.data_len <= file.len() as u64);

  Ok(())
}

#[test]
fn an_optimiser_burnpack_reads_its_scalars() -> TestResult {
  let contents = inspect(&fixture_path("burn_optim.bpk"))?;

  assert_eq!(
    contents
      .metadata
      .get("scalar.8688005394663190387.momentum.time")
      .map(String::as_str),
    Some("int 3")
  );
  assert_eq!(contents.tensors.len(), 12, "two moments for each of six parameters");

  Ok(())
}

#[test]
fn the_digest_is_the_same_across_containers() -> TestResult {
  let bpk_file = fixture("burn_model.bpk")?;
  let st_file = fixture("burn_model.safetensors")?;
  let bpk_header = bpk::header(&bpk_file)?;
  let st_header = safetensors::header(&st_file)?;
  let from_bpk = bpk_header.views(&bpk_file)?;

  // Burn wrote both files from one model.
  let key = digest::tensors(from_bpk.iter().copied());
  assert_eq!(
    digest::tensors(st_header.views(&st_file)?),
    key,
    "Burn's burnpack and safetensors"
  );

  let mut ours = Vec::new();
  safetensors::write(&mut ours, &from_bpk, &BTreeMap::new())?;
  let ours_header = safetensors::header(&ours)?;
  assert_eq!(
    digest::tensors(ours_header.views(&ours)?),
    key,
    "this crate's safetensors"
  );

  let mut graph = Builder::new(20, 9);
  for view in &from_bpk {
    let value = graph.initializer(view);
    graph.output(&value, &format!("{}.out", view.name));
  }

  let mut model = Vec::new();
  graph.finish(&mut model)?;
  let initializers = onnx::initializers(&model)?;
  assert_eq!(
    digest::tensors(initializers.iter().map(onnx::Initializer::view)),
    key,
    "this crate's ONNX"
  );

  Ok(())
}

#[test]
fn the_digest_names_every_field_of_every_tensor() {
  let (zeros, ones) = ([0_u8; 8], [1_u8; 8]);
  let base = TensorView {
    name: "w",
    dtype: Dtype::F32,
    shape: &[2],
    bytes: &zeros,
  };
  let variants = [
    TensorView { name: "v", ..base },
    TensorView {
      dtype: Dtype::I32,
      ..base
    },
    TensorView { shape: &[1, 2], ..base },
    TensorView { bytes: &ones, ..base },
  ];

  for variant in variants {
    assert_ne!(digest::tensors([variant]), digest::tensors([base]), "{variant:?}");
  }
}

#[test]
fn a_file_of_no_known_container_is_named_in_the_error() -> TestResult {
  let root = tempfile::tempdir()?;
  let path = root.path().join("notes.txt");
  std::fs::write(&path, "plain text, no weights")?;

  let error = refused(inspect(&path))?;

  assert!(
    matches!(&error, FormatsError::UnknownFormat { path: named } if *named == path),
    "{error}"
  );
  assert!(matches!(
    inspect(&root.path().join("absent.pt")),
    Err(FormatsError::Read { .. })
  ));

  Ok(())
}

#[test]
fn a_burnpack_metadata_length_above_the_limit_is_refused_before_it_is_read() -> TestResult {
  let mut file = bpk::MAGIC.to_le_bytes().to_vec();
  file.extend_from_slice(&1_u16.to_le_bytes());
  file.extend_from_slice(&u32::MAX.to_le_bytes());

  let error = refused(inspect_bytes(&file))?;

  assert!(
    matches!(
      error,
      FormatsError::TooLarge {
        what: "the metadata",
        ..
      }
    ),
    "{error}"
  );

  Ok(())
}

#[test]
fn a_zip_whose_directory_claims_more_than_the_file_holds_is_malformed() -> TestResult {
  let mut archive = Vec::new();
  torch::write_state_dict(&mut archive, &[], None)?;
  let end = archive.len() - 22;
  archive[end + 12..end + 16].copy_from_slice(&u32::MAX.to_le_bytes());

  let error = refused(inspect_bytes(&archive))?;

  assert!(matches!(error, FormatsError::Malformed { .. }), "{error}");

  Ok(())
}

#[test]
fn an_onnx_graph_built_here_lists_its_inputs_and_inferred_outputs() -> TestResult {
  let mut graph = Builder::new(20, 9);
  let x = graph.input("x", Dtype::F32, &[Dim::param("batch"), Dim::Fixed(3)]);
  let y = graph.node(OpType::Sqrt, &[&x], 1, &[]);
  graph.output(&y[0], "y");
  let mut model = Vec::new();
  graph.finish(&mut model)?;

  let contents = inspect_bytes(&model)?;
  let info = contents.graph.ok_or("no graph")?;

  assert_eq!(info.inputs[0].dims, info.outputs[0].dims);
  assert_eq!(info.producer, "thought-embeddings");

  Ok(())
}

proptest! {
  #![proptest_config(ProptestConfig { cases: 64, ..ProptestConfig::default() })]

  #[test]
  fn a_damaged_file_of_any_container_is_an_error_never_a_panic(which in 0..FIXTURES.len(), edit in common::edits()) {
    let (name, _) = FIXTURES[which];
    let root = tempfile::tempdir().map_err(|error| TestCaseError::fail(error.to_string()))?;
    let path = root.path().join(name);
    std::fs::write(&path, mutate(&fixture_case(name)?, &edit)).map_err(|error| TestCaseError::fail(error.to_string()))?;

    let _ = inspect(&path);
  }
}
