//! Value blocks and their two zstd frames: which values go where, what each reader inflates, a damaged frame or blocks
//! table, scalars of every class, and complex and logical values.

use std::fs;
use std::path::Path;

use the_adapter::mat::{Struct, Value};
use the_data::zuco::layout;
use the_data::zuco::{L2File, digest};
use the_ingest::IngestError;
use the_store::Cancel;

use crate::oracle::Oracle;
use crate::rebuild::rebuild;
use crate::synthetic::{corpus_value, double, structure, text, write_corpus_file};
use crate::{parse_to, read_back};

/// [`corpus_value`] with three more sentence fields: a `105 x 1` double (bulk, identical in every sentence, so it
/// dedups), a 4-character label and a `1 x 4` uint16 holding the label's code units (same bytes, other frame).
fn corpus_with_bulk_values() -> Value {
  let Value::Struct(sentences) = corpus_value() else {
    unreachable!("the corpus is a struct array")
  };

  let fields = sentences.fields.len();
  let mut values = Vec::new();

  for element in sentences.values.chunks(fields) {
    values.extend(element.iter().cloned());
    values.push(double([105, 1], (0..105).map(f64::from).collect()));
    values.push(text("abcd"));

    values.push(Value::Numeric(the_adapter::mat::Numeric::new(
      [1, 4],
      the_adapter::mat::Data::U16("abcd".encode_utf16().collect()),
    )));
  }

  let mut names = sentences.fields.clone();
  names.extend(["mean_t1", "label", "codes"].map(str::to_owned));

  Value::Struct(Struct {
    dims: sentences.dims,
    fields: names,
    values,
  })
}

/// Every row of `fields/blocks.npy`: offset, bytes, frame.
fn block_rows(dir: &Path) -> Vec<[u64; layout::block::WIDTH]> {
  let npy = the_store::Npy::open(dir.join(layout::FIELDS_BLOCKS)).unwrap();
  assert_eq!(npy.shape(), [npy.shape()[0], layout::block::WIDTH as u64]);

  npy.as_slice::<u64>().unwrap().as_chunks().0.to_vec()
}

#[test]
fn char_and_one_element_values_sit_in_the_small_frame_and_every_other_block_in_the_bulk_frame() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_with_bulk_values());
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let l2 = L2File::open(&out).unwrap();
  let blocks = block_rows(&out);

  let mut used = [0; 2];

  for (row, kinds) in l2.nodes().iter().zip(l2.kinds()) {
    if layout::Source::from_code(kinds[layout::kind::SOURCE]) != Some(layout::Source::Block) {
      continue;
    }

    let numel = l2.dims_of(row).unwrap().iter().map(|&d| d as usize).product();
    let char = kinds[layout::kind::CLASS] == the_adapter::mat::ArrayClass::Char.code();
    let frame = layout::Frame::of(char, numel);
    let id = row[layout::node::REF] as usize;

    assert_eq!(blocks[id][layout::block::FRAME], frame as u64, "row {row:?}");

    used[frame as usize] += 1;
  }

  assert!(used.iter().all(|&n| n > 0), "both frames hold values: {used:?}");

  // Each frame is its blocks back to back, in id order, with no bytes repeated inside it.
  for frame in layout::Frame::ALL {
    let mut end = 0;
    let mut seen = std::collections::HashSet::new();

    for (id, block) in blocks
      .iter()
      .enumerate()
      .filter(|(_, b)| b[layout::block::FRAME] == frame as u64)
    {
      assert_eq!(block[layout::block::OFFSET], end, "block {id} of {frame:?}");

      end += block[layout::block::BYTES];

      assert!(
        seen.insert(l2.block(u32::try_from(id).unwrap()).unwrap().to_vec()),
        "block {id} repeats bytes"
      );
    }
  }

  // The same eight bytes as a char label and as a uint16 vector are two blocks, one per frame.
  let paths = l2.patterns();

  let reference = |pattern: &str| {
    let path = paths.iter().position(|p| p == pattern).unwrap();

    let row = l2
      .nodes()
      .iter()
      .find(|r| r[layout::node::PATH] as usize == path)
      .unwrap();

    row[layout::node::REF]
  };

  let (label, codes) = (reference("sentenceData.label"), reference("sentenceData.codes"));
  assert_ne!(label, codes);
  assert_eq!(l2.block(label).unwrap(), l2.block(codes).unwrap());

  let report = L2File::report(&out).unwrap();

  assert_eq!(
    report.blocks.unique_bytes,
    blocks.iter().map(|b| b[layout::block::BYTES]).sum::<u64>()
  );

  assert!(report.blocks.small_unique_bytes > 0 && report.blocks.small_unique_bytes < report.blocks.unique_bytes);
}

#[test]
fn the_lowering_inflates_the_small_frame_alone_and_the_digest_both() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_with_bulk_values());
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let unit = crate::synthetic::unit("resultsZAA_NR.mat");

  let l2 = L2File::open(&out).unwrap();
  assert!(!l2.is_inflated(layout::Frame::Small) && !l2.is_inflated(layout::Frame::Bulk));

  let (meta, _) = the_data::zuco::lower_file(
    &the_data::zuco1::ZUCO1,
    &l2,
    &unit,
    &work.path().join("ir"),
    &Cancel::new(),
  )
  .unwrap();

  assert!(meta.counts.events.values().sum::<u64>() > 0);

  assert!(
    l2.is_inflated(layout::Frame::Small),
    "texts and measures come from the small frame"
  );

  assert!(!l2.is_inflated(layout::Frame::Bulk), "the lowering reads no bulk value");

  digest(&l2, &Cancel::new()).unwrap();
  assert!(l2.is_inflated(layout::Frame::Bulk), "the digest reads every value");
}

#[test]
fn a_frame_longer_than_its_blocks_fails_its_own_blocks_only() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_with_bulk_values());
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let blocks = block_rows(&out);

  let first = |frame: layout::Frame| {
    let id = blocks
      .iter()
      .position(|b| b[layout::block::FRAME] == frame as u64)
      .unwrap();

    u32::try_from(id).unwrap()
  };

  let small = l2_small_bytes(&out, &blocks);
  fs::remove_file(out.join(layout::FIELDS_SMALL)).unwrap();

  let mut writer = the_store::BlobWriter::create(&out, layout::FIELDS_SMALL).unwrap();
  std::io::Write::write_all(&mut writer, &small).unwrap();
  std::io::Write::write_all(&mut writer, b"extra").unwrap();
  writer.finish().unwrap();

  let l2 = L2File::open(&out).unwrap();
  let error = l2.block(first(layout::Frame::Small)).unwrap_err();

  assert!(
    matches!(&error, IngestError::Layout { reason, .. } if reason.contains("holds more than")),
    "{error}"
  );

  assert!(l2.block(first(layout::Frame::Bulk)).is_ok(), "the bulk frame is intact");
}

/// The small frame's decompressed bytes, read through a fresh [`L2File`].
fn l2_small_bytes(dir: &Path, blocks: &[[u64; layout::block::WIDTH]]) -> Vec<u8> {
  let l2 = L2File::open(dir).unwrap();
  let mut bytes = Vec::new();

  for (id, _) in blocks
    .iter()
    .enumerate()
    .filter(|(_, b)| b[layout::block::FRAME] == layout::Frame::Small as u64)
  {
    bytes.extend_from_slice(l2.block(u32::try_from(id).unwrap()).unwrap());
  }

  bytes
}

#[test]
fn values_split_across_both_frames_rebuild_and_digest_exactly() {
  let work = tempfile::tempdir().unwrap();
  let value = corpus_with_bulk_values();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &value);
  let out = work.path().join("l2");
  parse_to(&out, &source);

  assert_eq!(rebuild(&out), read_back(&source));

  assert_eq!(
    digest(&L2File::open(&out).unwrap(), &Cancel::new()).unwrap(),
    Oracle::digest(&value)
  );
}

#[test]
fn a_one_element_value_of_every_numeric_class_reads_back_as_its_scalar_and_nothing_else_does() {
  use the_adapter::mat::{Data, DataType, Logical, Numeric};

  let numeric = |data: Data| Value::Numeric(Numeric::new([1, 1], data));

  let cases: Vec<(&str, Value, Option<f64>)> = vec![
    ("f64", numeric(Data::F64(vec![-2.5])), Some(-2.5)),
    ("f32", numeric(Data::F32(vec![0.25])), Some(0.25)),
    ("i8", numeric(Data::I8(vec![-128])), Some(-128.0)),
    ("u8", numeric(Data::U8(vec![255])), Some(255.0)),
    ("i16", numeric(Data::I16(vec![-300])), Some(-300.0)),
    ("u16", numeric(Data::U16(vec![65_535])), Some(65_535.0)),
    ("i32", numeric(Data::I32(vec![-70_000])), Some(-70_000.0)),
    ("u32", numeric(Data::U32(vec![4_000_000_000])), Some(4e9)),
    ("i64", numeric(Data::I64(vec![-(1 << 40)])), Some(-(2f64.powi(40)))),
    ("u64", numeric(Data::U64(vec![1 << 50])), Some(2f64.powi(50))),
    (
      "flag",
      Value::Logical(Logical {
        dims: [1, 1].into(),
        storage: DataType::UInt8,
        data: vec![true],
      }),
      Some(1.0),
    ),
    ("pair", double([1, 2], vec![1.0, 2.0]), None),
    ("none", double([1, 0], vec![]), None),
    ("word", text("x"), None),
    (
      "complex",
      Value::Numeric(Numeric {
        imag: Some((DataType::Double, Data::F64(vec![1.0]))),
        ..Numeric::new([1, 1], Data::F64(vec![3.0]))
      }),
      None,
    ),
  ];

  let names: Vec<&str> = cases.iter().map(|(name, ..)| *name).collect();
  let value = structure(&names, vec![cases.iter().map(|(_, v, _)| v.clone()).collect()]);
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &value);
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let l2 = L2File::open(&out).unwrap();

  let nodes = l2.nodes();
  let kinds = l2.kinds();

  for (name, _, expected) in &cases {
    let path = l2
      .patterns()
      .iter()
      .position(|p| *p == format!("sentenceData.{name}"))
      .unwrap();

    let row = nodes
      .iter()
      .position(|r| r[layout::node::PATH] as usize == path)
      .unwrap();

    let scalar = l2.scalar(&nodes[row], kinds[row]).unwrap();
    assert_eq!(scalar.map(f64::to_bits), expected.map(f64::to_bits), "{name}");

    let is_text = *name == "word";
    assert_eq!(l2.text(&nodes[row], kinds[row]).unwrap().is_some(), is_text, "{name}");
  }

  assert!(
    !l2.is_inflated(layout::Frame::Bulk),
    "scalars and text never touch the bulk frame"
  );
}

#[test]
fn a_blocks_table_of_another_width_is_refused_not_misread() {
  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &corpus_value());
  let out = work.path().join("l2");
  parse_to(&out, &source);

  let old: Vec<u64> = block_rows(&out).iter().flat_map(|b| [b[0], b[1]]).collect();
  fs::remove_file(out.join(layout::FIELDS_BLOCKS)).unwrap();
  the_store::NpyWriter::write_array(&out, layout::FIELDS_BLOCKS, &[old.len() as u64 / 2, 2], &old).unwrap();

  // The table is checked once, when the artifact is opened: no block read can meet a table of another width.
  let error = L2File::open(&out).unwrap_err();

  assert!(
    matches!(&error, IngestError::Layout { reason, .. } if reason.contains("expected (n, 3)")),
    "{error}"
  );
}

#[test]
fn complex_and_logical_values_rebuild_and_digest_as_the_specification_says() {
  use the_adapter::mat::{Data, DataType, Numeric};

  let complex = |dims: [u32; 2], re: Vec<f64>, im: Vec<f64>| {
    Value::Numeric(Numeric {
      imag: Some((DataType::Double, Data::F64(im))),
      ..Numeric::new(dims, Data::F64(re))
    })
  };

  // A scalar (small frame), a vector (bulk frame) and a vector whose imaginary part equals its real part (one block),
  // then a logical vector, which digests one byte per element.
  let value = structure(
    &["z", "zs", "same", "flags"],
    vec![vec![
      complex([1, 1], vec![1.0], vec![-1.0]),
      complex([1, 3], vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]),
      complex([1, 2], vec![7.0, 8.0], vec![7.0, 8.0]),
      Value::Logical(the_adapter::mat::Logical {
        dims: [1, 3].into(),
        storage: DataType::UInt8,
        data: vec![true, false, true],
      }),
    ]],
  );

  let work = tempfile::tempdir().unwrap();
  let source = write_corpus_file(work.path(), "resultsZAA_NR.mat", &value);
  let out = work.path().join("l2");
  let report = parse_to(&out, &source);

  assert_eq!(
    report.blocks.values, 7,
    "a real and an imaginary block per complex value, one for the logical"
  );

  assert_eq!(report.blocks.unique, 6, "identical parts of one frame share a block");
  assert_eq!(rebuild(&out), read_back(&source));

  assert_eq!(
    digest(&L2File::open(&out).unwrap(), &Cancel::new()).unwrap(),
    Oracle::digest(&value)
  );
}
