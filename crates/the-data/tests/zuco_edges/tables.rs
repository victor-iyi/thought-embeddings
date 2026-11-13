//! L2 artifacts that no longer hold together: a file is missing or malformed, or one table was rewritten after the
//! parse. The reader must name the fault, never panic or misread.

use std::fs;
use std::path::Path;

use the_adapter::IngestError;
use the_data::zuco::layout::{self, EtKind, SegmentKind, Source, kind, node, segment, sentence};
use the_data::zuco::{L2File, digest};
use the_store::{Cancel, Npy, NpyDtype, NpyWriter};

use crate::synthetic::{corpus_value, double, on_pool, structure, text};
use crate::{layout_reason, parsed, rewrite};

#[test]
fn opening_an_artifact_names_what_is_missing_or_malformed() {
  let work = tempfile::tempdir().unwrap();

  assert!(matches!(
    L2File::open(work.path().join("absent")),
    Err(IngestError::Io { .. })
  ));

  assert!(matches!(
    L2File::report(work.path().join("absent")),
    Err(IngestError::Io { .. })
  ));

  let l2 = parsed(work.path(), &corpus_value());
  fs::write(l2.join(layout::REPORT), b"{").unwrap();

  assert!(matches!(L2File::report(&l2), Err(IngestError::Json { .. })));

  fs::write(l2.join(layout::SCHEMA), b"{\"paths\": 3}").unwrap();
  assert!(matches!(L2File::open(&l2), Err(IngestError::Json { .. })));

  let again = work.path().join("again");
  fs::create_dir_all(&again).unwrap();

  let l2 = parsed(&again, &corpus_value());
  fs::remove_file(l2.join(layout::ET)).unwrap();

  assert!(
    matches!(L2File::open(&l2), Err(IngestError::Store(_))),
    "a missing table"
  );
}

#[test]
fn a_reference_to_samples_that_are_not_there_is_a_layout_error_not_a_panic() {
  let work = tempfile::tempdir().unwrap();
  let dir = parsed(work.path(), &corpus_value());

  // Every slot of the corpus has eye tracking; mark one as a placeholder.
  rewrite::<i64, { segment::WIDTH }>(&dir, layout::SEGMENTS, |rows| {
    rows[0][segment::ET_KIND] = EtKind::Other as i64;
  });

  let l2 = L2File::open(&dir).unwrap();
  let segments = l2.segments();

  let find =
    |pred: &dyn Fn(&[i64; segment::WIDTH]) -> bool| u32::try_from(segments.iter().position(pred).unwrap()).unwrap();

  let other_eeg = find(&|r| r[segment::KIND] == SegmentKind::Other as i64);
  let absent_et = find(&|r| r[segment::ET_KIND] != EtKind::Samples as i64);

  let with = |source: Source, reference: u32| {
    let mut row = [layout::NO_REF; node::WIDTH];
    row[node::REF] = reference;

    let mut kinds = [0; kind::WIDTH];
    kinds[kind::SOURCE] = source as u8;

    l2.value_bytes(&row, kinds).map(<[u8]>::len)
  };

  assert_eq!(with(Source::None, layout::NO_REF).unwrap(), 0);
  assert!(layout_reason(with(Source::Segment, other_eeg)).contains("holds no samples"));
  assert!(layout_reason(with(Source::Et, absent_et)).contains("holds no eye tracking"));
  assert!(layout_reason(with(Source::Segment, 10_000)).contains("segment 10000 out of range"));
  assert!(layout_reason(with(Source::Sentence, 5)).contains("sentence 5 out of range"));
  assert!(layout_reason(with(Source::Block, u32::MAX)).contains("out of range"));

  let mut kinds = [0; kind::WIDTH];
  kinds[kind::SOURCE] = 9;

  assert!(layout_reason(l2.value_bytes(&[0; node::WIDTH], kinds)).contains("unknown source code"));

  let rows = l2.sentences()[0][sentence::ROWS];

  assert_eq!(
    l2.eeg_bytes(0, rows).unwrap().len(),
    usize::try_from(rows).unwrap() * 105 * 4
  );

  assert!(layout_reason(l2.eeg_bytes(0, 10_000)).contains("out of range"));

  assert!(
    layout_reason(l2.et_bytes(u64::MAX, 1)).contains("out of range"),
    "overflow is caught"
  );

  assert!(layout_reason(l2.eeg_own_bytes(1, u64::MAX)).contains("out of range"));
  assert!(layout_reason(l2.eeg_prefix_bytes(10_000, 1)).contains("out of range"));
}

#[test]
fn a_sample_bearing_segment_whose_start_is_none_is_a_layout_error_not_row_zero() {
  let work = tempfile::tempdir().unwrap();
  let dir = parsed(work.path(), &corpus_value());
  let original = L2File::open(&dir).unwrap().segments().to_vec();
  let position = |kind: SegmentKind| original.iter().position(|r| r[segment::KIND] == kind as i64).unwrap();

  let et = original
    .iter()
    .position(|r| r[segment::ET_KIND] == EtKind::Samples as i64)
    .unwrap();

  // One sample-bearing segment of each kind, and the column naming where its samples start.
  let cases = [
    (Source::Segment, position(SegmentKind::Slice), segment::START),
    (Source::Segment, position(SegmentKind::Own), segment::OWN_START),
    (
      Source::Segment,
      position(SegmentKind::PrefixSlice),
      segment::PREFIX_START,
    ),
    (Source::Et, et, segment::ET_START),
  ];

  for (source, row, column) in cases {
    rewrite::<i64, { segment::WIDTH }>(&dir, layout::SEGMENTS, |rows| {
      rows.clone_from(&original);
      rows[row][column] = layout::NONE;
    });

    let l2 = L2File::open(&dir).unwrap();
    let mut node_row = [layout::NO_REF; node::WIDTH];
    node_row[node::REF] = u32::try_from(row).unwrap();

    let mut kinds = [0; kind::WIDTH];
    kinds[kind::SOURCE] = source as u8;

    let reason = layout_reason(l2.value_bytes(&node_row, kinds));

    assert!(
      reason.contains(&format!("segment {row} has -1 in column {column}")),
      "{reason}"
    );

    assert!(digest(&l2, &Cancel::new()).is_err(), "the digest refuses it too");
  }
}

#[test]
fn a_block_naming_an_unknown_frame_is_refused() {
  let work = tempfile::tempdir().unwrap();
  let l2 = parsed(work.path(), &corpus_value());
  rewrite::<u64, { layout::block::WIDTH }>(&l2, layout::FIELDS_BLOCKS, |rows| rows[0][layout::block::FRAME] = 7);

  let reason = layout_reason(L2File::open(&l2).unwrap().block(0));

  assert!(reason.contains("block 0 names frame 7"), "{reason}");
}

#[test]
fn a_scalar_whose_bytes_do_not_fit_its_class_is_refused() {
  let work = tempfile::tempdir().unwrap();
  let value = structure(&["x"], vec![vec![double([1, 1], vec![2.5])]]);
  let l2 = parsed(work.path(), &value);

  // Relabel the double as an int32: its block still holds 8 bytes.
  rewrite::<u8, { kind::WIDTH }>(&l2, layout::FIELDS_KINDS, |rows| {
    let last = rows.len() - 1;
    rows[last][kind::CLASS] = the_adapter::mat::NumericClass::Int32.code();
  });

  let file = L2File::open(&l2).unwrap();
  let (nodes, kinds) = (file.nodes(), file.kinds());

  let reason = layout_reason(file.scalar(nodes.last().unwrap(), *kinds.last().unwrap()));

  assert!(reason.contains("holds 8 bytes"), "{reason}");
}

#[test]
fn the_digest_refuses_tables_that_disagree() {
  let work = tempfile::tempdir().unwrap();
  let value = structure(&["x", "y"], vec![vec![double([1, 1], vec![2.5]), text("hi")]]);
  let l2 = parsed(work.path(), &value);
  let original = fs::read(l2.join(layout::FIELDS_DIMS)).unwrap();

  // Widen the double's dims to 1 x 2: its block holds one element.
  let double_dims = {
    let file = L2File::open(&l2).unwrap();
    let path = file.patterns().iter().position(|p| p == "sentenceData.x").unwrap();

    let row = file.nodes().iter().find(|r| r[node::PATH] as usize == path).unwrap();

    row[node::DIMS_START] as usize + 1
  };

  let mut dims: Vec<u32> = Npy::open(l2.join(layout::FIELDS_DIMS))
    .unwrap()
    .as_slice::<u32>()
    .unwrap()
    .to_vec();

  dims[double_dims] = 2;
  fs::remove_file(l2.join(layout::FIELDS_DIMS)).unwrap();
  NpyWriter::write_array(&l2, layout::FIELDS_DIMS, &[dims.len() as u64], &dims).unwrap();

  let reason = layout_reason(digest(&L2File::open(&l2).unwrap(), &Cancel::new()));
  assert!(reason.contains("holds 8 bytes but its dims need 16"), "{reason}");

  fs::write(l2.join(layout::FIELDS_DIMS), &original).unwrap();

  // The fields index and the kinds table are row for row: an artifact where they differ in length does not open.
  rewrite::<u8, { kind::WIDTH }>(&l2, layout::FIELDS_KINDS, |rows| {
    rows.pop();
  });

  let reason = layout_reason(L2File::open(&l2));
  assert!(reason.contains("index rows but"), "{reason}");
}

#[test]
fn the_first_inconsistent_value_in_file_order_is_the_one_reported_whatever_the_pool() {
  let work = tempfile::tempdir().unwrap();
  let fields = ["a", "b", "c"];
  let values = vec![double([1, 1], vec![1.0]), text("hi"), double([1, 1], vec![3.0])];
  let l2 = parsed(work.path(), &structure(&fields, vec![values]));

  // Widen the dims of `a` and of `c` to 1 x 2: each block still holds one element, so both patterns are wrong.
  let dims_of = |pattern: &str| {
    let file = L2File::open(&l2).unwrap();
    let path = file.patterns().iter().position(|p| p == pattern).unwrap();
    let row = file.nodes().iter().find(|r| r[node::PATH] as usize == path).unwrap();

    row[node::DIMS_START] as usize + 1
  };

  let (a, c) = (dims_of("sentenceData.a"), dims_of("sentenceData.c"));

  let mut dims: Vec<u32> = Npy::open(l2.join(layout::FIELDS_DIMS))
    .unwrap()
    .as_slice::<u32>()
    .unwrap()
    .to_vec();

  (dims[a], dims[c]) = (2, 2);
  fs::remove_file(l2.join(layout::FIELDS_DIMS)).unwrap();
  NpyWriter::write_array(&l2, layout::FIELDS_DIMS, &[dims.len() as u64], &dims).unwrap();

  let file = L2File::open(&l2).unwrap();
  let first = file.patterns().iter().position(|p| p == "sentenceData.a").unwrap();

  for threads in [1, 2, 8] {
    // Run several times: with more than one thread either pattern may be hashed first.
    for _ in 0..16 {
      let reason = layout_reason(on_pool(threads, || digest(&file, &Cancel::new())));

      assert!(
        reason.contains(&format!("value at path {first} of sentence 0")),
        "{threads} threads: {reason}"
      );
    }
  }
}

/// Rewrites the `(n, W)` table `relative` of the artifact in `dir` without its last column; returns the bytes it had.
fn narrowed<T: NpyDtype, const W: usize>(dir: &Path, relative: &str) -> Vec<u8>
where
  [T; W]: bytemuck::Pod,
{
  let original = fs::read(dir.join(relative)).unwrap();

  let rows: Vec<[T; W]> = {
    let npy = Npy::open(dir.join(relative)).unwrap();
    bytemuck::cast_slice(npy.as_slice::<T>().unwrap()).to_vec()
  };

  let kept: Vec<T> = rows.iter().flat_map(|row| row[..W - 1].to_vec()).collect();
  fs::remove_file(dir.join(relative)).unwrap();
  NpyWriter::<T>::write_array(dir, relative, &[rows.len() as u64, W as u64 - 1], &kept).unwrap();

  original
}

/// [`narrowed`] for one table's element type and width.
type Narrow = fn(&Path, &str) -> Vec<u8>;

#[test]
fn opening_refuses_a_table_of_another_shape_or_type_and_names_it() {
  let work = tempfile::tempdir().unwrap();
  let l2 = parsed(work.path(), &corpus_value());
  let restore = |relative: &str, bytes: &[u8]| fs::write(l2.join(relative), bytes).unwrap();

  // Each table one column narrower: the reader must not guess at the columns that are left.
  let narrow: [(&str, usize, Narrow); 5] = [
    (layout::FIELDS_INDEX, node::WIDTH, narrowed::<u32, { node::WIDTH }>),
    (layout::FIELDS_KINDS, kind::WIDTH, narrowed::<u8, { kind::WIDTH }>),
    (
      layout::FIELDS_BLOCKS,
      layout::block::WIDTH,
      narrowed::<u64, { layout::block::WIDTH }>,
    ),
    (layout::SENTENCES, sentence::WIDTH, narrowed::<u64, { sentence::WIDTH }>),
    (layout::SEGMENTS, segment::WIDTH, narrowed::<i64, { segment::WIDTH }>),
  ];

  for (relative, width, narrowed) in narrow {
    let original = narrowed(&l2, relative);
    let reason = layout_reason(L2File::open(&l2));

    assert!(
      reason.contains(relative) && reason.contains(&format!("expected (n, {width})")),
      "{reason}"
    );

    restore(relative, &original);
  }

  // A table of the right shape but another element type.
  let original = fs::read(l2.join(layout::SENTENCES)).unwrap();
  let rows = L2File::open(&l2).unwrap().sentences().len();
  fs::remove_file(l2.join(layout::SENTENCES)).unwrap();
  NpyWriter::<i64>::write_array(&l2, layout::SENTENCES, &[rows as u64, 3], &vec![0_i64; rows * 3]).unwrap();

  let reason = layout_reason(L2File::open(&l2));
  assert!(reason.contains(layout::SENTENCES), "{reason}");

  restore(layout::SENTENCES, &original);

  // A sample column of another width, and one of another precision than the sentence EEG's.
  let original = fs::read(l2.join(layout::ET)).unwrap();
  fs::remove_file(l2.join(layout::ET)).unwrap();
  NpyWriter::<f32>::write_array(&l2, layout::ET, &[2, 3], &[0.0; 6]).unwrap();

  let reason = layout_reason(L2File::open(&l2));

  assert!(
    reason.contains("samples/et.npy has shape [2, 3], expected (n, 4)"),
    "{reason}"
  );

  fs::remove_file(l2.join(layout::ET)).unwrap();
  NpyWriter::<f64>::write_array(&l2, layout::ET, &[1, 4], &[0.0; 4]).unwrap();

  let reason = layout_reason(L2File::open(&l2));

  assert!(
    reason.contains("samples/et.npy is not of samples/eeg.npy's precision"),
    "{reason}"
  );

  restore(layout::ET, &original);

  assert!(L2File::open(&l2).is_ok(), "restored, the artifact opens again");
}
