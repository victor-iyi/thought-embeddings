//! NPY and blob files: what is written is what numpy reads, and the entry returned is the hash of the bytes on disk.

use std::fs;
use std::io::{Read, Write};
use std::path::Path;

use the_store::{Blob, BlobWriter, Bool, Dtype, FileEntry, Key, Npy, NpyDtype, NpyWriter, StoreError};

type TestResult = Result<(), Box<dyn std::error::Error>>;

fn assert_entry_matches_disk(dir: &Path, entry: &FileEntry) -> TestResult {
  let bytes = fs::read(dir.join(&entry.path))?;
  assert_eq!(entry.bytes, bytes.len() as u64, "{}", entry.path);
  assert_eq!(entry.blake3, Key::from(blake3::hash(&bytes)), "{}", entry.path);

  Ok(())
}

#[test]
fn a_streamed_array_maps_back_and_hashes_as_written() -> TestResult {
  let dir = tempfile::tempdir()?;
  let data: Vec<f32> = (0_u16..105 * 337).map(|i| f32::from(i) * 0.5).collect();
  let mut writer = NpyWriter::<f32>::create(dir.path(), "samples/eeg.npy", &[105])?;

  // Uneven pieces, some splitting rows: only the total must be whole rows.
  for piece in data.chunks(1000) {
    writer.write(piece)?;
  }

  let entry = writer.finish()?;
  assert_eq!(entry.path, "samples/eeg.npy");

  assert_entry_matches_disk(dir.path(), &entry)?;

  let array = Npy::open(dir.path().join("samples/eeg.npy"))?;
  assert_eq!(array.dtype(), Dtype::F32);
  assert_eq!(array.shape(), [337, 105]);
  assert_eq!(array.len(), data.len());
  assert_eq!(array.as_slice::<f32>()?, data.as_slice());
  assert!(matches!(array.as_slice::<u32>(), Err(StoreError::Npy { .. })));

  let raw = fs::read(dir.path().join("samples/eeg.npy"))?;
  assert_eq!(raw.len() - array.data().len(), 4096, "data starts on a page boundary");

  Ok(())
}

fn round_trip<T: NpyDtype + PartialEq + std::fmt::Debug>(dir: &Path, name: &str, data: &[T]) -> TestResult {
  let entry = NpyWriter::write_array(dir, name, &[data.len() as u64], data)?;
  assert_entry_matches_disk(dir, &entry)?;

  let array = Npy::open(dir.join(name))?;
  assert_eq!(array.dtype(), T::DTYPE);
  assert_eq!(array.as_slice::<T>()?, data);

  Ok(())
}

#[test]
fn every_supported_dtype_round_trips() -> TestResult {
  let dir = tempfile::tempdir()?;
  round_trip(dir.path(), "f32.npy", &[1.5_f32, f32::NEG_INFINITY, -0.0])?;
  round_trip(dir.path(), "f64.npy", &[1.5_f64, f64::MAX, f64::MIN_POSITIVE])?;
  round_trip(dir.path(), "u8.npy", &[0_u8, 255])?;
  round_trip(dir.path(), "u16.npy", &[0_u16, u16::MAX])?;
  round_trip(dir.path(), "u32.npy", &[0_u32, u32::MAX])?;
  round_trip(dir.path(), "u64.npy", &[0_u64, u64::MAX])?;
  round_trip(dir.path(), "i8.npy", &[i8::MIN, i8::MAX])?;
  round_trip(dir.path(), "i16.npy", &[i16::MIN, i16::MAX])?;
  round_trip(dir.path(), "i32.npy", &[i32::MIN, i32::MAX])?;
  round_trip(dir.path(), "i64.npy", &[i64::MIN, i64::MAX])?;
  round_trip(dir.path(), "bool.npy", &[Bool::from(true), Bool::from(false)])?;

  let nan = f32::from_bits(0xffc0_0001);
  NpyWriter::write_array(dir.path(), "nan.npy", &[1], &[nan])?;

  let bits = Npy::open(dir.path().join("nan.npy"))?.as_slice::<f32>()?[0].to_bits();
  assert_eq!(bits, nan.to_bits(), "NaN payloads are kept bit-exact");

  round_trip::<f32>(dir.path(), "empty.npy", &[])?;

  let empty = Npy::open(dir.path().join("empty.npy"))?;
  assert!(empty.is_empty());
  assert_eq!(empty.shape(), [0]);

  Ok(())
}

#[test]
fn a_shape_that_does_not_fit_the_data_is_refused() -> TestResult {
  let dir = tempfile::tempdir()?;
  let wrong = NpyWriter::write_array(dir.path(), "a.npy", &[3, 2], &[1_i32; 5]);

  assert!(matches!(wrong, Err(StoreError::Npy { .. })));

  let mut partial = NpyWriter::<i32>::create(dir.path(), "b.npy", &[4])?;
  partial.write(&[1, 2, 3])?;

  assert_eq!(partial.rows(), None);
  assert!(matches!(partial.finish(), Err(StoreError::Npy { .. })));
  assert!(NpyWriter::<i32>::create(dir.path(), "c.npy", &[0]).is_err());

  assert!(matches!(
    NpyWriter::<i32>::create(dir.path(), "../escape.npy", &[]),
    Err(StoreError::InvalidPath(_))
  ));

  Ok(())
}

/// A v1.0 file laid out as numpy itself writes one: header padded so the data starts at a multiple of 64.
fn numpy_style(header: &str, data: &[u8]) -> Vec<u8> {
  let mut text = header.to_owned();

  while !(10 + text.len() + 1).is_multiple_of(64) {
    text.push(' ');
  }

  text.push('\n');

  let mut out = b"\x93NUMPY\x01\x00".to_vec();
  out.extend_from_slice(&u16::try_from(text.len()).unwrap_or(u16::MAX).to_le_bytes());
  out.extend_from_slice(text.as_bytes());
  out.extend_from_slice(data);

  out
}

#[test]
fn numpy_written_files_open_and_malformed_ones_are_refused() -> TestResult {
  let dir = tempfile::tempdir()?;
  let values: Vec<u8> = [1_i64, -2, 3, -4, 5, -6].iter().flat_map(|v| v.to_le_bytes()).collect();
  let good = dir.path().join("good.npy");

  fs::write(
    &good,
    numpy_style("{'descr': '<i8', 'fortran_order': False, 'shape': (2, 3), }", &values),
  )?;

  let array = Npy::open(&good)?;
  assert_eq!(array.shape(), [2, 3]);
  assert_eq!(array.as_slice::<i64>()?, [1, -2, 3, -4, 5, -6]);

  let refused = [
    (
      "truncated",
      numpy_style(
        "{'descr': '<i8', 'fortran_order': False, 'shape': (2, 3), }",
        &values[..40],
      ),
    ),
    (
      "fortran",
      numpy_style("{'descr': '<i8', 'fortran_order': True, 'shape': (2, 3), }", &values),
    ),
    (
      "big-endian",
      numpy_style("{'descr': '>i8', 'fortran_order': False, 'shape': (2, 3), }", &values),
    ),
    (
      "complex",
      numpy_style("{'descr': '<c16', 'fortran_order': False, 'shape': (3,), }", &values),
    ),
    (
      "object",
      numpy_style("{'descr': '|O', 'fortran_order': False, 'shape': (6,), }", &values),
    ),
    (
      "trailing byte",
      numpy_style(
        "{'descr': '<i8', 'fortran_order': False, 'shape': (2, 3), }",
        &[&values[..], &[0_u8]].concat(),
      ),
    ),
    ("not npy", b"PK\x03\x04 a zip file".to_vec()),
    ("empty", Vec::new()),
  ];

  for (name, bytes) in refused {
    let path = dir.path().join(format!("{name}.npy"));
    fs::write(&path, bytes)?;

    assert!(
      matches!(Npy::open(&path), Err(StoreError::Npy { .. })),
      "{name} was accepted"
    );
  }

  Ok(())
}

/// A file in NPY format `major.0` whose header text is `header` (unpadded) followed by `data`.
fn versioned(major: u8, header: &str, data: &[u8]) -> Vec<u8> {
  let mut out = b"\x93NUMPY".to_vec();
  out.extend_from_slice(&[major, 0]);

  if major == 1 {
    out.extend_from_slice(&u16::try_from(header.len()).unwrap_or(u16::MAX).to_le_bytes());
  } else {
    out.extend_from_slice(&u32::try_from(header.len()).unwrap_or(u32::MAX).to_le_bytes());
  }

  out.extend_from_slice(header.as_bytes());
  out.extend_from_slice(data);

  out
}

#[test]
fn version_two_and_three_headers_open_and_unknown_versions_do_not() -> TestResult {
  let dir = tempfile::tempdir()?;
  // 6 + 2 + 4 + 52 = 64: the data starts aligned, as numpy lays it out.
  let header = "{'descr': '<u4', 'fortran_order': False, 'shape': (2,)}";
  let header = format!("{header:<51}\n");
  let data: Vec<u8> = [7_u32, 9].iter().flat_map(|v| v.to_le_bytes()).collect();

  for major in [2, 3] {
    let path = dir.path().join(format!("v{major}.npy"));
    fs::write(&path, versioned(major, &header, &data))?;

    assert_eq!(Npy::open(&path)?.as_slice::<u32>()?, [7, 9], "version {major}");
  }

  for (name, bytes) in [
    ("v4", versioned(4, &header, &data)),
    ("v2 cut in its preamble", versioned(2, &header, &data)[..11].to_vec()),
    (
      "header longer than the file",
      versioned(2, &header, &data)[..40].to_vec(),
    ),
  ] {
    let path = dir.path().join(format!("{name}.npy"));
    fs::write(&path, bytes)?;

    assert!(
      matches!(Npy::open(&path), Err(StoreError::Npy { .. })),
      "{name} was accepted"
    );
  }

  Ok(())
}

#[test]
fn scalars_one_dimensional_fortran_arrays_and_absurd_shapes_are_judged_by_their_bytes() -> TestResult {
  let dir = tempfile::tempdir()?;

  let open = |name: &str, header: &str, data: &[u8]| -> Result<Result<Npy, StoreError>, std::io::Error> {
    let path = dir.path().join(name);
    fs::write(&path, numpy_style(header, data))?;

    Ok(Npy::open(&path))
  };

  let scalar = open(
    "scalar.npy",
    "{'descr': '<f8', 'fortran_order': False, 'shape': (), }",
    &2.5_f64.to_le_bytes(),
  )??;

  assert_eq!((scalar.shape(), scalar.len()), (&[][..], 1));
  assert_eq!(scalar.as_slice::<f64>()?, [2.5]);

  // Fortran order means nothing for one dimension, so numpy may write it and the bytes are still C order.
  let vector = open(
    "vector.npy",
    "{'descr': '|i1', 'fortran_order': True, 'shape': (3,), }",
    &[1, 2, 3],
  )??;

  assert_eq!(vector.as_slice::<i8>()?, [1, 2, 3]);

  let overflow = open(
    "overflow.npy",
    "{'descr': '<f8', 'fortran_order': False, 'shape': (4294967296, 4294967296), }",
    &[],
  )?;

  assert!(matches!(overflow, Err(StoreError::Npy { reason, .. }) if reason.contains("overflows")));

  Ok(())
}

#[test]
fn misaligned_data_is_readable_as_bytes_but_not_as_wider_elements() -> TestResult {
  let dir = tempfile::tempdir()?;
  // 10 + 54 = 64 would align; 10 + 58 = 68 leaves the data four bytes past an eight-byte boundary.
  let header = format!("{:<57}\n", "{'descr': '<i8', 'fortran_order': False, 'shape': (1,)}");
  let path = dir.path().join("odd.npy");
  fs::write(&path, versioned(1, &header, &5_i64.to_le_bytes()))?;

  let array = Npy::open(&path)?;
  assert_eq!(array.data(), 5_i64.to_le_bytes());
  assert!(matches!(array.as_slice::<i64>(), Err(StoreError::Npy { .. })));

  Ok(())
}

#[test]
fn a_writer_refuses_shapes_it_cannot_describe() -> TestResult {
  let dir = tempfile::tempdir()?;

  let refused = |result: Result<NpyWriter<u8>, StoreError>, why: &str| {
    assert!(
      matches!(&result, Err(StoreError::Npy { reason, .. }) if reason.contains(why)),
      "{why}: {result:?}"
    );
  };

  refused(NpyWriter::create(dir.path(), "zero.npy", &[3, 0]), "zero");

  refused(
    NpyWriter::create(dir.path(), "wide.npy", &[u64::MAX, u64::MAX]),
    "overflows",
  );

  refused(
    NpyWriter::create(dir.path(), "deep.npy", &[1; 1500]),
    "too many dimensions",
  );

  let scalar = NpyWriter::write_array(dir.path(), "scalar.npy", &[], &[1_u8]);
  assert!(matches!(scalar, Err(StoreError::Npy { reason, .. }) if reason.contains("zero-dimensional")));
  assert!(!dir.path().join("zero.npy").exists(), "a refused shape creates no file");

  Ok(())
}

#[test]
fn large_writes_that_hash_while_writing_give_the_same_entry_as_small_ones() -> TestResult {
  let dir = tempfile::tempdir()?;
  // 70,001 rows of 7 u32: about 1.96 MB, written once in one call (the overlapped path) and once in small pieces.
  let data: Vec<u32> = (0..70_001_u32 * 7).map(|i| i.wrapping_mul(2_654_435_761)).collect();
  let mut big = NpyWriter::<u32>::create(dir.path(), "big.npy", &[7])?;
  big.write(&data)?;

  let big = big.finish()?;
  let mut small = NpyWriter::<u32>::create(dir.path(), "small.npy", &[7])?;

  for piece in data.chunks(999) {
    small.write(piece)?;
  }

  let small = small.finish()?;
  assert_entry_matches_disk(dir.path(), &big)?;

  assert_eq!((big.bytes, big.blake3), (small.bytes, small.blake3));
  assert_eq!(Npy::open(dir.path().join("big.npy"))?.shape(), [70_001, 7]);

  Ok(())
}

#[test]
fn a_blob_round_trips_and_hashes_its_compressed_bytes() -> TestResult {
  let dir = tempfile::tempdir()?;
  let payload: Vec<u8> = b"band power, misc tables, cold data; ".repeat(10_000);
  let mut writer = BlobWriter::create(dir.path(), "fields/fields.zst")?;

  for piece in payload.chunks(4097) {
    writer.write_all(piece)?;
  }

  let entry = writer.finish()?;
  assert_entry_matches_disk(dir.path(), &entry)?;

  assert!(entry.bytes < payload.len() as u64 / 10, "repetitive data compresses");

  let mut back = Vec::new();
  Blob::open(dir.path().join("fields/fields.zst"))?.read_to_end(&mut back)?;

  assert_eq!(back, payload);

  Ok(())
}

/// The numpy interpreter for the cross-check: `THE_NUMPY_PYTHON`, else `python3`.
fn numpy_python() -> String {
  std::env::var("THE_NUMPY_PYTHON").unwrap_or_else(|_| "python3".to_owned())
}

#[test]
#[ignore = "needs a Python with numpy: set THE_NUMPY_PYTHON and run with --ignored"]
fn numpy_loads_what_the_writer_wrote_and_the_reader_opens_what_numpy_saved() -> TestResult {
  let dir = tempfile::tempdir()?;
  let data: Vec<f32> = (0_u16..105 * 3).map(|i| f32::from(i) - 7.25).collect();
  NpyWriter::write_array(dir.path(), "ours.npy", &[3, 105], &data)?;
  NpyWriter::write_array(dir.path(), "flags.npy", &[3], &[Bool(1), Bool(0), Bool(1)])?;

  let script = r"
import sys, numpy as np
a = np.load(sys.argv[1] + '/ours.npy', mmap_mode='r')
assert a.dtype == np.float32 and a.shape == (3, 105) and a.flags['C_CONTIGUOUS'], (a.dtype, a.shape)
assert float(a[2, 104]) == 3 * 105 - 1 - 7.25 and float(a.sum()) == float(np.arange(315, dtype=np.float32).sum() - 7.25 * 315)
b = np.load(sys.argv[1] + '/flags.npy', mmap_mode='r')
assert b.dtype == np.bool_ and b.tolist() == [True, False, True]
np.save(sys.argv[1] + '/theirs.npy', np.arange(12, dtype='<u2').reshape(4, 3))
";

  let status = std::process::Command::new(numpy_python())
    .args(["-B", "-I", "-c", script])
    .arg(dir.path())
    .status()?;

  assert!(status.success(), "numpy rejected the files");

  let theirs = Npy::open(dir.path().join("theirs.npy"))?;
  assert_eq!(theirs.shape(), [4, 3]);
  assert_eq!(theirs.as_slice::<u16>()?, (0..12).collect::<Vec<u16>>());

  Ok(())
}
