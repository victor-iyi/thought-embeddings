//! Tests of the zip and `.npy` readers on hand-built bytes, and of what an archive read by position reads.

use super::*;

/// A version 1 `.npy` member with the given header dictionary and data.
fn npy(dictionary: &str, data: &[u8]) -> Vec<u8> {
  let mut header = dictionary.to_owned();

  while !(10 + header.len() + 1).is_multiple_of(64) {
    header.push(' ');
  }

  header.push('\n');

  let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
  bytes.extend_from_slice(&u16::try_from(header.len()).unwrap_or(0).to_le_bytes());
  bytes.extend_from_slice(header.as_bytes());
  bytes.extend_from_slice(data);

  bytes
}

/// A stored (uncompressed) zip archive of the given members.
fn stored_zip(members: &[(&str, Vec<u8>)]) -> Vec<u8> {
  let mut bytes = Vec::new();
  let mut directory = Vec::new();

  for (name, data) in members {
    let offset = u32::try_from(bytes.len()).unwrap_or(0);
    let size = u32::try_from(data.len()).unwrap_or(0);
    let name_len = u16::try_from(name.len()).unwrap_or(0);
    let mut crc = flate2::Crc::new();
    crc.update(data);
    let crc = crc.sum().to_le_bytes();

    bytes.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
    bytes.extend_from_slice(&[20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    bytes.extend_from_slice(&crc);
    bytes.extend_from_slice(&size.to_le_bytes());
    bytes.extend_from_slice(&size.to_le_bytes());
    bytes.extend_from_slice(&name_len.to_le_bytes());
    bytes.extend_from_slice(&0_u16.to_le_bytes());
    bytes.extend_from_slice(name.as_bytes());
    bytes.extend_from_slice(data);

    directory.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
    directory.extend_from_slice(&[20, 0, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    directory.extend_from_slice(&crc);
    directory.extend_from_slice(&size.to_le_bytes());
    directory.extend_from_slice(&size.to_le_bytes());
    directory.extend_from_slice(&name_len.to_le_bytes());
    directory.extend_from_slice(&[0; 12]);
    directory.extend_from_slice(&offset.to_le_bytes());
    directory.extend_from_slice(name.as_bytes());
  }

  let directory_offset = u32::try_from(bytes.len()).unwrap_or(0);
  let count = u16::try_from(members.len()).unwrap_or(0);
  bytes.extend_from_slice(&directory);
  bytes.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
  bytes.extend_from_slice(&[0, 0, 0, 0]);
  bytes.extend_from_slice(&count.to_le_bytes());
  bytes.extend_from_slice(&count.to_le_bytes());
  bytes.extend_from_slice(&u32::try_from(directory.len()).unwrap_or(0).to_le_bytes());
  bytes.extend_from_slice(&directory_offset.to_le_bytes());
  bytes.extend_from_slice(&0_u16.to_le_bytes());

  bytes
}

#[test]
fn a_stored_archive_reads_its_arrays() -> Result<(), VerdictError> {
  let floats: Vec<u8> = [1.5_f64, -2.0].iter().flat_map(|x| x.to_le_bytes()).collect();
  let names: Vec<u8> = "ab\0c\0\0".chars().flat_map(|c| u32::from(c).to_le_bytes()).collect();
  let archive = stored_zip(&[
    (
      "x.npy",
      npy("{'descr': '<f8', 'fortran_order': False, 'shape': (2,), }", &floats),
    ),
    (
      "names.npy",
      npy("{'descr': '<U3', 'fortran_order': False, 'shape': (2,), }", &names),
    ),
  ]);

  let npz = Npz::from_bytes("memory.npz", archive)?;

  assert_eq!(npz.names(), vec!["x", "names"]);
  assert_eq!(npz.array("x")?.data, NpyData::F64(vec![1.5, -2.0]));
  assert_eq!(npz.array("names")?.data, NpyData::Str(vec!["ab".into(), "c".into()]));

  Ok(())
}

#[test]
fn a_missing_array_is_a_typed_error() -> Result<(), VerdictError> {
  let npz = Npz::from_bytes("memory.npz", stored_zip(&[]))?;

  assert!(matches!(
    npz.array("x"),
    Err(VerdictError::Npz {
      source: NpzError::Missing(_),
      ..
    })
  ));

  Ok(())
}

#[test]
fn big_endian_and_object_arrays_are_refused() -> Result<(), VerdictError> {
  let archive = stored_zip(&[
    (
      "big.npy",
      npy("{'descr': '>f8', 'fortran_order': False, 'shape': (1,), }", &[0; 8]),
    ),
    (
      "objects.npy",
      npy("{'descr': '|O', 'fortran_order': False, 'shape': (1,), }", &[0; 8]),
    ),
  ]);
  let npz = Npz::from_bytes("memory.npz", archive)?;

  assert!(matches!(
    npz.array("big"),
    Err(VerdictError::Npz {
      source: NpzError::Dtype { .. },
      ..
    })
  ));
  assert!(matches!(
    npz.array("objects"),
    Err(VerdictError::Npz {
      source: NpzError::Dtype { .. },
      ..
    })
  ));

  Ok(())
}

#[test]
fn fortran_order_matrices_and_short_data_are_refused() -> Result<(), VerdictError> {
  let archive = stored_zip(&[
    (
      "fortran.npy",
      npy("{'descr': '<f4', 'fortran_order': True, 'shape': (2, 2), }", &[0; 16]),
    ),
    (
      "short.npy",
      npy("{'descr': '<f4', 'fortran_order': False, 'shape': (4,), }", &[0; 8]),
    ),
  ]);
  let npz = Npz::from_bytes("memory.npz", archive)?;

  assert!(matches!(
    npz.array("fortran"),
    Err(VerdictError::Npz {
      source: NpzError::Npy { .. },
      ..
    })
  ));
  assert!(matches!(
    npz.array("short"),
    Err(VerdictError::Npz {
      source: NpzError::Npy { .. },
      ..
    })
  ));

  Ok(())
}

#[test]
fn bytes_that_are_not_a_zip_are_refused() {
  assert!(matches!(
    Npz::from_bytes("memory.npz", b"not a zip at all, just text".to_vec()),
    Err(VerdictError::Npz {
      source: NpzError::Zip(_),
      ..
    })
  ));
}

#[test]
fn zip64_archives_are_refused() {
  let mut archive = stored_zip(&[(
    "x.npy",
    npy("{'descr': '<f8', 'fortran_order': False, 'shape': (0,), }", &[]),
  )]);
  let end = archive.len() - 22;
  archive[end + 16..end + 20].copy_from_slice(&u32::MAX.to_le_bytes());

  assert!(matches!(
    Npz::from_bytes("memory.npz", archive),
    Err(VerdictError::Npz {
      source: NpzError::Zip64,
      ..
    })
  ));
}

#[test]
fn floats_decode_straight_to_the_values_array_gives_widened() -> Result<(), VerdictError> {
  let singles: Vec<u8> = [0.1_f32, -2.5, 3.0, 4.25]
    .iter()
    .flat_map(|x| x.to_le_bytes())
    .collect();
  let doubles: Vec<u8> = [0.1_f64, -2.5].iter().flat_map(|x| x.to_le_bytes()).collect();
  let counts: Vec<u8> = [7_i32, -3].iter().flat_map(|x| x.to_le_bytes()).collect();
  let names: Vec<u8> = "ab".chars().flat_map(|c| u32::from(c).to_le_bytes()).collect();
  let archive = stored_zip(&[
    (
      "single.npy",
      npy("{'descr': '<f4', 'fortran_order': False, 'shape': (2, 2), }", &singles),
    ),
    (
      "double.npy",
      npy("{'descr': '<f8', 'fortran_order': False, 'shape': (2,), }", &doubles),
    ),
    (
      "count.npy",
      npy("{'descr': '<i4', 'fortran_order': False, 'shape': (2,), }", &counts),
    ),
    (
      "name.npy",
      npy("{'descr': '<U2', 'fortran_order': False, 'shape': (1,), }", &names),
    ),
  ]);
  let npz = Npz::from_bytes("memory.npz", archive)?;

  for name in ["single", "double", "count"] {
    let (shape, values) = npz.floats(name)?;
    let array = npz.array(name)?;

    assert_eq!(shape, array.shape, "{name}");
    assert_eq!(Some(values), array.to_f64(), "{name}: the same widening");
  }

  assert_eq!(
    npz.array("double")?.into_f64(),
    Some(vec![0.1, -2.5]),
    "f64 moves as it is"
  );
  assert!(matches!(
    npz.floats("name"),
    Err(VerdictError::Npz {
      source: NpzError::Npy { .. },
      ..
    })
  ));
  assert!(matches!(
    npz.floats("absent"),
    Err(VerdictError::Npz {
      source: NpzError::Missing(_),
      ..
    })
  ));

  Ok(())
}

#[test]
fn a_member_whose_bytes_fail_their_crc_is_refused() -> Result<(), VerdictError> {
  let floats: Vec<u8> = [1.5_f64, -2.0].iter().flat_map(|x| x.to_le_bytes()).collect();
  let mut archive = stored_zip(&[(
    "x.npy",
    npy("{'descr': '<f8', 'fortran_order': False, 'shape': (2,), }", &floats),
  )]);

  // The last byte of the second float, inside the stored member: the value changes, the shape does not.
  let at = 30 + "x.npy".len() + 64 + 15;
  archive[at] ^= 0x01;
  let npz = Npz::from_bytes("memory.npz", archive)?;

  let read = npz.array("x");

  assert!(
    matches!(&read, Err(VerdictError::Npz { source: NpzError::Zip(reason), .. }) if reason.contains("CRC-32")),
    "{read:?}"
  );

  Ok(())
}

#[test]
fn a_header_whose_shape_overflows_is_refused() -> Result<(), VerdictError> {
  let archive = stored_zip(&[
    (
      "huge.npy",
      npy(
        "{'descr': '<f8', 'fortran_order': False, 'shape': (4294967296, 4294967296), }",
        &[0; 8],
      ),
    ),
    (
      "wide.npy",
      npy(
        "{'descr': '<f8', 'fortran_order': False, 'shape': (2305843009213693952,), }",
        &[0; 8],
      ),
    ),
    (
      "letters.npy",
      npy(
        "{'descr': '<U4611686018427387904', 'fortran_order': False, 'shape': (1,), }",
        &[0; 8],
      ),
    ),
  ]);
  let npz = Npz::from_bytes("memory.npz", archive)?;

  for name in ["huge", "wide", "letters"] {
    let read = npz.array(name);

    assert!(
      matches!(&read, Err(VerdictError::Npz { source: NpzError::Npy { reason, .. }, .. }) if reason == "shape overflows"),
      "{name}: {read:?}"
    );
  }

  Ok(())
}

#[test]
fn zero_width_strings_with_a_count_are_refused_and_without_one_read_empty() -> Result<(), VerdictError> {
  let archive = stored_zip(&[
    (
      "many.npy",
      npy(
        "{'descr': '<U0', 'fortran_order': False, 'shape': (1000000000000,), }",
        &[],
      ),
    ),
    (
      "none.npy",
      npy("{'descr': '<U0', 'fortran_order': False, 'shape': (0,), }", &[]),
    ),
  ]);
  let npz = Npz::from_bytes("memory.npz", archive)?;

  assert!(matches!(
    npz.array("many"),
    Err(VerdictError::Npz {
      source: NpzError::Npy { .. },
      ..
    })
  ));
  assert_eq!(npz.array("none")?.data, NpyData::Str(Vec::new()));

  Ok(())
}

/// Any member's bytes are read by its full name, a `.npy` member also by its array name; a missing one is refused.
#[test]
fn member_bytes_reads_any_member_by_its_name() -> Result<(), VerdictError> {
  let values = npy(
    "{'descr': '<i4', 'fortran_order': False, 'shape': (1,), }",
    &7_i32.to_le_bytes(),
  );
  let archive = Npz::from_bytes(
    "mixed.npz",
    stored_zip(&[("notes.txt", b"plain text\n".to_vec()), ("x.npy", values.clone())]),
  )?;

  assert_eq!(archive.member_bytes("notes.txt")?.as_ref(), b"plain text\n");
  assert_eq!(archive.member_bytes("x")?.as_ref(), values.as_slice());
  assert_eq!(archive.member_bytes("x.npy")?.as_ref(), values.as_slice());
  assert!(matches!(
    archive.member_bytes("absent"),
    Err(VerdictError::Npz {
      source: NpzError::Missing(_),
      ..
    })
  ));

  Ok(())
}

/// A zip archive of the given members, each deflated (method 8) with its real CRC-32.
fn deflated_zip(members: &[(&str, Vec<u8>)]) -> Vec<u8> {
  use std::io::Write as _;

  let mut bytes = Vec::new();
  let mut directory = Vec::new();

  for (name, data) in members {
    let mut encoder = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
    encoder.write_all(data).unwrap_or_else(|error| panic!("{error}"));
    let packed = encoder.finish().unwrap_or_else(|error| panic!("{error}"));

    let offset = u32::try_from(bytes.len()).unwrap_or(0);
    let size = u32::try_from(data.len()).unwrap_or(0);
    let compressed = u32::try_from(packed.len()).unwrap_or(0);
    let name_len = u16::try_from(name.len()).unwrap_or(0);
    let mut crc = flate2::Crc::new();
    crc.update(data);
    let crc = crc.sum().to_le_bytes();

    bytes.extend_from_slice(&0x0403_4b50_u32.to_le_bytes());
    bytes.extend_from_slice(&[20, 0, 0, 0, 8, 0, 0, 0, 0, 0]);
    bytes.extend_from_slice(&crc);
    bytes.extend_from_slice(&compressed.to_le_bytes());
    bytes.extend_from_slice(&size.to_le_bytes());
    bytes.extend_from_slice(&name_len.to_le_bytes());
    bytes.extend_from_slice(&0_u16.to_le_bytes());
    bytes.extend_from_slice(name.as_bytes());
    bytes.extend_from_slice(&packed);

    directory.extend_from_slice(&0x0201_4b50_u32.to_le_bytes());
    directory.extend_from_slice(&[20, 0, 20, 0, 0, 0, 8, 0, 0, 0, 0, 0]);
    directory.extend_from_slice(&crc);
    directory.extend_from_slice(&compressed.to_le_bytes());
    directory.extend_from_slice(&size.to_le_bytes());
    directory.extend_from_slice(&name_len.to_le_bytes());
    directory.extend_from_slice(&[0; 12]);
    directory.extend_from_slice(&offset.to_le_bytes());
    directory.extend_from_slice(name.as_bytes());
  }

  let directory_offset = u32::try_from(bytes.len()).unwrap_or(0);
  let count = u16::try_from(members.len()).unwrap_or(0);
  bytes.extend_from_slice(&directory);
  bytes.extend_from_slice(&0x0605_4b50_u32.to_le_bytes());
  bytes.extend_from_slice(&[0, 0, 0, 0]);
  bytes.extend_from_slice(&count.to_le_bytes());
  bytes.extend_from_slice(&count.to_le_bytes());
  bytes.extend_from_slice(&u32::try_from(directory.len()).unwrap_or(0).to_le_bytes());
  bytes.extend_from_slice(&directory_offset.to_le_bytes());
  bytes.extend_from_slice(&0_u16.to_le_bytes());

  bytes
}

/// An archive of one array of every dtype the writer takes, and a string array.
fn every_dtype() -> Result<Vec<u8>, NpzError> {
  let mut writer = NpzWriter::new();

  writer
    .array("f4", &[2, 3], &[0.1_f32, -2.5, 3.0, f32::NAN, 1e30, -0.0])?
    .array("f8", &[3], &[0.1_f64, f64::INFINITY, -1e-300])?
    .array("u1", &[2], &[0_u8, 255])?
    .array("u2", &[2], &[1_u16, 65_535])?
    .array("u4", &[2], &[7_u32, u32::MAX])?
    .array("u8", &[2], &[3_u64, u64::MAX])?
    .array("i1", &[2], &[-128_i8, 127])?
    .array("i2", &[2], &[-3_i16, 300])?
    .array("i4", &[2], &[i32::MIN, 9])?
    .array("i8", &[2], &[i64::MIN, i64::MAX])?
    .array(
      "b1",
      &[3],
      &[the_store::Bool(1), the_store::Bool(0), the_store::Bool(1)],
    )?
    .strings("names", &["ab".to_owned(), "c".to_owned()])?;

  writer.to_bytes()
}

/// Writes `bytes` to a new file in `dir` named `name` and returns its path.
fn written(dir: &std::path::Path, name: &str, bytes: &[u8]) -> Result<PathBuf, std::io::Error> {
  let path = dir.join(name);

  std::fs::write(&path, bytes)?;

  Ok(path)
}

/// What reading every array of `npz` gives, as text: each array, each float decode, each member's bytes, errors
/// included, every value printed exactly.
fn everything(npz: &Npz) -> Vec<String> {
  let strip = |text: String, path: &std::path::Path| text.replace(&path.display().to_string(), "<archive>");

  npz
    .names()
    .into_iter()
    .map(|name| {
      let read = format!(
        "{name}: {:?} {:?} {:?}",
        npz.array(name),
        npz.floats(name),
        npz.member_bytes(name).map(std::borrow::Cow::into_owned)
      );

      strip(read, &npz.path)
    })
    .collect()
}

#[test]
fn an_open_reads_only_the_tail_and_the_directory() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let mut writer = NpzWriter::new();

  // Large enough that the tail is a small part of the file.
  writer.array("big", &[40_000], &vec![0.5_f64; 40_000])?;
  writer.array("small", &[2], &[1_u16, 2])?;

  let bytes = writer.to_bytes()?;
  let path = written(dir.path(), "arrays.npz", &bytes)?;
  let end = bytes.len() - 22;
  let directory = u32::from_le_bytes([bytes[end + 12], bytes[end + 13], bytes[end + 14], bytes[end + 15]]) as usize;

  let npz = Npz::open(&path)?;
  let want = bytes.len().min(zip::TAIL_BYTES) + directory;

  println!(
    "an open of {} bytes read {} ({want} expected)",
    bytes.len(),
    npz.bytes_read()
  );
  assert!(bytes.len() > zip::TAIL_BYTES);
  assert_eq!(npz.bytes_read(), want);

  Ok(())
}

#[test]
fn floats_read_each_member_byte_once() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let mut writer = NpzWriter::new();

  // Past one decode chunk, so the values are read in several.
  writer.array("big", &[300_000], &(0..300_000).map(f64::from).collect::<Vec<_>>())?;
  writer.array("small", &[3], &[1.0_f32, 2.0, 3.0])?;

  let path = written(dir.path(), "arrays.npz", &writer.to_bytes()?)?;
  let npz = Npz::open(&path)?;

  for name in ["big", "small"] {
    let member = npz.member(name).ok_or("a member")?.clone();
    let before = npz.bytes_read();

    let (shape, values) = npz.floats(name)?;
    let read = npz.bytes_read() - before;

    println!(
      "floats(`{name}`): {read} bytes read, a 30-byte local header and a {}-byte member",
      member.compressed
    );
    assert_eq!(read, zip::LOCAL_LEN + member.compressed, "{name}");
    assert_eq!(shape.iter().product::<usize>(), values.len());
  }

  Ok(())
}

#[test]
fn open_and_from_bytes_read_the_same_arrays() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/npz");
  let mut archives: Vec<(String, Vec<u8>)> = Vec::new();

  for name in ["readings.npz", "stored.npz"] {
    archives.push((name.to_owned(), std::fs::read(fixtures.join(name))?));
  }

  let every = every_dtype()?;
  let members: Vec<(String, Vec<u8>)> = {
    let npz = Npz::from_bytes("every.npz", every.clone())?;

    npz
      .names()
      .into_iter()
      .map(|name| Ok((format!("{name}.npy"), npz.member_bytes(name)?.into_owned())))
      .collect::<Result<_, VerdictError>>()?
  };
  let borrowed: Vec<(&str, Vec<u8>)> = members
    .iter()
    .map(|(name, data)| (name.as_str(), data.clone()))
    .collect();

  archives.push(("every.npz".to_owned(), every));
  archives.push(("every-deflated.npz".to_owned(), deflated_zip(&borrowed)));

  let mut compared = 0;

  for (name, bytes) in archives {
    let path = written(dir.path(), &name, &bytes)?;
    let opened = Npz::open(&path)?;
    let held = Npz::from_bytes(&path, bytes)?;

    assert_eq!(opened.names(), held.names(), "{name}");
    assert_eq!(everything(&opened), everything(&held), "{name}");

    // The streamed decode gives what decoding the member's whole bytes gives.
    for array in held.names() {
      let whole = npy::parse_f64(array, &held.member_bytes(array)?).map_err(|error| held.error(error));

      assert_eq!(
        format!("{:?}", opened.floats(array)),
        format!("{whole:?}"),
        "{name}: {array}"
      );
      compared += 1;
    }
  }

  println!("compared {compared} arrays");
  assert!(compared > 20);

  Ok(())
}

#[test]
fn a_corrupted_member_fails_its_crc_through_open_and_from_bytes() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let floats: Vec<u8> = [1.5_f64, -2.0].iter().flat_map(|x| x.to_le_bytes()).collect();
  let member = npy("{'descr': '<f8', 'fortran_order': False, 'shape': (2,), }", &floats);

  // Stored: the last byte of the second float changes, the shape does not.
  let mut stored = stored_zip(&[("x.npy", member.clone())]);
  stored[30 + "x.npy".len() + 64 + 15] ^= 0x01;

  // Deflated: the directory's CRC-32 no longer matches the inflated bytes.
  let mut deflated = deflated_zip(&[("x.npy", member)]);
  let end = deflated.len() - 22;
  let entry = u32::from_le_bytes([
    deflated[end + 16],
    deflated[end + 17],
    deflated[end + 18],
    deflated[end + 19],
  ]) as usize;
  deflated[entry + 16] ^= 0x01;

  for (name, bytes) in [("stored.npz", stored), ("deflated.npz", deflated)] {
    let path = written(dir.path(), name, &bytes)?;

    for npz in [Npz::open(&path)?, Npz::from_bytes(&path, bytes.clone())?] {
      let fails = |read: String| read.contains("fails its CRC-32");

      assert!(fails(format!("{:?}", npz.array("x"))), "{name}: array");
      assert!(fails(format!("{:?}", npz.floats("x"))), "{name}: floats");
      assert!(fails(format!("{:?}", npz.member_bytes("x"))), "{name}: member bytes");
    }
  }

  Ok(())
}

#[test]
fn a_truncated_file_is_an_error_not_a_panic() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let bytes = every_dtype()?;
  let mut refused = 0;

  // Every prefix of the archive: refused at open, or opened with members that read or are refused.
  for cut in 0..bytes.len() {
    let path = written(dir.path(), &format!("cut-{cut}.npz"), &bytes[..cut])?;

    match Npz::open(&path) {
      Err(VerdictError::Npz { .. }) => refused += 1,
      Err(other) => panic!("cut at {cut}: {other}"),
      Ok(npz) => {
        let _ = everything(&npz);
      }
    }
  }

  assert_eq!(refused, bytes.len(), "no prefix holds the end record");

  // A file cut short after it was opened: each read is refused where the file now ends.
  let path = written(dir.path(), "shrinks.npz", &bytes)?;
  let npz = Npz::open(&path)?;

  std::fs::OpenOptions::new().write(true).open(&path)?.set_len(64)?;

  for name in npz.names() {
    for read in [
      format!("{:?}", npz.array(name)),
      format!("{:?}", npz.floats(name)),
      format!("{:?}", npz.member_bytes(name)),
    ] {
      assert!(read.starts_with("Err(Npz"), "{name}: {read}");
      assert!(read.contains("cut short"), "{name}: {read}");
    }
  }

  Ok(())
}
