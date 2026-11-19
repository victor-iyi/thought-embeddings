//! Tests of the zip and `.npy` readers on hand-built bytes.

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
