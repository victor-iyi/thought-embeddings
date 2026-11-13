//! The 128-byte header that opens a file, and the header of one top-level variable.

use crate::mat::error::{MatError, Result};
use crate::mat::types::{ArrayClass, ArrayFlags, ByteOrder, Dims};

/// The 128-byte file header.
///
/// # Examples
///
/// ```
/// use the_adapter::mat::testing::header;
/// use the_adapter::mat::{ByteOrder, Header};
///
/// let bytes: [u8; 128] = header(ByteOrder::Big).try_into().expect("128 bytes");
/// let parsed = Header::parse(&bytes)?;
/// assert_eq!((parsed.order, parsed.version), (ByteOrder::Big, 0x0100));
/// assert!(parsed.text.starts_with("MATLAB 5.0 MAT-file"));
/// # Ok::<(), the_adapter::mat::MatError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Header {
  /// The descriptive text (platform, creation date), trailing spaces removed.
  pub text: String,
  /// The subsystem data offset field, as stored.
  pub subsystem_offset: [u8; 8],
  /// The version field (always `0x0100` for MAT v5).
  pub version: u16,
  /// The byte order of every number in the file.
  pub order: ByteOrder,
}

impl Header {
  /// Parses the first 128 bytes of a file.
  ///
  /// # Errors
  ///
  /// [`MatError::NotMat`] if the endian indicator is missing, the version is not `0x0100` (v7.3 files are HDF5),
  /// or any of the first 4 bytes is zero (a MAT v4 file, whose first word is a small binary type code).
  pub fn parse(bytes: &[u8; 128]) -> Result<Self> {
    let order = match &bytes[126..128] {
      b"IM" => ByteOrder::Little,
      b"MI" => ByteOrder::Big,
      _ => return Err(MatError::NotMat("no IM/MI endian indicator at byte 126".into())),
    };

    let version = order.u16([bytes[124], bytes[125]]);

    if version != 0x0100 {
      return Err(MatError::NotMat(format!(
        "version {version:#06x}; only version 0x0100 (MAT v5..v7) is supported, v7.3 files are HDF5"
      )));
    }

    // MAT v4 files have no text header; their first bytes include zeros.
    if bytes[..4].contains(&0) {
      return Err(MatError::NotMat(
        "a zero byte in the header text's first 4 bytes (a MAT v4 file?)".into(),
      ));
    }

    let text = String::from_utf8_lossy(&bytes[..116])
      .trim_end_matches([' ', '\0'])
      .to_owned();

    let mut subsystem_offset = [0; 8];
    subsystem_offset.copy_from_slice(&bytes[116..124]);

    Ok(Self {
      text,
      subsystem_offset,
      version,
      order,
    })
  }
}

/// What a top-level variable is, read without decoding its payload.
///
/// # Examples
///
/// ```
/// use std::io::Cursor;
///
/// use the_adapter::mat::testing::{WriteOptions, write_mat};
/// use the_adapter::mat::{ArrayClass, Char, HEADER_LEN, MatFile, Value};
///
/// let bytes = write_mat(&[("note", &Value::Char(Char::from_text("hello")))], WriteOptions::default())?;
/// let len = bytes.len() as u64;
///
/// let mut file = MatFile::from_reader(Cursor::new(bytes))?;
/// let header = file.list()?.remove(0);
///
/// assert_eq!((header.name.as_str(), header.class), ("note", Some(ArrayClass::Char)));
/// assert_eq!(header.dims.to_string(), "1x5");
/// // The file is its 128-byte header, this element's 8-byte tag and the element's stored bytes.
/// assert!(header.compressed);
/// assert_eq!(header.offset, HEADER_LEN);
/// assert_eq!(HEADER_LEN + 8 + header.stored_len, len);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VariableHeader {
  /// The variable's name (empty for a zero-byte array).
  pub name: String,
  /// The class, or `None` for a zero-byte array (MATLAB `[]`).
  pub class: Option<ArrayClass>,
  /// The flag bits.
  pub flags: ArrayFlags,
  /// The dimensions (`0x0` for a zero-byte array).
  pub dims: Dims,
  /// File offset of the element's tag.
  pub offset: u64,
  /// Bytes of the element after its tag, as stored (compressed size if compressed).
  pub stored_len: u64,
  /// Whether the element is `miCOMPRESSED`.
  pub compressed: bool,
}
