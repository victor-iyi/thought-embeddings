//! CRC-32C (Castagnoli) from a table built at compile time, and the mask `TensorBoard`'s record framing applies to it.

/// The reflected Castagnoli polynomial.
const POLYNOMIAL: u32 = 0x82F6_3B78;

/// The mask's constant, added after the rotation.
const MASK_DELTA: u32 = 0xA282_EAD8;

/// The byte-at-a-time table.
static TABLE: [u32; 256] = table();

/// Builds the table: the CRC of each byte value alone.
const fn table() -> [u32; 256] {
  let mut table = [0_u32; 256];
  let mut byte = 0_u32;

  while byte < 256 {
    let mut crc = byte;
    let mut bit = 0;

    while bit < 8 {
      crc = if crc & 1 == 1 {
        (crc >> 1) ^ POLYNOMIAL
      } else {
        crc >> 1
      };
      bit += 1;
    }

    table[byte as usize] = crc;
    byte += 1;
  }

  table
}

/// The CRC-32C of `bytes`.
///
/// # Examples
///
/// ```
/// assert_eq!(the_runs::export::crc32c(b"123456789"), 0xE306_9283, "the check value of CRC-32C");
/// ```
#[must_use]
pub fn crc32c(bytes: &[u8]) -> u32 {
  let mut crc = !0_u32;

  for byte in bytes {
    crc = TABLE[((crc ^ u32::from(*byte)) & 0xFF) as usize] ^ (crc >> 8);
  }

  !crc
}

/// The masked CRC a `TensorBoard` record stores: rotated right by 15 bits, plus a constant.
#[must_use]
pub fn masked(crc: u32) -> u32 {
  crc.rotate_right(15).wrapping_add(MASK_DELTA)
}
