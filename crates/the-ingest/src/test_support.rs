//! What the unit tests of the crate share: the result type of a test that may fail, and a body of known bytes.

/// The result of a test that may fail on its way.
pub(crate) type TestResult = Result<(), Box<dyn std::error::Error>>;

/// `len` bytes that repeat every 251, so a block cut at any offset is told from its neighbour.
pub(crate) fn bytes(len: usize) -> Vec<u8> {
  (0..len).map(|i| u8::try_from(i % 251).unwrap_or(0)).collect()
}
