//! Helpers the crate's unit tests share.

/// What a unit test returns: any error fails it.
pub(crate) type TestResult = Result<(), Box<dyn std::error::Error>>;

// The period (251, a prime) divides no power of two, and the slow term keeps two stretches a period apart from being
// equal: bytes that landed at the wrong offset, or were written twice, do not hash or compare as the right ones.
/// `len` bytes that do not repeat on any block, step or region boundary.
pub(crate) fn bytes(len: usize) -> Vec<u8> {
  (0..len).map(|i| ((i * 31 + i / 997) % 251).to_le_bytes()[0]).collect()
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn the_pattern_is_the_length_asked_for_and_differs_a_step_apart() {
    assert_eq!(bytes(0), [0_u8; 0]);

    let pattern = bytes((2 << 20) + 5);

    assert_eq!(pattern.len(), (2 << 20) + 5);
    assert_ne!(pattern[..4096], pattern[4096..8192], "one header apart");
    assert_ne!(pattern[..1 << 20], pattern[1 << 20..2 << 20], "one step apart");
  }
}
