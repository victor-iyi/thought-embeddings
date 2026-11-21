//! [`Class`]: the named kinds of bounded work, each with its [`Permits`].

use std::ffi::OsString;

use the_store::io::{HASH, Permits, knob};

use crate::MAX_DOWNLOADS;

/// Downloads at once: `THE_DOWNLOADS`, read once.
static NETWORK: Permits = Permits::sized_by(network_count);

/// The download permits of this process.
fn network_count() -> usize {
  network_count_from(the_store::env_var("THE_DOWNLOADS"))
}

/// The download permits when `THE_DOWNLOADS` holds `value`: 1 to [`MAX_DOWNLOADS`], that by default.
pub(crate) fn network_count_from(value: Option<OsString>) -> usize {
  knob("THE_DOWNLOADS", value, MAX_DOWNLOADS, 1..=MAX_DOWNLOADS)
}

/// Which class a [`Class`] names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
  /// Downloads.
  Network,
  /// Hashing.
  Hash,
}

// A constant cannot hold a lazily sized static, so a class names one and `permits` resolves it.
/// A kind of bounded work: its [`Permits`] say how many run at once.
///
/// # Examples
///
/// ```
/// use the_io::Class;
///
/// assert!(std::ptr::eq(Class::HASH.permits(), &the_store::io::HASH));
/// assert!((1..=the_io::MAX_DOWNLOADS).contains(&Class::NETWORK.permits().count()));
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Class(Kind);

impl Class {
  /// Downloads: `THE_DOWNLOADS` at once, clamped to 1..=[`MAX_DOWNLOADS`], that by default; taken only with
  /// [`Permits::acquire`].
  pub const NETWORK: Self = Self(Kind::Network);

  /// Hashing: the store's [`HASH`], taken only with [`Permits::acquire_blocking`].
  pub const HASH: Self = Self(Kind::Hash);

  /// The permits of this class.
  #[must_use]
  pub fn permits(self) -> &'static Permits {
    match self.0 {
      Kind::Network => &NETWORK,
      Kind::Hash => &HASH,
    }
  }
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn network_permits_default_to_max_downloads() {
    assert_eq!(network_count_from(None), MAX_DOWNLOADS);
    assert_eq!(MAX_DOWNLOADS, 6);
    assert_eq!(network_count_from(Some("0".into())), 1);
    assert_eq!(network_count_from(Some("100".into())), MAX_DOWNLOADS);
    assert_eq!(network_count_from(Some("lots".into())), MAX_DOWNLOADS);
    assert_eq!(
      Class::NETWORK.permits().count(),
      network_count_from(the_store::env_var("THE_DOWNLOADS"))
    );
  }

  #[test]
  fn class_hash_is_the_stores_hash() {
    assert!(std::ptr::eq(Class::HASH.permits(), &raw const HASH));
    assert!(!std::ptr::eq(Class::NETWORK.permits(), &raw const HASH));
  }
}
