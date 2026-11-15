//! The words `--gallery` and `--floors` take, parsed into the library's specs.

use the::verdict::{FloorSpec, GallerySpec, SignatureKind};

/// The gallery of the command line's name: `cross-reader`, `cross-reader-band:TOL`, `text` or `text-band:TOL`.
///
/// # Errors
///
/// A message naming the accepted forms when `text` is none of them or a tolerance is not a whole number.
pub(super) fn gallery(text: &str) -> Result<GallerySpec, String> {
  let (name, tol) = match text.split_once(':') {
    Some((name, tol)) => (name, Some(tolerance(tol)?)),
    None => (text, None),
  };

  match (name, tol) {
    ("cross-reader", None) => Ok(GallerySpec::CrossReader),
    ("text", None) => Ok(GallerySpec::Text),
    ("cross-reader-band", Some(tol)) => Ok(GallerySpec::CrossReaderLengthBand { tol }),
    ("text-band", Some(tol)) => Ok(GallerySpec::TextLengthBand { tol }),
    ("cross-reader-band" | "text-band", None) => Err(format!("`{name}` needs a tolerance: `{name}:TOL`")),
    ("cross-reader" | "text", Some(_)) => Err(format!("`{name}` takes no tolerance; a band is `{name}-band:TOL`")),
    _ => Err(format!(
      "unknown gallery `{text}`: use cross-reader, cross-reader-band:TOL, text or text-band:TOL"
    )),
  }
}

/// The floor of the command line's name: `length:TOL` or `signature:total|multiset|profile`.
///
/// # Errors
///
/// A message naming the accepted forms when `text` is none of them.
pub(super) fn floor(text: &str) -> Result<FloorSpec, String> {
  match text.split_once(':') {
    Some(("length", tol)) => Ok(FloorSpec::Length { tol: tolerance(tol)? }),
    Some(("signature", kind)) => SignatureKind::ALL
      .into_iter()
      .find(|known| known.to_string() == kind)
      .map(|kind| FloorSpec::Signature { kind })
      .ok_or_else(|| format!("unknown signature `{kind}`: use total, multiset or profile")),
    _ => Err(format!(
      "unknown floor `{text}`: use length:TOL or signature:total|multiset|profile"
    )),
  }
}

/// A word-count tolerance.
fn tolerance(text: &str) -> Result<u32, String> {
  text
    .parse()
    .map_err(|_| format!("`{text}` is not a whole number of words"))
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn every_gallery_form_parses_to_its_spec() {
    assert_eq!(gallery("cross-reader"), Ok(GallerySpec::CrossReader));
    assert_eq!(gallery("text"), Ok(GallerySpec::Text));
    assert_eq!(
      gallery("cross-reader-band:2"),
      Ok(GallerySpec::CrossReaderLengthBand { tol: 2 })
    );
    assert_eq!(gallery("text-band:0"), Ok(GallerySpec::TextLengthBand { tol: 0 }));
  }

  #[test]
  fn a_band_without_a_tolerance_and_a_tolerance_without_a_band_are_refused() {
    assert!(gallery("text-band").is_err());
    assert!(gallery("cross-reader:1").is_err());
    assert!(gallery("cross-reader-band:x").is_err());
    assert!(gallery("images").is_err());
  }

  #[test]
  fn every_floor_form_parses_to_its_spec() {
    assert_eq!(floor("length:1"), Ok(FloorSpec::Length { tol: 1 }));

    for kind in SignatureKind::ALL {
      assert_eq!(floor(&format!("signature:{kind}")), Ok(FloorSpec::Signature { kind }));
    }
  }

  #[test]
  fn an_unknown_floor_or_signature_says_what_is_accepted() {
    assert!(floor("signature:bag").is_err_and(|message| message.contains("multiset")));
    assert!(floor("length").is_err_and(|message| message.contains("length:TOL")));
    assert!(floor("length:-1").is_err());
  }
}
