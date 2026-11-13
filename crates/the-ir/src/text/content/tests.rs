//! Tests of content ids and of text normalisation, against a plain definition kept as the oracle.

use proptest::prelude::*;

use super::*;

/// The plain definition of [`normalize`], one step at a time: the oracle the fast path must agree with.
fn reference_normalize(text: &str) -> String {
  text
    .nfc()
    .collect::<String>()
    .split_whitespace()
    .collect::<Vec<_>>()
    .join(" ")
}

#[test]
fn equal_texts_share_an_id_and_levels_keep_them_apart() {
  let a = ContentId::of(Level::Sentence, "The cat sat.");
  assert_eq!(a, ContentId::of(Level::Sentence, " The  cat\tsat. "));

  assert_ne!(
    a,
    ContentId::of(Level::Sentence, "the cat sat."),
    "case is what was on screen"
  );

  assert_ne!(a, ContentId::of(Level::Word, "The cat sat."));
  assert_ne!(a.0, 0);

  assert_eq!(
    ContentId::of(Level::Word, "caf\u{e9}"),
    ContentId::of(Level::Word, "cafe\u{301}"),
    "a precomposed and a decomposed accent are one stimulus"
  );
}

#[test]
fn content_ids_are_pinned_to_their_published_values() {
  // Every lowered artifact stores these ids; a change to the context, the level byte or the hash must fail here.
  let hasher = || blake3::Hasher::new_derive_key(CONTENT_CONTEXT);
  let mut expected = hasher();
  expected.update(&[Level::Sentence.code()]);
  expected.update(b"The cat sat.");

  let mut first = [0; 8];
  first.copy_from_slice(&expected.finalize().as_bytes()[..8]);

  assert_eq!(
    ContentId::of(Level::Sentence, "The cat sat.").0,
    u64::from_le_bytes(first)
  );

  assert_eq!(ContentId::of(Level::Word, "cat").0, 0x1935_7126_f302_ead3);
}

#[test]
fn identity_spacing_is_single_ascii_spaces_between_words() {
  for text in ["", "a", "a b", "a b c", "caf\u{e9} x"] {
    assert!(is_identity_spacing(text), "{text:?}");
  }

  for text in [" ", " a", "a ", "a  b", "a\tb", "a\u{a0}b", "a\nb", "\u{3000}"] {
    assert!(!is_identity_spacing(text), "{text:?}");
  }
}

#[test]
fn normalising_borrows_text_already_in_identity_form() {
  assert!(matches!(normalized("The cat sat."), Cow::Borrowed(_)));
  assert!(matches!(normalized("caf\u{e9} au lait"), Cow::Borrowed(_)));

  assert!(
    matches!(normalized("cafe\u{301}"), Cow::Owned(_)),
    "a combining accent is recomposed"
  );

  assert!(matches!(normalized("a  b"), Cow::Owned(_)));
}

#[test]
fn canonically_equivalent_whitespace_collapses_like_any_other() {
  // U+2000 EN QUAD decomposes canonically to U+2002 EN SPACE; both are white space.
  assert_eq!(normalize("a\u{2000}\u{2002}b"), "a b");
  assert_eq!(normalize("\u{2000}"), "");
}

#[test]
fn a_combining_mark_with_nothing_to_join_is_a_word_of_its_own() {
  // A lone combining accent takes the slow path (it might compose) and has no letter before it. It is kept as it
  // is, with one space between two of them and none at the ends.
  for text in [
    "\u{301} \u{301}",
    " \u{301}  \u{301} ",
    "\u{301}\t\u{301}",
    "\u{a0}\u{301}\u{2000}\u{301}\n",
  ] {
    assert_eq!(normalize(text), "\u{301} \u{301}", "{text:?}");
    assert_eq!(normalize(text), reference_normalize(text), "{text:?}");
  }

  // After a letter it composes, whatever follows.
  assert_eq!(normalize("e\u{301} \u{301}"), "\u{e9} \u{301}");
  assert_eq!(normalize("  \u{301}"), "\u{301}");
}

#[test]
fn whitespace_is_written_only_between_two_words() {
  // The single pass writes a space when a word follows one: never first, never last, never twice.
  for (text, expected) in [
    ("", ""),
    (" ", ""),
    ("\t\n ", ""),
    ("a", "a"),
    (" a", "a"),
    ("a ", "a"),
    (" a ", "a"),
    ("a  b", "a b"),
    ("\u{3000}a\u{a0}\u{a0}b\tc\n", "a b c"),
    ("cafe\u{301}  au\u{2002}lait ", "caf\u{e9} au lait"),
  ] {
    assert_eq!(normalize(text), expected, "{text:?}");
    assert_eq!(reference_normalize(text), expected, "{text:?}");
  }
}

/// Short texts that mix words, ASCII and Unicode whitespace, and precomposed and combining accents.
///
/// The edges of the fast path (a trailing space, a lone combining mark) then come up in every run.
fn tricky_text() -> impl Strategy<Value = String> {
  let piece = prop_oneof![
    Just(" ".to_owned()),
    Just("\t".to_owned()),
    Just("\u{a0}".to_owned()),
    Just("\u{2000}".to_owned()),
    Just("\u{301}".to_owned()),
    Just("e\u{301}".to_owned()),
    Just("\u{e9}".to_owned()),
    "[a-z]{1,3}",
    "\\PC",
  ];

  prop::collection::vec(piece, 0..10).prop_map(|pieces| pieces.concat())
}

proptest! {
  /// The borrowing fast path normalises every text exactly as the plain definition does.
  #[test]
  fn normalize_agrees_with_its_reference(text in tricky_text()) {
    prop_assert_eq!(normalize(&text), reference_normalize(&text));
  }

  /// Normalising is idempotent, and its result is NFC with single ASCII spaces between words and none at the ends.
  #[test]
  fn normalize_is_idempotent_and_leaves_identity_spacing(text in tricky_text()) {
    let once = normalize(&text);

    prop_assert_eq!(normalize(&once), once.clone());
    prop_assert!(unicode_normalization::is_nfc(&once));
    prop_assert!(!once.starts_with(' ') && !once.ends_with(' ') && !once.contains("  "), "{:?}", once);
    prop_assert!(once.chars().all(|c| c == ' ' || !c.is_whitespace()), "{:?}", once);
  }
}
