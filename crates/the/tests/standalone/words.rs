//! What the guard refuses and how it finds it: the refused word groups, the normalisation that turns any spelling
//! (case, separators, CamelCase, fullwidth letters) into whole words, and the matcher.

use std::fmt;
use std::ops::Range;
use std::sync::LazyLock;

/// Each refused word group as one token: its words joined by the digit zero, which the normalisation keeps inside a
/// token, so this list matches nothing it refuses. Each zero becomes a space for a phrase; the last group with its
/// zeros removed is the name.
pub(crate) const GROUPS: [&str; 12] = [
  "legacy0model",
  "legacy0arm",
  "python0system",
  "python0equivalent",
  "python0baseline",
  "python0reference",
  "retired0python",
  "run0archive",
  "outside0project",
  "earlier0system",
  "not0a0port",
  "z0t0e",
];

/// The surname of a ZuCo author holds the name: these letters come before it, and the last two after it.
pub(crate) const SURNAME_AROUND: &str = "rots0jn";

/// The bytes that may stand between the two words of the name split in two: white space, a hyphen, an underscore, a
/// dot, a slash and the comment markers.
const SPLIT_SEPARATORS: &[u8] = b" \t\r\n-_./#*!";

/// The refused strings, built from [`GROUPS`] at run time.
pub(crate) struct Refused {
  /// The name, lowercase.
  pub(crate) name: Vec<u8>,
  /// The surname that holds the name, lowercase.
  pub(crate) surname: Vec<u8>,
  /// How many bytes of the surname come before the name.
  pub(crate) surname_before: usize,
  /// Each phrase, normalised, with a space at each end so it matches whole words only.
  pub(crate) phrases: Vec<Vec<u8>>,
  /// The name cut into two whole words at each place, normalised like a phrase; cut into three it is the last phrase.
  pub(crate) split_names: Vec<Vec<u8>>,
}

/// The refused strings.
pub(crate) static REFUSED: LazyLock<Refused> = LazyLock::new(|| {
  let groups = GROUPS.map(|group| group.split('0').collect::<Vec<_>>());
  let name = groups[groups.len() - 1].concat().into_bytes();
  let (before, after) = SURNAME_AROUND.split_once('0').unwrap_or_default();
  let surname = [before.as_bytes(), &name, after.as_bytes()].concat();
  let phrases = groups
    .iter()
    .map(|words| format!(" {} ", words.join(" ")).into_bytes())
    .collect();
  let split_names = (1..name.len())
    .map(|cut| {
      let (head, tail) = name.split_at(cut);

      [b" ".as_slice(), head, b" ", tail, b" "].concat()
    })
    .collect();

  Refused {
    name,
    surname,
    surname_before: before.len(),
    phrases,
    split_names,
  }
});

/// What a hit is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum Kind {
  /// The name.
  Name,
  /// The phrase at this 1-based place of [`GROUPS`].
  Phrase(usize),
}

impl fmt::Display for Kind {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    match self {
      Self::Name => f.write_str("the name"),
      Self::Phrase(place) => write!(f, "a phrase (#{place})"),
    }
  }
}

/// One refused string in some bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Hit {
  /// What it is.
  pub(crate) kind: Kind,
  /// The bytes it covers.
  pub(crate) span: Range<usize>,
}

/// The fullwidth forms of the printable ASCII characters, `U+FF01` to `U+FF5E`; each folds to the ASCII character
/// `U+FEE0` below it.
const FULLWIDTH: std::ops::RangeInclusive<u32> = 0xFF01..=0xFF5E;

/// The fullwidth character whose UTF-8 encoding starts `bytes`, folded to ASCII.
fn fullwidth(bytes: &[u8]) -> Option<u8> {
  let [0xEF, lead @ (0xBC | 0xBD), tail, ..] = *bytes else {
    return None;
  };
  let code = 0xF000 | (u32::from(lead & 0x3F) << 6) | u32::from(tail & 0x3F);

  (tail & 0xC0 == 0x80 && FULLWIDTH.contains(&code))
    .then(|| u8::try_from(code - 0xFEE0).ok())
    .flatten()
}

/// `text` with every fullwidth ASCII form folded to ASCII, and for each folded byte, plus one past the end, the offset
/// in `text` it starts at; `None` when `text` holds no fullwidth form.
fn fold(text: &[u8]) -> Option<(Vec<u8>, Vec<usize>)> {
  let first = text.windows(3).position(|window| fullwidth(window).is_some())?;
  let mut folded = text[..first].to_vec();
  let mut starts: Vec<usize> = (0..first).collect();
  let mut at = first;

  while at < text.len() {
    starts.push(at);

    if let Some(ascii) = fullwidth(&text[at..]) {
      folded.push(ascii);
      at += 3;
    } else {
      folded.push(text[at]);
      at += 1;
    }
  }

  starts.push(text.len());

  Some((folded, starts))
}

/// Whether a word break falls before `text[at]`: a lower-case letter then an upper-case one (`camelCase`), or
/// an upper-case letter then one that starts a capitalised word (`ABCDef` splits before `D`).
fn camel_break(text: &[u8], at: usize) -> bool {
  let byte = |place: usize| text.get(place).copied().unwrap_or_default();
  let Some(before) = at.checked_sub(1).map(byte) else {
    return false;
  };

  byte(at).is_ascii_uppercase()
    && (before.is_ascii_lowercase() || (before.is_ascii_uppercase() && byte(at + 1).is_ascii_lowercase()))
}

/// The normalised copy of `text` (a word break at each CamelCase boundary, ASCII lowercase, every run of bytes outside
/// `[a-z0-9]` one space, a space at each end), and for each of its bytes the offset in `text` it came from.
fn normalise(text: &[u8]) -> (Vec<u8>, Vec<usize>) {
  let mut normal = Vec::with_capacity(text.len() + 2);
  let mut origin = Vec::with_capacity(text.len() + 2);
  normal.push(b' ');
  origin.push(0);

  for (at, &byte) in text.iter().enumerate() {
    let lower = byte.to_ascii_lowercase();

    if lower.is_ascii_lowercase() || lower.is_ascii_digit() {
      // The break takes no byte of its own: it points at the letter that starts the next word.
      if camel_break(text, at) && normal.last() != Some(&b' ') {
        normal.push(b' ');
        origin.push(at);
      }

      normal.push(lower);
      origin.push(at);
    } else if normal.last() != Some(&b' ') {
      normal.push(b' ');
      origin.push(at);
    }
  }

  if normal.last() != Some(&b' ') {
    normal.push(b' ');
    origin.push(text.len());
  }

  (normal, origin)
}

/// Every hit in `text`, by where it starts: the name in any case (outside the surname), the name split into two
/// whole words, and the phrases as whole words of the normalised copy; fullwidth ASCII forms count as ASCII.
pub(crate) fn hits(text: &[u8]) -> Vec<Hit> {
  let Some((folded, starts)) = fold(text) else {
    return hits_in(text);
  };

  let mut found = hits_in(&folded);
  for hit in &mut found {
    hit.span = starts[hit.span.start]..starts[hit.span.end];
  }

  found
}

/// [`hits`] on text with no fullwidth form.
fn hits_in(text: &[u8]) -> Vec<Hit> {
  let refused = &*REFUSED;
  let len = refused.name.len();
  let raw_name = |span: &Range<usize>| text[span.clone()].eq_ignore_ascii_case(&refused.name);
  let prose_split = |span: &Range<usize>| {
    text[span.clone()]
      .iter()
      .all(|byte| byte.is_ascii_alphanumeric() || SPLIT_SEPARATORS.contains(byte))
  };

  let in_surname = |start: usize| {
    start
      .checked_sub(refused.surname_before)
      .and_then(|from| text.get(from..from + refused.surname.len()))
      .is_some_and(|around| around.eq_ignore_ascii_case(&refused.surname))
  };

  let mut found: Vec<Hit> = text
    .windows(len)
    .enumerate()
    .filter(|&(start, window)| window.eq_ignore_ascii_case(&refused.name) && !in_surname(start))
    .map(|(start, _)| Hit {
      kind: Kind::Name,
      span: start..start + len,
    })
    .collect();

  let (normal, origin) = normalise(text);
  let span_of = |at: usize, words: &[u8]| origin[at + 1]..origin[at + words.len() - 2] + 1;

  for at in (0..normal.len()).filter(|&at| normal[at] == b' ') {
    for (index, phrase) in refused.phrases.iter().enumerate() {
      if normal[at..].starts_with(phrase) {
        found.push(Hit {
          kind: Kind::Phrase(index + 1),
          span: span_of(at, phrase),
        });
      }
    }

    // Split by a CamelCase break alone, the name is one run of bytes the matcher above already found; split by an
    // operator or a bracket it is minified code (a call or an index), not a word.
    for split in refused
      .split_names
      .iter()
      .filter(|split| normal[at..].starts_with(split))
    {
      let span = span_of(at, split);

      if !raw_name(&span) && prose_split(&span) {
        found.push(Hit { kind: Kind::Name, span });
      }
    }
  }

  found.sort_by_key(|hit| (hit.span.start, hit.kind));

  found
}
