//! Reads a `def` signature out of a stub: its name, each parameter's type and its return type.

use std::collections::HashMap;

use anyhow::{Context, Result};

/// The parameter and return types of one `def`, as written in the stub.
#[derive(Debug, Default)]
pub(super) struct Signature {
  /// The function's name, for error messages.
  pub(super) name: String,
  /// Each annotated parameter's type, by name without its `*` or `**`.
  pub(super) parameters: HashMap<String, String>,
  /// The return annotation, if the signature has one.
  pub(super) returns: Option<String>,
}

/// Each character of `text` outside quoted strings, with its byte offset and the bracket depth after it.
///
/// Quote characters themselves are skipped along with what they enclose; there are no escapes in an annotation.
/// Depth starts at 0 and may go negative on an unbalanced `)`.
fn unquoted(text: &str) -> impl Iterator<Item = (usize, char, i32)> + '_ {
  let mut quote = None;
  let mut depth = 0_i32;

  text.char_indices().filter_map(move |(at, c)| {
    if let Some(open) = quote {
      if c == open {
        quote = None;
      }

      return None;
    }

    match c {
      '\'' | '"' => quote = Some(c),
      '(' | '[' | '{' => depth += 1,
      ')' | ']' | '}' => depth -= 1,
      _ => {}
    }

    Some((at, c, depth))
  })
}

/// The index of the line that closes the signature starting at line `start`: brackets balanced, ending in `:`.
///
/// `None` if no later line balances the brackets and ends in `:` (or `: ...`).
pub(super) fn signature_end(lines: &[&str], start: usize) -> Option<usize> {
  let mut depth = 0_i32;

  for (index, line) in lines.iter().enumerate().skip(start) {
    depth += unquoted(line).last().map_or(0, |(_, _, depth)| depth);

    let line = line.trim_end();

    if depth == 0 && (line.ends_with(':') || line.ends_with(": ...")) {
      return Some(index);
    }
  }

  None
}

/// Splits a parameter list (without its parentheses) at the commas outside brackets and quotes.
///
/// Each part is trimmed, and empty ones are dropped.
fn split_top_level(text: &str) -> Vec<&str> {
  let mut parts = Vec::new();
  let mut start = 0;

  for (at, _, _) in unquoted(text).filter(|&(_, c, depth)| c == ',' && depth == 0) {
    parts.push(text[start..at].trim());
    start = at + 1;
  }

  parts.push(text[start..].trim());
  parts.retain(|part| !part.is_empty());

  parts
}

/// Reads the name, parameter types and return type of a one-line `def ...:` signature.
///
/// Parameters without an annotation (`self`, `/`, `*`) are left out; a default after `=` is dropped from the type.
///
/// # Errors
///
/// "no `def`", "no `(`" or "no matching `)`" when `text` lacks that part.
pub(super) fn parse_signature(text: &str) -> Result<Signature> {
  let def = text.find("def ").context("no `def`")?;
  let open = text[def..].find('(').context("no `(`")? + def;
  let name = text[def + 4..open].trim().to_owned();

  let close = unquoted(&text[open..])
    .find(|&(_, c, depth)| c == ')' && depth == 0)
    .map(|(at, _, _)| open + at)
    .context("no matching `)`")?;

  let mut parameters = HashMap::new();

  for parameter in split_top_level(&text[open + 1..close]) {
    let Some((name, annotation)) = parameter.split_once(':') else {
      continue;
    };

    // The default follows the first top-level `=`, outside any quoted literal.
    let annotation = unquoted(annotation)
      .find(|&(_, c, depth)| c == '=' && depth == 0)
      .map_or(annotation, |(at, _, _)| &annotation[..at]);

    parameters.insert(name.trim().trim_start_matches('*').to_owned(), clean_type(annotation));
  }

  let rest = text[close + 1..].trim();

  let returns = rest.strip_prefix("->").map(|annotation| {
    let annotation = annotation.trim_end();
    let annotation = annotation.strip_suffix("...").unwrap_or(annotation).trim_end();

    clean_type(annotation.strip_suffix(':').unwrap_or(annotation))
  });

  Ok(Signature {
    name,
    parameters,
    returns,
  })
}

/// An annotation as a reader should see it: trimmed, unquoted, and `Literal` rather than `typing.Literal`.
fn clean_type(annotation: &str) -> String {
  let annotation = annotation.trim();

  let unquoted = ['"', '\'']
    .iter()
    .find_map(|&q| annotation.strip_prefix(q).and_then(|inner| inner.strip_suffix(q)))
    .unwrap_or(annotation);

  without_typing_prefix(unquoted)
}

/// `text` with each `typing.` that starts a dotted name dropped; one inside a longer path (`numpy.typing.`) is kept,
/// since `numpy.ArrayLike` would name nothing.
///
/// # Examples
///
/// Shown in use by `tests::a_typing_module_inside_a_longer_path_keeps_its_name`: `numpy.typing.ArrayLike |
/// typing.Sequence[int]` becomes `numpy.typing.ArrayLike | Sequence[int]`.
fn without_typing_prefix(text: &str) -> String {
  const PREFIX: &str = "typing.";

  let mut kept = String::with_capacity(text.len());
  let mut copied = 0;

  for (at, _) in text.match_indices(PREFIX) {
    let inside_a_name = text[..at]
      .chars()
      .next_back()
      .is_some_and(|before| before == '.' || before == '_' || before.is_alphanumeric());

    if !inside_a_name {
      kept.push_str(&text[copied..at]);
      copied = at + PREFIX.len();
    }
  }

  kept.push_str(&text[copied..]);

  kept
}

#[cfg(test)]
mod tests {
  use super::*;

  #[test]
  fn brackets_inside_quotes_do_not_unbalance_a_signature() {
    let lines = [
      "def f(",
      "    a: \"Literal[')']\" = ')', b: \"x)\" = 1,",
      ") -> None: ...",
    ];

    assert_eq!(signature_end(&lines, 0), Some(2));

    let signature = parse_signature(&lines.join(" ")).expect("parses");

    assert_eq!(signature.parameters["a"], "Literal[')']");
    assert_eq!(signature.parameters["b"], "x)");
    assert_eq!(signature.returns.as_deref(), Some("None"));
  }

  #[test]
  fn top_level_commas_split_and_nested_or_quoted_ones_do_not() {
    assert_eq!(
      split_top_level("a: dict[str, int], b: 'x, y' = (1, 2),  , c"),
      vec!["a: dict[str, int]", "b: 'x, y' = (1, 2)", "c"]
    );
  }

  #[test]
  fn a_type_is_shown_unquoted_and_without_the_typing_prefix() {
    assert_eq!(clean_type(" 'typing.Literal[\"a\"]' "), "Literal[\"a\"]");
    assert_eq!(clean_type("typing.Final[int] | None"), "Final[int] | None");
    assert_eq!(clean_type("str"), "str");
  }

  #[test]
  fn a_typing_module_inside_a_longer_path_keeps_its_name() {
    assert_eq!(
      clean_type("numpy.typing.ArrayLike | typing.Sequence[int] | None"),
      "numpy.typing.ArrayLike | Sequence[int] | None"
    );
    assert_eq!(clean_type("my_typing.X"), "my_typing.X");
  }
}
