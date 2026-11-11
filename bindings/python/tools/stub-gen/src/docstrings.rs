//! Rewrites the docstrings `pyo3-introspection` emits into the package's Google style.
//!
//! The summary goes on the opening `"""` line (a summary-only docstring closes on it too), every `Args:` entry reads
//! `name (Type): ...` and the `Returns:` section opens with `Type: ...`. Types come from the signature the docstring
//! belongs to, so the documentation cannot drift from the code; an `Args:` entry naming no parameter is an error.

use std::collections::HashMap;

use anyhow::{Context, Result, bail};

/// The package's ruff `line-length`; a paragraph that grows past it is re-wrapped.
const LINE_WIDTH: usize = 120;

/// Indent of an `Args:` entry or `Returns:` text below its section header.
const ENTRY: &str = "    ";

/// Indent of an `Args:` entry's continuation lines.
const CONTINUATION: &str = "        ";

/// The parameter and return types of one `def`, as written in the stub.
#[derive(Debug, Default)]
struct Signature {
  /// The function's name, for error messages.
  name: String,
  /// Each annotated parameter's type, by name without its `*` or `**`.
  parameters: HashMap<String, String>,
  /// The return annotation, if the signature has one.
  returns: Option<String>,
}

/// Rewrites every docstring in `stub`; a docstring right after a `def` takes its types from that signature.
///
/// Lines other than signatures and docstrings pass through unchanged, and a trailing newline is kept. Any line
/// between a `def` and a docstring (a class header, a blank line) means the docstring belongs to something else, so
/// it gets no types.
///
/// # Arguments
///
/// * `stub` - A whole `.pyi` file as `pyo3-introspection` wrote it, docstrings opening and closing on lines of their
///   own.
///
/// # Errors
///
/// - "unterminated signature" for a `def` whose brackets never close in a line ending in `:`.
/// - "parsing the signature ..." for a `def` line without `(` or a matching `)`.
/// - "unterminated docstring" for an opening `"""` with no closing line.
/// - Any error of [`render`]: an `Args:` entry without `name:` or naming no typed parameter, `Args:` or `Returns:`
///   in a docstring that follows no `def`, `Returns:` without a return annotation, or an empty `Returns:`.
pub fn google_style(stub: &str) -> Result<String> {
  let lines: Vec<&str> = stub.lines().collect();
  let mut out: Vec<String> = Vec::with_capacity(lines.len());
  let mut signature: Option<Signature> = None;
  let mut i = 0;

  while i < lines.len() {
    let line = lines[i];
    let trimmed = line.trim_start();

    if trimmed.starts_with("def ") || trimmed.starts_with("async def ") {
      let end = signature_end(&lines, i).with_context(|| format!("unterminated signature: {trimmed}"))?;

      let text = lines[i..=end]
        .iter()
        .map(|line| line.trim())
        .collect::<Vec<_>>()
        .join(" ");

      signature = Some(parse_signature(&text).with_context(|| format!("parsing the signature {text}"))?);
      out.extend(lines[i..=end].iter().map(|line| (*line).to_owned()));
      i = end + 1;

      continue;
    }

    if trimmed == "\"\"\"" {
      let close = (i + 1..lines.len())
        .find(|&j| lines[j].trim() == "\"\"\"")
        .context("unterminated docstring")?;

      let indent = &line[..line.len() - trimmed.len()];

      let body: Vec<&str> = lines[i + 1..close]
        .iter()
        .map(|line| line.strip_prefix(indent).unwrap_or(line.trim_start()))
        .collect();

      out.extend(render(indent, &body, signature.take().as_ref())?);
      i = close + 1;

      continue;
    }

    // Anything else between a `def` and a docstring means the docstring is not the function's.
    signature = None;
    out.push(line.to_owned());
    i += 1;
  }

  let mut text = out.join("\n");

  if stub.ends_with('\n') {
    text.push('\n');
  }

  Ok(text)
}

/// Each character of `text` outside quoted strings, with its byte offset and the bracket depth after it.
///
/// Quote characters themselves are skipped along with what they enclose; there are no escapes in an annotation.
///
/// # Arguments
///
/// * `text` - A signature or a fragment of one; depth starts at 0 and may go negative on an unbalanced `)`.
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

/// The index of the line that closes the signature starting at `start`: brackets balanced, ending in `:`.
///
/// # Arguments
///
/// * `lines` - The stub's lines.
/// * `start` - The index of the line holding `def`.
///
/// # Returns
///
/// `None` if no later line balances the brackets and ends in `:` (or `: ...`).
fn signature_end(lines: &[&str], start: usize) -> Option<usize> {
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

/// Splits `text` at the commas outside brackets and quotes, trimming each part and dropping empty ones.
///
/// # Arguments
///
/// * `text` - A parameter list without its enclosing parentheses.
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
/// # Arguments
///
/// * `text` - The signature joined onto one line.
///
/// # Errors
///
/// "no `def`", "no `(`" or "no matching `)`" when `text` lacks that part.
fn parse_signature(text: &str) -> Result<Signature> {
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

/// An annotation as a reader should see it: unquoted, and `Literal` rather than `typing.Literal`.
///
/// # Arguments
///
/// * `annotation` - The annotation as the signature spells it, possibly quoted and padded.
fn clean_type(annotation: &str) -> String {
  let annotation = annotation.trim();

  let unquoted = ['"', '\'']
    .iter()
    .find_map(|&q| annotation.strip_prefix(q).and_then(|inner| inner.strip_suffix(q)))
    .unwrap_or(annotation);

  unquoted.replace("typing.", "")
}

/// The docstring `body` (lines without `indent`) as Google-style lines, quotes included.
///
/// Leading and trailing blank lines are dropped; a one-line body that fits [`LINE_WIDTH`] with its quotes closes on
/// its own line, and an empty one becomes `""""""`.
///
/// # Arguments
///
/// * `indent` - The docstring's indentation, put back on every non-empty output line.
/// * `body` - The lines between the quotes, with `indent` removed.
/// * `signature` - The `def` the docstring belongs to, or `None` for a module, class or constant docstring.
///
/// # Errors
///
/// Any error of [`typed_argument`] or [`typed_returns`].
fn render(indent: &str, body: &[&str], signature: Option<&Signature>) -> Result<Vec<String>> {
  let start = body
    .iter()
    .position(|line| !line.trim().is_empty())
    .unwrap_or(body.len());

  let end = body
    .iter()
    .rposition(|line| !line.trim().is_empty())
    .map_or(start, |at| at + 1);

  let body = &body[start..end];

  if body.is_empty() {
    return Ok(vec![format!("{indent}\"\"\"\"\"\"")]);
  }

  if body.len() == 1 {
    let line = format!("{indent}\"\"\"{}\"\"\"", body[0]);

    if width(&line) <= LINE_WIDTH {
      return Ok(vec![line]);
    }
  }

  let mut lines: Vec<String> = Vec::with_capacity(body.len() + 2);
  let mut i = 0;

  // The summary paragraph moves onto the opening quotes.
  let summary_end = body
    .iter()
    .position(|line| line.trim().is_empty())
    .unwrap_or(body.len());

  lines.extend(reflow(
    &body[..summary_end],
    indent,
    &format!("{indent}\"\"\""),
    indent,
    &format!("{indent}\"\"\"{}", body[0]),
  ));

  i += summary_end;

  while i < body.len() {
    let line = body[i];

    match line {
      "Args:" | "Arguments:" => {
        lines.push(format!("{indent}{line}"));
        i += 1;

        while i < body.len() && body[i].starts_with(ENTRY) && !body[i].starts_with(CONTINUATION) {
          let entry_end = (i + 1..body.len())
            .find(|&j| !body[j].starts_with(CONTINUATION))
            .unwrap_or(body.len());

          lines.extend(typed_argument(indent, &body[i..entry_end], signature)?);
          i = entry_end;
        }
      }
      "Returns:" => {
        lines.push(format!("{indent}{line}"));
        i += 1;

        let section_end = (i..body.len())
          .find(|&j| !body[j].starts_with(ENTRY))
          .unwrap_or(body.len());

        lines.extend(typed_returns(indent, &body[i..section_end], signature)?);
        i = section_end;
      }
      _ => {
        lines.push(if line.is_empty() {
          String::new()
        } else {
          format!("{indent}{line}")
        });

        i += 1;
      }
    }
  }

  lines.push(format!("{indent}\"\"\""));

  Ok(lines)
}

/// One `Args:` entry (its first line and continuations) as `name (Type): ...`.
///
/// An entry whose name already carries `(...)` is kept as the author wrote it.
///
/// # Arguments
///
/// * `indent` - The docstring's indentation.
/// * `entry` - The entry's lines without `indent`: the first indented by [`ENTRY`], the rest by [`CONTINUATION`].
/// * `signature` - The `def` whose parameter types fill the entry.
///
/// # Errors
///
/// - "an `Args:` entry without `name:`" if the first line has no `:`.
/// - "`Args:` outside a function" if `signature` is `None`.
/// - "... which is not a typed parameter" if the signature has no annotated parameter of that name.
fn typed_argument(indent: &str, entry: &[&str], signature: Option<&Signature>) -> Result<Vec<String>> {
  let first = &entry[0][ENTRY.len()..];

  let (name, description) = first
    .split_once(':')
    .with_context(|| format!("an `Args:` entry without `name:`: {first}"))?;

  // Already typed by hand: keep the author's text.
  if name.contains('(') {
    return Ok(entry.iter().map(|line| format!("{indent}{line}")).collect());
  }

  let signature = signature.with_context(|| format!("`Args:` outside a function documents `{name}`"))?;

  let Some(annotation) = signature.parameters.get(name.trim_start_matches('*')) else {
    bail!(
      "the docstring of `{}` documents `{name}`, which is not a typed parameter",
      signature.name
    );
  };

  let typed = format!("{indent}{ENTRY}{name} ({annotation}):{description}");
  let first_prefix = format!("{indent}{ENTRY}{name} ({annotation}):");

  Ok(reflow(
    entry,
    indent,
    &first_prefix,
    &format!("{indent}{CONTINUATION}"),
    &typed,
  ))
}

/// The `Returns:` text, opened with the signature's return type.
///
/// Text that already opens with `Type:` is kept as written.
///
/// # Arguments
///
/// * `indent` - The docstring's indentation.
/// * `section` - The section's lines without `indent`, each indented by [`ENTRY`].
/// * `signature` - The `def` whose return annotation opens the text.
///
/// # Errors
///
/// - "a `Returns:` section outside a function" if `signature` is `None`.
/// - "... has no return annotation" if the signature declares no return type.
/// - "... has an empty `Returns:` section" if `section` is empty.
fn typed_returns(indent: &str, section: &[&str], signature: Option<&Signature>) -> Result<Vec<String>> {
  let signature = signature.context("a `Returns:` section outside a function")?;

  let returns = signature
    .returns
    .as_deref()
    .with_context(|| format!("`{}` documents `Returns:` but has no return annotation", signature.name))?;

  let Some(first) = section.first() else {
    bail!("`{}` has an empty `Returns:` section", signature.name);
  };

  let description = &first[ENTRY.len()..];

  if description.starts_with(&format!("{returns}:")) {
    return Ok(section.iter().map(|line| format!("{indent}{line}")).collect());
  }

  let typed = format!("{indent}{ENTRY}{returns}: {description}");
  let first_prefix = format!("{indent}{ENTRY}{returns}:");

  Ok(reflow(
    section,
    indent,
    &first_prefix,
    &format!("{indent}{ENTRY}"),
    &typed,
  ))
}

/// `paragraph` with its first line replaced by `first`, re-wrapped only if `first` outgrew the line width.
///
/// Untouched, the other lines keep their own indent under `indent`; re-wrapped, the words keep their order and
/// `first_prefix` opens the first line, `rest_prefix` every other one. A word longer than the width gets a line of
/// its own rather than being split.
///
/// # Arguments
///
/// * `paragraph` - The paragraph's original lines without `indent`; only the lines after the first are read.
/// * `indent` - The docstring's indentation.
/// * `first_prefix` - The start of `first` that is not words: indentation, quotes or a `name (Type):` label.
/// * `rest_prefix` - The indentation of every re-wrapped line after the first.
/// * `first` - The paragraph's new first line, `first_prefix` included.
fn reflow(paragraph: &[&str], indent: &str, first_prefix: &str, rest_prefix: &str, first: &str) -> Vec<String> {
  if width(first) <= LINE_WIDTH {
    let rest = paragraph[1..].iter().map(|line| {
      if line.is_empty() {
        String::new()
      } else {
        format!("{indent}{line}")
      }
    });

    return std::iter::once(first.to_owned()).chain(rest).collect();
  }

  let words = first[first_prefix.len()..]
    .split_whitespace()
    .chain(paragraph[1..].iter().flat_map(|line| line.split_whitespace()));

  let mut lines = Vec::new();
  let mut current = first_prefix.to_owned();
  // The opening quotes take the first word directly; every other word follows a space. `bare` is false only once
  // the line holds a word or a label after its prefix, so a break never leaves a whitespace-only line behind.
  let mut bare = current.ends_with("\"\"\"");

  for word in words {
    if !bare && width(&current) + 1 + width(word) > LINE_WIDTH {
      lines.push(std::mem::replace(&mut current, rest_prefix.to_owned()));
      bare = true;
    }

    if !bare {
      current.push(' ');
    }

    current.push_str(word);
    bare = false;
  }

  lines.push(current);

  lines
}

/// Line width in characters, as ruff counts it.
///
/// # Arguments
///
/// * `line` - One output line.
fn width(line: &str) -> usize {
  line.chars().count()
}

#[cfg(test)]
mod tests {
  use super::*;

  /// The rewritten stub, failing the test on an error.
  fn rewrite(stub: &str) -> String {
    google_style(stub).expect("rewrites")
  }

  #[test]
  fn the_summary_moves_onto_the_opening_quotes() {
    let stub = "def f() -> int:\n    \"\"\"\n    Summary.\n\n    More.\n    \"\"\"\n";

    assert_eq!(
      rewrite(stub),
      "def f() -> int:\n    \"\"\"Summary.\n\n    More.\n    \"\"\"\n"
    );
  }

  #[test]
  fn a_summary_only_docstring_closes_on_its_line() {
    let stub = "X: Final[int]\n\"\"\"\nThe value.\n\"\"\"\n";
    assert_eq!(rewrite(stub), "X: Final[int]\n\"\"\"The value.\"\"\"\n");
  }

  #[test]
  fn arguments_and_returns_take_their_types_from_the_signature() {
    let def = concat!(
      "def f(a: str | PathLike[str], /, b: \"typing.Literal['x', 'y']\" = 'x', *, c: int | None = None)",
      " -> 'dict[str, object]':\n",
    );

    let stub = [
      def,
      "    \"\"\"\n    Summary.\n\n    Args:\n        a: First.\n        b: Second,\n            continued.\n",
      "        c: Third.\n\n    Returns:\n        The record.\n    \"\"\"\n",
    ]
    .concat();

    let expected = [
      def,
      "    \"\"\"Summary.\n\n    Args:\n        a (str | PathLike[str]): First.\n",
      "        b (Literal['x', 'y']): Second,\n            continued.\n        c (int | None): Third.\n\n",
      "    Returns:\n        dict[str, object]: The record.\n    \"\"\"\n",
    ]
    .concat();

    assert_eq!(rewrite(&stub), expected);
  }

  #[test]
  fn a_multi_line_signature_is_read_whole() {
    let stub = concat!(
      "def f(\n    self, /, key: str, force: bool = False\n) -> bool:\n",
      "    \"\"\"\n    S.\n\n    Args:\n        force: F.\n    \"\"\"\n",
    );

    assert!(rewrite(stub).contains("        force (bool): F.\n"));
  }

  #[test]
  fn an_entry_that_outgrows_the_line_is_rewrapped_without_losing_words() {
    let long = "word ".repeat(22);

    let stub = format!(
      "def f(a: str) -> None:\n    \"\"\"\n    S.\n\n    Args:\n        a: {}\n    \"\"\"\n",
      long.trim()
    );

    let out = rewrite(&stub);
    assert!(out.lines().all(|line| width(line) <= LINE_WIDTH), "{out}");
    assert_eq!(out.matches("word").count(), 22);
    assert!(out.contains("        a (str): word"));
    assert!(out.contains("\n            word"));
  }

  #[test]
  fn documenting_a_parameter_the_signature_lacks_is_an_error() {
    let stub = "def f(a: str) -> None:\n    \"\"\"\n    S.\n\n    Args:\n        b: Gone.\n    \"\"\"\n";
    assert!(google_style(stub).is_err());
  }

  #[test]
  fn an_empty_docstring_stays_one_empty_pair_of_quotes() {
    assert_eq!(
      rewrite("class C:\n    \"\"\"\n\n    \"\"\"\n"),
      "class C:\n    \"\"\"\"\"\"\n"
    );
  }

  #[test]
  fn a_summary_too_long_for_one_line_wraps_under_the_opening_quotes() {
    let summary = "word ".repeat(30);
    let stub = format!("X: int\n\"\"\"\n{}\n\"\"\"\n", summary.trim());
    let out = rewrite(&stub);

    assert!(out.starts_with("X: int\n\"\"\"word word"), "{out}");
    assert!(out.ends_with("\n\"\"\"\n"), "{out}");
    assert!(out.lines().all(|line| width(line) <= LINE_WIDTH), "{out}");
    assert_eq!(out.matches("word").count(), 30);
  }

  #[test]
  fn sections_typed_by_hand_are_kept_as_written() {
    let stub = concat!(
      "def f(a: int) -> int:\n    \"\"\"\n    S.\n\n    Args:\n        a (Number): Hand typed.\n\n",
      "    Returns:\n        int: Hand typed.\n    \"\"\"\n",
    );

    let out = rewrite(stub);
    assert!(out.contains("        a (Number): Hand typed.\n"), "{out}");
    assert!(out.contains("        int: Hand typed.\n"), "{out}");
    assert!(!out.contains("int: int:"), "{out}");
  }

  #[test]
  fn star_parameters_are_matched_by_their_bare_names() {
    let stub = concat!(
      "def f(*args: str, **kwargs: int) -> None:\n",
      "    \"\"\"\n    S.\n\n    Args:\n        *args: A.\n        **kwargs: K.\n    \"\"\"\n",
    );

    let out = rewrite(stub);
    assert!(out.contains("        *args (str): A.\n"), "{out}");
    assert!(out.contains("        **kwargs (int): K.\n"), "{out}");
  }

  #[test]
  fn a_quoted_default_with_separators_does_not_cut_the_type() {
    let stub = concat!(
      "def f(a: str = 'x=y: (z, w)', b: dict[str, int] = {}) -> None:\n",
      "    \"\"\"\n    S.\n\n    Args:\n        a: A.\n        b: B.\n    \"\"\"\n",
    );

    let out = rewrite(stub);
    assert!(out.contains("        a (str): A.\n"), "{out}");
    assert!(out.contains("        b (dict[str, int]): B.\n"), "{out}");
  }

  #[test]
  fn an_async_def_is_read_like_a_def() {
    let stub = "async def f(a: bytes) -> None:\n    \"\"\"\n    S.\n\n    Args:\n        a: A.\n    \"\"\"\n";
    assert!(rewrite(stub).contains("        a (bytes): A.\n"));
  }

  #[test]
  fn a_stub_without_a_final_newline_keeps_none() {
    assert_eq!(
      rewrite("X: int\n\"\"\"\nThe value.\n\"\"\""),
      "X: int\n\"\"\"The value.\"\"\""
    );
  }

  #[test]
  fn returns_without_a_return_annotation_is_an_error() {
    let stub = "def f(a: str):\n    \"\"\"\n    S.\n\n    Returns:\n        Something.\n    \"\"\"\n";
    let error = google_style(stub).expect_err("refused");

    assert!(format!("{error:#}").contains("no return annotation"), "{error:#}");
  }

  #[test]
  fn an_empty_returns_section_is_an_error() {
    let stub = "def f() -> int:\n    \"\"\"\n    S.\n\n    Returns:\n    \"\"\"\n";
    let error = google_style(stub).expect_err("refused");

    assert!(format!("{error:#}").contains("empty `Returns:`"), "{error:#}");
  }

  #[test]
  fn arguments_in_a_docstring_that_follows_no_def_are_an_error() {
    let stub = "class C:\n    \"\"\"\n    S.\n\n    Args:\n        a: A.\n    \"\"\"\n";
    let error = google_style(stub).expect_err("refused");

    assert!(format!("{error:#}").contains("`Args:` outside a function"), "{error:#}");
  }

  #[test]
  fn an_argument_entry_without_a_colon_is_an_error() {
    let stub = "def f(a: str) -> None:\n    \"\"\"\n    S.\n\n    Args:\n        a is the thing\n    \"\"\"\n";
    let error = google_style(stub).expect_err("refused");

    assert!(format!("{error:#}").contains("without `name:`"), "{error:#}");
  }

  #[test]
  fn an_unterminated_docstring_or_signature_is_an_error() {
    let docstring = google_style("X: int\n\"\"\"\nNever closed.\n").expect_err("refused");

    assert!(
      format!("{docstring:#}").contains("unterminated docstring"),
      "{docstring:#}"
    );

    let signature = google_style("def f(\n    a: int,\n").expect_err("refused");

    assert!(
      format!("{signature:#}").contains("unterminated signature"),
      "{signature:#}"
    );
  }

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
  fn a_class_docstring_is_not_given_the_previous_functions_types() {
    // The class documents `a` too: had the function's signature carried over, it would be typed `a (str)`.
    let stub = "def f(a: str) -> None: ...\n\nclass C:\n    \"\"\"\n    S.\n\n    Args:\n        a: A.\n    \"\"\"\n";
    let error = google_style(stub).expect_err("refused");

    assert!(format!("{error:#}").contains("`Args:` outside a function"), "{error:#}");
  }

  #[test]
  fn a_one_line_docstring_exactly_as_wide_as_a_line_stays_on_one_line() {
    // `"""` on each side takes six columns.
    let text = "x".repeat(LINE_WIDTH - 6);
    let stub = format!("X: int\n\"\"\"\n{text}\n\"\"\"\n");

    assert_eq!(rewrite(&stub), format!("X: int\n\"\"\"{text}\"\"\"\n"));

    let wider = format!("{text}x");
    let out = rewrite(&format!("X: int\n\"\"\"\n{wider}\n\"\"\"\n"));

    assert_eq!(
      out,
      format!("X: int\n\"\"\"{wider}\n\"\"\"\n"),
      "one column more closes on its own line"
    );
  }

  #[test]
  fn an_entry_exactly_as_wide_as_a_line_keeps_its_continuation_lines() {
    // `        a (str): ` takes 17 columns; the words fill the line to exactly its width.
    let words = format!("{} {}", "y".repeat(50), "z".repeat(LINE_WIDTH - 17 - 51));

    let stub = [
      "def f(a: str) -> None:\n    \"\"\"\n    S.\n\n    Args:\n",
      &format!("        a: {words}\n"),
      "            one\n            two\n    \"\"\"\n",
    ]
    .concat();

    let out = rewrite(&stub);

    let entry = format!("        a (str): {words}");
    assert_eq!(width(&entry), LINE_WIDTH);

    assert!(
      out.contains(&format!("{entry}\n            one\n            two\n")),
      "{out}"
    );
  }

  #[test]
  fn a_word_wider_than_a_line_gets_a_line_of_its_own_and_no_line_is_blank() {
    let long = "w".repeat(LINE_WIDTH + 10);
    let stub = format!("def f(a: str) -> None:\n    \"\"\"\n    S.\n\n    Args:\n        a: {long} tail\n    \"\"\"\n");
    let out = rewrite(&stub);

    assert!(
      out.contains(&format!("        a (str):\n            {long}\n            tail\n")),
      "{out}"
    );

    let body: Vec<&str> = out.lines().collect();

    assert!(
      body.iter().all(|line| line.is_empty() || !line.trim().is_empty()),
      "a whitespace-only line: {out}"
    );
  }

  mod properties {
    use proptest::prelude::*;

    use super::*;

    /// A docstring body of a summary and one documented argument, both made of the given words.
    fn stub(summary: &[String], description: &[String]) -> String {
      let description = description.join(" ");

      format!(
        concat!(
          "def f(value: dict[str, int] | None = None) -> list[str]:\n",
          "    \"\"\"\n    {}\n\n    Args:\n        value: {}\n\n    Returns:\n        {}\n    \"\"\"\n",
        ),
        summary.join(" "),
        description,
        description,
      )
    }

    proptest! {
      #[test]
      fn rewriting_keeps_every_word_in_order_within_the_line_width(
        summary in prop::collection::vec("[a-z]{1,12}", 1..40),
        description in prop::collection::vec("[a-z]{1,12}", 1..60),
      ) {
        let out = rewrite(&stub(&summary, &description));

        prop_assert!(out.lines().all(|line| width(line) <= LINE_WIDTH), "{}", out);
        let words: Vec<&str> = out.split_whitespace().collect();
        let expected: Vec<String> = summary.iter().chain(&description).chain(&description).cloned().collect();
        let mut wanted = expected.iter().peekable();
        for word in &words {
          let word = word.trim_start_matches("\"\"\"").trim_end_matches("\"\"\"");
          if wanted.peek().is_some_and(|next| next.as_str() == word) {
            wanted.next();
          }
        }
        prop_assert!(wanted.peek().is_none(), "words lost or reordered: {}", out);
      }

      #[test]
      fn every_entry_takes_the_signatures_types(
        summary in prop::collection::vec("[a-z]{1,12}", 1..40),
        description in prop::collection::vec("[a-z]{1,12}", 1..60),
      ) {
        let out = rewrite(&stub(&summary, &description));

        prop_assert!(out.contains("        value (dict[str, int] | None): "), "{}", out);
        prop_assert!(out.contains("        list[str]: "), "{}", out);
      }
    }
  }
}
