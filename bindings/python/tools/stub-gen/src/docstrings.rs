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
  name: String,
  parameters: HashMap<String, String>,
  returns: Option<String>,
}

/// Rewrites every docstring in `stub`; a docstring right after a `def` takes its types from that signature.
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

/// Splits `text` at the commas outside brackets and quotes.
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
fn clean_type(annotation: &str) -> String {
  let annotation = annotation.trim();
  let unquoted = ['"', '\'']
    .iter()
    .find_map(|&q| annotation.strip_prefix(q).and_then(|inner| inner.strip_suffix(q)))
    .unwrap_or(annotation);

  unquoted.replace("typing.", "")
}

/// The docstring `body` (lines without `indent`) as Google-style lines, quotes included.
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
/// `first_prefix` opens the first line, `rest_prefix` every other one.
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
  // The opening quotes take the first word directly; every other word follows a space.
  let mut bare = current.ends_with("\"\"\"");
  for word in words {
    if !bare && width(&current) + 1 + width(word) > LINE_WIDTH && current.len() > rest_prefix.len() {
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
fn width(line: &str) -> usize {
  line.chars().count()
}

#[cfg(test)]
mod tests {
  use super::*;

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
    let stub = concat!(
      "def f(a: str | PathLike[str], /, b: \"typing.Literal['x', 'y']\" = 'x', *, c: int | None = None) -> 'dict[str, object]':\n",
      "    \"\"\"\n    Summary.\n\n    Args:\n        a: First.\n        b: Second,\n            continued.\n        c: Third.\n\n",
      "    Returns:\n        The record.\n    \"\"\"\n",
    );
    assert_eq!(
      rewrite(stub),
      concat!(
        "def f(a: str | PathLike[str], /, b: \"typing.Literal['x', 'y']\" = 'x', *, c: int | None = None) -> 'dict[str, object]':\n",
        "    \"\"\"Summary.\n\n    Args:\n        a (str | PathLike[str]): First.\n        b (Literal['x', 'y']): Second,\n",
        "            continued.\n        c (int | None): Third.\n\n    Returns:\n        dict[str, object]: The record.\n    \"\"\"\n",
      )
    );
  }

  #[test]
  fn a_multi_line_signature_is_read_whole() {
    let stub = "def f(\n    self, /, key: str, force: bool = False\n) -> bool:\n    \"\"\"\n    S.\n\n    Args:\n        force: F.\n    \"\"\"\n";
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
  fn a_class_docstring_is_not_given_the_previous_functions_types() {
    let stub = "def f(a: str) -> None: ...\n\nclass C:\n    \"\"\"\n    S.\n    \"\"\"\n";
    assert_eq!(
      rewrite(stub),
      "def f(a: str) -> None: ...\n\nclass C:\n    \"\"\"S.\"\"\"\n"
    );
  }
}
