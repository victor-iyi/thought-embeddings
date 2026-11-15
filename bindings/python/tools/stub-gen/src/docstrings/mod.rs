//! Rewrites the docstrings `pyo3-introspection` emits into the package's Google style.
//!
//! The summary goes on the opening `"""` line (a summary-only docstring closes on it too), every `Args:` entry reads
//! `name (Type): ...` and the `Returns:` section opens with `Type: ...`. Types come from the signature the docstring
//! belongs to, so the documentation cannot drift from the code; an `Args:` entry naming no parameter is an error.

mod signature;
#[cfg(test)]
mod tests;

use anyhow::{Context, Result, bail};

use signature::{Signature, parse_signature, signature_end};

/// The package's ruff `line-length`; a paragraph that grows past it is re-wrapped.
const LINE_WIDTH: usize = 120;

/// Indent of an `Args:` entry or `Returns:` text below its section header.
const ENTRY: &str = "    ";

/// Indent of an `Args:` entry's continuation lines.
const CONTINUATION: &str = "        ";

/// Rewrites every docstring in `stub`; a docstring right after a `def` takes its types from that signature.
///
/// Lines other than signatures and docstrings pass through unchanged, and a trailing newline is kept. Any line
/// between a `def` and a docstring (a class header, a blank line) means the docstring belongs to something else, so
/// it gets no types.
///
/// `stub` is a whole `.pyi` file as `pyo3-introspection` wrote it, with docstrings opening and closing on lines of
/// their own.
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

/// The docstring `body` (lines without `indent`) as Google-style lines, quotes included.
///
/// Leading and trailing blank lines are dropped; a one-line body that fits [`LINE_WIDTH`] with its quotes closes on
/// its own line, and an empty one becomes `""""""`. `indent` is put back on every non-empty output line.
///
/// `signature` is the `def` the docstring belongs to, or `None` for a module, class or constant docstring.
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
/// An entry whose name already carries `(...)` is kept as the author wrote it. `entry` holds the lines without
/// `indent`: the first indented by [`ENTRY`], the rest by [`CONTINUATION`].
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
/// Text that already opens with `Type:` is kept as written. `section` holds the lines without `indent`, each
/// indented by [`ENTRY`].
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
/// `paragraph` holds the original lines without `indent`; only the lines after the first are read. `first_prefix`
/// is the start of `first` that is not words: indentation, quotes or a `name (Type):` label.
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
fn width(line: &str) -> usize {
  line.chars().count()
}
