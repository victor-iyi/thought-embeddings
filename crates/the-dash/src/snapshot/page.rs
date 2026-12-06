//! The snapshot's one document: the dashboard's own page with its styles and scripts inlined, its modules carried as
//! data addresses an import map names, and the answers of the API in one JSON block.

use serde::Serialize;
use serde_json::Value;

use super::SnapshotError;
use crate::assets;

/// What a module of the snapshot is imported as: the bare name its import map entry holds.
const MODULE_PREFIX: &str = "the-snapshot/";

/// The `id` of the block that holds the answers.
pub(super) const DATA_ID: &str = "the-snapshot";

/// The folder `index.html` links its stylesheets from.
const STYLE_FOLDER: &str = "assets/";
/// The charting library, a classic script.
const SCRIPT_UPLOT: &str = "<script src=\"assets/vendor/uPlot.iife.min.js\"></script>";
/// The page's entry module.
const SCRIPT_APP: &str = "<script type=\"module\" src=\"assets/app.js\"></script>";
/// The meta tag the server writes its control token into; a snapshot leaves it empty.
const CONTROL_META: &str = "content=\"__THE_CONTROL_TOKEN__\"";

/// The document: `index.html` with each of its files inlined and `data` (the answers) in a JSON block.
///
/// # Errors
///
/// [`SnapshotError::Page`] when `index.html` no longer holds a tag this replaces, or an inlined file holds text that
/// would end its element early; [`SnapshotError::Stylesheet`] when it links a stylesheet that is not embedded;
/// [`SnapshotError::Json`] when `data` does not serialise.
pub(super) fn build(data: &impl Serialize) -> Result<String, SnapshotError> {
  let index = inline_stylesheets(&text(assets::INDEX_HTML)?)?;
  let uplot = inline(&strip_banner(assets::VENDOR_UPLOT_IIFE_MIN_JS), "</script")?;

  let modules = import_map();
  let block = data_block(data)?;
  let entry = format!(
    "<script type=\"importmap\">{modules}</script>\n    {block}\n    <script type=\"module\">import '{MODULE_PREFIX}app.js';</script>"
  );

  let page = replace_once(&index, SCRIPT_UPLOT, &format!("<script>{uplot}</script>"))?;
  let page = replace_once(&page, SCRIPT_APP, &entry)?;

  // The token is empty, so the page holds no way to control a run.
  replace_once(&page, CONTROL_META, "content=\"\"")
}

/// `index` with each `<link rel="stylesheet" href="assets/NAME">` replaced, in place, by a `<style>` holding that
/// embedded file, so the cascade keeps the order the links give it.
///
/// # Errors
///
/// [`SnapshotError::Stylesheet`] when a link names a file that is not an embedded `.css` asset;
/// [`SnapshotError::Page`] when a link is not closed, a stylesheet holds `</style`, or any `<link` is left that this
/// does not inline (it would be fetched).
fn inline_stylesheets(index: &str) -> Result<String, SnapshotError> {
  let mut out = String::with_capacity(index.len() + 64 * 1024);
  let mut rest = index;

  for path in assets::stylesheets(index, STYLE_FOLDER) {
    let bytes = stylesheet(path).ok_or_else(|| SnapshotError::Stylesheet(path.to_owned()))?;
    let link = format!("{}{STYLE_FOLDER}{path}\">", assets::STYLESHEET_LINK);
    let at = rest
      .find(&link)
      .ok_or_else(|| SnapshotError::Page(format!("the link to `{path}` of `index.html` is not closed")))?;

    out.push_str(&rest[..at]);
    out.push_str("<style>");
    out.push_str(&inline(&text(bytes)?, "</style")?);
    out.push_str("</style>");
    rest = &rest[at + link.len()..];
  }

  out.push_str(rest);

  if out.contains("<link") {
    return Err(SnapshotError::Page(
      "`index.html` holds a link a snapshot cannot inline".to_owned(),
    ));
  }

  Ok(out)
}

/// The bytes of the embedded stylesheet at `path` under `assets/`, if there is one.
fn stylesheet(path: &str) -> Option<&'static [u8]> {
  let css = std::path::Path::new(path)
    .extension()
    .is_some_and(|extension| extension == "css");

  if !css {
    return None;
  }

  assets::FILES
    .iter()
    .find(|(name, _)| *name == path)
    .map(|(_, bytes)| *bytes)
}

/// `bytes` as text.
fn text(bytes: &[u8]) -> Result<String, SnapshotError> {
  String::from_utf8(bytes.to_vec()).map_err(|_| SnapshotError::Page("an embedded file is not UTF-8".to_owned()))
}

/// `source` as inline text, refusing one that holds `closing`, which would end its element early.
fn inline(source: &str, closing: &str) -> Result<String, SnapshotError> {
  if source.to_ascii_lowercase().contains(closing) {
    return Err(SnapshotError::Page(format!("an inlined file holds `{closing}`")));
  }

  Ok(source.to_owned())
}

/// The library's source without its leading banner comment, which names the project's address.
fn strip_banner(bytes: &[u8]) -> String {
  let source = String::from_utf8_lossy(bytes);

  match source.strip_prefix("/*!").and_then(|rest| rest.split_once("*/")) {
    Some((_, rest)) => rest.trim_start().to_owned(),
    None => source.into_owned(),
  }
}

/// `text` with the one `needle` replaced.
///
/// # Errors
///
/// [`SnapshotError::Page`] when `needle` is not there exactly once.
fn replace_once(text: &str, needle: &str, with: &str) -> Result<String, SnapshotError> {
  if text.matches(needle).count() != 1 {
    return Err(SnapshotError::Page(format!(
      "`index.html` no longer holds `{needle}` once"
    )));
  }

  Ok(text.replacen(needle, with, 1))
}

/// Whether the embedded file at `path` is one of the page's own modules (the vendored library is a classic script).
pub(super) fn is_module(path: &str) -> bool {
  std::path::Path::new(path)
    .extension()
    .is_some_and(|extension| extension == "js")
    && !path.starts_with("vendor/")
}

/// The import map: each module of the page by its bare name, as a data address of its rewritten source.
fn import_map() -> String {
  let imports: serde_json::Map<String, Value> = assets::FILES
    .iter()
    .filter(|(path, _)| is_module(path))
    .map(|(path, bytes)| {
      // The name a browser's tools show for the module, in place of its data address.
      let source = format!(
        "{}\n//# sourceURL={MODULE_PREFIX}{path}\n",
        rewrite_imports(path, &String::from_utf8_lossy(bytes))
      );
      let address = format!("data:text/javascript;base64,{}", base64(source.as_bytes()));

      (format!("{MODULE_PREFIX}{path}"), Value::String(address))
    })
    .collect();

  serde_json::json!({ "imports": imports }).to_string()
}

/// The answers as a JSON block no browser runs.
///
/// Note:
///   `<` is written as `\u003c` so the data can never close its element, and an address inside a string (`://`)
///   is written with escaped slashes, so the document names no address anywhere; both read back unchanged.
///
/// # Errors
///
/// [`SnapshotError::Json`] when `data` does not serialise.
fn data_block(data: &impl Serialize) -> Result<String, SnapshotError> {
  let json = serde_json::to_string(data).map_err(SnapshotError::Json)?;
  let safe = json.replace('<', "\\u003c").replace("://", ":\\/\\/");

  Ok(format!(
    "<script type=\"application/json\" id=\"{DATA_ID}\">{safe}</script>"
  ))
}

/// `source` of the module at `path` (under `assets/`) with every relative import named by its bare module name.
///
/// A literal after `from`, `import(` or a bare `import` that starts with `./` or `../` is resolved against the
/// module's own folder; a template literal is resolved up to its first `${`, which is the part that is fixed.
pub(super) fn rewrite_imports(path: &str, source: &str) -> String {
  let parts: Vec<&str> = path.split('/').collect();
  let folder = &parts[..parts.len() - 1];
  let mut out = String::with_capacity(source.len() + 256);
  let mut rest = source;

  while let Some((before, quote, after)) = next_specifier(rest) {
    out.push_str(before);
    out.push(quote);

    let end = if quote == '`' {
      after.find("${").or_else(|| after.find('`'))
    } else {
      after.find(quote)
    }
    .unwrap_or(after.len());
    let literal = &after[..end];

    if literal.starts_with("./") || literal.starts_with("../") {
      out.push_str(MODULE_PREFIX);
      out.push_str(&resolve(folder, literal));
    } else {
      out.push_str(literal);
    }

    rest = &after[end..];
  }

  out.push_str(rest);

  out
}

/// The next place an import names its module: the text before the opening quote (the opener included), the quote,
/// and the text after it.
fn next_specifier(text: &str) -> Option<(&str, char, &str)> {
  let mut earliest: Option<usize> = None;

  for opener in ["from ", "import(", "import "] {
    let mut from = 0;

    while let Some(found) = text[from..].find(opener) {
      let at = from + found + opener.len();

      if text[at..].starts_with(['\'', '"', '`']) {
        earliest = Some(earliest.map_or(at, |best| best.min(at)));
        break;
      }

      from = at;
    }
  }

  let at = earliest?;
  let quote = text[at..].chars().next()?;

  Some((&text[..at], quote, &text[at + quote.len_utf8()..]))
}

/// `relative` resolved against `folder` (the importing module's folders, without its file name).
fn resolve(folder: &[&str], relative: &str) -> String {
  let mut parts: Vec<&str> = folder.to_vec();

  for part in relative.split('/') {
    match part {
      "" | "." => {}
      ".." => {
        parts.pop();
      }
      other => parts.push(other),
    }
  }

  let mut joined = parts.join("/");

  if relative.ends_with('/') {
    joined.push('/');
  }

  joined
}

/// `bytes` in base 64 with padding.
fn base64(bytes: &[u8]) -> String {
  const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);

  for chunk in bytes.chunks(3) {
    let group = u32::from(chunk[0]) << 16
      | u32::from(chunk.get(1).copied().unwrap_or(0)) << 8
      | u32::from(chunk.get(2).copied().unwrap_or(0));

    for (index, shift) in [18, 12, 6, 0].into_iter().enumerate() {
      if index <= chunk.len() {
        out.push(char::from(ALPHABET[(group >> shift & 0x3F) as usize]));
      } else {
        out.push('=');
      }
    }
  }

  out
}

#[cfg(test)]
mod tests;
