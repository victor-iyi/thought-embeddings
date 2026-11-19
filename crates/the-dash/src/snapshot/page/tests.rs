//! The document builder's small parts: stylesheets inlined, imports named by module, addresses escaped, base 64.

use super::{base64, data_block, inline_stylesheets, rewrite_imports};
use crate::assets;
use crate::snapshot::SnapshotError;

#[test]
fn a_relative_import_is_named_by_its_module_from_the_importing_folder() {
  let source = "import { a } from './api.js';\nimport { b } from '../parts/dom.js';\nimport c from 'elsewhere';\n";

  assert_eq!(
    rewrite_imports("views/now.js", source),
    "import { a } from 'the-snapshot/views/api.js';\nimport { b } from 'the-snapshot/parts/dom.js';\nimport c from 'elsewhere';\n",
    "a bare name stays as it is and a relative one is resolved"
  );
}

#[test]
fn a_template_import_is_resolved_up_to_its_first_substitution() {
  let source = "const module = await import(`./views/${view}.js`);";

  assert_eq!(
    rewrite_imports("app.js", source),
    "const module = await import(`the-snapshot/views/${view}.js`);"
  );
}

#[test]
fn a_nested_module_resolves_against_its_own_folder() {
  let source = "import { copyable } from '../common.js';\nimport { panel } from './data.js';";

  assert_eq!(
    rewrite_imports("views/run/checkpoints.js", source),
    "import { copyable } from 'the-snapshot/views/common.js';\nimport { panel } from 'the-snapshot/views/run/data.js';"
  );
}

#[test]
fn base64_matches_the_standard_encoding_with_padding() {
  assert_eq!(base64(b""), "");
  assert_eq!(base64(b"f"), "Zg==");
  assert_eq!(base64(b"fo"), "Zm8=");
  assert_eq!(base64(b"foo"), "Zm9v");
  assert_eq!(base64(b"foobar"), "Zm9vYmFy");
}

#[test]
fn an_address_inside_the_data_is_written_escaped_and_reads_back_unchanged() -> Result<(), Box<dyn std::error::Error>> {
  let data = serde_json::json!({ "endpoint": "https://example.org/x", "close": "</script>" });
  let block = data_block(&data)?;

  assert!(!block.contains("://"), "the document names no address: {block}");
  assert!(
    !block.contains("</script>\""),
    "the data never closes its own element early"
  );

  let inner = block
    .split_once('>')
    .and_then(|(_, rest)| rest.strip_suffix("</script>"))
    .ok_or("the block is one element")?;

  assert_eq!(serde_json::from_str::<serde_json::Value>(inner)?, data);

  Ok(())
}

#[test]
fn every_stylesheet_link_becomes_its_file_in_place_and_in_order() -> Result<(), Box<dyn std::error::Error>> {
  let index = "<head>\n<link rel=\"stylesheet\" href=\"assets/styles/tokens.css\">\n<link rel=\"stylesheet\" href=\"assets/styles/pages.css\">\n<title>t</title>\n</head>";
  let page = inline_stylesheets(index)?;
  let tokens = std::str::from_utf8(assets::STYLES_TOKENS_CSS)?;
  let pages = std::str::from_utf8(assets::STYLES_PAGES_CSS)?;

  assert_eq!(
    page,
    format!("<head>\n<style>{tokens}</style>\n<style>{pages}</style>\n<title>t</title>\n</head>")
  );

  Ok(())
}

#[test]
fn a_link_to_a_stylesheet_that_is_not_embedded_is_refused_by_name() {
  for (index, named) in [
    ("<link rel=\"stylesheet\" href=\"assets/missing.css\">", "missing.css"),
    ("<link rel=\"stylesheet\" href=\"assets/app.js\">", "app.js"),
  ] {
    let refused = inline_stylesheets(index);

    assert!(
      matches!(&refused, Err(SnapshotError::Stylesheet(path)) if path == named),
      "{index}: {refused:?}"
    );
  }
}

#[test]
fn a_link_left_in_any_other_form_is_refused() {
  for index in [
    "<link rel=\"stylesheet\" href=\"https:x/a.css\">",
    "<link rel=\"icon\" href=\"assets/x.png\">",
    "<link rel=\"stylesheet\" href=\"assets/tokens.css",
  ] {
    assert!(
      matches!(inline_stylesheets(index), Err(SnapshotError::Page(_))),
      "{index} would be fetched, so it is refused"
    );
  }
}
