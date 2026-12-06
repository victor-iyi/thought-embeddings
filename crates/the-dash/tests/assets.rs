//! Every embedded asset is listed, served with its `ETag`, the page and the kit link the same stylesheets in the same
//! order, the page names no external URL, and the score bar has words for every tag Verdict writes.

#![expect(
  clippy::expect_used,
  reason = "a test helper panics with its reason, as the test it serves does"
)]

mod support;

use std::path::{Path, PathBuf};

use support::{Checked, get, options, serve};
use the_dash::assets::stylesheets;
use the_store::Store;
use the_verdict::{FitBasis, FloorSpec, GallerySpec, ModelFit, ProbeTarget, SignatureKind, WordFloor};

/// The folder of the dashboard's assets.
fn assets_dir() -> PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR")).join("assets")
}

/// Every file under `dir`, as paths relative to it with `/` between parts, sorted. Hidden files (a name starting with
/// a dot, such as a file manager's index) are never assets and are left out.
fn files_under(dir: &Path) -> Vec<String> {
  let mut found = Vec::new();
  let mut pending = vec![dir.to_path_buf()];

  while let Some(folder) = pending.pop() {
    let entries = std::fs::read_dir(&folder).unwrap_or_else(|error| panic!("{} reads: {error}", folder.display()));

    for entry in entries {
      let path = entry.expect("a folder entry reads").path();
      let hidden = path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with('.'));

      if hidden {
        continue;
      }

      if path.is_dir() {
        pending.push(path);
      } else {
        let relative = path.strip_prefix(dir).expect("under the folder");
        let parts: Vec<String> = relative
          .components()
          .map(|part| part.as_os_str().to_string_lossy().into_owned())
          .collect();
        found.push(parts.join("/"));
      }
    }
  }

  found.sort();

  found
}

/// The paths of the embedded table, sorted.
fn embedded() -> Vec<String> {
  let mut paths: Vec<String> = the_dash::assets::FILES
    .iter()
    .map(|(path, _)| (*path).to_owned())
    .collect();

  paths.sort();

  paths
}

#[test]
fn every_embedded_asset_is_listed() -> Checked {
  let on_disk = files_under(&assets_dir());
  let listed = embedded();

  assert_eq!(on_disk, listed, "the files under assets/ and the embedded table");

  let scratch = tempfile::tempdir()?;
  let store = Store::open(scratch.path())?;
  let (dashboard, address) = serve(&store, &options())?;

  for path in &listed {
    let reply = get(&address, &format!("/assets/{path}"))?;
    assert_eq!(reply.status, 200, "{path} is served");

    let etag = reply.header("etag").unwrap_or_else(|| panic!("{path} has an ETag"));
    assert_eq!(
      etag,
      format!("\"{}\"", blake3::hash(&reply.body).to_hex()),
      "{path}'s ETag is the BLAKE3 of what is served"
    );
    assert!(
      reply
        .header("cache-control")
        .is_some_and(|value| value.contains("no-cache")),
      "{path} is served with no-cache"
    );

    // A page gets the control token in place of its placeholder; every other file is served byte for byte.
    let page = Path::new(path)
      .extension()
      .is_some_and(|extension| extension.eq_ignore_ascii_case("html"));

    if !page {
      assert_eq!(
        reply.body,
        std::fs::read(assets_dir().join(path))?,
        "{path} is served as it is on disk"
      );
    }
  }

  for address_with_mode in ["/?mode=development", "/assets/kit.html?mode=development"] {
    let reply = get(&address, address_with_mode)?;
    assert_eq!(
      reply.status, 200,
      "{address_with_mode} is served: a refusal then throws"
    );
  }

  let page = get(&address, "/")?;
  assert_eq!(page.status, 200, "the page is served at /");
  assert!(page.header("etag").is_some(), "the page has an ETag");
  assert!(
    !page.text().contains("__THE_CONTROL_TOKEN__"),
    "the page carries the control token, not its placeholder"
  );
  assert!(
    page.text().contains("name=\"the-control\""),
    "the page holds the control token's meta element"
  );

  dashboard.stop()?;

  Ok(())
}

/// `text` with its comments removed: `<!-- -->` in a page, `/* */` blocks, and `//` to the end of a line where the
/// `//` does not follow a colon (so the `//` of an address in a string is kept and found).
fn without_comments(text: &str) -> String {
  let mut rest = text;
  let mut kept = String::with_capacity(text.len());

  loop {
    let html = rest.find("<!--").map(|at| (at, "<!--", "-->"));
    let block = rest.find("/*").map(|at| (at, "/*", "*/"));
    let line = rest
      .match_indices("//")
      .find(|(at, _)| !rest[..*at].ends_with(':'))
      .map(|(at, _)| (at, "//", "\n"));

    let Some((at, open, close)) = [html, block, line].into_iter().flatten().min_by_key(|(at, _, _)| *at) else {
      kept.push_str(rest);
      break;
    };

    kept.push_str(&rest[..at]);
    let after = &rest[at + open.len()..];

    match after.find(close) {
      Some(end) => rest = &after[end + close.len()..],
      None => break,
    }

    if close == "\n" {
      kept.push('\n');
    }
  }

  kept
}

#[test]
fn the_page_names_no_external_url() {
  let dir = assets_dir();
  let mut found = Vec::new();

  for path in files_under(&dir) {
    // The vendored files' record names where the library comes from; nothing reads it as an address.
    if path == "vendor/VENDOR.md" {
      continue;
    }

    let bytes = std::fs::read(dir.join(&path)).expect("an asset reads");
    let text = String::from_utf8_lossy(&bytes);
    let code = without_comments(&text);

    // An address with a scheme counts outside comments; one without (`//host/...` in an attribute or a stylesheet's
    // `url()`) counts anywhere, since the comment filter would take its `//` for a comment.
    let searches = [
      (code.as_str(), ["http://", "https://"].as_slice()),
      (&*text, ["=\"//", "='//", "url(//", "url('//", "url(\"//"].as_slice()),
    ];

    for (haystack, markers) in searches {
      for marker in markers {
        if let Some(at) = haystack.find(marker) {
          let end = (at + 60).min(haystack.len());
          found.push(format!("{path}: {}", haystack[at..end].replace('\n', " ")));
        }
      }
    }
  }

  assert!(
    found.is_empty(),
    "external addresses in the assets:\n{}",
    found.join("\n")
  );
}

#[test]
fn the_page_and_the_kit_link_every_stylesheet_in_the_same_order() -> Checked {
  let index = std::str::from_utf8(the_dash::assets::INDEX_HTML)?;
  let kit = std::str::from_utf8(the_dash::assets::KIT_HTML)?;
  let linked = stylesheets(index, "assets/");

  assert_eq!(
    linked,
    stylesheets(kit, ""),
    "the kit links what the page links, in its order"
  );

  // Every stylesheet the binary embeds is linked once, so none is shipped without being applied.
  let mut embedded: Vec<&str> = the_dash::assets::FILES
    .iter()
    .filter(|(path, _)| Path::new(path).extension().is_some_and(|extension| extension == "css"))
    .map(|(path, _)| *path)
    .collect();
  let mut sorted = linked.clone();

  embedded.sort_unstable();
  sorted.sort_unstable();
  sorted.dedup();

  assert_eq!(sorted.len(), linked.len(), "no stylesheet is linked twice: {linked:?}");
  assert_eq!(sorted, embedded, "the linked stylesheets are the embedded ones");

  Ok(())
}

#[test]
fn the_comment_filter_keeps_what_it_must() {
  assert_eq!(without_comments("a /* https://x */ b"), "a  b");
  assert_eq!(without_comments("a // https://x\nb"), "a \nb");
  assert_eq!(without_comments("<!-- https://x -->b"), "b");
  assert!(
    without_comments("fetch('https://x')").contains("https://"),
    "an address in a string is kept"
  );
}

/// The position of each variant in its enum's list below. The matches have no wildcard, so a new variant stops this
/// file compiling until it is ranked, and the test then fails until it is listed.
fn rank(value: &Tagged) -> usize {
  match value {
    Tagged::Floor(floor) => match floor {
      FloorSpec::Length { .. } => 0,
      FloorSpec::Position => 1,
      FloorSpec::Signature { .. } => 2,
      FloorSpec::Features { .. } => 3,
      FloorSpec::FeaturesToText { .. } => 4,
      FloorSpec::Word { .. } => 5,
    },
    Tagged::Signature(kind) => match kind {
      SignatureKind::Total => 0,
      SignatureKind::Multiset => 1,
      SignatureKind::Profile => 2,
    },
    Tagged::Gallery(gallery) => match gallery {
      GallerySpec::CrossReader => 0,
      GallerySpec::CrossReaderLengthBand { .. } => 1,
      GallerySpec::Text => 2,
      GallerySpec::TextLengthBand { .. } => 3,
      GallerySpec::Vocab { .. } => 4,
    },
    Tagged::Model(model) => match model {
      ModelFit::Undeclared => 0,
      ModelFit::Declared { .. } => 1,
    },
    Tagged::Fit(fit) => match fit {
      FitBasis::None => 0,
      FitBasis::TrainSplit { .. } => 1,
      FitBasis::Enrollment { .. } => 2,
    },
  }
}

/// A value of one of the Verdict enums the score bar puts into words.
#[derive(Debug)]
enum Tagged {
  /// A floor.
  Floor(FloorSpec),
  /// A piece signature's kind.
  Signature(SignatureKind),
  /// A gallery.
  Gallery(GallerySpec),
  /// What the model was trained on.
  Model(ModelFit),
  /// What was fitted before scoring.
  Fit(FitBasis),
}

impl Tagged {
  /// The serde tag Verdict writes for this value, as the page reads it.
  fn tag(&self) -> String {
    let (value, field) = match self {
      Self::Floor(floor) => (serde_json::to_value(floor), Some("floor")),
      Self::Signature(kind) => (serde_json::to_value(kind), None),
      Self::Gallery(gallery) => (serde_json::to_value(gallery), Some("kind")),
      Self::Model(model) => (serde_json::to_value(model), Some("kind")),
      Self::Fit(fit) => (serde_json::to_value(fit), Some("kind")),
    };
    let value = value.expect("a Verdict value serialises");
    let tag = field.map_or(&value, |field| &value[field]);

    tag
      .as_str()
      .unwrap_or_else(|| panic!("{self:?} has a string tag"))
      .to_owned()
  }
}

#[test]
fn every_tag_verdict_writes_for_a_floor_gallery_or_fit_has_its_words_in_the_score_bar() {
  let lists: [Vec<Tagged>; 5] = [
    vec![
      Tagged::Floor(FloorSpec::Length { tol: 0 }),
      Tagged::Floor(FloorSpec::Position),
      Tagged::Floor(FloorSpec::Signature {
        kind: SignatureKind::Total,
      }),
      Tagged::Floor(FloorSpec::Features { name: String::new() }),
      Tagged::Floor(FloorSpec::FeaturesToText {
        name: String::new(),
        ridge: 0,
      }),
      Tagged::Floor(FloorSpec::Word {
        word: WordFloor::Frequency,
      }),
    ],
    SignatureKind::ALL.into_iter().map(Tagged::Signature).collect(),
    vec![
      Tagged::Gallery(GallerySpec::CrossReader),
      Tagged::Gallery(GallerySpec::CrossReaderLengthBand { tol: 0 }),
      Tagged::Gallery(GallerySpec::Text),
      Tagged::Gallery(GallerySpec::TextLengthBand { tol: 0 }),
      Tagged::Gallery(GallerySpec::Vocab { top: 0 }),
    ],
    vec![
      Tagged::Model(ModelFit::Undeclared),
      Tagged::Model(ModelFit::Declared { trained_on: Vec::new() }),
    ],
    vec![
      Tagged::Fit(FitBasis::None),
      Tagged::Fit(FitBasis::TrainSplit { rows: 0 }),
      Tagged::Fit(FitBasis::Enrollment { calibration: 0 }),
    ],
  ];
  let source = std::fs::read_to_string(assets_dir().join("parts/words.js")).expect("the score bar's words read");

  for list in &lists {
    let ranks: Vec<usize> = list.iter().map(rank).collect();
    assert_eq!(
      ranks,
      (0..list.len()).collect::<Vec<_>>(),
      "every variant listed once, in order"
    );

    for value in list {
      let tag = value.tag();

      assert!(
        source.contains(&format!("case '{tag}':")),
        "parts/words.js has no `case '{tag}':` for {value:?}"
      );
    }
  }
}

#[test]
fn every_word_floor_verdict_writes_has_its_words_in_the_score_bar() {
  let source = std::fs::read_to_string(assets_dir().join("parts/words.js")).expect("the score bar's words read");

  for word in WordFloor::defaults() {
    let value = serde_json::to_value(word).expect("a word floor serialises");
    let tag = value.as_str().map_or_else(
      || {
        value
          .as_object()
          .and_then(|object| object.keys().next().cloned())
          .expect("a word floor has a tag")
      },
      str::to_owned,
    );

    assert!(
      source.contains(&format!("'{tag}'")) || source.contains(&format!("word?.{tag}")),
      "parts/words.js does not read the word floor `{tag}`"
    );
  }
}

#[test]
fn every_probe_target_the_lens_writes_has_its_words_in_the_report() {
  let source = std::fs::read_to_string(assets_dir().join("views/space/report.js")).expect("the report's words read");

  for target in ProbeTarget::ALL {
    let name = serde_json::to_value(target).expect("a probe target serialises");
    let name = name.as_str().expect("a probe target is a word");

    assert!(
      source.contains(&format!("\n  {name}: '")),
      "views/space/report.js has no words for the probe target `{name}`"
    );
  }
}
