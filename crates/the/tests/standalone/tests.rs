//! The guard's own tests: what it refuses and accepts, in text, paths and every binary form it reads, with the
//! fixture writers they need.

use std::path::{Path, PathBuf};

use the::adapter::mat::testing::{WriteOptions, compressed_element, write_mat};
use the::adapter::mat::{ByteOrder, Char, DataType, Dims, Value};
use the::adapter::mat73::testing::{WriteOptions as Mat73Options, write_mat73};
use the::formats::onnx::Builder;
use the::formats::{Dtype, TensorView, bpk};
use the::verdict::NpzWriter;

use super::{
  CLAUDE_MD, CLOSING, FileScan, Finding, GENERIC_ONLY, GROUPS, Kind, LEDGER_GROWTH, MISSING_RULE, REFUSED,
  SURNAME_AROUND, Source, TestResult, files, hits, ledger_problem, mask, report, scan_file, scan_workspace, shown_path,
};

/// The name, built from [`GROUPS`].
fn name() -> String {
  String::from_utf8_lossy(&REFUSED.name).into_owned()
}

/// The name with its first letter in upper case.
fn capitalised() -> String {
  let name = name();
  let (first, rest) = name.split_at(1);

  first.to_ascii_uppercase() + rest
}

/// The phrase at 1-based `place` of [`GROUPS`], its words joined by one space.
fn phrase(place: usize) -> String {
  GROUPS[place - 1].replace('0', " ")
}

/// The kinds of the hits in `text`.
fn kinds(text: &[u8]) -> Vec<Kind> {
  hits(text).into_iter().map(|hit| hit.kind).collect()
}

/// `text` masked, for an assertion message that must not hold what it tests.
fn masked(text: &str) -> String {
  String::from_utf8_lossy(&mask(text.as_bytes()))
    .escape_debug()
    .to_string()
}

/// Whether `scan` refused the name anywhere.
fn refused(scan: &FileScan) -> bool {
  scan.findings.iter().any(|finding| finding.kind == Kind::Name)
}

/// Whether `scan` refused the name in a string that `reader` decoded.
fn decoded_by(scan: &FileScan, reader: &'static str) -> bool {
  scan
    .findings
    .iter()
    .any(|finding| finding.kind == Kind::Name && finding.source == Source::Decoded(reader))
}

/// Writes `bytes` at `path` under `root`, making its folders.
fn write(root: &Path, path: &str, bytes: &[u8]) -> std::io::Result<()> {
  let full = root.join(path);
  if let Some(parent) = full.parent() {
    std::fs::create_dir_all(parent)?;
  }

  std::fs::write(full, bytes)
}

/// A scratch folder that is a git repository, with `ignore` as its `.gitignore`.
fn scratch_repository(ignore: &str) -> Result<tempfile::TempDir, Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let status = std::process::Command::new("git")
    .args(["init", "-q"])
    .current_dir(dir.path())
    .status()?;
  if !status.success() {
    return Err("git init failed".into());
  }

  write(dir.path(), ".gitignore", ignore.as_bytes())?;

  Ok(dir)
}

/// Bytes that look random and are the same on every run: a linear congruential sequence from `seed`.
fn noise(len: usize, seed: u64) -> Vec<u8> {
  let mut state = seed;

  (0..len)
    .map(|_| {
      state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);

      state.to_be_bytes()[0]
    })
    .collect()
}

// The CRC-32 and the zip writer are written by hand: a dev-dependency for either would move `Cargo.lock`, which this
// crate keeps unchanged for its tests.
/// The CRC-32 of `bytes`, as zip stores it.
fn crc32(bytes: &[u8]) -> u32 {
  let mut crc = u32::MAX;

  for &byte in bytes {
    crc ^= u32::from(byte);
    for _ in 0..8 {
      crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
    }
  }

  !crc
}

/// A zip archive of `(name, data in the archive, method, data once inflated)` members.
fn zip_archive(members: &[(&str, &[u8], u16, &[u8])]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  let mut bytes = Vec::new();
  let mut central = Vec::new();

  for &(name, data, method, plain) in members {
    let local = u32::try_from(bytes.len())?;

    // From the method to the extra field's length, both headers hold the same fields.
    let mut shared = method.to_le_bytes().to_vec();
    shared.extend([0; 4]);
    shared.extend(crc32(plain).to_le_bytes());
    shared.extend(u32::try_from(data.len())?.to_le_bytes());
    shared.extend(u32::try_from(plain.len())?.to_le_bytes());
    shared.extend(u16::try_from(name.len())?.to_le_bytes());
    shared.extend([0; 2]);

    bytes.extend(0x0403_4b50_u32.to_le_bytes());
    bytes.extend([20, 0, 0, 0]);
    bytes.extend(&shared);
    bytes.extend(name.bytes());
    bytes.extend(data);

    central.extend(0x0201_4b50_u32.to_le_bytes());
    central.extend([20, 0, 20, 0, 0, 0]);
    central.extend(&shared);
    central.extend([0; 10]);
    central.extend(local.to_le_bytes());
    central.extend(name.bytes());
  }

  let count = u16::try_from(members.len())?;
  let (central_len, central_at) = (u32::try_from(central.len())?, u32::try_from(bytes.len())?);
  bytes.extend(central);
  bytes.extend(0x0605_4b50_u32.to_le_bytes());
  bytes.extend([0; 4]);
  bytes.extend(count.to_le_bytes());
  bytes.extend(count.to_le_bytes());
  bytes.extend(central_len.to_le_bytes());
  bytes.extend(central_at.to_le_bytes());
  bytes.extend([0; 2]);

  Ok(bytes)
}

/// The data of the first member of a stored zip, found through its local header.
fn first_member(archive: &[u8]) -> Option<&[u8]> {
  let field = |at: usize, len: usize| -> Option<usize> {
    let mut wide = [0_u8; 8];
    wide[..len].copy_from_slice(archive.get(at..at + len)?);

    usize::try_from(u64::from_le_bytes(wide)).ok()
  };
  let start = 30 + field(26, 2)? + field(28, 2)?;

  archive.get(start..start + field(18, 4)?)
}

/// The `.npy` bytes of the one-dimensional string array `values`, written by the workspace's npz writer.
fn npy_strings(values: &[String]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  let mut writer = NpzWriter::new();
  writer.strings("values", values)?;
  let archive = writer.to_bytes()?;

  Ok(first_member(&archive).ok_or("the archive has no member")?.to_vec())
}

/// A one-member npz whose member `member.npy` holds `npy`, deflated by the MAT test writer's zlib stream.
fn deflated_npz(member: &str, npy: &[u8]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  zip_archive(&[(&format!("{member}.npy"), &deflate(npy)?, 8, npy)])
}

/// `plain` as a raw deflate stream, cut from the MAT test writer's zlib stream.
fn deflate(plain: &[u8]) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  let element = compressed_element(plain, ByteOrder::Little)?;

  // The element is an 8-byte tag and a zlib stream: a 2-byte header, the raw deflate stream, a 4-byte checksum.
  Ok(
    element
      .get(10..element.len() - 4)
      .ok_or("a zlib stream too short")?
      .to_vec(),
  )
}

/// A version 1 `.npy` of a one-element object array whose element is `value`, as numpy writes it: an `|O` header,
/// then a protocol 3 pickle of the list `[value]`.
fn object_npy(value: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  let mut header = "{'descr': '|O', 'fortran_order': False, 'shape': (1,), }".to_owned();
  while !(10 + header.len() + 1).is_multiple_of(64) {
    header.push(' ');
  }
  header.push('\n');

  let mut bytes = b"\x93NUMPY\x01\x00".to_vec();
  bytes.extend(u16::try_from(header.len())?.to_le_bytes());
  bytes.extend(header.bytes());

  // PROTO 3, EMPTY_LIST, BINPUT 0, BINUNICODE value, BINPUT 1, APPEND, STOP.
  bytes.extend([0x80, 3, b']', b'q', 0, b'X']);
  bytes.extend(u32::try_from(value.len())?.to_le_bytes());
  bytes.extend(value.bytes());
  bytes.extend([b'q', 1, b'a', b'.']);

  Ok(bytes)
}

/// A protocol 4 pickle of the dict `{'k': value}`, its value one `SHORT_BINUNICODE` string.
fn short_pickle(value: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  let mut frame = vec![b'}', 0x94, 0x8c, 1, b'k', 0x94, 0x8c, u8::try_from(value.len())?];
  frame.extend(value.bytes());
  frame.extend([0x94, b's', b'.']);

  let mut bytes = vec![0x80, 4, 0x95];
  bytes.extend(u64::try_from(frame.len())?.to_le_bytes());
  bytes.extend(frame);

  Ok(bytes)
}

/// A burnpack file with no tensors whose metadata maps `k` to `value`, its CBOR written by hand.
fn burnpack(value: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
  let text = |cbor: &mut Vec<u8>, text: &str| -> Result<(), Box<dyn std::error::Error>> {
    let len = u8::try_from(text.len())
      .ok()
      .filter(|&len| len < 24)
      .ok_or("a long CBOR text")?;
    cbor.push(0x60 | len);
    cbor.extend(text.bytes());

    Ok(())
  };

  let mut cbor = vec![0xa2];
  text(&mut cbor, "tensors")?;
  cbor.push(0xa0);
  text(&mut cbor, "metadata")?;
  cbor.push(0xa1);
  text(&mut cbor, "k")?;
  text(&mut cbor, value)?;

  let mut bytes = bpk::MAGIC.to_le_bytes().to_vec();
  bytes.extend(1_u16.to_le_bytes());
  bytes.extend(u32::try_from(cbor.len())?.to_le_bytes());
  bytes.extend(cbor);
  bytes.resize(bytes.len().next_multiple_of(256), 0);

  Ok(bytes)
}

/// The name is refused in upper, lower and mixed case, inside identifiers and CamelCase, and between NUL bytes.
#[test]
fn the_name_is_refused_in_every_case_inside_identifiers_and_between_nul_bytes() {
  let name = name();
  let mixed: String = name
    .chars()
    .enumerate()
    .map(|(place, letter)| {
      if place == 1 {
        letter.to_ascii_uppercase()
      } else {
        letter
      }
    })
    .collect();
  let cases = [
    name.clone(),
    name.to_ascii_uppercase(),
    capitalised(),
    mixed,
    format!("load{}Weights", capitalised()),
    format!("load_{name}_weights"),
    format!("x{}y", name.to_ascii_uppercase()),
    format!("\0{name}\0"),
  ];

  for case in &cases {
    assert_eq!(kinds(case.as_bytes()), [Kind::Name], "{}", masked(case));
  }
}

/// The ZuCo author whose surname holds the name is cited, in any case, and the name beside it is still refused.
#[test]
fn the_surname_that_holds_the_name_is_accepted() {
  let name = name();
  let (before, after) = SURNAME_AROUND.split_once('0').unwrap_or_default();
  let surname = format!("{}{name}{after}", capitalised_word(before));

  assert_eq!(kinds(surname.as_bytes()), [] as [Kind; 0]);
  assert_eq!(kinds(surname.to_ascii_uppercase().as_bytes()), [] as [Kind; 0]);
  assert_eq!(
    kinds(format!("by {surname}, N. and others").as_bytes()),
    [] as [Kind; 0]
  );

  assert_eq!(kinds(format!("{name} and {surname}").as_bytes()), [Kind::Name]);
}

/// `word` with its first letter in upper case.
fn capitalised_word(word: &str) -> String {
  let (first, rest) = word.split_at(1.min(word.len()));

  first.to_ascii_uppercase() + rest
}

/// The name spelled letter by letter, with any separator, is the last phrase.
#[test]
fn the_name_spelled_out_is_refused() {
  let letters: Vec<String> = name().chars().map(String::from).collect();

  for separator in [" ", ".", ". ", "-", "_", "\n", " / "] {
    let spelled = letters.join(separator);

    assert_eq!(
      kinds(spelled.as_bytes()),
      [Kind::Phrase(GROUPS.len())],
      "{}",
      masked(&spelled)
    );
    assert_eq!(
      kinds(spelled.to_ascii_uppercase().as_bytes()),
      [Kind::Phrase(GROUPS.len())]
    );
  }
}

/// This project's own wording that shares a word with a phrase is never refused.
#[test]
fn innocent_uses_of_common_words_are_not_refused() {
  let innocent = [
    "Only the streaming encoder and decoder are used: no legacy formats, array helpers or dictionary builder.",
    "The legacy typed-storage class torch pickles for a dtype.",
    "the package's Python project",
    "a Python function",
    "formerly",
    "the PyTorch reference",
    "a Python model",
    "a redesign, the dissertation, the Python used in CI, Python numbers, a drive id, the extractor",
    "the reference implementation",
  ];

  for text in innocent {
    assert!(hits(text.as_bytes()).is_empty(), "{text}");
  }
}

/// Every phrase is refused however its words are separated: a line wrap with comment markers, hyphens, underscores.
#[test]
fn a_phrase_is_refused_across_a_line_wrap_comment_markers_hyphens_and_underscores() {
  for place in 1..=GROUPS.len() {
    for separator in [" ", "\n//! ", "\n/// ", "\n# ", " */\n/* ", "-", "_", ". ", "\t"] {
      let text = format!("see the {} here", phrase(place).replace(' ', separator));

      assert_eq!(
        kinds(text.as_bytes()),
        [Kind::Phrase(place)],
        "#{place}: {}",
        masked(&text)
      );
      assert_eq!(kinds(text.to_ascii_uppercase().as_bytes()), [Kind::Phrase(place)]);
    }
  }
}

/// A phrase matches whole words only: run together, or with a word extended, it is not a hit.
#[test]
fn a_phrase_inside_a_longer_word_is_not_a_hit() {
  for place in 1..=GROUPS.len() {
    let phrase = phrase(place);

    for text in [format!("{phrase}s"), format!("x{phrase}"), format!("{phrase}0")] {
      assert!(hits(text.as_bytes()).is_empty(), "#{place}: {}", masked(&text));
    }

    // Run together, the last group is the name itself; every other one is one longer word.
    if place < GROUPS.len() {
      let joined = phrase.replace(' ', "");
      assert!(hits(joined.as_bytes()).is_empty(), "#{place}: {}", masked(&joined));
    }
  }
}

/// A path that holds the name is refused, and printed with the name masked.
#[test]
fn a_path_that_holds_the_name_is_refused() {
  let path = format!("docs/{}-notes.md", capitalised());
  let scan = scan_file(&path, b"nothing to see\n");

  assert_eq!(scan.findings.len(), 1);
  assert_eq!(scan.findings[0].source, Source::Path);
  assert_eq!(scan.findings[0].masked, b"***");
  assert_eq!(scan.findings[0].place, "docs/***-notes.md");
}

/// The guard never prints what it refuses: its own matcher finds nothing in any failure text it can print, and the
/// masked bytes are as long as the bytes they mask.
#[test]
fn the_failure_message_never_holds_the_name_or_a_phrase() {
  let name = name();
  let mut text = format!("one {name} two\n");
  for place in 1..=GROUPS.len() {
    let wrapped = phrase(place).replace(' ', "\n// ");
    text.extend([format!("line {place}: {wrapped}\n")]);
  }

  let in_text = scan_file("docs/page.md", text.as_bytes());
  let expected = hits(text.as_bytes());
  assert_eq!(in_text.findings.len(), expected.len());
  for (finding, hit) in in_text.findings.iter().zip(&expected) {
    assert_eq!(finding.masked.len(), hit.span.len());
    assert!(!finding.masked.iter().any(u8::is_ascii_alphabetic));
  }

  let in_path = scan_file(&format!("crates/{name}/{}.rs", phrase(6).replace(' ', "_")), b"clean\n");
  assert_eq!(in_path.findings.len(), 2);

  let mut binary = b"\0\0".to_vec();
  binary.extend(format!("a run that holds {name} here").bytes());
  binary.push(0);
  let in_binary = scan_file("data.bin", &binary);
  assert!(refused(&in_binary));

  let findings: Vec<Finding> = [in_text, in_path, in_binary]
    .into_iter()
    .flat_map(|scan| scan.findings)
    .collect();
  let problems = [format!("{LEDGER_GROWTH} (2 hits, 1 frozen)"), MISSING_RULE.to_owned()];
  let failure = report(&findings, &problems);

  assert!(hits(failure.as_bytes()).is_empty(), "{failure}");
  assert!(failure.ends_with(CLOSING));
}

/// In `CLAUDE.md` the stand-alone rule alone is exempt: the name in another rule or a later section is refused.
#[test]
fn rule_nine_alone_is_exempt_and_the_name_in_another_rule_is_refused() {
  let name = name();
  let claude_md = format!(
    "# CLAUDE.md\n\n## Hard rules\n\n8. **Eight.** It names {name} by mistake\n   on a second line.\n9. **This \
     project stands alone.** Nothing to do with {name}\n   (the one place {name} appears).\n\n## Layout\n\nA later \
     {name}.\n"
  );

  let scan = scan_file(CLAUDE_MD, claude_md.as_bytes());
  let places: Vec<&str> = scan.findings.iter().map(|finding| finding.place.as_str()).collect();

  assert_eq!(scan.problems, [] as [String; 0]);
  assert_eq!(places, ["CLAUDE.md:5:24", "CLAUDE.md:12:9"]);

  // The same text under another name has no exemption.
  assert_eq!(scan_file("docs/rules.md", claude_md.as_bytes()).findings.len(), 4);
}

/// A present `CLAUDE.md` without the stand-alone rule fails the scan.
#[test]
fn a_claude_md_without_rule_nine_is_refused() {
  let scan = scan_file(CLAUDE_MD, b"# CLAUDE.md\n\n## Hard rules\n\n8. **Eight.** Clean.\n");

  assert_eq!(scan.problems, [MISSING_RULE]);
  assert_eq!(kinds(MISSING_RULE.as_bytes()), [] as [Kind; 0]);
}

/// The second model kind's names are this project's own and never refused: in text, in a path, in a binary run.
#[test]
fn the_windowed_model_is_not_refused() {
  let names = [
    "windowed",
    "Windowed",
    "WindowedEncoder",
    "berger-windowed",
    "model.windowed",
    "windowed/step",
    "the-nn:windowed",
    "the windowed model: one fixed window per word slot",
  ];

  for text in names {
    assert!(
      scan_file("docs/models/page.md", text.as_bytes()).findings.is_empty(),
      "{text}"
    );
    assert!(
      scan_file(&format!("crates/the-nn/src/{text}.rs"), b"clean\n")
        .findings
        .is_empty(),
      "{text}"
    );

    let mut binary = b"\0\0".to_vec();
    binary.extend(text.bytes());
    binary.push(0);
    assert!(scan_file("weights.bin", &binary).findings.is_empty(), "{text}");
  }
}

/// A clone has no `CLAUDE.md`: its workspace is scanned and passes.
#[test]
fn a_workspace_without_claude_md_is_scanned_and_passes() -> TestResult {
  let dir = scratch_repository("target/\n")?;
  write(dir.path(), "README.md", b"# A project that stands alone\n")?;

  let scan = scan_workspace(dir.path(), &[], 0)?;

  assert!(scan.is_clean(), "{}", report(&scan.findings, &scan.problems));
  assert_eq!(scan.files, 2, "the README and the .gitignore");

  Ok(())
}

/// The private review ledger fails only when it holds more hits than were frozen: a past round reworded passes, and
/// an absent ledger passes.
#[test]
fn the_ledger_fails_only_when_its_hits_grow() -> TestResult {
  let dir = tempfile::tempdir()?;
  let name = name();
  let rounds = format!("## Round 1\n{name} once\n## Round 2\nthe {}\n", phrase(1));
  write(dir.path(), &files::ledger(), rounds.as_bytes())?;

  assert_eq!(ledger_problem(dir.path(), 2), None, "the frozen count passes");

  write(
    dir.path(),
    &files::ledger(),
    format!("{rounds}## Round 3\n{name} again\n").as_bytes(),
  )?;
  let grown = ledger_problem(dir.path(), 2).ok_or("one more hit must fail")?;
  assert!(grown.starts_with(LEDGER_GROWTH));
  assert_eq!(kinds(grown.as_bytes()), [] as [Kind; 0]);

  write(
    dir.path(),
    &files::ledger(),
    format!("## Round 1\nreworded\n## Round 2\nthe {}\n", phrase(1)).as_bytes(),
  )?;
  assert_eq!(ledger_problem(dir.path(), 2), None, "a past round reworded passes");

  std::fs::remove_file(dir.path().join(files::ledger()))?;
  assert_eq!(ledger_problem(dir.path(), 2), None, "an absent ledger passes");

  Ok(())
}

/// The file set is what the repository is: tracked and untracked files git does not ignore, plus the listed ignored
/// text; never the agent's state, the secrets file, the build folder or the artifacts folder.
#[test]
fn the_file_set_is_the_repository_and_its_listed_ignored_text() -> TestResult {
  let dir = scratch_repository("build/\nCLAUDE.md\ndocs/private.md\n.claude/\n.env\ntarget/\nres/\n")?;
  let root = dir.path();
  let name = name();
  let holding = format!("it holds {name}\n");

  write(root, "README.md", b"# Clean\n")?;
  write(root, CLAUDE_MD, b"# CLAUDE.md\n\n9. **Stands alone.**\n   Clean.\n")?;
  write(root, "docs/private.md", b"private, clean\n")?;
  write(root, "crates/demo/src/build/probe.rs", holding.as_bytes())?;
  write(root, ".claude/settings.local.json", holding.as_bytes())?;
  write(root, ".env", holding.as_bytes())?;
  write(root, "res/notes.md", holding.as_bytes())?;
  for index in 0..2_000 {
    let bytes = if index == 1_234 {
      holding.as_bytes()
    } else {
      b"small\n".as_slice()
    };
    write(root, &format!("target/debug/f{index}.txt"), bytes)?;
  }

  let set = files::file_set(root, &files::IGNORED_TEXT)?;
  for listed in [
    CLAUDE_MD,
    "docs/private.md",
    "crates/demo/src/build/probe.rs",
    "README.md",
  ] {
    assert!(set.paths.iter().any(|path| path == listed), "{listed} is read");
  }
  for unread in [".claude/", ".env", "target/", "res/"] {
    assert!(
      !set.paths.iter().any(|path| path.starts_with(unread)),
      "{unread} is never read"
    );
  }
  assert_eq!(set.ignored, 3);

  let scan = scan_workspace(root, &[], 0)?;
  let places: Vec<&str> = scan.findings.iter().map(|finding| finding.place.as_str()).collect();
  assert_eq!(places, ["crates/demo/src/build/probe.rs:1:10"]);

  Ok(())
}

/// An extra path reaches files the file set leaves out, under an ignored or a skipped folder; a missing one fails.
#[test]
fn an_extra_path_under_a_skipped_folder_is_scanned_and_a_missing_one_fails() -> TestResult {
  let dir = scratch_repository("res/\n")?;
  let root = dir.path();
  let holding = format!("it holds {}\n", name());
  write(root, "res/session/notes.md", holding.as_bytes())?;
  write(root, "notebooks/page.md", holding.as_bytes())?;

  assert!(scan_workspace(root, &[], 0)?.is_clean());

  let extra = [PathBuf::from("res/session"), PathBuf::from("notebooks/page.md")];
  let scan = scan_workspace(root, &extra, 0)?;
  let places: Vec<&str> = scan.findings.iter().map(|finding| finding.place.as_str()).collect();
  assert_eq!(places, ["notebooks/page.md:1:10", "res/session/notes.md:1:10"]);
  assert_eq!(scan.extra, 2);

  let missing = scan_workspace(root, &[PathBuf::from("res/missing.md")], 0);
  assert!(missing.is_err_and(|error| error.contains(files::EXTRA_VARIABLE)));

  Ok(())
}

/// The name among random bytes, with no printable run around it, is not a hit: binary noise raises no false alarm.
#[test]
fn random_bytes_outside_printable_runs_are_not_a_hit() {
  let mut bytes = noise(64 * 1024, 7);
  bytes[0] = 0;
  let at = 40_000;
  bytes[at] = 0x01;
  bytes[at + 1..at + 4].copy_from_slice(&REFUSED.name);
  bytes[at + 4] = 0x02;

  let scan = scan_file("noise.bin", &bytes);

  assert!(scan.findings.is_empty(), "{}", report(&scan.findings, &[]));
  assert_eq!(scan.route, GENERIC_ONLY);
}

/// The name inside a printable run of a binary file is refused, at its line and column.
#[test]
fn a_name_inside_a_printable_run_of_a_binary_file_is_refused() {
  let mut bytes = b"\x00\x01\x02".to_vec();
  bytes.extend(format!("trained on {} weights", name()).bytes());
  bytes.extend(b"\x00\xff");

  let scan = scan_file("model.bin", &bytes);

  assert!(refused(&scan));
  assert_eq!(scan.findings[0].place, "model.bin:1:15");
}

/// The name in a run of UTF-16 characters, either byte order, is refused.
#[test]
fn a_name_in_a_utf16_run_is_refused() {
  let text = format!("a {} b", name());
  let little: Vec<u8> = text.encode_utf16().flat_map(u16::to_le_bytes).collect();
  let big: Vec<u8> = text.encode_utf16().flat_map(u16::to_be_bytes).collect();

  for wide in [little, big] {
    let mut bytes = vec![0xff, 0xfe, 0x01];
    bytes.extend(wide);
    bytes.extend([0xff, 0x00]);

    assert!(refused(&scan_file("strings.bin", &bytes)));
  }
}

/// The name in a numpy string column (UTF-32 elements) of an npz is refused, by the generic run and by the reader.
#[test]
fn a_name_in_a_utf32_numpy_string_column_is_refused() -> TestResult {
  let column = ["S1".to_owned(), format!("from {}", name()), "S3".to_owned()];
  let mut writer = NpzWriter::new();
  writer.strings("subject", &column)?;
  let scan = scan_file("subjects.npz", &writer.to_bytes()?);

  assert!(refused(&scan));
  assert!(decoded_by(&scan, "npz"));
  assert_eq!(scan.route, "npz");

  Ok(())
}

/// The name in a deflated npz member is refused through the reader, which inflates it.
#[test]
fn a_name_in_a_deflated_npz_member_is_refused() -> TestResult {
  let npy = npy_strings(&[format!("text from {} here", name()), "other".to_owned()])?;
  let archive = deflated_npz("subject", &npy)?;
  let scan = scan_file("subjects.npz", &archive);

  assert!(decoded_by(&scan, "npz"));
  assert_eq!(scan.route, "npz");

  Ok(())
}

/// The name in a compressed MAT element is refused through the reader, which inflates it.
#[test]
fn a_name_in_a_compressed_mat_element_is_refused() -> TestResult {
  let note = Value::Char(Char::from_text(&format!("recorded with {} settings", name())));
  let bytes = write_mat(&[("note", &note)], WriteOptions::default())?;
  let scan = scan_file("results.mat", &bytes);

  assert!(decoded_by(&scan, "mat"));
  assert_eq!(scan.route, "mat");

  Ok(())
}

/// A one-element `<U3` array whose element is exactly the name is refused, as a `.npy` and as a deflated npz member.
#[test]
fn a_three_letter_numpy_string_is_refused() -> TestResult {
  let npy = npy_strings(&[name()])?;
  assert!(
    npy.windows(5).any(|window| window == b"'<U3'".as_slice()),
    "the writer stores a <U3 array"
  );

  assert!(refused(&scan_file("names.npy", &npy)));

  let archive = deflated_npz("names", &npy)?;
  assert!(decoded_by(&scan_file("names.npz", &archive), "npz"));

  Ok(())
}

/// A `SHORT_BINUNICODE` string that is exactly the name is refused, in a pickle and as a torch archive's `data.pkl`.
#[test]
fn a_short_pickled_string_is_refused() -> TestResult {
  let pickle = short_pickle(&name())?;
  let alone = scan_file("state.pkl", &pickle);
  assert!(decoded_by(&alone, "pickle"));
  assert_eq!(alone.route, "pickle");

  let archive = zip_archive(&[("archive/data.pkl", &pickle, 0, &pickle)])?;
  let in_torch = scan_file("model.pt", &archive);
  assert!(decoded_by(&in_torch, "pytorch"));
  assert_eq!(in_torch.route, "pytorch");

  Ok(())
}

/// A MAT `miUTF16` char array of exactly the name is refused, plain and inside `miCOMPRESSED`.
#[test]
fn a_short_mat_char_array_is_refused() -> TestResult {
  let short = Value::Char(Char {
    dims: Dims::row(3),
    storage: DataType::Utf16,
    units: name().encode_utf16().collect(),
  });

  for compress in [false, true] {
    let options = WriteOptions {
      compress,
      ..WriteOptions::default()
    };
    let scan = scan_file("short.mat", &write_mat(&[("v", &short)], options)?);

    assert!(decoded_by(&scan, "mat"), "compressed: {compress}");
  }

  Ok(())
}

/// A short NUL-terminated name in an HDF5 file (a MAT v7.3 variable's link name) is refused.
#[test]
fn a_short_nul_terminated_string_in_an_hdf5_file_is_refused() -> TestResult {
  let bytes = write_mat73(&[(&name(), &Value::Empty)], Mat73Options::default())?;
  let scan = scan_file("results.mat", &bytes);

  assert!(decoded_by(&scan, "hdf5"));
  assert_eq!(scan.route, "hdf5");

  Ok(())
}

/// A graph named exactly the name in an ONNX file is refused through the weight reader.
#[test]
fn a_short_string_in_an_onnx_name_is_refused() -> TestResult {
  let mut builder = Builder::new(20, 9);
  builder.graph_name(&name());
  let weight = TensorView {
    name: "w",
    dtype: Dtype::F32,
    shape: &[2],
    bytes: &[0; 8],
  };
  let value = builder.initializer(&weight);
  builder.output(&value, "y");

  let mut bytes = Vec::new();
  builder.finish(&mut bytes)?;
  let scan = scan_file("model.onnx", &bytes);

  assert!(decoded_by(&scan, "onnx"));
  assert_eq!(scan.route, "onnx");

  Ok(())
}

/// A metadata value that is exactly the name in a burnpack header is refused through the weight reader.
#[test]
fn a_short_string_in_a_burnpack_header_is_refused() -> TestResult {
  let scan = scan_file("model.bpk", &burnpack(&name())?);

  assert!(decoded_by(&scan, "bpk"));
  assert_eq!(scan.route, "bpk");

  Ok(())
}

/// A binary no reader opens is scanned generically and passes; the name in one of its printable runs is refused.
#[test]
fn a_binary_file_of_an_unknown_format_is_scanned_generically_and_passes() {
  let mut bytes = b"\x00\x01QQ".to_vec();
  bytes.extend(noise(4096, 11));
  let clean = scan_file("blob.dat", &bytes);

  assert!(clean.findings.is_empty() && clean.problems.is_empty());
  assert_eq!(clean.route, GENERIC_ONLY);

  bytes.extend(format!("\0a run that holds {} in it\0", name()).bytes());
  assert!(refused(&scan_file("blob.dat", &bytes)));
}

/// A zstd stream, which no reader of the workspace inflates, is scanned generically and passes.
#[test]
fn a_zstd_file_is_scanned_generically_and_passes() {
  let mut bytes = vec![0x28, 0xb5, 0x2f, 0xfd, 0x24, 0x00];
  bytes.extend(noise(2048, 13));
  let scan = scan_file("weights.zst", &bytes);

  assert!(scan.findings.is_empty() && scan.problems.is_empty());
  assert_eq!(scan.route, GENERIC_ONLY);
}

/// A pickle with an opcode the walker does not know stops the walk; the file is scanned generically and passes.
#[test]
fn a_pickle_with_an_unknown_opcode_is_scanned_generically_and_passes() {
  let bytes = [0x80, 4, 0xff, 0x00, b'K', 1, b'.'];
  let scan = scan_file("odd.pkl", &bytes);

  assert!(scan.findings.is_empty() && scan.problems.is_empty());
  assert_eq!(scan.route, GENERIC_ONLY);
}

/// Every multi-word phrase written as one CamelCase or lowerCamelCase identifier is refused, as a type and as a call.
#[test]
fn a_phrase_written_as_a_camel_case_identifier_is_refused() {
  for place in 1..GROUPS.len() {
    let words: Vec<String> = phrase(place).split(' ').map(capitalised_word).collect();
    let camel = words.concat();
    let lower_camel = format!("{}{}", words[0].to_ascii_lowercase(), words[1..].concat());

    for identifier in [&camel, &lower_camel] {
      for text in [
        format!("struct {identifier};"),
        format!("{identifier}::new()"),
        format!("let {identifier} = 1;"),
      ] {
        assert_eq!(
          kinds(text.as_bytes()),
          [Kind::Phrase(place)],
          "#{place}: {}",
          masked(&text)
        );
      }
    }
  }
}

/// A CamelCase break never makes a phrase of this project's own identifiers or of the innocent wording.
#[test]
fn camel_case_identifiers_of_this_project_are_not_refused() {
  let own = [
    "WindowedEncoder",
    "WindowedHost",
    "WindowedSteps",
    "PyTorchReference",
    "PythonProject",
    "LegacyStorage",
    "RunArchives",
    "HTTPServer",
    "the fuzz test",
  ];

  for text in own {
    assert!(hits(text.as_bytes()).is_empty(), "{text}");
  }
}

/// The name split into two whole words, by one separator or by a CamelCase break and a separator, is refused once.
#[test]
fn the_name_split_into_two_words_is_refused() {
  let name = name();

  for cut in 1..name.len() {
    let (head, tail) = name.split_at(cut);

    for separator in ["-", " ", "_", ".", "\n// "] {
      let split = format!("the {head}{separator}{tail} code");

      assert_eq!(kinds(split.as_bytes()), [Kind::Name], "{}", masked(&split));
      assert_eq!(kinds(split.to_ascii_uppercase().as_bytes()), [Kind::Name]);
    }
  }
}

/// The name and a phrase in fullwidth letters are refused, and the masked span covers every byte of the letters: the
/// printed finding holds no byte, and no escape, of them.
#[test]
fn the_name_and_a_phrase_in_fullwidth_letters_are_refused() {
  let wide = |text: &str| -> String {
    text
      .chars()
      .map(|letter| match letter {
        '!'..='~' => char::from_u32(u32::from(letter) + 0xFEE0).unwrap_or(letter),
        other => other,
      })
      .collect()
  };

  let name = format!("the {} code", wide(&capitalised()));
  let found = hits(name.as_bytes());
  assert_eq!(found.iter().map(|hit| hit.kind).collect::<Vec<_>>(), [Kind::Name]);
  assert_eq!(found[0].span, 4..13);

  let text = format!("see the {} here", wide(&phrase(6)));
  assert_eq!(kinds(text.as_bytes()), [Kind::Phrase(6)]);

  let scan = scan_file("docs/page.md", name.as_bytes());
  assert_ne!(scan.findings, []);
  assert!(scan.findings.iter().all(|finding| finding.masked == b"***"));

  let printed = report(&scan.findings, &[]);
  assert!(printed.is_ascii() && !printed.contains("\\x"), "{}", masked(&printed));

  let path = format!("docs/{}.md", wide(&self::name()));
  assert_eq!(shown_path(&path), "docs/***.md");

  let in_path = scan_file(&path, b"clean");
  assert_ne!(in_path.findings, []);
  assert!(in_path.findings.iter().all(|finding| finding.to_string().is_ascii()));
}

/// The name in a deflated text member of a zip that is neither an npz array nor a weight container is refused.
#[test]
fn a_name_in_a_deflated_zip_text_member_is_refused() -> TestResult {
  let notes = format!("some filler words, then {} and more filler words\n", name());
  let archive = zip_archive(&[("notes.txt", &deflate(notes.as_bytes())?, 8, notes.as_bytes())])?;

  assert!(
    !archive
      .windows(3)
      .any(|window| window.eq_ignore_ascii_case(&REFUSED.name))
  );

  let scan = scan_file("fixture.zip", &archive);
  assert!(decoded_by(&scan, "npz"), "{}", report(&scan.findings, &[]));

  Ok(())
}

/// A zip member of a compression method no reader inflates keeps the generic scans, is counted as scanned only
/// generically, and passes.
#[test]
fn a_zip_member_no_reader_inflates_is_scanned_generically_and_passes() -> TestResult {
  let packed = noise(512, 17);
  let archive = zip_archive(&[("data.bin", &packed, 12, &packed)])?;
  let scan = scan_file("fixture.zip", &archive);

  assert!(scan.findings.is_empty() && scan.problems.is_empty());
  assert!(scan.generic_only);

  let inflated = zip_archive(&[("notes.txt", &deflate(b"plain words")?, 8, b"plain words")])?;
  assert!(!scan_file("fixture.zip", &inflated).generic_only);

  Ok(())
}

/// A zip nested three deep inside another is still opened; one nested deeper is not, and the file is counted as
/// scanned only generically.
#[test]
fn an_archive_nested_past_the_limit_is_scanned_generically() -> TestResult {
  let nest = |levels: usize| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut archive = zip_archive(&[("notes.txt", b"plain words", 0, b"plain words")])?;
    for _ in 0..levels {
      archive = zip_archive(&[("inner.zip", &archive, 0, &archive)])?;
    }

    Ok(archive)
  };

  let within = scan_file("fixture.zip", &nest(2)?);
  assert!(within.findings.is_empty() && within.problems.is_empty());
  assert!(!within.generic_only);

  let past = scan_file("fixture.zip", &nest(3)?);
  assert!(past.findings.is_empty() && past.problems.is_empty());
  assert!(past.generic_only);

  Ok(())
}

/// The name in an object-dtype array (its pickle after the `.npy` header) is refused, alone and deflated in an npz.
#[test]
fn a_name_in_an_object_numpy_array_is_refused() -> TestResult {
  let npy = object_npy(&name())?;

  let alone = scan_file("names.npy", &npy);
  assert!(decoded_by(&alone, "pickle"));
  assert_eq!(alone.route, "pickle");

  let archive = deflated_npz("names", &npy)?;
  assert!(decoded_by(&scan_file("names.npz", &archive), "npz"));

  Ok(())
}
