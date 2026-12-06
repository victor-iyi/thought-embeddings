//! The real `models/registry.toml` parses, no licence or a branch as revision is refused, the pin against replayed
//! Hub answers, and every status and role is listed and named as the registry spells it.

use std::collections::BTreeSet;
use std::path::Path;

use the_formats::safetensors::Header;
use the_hub::licence::{Gate, check, classify, strictest};
use the_hub::registry::{Registry, render};
use the_hub::source::{LicenseClass, ModelEntry, ModelSpec, Role, SourceFile, Status, file_recipe};
use the_hub::testing::{self, COMMIT, TENSOR};
use the_hub::{HubError, HubOptions, ShapeCheck, pin};
use the_store::Cancel;

mod common;

use common::TestResult;

/// The workspace root, two folders above this crate.
fn workspace() -> std::path::PathBuf {
  Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A registry file with one entry whose fields are given, to see what the parser refuses.
fn one_entry(extra: &str) -> String {
  format!(
    "schema = 1\n\n[[model]]\nname = \"m\"\nstatus = \"pinned\"\nrole = \"tokenizer\"\nendpoint = \"https://huggingface.co\"\n\
     repo = \"owner/name\"\n{extra}\n"
  )
}

/// A check that wants one tensor of the fixture's weights and nothing else.
struct Wants(&'static str);

impl ShapeCheck for Wants {
  fn check(&self, _entry: &ModelEntry, path: &str, header: &Header) -> Result<(), String> {
    if header.tensors.iter().any(|tensor| tensor.name == self.0) {
      Ok(())
    } else {
      Err(format!("{path} has no tensor {}", self.0))
    }
  }
}

#[test]
fn the_real_registry_parses() -> TestResult {
  let registry = Registry::load(&workspace())?;
  let names: Vec<&str> = registry.entries().iter().map(|entry| entry.name.as_str()).collect();

  assert_eq!(
    names,
    [
      "e5-base-v2",
      "multilingual-e5-base",
      "potion-base-8m",
      "qwen2.5-0.5b-tokenizer"
    ]
  );

  let e5 = registry.get("e5-base-v2")?;
  assert_eq!(e5.source.files.len(), 6);
  assert_eq!(
    e5.source.revision.to_string(),
    "f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
  );
  assert_eq!(e5.card.license_class, LicenseClass::Permissive);
  assert!(matches!(
    e5.spec,
    ModelSpec::TextEncoder {
      dim: 768,
      max_length: 512,
      ..
    }
  ));

  let candidate = registry.get("multilingual-e5-base")?;
  assert_eq!(candidate.status, Status::Candidate);
  assert!(
    candidate.source.files.is_empty(),
    "nothing records a candidate's files yet"
  );

  assert_eq!(registry.get("qwen2.5-0.5b-tokenizer")?.role, Role::Tokenizer);
  assert!(matches!(
    registry.get("potion-base-8m")?.spec,
    ModelSpec::StaticEmbedding {
      normalize: true,
      dim: 256
    }
  ));

  Ok(())
}

/// The key of every file of the real registry, as `name path key`.
const PINNED_KEYS: [&str; 9] = [
  "e5-base-v2 model.safetensors e78ade83e8ecca197167d08480406fb21e2c3c0e4beae4d46e0c0fc069ca5510",
  "e5-base-v2 tokenizer.json 9cd000272a2224a81965955603050c5f62cd66ad40ae31d0fc900d5b25065767",
  "e5-base-v2 config.json 77d00a4a0870cd39bf09ca02a96d48b141060133c4c7f3744c4bd9cb2828513e",
  "e5-base-v2 modules.json 0c3e6e355d1ec174d8ea4a3d803a5aa1ba20772e829a45fece94b04e571e3f41",
  "e5-base-v2 1_Pooling/config.json 1ebc2c24dfab7ba807921560fc509f6b0b14f7d3a82866e84157d3b467c7399a",
  "e5-base-v2 sentence_bert_config.json f9d11d525da7a2106363ff00a3acd6e0644f228615d8458f9dd712562749297b",
  "potion-base-8m model.safetensors unpinned",
  "potion-base-8m tokenizer.json unpinned",
  "qwen2.5-0.5b-tokenizer tokenizer.json unpinned",
];

// Every `hub.file` key in the store is made from these parameters; a change to how they are written would orphan
// every pinned model file.
#[test]
fn the_key_of_every_pinned_file_of_the_real_registry_is_unchanged() -> TestResult {
  let registry = Registry::load(&workspace())?;
  let mut keys = Vec::new();

  for entry in registry.entries() {
    for file in &entry.source.files {
      // A file not pinned yet has no key.
      let key = file_recipe(&entry.source, file).map_or_else(|_| "unpinned".to_owned(), |recipe| recipe.key().to_hex());

      keys.push(format!("{} {} {key}", entry.name, file.path));
    }
  }

  let e5 = registry.get("e5-base-v2")?;
  let config = e5.source.file("config.json").ok_or("e5 lists its config")?;

  assert_eq!(
    file_recipe(&e5.source, config)?.key().to_hex(),
    "77d00a4a0870cd39bf09ca02a96d48b141060133c4c7f3744c4bd9cb2828513e",
    "the e5 config's key"
  );
  assert_eq!(keys, PINNED_KEYS, "every key");

  Ok(())
}

#[test]
fn a_source_is_listed_as_json_as_before() -> TestResult {
  let registry = Registry::load(&workspace())?;
  let e5 = registry.get("e5-base-v2")?;
  let potion = registry.get("potion-base-8m")?;
  let config = e5.source.file("config.json").ok_or("e5 lists its config")?;

  assert_eq!(
    serde_json::to_string(config)?,
    r#"{"path":"config.json","bytes":650,"sha256":"01cc39aa39538a8179aa131c8a16adc03b506c92009f091502e4eb0c702f5f78"}"#
  );
  assert_eq!(
    serde_json::to_string(&potion.source)?,
    concat!(
      r#"{"endpoint":"https://huggingface.co","repo":"minishlab/potion-base-8M","#,
      r#""revision":"bf8b056651a2c21b8d2565580b8569da283cab23","files":[{"path":"model.safetensors","#,
      r#""bytes":30236760,"sha256":""},{"path":"tokenizer.json","bytes":683666,"sha256":""}]}"#
    )
  );
  assert_eq!(
    serde_json::to_string(&e5.spec)?,
    concat!(
      r#"{"TextEncoder":{"family":"bert","pooling":{"kind":"masked_mean","normalize":true},"#,
      r#""prefixes":{"query":"query: ","passage":"passage: "},"use_prefix":"query","max_length":512,"dim":768}}"#
    )
  );

  Ok(())
}

#[test]
fn the_registry_found_from_inside_the_workspace_is_the_real_one() -> TestResult {
  the_store::anchor(Path::new(env!("CARGO_MANIFEST_DIR")));

  assert_eq!(Registry::find()?, Registry::load(&workspace())?);

  Ok(())
}

#[test]
fn an_entry_with_no_licence_is_refused() {
  let text = one_entry(&format!("revision = \"{COMMIT}\""));
  let error = Registry::parse(&text, Path::new("test")).expect_err("the call fails");

  assert!(matches!(error, HubError::NoLicence { name } if name == "m"));

  let blank = one_entry(&format!("revision = \"{COMMIT}\"\nlicense = \"  \""));

  assert!(matches!(
    Registry::parse(&blank, Path::new("test")),
    Err(HubError::NoLicence { .. })
  ));
}

#[test]
fn a_branch_a_tag_or_a_short_commit_as_revision_is_refused() {
  for revision in [
    "main",
    "v1.0",
    "f52bf8ec",
    &COMMIT.to_uppercase(),
    &format!("{COMMIT}0"),
  ] {
    let text = one_entry(&format!("revision = \"{revision}\"\nlicense = \"mit\""));
    let error = Registry::parse(&text, Path::new("test")).expect_err("the call fails");

    assert!(matches!(error, HubError::BadRevision { .. }), "{revision}: {error}");
  }

  let good = one_entry(&format!("revision = \"{COMMIT}\"\nlicense = \"mit\""));

  assert!(Registry::parse(&good, Path::new("test")).is_ok());
}

#[test]
fn a_registry_with_another_schema_or_a_misspelt_field_is_refused() {
  let other = one_entry(&format!("revision = \"{COMMIT}\"\nlicense = \"mit\"")).replace("schema = 1", "schema = 2");

  assert!(matches!(
    Registry::parse(&other, Path::new("test")),
    Err(HubError::Schema { found: 2, .. })
  ));

  let typo = one_entry(&format!("revision = \"{COMMIT}\"\nlicence = \"mit\""));

  assert!(matches!(
    Registry::parse(&typo, Path::new("test")),
    Err(HubError::Toml { .. })
  ));
}

#[test]
fn a_file_path_that_leaves_its_folder_or_a_repeated_name_is_refused() {
  let base = format!("revision = \"{COMMIT}\"\nlicense = \"mit\"\n");

  for path in ["../x", "/x", "a//b", "a\\\\b", ""] {
    let text = one_entry(&format!(
      "{base}\n[[model.file]]\npath = \"{path}\"\nbytes = 1\nsha256 = \"\""
    ));

    assert!(
      matches!(Registry::parse(&text, Path::new("test")), Err(HubError::Invalid { .. })),
      "{path:?}"
    );
  }

  let twice = one_entry(&format!(
    "{base}\n[[model.file]]\npath = \"a\"\nbytes = 1\n[[model.file]]\npath = \"a\"\nbytes = 1"
  ));

  assert!(matches!(
    Registry::parse(&twice, Path::new("test")),
    Err(HubError::Invalid { .. })
  ));

  let entry = testing::entry();
  let doubled = Registry::from_entries(vec![entry.clone(), entry]);

  assert!(matches!(doubled, Err(HubError::Invalid { .. })));
}

#[test]
fn an_unknown_name_lists_the_known_ones() {
  let registry = testing::registry();
  let error = registry.get("nope").expect_err("the call fails").to_string();

  assert!(
    error.contains("tiny-encoder") && error.contains("candidate-encoder"),
    "{error}"
  );
}

#[test]
fn an_entry_written_back_as_toml_reads_back_the_same() -> TestResult {
  let registry = Registry::load(&workspace())?;

  for entry in registry.entries() {
    let block = render(entry, &BTreeSet::new())?;
    let back = Registry::parse(&format!("schema = 1\n\n{block}"), Path::new("block"))?;

    assert_eq!(back.get(&entry.name)?, entry, "{}", entry.name);
  }

  Ok(())
}

#[test]
fn a_pin_resolves_a_branch_to_a_commit_and_fills_every_size_and_hash() -> TestResult {
  let registry = testing::registry();
  let entry = registry.get("tiny-encoder")?;

  // The registry starts with nothing but paths: the pin must find the rest.
  let mut bare = entry.clone();
  bare.source.revision = "1".repeat(40).parse()?;
  bare.source.files = bare
    .source
    .files
    .iter()
    .map(|file| SourceFile {
      path: file.path.clone(),
      bytes: 0,
      sha256: None,
    })
    .collect();

  let server = testing::hub(testing::files());
  let block = pin(
    &common::scratch_store()?.1,
    &bare,
    "main",
    &testing::options(&server),
    None,
    &Cancel::new(),
  )?;

  let pinned = Registry::parse(&format!("schema = 1\n\n{block}"), Path::new("pin"))?;
  let pinned = pinned.get("tiny-encoder")?;

  assert_eq!(
    pinned.source.revision.to_string(),
    COMMIT,
    "a branch is written as the commit it was"
  );
  assert_eq!(
    pinned.source.files, entry.source.files,
    "sizes and hashes are the bytes' own"
  );

  // The weights have a record on the Hub; the small files are hashed from the bytes read, and marked so.
  for file in &pinned.source.files {
    let marked = block.contains(&format!(
      "path = \"{}\"\nbytes = {}\nsha256 = \"{}\"\npinned_by = \"first-use\"",
      file.path,
      file.bytes,
      file.sha256_text()
    ));

    assert_eq!(marked, file.path != "model.safetensors", "{}", file.path);
  }

  // Only the three Hub URL shapes are asked, and the bytes only at the commit.
  let asked: Vec<String> = server.seen().into_iter().map(|seen| seen.path).collect();

  assert!(
    asked
      .iter()
      .all(|path| path.contains("/api/models/") || path.contains(&format!("/resolve/{COMMIT}/")))
  );
  assert!(
    !asked.iter().any(|path| path.ends_with("model.safetensors")),
    "the weights were not downloaded"
  );

  Ok(())
}

#[test]
fn a_pin_without_a_shape_check_says_it_skipped_the_header() -> TestResult {
  let registry = testing::registry();
  let server = testing::hub(testing::files());

  let block = pin(
    &common::scratch_store()?.1,
    registry.get("tiny-encoder")?,
    COMMIT,
    &testing::options(&server),
    None,
    &Cancel::new(),
  )?;

  assert!(block.contains("headers were not checked"), "{block}");

  Ok(())
}

#[test]
fn a_pin_reads_the_safetensors_header_and_stops_on_a_wrong_one() -> TestResult {
  let registry = testing::registry();
  let entry = registry.get("tiny-encoder")?;
  let server = testing::hub(testing::files());
  let options = testing::options(&server);

  let block = pin(
    &common::scratch_store()?.1,
    entry,
    "main",
    &options,
    Some(&Wants(TENSOR)),
    &Cancel::new(),
  )?;

  assert!(!block.contains("not checked"), "{block}");

  let error = pin(
    &common::scratch_store()?.1,
    entry,
    "main",
    &options,
    Some(&Wants("missing.weight")),
    &Cancel::new(),
  )
  .expect_err("the call fails");

  assert!(matches!(error, HubError::Shapes { path, .. } if path == "model.safetensors"));

  Ok(())
}

#[test]
fn a_pin_reads_the_header_of_a_file_larger_than_the_header() -> TestResult {
  // A tensor of two mebibytes behind a small header: the check must not depend on the file being tiny.
  let values = vec![0_u8; 2 << 20];
  let tensor = the_formats::TensorView {
    name: TENSOR,
    dtype: the_formats::Dtype::U8,
    shape: &[values.len() as u64],
    bytes: &values,
  };

  let mut weights = Vec::new();
  the_formats::safetensors::write(&mut weights, &[tensor], &std::collections::BTreeMap::new())?;

  let mut files = testing::files();
  files.retain(|(path, _)| path != "model.safetensors");
  files.push(("model.safetensors".to_owned(), weights));

  let registry = testing::registry();
  let server = testing::hub(files);

  let block = pin(
    &common::scratch_store()?.1,
    registry.get("tiny-encoder")?,
    "main",
    &testing::options(&server),
    Some(&Wants(TENSOR)),
    &Cancel::new(),
  )?;

  assert!(block.contains("model.safetensors"));

  Ok(())
}

#[test]
fn a_pin_of_a_file_the_commit_does_not_hold_is_an_error() -> TestResult {
  let registry = testing::registry();
  let mut files = testing::files();
  files.retain(|(path, _)| path != "config.json");

  let server = testing::hub(files);
  let error = pin(
    &common::scratch_store()?.1,
    registry.get("tiny-encoder")?,
    "main",
    &testing::options(&server),
    None,
    &Cancel::new(),
  )
  .expect_err("the call fails");

  assert!(error.to_string().contains("config.json"), "{error}");

  Ok(())
}

#[test]
fn the_token_is_sent_only_when_set_and_never_shown() -> TestResult {
  let registry = testing::registry();
  let entry = registry.get("tiny-encoder")?;

  let open = testing::hub(testing::files());
  pin(
    &common::scratch_store()?.1,
    entry,
    "main",
    &testing::options(&open),
    None,
    &Cancel::new(),
  )?;

  let sent = open.header("authorization");
  assert!(
    !sent.is_empty() && sent.iter().all(Option::is_none),
    "no token, no header: {sent:?}"
  );

  let closed = testing::hub(testing::files());
  let options = HubOptions {
    token: Some("hf_secret".into()),
    ..testing::options(&closed)
  };

  pin(
    &common::scratch_store()?.1,
    entry,
    "main",
    &options,
    None,
    &Cancel::new(),
  )?;

  let sent = closed.header("authorization");
  assert!(
    sent.iter().all(|value| value.as_deref() == Some("Bearer hf_secret")),
    "{sent:?}"
  );

  assert!(
    !format!("{options:?}").contains("hf_secret"),
    "the token is not in the Debug form"
  );

  Ok(())
}

#[test]
fn a_cancelled_pin_asks_the_hub_nothing() -> TestResult {
  let registry = testing::registry();
  let server = testing::hub(testing::files());

  let cancel = Cancel::new();
  cancel.cancel();

  let error = pin(
    &common::scratch_store()?.1,
    registry.get("tiny-encoder")?,
    "main",
    &testing::options(&server),
    None,
    &cancel,
  )
  .expect_err("the call fails");

  assert!(error.is_cancelled());
  assert_eq!(server.seen().len(), 0);

  Ok(())
}

#[test]
fn licences_are_classified_and_the_strictest_wins() {
  assert_eq!(classify("apache-2.0"), LicenseClass::Permissive);
  assert_eq!(classify("CC-BY-SA-4.0"), LicenseClass::ShareAlike);
  assert_eq!(classify("cc-by-nc-sa-4.0"), LicenseClass::NonCommercial);
  assert_eq!(classify("llama3"), LicenseClass::Unknown);

  assert_eq!(
    strictest([LicenseClass::ShareAlike, LicenseClass::Permissive]),
    LicenseClass::ShareAlike
  );
  assert_eq!(
    strictest([LicenseClass::NonCommercial, LicenseClass::Unknown]),
    LicenseClass::Unknown
  );
}

#[test]
fn a_non_commercial_or_unknown_licence_needs_the_owner_to_accept_it_by_name() -> TestResult {
  let mut entry = testing::entry();

  assert_eq!(check(&entry, &[])?, Gate::Open);

  entry.card.license_class = LicenseClass::ShareAlike;
  assert_eq!(check(&entry, &[])?, Gate::Flagged, "share-alike is allowed and flagged");

  for class in [LicenseClass::NonCommercial, LicenseClass::Unknown] {
    entry.card.license_class = class;

    let error = check(&entry, &[]).expect_err("the call fails");
    assert!(matches!(error, HubError::LicenceNotAccepted { .. }), "{error}");
    assert!(error.to_string().contains("--accept-license tiny-encoder"), "{error}");

    assert!(
      check(&entry, &["another-model".to_owned()]).is_err(),
      "another model's acceptance is not this one's"
    );
    assert_eq!(check(&entry, &["tiny-encoder".to_owned()])?, Gate::Accepted);
  }

  Ok(())
}

#[test]
fn every_status_and_role_is_listed_and_named_as_the_registry_spells_it() -> TestResult {
  for status in Status::ALL {
    assert_eq!(serde_json::to_value(status)?, status.name());
  }

  for role in Role::ALL {
    assert_eq!(serde_json::to_value(role)?, role.name());
  }

  assert_eq!(Status::ALL.map(Status::name), ["candidate", "pinned", "verified"]);
  assert_eq!(
    Role::ALL.map(Role::name),
    ["text-encoder", "static-embedding", "tokenizer", "language-model"]
  );

  Ok(())
}
