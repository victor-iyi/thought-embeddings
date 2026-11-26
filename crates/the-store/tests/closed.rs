//! `#[derive(Closed)]` and `#[derive(Id)]`: names equal serde's under every rule, renames and aliases, codes, the
//! text impls, and identifiers checked on every way in.

use std::borrow::Cow;
use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use the_store::{Closed, Id, InvalidId, UnknownName};

/// What a test returns.
type TestResult = Result<(), Box<dyn std::error::Error>>;

/// Declares one enum per serde rule, with the same three variants, so each rule is checked against serde itself.
macro_rules! cased {
  ($($name:ident => $rule:literal),+ $(,)?) => {
    $(
      #[doc = concat!("Three variants under `", $rule, "`.")]
      #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Closed)]
      #[serde(rename_all = $rule)]
      enum $name {
        /// One word.
        Hit,
        /// Two words.
        HeldOut,
        /// Capitals and a digit, which serde splits before every capital.
        HTTP2Server,
      }
    )+
  };
}

cased! {
  Lower => "lowercase",
  Upper => "UPPERCASE",
  Pascal => "PascalCase",
  Camel => "camelCase",
  Snake => "snake_case",
  ScreamingSnake => "SCREAMING_SNAKE_CASE",
  Kebab => "kebab-case",
  ScreamingKebab => "SCREAMING-KEBAB-CASE",
}

/// The JSON serde writes for every variant of `T`, one string each.
fn serde_names<T: Closed + Serialize>() -> Result<Vec<String>, serde_json::Error> {
  T::ALL
    .iter()
    .map(|variant| serde_json::to_value(variant).map(|value| value.as_str().unwrap_or_default().to_owned()))
    .collect()
}

/// Checks that `T`'s names are serde's, that both read back, and that `Display` and `FromStr` agree with them.
fn agrees_with_serde<T>() -> TestResult
where
  T: Closed + Serialize + for<'de> Deserialize<'de> + std::fmt::Debug + std::fmt::Display + std::str::FromStr,
  <T as std::str::FromStr>::Err: std::fmt::Debug,
{
  assert_eq!(serde_names::<T>()?, T::NAMES);

  for (&variant, &name) in T::ALL.iter().zip(T::NAMES) {
    assert_eq!(variant.name(), name);
    assert_eq!(variant.to_string(), name);
    assert_eq!(T::from_name(name), Some(variant));
    assert_eq!(serde_json::from_value::<T>(serde_json::json!(name))?, variant);
    assert!(name.parse::<T>().is_ok_and(|parsed| parsed == variant), "{name}");
  }

  Ok(())
}

#[test]
fn every_serde_rule_names_the_variants_as_serde_writes_them() -> TestResult {
  agrees_with_serde::<Lower>()?;
  agrees_with_serde::<Upper>()?;
  agrees_with_serde::<Pascal>()?;
  agrees_with_serde::<Camel>()?;
  agrees_with_serde::<Snake>()?;
  agrees_with_serde::<ScreamingSnake>()?;
  agrees_with_serde::<Kebab>()?;
  agrees_with_serde::<ScreamingKebab>()?;

  // Pinned as well, so a change in serde's splitting is noticed rather than followed.
  assert_eq!(Snake::NAMES, ["hit", "held_out", "h_t_t_p2_server"]);
  assert_eq!(Camel::NAMES, ["hit", "heldOut", "hTTP2Server"]);
  assert_eq!(ScreamingKebab::NAMES, ["HIT", "HELD-OUT", "H-T-T-P2-SERVER"]);
  assert_eq!(Lower::NAMES, ["hit", "heldout", "http2server"]);

  Ok(())
}

/// A variant renamed by serde, serde aliases, a raw identifier and no rule at all on the others.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Closed)]
enum Renamed {
  /// Keeps its identifier.
  Plain,
  /// Renamed, with two aliases serde also reads.
  #[serde(rename = "short", alias = "brief", alias = "terse")]
  Long,
  /// A raw identifier: named without the `r#`.
  r#Type,
  /// Renamed for writing only; the serialised spelling is the name.
  #[serde(rename(serialize = "out", deserialize = "in"))]
  Directed,
}

#[test]
fn a_serde_rename_and_its_aliases_are_the_name_and_its_spellings() -> TestResult {
  assert_eq!(Renamed::NAMES, ["Plain", "short", "Type", "out"]);
  assert_eq!(serde_names::<Renamed>()?, Renamed::NAMES);

  for spelling in ["short", "brief", "terse"] {
    assert_eq!(Renamed::from_name(spelling), Some(Renamed::Long), "{spelling}");
    assert_eq!(
      serde_json::from_value::<Renamed>(serde_json::json!(spelling))?,
      Renamed::Long
    );
  }

  assert_eq!(Renamed::Long.to_string(), "short", "an alias is read, never written");
  assert_eq!(
    Renamed::from_name("Long"),
    None,
    "the identifier is no spelling once renamed"
  );
  assert_eq!(Renamed::from_name("SHORT"), None, "names are matched exactly");

  Ok(())
}

/// Text forms that differ from serde's: the enum's own rule, a variant's own name and its own alias.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Closed)]
#[serde(rename_all = "snake_case")]
#[closed(rename_all = "kebab-case", kind = "split")]
enum Split {
  /// Named by the enum's own rule.
  HeldOut,
  /// Named by its own rename, over both rules; serde's alias no longer applies.
  #[closed(rename = "val", alias = "validation")]
  #[serde(alias = "dev")]
  Validation,
}

#[test]
fn closed_names_win_over_serde_names() -> TestResult {
  assert_eq!(Split::NAMES, ["held-out", "val"]);
  assert_eq!(
    serde_names::<Split>()?,
    ["held_out", "validation"],
    "serde writes its own text"
  );

  assert_eq!(Split::from_name("validation"), Some(Split::Validation));
  assert_eq!(
    Split::from_name("dev"),
    None,
    "a serde alias spells serde's name, not this one"
  );
  assert_eq!(Split::KIND, "split");

  Ok(())
}

/// An enum without serde, named by its identifiers, with neither `Display` nor `FromStr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Closed)]
#[closed(no_display, no_from_str)]
enum SplitRole {
  /// One.
  Train,
  /// Quoted for Python.
  ///
  /// Only the first paragraph is help.
  #[closed(rename = "it's")]
  Quoted,
}

/// Used only so `SplitRole` provably has no `Display` of its own: this one would clash with a derived one.
impl std::fmt::Display for SplitRole {
  fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
    write!(f, "role {}", self.name())
  }
}

#[test]
fn the_help_kind_and_opt_outs_are_as_declared() {
  assert_eq!(SplitRole::NAMES, ["Train", "it's"]);
  assert_eq!(SplitRole::KIND, "split role");
  assert_eq!(<SplitRole as Closed>::HELP, ["One.", "Quoted for Python."]);
  assert_eq!(
    SplitRole::Train.to_string(),
    "role Train",
    "the hand-written Display, kept"
  );

  assert_eq!(<Snake as Closed>::HELP.len(), Snake::NAMES.len());
  assert_eq!(<Snake as Closed>::ALL, Snake::ALL);
  assert_eq!(<Snake as Closed>::NAMES, Snake::NAMES);
}

#[test]
fn an_unknown_name_lists_the_choices() {
  let error = "fast".parse::<Kebab>().err();

  assert_eq!(error, Some(UnknownName::new::<Kebab>("fast")));
  assert_eq!(
    error.map_or_default(|error| error.to_string()),
    "unknown kebab 'fast'; choose one of hit, held-out, h-t-t-p2-server"
  );
}

#[test]
fn display_honours_width_and_alignment() {
  assert_eq!(format!("[{:>8}]", Kebab::Hit), "[     hit]");
  assert_eq!(format!("[{:<8}]", Kebab::HeldOut), "[held-out]");
}

/// Stored as its `#[repr(u8)]` discriminant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Closed)]
#[repr(u8)]
#[serde(rename_all = "snake_case")]
#[closed(code)]
enum Level {
  /// Code 0.
  Word = 0,
  /// Code 1, implicit.
  Sentence,
  /// Code 2.
  Paragraph = 2,
}

/// Stored in a wider column than its representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Closed)]
#[repr(u8)]
#[closed(code = i64, rename_all = "snake_case")]
enum EventKind {
  /// Code 0.
  Fixation,
  /// Code 1.
  Saccade,
}

#[test]
fn codes_are_the_discriminants_and_index_all() {
  // Usable where a constant is needed.
  const SACCADE: Option<EventKind> = EventKind::from_code(1);
  const NAME: &str = EventKind::Saccade.name();

  for (at, level) in Level::ALL.into_iter().enumerate() {
    assert_eq!(usize::from(level.code()), at);
    assert_eq!(Level::from_code(level.code()), Some(level));
    assert_eq!(Level::ALL[usize::from(level.code())], level);
  }

  assert_eq!(Level::from_code(3), None);
  assert_eq!(Level::NAMES, ["word", "sentence", "paragraph"]);

  assert_eq!(EventKind::Saccade.code(), 1_i64);
  assert_eq!(EventKind::from_code(0), Some(EventKind::Fixation));
  assert_eq!(EventKind::from_code(-1), None);
  assert_eq!(EventKind::from_code(2), None);

  assert_eq!((SACCADE, NAME), (Some(EventKind::Saccade), "saccade"));
}

/// The validator of the identifiers below: lowercase letters and digits, at least one.
fn lowercase(text: &str) -> Result<(), &'static str> {
  if !text.is_empty()
    && text
      .bytes()
      .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
  {
    Ok(())
  } else {
    Err("only lowercase letters and digits")
  }
}

/// A validated identifier that serde writes and reads through, transparently.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Id)]
#[serde(transparent)]
#[id(validate = lowercase)]
struct DatasetId(String);

/// An identifier serde writes through, transparently, with no validator.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Id)]
#[serde(transparent)]
struct StreamName(String);

/// An identifier over borrowed or owned text.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Id)]
#[id(validate = lowercase)]
struct TaskId(Cow<'static, str>);

#[test]
fn an_identifier_is_checked_on_every_way_in() -> TestResult {
  let id: DatasetId = "zuco1".parse()?;

  assert_eq!(id, "zuco1");
  assert_eq!("zuco1", id);
  assert_eq!(id.as_str(), "zuco1");
  assert_eq!(id.len(), 5, "through Deref");
  assert_eq!(DatasetId::try_from(String::from("zuco2"))?, "zuco2");

  let refused = InvalidId::new("dataset id", "ZuCo", "only lowercase letters and digits");

  assert_eq!("ZuCo".parse::<DatasetId>(), Err(refused.clone()));
  assert_eq!(DatasetId::try_from("ZuCo"), Err(refused.clone()));
  assert_eq!(DatasetId::try_from(String::from("ZuCo")), Err(refused.clone()));
  assert_eq!(
    refused.to_string(),
    "invalid dataset id 'ZuCo': only lowercase letters and digits"
  );

  assert_eq!(serde_json::to_string(&id)?, r#""zuco1""#);
  assert_eq!(serde_json::from_str::<DatasetId>(r#""zuco1""#)?, id);

  assert_eq!(
    serde_json::from_str::<DatasetId>(r#""ZuCo""#)?,
    "ZuCo",
    "stored text reads back unchecked"
  );

  assert_eq!(TaskId::try_from("nr")?, "nr");
  assert!(TaskId::try_from("N R").is_err_and(|error| error.kind == "task id"));

  Ok(())
}

#[test]
fn an_identifier_is_text_wherever_text_is_taken() -> TestResult {
  let name = StreamName::try_from("eeg")?;

  assert_eq!(
    serde_json::to_string(&name)?,
    r#""eeg""#,
    "transparent: the text, unchanged"
  );
  assert_eq!(serde_json::from_str::<StreamName>(r#""Any Text""#)?, "Any Text");
  assert_eq!(format!("[{name:>5}]"), "[  eeg]");

  let by_name: HashMap<StreamName, u32> = HashMap::from([(name.clone(), 7)]);
  assert_eq!(by_name.get("eeg"), Some(&7), "a Borrow<str> lookup");

  assert_eq!(String::from(name), "eeg");
  assert_eq!(String::from(DatasetId::try_from("zuco1")?), "zuco1");
  assert_eq!(Cow::from(TaskId::try_from("sr")?), "sr");

  Ok(())
}
