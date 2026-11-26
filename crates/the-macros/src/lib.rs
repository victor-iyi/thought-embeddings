//! The workspace's derives, re-exported by `the-store`: [`Closed`] for a closed set of names, [`Id`] for an identifier.
//!
//! Use them through `the_store` (`use the_store::{Closed, Id};`): the code they generate names `::the_store` and
//! `::core` alone, so it compiles in any crate that depends on the store, the store included.

mod attrs;
mod case;
mod closed;
mod id;

use proc_macro::TokenStream;
use syn::{DeriveInput, parse_macro_input};

/// Gives a fieldless enum its names: `ALL`, `NAMES`, `name`, `from_name`, `Display`, `FromStr` and `the_store::Closed`.
///
/// A variant's name is what serde writes for it: the enum's `#[serde(rename_all = "...")]` (every serde rule, with
/// serde's own word splitting) and a variant's `#[serde(rename = "...")]`. Where the text differs from serde, or
/// there is no serde, `#[closed(rename_all = "...")]` on the enum and `#[closed(rename = "...")]` on a variant set
/// it instead; once the enum has its own rule, serde's names are not read. `from_name` takes the name and every
/// alias: `#[closed(alias = "...")]`, and `#[serde(alias = "...")]` while the name follows serde.
///
/// Generated, inherent:
///
/// - `pub const ALL: [Self; N]`, in declaration order, and `pub const NAMES: [&'static str; N]` beside it;
/// - `pub const fn name(self) -> &'static str`, a `match` with no allocation;
/// - `pub fn from_name(&str) -> Option<Self>`, exact;
/// - with `#[closed(code)]` on a `#[repr(u8)]`, `#[repr(u16)]` or `#[repr(u32)]` enum (or `#[closed(code = i64)]`
///   to name the code type), `pub const fn code(self)` and `pub const fn from_code(code) -> Option<Self>`. The
///   discriminants must be `0, 1, 2, ...` in declaration order, so `ALL[code]` is the variant with that code.
///
/// And the impls `the_store::Closed`, `Display` (writes the name; `#[closed(no_display)]` leaves it out) and
/// `FromStr` with `Err = the_store::UnknownName` (`#[closed(no_from_str)]` leaves it out). The error names the type
/// as `KIND`: its name in lowercase words, or `#[closed(kind = "...")]`.
///
/// A variant with fields, a generic enum, an unknown `#[closed]` option or two variants with one spelling is a
/// compile error at the offending span.
///
/// # Examples
///
/// ```
/// use serde::Serialize;
/// use the_store::Closed;
///
/// #[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Closed)]
/// #[serde(rename_all = "kebab-case")]
/// enum SplitRole {
///   /// Fits the model.
///   Train,
///   /// Never seen while fitting.
///   HeldOut,
///   #[serde(rename = "val", alias = "validation")]
///   Validation,
/// }
///
/// assert_eq!(SplitRole::NAMES, ["train", "held-out", "val"]);
/// assert_eq!(SplitRole::HeldOut.to_string(), "held-out");
/// assert_eq!(serde_json::to_string(&SplitRole::Validation)?, r#""val""#);
/// assert_eq!(SplitRole::from_name("validation"), Some(SplitRole::Validation));
///
/// let error = "test".parse::<SplitRole>().unwrap_err();
/// assert_eq!(error.to_string(), "unknown split role 'test'; choose one of train, held-out, val");
/// assert_eq!(<SplitRole as the_store::Closed>::HELP, ["Fits the model.", "Never seen while fitting.", ""]);
/// # Ok::<(), serde_json::Error>(())
/// ```
///
/// Codes for a table column:
///
/// ```
/// use the_store::Closed;
///
/// #[derive(Clone, Copy, Debug, PartialEq, Eq, Closed)]
/// #[repr(u8)]
/// #[closed(code, rename_all = "snake_case")]
/// enum Level {
///   Word = 0,
///   Sentence = 1,
/// }
///
/// assert_eq!(Level::Sentence.code(), 1);
/// assert_eq!(Level::from_code(0), Some(Level::Word));
/// assert_eq!(Level::from_code(2), None);
/// ```
///
/// Refused at compile time, among others:
///
/// ```compile_fail
/// #[derive(Clone, Copy, PartialEq, Eq, the_store::Closed)]
/// enum Carries {
///   Value(u8),
/// }
/// ```
///
/// ```compile_fail
/// #[derive(Clone, Copy, PartialEq, Eq, the_store::Closed)]
/// #[closed(rename_all = "Title Case")]
/// enum UnknownRule {
///   One,
/// }
/// ```
///
/// ```compile_fail
/// #[derive(Clone, Copy, PartialEq, Eq, the_store::Closed)]
/// enum Clash {
///   One,
///   #[closed(rename = "One")]
///   Two,
/// }
/// ```
#[proc_macro_derive(Closed, attributes(closed))]
pub fn derive_closed(input: TokenStream) -> TokenStream {
  let input = parse_macro_input!(input as DeriveInput);

  closed::derive(&input)
    .unwrap_or_else(syn::Error::into_compile_error)
    .into()
}

/// Gives a one-field newtype over text the API of a typed identifier.
///
/// The field is a `String` or a `Cow<'static, str>`. Generated: `as_str`, `Display`, `AsRef<str>`, `Borrow<str>`,
/// `Deref<Target = str>`, `PartialEq` with `str` and `&str` both ways, `From<Self>` for `String` and for the field's
/// type. Construction runs `#[id(validate = path::to::check)]`, a `fn(&str) -> Result<(), &'static str>`, when there
/// is one: `FromStr`, `TryFrom<&str>` and `TryFrom<String>`, each failing with
/// `the_store::InvalidId { kind, found, reason }`, `kind` being the type's name in lowercase words.
///
/// Serde stays the type's own `#[derive(Serialize, Deserialize)]` with `#[serde(transparent)]`, which writes the
/// text as it is and reads any text back unchecked, so stored text always reads. Derive `Hash`, `Eq` and `Ord` on
/// the type, so a `Borrow<str>` lookup in a map finds what the identifier finds.
///
/// # Examples
///
/// ```
/// use serde::{Deserialize, Serialize};
/// use the_store::Id;
///
/// /// A dataset's id: lowercase letters and digits.
/// #[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Id)]
/// #[serde(transparent)]
/// #[id(validate = lowercase)]
/// struct DatasetId(String);
///
/// fn lowercase(text: &str) -> Result<(), &'static str> {
///   if !text.is_empty() && text.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit()) {
///     Ok(())
///   } else {
///     Err("only lowercase letters and digits")
///   }
/// }
///
/// let id: DatasetId = "zuco1".parse()?;
/// assert_eq!(id, "zuco1");
/// assert_eq!(serde_json::to_string(&id)?, r#""zuco1""#);
///
/// let error = DatasetId::try_from("ZuCo").unwrap_err();
/// assert_eq!(error.to_string(), "invalid dataset id 'ZuCo': only lowercase letters and digits");
/// assert_eq!(serde_json::from_str::<DatasetId>(r#""ZuCo""#)?, "ZuCo", "stored text reads back unchecked");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// Refused at compile time:
///
/// ```compile_fail
/// #[derive(the_store::Id)]
/// struct Number(u64);
/// ```
///
/// ```compile_fail
/// #[derive(the_store::Id)]
/// #[id(checked)]
/// struct Unknown(String);
/// ```
#[proc_macro_derive(Id, attributes(id))]
pub fn derive_id(input: TokenStream) -> TokenStream {
  let input = parse_macro_input!(input as DeriveInput);

  id::derive(&input).unwrap_or_else(syn::Error::into_compile_error).into()
}
