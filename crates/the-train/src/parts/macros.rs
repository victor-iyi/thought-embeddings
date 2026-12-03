//! The two macros that declare parts: [`part!`] writes a table's struct and its field rows from the same lines, and
//! [`slot!`] writes a slot's closed enum and its [`PartInfo`](super::PartInfo) rows.

/// Declares a table's struct (serde, `deny_unknown_fields`, every field defaulted) and its
/// [`Fields`](crate::parts::Fields) rows from the same lines, so the parser and the listing cannot drift.
///
/// Each field is written `name: Type = default_expression, "default as TOML", "doc"`, after any attributes of its
/// own (a `#[serde(skip_serializing_if = ...)]` that keeps a field added later out of every older key). A test
/// parses every default text back and compares it with the default value.
macro_rules! part {
  (
    $(#[$meta:meta])*
    $vis:vis struct $name:ident {
      $( $(#[$fmeta:meta])* $field:ident : $ty:ty = $default:expr, $text:literal, $doc:literal; )*
    }
  ) => {
    $(#[$meta])*
    #[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    #[serde(default, deny_unknown_fields)]
    $vis struct $name {
      $(
        #[doc = $doc]
        $(#[$fmeta])*
        pub $field: $ty,
      )*
    }

    impl Default for $name {
      fn default() -> Self {
        Self { $( $field: $default, )* }
      }
    }

    impl $crate::parts::Fields for $name {
      const FIELDS: &'static [$crate::parts::FieldInfo] = &[
        $(
          $crate::parts::FieldInfo {
            name: stringify!($field),
            kind: stringify!($ty),
            default: $text,
            doc: $doc,
          },
        )*
      ];
    }
  };
}

/// Declares a slot's closed enum, internally tagged by `kind`, and its [`PartInfo`](crate::parts::PartInfo) rows
/// from the same lines.
///
/// The slot is a [`Slot`](crate::parts::Slot) variant (`in Text`). Each variant is written
/// `Variant(Payload) = "kind", version N, requires [TextSentence | TextLabel, ...], "summary";`, its payload a
/// [`Fields`](crate::parts::Fields) table and each requirement one or more [`Capability`](the_ir::Capability)
/// variants joined by `|` (any one meets it), so a misspelt capability does not compile. Write the variants in kind order: the listing is sorted by slot
/// then kind, and a test holds it to that.
macro_rules! slot {
  (
    $(#[$meta:meta])*
    $vis:vis enum $name:ident in $slot:ident {
      $(
        $(#[$vmeta:meta])*
        $variant:ident($payload:ty) = $kind:literal, version $version:literal,
          requires [$($($need:ident)|+),*], $summary:literal;
      )*
    }
  ) => {
    $(#[$meta])*
    #[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
    #[serde(tag = "kind")]
    $vis enum $name {
      $(
        $(#[$vmeta])*
        #[serde(rename = $kind)]
        $variant($payload),
      )*
    }

    impl $name {
      /// The slot this enum fills, as a recipe names its table.
      pub const SLOT: $crate::parts::Slot = $crate::parts::Slot::$slot;

      /// One row per part of the slot, in kind order: the only place a row is written.
      pub const PARTS: &'static [$crate::parts::PartInfo] = &[
        $(
          $crate::parts::PartInfo {
            slot: $crate::parts::Slot::$slot,
            kind: $kind,
            version: $version,
            summary: $summary,
            fields: <$payload as $crate::parts::Fields>::FIELDS,
            requires: $crate::parts::Needs(&[$(&[$(the_ir::Capability::$need),+]),*]),
          },
        )*
      ];

      /// The part's kind, as a recipe names it.
      #[must_use]
      pub const fn kind(&self) -> &'static str {
        match self {
          $( Self::$variant(_) => $kind, )*
        }
      }

      /// The part's row in [`PARTS`](crate::parts::PARTS).
      #[must_use]
      pub const fn info(&self) -> &'static $crate::parts::PartInfo {
        match self {
          $(
            Self::$variant(_) => {
              /// The variant's index in `PARTS`, found when the crate compiles.
              const ROW: usize = $crate::parts::row_of($name::PARTS, $kind);

              &$name::PARTS[ROW]
            }
          )*
        }
      }

      /// The part as a key sees it.
      #[must_use]
      pub const fn part(&self) -> $crate::parts::PartRef {
        let info = self.info();

        $crate::parts::PartRef { slot: info.slot, kind: info.kind, version: info.version }
      }
    }
  };
}

pub(crate) use {part, slot};
