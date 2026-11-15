//! The items every code enum shares: an enum stored in a table column as its discriminant and in JSON as its name.

// Stored codes are read back through `ALL[code]` and counts are named in `ALL` order, so a reordered `ALL` would
// misread every stored row: the generated check fails the build instead.
/// Gives a code enum `ALL`, `from_code`, `code`, `name` and `from_name`.
///
/// It also checks at compile time that `ALL` is in code order. The enum itself is written by hand, with
/// `#[repr(u8)]`, explicit discriminants from 0 and serde's snake-case names. The names listed here must equal
/// those; each enum's tests compare them.
///
/// * `code` is the type [`code`](crate::EventKind::code) returns: the type of the column the enum is stored in.
/// * `column` is the type `from_code` takes: what a reader gets from that column.
macro_rules! coded {
  ($name:ident, code: $code:ty, column: $column:ty, [$($variant:ident => $text:literal),+ $(,)?]) => {
    impl $name {
      #[doc = concat!(
        "Every variant, in code order, so `", stringify!($name), "::ALL[code]` is the variant with that code."
      )]
      pub const ALL: [Self; [$($name::$variant),+].len()] = [$(Self::$variant),+];

      /// The variant with this code, or `None` for a code no variant has (negative, or past the last).
      #[must_use]
      pub fn from_code(code: $column) -> Option<Self> {
        usize::try_from(code).ok().and_then(|code| Self::ALL.get(code)).copied()
      }

      /// The code stored in the tables: the variant's index in `ALL`.
      #[must_use]
      pub const fn code(self) -> $code {
        self as $code
      }

      /// The name used in reports, counts and JSON; equal to its serde form.
      #[must_use]
      pub const fn name(self) -> &'static str {
        match self {
          $(Self::$variant => $text),+
        }
      }

      /// The variant with this name, or `None` when no variant has it; names are matched exactly.
      #[must_use]
      pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|variant| variant.name() == name)
      }
    }

    #[doc = concat!("Checks at compile time that [`", stringify!($name), "::ALL`] lists the variants in code order.")]
    const _: () = {
      let mut i = 0;

      while i < $name::ALL.len() {
        assert!($name::ALL[i] as usize == i, concat!(stringify!($name), "::ALL is out of code order"));

        i += 1;
      }
    };
  };
}

pub(crate) use coded;
