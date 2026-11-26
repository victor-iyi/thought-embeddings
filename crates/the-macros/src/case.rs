//! Serde's renaming rules for enum variants, word for word, so a derived name equals what serde writes.

/// A `rename_all` rule, as serde spells it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Case {
  /// `lowercase`: every letter lowered, nothing inserted.
  Lower,
  /// `UPPERCASE`: every letter raised, nothing inserted.
  Upper,
  /// `PascalCase`: the identifier as written.
  Pascal,
  /// `camelCase`: the first character lowered.
  Camel,
  /// `snake_case`: `_` before every uppercase character after the first, then lowered.
  Snake,
  /// `SCREAMING_SNAKE_CASE`: snake case, then raised.
  ScreamingSnake,
  /// `kebab-case`: snake case with `-` for `_`.
  Kebab,
  /// `SCREAMING-KEBAB-CASE`: screaming snake case with `-` for `_`.
  ScreamingKebab,
}

/// Every rule with the spelling serde accepts for it.
const RULES: [(&str, Case); 8] = [
  ("lowercase", Case::Lower),
  ("UPPERCASE", Case::Upper),
  ("PascalCase", Case::Pascal),
  ("camelCase", Case::Camel),
  ("snake_case", Case::Snake),
  ("SCREAMING_SNAKE_CASE", Case::ScreamingSnake),
  ("kebab-case", Case::Kebab),
  ("SCREAMING-KEBAB-CASE", Case::ScreamingKebab),
];

impl Case {
  /// The rule serde spells `name`, or the message to show for a spelling it does not accept.
  pub(crate) fn parse(name: &str) -> Result<Self, String> {
    RULES
      .iter()
      .find(|(spelled, _)| *spelled == name)
      .map(|(_, case)| *case)
      .ok_or_else(|| {
        let known: Vec<String> = RULES.iter().map(|(spelled, _)| format!("\"{spelled}\"")).collect();

        format!("unknown rename rule \"{name}\"; expected one of: {}", known.join(", "))
      })
  }

  // Serde splits a word before every uppercase character (so `HTTPServer` is `h_t_t_p_server`) and never before a
  // digit; matching that exactly is the point, since the name must equal the serialised form.
  /// The name serde gives a variant called `variant` under this rule.
  pub(crate) fn apply(self, variant: &str) -> String {
    match self {
      Self::Pascal => variant.to_owned(),
      Self::Lower => variant.to_ascii_lowercase(),
      Self::Upper => variant.to_ascii_uppercase(),
      Self::Camel => {
        let mut chars = variant.chars();

        chars
          .next()
          .map_or_default(|first| first.to_ascii_lowercase().to_string() + chars.as_str())
      }
      Self::Snake => {
        let mut snake = String::with_capacity(variant.len() + 4);

        for (at, ch) in variant.char_indices() {
          if at > 0 && ch.is_uppercase() {
            snake.push('_');
          }

          snake.push(ch.to_ascii_lowercase());
        }

        snake
      }
      Self::ScreamingSnake => Self::Snake.apply(variant).to_ascii_uppercase(),
      Self::Kebab => Self::Snake.apply(variant).replace('_', "-"),
      Self::ScreamingKebab => Self::ScreamingSnake.apply(variant).replace('_', "-"),
    }
  }
}

/// A type's name as lowercase words (`SplitRole` is `split role`): how an error message names the type.
pub(crate) fn words(ident: &str) -> String {
  Case::Snake.apply(ident).replace('_', " ")
}

#[cfg(test)]
mod tests {
  use super::{Case, words};

  #[test]
  fn every_rule_names_a_variant_as_serde_does() {
    let cases = [
      ("lowercase", ["outcome", "verystrangename", "a", "http2server"]),
      ("UPPERCASE", ["OUTCOME", "VERYSTRANGENAME", "A", "HTTP2SERVER"]),
      ("PascalCase", ["Outcome", "VeryStrangeName", "A", "HTTP2Server"]),
      ("camelCase", ["outcome", "veryStrangeName", "a", "hTTP2Server"]),
      ("snake_case", ["outcome", "very_strange_name", "a", "h_t_t_p2_server"]),
      (
        "SCREAMING_SNAKE_CASE",
        ["OUTCOME", "VERY_STRANGE_NAME", "A", "H_T_T_P2_SERVER"],
      ),
      ("kebab-case", ["outcome", "very-strange-name", "a", "h-t-t-p2-server"]),
      (
        "SCREAMING-KEBAB-CASE",
        ["OUTCOME", "VERY-STRANGE-NAME", "A", "H-T-T-P2-SERVER"],
      ),
    ];

    for (rule, expected) in cases {
      let case = Case::parse(rule).unwrap_or(Case::Pascal);
      let named = ["Outcome", "VeryStrangeName", "A", "HTTP2Server"].map(|variant| case.apply(variant));

      assert_eq!(named, expected, "{rule}");
    }
  }

  #[test]
  fn an_unknown_rule_is_refused_with_the_choices() {
    let message = Case::parse("Title Case").err().unwrap_or_default();

    assert!(message.starts_with("unknown rename rule \"Title Case\""), "{message}");
    assert!(message.contains("\"SCREAMING-KEBAB-CASE\""), "{message}");
  }

  #[test]
  fn a_type_is_named_in_lowercase_words() {
    assert_eq!(words("Backend"), "backend");
    assert_eq!(words("SplitRole"), "split role");
  }
}
