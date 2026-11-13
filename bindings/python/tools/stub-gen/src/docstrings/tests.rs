//! Tests of the docstring rewriter: whole stubs in, Google-style stubs out, and the errors it reports.

use super::*;

/// The rewritten stub, failing the test on an error.
fn rewrite(stub: &str) -> String {
  google_style(stub).expect("rewrites")
}

#[test]
fn the_summary_moves_onto_the_opening_quotes() {
  let stub = "def f() -> int:\n    \"\"\"\n    Summary.\n\n    More.\n    \"\"\"\n";

  assert_eq!(
    rewrite(stub),
    "def f() -> int:\n    \"\"\"Summary.\n\n    More.\n    \"\"\"\n"
  );
}

#[test]
fn a_summary_only_docstring_closes_on_its_line() {
  let stub = "X: Final[int]\n\"\"\"\nThe value.\n\"\"\"\n";

  assert_eq!(rewrite(stub), "X: Final[int]\n\"\"\"The value.\"\"\"\n");
}

#[test]
fn arguments_and_returns_take_their_types_from_the_signature() {
  let def = concat!(
    "def f(a: str | PathLike[str], /, b: \"typing.Literal['x', 'y']\" = 'x', *, c: int | None = None)",
    " -> 'dict[str, object]':\n",
  );

  let stub = [
    def,
    "    \"\"\"\n    Summary.\n\n    Args:\n        a: First.\n        b: Second,\n            continued.\n",
    "        c: Third.\n\n    Returns:\n        The record.\n    \"\"\"\n",
  ]
  .concat();

  let expected = [
    def,
    "    \"\"\"Summary.\n\n    Args:\n        a (str | PathLike[str]): First.\n",
    "        b (Literal['x', 'y']): Second,\n            continued.\n        c (int | None): Third.\n\n",
    "    Returns:\n        dict[str, object]: The record.\n    \"\"\"\n",
  ]
  .concat();

  assert_eq!(rewrite(&stub), expected);
}

#[test]
fn a_multi_line_signature_is_read_whole() {
  let stub = concat!(
    "def f(\n    self, /, key: str, force: bool = False\n) -> bool:\n",
    "    \"\"\"\n    S.\n\n    Args:\n        force: F.\n    \"\"\"\n",
  );

  assert!(rewrite(stub).contains("        force (bool): F.\n"));
}

#[test]
fn an_entry_that_outgrows_the_line_is_rewrapped_without_losing_words() {
  let long = "word ".repeat(22);

  let stub = format!(
    "def f(a: str) -> None:\n    \"\"\"\n    S.\n\n    Args:\n        a: {}\n    \"\"\"\n",
    long.trim()
  );

  let out = rewrite(&stub);

  assert!(out.lines().all(|line| width(line) <= LINE_WIDTH), "{out}");
  assert_eq!(out.matches("word").count(), 22);
  assert!(out.contains("        a (str): word"));
  assert!(out.contains("\n            word"));
}

#[test]
fn documenting_a_parameter_the_signature_lacks_is_an_error() {
  let stub = "def f(a: str) -> None:\n    \"\"\"\n    S.\n\n    Args:\n        b: Gone.\n    \"\"\"\n";

  assert!(google_style(stub).is_err());
}

#[test]
fn an_empty_docstring_stays_one_empty_pair_of_quotes() {
  assert_eq!(
    rewrite("class C:\n    \"\"\"\n\n    \"\"\"\n"),
    "class C:\n    \"\"\"\"\"\"\n"
  );
}

#[test]
fn a_summary_too_long_for_one_line_wraps_under_the_opening_quotes() {
  let summary = "word ".repeat(30);
  let stub = format!("X: int\n\"\"\"\n{}\n\"\"\"\n", summary.trim());
  let out = rewrite(&stub);

  assert!(out.starts_with("X: int\n\"\"\"word word"), "{out}");
  assert!(out.ends_with("\n\"\"\"\n"), "{out}");
  assert!(out.lines().all(|line| width(line) <= LINE_WIDTH), "{out}");
  assert_eq!(out.matches("word").count(), 30);
}

#[test]
fn sections_typed_by_hand_are_kept_as_written() {
  let stub = concat!(
    "def f(a: int) -> int:\n    \"\"\"\n    S.\n\n    Args:\n        a (Number): Hand typed.\n\n",
    "    Returns:\n        int: Hand typed.\n    \"\"\"\n",
  );

  let out = rewrite(stub);

  assert!(out.contains("        a (Number): Hand typed.\n"), "{out}");
  assert!(out.contains("        int: Hand typed.\n"), "{out}");
  assert!(!out.contains("int: int:"), "{out}");
}

#[test]
fn star_parameters_are_matched_by_their_bare_names() {
  let stub = concat!(
    "def f(*args: str, **kwargs: int) -> None:\n",
    "    \"\"\"\n    S.\n\n    Args:\n        *args: A.\n        **kwargs: K.\n    \"\"\"\n",
  );

  let out = rewrite(stub);

  assert!(out.contains("        *args (str): A.\n"), "{out}");
  assert!(out.contains("        **kwargs (int): K.\n"), "{out}");
}

#[test]
fn a_quoted_default_with_separators_does_not_cut_the_type() {
  let stub = concat!(
    "def f(a: str = 'x=y: (z, w)', b: dict[str, int] = {}) -> None:\n",
    "    \"\"\"\n    S.\n\n    Args:\n        a: A.\n        b: B.\n    \"\"\"\n",
  );

  let out = rewrite(stub);

  assert!(out.contains("        a (str): A.\n"), "{out}");
  assert!(out.contains("        b (dict[str, int]): B.\n"), "{out}");
}

#[test]
fn an_async_def_is_read_like_a_def() {
  let stub = "async def f(a: bytes) -> None:\n    \"\"\"\n    S.\n\n    Args:\n        a: A.\n    \"\"\"\n";

  assert!(rewrite(stub).contains("        a (bytes): A.\n"));
}

#[test]
fn a_stub_without_a_final_newline_keeps_none() {
  assert_eq!(
    rewrite("X: int\n\"\"\"\nThe value.\n\"\"\""),
    "X: int\n\"\"\"The value.\"\"\""
  );
}

#[test]
fn returns_without_a_return_annotation_is_an_error() {
  let stub = "def f(a: str):\n    \"\"\"\n    S.\n\n    Returns:\n        Something.\n    \"\"\"\n";
  let error = google_style(stub).expect_err("refused");

  assert!(format!("{error:#}").contains("no return annotation"), "{error:#}");
}

#[test]
fn an_empty_returns_section_is_an_error() {
  let stub = "def f() -> int:\n    \"\"\"\n    S.\n\n    Returns:\n    \"\"\"\n";
  let error = google_style(stub).expect_err("refused");

  assert!(format!("{error:#}").contains("empty `Returns:`"), "{error:#}");
}

#[test]
fn arguments_in_a_docstring_that_follows_no_def_are_an_error() {
  let stub = "class C:\n    \"\"\"\n    S.\n\n    Args:\n        a: A.\n    \"\"\"\n";
  let error = google_style(stub).expect_err("refused");

  assert!(format!("{error:#}").contains("`Args:` outside a function"), "{error:#}");
}

#[test]
fn an_argument_entry_without_a_colon_is_an_error() {
  let stub = "def f(a: str) -> None:\n    \"\"\"\n    S.\n\n    Args:\n        a is the thing\n    \"\"\"\n";
  let error = google_style(stub).expect_err("refused");

  assert!(format!("{error:#}").contains("without `name:`"), "{error:#}");
}

#[test]
fn an_unterminated_docstring_or_signature_is_an_error() {
  let docstring = google_style("X: int\n\"\"\"\nNever closed.\n").expect_err("refused");

  assert!(
    format!("{docstring:#}").contains("unterminated docstring"),
    "{docstring:#}"
  );

  let signature = google_style("def f(\n    a: int,\n").expect_err("refused");

  assert!(
    format!("{signature:#}").contains("unterminated signature"),
    "{signature:#}"
  );
}

#[test]
fn a_class_docstring_is_not_given_the_previous_functions_types() {
  // The class documents `a` too: had the function's signature carried over, it would be typed `a (str)`.
  let stub = "def f(a: str) -> None: ...\n\nclass C:\n    \"\"\"\n    S.\n\n    Args:\n        a: A.\n    \"\"\"\n";
  let error = google_style(stub).expect_err("refused");

  assert!(format!("{error:#}").contains("`Args:` outside a function"), "{error:#}");
}

#[test]
fn a_one_line_docstring_exactly_as_wide_as_a_line_stays_on_one_line() {
  // `"""` on each side takes six columns.
  let text = "x".repeat(LINE_WIDTH - 6);
  let stub = format!("X: int\n\"\"\"\n{text}\n\"\"\"\n");

  assert_eq!(rewrite(&stub), format!("X: int\n\"\"\"{text}\"\"\"\n"));

  let wider = format!("{text}x");
  let out = rewrite(&format!("X: int\n\"\"\"\n{wider}\n\"\"\"\n"));

  assert_eq!(
    out,
    format!("X: int\n\"\"\"{wider}\n\"\"\"\n"),
    "one column more closes on its own line"
  );
}

#[test]
fn an_entry_exactly_as_wide_as_a_line_keeps_its_continuation_lines() {
  // `        a (str): ` takes 17 columns; the words fill the line to exactly its width.
  let words = format!("{} {}", "y".repeat(50), "z".repeat(LINE_WIDTH - 17 - 51));

  let stub = [
    "def f(a: str) -> None:\n    \"\"\"\n    S.\n\n    Args:\n",
    &format!("        a: {words}\n"),
    "            one\n            two\n    \"\"\"\n",
  ]
  .concat();

  let out = rewrite(&stub);

  let entry = format!("        a (str): {words}");

  assert_eq!(width(&entry), LINE_WIDTH);

  assert!(
    out.contains(&format!("{entry}\n            one\n            two\n")),
    "{out}"
  );
}

#[test]
fn a_word_wider_than_a_line_gets_a_line_of_its_own_and_no_line_is_blank() {
  let long = "w".repeat(LINE_WIDTH + 10);
  let stub = format!("def f(a: str) -> None:\n    \"\"\"\n    S.\n\n    Args:\n        a: {long} tail\n    \"\"\"\n");

  let out = rewrite(&stub);

  assert!(
    out.contains(&format!("        a (str):\n            {long}\n            tail\n")),
    "{out}"
  );

  let body: Vec<&str> = out.lines().collect();

  assert!(
    body.iter().all(|line| line.is_empty() || !line.trim().is_empty()),
    "a whitespace-only line: {out}"
  );
}

mod properties {
  use proptest::prelude::*;

  use super::*;

  /// A docstring body of a summary and one documented argument, both made of the given words.
  fn stub(summary: &[String], description: &[String]) -> String {
    let description = description.join(" ");

    format!(
      concat!(
        "def f(value: dict[str, int] | None = None) -> list[str]:\n",
        "    \"\"\"\n    {}\n\n    Args:\n        value: {}\n\n    Returns:\n        {}\n    \"\"\"\n",
      ),
      summary.join(" "),
      description,
      description,
    )
  }

  proptest! {
    #[test]
    fn rewriting_keeps_every_word_in_order_within_the_line_width(
      summary in prop::collection::vec("[a-z]{1,12}", 1..40),
      description in prop::collection::vec("[a-z]{1,12}", 1..60),
    ) {
      let out = rewrite(&stub(&summary, &description));

      prop_assert!(out.lines().all(|line| width(line) <= LINE_WIDTH), "{}", out);

      // Every word comes back in order: walk the output, ticking off the expected words one by one.
      let words: Vec<&str> = out.split_whitespace().collect();
      let expected: Vec<String> = summary.iter().chain(&description).chain(&description).cloned().collect();
      let mut wanted = expected.iter().peekable();

      for word in &words {
        let word = word.trim_start_matches("\"\"\"").trim_end_matches("\"\"\"");

        if wanted.peek().is_some_and(|next| next.as_str() == word) {
          wanted.next();
        }
      }

      prop_assert!(wanted.peek().is_none(), "words lost or reordered: {}", out);
    }

    #[test]
    fn every_entry_takes_the_signatures_types(
      summary in prop::collection::vec("[a-z]{1,12}", 1..40),
      description in prop::collection::vec("[a-z]{1,12}", 1..60),
    ) {
      let out = rewrite(&stub(&summary, &description));

      prop_assert!(out.contains("        value (dict[str, int] | None): "), "{}", out);
      prop_assert!(out.contains("        list[str]: "), "{}", out);
    }
  }
}
