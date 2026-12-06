//! How much the console says and whether it is coloured: [`Verbosity`] and [`Color`].

use tracing::Level;

/// How much the console says when `THE_LOG` is unset; workspace targets start `the_` or `the::`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Verbosity {
  /// Warnings and errors only.
  Quiet,
  /// Information from workspace crates, warnings from dependencies.
  #[default]
  Normal,
  /// Debug from workspace crates, information from dependencies.
  Debug,
  /// Everything from workspace crates, debug from dependencies.
  Trace,
}

impl Verbosity {
  /// The level a command line asks for with `-q` and a count of `-v`; quiet wins, and two or more `-v` mean trace.
  ///
  /// # Examples
  ///
  /// ```
  /// use the::telemetry::Verbosity;
  ///
  /// assert_eq!(Verbosity::from_flags(false, 0), Verbosity::Normal);
  /// assert_eq!(Verbosity::from_flags(false, 5), Verbosity::Trace);
  /// assert_eq!(Verbosity::from_flags(true, 2), Verbosity::Quiet);
  /// ```
  #[must_use]
  pub fn from_flags(quiet: bool, verbose: u8) -> Self {
    match (quiet, verbose) {
      (true, _) => Self::Quiet,
      (false, 0) => Self::Normal,
      (false, 1) => Self::Debug,
      (false, _) => Self::Trace,
    }
  }

  /// The [`EnvFilter`] directives this level stands for: workspace targets at the level, dependencies one step quieter.
  ///
  /// Directives match targets by string prefix. The facade's and the binary's targets are therefore named by their
  /// modules, `the::`, because a bare `the=` would also catch a dependency such as `thiserror` or `thread_local`.
  ///
  /// One consequence: the crate root (target `the`) gets the dependency level. An event the `the` binary logs from
  /// `main.rs` needs an explicit `the::` target to count as the workspace's.
  ///
  /// # Examples
  ///
  /// ```
  /// use the::telemetry::Verbosity;
  ///
  /// assert!(Verbosity::Debug.directives().contains("the_=debug"));
  /// ```
  ///
  /// [`EnvFilter`]: tracing_subscriber::EnvFilter
  #[must_use]
  pub fn directives(self) -> &'static str {
    match self {
      Self::Quiet => "warn",
      Self::Normal => "warn,the_=info,the::=info",
      Self::Debug => "info,the_=debug,the::=debug",
      Self::Trace => "debug,the_=trace,the::=trace",
    }
  }

  /// The most verbose level this verbosity shows from workspace crates: what a [`ForwardLayer`] hands on.
  ///
  /// # Examples
  ///
  /// ```
  /// use the::telemetry::Verbosity;
  ///
  /// assert_eq!(Verbosity::Quiet.level(), tracing::Level::WARN);
  /// ```
  ///
  /// [`ForwardLayer`]: super::ForwardLayer
  #[must_use]
  pub fn level(self) -> Level {
    match self {
      Self::Quiet => Level::WARN,
      Self::Normal => Level::INFO,
      Self::Debug => Level::DEBUG,
      Self::Trace => Level::TRACE,
    }
  }

  // A log or trace file is read after the fact, when it is too late to ask for more. So it records the workspace's
  // debug detail whatever the console shows; `-vv` deepens both. Nothing pays for it unless a file was asked for.
  /// The [`EnvFilter`] directives for the JSON log and the Chrome trace at this level: never less than debug from the
  /// workspace.
  ///
  /// # Examples
  ///
  /// ```
  /// use the::telemetry::Verbosity;
  ///
  /// assert_eq!(Verbosity::Quiet.files(), Verbosity::Debug.directives());
  /// assert_eq!(Verbosity::Trace.files(), Verbosity::Trace.directives());
  /// ```
  ///
  /// [`EnvFilter`]: tracing_subscriber::EnvFilter
  #[must_use]
  pub fn files(self) -> &'static str {
    match self {
      Self::Quiet | Self::Normal | Self::Debug => Self::Debug.directives(),
      Self::Trace => Self::Trace.directives(),
    }
  }
}

/// Whether console output carries ANSI colour; its names are the ones `--color` takes (`auto`, `always`, `never`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, the_store::Closed)]
#[closed(rename_all = "lowercase")]
pub enum Color {
  /// Colour when the stream is a terminal and `NO_COLOR` is unset or empty.
  #[default]
  Auto,
  /// Always colour.
  Always,
  /// Never colour.
  Never,
}

impl Color {
  /// Whether to colour a stream, given whether it is a terminal; [`Color::Auto`] also reads `NO_COLOR`.
  ///
  /// # Examples
  ///
  /// ```
  /// use the::telemetry::Color;
  ///
  /// assert!(Color::Always.resolve(false));
  /// assert!(!Color::Auto.resolve(false), "a pipe is never coloured unless asked");
  /// ```
  #[must_use]
  pub fn resolve(self, is_terminal: bool) -> bool {
    match self {
      Self::Always => true,
      Self::Never => false,
      Self::Auto => is_terminal && std::env::var_os("NO_COLOR").is_none_or(|value| value.is_empty()),
    }
  }
}
