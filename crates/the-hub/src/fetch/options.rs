//! How the Hub is reached: the endpoint, the token, and how many files download at once.

use std::fmt;

use the_ingest::FetchOptions;

/// The variable that holds the access token.
pub const TOKEN_ENV: &str = "THE_HF_TOKEN";

/// The variable that names another Hub (a mirror) to ask instead of an entry's own endpoint.
pub const ENDPOINT_ENV: &str = "THE_HF_ENDPOINT";

/// A secret, such as an access token: its [`Debug`](fmt::Debug) form is `<hidden>`, and it has no `Display` and no
/// serde, so it reaches a log or a file only through [`expose`](Self::expose).
#[derive(Clone, PartialEq, Eq)]
pub struct Secret(Box<str>);

impl Secret {
  /// The secret's text, for the one place that sends it.
  #[must_use]
  pub fn expose(&self) -> &str {
    &self.0
  }
}

impl fmt::Debug for Secret {
  fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    f.write_str("<hidden>")
  }
}

impl From<String> for Secret {
  fn from(text: String) -> Self {
    Self(text.into_boxed_str())
  }
}

impl From<&str> for Secret {
  fn from(text: &str) -> Self {
    Self(text.into())
  }
}

/// How the Hub is reached.
///
/// Its [`Debug`](fmt::Debug) form hides the token, which is a [`Secret`].
#[derive(Clone, Debug, Default)]
pub struct HubOptions {
  /// Another Hub to ask instead of each entry's endpoint. A key still names the entry's own endpoint, so a mirror
  /// serves the same artifacts.
  pub endpoint: Option<String>,
  /// The access token, sent as one `Authorization` header and nowhere else.
  pub token: Option<Secret>,
  /// Files this call downloads at once; 0 counts as 1. The process as a whole never runs more than `THE_DOWNLOADS`
  /// exchanges at once (at most [`MAX_DOWNLOADS`](the_ingest::fetch::MAX_DOWNLOADS)), so the smaller of the two wins.
  pub jobs: usize,
}

impl HubOptions {
  /// The options the environment asks for: `THE_HF_TOKEN` and `THE_HF_ENDPOINT`, read through
  /// [`the_store::env_var`], and [`MAX_DOWNLOADS`](the_ingest::fetch::MAX_DOWNLOADS) files at once. No other Hugging
  /// Face variable or cache is read.
  #[must_use]
  pub fn from_env() -> Self {
    let read = |name: &str| {
      the_store::env_var(name)
        .and_then(|value| value.into_string().ok())
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
    };

    Self {
      endpoint: read(ENDPOINT_ENV),
      token: read(TOKEN_ENV).map(Secret::from),
      jobs: the_ingest::fetch::MAX_DOWNLOADS,
    }
  }

  /// The Hub to ask for a file of `endpoint`'s entry, without a trailing slash.
  pub(crate) fn base<'a>(&'a self, endpoint: &'a str) -> &'a str {
    self.endpoint.as_deref().unwrap_or(endpoint).trim_end_matches('/')
  }

  /// The settings of the download engine: the token as the one header, and the number of streams.
  pub(crate) fn transport(&self) -> FetchOptions {
    FetchOptions {
      header: self
        .token
        .as_ref()
        .map(|token| ("authorization".to_owned(), format!("Bearer {}", token.expose()))),
      jobs: self.jobs,
    }
  }
}
