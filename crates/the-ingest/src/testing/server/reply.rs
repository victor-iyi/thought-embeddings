//! What a test server is asked ([`Seen`]) and what it answers ([`Reply`]).

/// One request a [`Server`](super::Server) answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Seen {
  /// The request's path (`/S1.csv`).
  pub path: String,
  /// The first byte a `Range: bytes=<start>-` (or `bytes=<start>-<end>`) header asks for, if the request had one; an
  /// honest reply ([`Reply::file`]) sends from there to the end of the file.
  pub range: Option<u64>,
  /// The `Accept-Encoding` asked for, if any. Several such headers are joined by `, `, so none hides another.
  pub encoding: Option<String>,
}

/// What a [`Server`](super::Server) does before it sends the next piece of a body: sleep, wait for a signal, cancel
/// a fetch.
pub type Wait = Box<dyn FnOnce()>;

/// What a [`Server`](super::Server) answers a request with.
///
/// The constructors cover the usual answers. Any field can be set on top of one with struct update syntax.
///
/// # Examples
///
/// ```
/// use the_ingest::testing::Reply;
///
/// // "Too many requests", with the pause the host asks for.
/// let busy = Reply {
///   headers: vec![("retry-after", "2".to_owned())],
///   ..Reply::status(429)
/// };
///
/// assert_eq!((busy.status, busy.body.len()), (429, 0));
/// ```
pub struct Reply {
  /// The status code.
  pub status: u16,
  /// Headers beyond `connection` and `content-length`.
  pub headers: Vec<(&'static str, String)>,
  /// The body, sent at once.
  pub body: Vec<u8>,
  /// Whether to declare `content-length` (of `body` and `rest` together).
  ///
  /// Without it the body ends when the connection closes.
  pub declare: bool,
  /// More pieces of the body, each sent once its wait returns: a body that arrives bit by bit.
  pub rest: Vec<(Wait, Vec<u8>)>,
}

impl Reply {
  /// `200` with `body`.
  pub fn ok(body: impl Into<Vec<u8>>) -> Self {
    Self {
      status: 200,
      headers: Vec::new(),
      body: body.into(),
      declare: true,
      rest: Vec::new(),
    }
  }

  /// An empty reply with status `status`.
  #[must_use]
  pub fn status(status: u16) -> Self {
    Self {
      status,
      ..Self::ok(Vec::new())
    }
  }

  /// `206` with `body` from byte `start` on, whose `content-range` claims to start at byte `claimed`.
  ///
  /// An honest host claims what it sends (`claimed == start`); a test of a host that answers another range than it
  /// was asked for passes two different offsets. A `start` past the end of `body` sends nothing.
  #[must_use]
  pub fn part(body: &[u8], start: usize, claimed: usize) -> Self {
    Self {
      status: 206,
      headers: vec![(
        "content-range",
        format!("bytes {claimed}-{}/{}", body.len().saturating_sub(1), body.len()),
      )],
      ..Self::ok(body.get(start..).unwrap_or_default())
    }
  }

  /// `200` with `body` and no declared length, ended by closing the connection: a body cut short.
  #[must_use]
  pub fn cut(body: &[u8]) -> Self {
    Self {
      declare: false,
      ..Self::ok(body)
    }
  }

  /// What an honest host answers a request for a file holding `body`.
  ///
  /// That is all of it (`200`), the rest from the byte a range asks for (`206`), or `416` for a range that starts
  /// at or past its end.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_ingest::testing::Reply;
  ///
  /// let whole = Reply::file(b"0123456789", None);
  /// assert_eq!((whole.status, whole.body.as_slice()), (200, &b"0123456789"[..]));
  ///
  /// let rest = Reply::file(b"0123456789", Some(7));
  /// assert_eq!((rest.status, rest.body.as_slice()), (206, &b"789"[..]));
  /// assert_eq!(rest.headers, [("content-range", "bytes 7-9/10".to_owned())]);
  ///
  /// assert_eq!(Reply::file(b"0123456789", Some(10)).status, 416);
  /// ```
  #[must_use]
  pub fn file(body: &[u8], range: Option<u64>) -> Self {
    let Some(start) = range else {
      return Self::ok(body);
    };

    match usize::try_from(start) {
      Ok(start) if start < body.len() => Self::part(body, start, start),
      _ => Self::status(416),
    }
  }
}
