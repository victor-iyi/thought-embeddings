//! The request checks that keep another site from driving the server: the `Host` must be the bound address, a
//! `POST` must carry the server's own `Origin` and its start-up control token, and off loopback every request carries
//! the URL token.

use std::net::SocketAddr;

use super::request::Request;
use super::response::Response;

/// The query parameter, and the cookie, that carry the URL token off loopback.
pub const TOKEN_PARAM: &str = "token";

/// The header a `POST` carries the start-up control token in.
pub const CONTROL_HEADER: &str = "x-the-control";

/// What the checks compare a request with.
#[derive(Debug)]
pub(crate) struct Guard {
  /// Every `Host` value the server answers to.
  hosts: Vec<String>,
  /// The port, for a server bound to every address: any IP literal with it is its own.
  any_ip_port: Option<u16>,
  /// Whether a `POST` is served at all.
  control: bool,
  /// The start-up control token.
  control_token: String,
  /// The token every request carries off loopback.
  url_token: Option<String>,
}

impl Guard {
  /// The checks of a server bound at `address`.
  pub(crate) fn new(address: SocketAddr, control: bool, control_token: String, url_token: Option<String>) -> Self {
    let port = address.port();
    let ip = address.ip();
    let mut hosts = vec![address.to_string()];

    if ip.is_loopback() {
      hosts.push(format!("localhost:{port}"));
    }

    Self {
      hosts,
      any_ip_port: ip.is_unspecified().then_some(port),
      control,
      control_token,
      url_token,
    }
  }

  /// Whether `POST` requests are served.
  pub(crate) fn control(&self) -> bool {
    self.control
  }

  /// The start-up control token.
  pub(crate) fn control_token(&self) -> &str {
    &self.control_token
  }

  /// The URL token, off loopback.
  pub(crate) fn url_token(&self) -> Option<&str> {
    self.url_token.as_deref()
  }

  /// The checks every request passes before it is routed: its `Host`, and off loopback its URL token. `Ok` carries
  /// whether the URL token came in the query, so the reply sets it as a cookie for the page's own requests.
  ///
  /// # Errors
  ///
  /// The 403 or 401 response that refuses the request.
  pub(crate) fn admit(&self, request: &Request) -> Result<bool, Response> {
    let host = request.header("host").unwrap_or_default();

    if !self.is_own_host(host) {
      return Err(Response::error(
        403,
        "the Host header is not the address this server is bound to",
      ));
    }

    let Some(token) = &self.url_token else {
      return Ok(false);
    };

    if request.param(TOKEN_PARAM).is_some_and(|given| same(given, token)) {
      return Ok(true);
    }

    if cookie(request, TOKEN_PARAM).is_some_and(|given| same(given, token)) {
      return Ok(false);
    }

    Err(Response::error(
      401,
      "off loopback every request carries the token printed at start-up",
    ))
  }

  /// The checks a `POST` passes on top of [`Guard::admit`]: control is on, the `Origin` is the server's own, and the
  /// control header holds the start-up token.
  ///
  /// # Errors
  ///
  /// The 403 response that refuses the request.
  pub(crate) fn admit_post(&self, request: &Request) -> Result<(), Response> {
    if !self.control {
      return Err(Response::error(
        403,
        "control is off on this server; run the command the page shows instead",
      ));
    }

    let origin = request.header("origin").unwrap_or_default();
    let own = origin
      .strip_prefix("http://")
      .is_some_and(|host| self.is_own_host(host));

    if !own {
      return Err(Response::error(403, "a POST must come from this server's own origin"));
    }

    let given = request.header(CONTROL_HEADER).unwrap_or_default();

    if !same(given, &self.control_token) {
      return Err(Response::error(403, "a POST must carry this server's control token"));
    }

    Ok(())
  }

  /// Whether `host` (a `Host` header, or an origin without its scheme) names this server.
  fn is_own_host(&self, host: &str) -> bool {
    if self.hosts.iter().any(|own| own.eq_ignore_ascii_case(host)) {
      return true;
    }

    // Bound to every address: an IP literal with the port is one of this machine's; a name is refused, so a hostile
    // name that resolves here cannot pass.
    self
      .any_ip_port
      .is_some_and(|port| host.parse::<SocketAddr>().is_ok_and(|address| address.port() == port))
  }
}

/// The value of cookie `name` in a request's `Cookie` header.
fn cookie<'a>(request: &'a Request, name: &str) -> Option<&'a str> {
  request
    .header("cookie")?
    .split(';')
    .filter_map(|pair| pair.trim().split_once('='))
    .find(|(key, _)| *key == name)
    .map(|(_, value)| value)
}

/// Compares two secrets in time that does not depend on where they first differ.
pub(crate) fn same(given: &str, expected: &str) -> bool {
  let (given, expected) = (given.as_bytes(), expected.as_bytes());

  if given.len() != expected.len() {
    return false;
  }

  given
    .iter()
    .zip(expected)
    .fold(0_u8, |difference, (a, b)| difference | (a ^ b))
    == 0
}
