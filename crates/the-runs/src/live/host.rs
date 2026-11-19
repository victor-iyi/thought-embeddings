//! The name of the machine this process runs on, found once.

use std::sync::OnceLock;

/// The machine's name: `HOSTNAME`, else what the `hostname` command prints, else `localhost`.
#[must_use]
pub fn host_name() -> &'static str {
  /// Found on the first call.
  static NAME: OnceLock<String> = OnceLock::new();

  NAME.get_or_init(|| {
    let command = || {
      std::process::Command::new("hostname")
        .output()
        .ok()
        .filter(|output| output.status.success())
        .and_then(|output| String::from_utf8(output.stdout).ok())
    };

    std::env::var("HOSTNAME")
      .ok()
      .or_else(command)
      .map(|name| name.trim().to_owned())
      .filter(|name| !name.is_empty())
      .unwrap_or_else(|| "localhost".to_owned())
  })
}
