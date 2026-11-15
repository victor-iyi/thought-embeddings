//! Records the compiler's version, so every benchmark report can name the compiler that built it.

use std::process::Command;

/// Emits `THE_BENCH_RUSTC`: what `rustc --version` prints, or `unknown` when the compiler cannot be asked.
fn main() {
  println!("cargo:rerun-if-changed=build.rs");
  println!("cargo:rerun-if-env-changed=RUSTC");

  // Cargo names the compiler it is building with in `RUSTC`.
  let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());

  let version = Command::new(rustc)
    .arg("--version")
    .output()
    .ok()
    .filter(|output| output.status.success())
    .and_then(|output| String::from_utf8(output.stdout).ok())
    .map_or_else(|| "unknown".to_owned(), |text| text.trim().to_owned());

  println!("cargo:rustc-env=THE_BENCH_RUSTC={version}");
}
