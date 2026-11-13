//! Lets the extension module link on macOS, where the interpreter's symbols are resolved only when Python loads the
//! module (`-undefined dynamic_lookup`). maturin passes the same flags itself, so this matters for a plain
//! `cargo build` run with `PYO3_BUILD_EXTENSION_MODULE` set, which is how the stub generator builds the library.

fn main() {
  pyo3_build_config::add_extension_module_link_args();
}
