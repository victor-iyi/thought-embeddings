//! Lets plain `cargo build` link the extension module on macOS, where the interpreter's symbols are resolved only
//! when Python loads the module (`-undefined dynamic_lookup`). maturin passes the same flags itself.

fn main() {
  pyo3_build_config::add_extension_module_link_args();
}
