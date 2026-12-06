//! Closure v2 and `closures.lock`: each workspace package's closure, and the check that keeps the file current.
//!
//! [`closure`] computes a closure from `cargo tree --target all` and writes the file's text; [`manifests`] reads the
//! file and checks it against `Cargo.lock` and the workspace manifests. The store's build script uses `manifests` to
//! embed the closures; testguard uses both to write and verify the file, so the two hash alike.

pub mod closure;
pub mod manifests;

#[cfg(test)]
mod tests;
