//! Closure v2 and `closures.lock`: each workspace package's closure, and the check that keeps the file current.
//!
//! [`closure`] computes a closure from `cargo tree --target all` and writes the file's text; [`manifests`] reads the
//! file and checks it against `Cargo.lock` and the workspace manifests. The build script compiles `manifests` alone
//! and embeds the closures; testguard compiles both, by path, to write and verify the file. The library compiles them
//! only for these tests.

pub mod closure;
pub mod manifests;

#[cfg(test)]
mod tests;
