//! The numerics epoch: the version of the arithmetic a result's numbers belong to, and the exact tensor-library
//! versions this build compiles.
//!
//! A trained artifact is keyed by the epoch, not by the lock: its bytes are not bit-reproducible anyway, and a patch
//! release of any package under Burn must not discard a matrix of runs. A minor release of Burn or CubeCL changes
//! kernels, so it bumps the epoch by hand; a test holds the epoch to the locked minor versions.

// Bumped by hand when Burn's or CubeCL's minor version moves; a test fails until it is.
/// The numerics generation a trained artifact belongs to; bumped by hand with Burn's or CubeCL's minor version.
pub const NUMERICS_EPOCH: &str = "burn-0.22+cubecl-0.11";

// Exact, unlike the epoch: a patch release can change a kernel, so the tuning folder and every device fingerprint
// move with it. A test holds both to the workspace lock.
/// The locked version of `burn` this build compiles; part of every device fingerprint.
pub const BURN_VERSION: &str = "0.22.1";

/// The locked version of `cubecl` this build compiles; part of every device fingerprint.
pub const CUBECL_VERSION: &str = "0.11.4";
