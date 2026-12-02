//! What the dashboard cannot compute for itself: the library's host description, with this binary's version, and the
//! server's options from the environment and the command line.

use color_eyre::eyre::Result;
use the::compute::Settings;
use the::dash::{DashOptions, HostInfo};
use the::store::{Cancel, DirTier, Store};

use crate::Cli;

/// The host's description, as the dashboard's pages read it: the library's, with this binary's version.
///
/// # Errors
///
/// The store's local folder for the runtime's tuning state cannot be made, or the state cannot be read, or `cancel`
/// fires while it is read.
pub fn info(store: &Store, cancel: &Cancel) -> Result<HostInfo> {
  let settings = Settings::in_dir(store.local(the::store::Area::Compute)?);

  Ok(the::host_info(env!("CARGO_PKG_VERSION"), &settings, cancel)?)
}

/// The options the environment and the command line give the server: the address `THE_DASH_BIND` names, the tier
/// `--remote` names (else `THE_STORE_REMOTE`), whose claims the pages list and which the store's sync jobs use, and
/// the reader of the workspace's catalogue and datasets that the launch forms and the jobs' checks read.
///
/// # Errors
///
/// `THE_DASH_BIND` holds no IP address, or the tier is not an existing folder given by absolute path.
pub fn options(cli: &Cli) -> Result<DashOptions> {
  let mut options = DashOptions::from_env()?;

  if let Some(remote) = &cli.remote {
    options.tier = Some(std::sync::Arc::new(DirTier::open(remote)?));
    options.remote = Some(remote.clone());
  }

  options.workspace = Some(std::sync::Arc::new(the::workspace::Host));

  Ok(options)
}
