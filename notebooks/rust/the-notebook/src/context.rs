//! The notebook context: the store (with the session's tier passed explicitly), the working workspace's catalogue
//! and model registry, the device, and one cancel token, opened from the session's environment. The demo workspace
//! is written first when the session works in it.

use std::path::PathBuf;

use the::compute::{Compute, ComputeError, Settings};
use the::hub::Registry;
use the::store::{Cancel, DirTier, Store};
use the::text::Provider;
use the::train::{Catalog, FinishedRun};

use crate::env::{self, Env};
use crate::error::{NbError, NbResult};
use crate::status::Status;

// The demo's datasets and model go into the demo workspace's own store, so a session that names another store would
// open a catalogue whose data is elsewhere: it is refused before anything is written.
/// Writes the demo workspace at the working workspace of `env`, or finds it unchanged.
///
/// # Errors
///
/// [`NbError::Env`] when `env.store` is not the demo workspace's own `res/store`, when the workspace cannot be
/// written, and in a build without the `testing` feature, which holds no demo.
fn write_demo(env: &Env) -> NbResult<()> {
  let own = env.workspace.join(the::store::RES_DIR).join("store");

  if env.store != own {
    return Err(NbError::Env {
      name: env::STORE,
      reason: format!(
        "names {}, but the demo workspace keeps its data in {}: unset it, or set it to that folder",
        env.store.display(),
        own.display()
      ),
    });
  }

  #[cfg(feature = "testing")]
  let written = the::testing::demo_workspace(&env.workspace).map_err(|error| error.to_string());
  #[cfg(not(feature = "testing"))]
  let written: Result<(), String> = Err("this build lacks the `testing` feature, which holds the demo".to_owned());

  written.map(drop).map_err(|reason| NbError::Env {
    name: env::WORKSPACE,
    reason: format!("the demo workspace at {}: {reason}", env.workspace.display()),
  })
}

/// Everything a cell works with, opened once per kernel ([`crate::open`]).
#[derive(Debug)]
pub struct Context {
  /// The session's environment, as read.
  pub env: Env,
  /// The local store, with the session's tier when it has one.
  pub store: Store,
  /// The working workspace's catalogue.
  pub catalog: Catalog,
  /// The device every run, evaluation and embedding uses.
  pub compute: Compute,
  /// The working workspace's text models, computing under `compute`'s runtime settings.
  pub provider: Provider,
  /// The token every long call polls; [`the::store::Cancel::cancel`] from another thread stops them.
  pub cancel: Cancel,
  /// The device's id as text, kept so [`Context::device`] lends it.
  device: String,
}

impl Context {
  /// Opens the context the session's environment describes, on the session's device.
  ///
  /// # Errors
  ///
  /// The environment's errors, and those of opening the store and its tier, the catalogue, the registry and the
  /// device.
  pub fn open() -> NbResult<Self> {
    Self::open_env(Env::read()?)
  }

  /// Opens the context `env` describes.
  ///
  /// The store is `env.store`; a tier is attached only when `env.tier` names one (the session passes it explicitly,
  /// never through `THE_STORE_REMOTE`). The catalogue and the registry come from the working workspace, so an overlay
  /// or a demo root answers with its own experiments and models.
  ///
  /// The demo workspace is written (or found unchanged) first when the working workspace is this crate's own demo
  /// workspace, or is marked a fixture and holds no catalogue yet; a workspace that has one is never written to.
  ///
  /// The compute runtime is set up once per process, under the first store's `compute` area: open one context per
  /// process ([`crate::open`] in a notebook kernel); a second context on another store fails with the runtime's error.
  ///
  /// # Errors
  ///
  /// As [`Context::open`].
  pub fn open_env(env: Env) -> NbResult<Self> {
    let made = env.workspace.join(the::store::WORKSPACE_MARKER).is_file();

    if env.is_demo() || (env.fixture && !made) {
      write_demo(&env)?;
    }

    let mut store = Store::open(&env.store)?;

    if let Some(tier) = &env.tier {
      store = store.with_remote(DirTier::open(tier)?);
    }

    let catalog = Catalog::load(&env.workspace)?;
    let settings = Settings::in_dir(store.local(the::store::Area::Compute)?);

    match the::compute::init(&settings) {
      Ok(()) | Err(ComputeError::AlreadyInitialised) => {}
      Err(error) => return Err(error.into()),
    }

    let requested = Some(env.device.as_str())
      .filter(|device| *device != "auto")
      .map(str::parse)
      .transpose()?;
    let compute = Compute::resolve(requested, &settings)?;
    let device = compute.identity().id.to_string();
    let provider = Provider::new(Registry::load(&env.workspace)?).with_compute(compute.clone());

    Ok(Self {
      env,
      store,
      catalog,
      compute,
      provider,
      cancel: Cancel::new(),
      device,
    })
  }

  // A kernel compiles every cell as its own library, with its own copy of the compute runtime's state, so what
  // `open` set up in the first cell is not set up in a later one. A backend left to itself there reads its
  // configuration from files and keeps its caches outside the store.
  /// Sets the compute runtime up where it is called (a cell, or a program), with its caches in this context's
  /// store. A second call there does nothing. [`Context::plan`], [`Context::run`] and [`Context::evaluate`] call it
  /// before they compute, so a cell that only uses them need not.
  ///
  /// # Errors
  ///
  /// The store's error for its compute area, and the runtime's when it was set up for another store here, or a
  /// tensor was made here first.
  pub fn runtime(&self) -> NbResult<()> {
    let settings = Settings::in_dir(self.store.local(the::store::Area::Compute)?);

    Ok(the::compute::init(&settings)?)
  }

  /// The working workspace.
  #[must_use]
  pub fn workspace(&self) -> &PathBuf {
    &self.env.workspace
  }

  /// The device's id (`cuda:0`, `metal:0`, `flex:0`).
  #[must_use]
  pub fn device(&self) -> &str {
    &self.device
  }

  // A run the store already held may have trained on another device than this session's, and the strip beside a
  // run's numbers names where they came from.
  /// The status strip of `run`: the device its own record names ([`Context::trained_on`]) and the session's fixture
  /// mark.
  ///
  /// # Errors
  ///
  /// As [`Context::trained_on`].
  pub fn status_of(&self, run: &FinishedRun) -> NbResult<Status> {
    Ok(Status::session(Some(&self.trained_on(run)?), self.env.fixture))
  }

  /// One line for the top of a cell's output: workspace, store, tier, device and whether this is a fixture run.
  #[must_use]
  pub fn card(&self) -> String {
    let tier = self
      .env
      .tier
      .as_ref()
      .map_or_else(|| "none".to_owned(), |tier| tier.display().to_string());
    let fixture = if self.env.fixture { " | fixture run" } else { "" };

    format!(
      "workspace {} | store {} | tier {tier} | device {} ({}){fixture}",
      self.env.workspace.display(),
      self.store.root().display(),
      self.device(),
      self.compute.identity().name
    )
  }
}
