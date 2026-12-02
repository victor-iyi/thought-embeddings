//! What only the host knows of its workspace: the catalogue's experiments and the datasets it trains on, read each
//! time a launch form or a job asks, so an edit of the catalogue or a new build shows without a restart.

use serde::Serialize;
use the_store::Store;

use super::Name;

/// One experiment of the catalogue, as a launch form offers it.
///
/// # Examples
///
/// ```
/// use the_dash::ops::Experiment;
///
/// let demo = Experiment {
///   name: "demo".parse()?,
///   arms: vec!["base".parse()?],
///   datasets: vec!["demo".parse()?],
///   protocols: vec!["loso".parse()?],
///   seeds: vec![1, 2],
/// };
///
/// assert_eq!(serde_json::json!(demo)["seeds"], serde_json::json!([1, 2]));
/// # Ok::<(), the_store::InvalidId>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Experiment {
  /// Its name in the catalogue.
  pub name: Name,
  /// Its arms; the first is the default.
  pub arms: Vec<Name>,
  /// The datasets it is planned on.
  pub datasets: Vec<Name>,
  /// The protocols it is scored under.
  pub protocols: Vec<Name>,
  /// Its seeds; the first is the default.
  pub seeds: Vec<u64>,
}

/// One dataset the workspace knows, and what this store has built of it.
///
/// # Examples
///
/// ```
/// use the_dash::ops::Dataset;
///
/// let demo = Dataset { id: "demo".parse()?, built: true, subjects: vec!["S1".parse()?, "S2".parse()?] };
///
/// assert!(demo.built);
/// # Ok::<(), the_store::InvalidId>(())
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Dataset {
  /// Its id.
  pub id: Name,
  /// Whether this store holds a pinned index of it.
  pub built: bool,
  /// The subjects of the built index, the folds a held-out subject is chosen from; empty when not built.
  pub subjects: Vec<Name>,
}

/// The experiments and datasets of a workspace.
///
/// # Examples
///
/// ```
/// use the_dash::ops::{Catalogue, Dataset, Experiment};
///
/// let catalogue = Catalogue {
///   experiments: vec![Experiment {
///     name: "demo".parse()?,
///     arms: Vec::new(),
///     datasets: Vec::new(),
///     protocols: Vec::new(),
///     seeds: Vec::new(),
///   }],
///   datasets: vec![Dataset { id: "demo".parse()?, built: false, subjects: Vec::new() }],
/// };
///
/// assert!(catalogue.experiment("demo").is_some());
/// assert!(catalogue.dataset("other").is_none());
/// # Ok::<(), the_store::InvalidId>(())
/// ```
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Catalogue {
  /// The experiments, in the catalogue's order.
  pub experiments: Vec<Experiment>,
  /// The datasets: the registry's and the ones built here.
  pub datasets: Vec<Dataset>,
}

impl Catalogue {
  /// The experiment named `name`.
  ///
  /// # Examples
  ///
  /// Shown on [`Catalogue`].
  #[must_use]
  pub fn experiment(&self, name: &str) -> Option<&Experiment> {
    self.experiments.iter().find(|experiment| experiment.name == name)
  }

  /// The dataset `id`.
  ///
  /// # Examples
  ///
  /// Shown on [`Catalogue`].
  #[must_use]
  pub fn dataset(&self, id: &str) -> Option<&Dataset> {
    self.datasets.iter().find(|dataset| dataset.id == id)
  }
}

/// What a host meets reading its catalogue or the store: its own error, boxed, since only the host knows its type.
pub type HostError = Box<dyn std::error::Error + Send + Sync>;

/// The host's reader of its workspace: the catalogue and the datasets, which this crate cannot read without the
/// training crates. Called on the store's call lane, once per request that needs it.
///
/// # Examples
///
/// ```
/// use the_dash::ops::{Catalogue, HostError, Workspace};
///
/// struct Empty;
///
/// impl Workspace for Empty {
///   fn catalogue(&self, _: &the_store::Store) -> Result<Catalogue, HostError> {
///     Ok(Catalogue::default())
///   }
/// }
///
/// let root = tempfile::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
///
/// assert!(Empty.catalogue(&store)?.experiments.is_empty());
/// # Ok::<(), Box<dyn std::error::Error + Send + Sync>>(())
/// ```
pub trait Workspace: Send + Sync {
  /// The experiments and datasets of the workspace that holds `store`, read now.
  ///
  /// # Errors
  ///
  /// What the host meets reading its catalogue, its registry or the store.
  fn catalogue(&self, store: &Store) -> Result<Catalogue, HostError>;
}
