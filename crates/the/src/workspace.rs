//! The dashboard's reader of the workspace: the catalogue's experiments and the datasets it can train on, which only
//! the training and ingest crates can read. The dashboard calls it on the store's call lane, once per launch form or
//! job that needs it; every host of the dashboard hands it the same reader.

use std::collections::BTreeSet;

use the_dash::ops::{Catalogue, Dataset, Experiment, HostError, Name, Workspace};
use the_data::registry::{self, Status};
use the_ingest::pinned_index;
use the_store::Store;
use the_train::catalog::Catalog;

/// The prefix of the pin that holds a built dataset's index.
const DATASET_PIN: &str = "dataset.";

/// The workspace that holds the dashboard's store, read from its catalogue, the dataset registry and the store's pins.
///
/// # Examples
///
/// ```
/// use std::sync::Arc;
///
/// use the::dash::http::DashOptions;
///
/// let options = DashOptions {
///   workspace: Some(Arc::new(the::workspace::Host)),
///   ..DashOptions::default()
/// };
/// assert!(options.workspace.is_some());
/// ```
#[derive(Debug, Default)]
pub struct Host;

impl Workspace for Host {
  fn catalogue(&self, store: &Store) -> Result<Catalogue, HostError> {
    let catalog = match the_store::find_workspace(store.root()) {
      Some(workspace) => Catalog::load(workspace)?,
      None => Catalog::find()?,
    };

    let experiments: Vec<Experiment> = catalog
      .experiments
      .iter()
      .map(|experiment| {
        Ok(Experiment {
          name: experiment.name.parse()?,
          arms: names(experiment.arms.iter().map(|arm| arm.name.as_str()))?,
          datasets: names(experiment.datasets.iter().map(String::as_str))?,
          protocols: names(experiment.protocols.iter().map(String::as_str))?,
          seeds: experiment.seeds.clone(),
        })
      })
      .collect::<Result<_, HostError>>()?;

    // Every dataset the catalogue plans on, the registry implements, or the store holds; each read once, in order.
    let mut ids: BTreeSet<String> = catalog
      .experiments
      .iter()
      .flat_map(|experiment| experiment.datasets.iter().cloned())
      .collect();
    ids.extend(
      registry::entries()?
        .into_iter()
        .filter(|entry| entry.status == Status::Implemented)
        .map(|entry| entry.id),
    );
    ids.extend(
      store
        .pins_with_prefix(DATASET_PIN)?
        .into_iter()
        .filter_map(|(name, _)| name.strip_prefix(DATASET_PIN).map(str::to_owned))
        .filter(|id| !id.contains('.')),
    );

    let datasets = ids
      .into_iter()
      .map(|id| {
        let built = pinned_index(store, &id)?;

        Ok(Dataset {
          built: built.is_some(),
          subjects: match built {
            Some((_, index)) => names(index.subjects.iter().map(AsRef::as_ref))?,
            None => Vec::new(),
          },
          id: id.parse()?,
        })
      })
      .collect::<Result<Vec<_>, HostError>>()?;

    Ok(Catalogue { experiments, datasets })
  }
}

/// `texts` as the dashboard's names.
///
/// # Errors
///
/// The first text that is not one word.
fn names<'a>(texts: impl Iterator<Item = &'a str>) -> Result<Vec<Name>, HostError> {
  texts.map(|text| Ok(text.parse()?)).collect()
}
