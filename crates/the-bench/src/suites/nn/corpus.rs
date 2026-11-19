//! The lengths of a step read from a built dataset: each word's window as the default recipe cuts it, and the words
//! of each reading.

use the::ir::StreamKind;
use the::store::Store;
use the::train::recipe::Recipe;
use the::view::{Protocol, Split, View};

use super::lengths::Workload;
use crate::error::BenchError;

// A recipe must name its text encoder; the view and unit slots read here do not depend on which one.
/// The default recipe, with the smallest text encoder of the registry named.
const RECIPE: &str = "[text]\nmodel = \"tiny-bert\"\n";

/// The step of `readings` readings of `dataset`, as the default recipe frames it, spread evenly over the dataset's
/// units, with every window cut to `longest` samples at most.
///
/// Returns the workload and how many windows were cut.
///
/// # Errors
///
/// [`BenchError::View`] if the dataset is not pinned in `store` or a view cannot be made, [`BenchError::Other`] if
/// the default recipe does not lower, and [`BenchError::Check`] if the dataset holds no reading.
pub(crate) fn workload(
  store: &Store,
  dataset: &str,
  readings: usize,
  longest: u32,
) -> Result<(Workload, usize), BenchError> {
  let recipe = Recipe::parse(RECIPE).map_err(BenchError::other)?;
  let view = View::open(store, dataset)?;
  let stream = view.stream(StreamKind::Neural)?.to_owned();

  let epochs = view.epochs(&recipe.epoch(&stream).map_err(BenchError::other)?)?;
  let unit = recipe.unit_kind();
  let masks = view.masks(&epochs, unit)?;
  let splits = view.splits(&Split::new(Protocol::Loso, unit))?;

  // Every unit has a role in a leave-one-subject-out fold, so fold 0 holds them all.
  let frame = view.frame(&epochs, &recipe.signal())?.fold(&masks, &splits, 0)?;
  let members = frame.unit_members()?;
  let units = members.units();

  crate::error::check(!units.is_empty(), "the dataset holds a reading with a window")?;

  let taken = readings.min(units.len());
  let lengths = frame.lengths();
  let mut workload = Workload {
    windows: Vec::new(),
    readings: Vec::with_capacity(taken),
  };
  let mut cut = 0;

  // Kept sequential: a step has a few dozen readings, far less work than a dispatch to the pool costs.
  for at in 0..taken {
    let rows = members.of(units[at * units.len() / taken]);

    workload
      .readings
      .push(u32::try_from(rows.len()).map_err(BenchError::other)?);

    for &row in rows {
      let samples = lengths[row as usize];

      cut += usize::from(samples > longest);
      workload.windows.push(samples.min(longest));
    }
  }

  Ok((workload, cut))
}
