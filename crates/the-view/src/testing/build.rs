//! What every fixture is built with: channels, sample values, the card and provenance, a recording's identity,
//! and `publish`, which writes the recordings, builds the dataset index and pins it.

use std::path::Path;

use rayon::prelude::*;
use the_ir::{
  Access, Channel, ChannelKind, ChannelStatus, DatasetBuilder, DatasetCard, DatasetId, FeatureSpec, Frame, IrError,
  Modality, Montage, Paradigm, PositionsProvenance, Provenance, Recording, RecordingId, RecordingWriter, SignalForm,
  SubjectId, TaskId, Unit, dataset_pin,
};
use the_store::{BoxError, Determinism, Key, Producer, Recipe, Store};

use super::sample;

/// `count` channels of `kind` named `prefix1..`, all good.
pub(super) fn montage(prefix: &str, count: usize, kind: ChannelKind, unit: Unit) -> Montage {
  Montage {
    name: format!("{prefix}-{count}"),
    frame: None,
    provenance: None,
    positions_source: "none".into(),
    reference: None,
    channels: (1..=count)
      .map(|n| Channel {
        name: format!("{prefix}{n}"),
        kind,
        unit,
        position: None,
        orientation: None,
        status: ChannelStatus::Good,
      })
      .collect(),
  }
}

/// The radius of the sphere [`montage_at`] places channels on, in metres: about a head's.
const SPHERE_METRES: f64 = 0.09;

/// [`montage`] with every channel placed on a golden-angle spiral over the upper half of a 9 cm sphere.
///
/// Channel `i` of `count` sits at height `0.09 * (1 - (i + 0.5) / count)` metres, turned `i` golden angles about the
/// vertical, in [`Frame::HeadMetres`] with [`PositionsProvenance::Template`]. No two channels share a point, so a
/// basis built from the positions has a different row per channel.
pub(super) fn montage_at(prefix: &str, count: usize, kind: ChannelKind, unit: Unit) -> Montage {
  let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
  let mut placed = montage(prefix, count, kind, unit);

  // Channel counts are small (64 at most here), so they are exact in f64.
  #[expect(clippy::cast_precision_loss, reason = "a channel index or count is far below 2^52")]
  for (i, channel) in placed.channels.iter_mut().enumerate() {
    let z = SPHERE_METRES * (1.0 - (i as f64 + 0.5) / count as f64);
    let radius = (SPHERE_METRES * SPHERE_METRES - z * z).sqrt();
    let angle = i as f64 * golden;

    channel.position = Some([radius * angle.cos(), radius * angle.sin(), z]);
  }

  placed.positioned(Frame::HeadMetres, PositionsProvenance::Template, "test spiral")
}

/// Whether a fixture's neural channels have positions: the plain fixtures have none, their `cap_*` twins sit on
/// [`montage_at`]'s spiral.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Cap {
  /// No positions, as every plain fixture.
  #[default]
  Bare,
  /// On the spiral.
  Spiral,
}

impl Cap {
  /// [`montage`] or [`montage_at`], as this says.
  pub(super) fn montage(self, prefix: &str, count: usize, kind: ChannelKind, unit: Unit) -> Montage {
    match self {
      Self::Bare => montage(prefix, count, kind, unit),
      Self::Spiral => montage_at(prefix, count, kind, unit),
    }
  }
}

/// `rows x channels` samples of the recording with ordinal `ordinal`, starting at row `first` of its stream.
pub(super) fn samples(ordinal: usize, first: usize, rows: usize, channels: usize) -> Vec<f32> {
  (first..first + rows)
    .flat_map(|row| (0..channels).map(move |channel| sample(ordinal, row, channel)))
    .collect()
}

/// A dataset card for fixture `id`.
pub(super) fn card(id: &DatasetId, paradigm: Paradigm) -> DatasetCard {
  DatasetCard {
    id: id.clone(),
    name: format!("synthetic {id}"),
    version: "1".into(),
    modality: Modality::Eeg,
    paradigm,
    languages: vec!["en".into()],
    citation: "synthetic".into(),
    doi: None,
    license: "CC0".into(),
    access: Access::Open,
    url: "https://example.org".into(),
    preprocessing: vec![],
    adapter: "the-view/testing".into(),
    adapter_version: 1,
  }
}

/// The provenance every fixture recording carries.
fn provenance() -> Provenance {
  Provenance {
    adapter: "the-view/testing".into(),
    adapter_version: 1,
    source: "synthetic".into(),
    omissions: vec![],
    notes: vec![],
  }
}

/// The identity of `subject`'s recording of `task` in dataset `dataset`: no session, no run, not an aggregate.
pub(super) fn id(dataset: &DatasetId, subject: &str, task: &str) -> RecordingId {
  RecordingId {
    dataset: dataset.clone(),
    subject: SubjectId::new(subject),
    session: None,
    task: TaskId::new(task),
    run: None,
    aggregate: false,
  }
}

/// Publishes one recording per identity in `ids`, each filled by `write`, then builds and pins the dataset index
/// and returns its key.
///
/// Every recording has the signal form `form` and declares `features`. The index lists the recordings in the order
/// of `ids`, and `write` receives each with its ordinal there.
///
/// # Errors
///
/// [`IrError`] if a recording or the index cannot be written, read or published.
pub(super) fn publish(
  store: &Store,
  card: DatasetCard,
  ids: Vec<RecordingId>,
  form: SignalForm,
  features: &[FeatureSpec],
  write: impl Fn(usize, &mut RecordingWriter) -> Result<(), IrError> + Sync,
) -> Result<Key, IrError> {
  publish_as(store, card, ids, form, features, None, write)
}

// A fixture of one fixed content is keyed on its dataset id alone. One whose content follows a parameter adds the
// parameter as `variant`, so two sizes built under one id in one store are two sets of artifacts, not one found twice.
/// [`publish`], with `variant` added to the key of every recording and of the index when it is given.
///
/// # Errors
///
/// As [`publish`].
pub(super) fn publish_as(
  store: &Store,
  card: DatasetCard,
  ids: Vec<RecordingId>,
  form: SignalForm,
  features: &[FeatureSpec],
  variant: Option<&str>,
  write: impl Fn(usize, &mut RecordingWriter) -> Result<(), IrError> + Sync,
) -> Result<Key, IrError> {
  let dataset = card.id.clone();

  let published = ids
    .into_par_iter()
    .enumerate()
    .map(|(ordinal, id)| {
      let recipe = Recipe::new("testing.recording", Producer::built_in("the-view/testing", "1"));

      let recipe = match variant {
        Some(variant) => recipe.params(&(&dataset, &id.subject, &id.task, ordinal, variant))?,
        None => recipe.params(&(&dataset, &id.subject, &id.task, ordinal))?,
      };

      let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir: &Path| {
        let mut writer = RecordingWriter::create(dir, id, form, provenance(), features.to_vec())?;
        write(ordinal, &mut writer)?;
        writer.finish()?;

        Ok::<_, BoxError>(Vec::new())
      })?;

      Ok((recipe.key(), Recording::open(&artifact.dir)?))
    })
    .collect::<Result<Vec<_>, IrError>>()?;

  let mut builder = DatasetBuilder::new(card);

  for (key, recording) in &published {
    builder.add(*key, recording)?;
  }

  let recipe = Recipe::new("testing.dataset", Producer::built_in("the-view/testing", "1"));

  let recipe = match variant {
    Some(variant) => recipe.params(&(&dataset, variant))?,
    None => recipe.params(&dataset)?,
  };

  // The index names its recordings as its inputs, as an ingest's index does: a garbage collection follows a pin
  // through inputs, so the pinned dataset keeps its recordings.
  let recipe = recipe.inputs(published.iter().map(|(key, _)| *key));

  let (artifact, _) = store.get_or_create_prehashed(&recipe, Determinism::Exact, |dir| {
    let (_, entries) = builder.finish(dir, false, "synthetic")?;
    Ok::<_, BoxError>(entries)
  })?;

  store.pin(&dataset_pin(&dataset), &artifact.key())?;

  Ok(artifact.key())
}
