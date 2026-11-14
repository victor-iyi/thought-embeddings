//! A [`Frame`]: the epochs of a view read one way ([`Signal`]: channels, reference, rate), optionally inside one fold
//! of a split. Transforms are fitted in a frame ([`Frame::fit`]) and batches are packed from one ([`Frame::pack`]).
//!
//! A frame stores nothing: it is derived from artifacts in a pass over the epochs table. Its id names everything it
//! was derived from, and a fit is only applied in the frame it was fitted in.

mod fold;
mod source;

use std::collections::BTreeSet;
use std::sync::Arc;

use rayon::prelude::*;
use the_ir::layout::{NO_TEXT, event_text};
use the_store::{Key, Recipe, Store, producer};

use crate::epochs::{Epochs, epoch, segment};
use crate::error::ViewError;
use crate::resample::Ratio;
use crate::signal::{Kept, Signal, kept};
use crate::splits::Role;
use crate::table::at;
use crate::view::View;
pub(crate) use fold::Folded;
pub(crate) use source::Source;

/// Marks an absent subject, unit, stimulus or recording in a frame's and a batch's per-epoch values.
pub const UNSET: u32 = u32::MAX;

// A frame stores nothing, but its id keys every fit made in it: a change to what a frame derives must bump this.
/// The frame derivation's version.
pub const FRAME_VERSION: u32 = 1;

/// A view's epochs read one way, optionally inside one fold of a split: what fits are made in and batches packed from.
///
/// An epoch is named here as a row of the epochs table, the same number [`Masks::epochs_of`](crate::Masks::epochs_of)
/// and [`Epochs::row`] use, as a `u32`. Only the selected recordings' epochs are in the frame.
///
/// Every epoch's samples are read the same way:
///
/// 1. **Channels.** A neural stream keeps its neural channels; any other stream keeps every channel. The kept
///    channels must have the same names, in the same order, in every selected recording. A channel marked bad reads
///    zero and enters no reference and no fit.
/// 2. **Rate.** At the [`Signal`]'s rate, each recording resampled once into an artifact of its own; otherwise at the
///    recordings' own rate, which must then be one rate.
/// 3. **Reference.** Each row re-expressed against the [`Reference`](crate::Reference).
/// 4. **Gaps.** A row with a non-finite value in a good channel is invalid as a whole.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_view::{Epoch, Protocol, Reference, Role, Signal, Split, View, testing};
///
/// let root = the_view::testing::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// testing::trial_cohort(&store, "trials")?;
///
/// let view = View::open(&store, "trials")?;
/// let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
/// let masks = view.masks(&epochs, EventKind::Trial)?;
/// let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;
///
/// // Common average reference, at 250 Hz, inside the first fold.
/// let signal = Signal::default().reference(Reference::Average).rate(250.0);
/// let frame = view.frame(&epochs, &signal)?.fold(&masks, &splits, 0)?;
///
/// assert_eq!((frame.channels().len(), frame.rate_hz()), (64, 250.0));
/// assert!(!frame.role(Role::Train).is_empty() && !frame.role(Role::Test).is_empty());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Frame {
  /// What the frame was derived from, as one key.
  id: Key,
  /// The same, without the fold: what a fit's bytes depend on besides the epochs it sees.
  base: Key,
  /// The store fits are written to: the view's.
  store: Store,
  /// The epochs, sharing the tables of the view that made them.
  epochs: Epochs,
  /// How samples are read.
  signal: Signal,
  /// The kept channels' names.
  channels: Vec<String>,
  /// The rate of every row the frame reads, in Hz.
  rate_hz: f64,
  /// The subjects, sorted, as splits number them; aggregate recordings have none.
  subjects: Vec<String>,
  /// The selected recordings, in index order.
  sources: Arc<[Source]>,
  /// The keys of the resampled artifacts the frame reads, in source order.
  resampled: Vec<Key>,
  /// Each epoch row's source, or [`UNSET`] for a recording the view does not select.
  source_of: Arc<[u32]>,
  /// Each epoch row's length in rows at the frame's rate; 0 for an unselected one.
  lengths: Arc<[u32]>,
  /// Each epoch row's group event's text, as a content id, or `NO_TEXT`.
  texts: Arc<[u64]>,
  /// The selected epochs' rows, rising.
  all: Arc<[u32]>,
  /// The fold, when the frame is in one.
  fold: Option<Folded>,
}

impl View {
  /// The frame that reads `epochs` as `signal` says, over the view's selected recordings.
  ///
  /// Resampling, when asked for, builds one artifact per recording the first time (on all cores) and maps it after.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`], before any work, if `epochs` is of another dataset, the kept channels differ between
  /// recordings, the reference channel is not kept or is bad, the recordings' rates differ and no rate is given, or
  /// a rate cannot be reached; then as the store and the IR fail.
  ///
  /// # Examples
  ///
  /// See [`Frame`].
  pub fn frame(&self, epochs: &Epochs, signal: &Signal) -> Result<Frame, ViewError> {
    if epochs.dataset() != self.key() {
      return Err(ViewError::Request(format!(
        "the epochs were made over dataset index {}, not {}",
        epochs.dataset(),
        self.key()
      )));
    }

    let rows = epochs.tables().epochs().len();

    if u32::try_from(rows).is_err() {
      return Err(ViewError::Request(format!(
        "{rows} epochs do not fit a frame's u32 rows"
      )));
    }

    let subjects: Vec<String> = self
      .dataset()
      .index()
      .recordings
      .iter()
      .filter(|entry| !entry.id.aggregate)
      .map(|entry| entry.id.subject.clone())
      .collect::<BTreeSet<_>>()
      .into_iter()
      .collect();

    let (channels, rate_hz, plans) = plan(epochs, signal, &subjects)?;

    // One recording at a time: a resampling build is parallel inside and holds one bounded batch, so building them
    // side by side would multiply the memory by the cores. Opening a source that is not resampled costs nothing.
    let sources = plans
      .into_iter()
      .map(|plan| plan.open(self))
      .collect::<Result<Vec<Source>, ViewError>>()?;

    Ok(Frame::derive(
      self.store().clone(),
      epochs.clone(),
      signal.clone(),
      channels,
      rate_hz,
      subjects,
      sources,
    ))
  }
}

/// One selected recording, checked and planned before anything is built.
struct Plan {
  /// The source, without its resampled stream.
  source: Source,
  /// The ratio from its rate to the frame's, when it differs.
  ratio: Option<Ratio>,
}

impl Plan {
  /// The source, its stream resampled when planned.
  fn open(mut self, view: &View) -> Result<Source, ViewError> {
    if let Some(ratio) = self.ratio {
      self.source.resampled = Some(view.resampled(self.source.position, self.source.stream, ratio)?);
    }

    Ok(self.source)
  }
}

/// The kept channels, the frame's rate and each selected recording's plan, checked against `signal`.
///
/// # Errors
///
/// [`ViewError::Request`] naming the first recording that does not fit.
fn plan(epochs: &Epochs, signal: &Signal, subjects: &[String]) -> Result<(Vec<String>, f64, Vec<Plan>), ViewError> {
  let refuse = |recording: &the_ir::Recording, what: String| {
    let id = &recording.meta().id;
    ViewError::Request(format!("recording {}/{}: {what}", id.subject, id.task))
  };

  let mut names: Option<Vec<String>> = None;
  let mut plain: Option<Vec<String>> = None;
  let mut rates = BTreeSet::new();
  let mut plans = Vec::with_capacity(epochs.opened().len());

  for (position, stream, recording) in epochs.opened() {
    let meta = &recording.streams()[*stream].meta;
    // Names, kinds and units: a channel of one name measured otherwise in another recording is another channel.
    let these: Vec<String> = kept(meta.kind, &meta.montage)
      .into_iter()
      .map(|(column, name)| {
        let channel = &meta.montage.channels[column];
        format!("{name} ({:?}, {:?})", channel.kind, channel.unit)
      })
      .collect();

    match &names {
      None => {
        plain = Some(
          kept(meta.kind, &meta.montage)
            .into_iter()
            .map(|(_, name)| name.to_owned())
            .collect(),
        );
        names = Some(these);
      }
      Some(first) if *first != these => {
        return Err(refuse(
          recording,
          format!("its kept channels {these:?} differ from the first recording's {first:?}"),
        ));
      }
      Some(_) => {}
    }

    let kept = Kept::new(meta.kind, &meta.montage, signal.reference_of()).map_err(|why| refuse(recording, why))?;

    let ratio = match signal.rate_hz() {
      None => None,
      Some(to) => {
        Some(Ratio::between(meta.rate_hz, to).map_err(|why| refuse(recording, why))?).filter(|r| !r.is_identity())
      }
    };

    rates.insert(meta.rate_hz.to_bits());

    let id = &recording.meta().id;

    let subject = if id.aggregate {
      UNSET
    } else {
      subjects
        .binary_search(&id.subject)
        .ok()
        .and_then(|at| u32::try_from(at).ok())
        .unwrap_or(UNSET)
    };

    plans.push(Plan {
      source: Source {
        position: *position,
        stream: *stream,
        recording: Arc::clone(recording),
        channels: meta.montage.channels.len(),
        kept,
        resampled: None,
        subject,
      },
      ratio,
    });
  }

  let rate_hz = match signal.rate_hz() {
    Some(to) => to,
    None if rates.len() <= 1 => rates.first().map_or(0.0, |&bits| f64::from_bits(bits)),
    None => {
      let listed: Vec<String> = rates.iter().map(|&bits| f64::from_bits(bits).to_string()).collect();

      return Err(ViewError::Request(format!(
        "the selected recordings have rates {} Hz; give the frame a rate",
        listed.join(", ")
      )));
    }
  };

  Ok((plain.unwrap_or_default(), rate_hz, plans))
}

impl Frame {
  /// The frame over `sources`, its per-epoch values derived on all cores.
  fn derive(
    store: Store,
    epochs: Epochs,
    signal: Signal,
    channels: Vec<String>,
    rate_hz: f64,
    subjects: Vec<String>,
    sources: Vec<Source>,
  ) -> Self {
    let tables = epochs.tables();
    let positions = tables.ranges().len();

    let mut source_at = vec![UNSET; positions];

    for (index, source) in sources.iter().enumerate() {
      source_at[source.position] = u32::try_from(index).unwrap_or(UNSET);
    }

    // Each source's event texts, fetched once; a recording whose table does not read has none.
    let texts: Vec<&[[u64; event_text::WIDTH]]> = sources
      .iter()
      .map(|source| source.recording.event_texts().unwrap_or(&[]))
      .collect();

    let (segments, rows) = (tables.segments(), tables.epochs());

    let derived: Vec<(u32, u32, u64)> = rows
      .par_iter()
      .map(|row| {
        let index = source_at.get(at(row[epoch::RECORDING])).copied().unwrap_or(UNSET);
        let Some(source) = sources.get(index as usize) else {
          return (UNSET, 0, NO_TEXT);
        };

        let first = at(row[epoch::FIRST]);

        let length: usize = segments[first..first + at(row[epoch::COUNT])]
          .iter()
          .map(|segment| source.len(segment).unwrap_or(0))
          .sum();

        let text = texts[index as usize]
          .get(at(row[epoch::GROUP]))
          .map_or(NO_TEXT, |found| found[event_text::TEXT]);

        (index, u32::try_from(length).unwrap_or(u32::MAX), text)
      })
      .collect();

    let source_of: Arc<[u32]> = derived.iter().map(|d| d.0).collect();
    let lengths: Arc<[u32]> = derived.iter().map(|d| d.1).collect();
    let texts: Arc<[u64]> = derived.iter().map(|d| d.2).collect();

    let all: Arc<[u32]> = (0..source_of.len())
      .into_par_iter()
      .filter(|&row| source_of[row] != UNSET)
      .map(|row| u32::try_from(row).unwrap_or(UNSET))
      .collect::<Vec<_>>()
      .into();

    let resampled: Vec<Key> = sources
      .iter()
      .filter_map(|source| source.resampled.as_ref().map(|r| r.key()))
      .collect();

    let mut frame = Self {
      id: epochs.key(),
      base: epochs.key(),
      store,
      epochs,
      signal,
      channels,
      rate_hz,
      subjects,
      sources: sources.into(),
      resampled,
      source_of,
      lengths,
      texts,
      all,
      fold: None,
    };

    frame.id = frame.identity();
    frame.base = frame.id;

    frame
  }

  /// The key naming everything the frame was derived from: the dataset, the epochs, the signal, the selected
  /// recordings, the resampled artifacts and the fold.
  fn identity(&self) -> Key {
    let positions: Vec<usize> = self.sources.iter().map(|source| source.position).collect();
    let fold = self.fold.as_ref().map(Folded::identity);

    let mut recipe = Recipe::new("view.frame", producer!("the-view/frame", FRAME_VERSION))
      .input(self.epochs.dataset())
      .input(self.epochs.key())
      .inputs(self.resampled.iter().copied());

    if let Some((masks, splits, _)) = fold {
      recipe = recipe.input(masks).input(splits);
    }

    // The parameters are a signal (finite rates only, checked when the frame was made), positions and a fold.
    recipe
      .params(&(&self.signal, positions, fold.map(|(_, _, index)| index)))
      .map_or(self.epochs.key(), |recipe| recipe.key())
  }

  /// The key naming everything the frame was derived from; a fit carries the key of the frame it was made in.
  #[must_use]
  pub fn id(&self) -> Key {
    self.id
  }

  /// The store the frame's fits are written to.
  pub(crate) fn store(&self) -> &Store {
    &self.store
  }

  /// The frame's id without its fold: the same in every fold of one frame.
  #[must_use]
  pub fn base_id(&self) -> Key {
    self.base
  }

  /// The epochs the frame reads.
  #[must_use]
  pub fn epochs(&self) -> &Epochs {
    &self.epochs
  }

  /// How the frame reads samples.
  #[must_use]
  pub fn signal(&self) -> &Signal {
    &self.signal
  }

  /// The kept channels' names, in output order.
  #[must_use]
  pub fn channels(&self) -> &[String] {
    &self.channels
  }

  /// The rate of every row the frame reads, in Hz.
  #[must_use]
  pub fn rate_hz(&self) -> f64 {
    self.rate_hz
  }

  /// The dataset's subjects, sorted: a subject index here and in a batch is a row of this list, as in a split.
  #[must_use]
  pub fn subjects(&self) -> &[String] {
    &self.subjects
  }

  /// Every epoch of the selected recordings, as rows of the epochs table, rising.
  #[must_use]
  pub fn all(&self) -> &[u32] {
    &self.all
  }

  /// The epochs in `role` in the frame's fold, as rows of the epochs table, rising; empty outside a fold.
  #[must_use]
  pub fn role(&self, role: Role) -> &[u32] {
    self.fold.as_ref().map_or(&[], |fold| fold.role(role))
  }

  /// The fold's index in its split, when the frame is in one.
  #[must_use]
  pub fn fold_index(&self) -> Option<usize> {
    self.fold.as_ref().map(|fold| fold.index)
  }

  /// Epoch `row`'s length in rows at the frame's rate; `None` for an epoch the frame does not hold.
  #[must_use]
  pub fn length(&self, row: u32) -> Option<usize> {
    self.holds(row).then(|| self.lengths[row as usize] as usize)
  }

  /// Every epoch row's length at the frame's rate, indexed by row; 0 for an epoch the frame does not hold.
  ///
  /// A sampler buckets by these.
  #[must_use]
  pub fn lengths(&self) -> &[u32] {
    &self.lengths
  }

  /// Epoch `row`'s subject, as a row of [`subjects`](Self::subjects); `None` for an epoch the frame does not hold or
  /// one of an aggregate recording.
  #[must_use]
  pub fn subject(&self, row: u32) -> Option<u32> {
    self
      .source(row)
      .map(|source| source.subject)
      .filter(|&subject| subject != UNSET)
  }

  /// Epoch `row`'s text: the content id of its group event's text (the anchors' parent, or the anchor), which
  /// [`Dataset::texts`](the_ir::Dataset::texts) turns into words; `None` when it has none.
  #[must_use]
  pub fn text(&self, row: u32) -> Option<u64> {
    self.texts.get(row as usize).copied().filter(|&text| text != NO_TEXT)
  }

  /// Epoch `row`'s role in the frame's fold; `None` outside a fold or for an epoch without one.
  #[must_use]
  pub fn role_of(&self, row: u32) -> Option<Role> {
    self.fold.as_ref()?.role_of(row)
  }

  /// Whether the frame holds epoch `row`.
  #[must_use]
  pub fn holds(&self, row: u32) -> bool {
    self.source_of.get(row as usize).is_some_and(|&source| source != UNSET)
  }

  /// The source of epoch `row`, if the frame holds it.
  pub(crate) fn source(&self, row: u32) -> Option<&Source> {
    self.sources.get(*self.source_of.get(row as usize)? as usize)
  }

  /// The fold, when the frame is in one.
  pub(crate) fn folded(&self) -> Option<&Folded> {
    self.fold.as_ref()
  }

  /// Reads epoch `row` into `out` (`length x channels`, row-major) and each row's validity into `valid`: the kept
  /// channels, resampled and re-referenced; an invalid row reads zero.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`] if the frame does not hold the epoch or the buffers are not its size, and as the IR
  /// fails.
  pub(crate) fn prepare(&self, row: u32, out: &mut [f32], valid: &mut [u8]) -> Result<(), ViewError> {
    let source = self
      .source(row)
      .ok_or_else(|| ViewError::Request(format!("epoch row {row} is not in the frame")))?;
    let (width, length) = (self.channels.len(), self.lengths[row as usize] as usize);

    if out.len() != length * width || valid.len() != length {
      return Err(ViewError::Request(format!(
        "epoch row {row}: buffers do not hold {length} rows"
      )));
    }

    let tables = self.epochs.tables();
    let found = tables.epochs()[row as usize];
    let first = at(found[epoch::FIRST]);
    let segments: &[[i64; segment::WIDTH]] = &tables.segments()[first..first + at(found[epoch::COUNT])];

    let (mut out_rows, mut flags) = (out.chunks_exact_mut(width.max(1)), valid.iter_mut());

    for segment in segments {
      let input = source.rows(segment)?;

      for (input_row, (out_row, flag)) in input
        .chunks_exact(source.channels)
        .zip(out_rows.by_ref().zip(flags.by_ref()))
      {
        let ok = source.kept.row(input_row, out_row);

        if !ok {
          out_row.fill(0.0);
        }

        *flag = u8::from(ok);
      }
    }

    Ok(())
  }
}
