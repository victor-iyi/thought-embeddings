//! The frame's read-only accessors: its identity, its epochs and its per-epoch values.

use the_ir::layout::NO_TEXT;
use the_store::{Cancel, Key, Store};

use super::{Folded, Frame, Source, UNSET};
use crate::epochs::Epochs;
use crate::signal::Signal;
use crate::splits::{Role, Split};

impl Frame {
  /// The key naming everything the frame was derived from; a fit carries the key of the frame it was made in.
  #[must_use]
  pub fn id(&self) -> Key {
    self.id
  }

  /// The same frame whose builds ([`fit`](Self::fit), [`band_power`](Self::band_power)) stop when `cancel` fires.
  ///
  /// A frame starts with its view's token; this replaces it for this frame and the frames made from it.
  /// A stopped build returns [`ViewError::Cancelled`](crate::error::ViewError::Cancelled) and leaves nothing
  /// published.
  #[must_use]
  pub fn with_cancel(mut self, cancel: Cancel) -> Self {
    self.cancel = cancel;

    self
  }

  /// The token the frame's builds poll.
  pub(crate) fn cancel(&self) -> &Cancel {
    &self.cancel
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

  /// The split the frame is folded in (its protocol, unit and seed), when it is in one: what a caller compares with
  /// the split a run was made in before it trusts the frame's roles.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Epoch, Protocol, Signal, Split, View, testing};
  ///
  /// let root = testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::trial_cohort(&store, "trials")?;
  ///
  /// let view = View::open(&store, "trials")?;
  /// let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  /// let masks = view.masks(&epochs, EventKind::Trial)?;
  /// let split = Split::new(Protocol::Loso, EventKind::Trial).seed(3);
  /// let frame = view.frame(&epochs, &Signal::default())?;
  ///
  /// assert_eq!(frame.split(), None, "outside any fold");
  /// assert_eq!(frame.fold(&masks, &view.splits(&split)?, 0)?.split(), Some(&split));
  /// # Ok(())
  /// # }
  /// ```
  #[must_use]
  pub fn split(&self) -> Option<&Split> {
    self.fold.as_ref().map(|fold| &fold.split)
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

  /// The row of `subject` in [`subjects`](Self::subjects), the number a split and a batch use for it; `None` for a
  /// subject the dataset does not have.
  #[must_use]
  pub fn subject_index(&self, subject: &str) -> Option<u32> {
    self
      .subjects
      .binary_search_by(|known| known.as_str().cmp(subject))
      .ok()
      .and_then(|at| u32::try_from(at).ok())
  }

  /// Epoch `row`'s unit in the frame's fold, as a row of the units table ([`Masks::units`](crate::Masks::units),
  /// [`Splits::unit_rows`](crate::Splits::unit_rows)); `None` outside a fold or for an epoch without a unit.
  #[must_use]
  pub fn unit(&self, row: u32) -> Option<u32> {
    self
      .fold
      .as_ref()
      .map(|fold| fold.unit(row))
      .filter(|&unit| unit != UNSET)
  }

  /// Epoch `row`'s stimulus in the frame's fold, as a row of [`Splits::stimuli`](crate::Splits::stimuli) (so a
  /// content id's row); `None` outside a fold or for an epoch whose unit has no text.
  #[must_use]
  pub fn stimulus(&self, row: u32) -> Option<u32> {
    self
      .fold
      .as_ref()
      .map(|fold| fold.stimulus(row))
      .filter(|&stimulus| stimulus != UNSET)
  }

  /// The text of epoch `row`'s unit: the content id of the unit event's own text (a sentence's, or a trial's
  /// label), as the split read it; `None` outside a fold or for an epoch whose unit has no text.
  ///
  /// Unlike [`text`](Self::text), this does not depend on what an anchor's group event carries: a fixation's group
  /// is its word, and a word's text need not be its sentence's.
  #[must_use]
  pub fn unit_text(&self, row: u32) -> Option<u64> {
    self.fold.as_ref()?.stimulus_id(row)
  }

  /// Epoch `row`'s text: the content id of its group event's text (the anchors' parent, or the anchor), which
  /// [`Dataset::texts`](the_ir::Dataset::texts) turns into words; `None` when it has none.
  #[must_use]
  pub fn text(&self, row: u32) -> Option<u64> {
    self.texts.get(row as usize).copied().filter(|&text| text != NO_TEXT)
  }

  /// Epoch `row`'s word: the content id of its group event's word, for an epoch of a word, a word onset or a fixation
  /// on a word (whose [`Frame::text`] is the sentence presented); `None` when the event names no one word.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_store::Store;
  /// use the_view::{Epoch, Signal, View, testing};
  ///
  /// let root = testing::tempdir()?;
  /// let store = Store::open(root.path())?;
  /// testing::cap_reading_cohort(&store, "reading", 1)?;
  ///
  /// let view = View::open(&store, "reading")?;
  /// let kind = |name: &str| serde_json::from_value(serde_json::json!(name));
  /// let epochs = view.epochs(&Epoch::new(kind("fixation")?, "eeg"))?;
  /// let frame = view.frame(&epochs, &Signal::default())?;
  /// let row = frame.all()[0];
  ///
  /// assert!(frame.word(row).is_some(), "an epoch of a fixation on a word names its word");
  /// assert_ne!(frame.word(row), frame.text(row), "and its text is the sentence presented");
  /// # Ok::<(), Box<dyn std::error::Error>>(())
  /// ```
  #[must_use]
  pub fn word(&self, row: u32) -> Option<u64> {
    self.words.get(row as usize).copied().filter(|&word| word != NO_TEXT)
  }

  /// Epoch `row`'s role in the frame's fold; `None` outside a fold or for an epoch without one.
  #[must_use]
  pub fn role_of(&self, row: u32) -> Option<Role> {
    self.fold.as_ref()?.role_of(row)
  }

  /// The gallery-only units of the frame's fold, as rows of the units table, rising: a training or validation
  /// subject's readings of a held-out stimulus, with no role, which a held-out evaluation scores only as candidates.
  /// Empty outside a fold.
  ///
  /// # Examples
  ///
  /// See [`Members::gallery`](crate::Members::gallery): a folded frame holds its fold's list.
  #[must_use]
  pub fn gallery_units(&self) -> &[u32] {
    self.fold.as_ref().map_or(&[], |fold| fold.gallery())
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
}
