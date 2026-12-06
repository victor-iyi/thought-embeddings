//! [`TrainFrame`]: a folded frame as training may see it, the training and validation units and nothing else.

use rayon::prelude::*;
use the_store::Key;
use the_view::{Frame, NO_ROLE, Role, Splits, UNSET, UnitMembers};

use super::GuardError;
use crate::error::TrainError;

/// What training knows of one unit: its role, who read it, in which task, which stimulus, and how long it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnitInfo {
  /// [`Role::Train`] or [`Role::Validation`] in a frame training reads; in a held-out evaluation's frame any role, and
  /// `None` for a gallery-only unit (a training subject's reading of a held-out stimulus, scored only as a candidate).
  pub role: Option<Role>,
  /// The subject, a row of [`Frame::subjects`].
  pub subject: u32,
  /// The task, a row of [`Splits::task_names`].
  pub task: u32,
  /// The stimulus, a row of [`Splits::stimuli`]; [`UNSET`] for a unit without text.
  pub stimulus: u32,
  /// The content id of the unit's text (a sentence's, or a trial's label); 0 for none.
  pub text: u64,
  /// The unit's word count as written; 0 when unknown (a trial).
  pub words: u32,
}

/// A folded frame as training may see it: the units of the training and validation roles, and nothing else.
///
/// It is the one type for "what training may see": the sampler and the feed take it, and it has no accessor that
/// yields a unit or an epoch of the test or calibration role. Each unit's members are its epochs in word order.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_train::guard::TrainFrame;
/// use the_view::{Epoch, Protocol, Role, Signal, Split, View, testing};
///
/// let root = testing::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// testing::readers(&store, "readers")?;
///
/// // The IR's event kinds, by name: this crate reaches the IR through the view.
/// let sentence = || serde_json::from_value(serde_json::json!("sentence"));
/// let view = View::open(&store, "readers")?;
/// let epochs = view.epochs(&Epoch::new(sentence()?, "eeg"))?;
/// let masks = view.masks(&epochs, sentence()?)?;
/// let splits = view.splits(&Split::new(Protocol::Loso, sentence()?))?;
/// let frame = view.frame(&epochs, &Signal::default())?;
///
/// assert!(TrainFrame::new(frame.clone(), &splits).is_err(), "a frame outside a fold is refused");
///
/// let folded = frame.fold(&masks, &splits, 0)?;
/// let train = TrainFrame::new(folded.clone(), &splits)?;
///
/// assert!(!train.train().is_empty());
/// assert!(train.train().iter().all(|&unit| train.unit(unit).is_some_and(|info| info.role == Some(Role::Train))));
/// assert!(train.members(splits.members(0).role(Role::Test)[0]).is_empty(), "a held-out unit has no members here");
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct TrainFrame {
  /// The folded frame; private, so its held-out rows are out of reach.
  frame: Frame,
  /// Every unit's members, held-out units among them; read only through [`members`](Self::members).
  members: UnitMembers,
  /// The training and validation units, rising.
  units: Vec<u32>,
  /// What training knows of each of `units`, in the same order.
  info: Vec<UnitInfo>,
  /// The training units, rising.
  train: Vec<u32>,
  /// The validation units, rising.
  validation: Vec<u32>,
  /// Every member epoch of `units`, rising.
  epochs: Vec<u32>,
  /// Pairs of stimulus rows that are near-duplicates, both ways round, sorted.
  near: Vec<(u32, u32)>,
  /// The roles whose epochs may be packed, indexed by [`Role`]: training and validation, unless a held-out
  /// evaluation built this frame.
  packs: [bool; 4],
  /// Whether the fold's gallery-only units are kept, and their epochs (which have no role) may be packed: only in a
  /// held-out evaluation's frame.
  gallery: bool,
}

impl TrainFrame {
  /// Keeps the training and validation units of `frame`, a frame inside a fold of `splits`.
  ///
  /// `splits` gives the near-duplicate stimuli, which are never each other's negatives.
  ///
  /// # Errors
  ///
  /// [`GuardError::NotFolded`] for a frame outside any fold; [`GuardError::Splits`] when a unit names a stimulus row
  /// `splits` does not have.
  pub fn new(frame: Frame, splits: &Splits) -> Result<Self, TrainError> {
    let mut kept = Self::keeping(frame, &[Role::Train, Role::Validation], false)?;
    kept.near = near_pairs(&kept.info, splits)?;

    Ok(kept)
  }

  /// Every unit of `frame` whose epochs have a role, held-out ones included, and its fold's gallery-only units when
  /// `gallery`, with no near-duplicate pairs: what an embedding of the fold reads. Only
  /// [`HeldOutFrame`](super::HeldOutFrame) (with them) and [`ModelFrame`](super::ModelFrame) (without) call it, and
  /// never for training.
  ///
  /// # Errors
  ///
  /// [`GuardError::NotFolded`] for a frame outside any fold.
  pub(super) fn scoring(frame: Frame, gallery: bool) -> Result<Self, TrainError> {
    Self::keeping(frame, &Role::ALL, gallery)
  }

  /// The units of `frame` whose role is one of `roles`, and its gallery-only units when `gallery`, with no
  /// near-duplicate pairs yet.
  ///
  /// # Errors
  ///
  /// [`GuardError::NotFolded`] for a frame outside any fold.
  fn keeping(frame: Frame, roles: &[Role], gallery: bool) -> Result<Self, TrainError> {
    if frame.fold_index().is_none() {
      return Err(GuardError::NotFolded.into());
    }

    let mut packs = [false; 4];

    for &role in roles {
      packs[role as usize] = true;
    }

    let members = frame.unit_members()?;
    let kept: Vec<(u32, UnitInfo)> = members
      .units()
      .par_iter()
      .filter_map(|&unit| {
        let &first = members.of(unit).first()?;
        let role = match frame.role_of(first) {
          Some(role) if packs[role as usize] => Some(role),
          None if gallery && frame.gallery_units().binary_search(&unit).is_ok() => None,
          _ => return None,
        };

        Some((
          unit,
          UnitInfo {
            role,
            subject: frame.subject(first).unwrap_or(UNSET),
            task: frame.task(first),
            stimulus: frame.stimulus(first).unwrap_or(UNSET),
            text: frame.unit_text(first).unwrap_or(0),
            words: frame.unit_words(first),
          },
        ))
      })
      .collect();

    let (units, info): (Vec<u32>, Vec<UnitInfo>) = kept.into_iter().unzip();
    let of_role = |role: Role| -> Vec<u32> {
      units
        .iter()
        .zip(&info)
        .filter(|(_, info)| info.role == Some(role))
        .map(|(&unit, _)| unit)
        .collect()
    };
    let (train, validation) = (of_role(Role::Train), of_role(Role::Validation));

    let mut epochs: Vec<u32> = units
      .par_iter()
      .flat_map_iter(|&unit| members.of(unit).iter().copied())
      .collect();
    epochs.par_sort_unstable();

    Ok(Self {
      frame,
      members,
      units,
      info,
      train,
      validation,
      epochs,
      near: Vec::new(),
      packs,
      gallery,
    })
  }

  /// The training units, as rows of the units table, rising.
  #[must_use]
  pub fn train(&self) -> &[u32] {
    &self.train
  }

  /// The validation units, as rows of the units table, rising.
  #[must_use]
  pub fn validation(&self) -> &[u32] {
    &self.validation
  }

  /// What training knows of `unit`; `None` for a unit that is not a training or validation unit.
  #[must_use]
  pub fn unit(&self, unit: u32) -> Option<UnitInfo> {
    self.units.binary_search(&unit).ok().map(|at| self.info[at])
  }

  /// The epochs of `unit` in word order, as rows of the epochs table; empty for a unit that is not a training or
  /// validation unit.
  #[must_use]
  pub fn members(&self, unit: u32) -> &[u32] {
    if self.units.binary_search(&unit).is_ok() {
      self.members.of(unit)
    } else {
      &[]
    }
  }

  /// Every member epoch of the training and validation units, rising.
  #[must_use]
  pub fn epochs(&self) -> &[u32] {
    &self.epochs
  }

  /// Whether stimulus rows `a` and `b` are near-duplicates (never true of a stimulus and itself).
  #[must_use]
  pub fn near(&self, a: u32, b: u32) -> bool {
    self.near.binary_search(&(a, b)).is_ok()
  }

  /// The id of the folded frame: the key a fit made in it carries.
  #[must_use]
  pub fn id(&self) -> Key {
    self.frame.id()
  }

  /// The kept channels, in output order.
  #[must_use]
  pub fn channels(&self) -> &[String] {
    self.frame.channels()
  }

  /// The rate of every row, in Hz.
  #[must_use]
  pub fn rate_hz(&self) -> f64 {
    self.frame.rate_hz()
  }

  /// Epoch `row`'s length in rows; 0 for an epoch that is not a member of a training or validation unit.
  #[must_use]
  pub fn length(&self, row: u32) -> u32 {
    if self.epochs.binary_search(&row).is_ok() {
      self.frame.lengths().get(row as usize).copied().unwrap_or(0)
    } else {
      0
    }
  }

  /// The folded frame, for the feed's packing; never handed out of the crate.
  pub(crate) fn frame(&self) -> &Frame {
    &self.frame
  }

  /// Whether an epoch of role code `role` (a [`Role`] as the packed batch numbers it) may be packed from this frame.
  pub(crate) fn packs(&self, role: u8) -> bool {
    if role == NO_ROLE {
      return self.gallery;
    }

    self.packs.get(usize::from(role)).copied().unwrap_or(false)
  }

  /// Every unit kept, rising.
  pub(crate) fn units(&self) -> &[u32] {
    &self.units
  }
}

/// The near-duplicate pairs among the stimuli of `info`, both ways round, sorted.
///
/// # Errors
///
/// [`GuardError::Splits`] when a stimulus row is past the stimuli of `splits`.
fn near_pairs(info: &[UnitInfo], splits: &Splits) -> Result<Vec<(u32, u32)>, TrainError> {
  let mut stimuli: Vec<u32> = info
    .iter()
    .map(|info| info.stimulus)
    .filter(|&stimulus| stimulus != UNSET)
    .collect();
  stimuli.sort_unstable();
  stimuli.dedup();

  if let Some(&row) = stimuli.iter().find(|&&row| row as usize >= splits.stimuli().len()) {
    return Err(
      GuardError::Splits {
        stimuli: splits.stimuli().len(),
        row,
      }
      .into(),
    );
  }

  let mut pairs: Vec<(u32, u32)> = stimuli
    .iter()
    .flat_map(|&stimulus| {
      splits
        .near(stimulus)
        .iter()
        .filter(move |&&other| other != stimulus)
        .flat_map(move |&other| [(stimulus, other), (other, stimulus)])
    })
    .collect();
  pairs.sort_unstable();
  pairs.dedup();

  Ok(pairs)
}
