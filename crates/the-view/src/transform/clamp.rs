//! A clamp on a fitted transform's output: [`Fitted::with_clamp`], applied where the transform is.

use the_store::Key;

use super::Fitted;
use crate::error::ViewError;

/// The bound a z-scored value is clamped to by default: an artifact five deviations out is held at five, so one
/// blink or electrode pop cannot dominate a batch.
pub const Z_CLAMP: f32 = 5.0;

/// The derive-key context of a clamped fit's identity.
const CLAMP_CONTEXT: &str = "thought-embeddings the-view clamped fit v1";

impl Fitted {
  /// The same fit, its every output value held within `-limit..=limit` after the transform; the artifact is
  /// unchanged, so the clamp costs no new fit.
  ///
  /// # Errors
  ///
  /// [`ViewError::Request`] unless `limit` is finite and positive.
  ///
  /// # Examples
  ///
  /// ```
  /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
  /// use the_ir::EventKind;
  /// use the_view::{Batch, Epoch, Fit, Protocol, Signal, Split, View, Z_CLAMP, testing};
  ///
  /// let root = the_view::testing::tempdir()?;
  /// let store = the_store::Store::open(root.path())?;
  /// testing::trial_cohort(&store, "trials")?;
  ///
  /// let view = View::open(&store, "trials")?;
  /// let epochs = view.epochs(&Epoch::new(EventKind::Trial, "eeg"))?;
  /// let masks = view.masks(&epochs, EventKind::Trial)?;
  /// let splits = view.splits(&Split::new(Protocol::Loso, EventKind::Trial))?;
  /// let frame = view.frame(&epochs, &Signal::default())?.fold(&masks, &splits, 0)?;
  ///
  /// let zscore = frame.fit(&Fit::zscore())?;
  /// let clamped = zscore.clone().with_clamp(Z_CLAMP)?;
  ///
  /// assert_eq!((clamped.clamp(), clamped.key()), (Some(Z_CLAMP), zscore.key()), "one artifact");
  /// assert_ne!(clamped.identity(), zscore.identity(), "but what a model sees differs");
  /// assert!(zscore.clone().with_clamp(0.0).is_err());
  /// # Ok(())
  /// # }
  /// ```
  pub fn with_clamp(mut self, limit: f32) -> Result<Self, ViewError> {
    if !(limit.is_finite() && limit > 0.0) {
      return Err(ViewError::Request(format!(
        "a clamp of {limit}: it must be finite and positive"
      )));
    }

    self.clamp = Some(limit);

    Ok(self)
  }

  /// The clamp [`Fitted::with_clamp`] set, if any.
  #[must_use]
  pub fn clamp(&self) -> Option<f32> {
    self.clamp
  }

  /// What the fit does to a value, as a key: the artifact's key, joined with the clamp when one is set. Key anything
  /// made from packed values on this, not on [`Fitted::key`], which names only the stored fit.
  #[must_use]
  pub fn identity(&self) -> Key {
    let Some(limit) = self.clamp else {
      return self.key;
    };

    let mut hasher = blake3::Hasher::new_derive_key(CLAMP_CONTEXT);
    hasher.update(self.key.as_bytes());
    hasher.update(&limit.to_le_bytes());

    Key::from(hasher.finalize())
  }

  /// Holds every value of `row` within the clamp, when one is set.
  pub(super) fn clamp_row(&self, row: &mut [f32]) {
    if let Some(limit) = self.clamp {
      for value in row {
        *value = value.clamp(-limit, limit);
      }
    }
  }
}
