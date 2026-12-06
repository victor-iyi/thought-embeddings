//! A recipe lowered into the view's own specs: the [`Epoch`] its view cuts, the [`Signal`] it reads, the [`Fit`] its
//! fit slot asks for, and the IR's [`EventKind`] of its unit.

use the_ir::EventKind;
use the_verdict::artifacts::text::TextLevel;
use the_view::{Epoch, Fit, Per, Protocol, Signal};

use super::{Recipe, RecipeError};
use crate::parts::{FitPart, ViewPart, ViewWindow};

/// Nanoseconds in a millisecond.
const NS_PER_MS: i64 = 1_000_000;

impl Recipe {
  /// The epochs the view slot cuts from `stream`, the neural stream of the dataset (the view's own
  /// `View::stream`): one per fixated word, or one per unit event, with the window in nanoseconds.
  ///
  /// # Errors
  ///
  /// [`RecipeError::Invalid`] if the window's milliseconds do not fit in nanoseconds.
  pub fn epoch(&self, stream: &str) -> Result<Epoch, RecipeError> {
    let epoch = match &self.view {
      ViewPart::Fixation(view) => Epoch::new(EventKind::Fixation, stream).policy(view.policy),
      ViewPart::Trial(view) => Epoch::new(view.unit.event_kind(), stream),
    };

    Ok(match self.view.window() {
      ViewWindow::Extent => epoch,
      ViewWindow::OnsetMs([start, end]) => epoch.onset(nanoseconds(start)?, nanoseconds(end)?),
    })
  }

  /// The IR's event kind of the unit a reading is made of: what masks and splits place.
  #[must_use]
  pub const fn unit_kind(&self) -> EventKind {
    self.view.unit().event_kind()
  }

  /// How the view reads its stream: the channels by kind, the reference, the low-pass and the rate when they are
  /// set, and whether each epoch is demeaned.
  #[must_use]
  pub fn signal(&self) -> Signal {
    let signal = Signal::default()
      .reference(self.view.reference().clone())
      .channels(self.view.channels())
      .demean(self.view.demean());
    let (rate, lowpass) = (self.view.rate_hz(), self.view.lowpass_hz());
    let signal = if rate > 0.0 { signal.rate(rate) } else { signal };

    if lowpass > 0.0 { signal.lowpass(lowpass) } else { signal }
  }

  /// The bound a z-score's output is clamped to, when the fit slot sets one.
  #[must_use]
  pub fn clamp(&self) -> Option<f32> {
    match &self.fit {
      // The field is a recipe's f64; a clamp is a few deviations, exact in f32.
      #[expect(clippy::cast_possible_truncation, reason = "a clamp of a few deviations fits an f32")]
      FitPart::ZScore(fit) if fit.clamp > 0.0 => Some(fit.clamp as f32),
      _ => None,
    }
  }

  /// The fit the fit slot asks for, `None` for `fit.kind = "none"`; a z-score per subject when `fit.per` says so.
  #[must_use]
  pub fn fit_spec(&self) -> Option<Fit> {
    match &self.fit {
      FitPart::NoFit(_) => None,
      FitPart::ZScore(fit) => Some(Fit::zscore().per_of(fit.per)),
      FitPart::Euclidean(fit) => Some(Fit::euclidean(fit.shrinkage)),
    }
  }

  /// [`fit_spec`](Self::fit_spec) under `protocol`: a z-score asked per subject stays per subject only where every
  /// subject trains ([`Protocol::HoldOutStimuli`]); elsewhere a subject is scored with no training rows of its own, so
  /// the fit falls back to the pooled one. The fit's own report records which was made.
  ///
  /// # Examples
  ///
  /// ```
  /// use the_train::recipe::Recipe;
  /// use the_view::{Per, Protocol};
  ///
  /// let recipe = Recipe::parse("[text]\nmodel = \"tiny-bert\"\n[fit]\nkind = \"zscore\"\nper = \"subject\"\n")?;
  /// let under = |protocol| recipe.fit_spec_under(&protocol).map(|fit| fit.per());
  ///
  /// assert_eq!(under(Protocol::HoldOutStimuli { percent: 10 }), Some(Per::Subject));
  /// assert_eq!(under(Protocol::Loso), Some(Per::Pool), "the held-out subject has no training rows");
  /// # Ok::<(), the_train::error::TrainError>(())
  /// ```
  #[must_use]
  pub fn fit_spec_under(&self, protocol: &Protocol) -> Option<Fit> {
    let fit = self.fit_spec()?;
    let every_subject_trains = matches!(protocol, Protocol::HoldOutStimuli { .. });

    match (&self.fit, every_subject_trains) {
      (FitPart::ZScore(_), false) => Some(fit.per_of(Per::Pool)),
      _ => Some(fit),
    }
  }

  /// The level of text the text slot embeds.
  #[must_use]
  pub const fn text_level(&self) -> TextLevel {
    self.text.level()
  }
}

/// `ms` in nanoseconds.
///
/// # Errors
///
/// [`RecipeError::Invalid`] if it does not fit in an `i64`.
pub(super) fn nanoseconds(ms: i64) -> Result<i64, RecipeError> {
  ms.checked_mul(NS_PER_MS).ok_or_else(|| RecipeError::Invalid {
    field: "view.window".to_owned(),
    reason: format!("{ms} ms is beyond what a window can span"),
  })
}
