//! A recipe lowered into the view's own specs: the [`Epoch`] its view cuts, the [`Signal`] it reads, the [`Fit`] its
//! fit slot asks for, and the IR's [`EventKind`] of its unit.

use the_ir::EventKind;
use the_verdict::artifacts::text::TextLevel;
use the_view::{Epoch, Fit, Signal};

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

  /// How the view reads its stream: the reference, and the rate when it is not each recording's own.
  #[must_use]
  pub fn signal(&self) -> Signal {
    let signal = Signal::default().reference(self.view.reference().clone());
    let rate = self.view.rate_hz();

    if rate > 0.0 { signal.rate(rate) } else { signal }
  }

  /// The fit the fit slot asks for, `None` for `fit.kind = "none"`.
  #[must_use]
  pub fn fit_spec(&self) -> Option<Fit> {
    match &self.fit {
      FitPart::NoFit(_) => None,
      FitPart::ZScore(_) => Some(Fit::zscore()),
      FitPart::Euclidean(fit) => Some(Fit::euclidean(fit.shrinkage)),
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
