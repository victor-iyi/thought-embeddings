//! The learning rate as a pure function of the update index: no scheduler object, nothing to save.

use crate::parts::SchedulePart;

/// The learning rate at update `update` of `total`, peaking at `peak`.
///
/// For [`SchedulePart::WarmupCosine`] with `w = floor(warmup * total)`:
///
/// ```text
/// lr(u) = peak (u + 1) / w                                                   u < w
/// lr(u) = peak (floor + (1 - floor) (1 + cos(pi (u - w) / (total - w))) / 2)   otherwise
/// ```
///
/// An update at or past `total` stays at the floor. [`SchedulePart::Constant`] is `peak` throughout.
///
/// # Examples
///
/// ```
/// use the_train::optim::rate;
/// use the_train::parts::{SchedulePart, WarmupCosine};
///
/// let schedule = SchedulePart::WarmupCosine(WarmupCosine { warmup: 0.1, floor: 0.01 });
///
/// assert!((rate(&schedule, 1e-3, 0, 100) - 1e-4).abs() < 1e-18, "the first warm-up update");
/// assert!((rate(&schedule, 1e-3, 10, 100) - 1e-3).abs() < 1e-18, "the peak, where the cosine starts");
/// ```
#[must_use]
pub fn rate(schedule: &SchedulePart, peak: f64, update: u64, total: u64) -> f64 {
  match schedule {
    SchedulePart::Constant(_) => peak,
    SchedulePart::WarmupCosine(shape) => {
      let warm = warmup_updates(shape.warmup, total);

      if update < warm {
        return peak * real(update + 1) / real(warm);
      }

      let span = total.saturating_sub(warm);
      let progress = if span == 0 {
        1.0
      } else {
        real((update - warm).min(span)) / real(span)
      };

      peak * (shape.floor + (1.0 - shape.floor) * (1.0 + (std::f64::consts::PI * progress).cos()) / 2.0)
    }
  }
}

/// `floor(share * total)`: the warm-up's updates.
fn warmup_updates(share: f64, total: u64) -> u64 {
  #[expect(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "the floor of a share of a count: non-negative and at most the count"
  )]
  let warm = (share.clamp(0.0, 1.0) * real(total)).floor() as u64;

  warm.min(total)
}

/// `value` as an f64.
fn real(value: u64) -> f64 {
  #[expect(clippy::cast_precision_loss, reason = "update counts are far below 2^52")]
  let value = value as f64;

  value
}
