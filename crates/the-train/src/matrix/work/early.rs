//! The next run's program built from the slot thread while this run's last held-out read is on the device (opt-in,
//! one slot). The next pick is taken there, and no earlier: only when it gives the run prepared ahead, with its claim,
//! and the device has room, is that run's model built and its arena leased. Whatever the pick gives is the slot's
//! next pick, unchanged; what it found on the way is recorded after this run's entries.

use the_compute::measure::DeviceMemory;

use super::tail::Entry;
use super::{Pick, SlotParts, SlotState, Worker};
use crate::contrastive::{ContrastiveFit, Scorer};
use crate::error::TrainError;
use crate::matrix::bound::sizes;
use crate::matrix::inputs::Checked;
use crate::plan::PlannedRun;

#[cfg(all(test, feature = "testing"))]
thread_local! {
  /// The programs [`Worker::pick_early`] built on this thread.
  pub(super) static BUILT_AHEAD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The next pick, taken while the run before it read its last held-out batch.
pub(super) struct Early<'w> {
  /// The pick.
  pub(super) pick: Result<Option<Pick<'w>>, TrainError>,
  /// What the walk found before it, recorded once the run before it is.
  pub(super) found: Vec<Entry>,
}

/// A picked run's check, scorer and program, made before its turn.
pub(super) struct Ready {
  /// The run's index in the plan.
  pub(super) index: usize,
  /// Its check.
  pub(super) checked: Result<Checked, TrainError>,
  /// Its scorer, when no program took it.
  pub(super) scorer: Option<Scorer>,
  /// Its program, built on the device.
  pub(super) program: Option<ContrastiveFit>,
}

impl<'w> Worker<'w> {
  /// Whether the slot builds its next run during this run's last held-out read: the uploads overlap on, one slot, a
  /// run prepared ahead, off a rayon worker.
  pub(super) fn builds_ahead(&self, slot: &SlotState<'_, '_>) -> bool {
    self.steering.overlap.uploads
      && self.options.slots.max(1) == 1
      && slot.ahead.is_some()
      && rayon::current_thread_index().is_none()
  }

  /// Takes the next pick now, and when it is the run prepared ahead and its model fits the device, builds that run's
  /// program; the pick, what it found and what was made wait in `slot` for the slot's next turn.
  pub(super) fn pick_early<'s>(&'s self, slot: &mut SlotState<'s, 'w>) {
    let mut found = Vec::new();
    let pick = self.pick(&mut found);

    if let Ok(Some(picked)) = &pick
      && slot.ahead.as_ref().is_some_and(|ahead| ahead.index() == picked.index)
    {
      let (checked, scorer, _) = self.checked(picked.index, slot);
      let mut ready = Ready {
        index: picked.index,
        checked,
        scorer,
        program: None,
      };

      if let Ok(Checked::Ready(inputs)) = &ready.checked
        && self.fits(picked.run)
      {
        let parts = SlotParts {
          arenas: &self.arenas,
          pool: slot.pool.as_ref(),
          scorer: ready.scorer.take(),
          program: None,
        };

        // A build that fails here is made again, and fails in its place, inside the run's own lifecycle.
        match ContrastiveFit::ahead(
          &self.reading,
          inputs,
          self.compute,
          &self.options.exec,
          self.cancel,
          parts,
        ) {
          Ok(program) => {
            #[cfg(all(test, feature = "testing"))]
            BUILT_AHEAD.with(|count| count.set(count.get() + 1));

            ready.program = Some(program);
          }
          Err(error) => tracing::debug!(run = %picked.run.name, %error, "the next run's program was not built ahead"),
        }
      }

      slot.ready = Some(ready);
    }

    slot.early = Some(Early { pick, found });
  }

  /// Whether `run`'s model fits beside what the device holds now.
  fn fits(&self, run: &PlannedRun) -> bool {
    let weights = sizes(&self.reading, run).map_or(u64::MAX, |sizes| sizes.weights);

    room(
      the_compute::measure::memory(self.compute),
      self.compute.identity().memory_bytes,
      weights,
    )
  }
}

/// Whether a model of `weights` bytes fits beside `memory`, what the device's allocator holds, on a device of `total`
/// bytes: always when the backend reports no pool (Flex), never when it reports one and not its size.
pub(super) fn room(memory: Option<DeviceMemory>, total: Option<u64>, weights: u64) -> bool {
  match (memory, total) {
    (None, _) => true,
    (Some(memory), Some(total)) => memory.reserved.saturating_add(weights) <= total,
    (Some(_), None) => false,
  }
}
