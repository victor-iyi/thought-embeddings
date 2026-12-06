//! A slot's pick from the walk: finished runs counted as hits (evaluated first when the options ask), runs another
//! worker claimed counted as busy, and the next free run claimed on the tier.

use the_compute::NUMERICS_EPOCH;
use the_runs::artifacts::report_recipe;
use the_runs::claims::{Claimer, Note, Taken};
use the_runs::list::State;

use super::settle::settle;
use super::tail::Entry;
use super::{Pick, Worker};
use crate::error::TrainError;
use crate::lifecycle::{FinishedRun, find_finished};
use crate::plan::PlannedRun;

impl<'w> Worker<'w> {
  /// The next run to train: finished ones are counted as hits, claimed ones as busy, each in `found` in pick order;
  /// `None` when the walk is over.
  ///
  /// # Errors
  ///
  /// The store's errors, and the claims' for a caller's own mistake.
  pub(super) fn pick(&self, found: &mut Vec<Entry>) -> Result<Option<Pick<'w>>, TrainError> {
    loop {
      let index = {
        let mut shared = self.shared();

        if shared.ended || self.cancel.is_cancelled() {
          return Ok(None);
        }

        let Some(index) = shared.walk.next() else {
          return Ok(None);
        };

        index
      };
      let run = &self.plan.runs[index];

      if self.reading.manifest(&run.key)?.is_some() {
        self.hit(run, found)?;
        continue;
      }

      let Some(tier) = self.tier else {
        return Ok(Some(self.busy(Pick {
          index,
          run,
          claimer: None,
        })));
      };

      let claimer = Claimer::new(tier, run.key, &self.options.owner).with_lifetime(self.steering.lifetime);
      let note = Note {
        status: Some(State::Claimed),
        ..Note::default()
      };

      match claimer.claim(&note)? {
        Taken::Mine | Taken::TakenOver { .. } => {
          return Ok(Some(self.busy(Pick {
            index,
            run,
            claimer: Some(claimer),
          })));
        }
        Taken::Theirs(holder) => {
          tracing::info!(run = %run.name, holder = %holder.who(), host = %holder.host, "run claimed by another worker");
          found.push(Entry::Busy(run.key));
        }
        Taken::Unsupported => {
          if self
            .shared()
            .walk
            .permute(index, &self.options.owner, self.plan.runs.len())
          {
            tracing::info!(
              owner = %self.options.owner,
              "the tier keeps no claims: this worker walks the plan in an order of its own, seeded by its name"
            );
            continue;
          }

          return Ok(Some(self.busy(Pick {
            index,
            run,
            claimer: None,
          })));
        }
      }
    }
  }

  /// Counts one more slot as busy with `pick`.
  fn busy(&self, pick: Pick<'w>) -> Pick<'w> {
    self.shared().busy += 1;

    pick
  }

  /// Counts `run` as a hit in `found`, evaluating it first when the options ask and no held-out report exists yet; a
  /// record this store holds and the tier lacks is pushed.
  ///
  /// # Errors
  ///
  /// The store's errors.
  fn hit(&self, run: &PlannedRun, found: &mut Vec<Entry>) -> Result<(), TrainError> {
    // The report's key alone answers whether there is work: the record, maybe the tier's, is fetched only for it.
    if self.options.evaluate
      && self
        .reading
        .manifest(&report_recipe(&run.key, NUMERICS_EPOCH)?.key())?
        .is_none()
      && let Some(done) = find_finished(&self.reading, &run.key)?
    {
      // The evaluation embeds on the device, so it counts as busy: no other slot cleans the allocator under it.
      self.shared().busy += 1;
      found.extend(self.evaluated(&done));
      self.idle(run);
    }

    if self.tier.is_some() && self.reading.without_tier().manifest(&run.key)?.is_some() {
      found.extend(self.pushed(run));
    }

    found.push(Entry::Hit(run.key));

    Ok(())
  }

  /// Puts `run`'s record on the tier when it is not there yet; the entry that lists it as unpushed when it is not.
  pub(super) fn pushed(&self, run: &PlannedRun) -> Option<Entry> {
    if settle(&self.reading, &run.key) {
      return None;
    }

    tracing::warn!(run = %run.name, "the record is not on the tier: other machines will not see the run finished");

    Some(Entry::Unpushed(run.key))
  }

  /// Evaluates a finished run on its held-out subject; a failure is an entry against the run, never the walk's end.
  fn evaluated(&self, done: &FinishedRun) -> Option<Entry> {
    let error = crate::evaluate(&self.reading, done, self.compute, self.cancel).err()?;

    Some(Entry::evaluation(done, &error))
  }
}
