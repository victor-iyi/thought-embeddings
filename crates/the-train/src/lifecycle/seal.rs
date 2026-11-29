//! Publishing states and sealing segments: a best that waits rides along, weights only, with the next full state;
//! then the segment that names both, the pins and the uploader.

use std::time::Instant;

use serde_json::{Map, Value, json};
use the_runs::artifacts::{CURSOR, publish_state};
use the_runs::attempt::{self as protocol, Seal};
use the_runs::event::{Event, Why};
use the_runs::pins::Keep;
use the_runs::upload::StateKind;
use the_store::Artifact;

use super::attempt::{Attempt, Sealed};
use super::{Best, LifecycleError, Point, Snapshot, StatePart};
use crate::error::TrainError;
use crate::recipe;

impl Attempt<'_> {
  /// Publishes a state for `why` (with a waiting best riding along) and seals the segment that names it.
  ///
  /// # Errors
  ///
  /// The program's errors, the store's, and the journal's; a segment another writer sealed first is
  /// [`the_runs::RunsError::Superseded`].
  pub(super) fn seal(&mut self, why: Why) -> Result<(), TrainError> {
    let (state, best) = self.publish_states(why)?;

    self.seal_segment(why, &state, best.as_ref())
  }

  /// Publishes the waiting best as a `Weights` state, then a full state of the current unit, both read before either
  /// is published. Returns the full state and the best with its unit.
  ///
  /// # Errors
  ///
  /// The program's errors and the store's.
  pub(super) fn publish_states(&mut self, why: Why) -> Result<(Artifact, Option<(Artifact, u64)>), TrainError> {
    // A best the program keeps on its device is read in the same read as the full state.
    let pending = self.pending_best.take();
    let kept = matches!(pending, Some((_, Best::Kept)));
    let (snapshot, kept_best) = self.program()?.snapshot_with_best(StatePart::Full, kept)?;

    let waiting = match pending {
      Some((unit, Best::Taken(weights))) => Some((unit, weights)),
      Some((unit, Best::Kept)) => Some((unit, kept_best.ok_or(LifecycleError::BestLost { unit })?)),
      None => None,
    };

    let best = match waiting {
      Some((unit, weights)) => {
        let state = self.publish(unit, StatePart::Weights, weights, Why::Best)?;
        self.selection.published(state.manifest.key);
        self.life.at(Point::BestPublished { unit })?;

        Some((state, unit))
      }
      None => None,
    };

    let state = self.publish(self.unit, StatePart::Full, snapshot, why)?;
    self.life.at(Point::StatePublished { unit: self.unit, why })?;

    Ok((state, best))
  }

  /// Seals the open stretch as the segment after the last one, naming `state` and `best`, as every attempt does
  /// ([`protocol::seal`]: the segment, the pins, then the `sealed` line unless the run stops or ends); hands the
  /// segment to the uploader.
  ///
  /// # Errors
  ///
  /// The store's and the journal's errors; [`the_runs::RunsError::Superseded`] when another writer sealed this
  /// ordinal after the same segment.
  pub(super) fn seal_segment(
    &mut self,
    why: Why,
    state: &Artifact,
    best: Option<&(Artifact, u64)>,
  ) -> Result<(), TrainError> {
    let seal = Seal {
      why,
      unit: self.unit,
      state: Some(state),
      best: best.map(|(best, unit)| (best, *unit)),
      keep: keep(self.life.exec.checkpoint.keep),
    };
    let sealed = protocol::seal(&self.life.store, &mut self.joined, &mut self.sink, self.id.epoch, &seal)?;
    let segment = &sealed.segment;

    // The best a state names is the selection's, ridden along now or published at an earlier seal: a store that
    // restores the state on another machine reads its cursor's best from the tier, so it is pushed before the state.
    self.uploader.segment(
      segment.manifest.key,
      Some((state.manifest.key, kind(why))),
      best
        .map(|(best, _)| best.manifest.key)
        .or_else(|| self.selection.best_state()),
    );

    self.sealed.push(Sealed {
      ordinal: sealed.ordinal,
      key: segment.manifest.key,
      output: segment.manifest.output,
      state: (state.manifest.key, state.manifest.output, self.unit),
      best: best.map(|(best, unit)| (best.manifest.key, best.manifest.output, *unit)),
      why,
      lost: sealed.lost,
    });
    self.last_state = Some(state.clone());
    self.cadence_from = (Instant::now(), self.unit);

    self.life.at(Point::Sealed {
      ordinal: sealed.ordinal,
    })
  }

  /// Publishes `snapshot` as the state of `unit`: its files, `cursor.json` and `card.json`; writes its `state` line.
  ///
  /// # Errors
  ///
  /// The store's and the journal's errors.
  fn publish(&mut self, unit: u64, part: StatePart, snapshot: Snapshot, why: Why) -> Result<Artifact, TrainError> {
    let started = Instant::now();

    let cursor = self.cursor(unit, snapshot.cursor)?;
    let card = self.state_card(unit, part, &snapshot.weights, &snapshot.extra);

    let mut files = snapshot.files;
    files.push((
      CURSOR.to_owned(),
      serde_json::to_vec_pretty(&cursor).map_err(the_runs::RunsError::Encode)?,
    ));

    let (state, _) = publish_state(
      &self.life.store,
      &self.key,
      unit,
      &self.joined.attempt,
      part,
      self.id.epoch,
      files,
      &card,
    )?;

    let wall_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    self.sink.emit(
      self.unit,
      Event::State {
        state: state.manifest.key,
        output: state.manifest.output,
        weights: snapshot.weights,
        unit,
        part,
        bytes: state.manifest.total_bytes(),
        wall_ms,
        why,
      },
    )?;

    Ok(state)
  }

  /// The program's cursor with the lifecycle's two fields, `units` and `selection`; a cursor that is not an object
  /// is kept under `program_state`.
  ///
  /// # Errors
  ///
  /// [`super::LifecycleError::Cursor`] if the selection does not serialise.
  fn cursor(&self, unit: u64, cursor: Value) -> Result<Value, TrainError> {
    let mut object = match cursor {
      Value::Object(object) => object,
      other => Map::from_iter([("program_state".to_owned(), other)]),
    };

    let name = self.id.open.unit.clone();
    object.insert(
      "units".to_owned(),
      json!({ "unit": name, "done": unit, "total": self.total }),
    );
    object.insert("selection".to_owned(), self.selection.cursor()?);

    Ok(Value::Object(object))
  }

  /// A state's card: the run's card with the run, the unit, the part, the attempt, what it restored and whether the
  /// host evaluates the finished run.
  ///
  /// # Examples
  ///
  /// Every state the lifecycle seals carries one; the test
  /// `a_resumed_run_is_evaluated_on_its_held_out_subject_only_when_its_start_asked` in `tests/resume.rs` reads its
  /// evaluation choice back through [`crate::host::resumable`].
  fn state_card(&self, unit: u64, part: StatePart, weights: &the_store::Key, extra: &[the_store::Key]) -> Value {
    let mut card = match &self.id.card {
      Value::Object(object) => object.clone(),
      _ => Map::new(),
    };

    let fields = [
      ("run", json!(self.key)),
      ("unit", json!(unit)),
      ("part", json!(part)),
      ("bill", json!(self.id.bill)),
      (
        "attempt",
        json!({ "number": self.joined.attempt.number, "id": self.joined.attempt.id }),
      ),
      ("parent", json!(self.joined.attempt.restored)),
      ("weights", json!(weights)),
      ("extra", json!(extra)),
      (super::EVALUATE_FIELD, json!(self.life.evaluate)),
    ];

    for (name, value) in fields {
      card.insert(name.to_owned(), value);
    }

    Value::Object(card)
  }
}

/// The pins' word for the exec settings' `keep`.
pub(super) const fn keep(keep: recipe::Keep) -> Keep {
  match keep {
    recipe::Keep::Best => Keep::Best,
    recipe::Keep::Last => Keep::Last,
    recipe::Keep::All => Keep::All,
  }
}

/// The uploader's word for why a state was published.
const fn kind(why: Why) -> StateKind {
  match why {
    Why::Pause => StateKind::Pause,
    Why::Stop => StateKind::Stop,
    Why::End => StateKind::End,
    Why::Cadence | Why::Request | Why::Best => StateKind::Cadence,
  }
}
