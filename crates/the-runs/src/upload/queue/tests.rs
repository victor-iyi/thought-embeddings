//! The upload queue's order, and which queued states a newer one replaces, without a tier.

use the_store::Key;

use super::{Item, Queue, StateKind, Waiting};

/// A state of `kind` named by `name`.
fn state(name: &str, kind: StateKind) -> Waiting {
  Waiting {
    state: Key::from(blake3::hash(name.as_bytes())),
    kind,
    best: None,
  }
}

/// The kinds of the queued states, oldest first.
fn kinds(queue: &Queue) -> Vec<StateKind> {
  queue.states.iter().map(|waiting| waiting.kind).collect()
}

#[test]
fn a_pause_then_an_end_arriving_while_a_state_is_in_flight_are_both_kept() {
  let mut queue = Queue::default();
  let flying = state("flying", StateKind::Cadence);

  queue.enqueue(flying);
  queue.in_flight = Some(Item::State(flying.state));
  queue.enqueue(state("pause", StateKind::Pause));
  queue.enqueue(state("end", StateKind::End));

  assert_eq!(kinds(&queue), [StateKind::Cadence, StateKind::Pause, StateKind::End]);
  assert_eq!((queue.counts.replaced, queue.counts.passed_over), (0, 0));
}

#[test]
fn a_newer_cadence_state_replaces_a_queued_one_and_is_passed_over_when_none_can_move() {
  let mut queue = Queue::default();
  let flying = state("flying", StateKind::Cadence);

  queue.enqueue(flying);
  queue.in_flight = Some(Item::State(flying.state));
  queue.enqueue(state("second", StateKind::Cadence));
  queue.enqueue(state("third", StateKind::Cadence));

  assert_eq!(queue.counts.replaced, 1, "the queued cadence state went");
  assert_eq!(queue.states[1].state, state("third", StateKind::Cadence).state);

  queue.enqueue(state("stop", StateKind::Stop));
  queue.enqueue(state("fourth", StateKind::Cadence));

  assert_eq!(kinds(&queue), [StateKind::Cadence, StateKind::Stop]);
  assert_eq!(
    queue.counts.replaced, 2,
    "the stop state took the queued cadence state's place"
  );
  assert_eq!(
    queue.counts.passed_over, 1,
    "the newest cadence state, not a queued one"
  );
}

#[test]
fn while_the_tier_fails_a_newer_pause_state_replaces_the_queued_one_and_a_stop_and_an_end_are_never_dropped() {
  let mut queue = Queue::default();
  let stuck = state("stuck", StateKind::Cadence);

  // The cadence state was in flight and its push failed: it waits as the retry, and nothing leaves the queue.
  queue.enqueue(stuck);
  queue.retry = Some(Item::State(stuck.state));

  for pause in 1..=5 {
    queue.enqueue(state(&format!("pause {pause}"), StateKind::Pause));
  }

  assert_eq!(kinds(&queue), [StateKind::Cadence, StateKind::Pause]);
  assert_eq!(queue.states[0].state, stuck.state, "the retried state stays");
  assert_eq!(
    queue.states[1].state,
    state("pause 5", StateKind::Pause).state,
    "the newest pause state is the one kept"
  );
  assert_eq!((queue.counts.replaced, queue.counts.passed_over), (4, 0));

  queue.enqueue(state("stop", StateKind::Stop));
  queue.enqueue(state("pause 6", StateKind::Pause));
  queue.enqueue(state("end", StateKind::End));

  assert_eq!(
    kinds(&queue),
    [StateKind::Cadence, StateKind::Stop, StateKind::Pause, StateKind::End]
  );
  assert!(queue.states.len() <= super::STATES_HELD);
  assert_eq!(queue.counts.replaced, 5, "only pause states were taken out");
}
