use std::time::Instant;

use the_runs::list::State;

use super::{Jobs, PausedBy, Refused};
use crate::ops::action::Planned;
use crate::ops::job::JobState;
use crate::ops::{FINISHED, Kind, QUEUED};

/// A planned `store status`.
fn planned() -> Planned {
  Planned {
    kind: Kind::StoreStatus,
    label: "Store status".to_owned(),
    args: vec!["store".to_owned(), "status".to_owned()],
    run: None,
    target: None,
    slots: 1,
  }
}

/// A planned `train run`.
fn training() -> Planned {
  Planned {
    kind: Kind::TrainRun,
    ..planned()
  }
}

#[test]
fn jobs_past_the_limit_queue_and_start_in_order_as_slots_free() {
  let jobs = Jobs::new(1, 2);

  let admitted: Vec<_> = (0..4)
    .map(|_| {
      jobs
        .admit(planned(), vec!["the".to_owned()])
        .map(|admitted| admitted.start)
    })
    .collect();

  assert_eq!(admitted, [Ok(true), Ok(true), Ok(false), Ok(false)]);
  assert_eq!(jobs.next_queued(), None, "no slot is free");

  jobs.ended("j1", Some(0));

  assert_eq!(jobs.next_queued().as_deref(), Some("j3"), "the oldest queued first");
  assert_eq!(jobs.next_queued(), None);
  assert_eq!(jobs.view("j1").map(|view| view.state), Some(JobState::Succeeded));

  let newest_first: Vec<String> = jobs.views().into_iter().map(|view| view.id.to_string()).collect();
  assert_eq!(newest_first, ["j4", "j3", "j2", "j1"]);
}

#[test]
fn the_queue_and_the_finished_jobs_are_bounded() {
  let jobs = Jobs::new(1, 1);

  for _ in 0..=QUEUED {
    assert!(jobs.admit(planned(), Vec::new()).is_ok());
  }

  assert_eq!(
    jobs.admit(planned(), Vec::new()).err(),
    Some(Refused::Full),
    "one runs and {QUEUED} wait: no more"
  );

  for n in 1..=(QUEUED as u64 + 1) {
    jobs.ended(&format!("j{n}"), Some(1));
  }

  for _ in 0..FINISHED {
    let admitted = jobs.admit(planned(), Vec::new()).expect("a slot is free");
    jobs.ended(&admitted.view.id, Some(0));
  }

  assert_eq!(jobs.views().len(), FINISHED, "only the newest finished are kept");
}

#[test]
fn a_cancelled_job_ends_cancelled_whatever_its_status_and_a_queued_one_at_once() {
  let jobs = Jobs::new(1, 1);
  let _ = jobs.admit(planned(), Vec::new());
  let _ = jobs.admit(planned(), Vec::new());

  assert!(!jobs.cancel_asked("j1"), "running: it ends when its process does");
  assert!(jobs.cancel_asked("j2"), "queued: cancelled at once");

  jobs.ended("j1", Some(130));

  assert_eq!(
    jobs.view("j1").map(|view| (view.state, view.exit_code)),
    Some((JobState::Cancelled, Some(130)))
  );
  assert_eq!(jobs.view("j2").map(|view| view.state), Some(JobState::Cancelled));
  assert_eq!(jobs.next_queued(), None, "a cancelled job never starts");
}

#[test]
fn output_goes_out_once_and_a_read_says_where_it_starts() -> Result<(), &'static str> {
  let jobs = Jobs::new(1, 1);
  let _ = jobs.admit(planned(), Vec::new());

  jobs.append("j1", b"one\n");
  jobs.append("j1", b"two\n");

  assert_eq!(jobs.unsent("j1"), Some(8), "announced by its end offset");
  assert_eq!(jobs.unsent("j1"), None, "sent once");

  jobs.append("j1", b"three\n");

  assert_eq!(jobs.unsent("j1"), Some(14));

  let read = jobs.log("j1", 4, 100).ok_or("the job")?;
  assert_eq!((read.from, read.to, read.text.as_str()), (4, 14, "two\nthree\n"));
  assert_eq!(jobs.view("j1").map(|view| view.log_bytes), Some(14));

  Ok(())
}

#[test]
fn a_training_job_learns_its_run_from_its_output_even_split_across_reads() -> Result<(), &'static str> {
  let jobs = Jobs::new(1, 1);
  let key = "209c86e463b434dd6d851cb62c481f03cd437447ca3f2b40208fa9111a2f2cd5";
  jobs.admit(training(), Vec::new()).map_err(|_| "admitted")?;
  jobs.admit(planned(), Vec::new()).map_err(|_| "admitted")?;

  let line = format!("INFO train run started run={key} attempt=1\n");
  let (head, tail) = line.split_at(30);

  assert!(!jobs.append("j1", head.as_bytes()), "half a line names nothing yet");
  assert!(jobs.append("j1", tail.as_bytes()), "the whole line names the run");
  assert!(!jobs.append("j1", line.as_bytes()), "learnt once");
  assert_eq!(
    jobs
      .view("j1")
      .and_then(|view| view.run)
      .map(|run| run.to_hex())
      .as_deref(),
    Some(key)
  );

  assert!(
    !jobs.append("j2", line.as_bytes()),
    "a job that trains no run reads no run"
  );
  assert_eq!(jobs.view("j2").ok_or("the job")?.run, None);

  Ok(())
}

#[test]
fn the_time_paused_adds_up_across_pauses_and_counts_the_current_one() -> Result<(), &'static str> {
  let jobs = Jobs::new(1, 1);
  let _ = jobs.admit(planned(), Vec::new());

  jobs.paused("j1", Some(PausedBy::Signal));
  std::thread::sleep(std::time::Duration::from_millis(20));
  let pausing = jobs.view("j1").ok_or("the job")?.paused_ms;

  jobs.paused("j1", None);
  let first = jobs.view("j1").ok_or("the job")?.paused_ms;
  std::thread::sleep(std::time::Duration::from_millis(20));

  assert!(pausing >= 20, "the current pause counts: {pausing}");
  assert_eq!(
    jobs.view("j1").ok_or("the job")?.paused_ms,
    first,
    "a running job's time paused stands still"
  );

  jobs.paused("j1", Some(PausedBy::Run));
  std::thread::sleep(std::time::Duration::from_millis(20));
  jobs.ended("j1", Some(0));
  let total = jobs.view("j1").ok_or("the job")?.paused_ms;

  assert!(total >= first + 20, "a pause ends with the job: {first} then {total}");

  Ok(())
}

#[test]
fn training_jobs_and_the_others_have_slots_of_their_own() {
  let jobs = Jobs::new(1, 1);

  let started: Vec<_> = [training(), training(), planned(), planned()]
    .into_iter()
    .map(|planned| jobs.admit(planned, Vec::new()).map(|admitted| admitted.start))
    .collect();

  assert_eq!(
    started,
    [Ok(true), Ok(false), Ok(true), Ok(false)],
    "a check never waits behind a run"
  );
  assert_eq!((jobs.limit(), jobs.limits()), (2, (1, 1)));

  jobs.ended("j3", Some(0));

  assert_eq!(
    jobs.next_queued().as_deref(),
    Some("j4"),
    "the freed slot goes to the next job of its kind"
  );
  assert_eq!(jobs.next_queued(), None, "the queued run still waits for the device");
}

/// A planned `train matrix` over `slots` devices.
fn matrix(slots: usize) -> Planned {
  Planned {
    kind: Kind::TrainMatrix,
    slots,
    ..planned()
  }
}

#[test]
fn a_matrix_takes_a_training_slot_per_device_and_waits_its_turn_whole() {
  let jobs = Jobs::new(2, 1);

  let started: Vec<_> = [matrix(2), training(), matrix(usize::MAX), training()]
    .into_iter()
    .map(|planned| jobs.admit(planned, Vec::new()).map(|admitted| admitted.start))
    .collect();

  assert_eq!(
    started,
    [Ok(true), Ok(false), Ok(false), Ok(false)],
    "two devices, both the first matrix's"
  );

  jobs.ended("j1", Some(0));
  assert_eq!(jobs.next_queued().as_deref(), Some("j2"));
  assert_eq!(
    jobs.next_queued(),
    None,
    "the matrix over every device waits for both, and the run behind it does not pass it"
  );

  jobs.ended("j2", Some(0));
  assert_eq!(jobs.next_queued().as_deref(), Some("j3"));
  assert_eq!(jobs.next_queued(), None);

  jobs.ended("j3", Some(0));
  assert_eq!(jobs.next_queued().as_deref(), Some("j4"));
}

#[test]
fn a_closed_list_admits_nothing_and_hands_back_every_running_job() {
  let jobs = Jobs::new(1, 1);
  let _ = jobs.admit(training(), Vec::new());
  let _ = jobs.admit(training(), Vec::new());

  let running = jobs.close();

  assert!(
    running.iter().all(|handle| handle.kill.is_cancelled()),
    "a job admitted but not started yet is killed before it can start"
  );

  assert_eq!(
    running.iter().map(|handle| handle.id.to_string()).collect::<Vec<_>>(),
    ["j1"]
  );
  assert_eq!(
    jobs.view("j2").map(|view| view.state),
    Some(JobState::Cancelled),
    "the queued one is dropped"
  );
  assert_eq!(jobs.admit(planned(), Vec::new()).err(), Some(Refused::Closed));
  assert_eq!(jobs.active(), 1);

  jobs.ended("j1", Some(130));

  assert_eq!(jobs.view("j1").map(|view| view.state), Some(JobState::Cancelled));
  assert_eq!(jobs.active(), 0);
}

#[test]
fn a_job_follows_the_state_of_its_run_but_not_a_pause_by_signal() {
  let jobs = Jobs::new(1, 1);
  let _ = jobs.admit(training(), Vec::new());
  let state = || jobs.view("j1").map(|view| view.state);

  assert!(
    jobs.follow("j1", State::Paused, Instant::now()),
    "parked from the run's own page"
  );
  assert_eq!(state(), Some(JobState::Paused));
  assert!(
    !jobs.follow("j1", State::Paused, Instant::now()),
    "no change, no message"
  );

  assert!(jobs.follow("j1", State::Running, Instant::now()));
  assert_eq!(state(), Some(JobState::Running));

  jobs.paused("j1", Some(PausedBy::Signal));
  assert!(
    !jobs.follow("j1", State::Running, Instant::now()),
    "a stopped process writes no state"
  );
  assert_eq!(state(), Some(JobState::Paused));
}

#[test]
fn a_read_of_the_run_begun_before_a_control_of_its_job_does_not_undo_it() {
  let jobs = Jobs::new(1, 1);
  let _ = jobs.admit(training(), Vec::new());
  let state = || jobs.view("j1").map(|view| view.state);

  let before = Instant::now();
  jobs.paused("j1", Some(PausedBy::Run));

  assert!(
    !jobs.follow("j1", State::Running, before),
    "read while the pause was on its way"
  );
  assert_eq!(state(), Some(JobState::Paused));

  assert!(
    jobs.follow("j1", State::Running, Instant::now()),
    "resumed from the run's page since"
  );
  assert_eq!(state(), Some(JobState::Running));
}
