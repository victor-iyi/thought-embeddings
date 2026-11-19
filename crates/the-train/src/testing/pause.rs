//! [`pause_once_at`]: a hook that pauses a running run once, from another thread, and resumes it.

use std::sync::mpsc::{Receiver, channel};
use std::time::Duration;

use the_runs::control::{self, Request};
use the_runs::event::Origin;
use the_runs::live::State;
use the_store::{Key, Store};

use crate::lifecycle::{Hook, Point};

/// What the pause and the resume of [`pause_once_at`] were answered with: each request's state once acknowledged, or
/// why it was not.
pub type PauseAnswers = Receiver<(Result<State, String>, Result<State, String>)>;

/// How long a request waits to be acknowledged.
const ANSWER: Duration = Duration::from_secs(30);

// Long enough for the pause to be written before the run next reads its control, so it lands at the next boundary.
/// How long the hook holds the run once it has asked for the pause.
const LAND: Duration = Duration::from_millis(300);

/// A hook that, when the state of `unit` is published, pauses run `key` from another thread, waits `gap`, and
/// resumes it; the receiver gets both answers. Pass it with a cadence of one unit, so that state exists.
pub fn pause_once_at<'a>(store: &Store, key: Key, unit: u64, gap: Duration) -> (Hook<'a>, PauseAnswers) {
  let (sent, answers) = channel();
  let store = store.clone();
  let mut fired = false;

  let hook: Hook<'a> = Box::new(move |point| {
    if let Point::StatePublished { unit: at, .. } = point
      && at == unit
      && !fired
    {
      let (store, sent) = (store.clone(), sent.clone());
      fired = true;

      std::thread::spawn(move || {
        let paused = control::send(&store, &key, Request::Pause, Origin::Cli, ANSWER);
        std::thread::sleep(gap);
        let resumed = control::send(&store, &key, Request::Resume, Origin::Cli, ANSWER);
        let answer = |sent: Result<control::Acknowledged, the_runs::RunsError>| {
          sent.map(|ack| ack.state).map_err(|error| error.to_string())
        };

        let _ = sent.send((answer(paused), answer(resumed)));
      });

      std::thread::sleep(LAND);
    }

    Ok(())
  });

  (hook, answers)
}
