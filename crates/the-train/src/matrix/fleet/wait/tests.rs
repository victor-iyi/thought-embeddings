//! The launcher's wait, with `sh -c` children standing in for workers: exits in device order, an interrupt forwarded
//! once to each child, a failed wait or a failed start that stops the others and waits for them.

use std::io;
use std::path::Path;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use the_store::Cancel;

use super::{interrupt_all, wait_all};
use crate::error::TrainError;
use crate::matrix::{MatrixError, WorkerExit};

/// How long a test lets its children run before it counts them as waited out rather than stopped.
const PATIENCE: Duration = Duration::from_secs(20);

/// A child running `script` for device `device`.
fn child(device: &str, script: &str) -> io::Result<(WorkerExit, Child)> {
  let child = Command::new("sh")
    .args(["-c", script])
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .spawn()?;

  Ok((
    WorkerExit {
      device: device.to_owned(),
      owner: format!("owner-{device}"),
      code: None,
    },
    child,
  ))
}

/// A child that counts each interrupt it gets into a file of `dir` named after `device` and exits 7 on it; left
/// alone it sleeps for half a minute, then exits 1.
fn trapping(dir: &Path, device: &str) -> io::Result<(WorkerExit, Child)> {
  let file = dir.join(device);
  let script = format!(
    "trap 'echo int >> \"{}\"; exit 7' INT; i=0; while [ $i -lt 600 ]; do sleep 0.05; i=$((i+1)); done; exit 1",
    file.display()
  );

  child(device, &script)
}

/// The interrupts the child of `device` counted in `dir`.
fn interrupts(dir: &Path, device: &str) -> usize {
  std::fs::read_to_string(dir.join(device)).map_or(0, |text| text.lines().count())
}

/// A wait that fails for a child that exits 3, as a wait the system refuses would.
fn failing_on_three(child: &mut Child) -> io::Result<ExitStatus> {
  let status = child.wait()?;

  if status.code() == Some(3) {
    return Err(io::Error::other("this child's wait is refused"));
  }

  Ok(status)
}

#[test]
fn every_exit_is_returned_in_device_order() -> Result<(), Box<dyn std::error::Error>> {
  // The last device ends first.
  let children = vec![
    child("a", "sleep 0.3; exit 2")?,
    child("b", "sleep 0.1; exit 0")?,
    child("c", "exit 5")?,
  ];

  let exits = wait_all(children, &Cancel::new(), Child::wait)?;
  let codes: Vec<(String, Option<i32>)> = exits.into_iter().map(|exit| (exit.device, exit.code)).collect();

  assert_eq!(
    codes,
    [
      ("a".to_owned(), Some(2)),
      ("b".to_owned(), Some(0)),
      ("c".to_owned(), Some(5))
    ]
  );

  Ok(())
}

#[test]
fn a_cancel_interrupts_each_child_once_and_waits() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let children = vec![trapping(dir.path(), "a")?, trapping(dir.path(), "b")?];
  let cancel = Cancel::new();
  let started = Instant::now();

  let exits = std::thread::scope(|scope| {
    let fire = cancel.clone();

    // The traps are set before the interrupt comes.
    scope.spawn(move || {
      std::thread::sleep(Duration::from_millis(300));
      fire.cancel();
    });

    wait_all(children, &cancel, Child::wait)
  })?;

  assert!(started.elapsed() < PATIENCE, "the children stopped on the interrupt");
  assert!(exits.iter().all(|exit| exit.code == Some(7)), "{exits:?}");
  assert_eq!(
    (interrupts(dir.path(), "a"), interrupts(dir.path(), "b")),
    (1, 1),
    "one interrupt each"
  );

  Ok(())
}

#[test]
fn a_failed_wait_interrupts_and_waits_for_every_other_child() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let children = vec![
    trapping(dir.path(), "a")?,
    child("b", "sleep 0.3; exit 3")?,
    trapping(dir.path(), "c")?,
  ];
  let started = Instant::now();

  match wait_all(children, &Cancel::new(), failing_on_three) {
    Err(TrainError::Matrix(MatrixError::Worker { device, reason })) => {
      println!("{device}: {reason}");
      assert_eq!(device, "b", "the device whose wait failed is named");
    }
    other => return Err(format!("a failed wait was not reported: {other:?}").into()),
  }

  assert!(started.elapsed() < PATIENCE, "the others were stopped, not waited out");
  assert_eq!((interrupts(dir.path(), "a"), interrupts(dir.path(), "c")), (1, 1));

  Ok(())
}

#[test]
fn a_failed_start_interrupts_the_started_ones() -> Result<(), Box<dyn std::error::Error>> {
  let dir = tempfile::tempdir()?;
  let children = vec![trapping(dir.path(), "a")?, trapping(dir.path(), "b")?];

  // The traps are set before the interrupt comes.
  std::thread::sleep(Duration::from_millis(300));

  let started = Instant::now();
  let exits = interrupt_all(children, &Cancel::new())?;

  assert!(started.elapsed() < PATIENCE);
  assert!(exits.iter().all(|exit| exit.code == Some(7)), "{exits:?}");
  assert_eq!((interrupts(dir.path(), "a"), interrupts(dir.path(), "b")), (1, 1));

  Ok(())
}
