//! `ahead` gives the result of the plain loop, on a pool of any size.
//!
//! The next item is produced while one is consumed.

#![expect(clippy::unwrap_used, reason = "a test fails loudly on any error")]

mod common;

use std::cell::RefCell;
use std::fs::File;
use std::io::BufReader;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, mpsc};
use std::time::Duration;

use common::{layouts, trials};
use the_adapter::ahead;
use the_adapter::mat::testing::write_mat;
use the_adapter::mat::{MatError, Position, StructArrayReader, Value};

/// How long a stage waits for the other before the test gives up: far longer than any hand-over takes.
const PATIENCE: Duration = Duration::from_secs(60);

/// Runs `work` on a rayon pool of `threads` threads.
fn on_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
  rayon::ThreadPoolBuilder::new()
    .num_threads(threads)
    .build()
    .unwrap()
    .install(work)
}

/// What the plain loop does with `items`: the items consumed before the first error, and that error.
fn plain_loop(items: &[Result<u32, String>], fail_on: Option<u32>) -> (Vec<u32>, Result<(), String>) {
  let mut seen = Vec::new();

  let result = items.iter().cloned().try_for_each(|item| {
    let item = item?;

    if fail_on == Some(item) {
      return Err(format!("consumer refused {item}"));
    }

    seen.push(item);

    Ok(())
  });

  (seen, result)
}

#[test]
fn every_outcome_equals_the_plain_loops_on_a_pool_of_any_size() {
  let ok: Vec<Result<u32, String>> = (0..40).map(Ok).collect();

  let mut broken = ok.clone();
  broken[17] = Err("producer failed at 17".to_owned());

  // (the items, the item the consumer refuses)
  let cases = [
    (Vec::new(), None),
    (ok.clone(), None),
    (ok.clone(), Some(0)),
    (ok.clone(), Some(23)),
    (ok.clone(), Some(39)),
    (broken.clone(), None),
    // The consumer fails on the item just before the producer's error: the plain loop meets the consumer's first.
    (broken.clone(), Some(16)),
    (broken, Some(30)),
  ];

  for threads in [1, 2, 4] {
    for (items, fail_on) in &cases {
      let expected = plain_loop(items, *fail_on);

      let actual = on_pool(threads, || {
        let mut seen = Vec::new();

        let result = ahead(items.iter().cloned(), |item| {
          if *fail_on == Some(item) {
            return Err(format!("consumer refused {item}"));
          }

          seen.push(item);

          Ok(())
        });

        (seen, result)
      });

      assert_eq!(actual, expected, "{threads} threads, consumer fails on {fail_on:?}");
    }
  }
}

#[test]
fn the_next_item_is_being_produced_while_one_is_consumed() {
  let (started, starts) = mpsc::channel();
  let (release, released) = mpsc::channel::<()>();

  let consumed = on_pool(2, move || {
    // The producer says when it starts on item 1 and then waits there until the consumer, holding item 0, has heard.
    let produce = (0..3_u32).map(move |item| {
      if item == 1 {
        started.send(()).unwrap();

        released
          .recv_timeout(PATIENCE)
          .map_err(|_| "the consumer never ran beside the producer")?;
      }

      Ok::<u32, &str>(item)
    });

    let mut consumed = Vec::new();

    let result = ahead(produce, |item| {
      if item == 0 {
        starts
          .recv_timeout(PATIENCE)
          .map_err(|_| "item 1 was not started while item 0 was being consumed")?;

        release.send(()).unwrap();
      }

      consumed.push(item);

      Ok(())
    });

    result.map(|()| consumed)
  });

  // Each stage waited for the other in the middle of its own step, so the two steps overlapped.
  assert_eq!(consumed, Ok(vec![0, 1, 2]));
}

#[test]
fn at_most_one_item_is_ever_produced_ahead() {
  let (produced, finished) = (AtomicUsize::new(0), AtomicUsize::new(0));
  let most_alive = AtomicUsize::new(0);

  on_pool(4, || {
    let produce = (0..500_u32).map(|item| {
      // Items handed out and not yet consumed, this one included.
      let alive = produced.fetch_add(1, Ordering::SeqCst) + 1 - finished.load(Ordering::SeqCst);
      most_alive.fetch_max(alive, Ordering::SeqCst);

      Ok::<u32, ()>(item)
    });

    ahead(produce, |_| {
      std::thread::yield_now();
      finished.fetch_add(1, Ordering::SeqCst);

      Ok(())
    })
  })
  .unwrap();

  assert_eq!(finished.load(Ordering::SeqCst), 500);

  // The item being consumed and the one produced ahead of it.
  assert!(
    most_alive.load(Ordering::SeqCst) <= 2,
    "{most_alive:?} items were alive at once"
  );
}

#[test]
fn on_one_thread_the_stages_take_turns_on_the_calling_thread() {
  let log = Mutex::new(Vec::new());

  let caller = on_pool(1, || {
    let produce = (0..3_u32).map(|item| {
      log
        .lock()
        .unwrap()
        .push((format!("p{item}"), std::thread::current().id()));

      Ok::<u32, ()>(item)
    });

    ahead(produce, |item| {
      log
        .lock()
        .unwrap()
        .push((format!("c{item}"), std::thread::current().id()));

      Ok(())
    })
    .unwrap();

    std::thread::current().id()
  });

  let log = log.into_inner().unwrap();
  let steps: Vec<&str> = log.iter().map(|(step, _)| step.as_str()).collect();

  assert_eq!(
    steps,
    ["p0", "c0", "p1", "c1", "p2", "c2"],
    "each item is consumed before the next is produced"
  );

  assert!(log.iter().all(|&(_, thread)| thread == caller));
}

#[test]
fn the_consumer_stays_on_the_calling_thread_and_need_not_be_send() {
  // An `Rc` cannot cross threads: this compiles only because `consume` is never sent anywhere.
  let seen = Rc::new(RefCell::new(Vec::new()));
  let caller = std::thread::current().id();

  ahead((0..100_u32).map(Ok::<u32, ()>), |item| {
    assert_eq!(std::thread::current().id(), caller);

    seen.borrow_mut().push(item);

    Ok(())
  })
  .unwrap();

  assert_eq!(*seen.borrow(), (0..100).collect::<Vec<_>>());
}

#[test]
fn a_producers_panic_reaches_the_caller() {
  let caught = std::panic::catch_unwind(|| {
    on_pool(2, || {
      let produce = (0..3_u32).map(|item| {
        assert!(item != 1, "the producer gave up on item 1");

        Ok::<u32, ()>(item)
      });

      ahead(produce, |_| Ok(()))
    })
  });

  let panic = caught.unwrap_err();

  let message = panic
    .downcast_ref::<&str>()
    .copied()
    .or_else(|| panic.downcast_ref::<String>().map(String::as_str));

  assert_eq!(message, Some("the producer gave up on item 1"));
}

#[test]
fn a_struct_array_read_ahead_yields_the_elements_and_positions_of_the_plain_loop() {
  // 6 elements of 160 kB each span several fills of the reader's buffer, so the positions differ between elements.
  let value = trials(6, 20_000);

  for options in layouts() {
    let bytes = write_mat(&[("t", &value)], options).unwrap();

    let mut file = common::open(bytes.clone()).unwrap();
    let mut reader = file.next_variable().unwrap().unwrap().into_struct_array().unwrap();
    let mut expected: Vec<(Vec<Value>, Position)> = Vec::new();

    while let Some(element) = reader.next_element().unwrap() {
      expected.push((element.into_values(), reader.position()));
    }

    for threads in [1, 3] {
      let mut file = common::open(bytes.clone()).unwrap();
      let mut reader = file.next_variable().unwrap().unwrap().into_struct_array().unwrap();

      let actual = on_pool(threads, || {
        let mut actual = Vec::new();

        ahead(reader.positioned(), |(element, position)| {
          actual.push((element.into_values(), position));

          Ok::<(), MatError>(())
        })
        .map(|()| actual)
      })
      .unwrap();

      assert_eq!(actual, expected, "{options:?}, {threads} threads");

      // The reader was only lent: it is still here, and exhausted.
      assert!(reader.next_element().unwrap().is_none());
    }

    let last = expected.last().unwrap().1;

    if options.compress {
      assert_eq!(last.input, bytes.len() as u64, "the stream was read to its end");
    }
  }
}

#[test]
fn a_reader_of_a_file_can_be_handed_to_another_thread() {
  /// Compiles only for a type `ahead` can produce from.
  fn assert_send<T: Send>() {}

  assert_send::<StructArrayReader<'static, BufReader<File>>>();
  assert_send::<StructArrayReader<'static, BufReader<the_adapter::Source>>>();
  assert_send::<MatError>();
  assert_send::<the_adapter::IngestError>();
}
