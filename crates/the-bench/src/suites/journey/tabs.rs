//! `journey/dash-5-tabs`: several browser tabs on one run's page, each holding its stream while the run is written;
//! each tab opens its stream after the newest line its page read. Its old path opens each stream from where the run
//! stood before the lines were written, as the page did before it resumed from what it read.

use std::collections::BTreeSet;

use the::runs::testing::{Attempt, Synthetic};
use the::store::Store;

use super::{QUICK_TAB_LINES, QUICK_TABS, TAB_LINES, TABS};
use crate::error::{BenchError, check};
use crate::suite::Suite;
use crate::suites::dash::client::Stream;
use crate::suites::dash::pages::page_seqs;
use crate::suites::dash::{id_of, start};

/// Where a tab opens its stream.
#[derive(Clone, Copy)]
enum StreamFrom {
  /// After the newest line its page read: the stream's backfill is only what the page missed.
  Newest,
  /// After the run's last line before the writer started, whatever the page read.
  Start,
}

/// One tab: loads the run's page, opens its stream as `from` says, and reads until line `last`; returns every `seq` it
/// saw, the page's and the stream's, once each and in order.
///
/// # Errors
///
/// [`BenchError::Check`] when a request is refused, the page reads no line, the stream misses the last line, or a
/// stream opened after the page's newest line sends a line the page already read.
fn tab(address: &str, id: &str, from: StreamFrom, first: u64, last: u64) -> Result<Vec<u64>, BenchError> {
  let page = page_seqs(address, id, false)?;
  let newest = page
    .iter()
    .copied()
    .max()
    .ok_or_else(|| BenchError::Check("the run's page reads its first lines".to_owned()))?;

  let after = match from {
    StreamFrom::Newest => newest,
    StreamFrom::Start => first,
  };
  let mut stream = Stream::open(address, id, Some(after))?;

  // A page that read the last line already has nothing to wait for on its stream.
  let streamed = if newest >= last && matches!(from, StreamFrom::Newest) {
    Vec::new()
  } else {
    stream.seqs_until(last)?
  };

  check(
    streamed.iter().all(|&seq| seq > after),
    "the stream sends only the lines after the one it was opened after",
  )?;

  let seen: BTreeSet<u64> = page.into_iter().chain(streamed).collect();

  Ok(seen.into_iter().collect())
}

/// The row `name`: tabs that open their streams `from` where it says.
///
/// # Errors
///
/// [`BenchError::Benchmark`] if the server cannot start, a tab is refused, a tab misses a line up to the last, or two
/// tabs see different lines.
fn row(suite: &mut Suite, name: &str, from: StreamFrom) -> Result<(), BenchError> {
  let tabs = suite.sized(TABS, QUICK_TABS);
  let lines = suite.sized(TAB_LINES, QUICK_TAB_LINES);

  suite.bench(name, |b| {
    let outer = b.scratch_dir()?;
    let mut turn = 0;

    b.samples(3);
    b.throughput_items(tabs as u64);

    b.try_iter_with_setup(
      || {
        turn += 1;

        let store = Store::open(outer.path().join(format!("store-{turn}")))?;
        let spec = Synthetic {
          seed: 800 + turn,
          ..Synthetic::default()
        };

        let attempt = Attempt::start(&store, &spec).map_err(BenchError::other)?;
        let dashboard = start(&store)?;

        Ok((store, attempt, dashboard))
      },
      |(store, mut attempt, dashboard)| {
        let address = dashboard.address().to_string();
        let id = id_of(&attempt.run());
        let first = attempt.last_seq();
        let last = first + lines;

        // Each tab loads the page, opens the stream, and reads until the newest line.
        let clients: Vec<_> = (0..tabs)
          .map(|_| {
            let (address, id) = (address.clone(), id.clone());

            std::thread::spawn(move || tab(&address, &id, from, first, last))
          })
          .collect();

        attempt.work(lines).map_err(BenchError::other)?;

        check(
          attempt.last_seq() == last,
          "the run's lines are numbered one after another",
        )?;

        let mut seen = Vec::with_capacity(tabs);

        for client in clients {
          seen.push(
            client
              .join()
              .map_err(|_| BenchError::Check("a tab's thread finished".to_owned()))??,
          );
        }

        // Every tab saw every line from the run's first up to the last, whichever way it opened its stream.
        for lines in &seen {
          let whole = lines
            .first()
            .is_some_and(|&start| lines.iter().copied().eq(start..=last));

          check(whole, "a tab sees every line up to the last, none missed")?;
        }

        check(
          seen.windows(2).all(|pair| pair[0] == pair[1]),
          "every tab sees the same lines",
        )?;

        Ok((store, attempt, dashboard))
      },
    )
  })
}

/// The benchmarks `journey/dash-5-tabs` and `journey/dash-5-tabs/old-path`.
///
/// # Errors
///
/// As [`row`].
pub(super) fn benchmarks(suite: &mut Suite) -> Result<(), BenchError> {
  row(suite, "journey/dash-5-tabs", StreamFrom::Newest)?;

  row(suite, "journey/dash-5-tabs/old-path", StreamFrom::Start)
}
