//! A run's view, built once however many requests ask for it while it is built, and served to every route that reads
//! a run: the run, its events, cards, series and lineage, the comparisons, `now`'s attention and trails, and the
//! stream's backfill. A request looks the view up in the column store under its short lock; a miss joins the one build
//! in flight ([`the_io::Flight`]), which runs as a heavy read and keeps what it built.

use std::sync::Arc;

use serde_json::value::RawValue;
use the_io::IoError;
use the_store::{Cancel, Key, Store};

use super::columns::RunColumns;
use super::{ApiError, Source};
use crate::error::DashError;
use crate::http::{HttpError, Shared};

/// The end of a view build, as every request that waited for it sees it: `None` when the view was kept in the column
/// store, the view itself when it is too large to keep (it serves the waiting requests alone), or why it failed.
pub(crate) type Built = Result<Option<Arc<RunColumns>>, Arc<DashError>>;

/// What a route reads of a view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Needs {
  /// The lines, the chain and the record, which a seal lets go.
  Lines,
  /// The series alone, which a seal keeps.
  Series,
}

/// How many times a request goes through the build when the view it waited for was let go before it could look:
/// past that it builds one of its own and keeps nothing.
const VIEW_TRIES: usize = 3;

/// The view of `run`, read by `read` under the column store's lock: the view kept, else the one build in flight (or a
/// new one). `read` only clones what its reply needs; the reply is made after the lock is let go.
///
/// Awaited only on the-io's tasks, or under `block_on` on a plain thread, never inside a pool job: the build itself
/// is a job, and a job that waited for it could take the last thread it needs.
///
/// # Errors
///
/// [`ApiError::Shared`] with the build's error, [`DashError::Cancelled`] once `cancel` fires, and the failure of the
/// pools the build runs on.
pub(crate) async fn view<R>(
  shared: &Arc<Shared>,
  run: Key,
  needs: Needs,
  cancel: &Cancel,
  read: impl FnOnce(&RunColumns) -> R,
) -> Result<R, DashError> {
  let lines = needs == Needs::Lines;

  for _ in 0..VIEW_TRIES {
    {
      let mut columns = crate::locked(&shared.columns);

      if let Some(held) = columns.serving(&run, lines) {
        return Ok(read(held));
      }
    }

    let work = {
      let shared = Arc::clone(shared);

      move |own: Cancel| async move { build_kept(&shared, run, &own).await }
    };

    match shared.views.run(run, cancel, work).await {
      Ok(Ok(None)) => {}
      Ok(Ok(Some(alone))) => return Ok(read(&alone)),
      Ok(Err(failed)) => return Err(ApiError::Shared(failed).into()),
      Err(error) => return Err(io_failure(error)),
    }
  }

  // Let go each time before this request could look: it reads the run once more, for its own reply.
  let alone = heavy_build(shared, run, cancel).await?;

  Ok(read(&alone))
}

/// Builds `run`'s view as one heavy read under `own`, the build's own cancel, and keeps it in the column store under a
/// new generation, so a tail that read on meanwhile catches up first.
async fn build_kept(shared: &Arc<Shared>, run: Key, own: &Cancel) -> Built {
  let built = heavy_build(shared, run, own).await.map_err(Arc::new)?;

  Ok(crate::locked(&shared.columns).insert(run, built).map(Arc::new))
}

/// `run`'s view, built under one of the server's heavy permits on the global rayon pool; in a forked child, where that
/// pool is refused, on the call lane under one of the store's long-call permits.
///
/// # Errors
///
/// The build's errors, [`DashError::Cancelled`] once `cancel` fires, and the failure of the pools.
async fn heavy_build(shared: &Shared, run: Key, cancel: &Cancel) -> Result<RunColumns, DashError> {
  let read = || {
    let store = shared.store.clone();

    move |_: &Cancel| build(&store, &run)
  };

  crate::http::heavy_then(shared, cancel, read, |error| Err(io_failure(error))).await
}

/// `run`'s view from a fresh reader that reads no system sample.
///
/// # Errors
///
/// The errors of opening the run and encoding its lines.
pub(crate) fn build(store: &Store, run: &Key) -> Result<RunColumns, DashError> {
  debug_assert!(
    !the_store::io::on_runtime(),
    "a view build reads every segment of a run, and this is an async runtime thread"
  );

  #[cfg(test)]
  super::counts::built(store.root());

  let reader = super::open_run(store, &run.to_hex(), the_runs::ReadOptions { system: false })?;

  RunColumns::from_reader(&reader)
}

/// The view of `run`, read by `read`, for a caller that may not wait on the runtime (a snapshot on a pool's thread):
/// the view kept, else built here and kept.
///
/// # Errors
///
/// The errors of the build.
pub(crate) fn view_here<R>(
  shared: &Shared,
  run: Key,
  needs: Needs,
  read: impl FnOnce(&RunColumns) -> R,
) -> Result<R, DashError> {
  {
    let mut columns = crate::locked(&shared.columns);

    if let Some(held) = columns.serving(&run, needs == Needs::Lines) {
      return Ok(read(held));
    }
  }

  // Built outside the lock: a reader walks the chain and reads every segment, and other requests go on meanwhile.
  let built = build(&shared.store, &run)?;
  let mut columns = crate::locked(&shared.columns);

  match columns.insert(run, built) {
    Some(alone) => Ok(read(&alone)),
    None => match columns.read(&run) {
      Some(held) => Ok(read(held)),
      None => Err(ApiError::NotFound(format!("the view of run {run} was let go as it was kept")).into()),
    },
  }
}

/// A line the stream sends: its `seq`, where it was read, and its text.
pub(crate) type Sent = (u64, Source, Box<RawValue>);

/// `run`'s lines with `seq` in `(after, before)` that no later attempt did again, from its view: the stream's opening
/// backfill and its gap fills. A held view costs no file call; a missing one is built as any route builds it.
///
/// # Errors
///
/// As [`view`].
pub(crate) async fn lines_after(
  shared: &Arc<Shared>,
  run: Key,
  after: u64,
  before: u64,
  cancel: &Cancel,
) -> Result<Vec<Sent>, DashError> {
  view(shared, run, Needs::Lines, cancel, |held| {
    held
      .lines()
      .iter()
      .filter(|line| !line.line.lost && line.line.line.seq > after && line.line.line.seq < before)
      .map(|line| {
        let seq = line.line.line.seq;

        (seq, Source::of_line(&run, line.line.source, seq), line.text.clone())
      })
      .collect()
  })
  .await
}

/// The error a request sees when the pool its read ran on gave up: a cancel, or a read that did not finish.
pub(crate) fn io_failure(error: IoError) -> DashError {
  match error {
    IoError::Cancelled | IoError::Closed => DashError::Cancelled,
    error => HttpError::Thread(format!("the read did not finish: {error}")).into(),
  }
}
