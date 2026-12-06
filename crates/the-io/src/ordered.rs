//! [`ordered`]: a bounded number of futures at once, collected by index, the lowest failure reported.

use std::collections::BTreeMap;
use std::future::Future;
use std::num::NonZeroUsize;

use futures_util::StreamExt as _;
use futures_util::stream::FuturesUnordered;
use the_store::Cancel;

use crate::IoError;

/// Runs `each(i, cancel)` for every index below `count`, at most `limit` at once, and collects the values by index.
///
/// Indices start in order, the next as soon as any ends; each gets a child of `cancel`. On a failure at `i`, the
/// indices above `i` still in flight are fired and dropped, no more start, and those below finish; a failure below
/// replaces it, so the error is the lowest index's, whatever finishes first. When `cancel` fires, every child fires,
/// everything is dropped, and the result is [`IoError::Cancelled`]. Nothing is spawned: the futures run in the
/// caller's task. The result never depends on timing.
///
/// # Errors
///
/// The lowest failing index's error, or [`IoError::Cancelled`] (as `E`) once `cancel` fires.
///
/// # Examples
///
/// ```
/// use std::num::NonZeroUsize;
///
/// use the_io::{IoError, ordered};
///
/// let cancel = the_store::Cancel::new();
/// let limit = NonZeroUsize::new(4).ok_or(IoError::Closed)?;
/// let squares = ordered(10, limit, cancel.clone(), |i, _| async move { Ok::<_, IoError>(i * i) });
///
/// assert_eq!(the_io::block_on(squares, &cancel)??, [0, 1, 4, 9, 16, 25, 36, 49, 64, 81]);
/// # Ok::<(), IoError>(())
/// ```
pub async fn ordered<T, E, F, Fut>(count: usize, limit: NonZeroUsize, cancel: Cancel, each: F) -> Result<Vec<T>, E>
where
  F: Fn(usize, Cancel) -> Fut + Send,
  Fut: Future<Output = Result<T, E>> + Send,
  T: Send,
  E: From<IoError> + Send,
{
  if count == 0 {
    return Ok(Vec::new());
  }

  let mut values: Vec<Option<T>> = std::iter::repeat_with(|| None).take(count).collect();
  let mut children: BTreeMap<usize, Cancel> = BTreeMap::new();
  let mut running = FuturesUnordered::new();
  let mut failure: Option<(usize, E)> = None;
  let mut next = 0;
  let mut stop = cancel.cancelled();

  loop {
    while failure.is_none() && next < count && running.len() < limit.get() {
      let child = cancel.child();
      children.insert(next, child.clone());
      running.push(one(next, child.clone(), each(next, child)));
      next += 1;
    }

    let Some((index, outcome)) = (tokio::select! {
      biased;
      () = &mut stop => return Err(IoError::Cancelled.into()),
      ended = running.next() => ended,
    }) else {
      break;
    };

    children.remove(&index);

    let outcome = match outcome {
      Some(outcome) => outcome,
      // Fired here because a lower index failed: its value is not wanted.
      None if failure.as_ref().is_some_and(|(failed, _)| *failed < index) => continue,
      // Fired by `cancel` itself, or by the future on its own cancel.
      None if cancel.is_cancelled() => return Err(IoError::Cancelled.into()),
      None => Err(IoError::Cancelled.into()),
    };

    match outcome {
      Ok(value) => {
        if let Some(slot) = values.get_mut(index) {
          *slot = Some(value);
        }
      }
      Err(error) => {
        if failure.as_ref().is_none_or(|(failed, _)| index < *failed) {
          for child in children.range(index + 1..).map(|(_, child)| child) {
            child.cancel();
          }

          failure = Some((index, error));
        }
      }
    }
  }

  if let Some((_, error)) = failure {
    return Err(error);
  }

  Ok(values.into_iter().flatten().collect())
}

/// Runs `future` for `index` until it ends or `cancel` fires: its outcome, or `None` when fired.
async fn one<Fut: Future>(index: usize, cancel: Cancel, future: Fut) -> (usize, Option<Fut::Output>) {
  tokio::select! {
    biased;
    () = cancel.cancelled() => (index, None),
    outcome = future => (index, Some(outcome)),
  }
}

#[cfg(test)]
mod tests;
