//! The async forms' one way onto the runtime: a task under a child cancel that a dropped future fires.

use std::future::Future;

use the_store::Cancel;

use crate::HubError;

/// Runs `work(child)` as a task of the async runtime and waits for it, where `child` is a child of `cancel`.
///
/// It returns as soon as `cancel` fires. Dropping the future fires `child`, so the task stops at its next check
/// instead of running on unseen.
///
/// # Errors
///
/// The task's own error; [`HubError::Cancelled`] once `cancel` fires or if the task was dropped;
/// [`HubError::Ingest`] if the runtime cannot start or the task panicked.
pub(crate) async fn spawned<T, Fut>(cancel: &Cancel, work: impl FnOnce(Cancel) -> Fut) -> Result<T, HubError>
where
  Fut: Future<Output = Result<T, HubError>> + Send + 'static,
  T: Send + 'static,
{
  cancel.check()?;

  let runtime = the_io::try_runtime()?;
  let child = cancel.child();
  let _guard = child.guard();
  let mut task = runtime.spawn(work(child));

  tokio::select! {
    biased;
    () = cancel.cancelled() => Err(HubError::Cancelled),
    joined = &mut task => match joined {
      Ok(outcome) => outcome,
      Err(error) if error.is_panic() => Err(HubError::from(the_io::IoError::Panicked {
        what: "a Hub task panicked".to_owned(),
      })),
      Err(_) => Err(HubError::Cancelled),
    },
  }
}
