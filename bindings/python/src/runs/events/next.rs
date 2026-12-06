//! `async for` over a run's events: each `__anext__` hands back a future of the running loop.
//!
//! An event already on hand comes back as a completed future, with no crossing to another thread. A following
//! iterator with nothing queued registers one waiter on its feed and starts a `Task` that waits for it on the async
//! runtime; when the Task resolves, the loop takes the next event from the feed itself, so an await cancelled in the
//! meantime never takes one.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use pyo3::exceptions::PyStopAsyncIteration;
use pyo3::inspect::PyStaticExpr;
use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict, PyTuple};
use the::store::Cancel;

use super::queue::{Queue, Taken};
use super::{PyEvent, Read};
use crate::runs::refuse;
use crate::runs::signal::oneshot;
use crate::task::{Deliver, start_async};

/// What `__anext__` hands back: a future resolved with the next event, typed `typing.Awaitable[Event]` in the stubs.
pub(super) struct Next<'py>(pub(super) Bound<'py, PyAny>);

impl<'py> IntoPyObject<'py> for Next<'py> {
  type Target = PyAny;
  type Output = Bound<'py, PyAny>;
  type Error = Infallible;

  const OUTPUT_TYPE: PyStaticExpr = PyStaticExpr::Subscript {
    value: &PyStaticExpr::Attribute {
      value: &PyStaticExpr::Name { id: "typing" },
      attr: "Awaitable",
    },
    slice: &<PyEvent as IntoPyObject<'static>>::OUTPUT_TYPE,
  };

  fn into_pyobject(self, _: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(self.0)
  }
}

/// A Python callable over `body`, for `add_done_callback` and `call_later`.
fn callback<F>(py: Python<'_>, body: F) -> PyResult<Bound<'_, PyCFunction>>
where
  F: Fn(&Bound<'_, PyTuple>) -> PyResult<()> + Send + Sync + 'static,
{
  PyCFunction::new_closure(
    py,
    None,
    None,
    move |args: &Bound<'_, PyTuple>, _: Option<&Bound<'_, PyDict>>| body(args),
  )
}

/// A future of `event_loop` already resolved with `value`.
///
/// # Errors
///
/// What the loop raises.
pub(super) fn completed<'py>(event_loop: &Bound<'py, PyAny>, value: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
  let future = event_loop.call_method0("create_future")?;
  future.call_method1("set_result", (value,))?;

  Ok(future)
}

/// `read` as the Python event.
fn event(py: Python<'_>, read: Read) -> PyResult<Bound<'_, PyAny>> {
  Ok(Bound::new(py, PyEvent { inner: Arc::new(read) })?.into_any())
}

/// What `__anext__` of a following iterator hands back: the next event, at once when the feed has one.
///
/// # Errors
///
/// `StopAsyncIteration` at the end, `RunsError` when the reader failed, and what starting the wait raises.
pub(super) fn following<'py>(
  py: Python<'py>,
  queue: &Arc<Queue>,
  stop: &Cancel,
  timeout: Option<Duration>,
) -> PyResult<Bound<'py, PyAny>> {
  let event_loop = py.import("asyncio")?.call_method0("get_running_loop")?;
  let cancel = stop.child();
  let (waiter, ready) = oneshot::<()>(&cancel);

  match queue.take_or_wait(waiter) {
    Taken::Event(read) => return completed(&event_loop, event(py, read)?),
    Taken::End => return Err(PyStopAsyncIteration::new_err(())),
    Taken::Failed(message) => return Err(refuse(message)),
    Taken::Empty => {}
  }

  let mine = event_loop.call_method0("create_future")?;

  // The Task holds a permit until the feed rings it; its own value says nothing, the loop then takes from the feed.
  let task = start_async(py, "follow", cancel.clone(), move |_| async move {
    ready.recv().await;

    let deliver: Deliver = Box::new(|py| Ok(py.None()));

    Ok(deliver)
  })?;
  let rung = Bound::new(py, task)?.call_method0("result")?;

  let timer = match timeout {
    Some(timeout) => {
      let (expired, cancel) = (mine.clone().unbind(), cancel.clone());
      let expire = callback(py, move |args| {
        let mine = expired.bind(args.py());

        if !mine.call_method0("done")?.is_truthy()? {
          mine.call_method1(
            "set_exception",
            (PyStopAsyncIteration::new_err(()).into_value(args.py()),),
          )?;
        }

        cancel.cancel();

        Ok(())
      })?;

      Some(
        event_loop
          .call_method1("call_later", (timeout.as_secs_f64(), expire))?
          .unbind(),
      )
    }
    None => None,
  };

  let (filled, feed) = (mine.clone().unbind(), Arc::clone(queue));
  let fill = callback(py, move |args| {
    let py = args.py();
    let done = args.get_item(0)?;

    // Read, so a Task stopped by a fired token leaves no unretrieved error behind.
    if !done.call_method0("cancelled")?.is_truthy()? {
      done.call_method0("exception")?;
    }

    if let Some(timer) = &timer {
      timer.call_method0(py, "cancel")?;
    }

    let mine = filled.bind(py);

    if mine.call_method0("done")?.is_truthy()? {
      return Ok(());
    }

    match feed.take() {
      Taken::Event(read) => mine.call_method1("set_result", (event(py, read)?,))?,
      Taken::Empty | Taken::End => {
        mine.call_method1("set_exception", (PyStopAsyncIteration::new_err(()).into_value(py),))?
      }
      Taken::Failed(message) => mine.call_method1("set_exception", (refuse(message).into_value(py),))?,
    };

    Ok(())
  })?;
  rung.call_method1("add_done_callback", (fill,))?;

  let gone = callback(py, move |args| {
    if args.get_item(0)?.call_method0("cancelled")?.is_truthy()? {
      cancel.cancel();
    }

    Ok(())
  })?;
  mine.call_method1("add_done_callback", (gone,))?;

  Ok(mine)
}
