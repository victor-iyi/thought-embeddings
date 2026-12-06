//! Waiting on a [`PyRun`]: the sync `wait`, and `await run`, which parks no Python thread.
//!
//! A run this process trains is awaited on its job, which rings the await when it ends. A run trained elsewhere is
//! handed to the one `the-await-run` thread ([`crate::runs::watch`]). Either way the await is a `Task` on the async
//! runtime, holding a permit until its state is delivered; cancelling the awaiting task fires only the await's own
//! `Cancel`, never the training.

use std::convert::Infallible;
use std::time::{Duration, Instant};

use pyo3::inspect::PyStaticExpr;
use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict, PyTuple};
use the::runs::list::State;
use the::store::Cancel;
use the::store::io::Lane;

use super::PyRun;
use super::access::moving;
use crate::aio::to_py_io;
use crate::cancel::POLL;
use crate::runs::signal::oneshot;
use crate::runs::{state_name, to_py_runs, watch};
use crate::task::{Deliver, start_async};

/// What `__await__` hands back: the iterator of the future awaited, typed `typing.Generator[typing.Any, None, str]`.
pub(super) struct Awaited<'py>(pub(super) Bound<'py, PyAny>);

impl<'py> IntoPyObject<'py> for Awaited<'py> {
  type Target = PyAny;
  type Output = Bound<'py, PyAny>;
  type Error = Infallible;

  const OUTPUT_TYPE: PyStaticExpr = PyStaticExpr::Subscript {
    value: &PyStaticExpr::Attribute {
      value: &PyStaticExpr::Name { id: "typing" },
      attr: "Generator",
    },
    slice: &PyStaticExpr::Tuple {
      elts: &[
        PyStaticExpr::Attribute {
          value: &PyStaticExpr::Name { id: "typing" },
          attr: "Any",
        },
        PyStaticExpr::Name { id: "None" },
        PyStaticExpr::Name { id: "str" },
      ],
    },
  };

  fn into_pyobject(self, _: Python<'py>) -> Result<Self::Output, Self::Error> {
    Ok(self.0)
  }
}

impl PyRun {
  /// The sync wait: on the job here, else on the listing every [`POLL`].
  ///
  /// # Errors
  ///
  /// The job's error, the interrupt, and the errors of reading the listing.
  pub(super) fn wait_for(&self, py: Python<'_>, limit: Option<Duration>) -> PyResult<String> {
    if self.job().is_some() {
      self.finish(py, limit)?;

      return Ok(state_name(self.current(py)?));
    }

    let started = Instant::now();

    loop {
      let state = self.current(py)?;

      if !moving(state) || limit.is_some_and(|limit| started.elapsed() >= limit) {
        return Ok(state_name(state));
      }

      py.detach(|| std::thread::sleep(POLL));
      py.check_signals()?;
    }
  }

  /// The future `await run` waits on: resolved with the state `wait()` returns, by a `Task` that holds no thread.
  ///
  /// # Errors
  ///
  /// `RuntimeError` outside a running loop, or when the Task or the watching thread cannot start.
  pub(super) fn awaited<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
    let cancel = Cancel::new();
    let (store, key) = (self.store.clone(), self.key);

    let task = if let Some(job) = self.job() {
      let (sender, ended) = oneshot::<()>(&cancel);
      job.notify(sender);

      start_async(py, "await-run", cancel.clone(), move |cancel| async move {
        if ended.recv().await.is_none() {
          return Err(crate::store::to_py(the::store::StoreError::Cancelled));
        }

        let summary = the::io::blocking(Lane::Call, &cancel, move |_| the::runs::list::summary(&store, &key))
          .await
          .map_err(to_py_io)?
          .map_err(to_py_runs)?;
        let state = state_name(summary.map_or(State::Pending, |summary| summary.state));

        let deliver: Deliver = Box::new(move |py| match job.ended(py) {
          Some(Err(error)) => Err(error),
          _ => Ok(state.into_pyobject(py)?.into_any().unbind()),
        });

        Ok(deliver)
      })?
    } else {
      let (sender, answered) = oneshot::<PyResult<String>>(&cancel);

      // Registered once the Task is admitted, so the watcher's table is bounded by the Task permits.
      start_async(py, "await-run", cancel.clone(), move |cancel| async move {
        let watched = cancel.clone();

        the::io::blocking(Lane::Call, &cancel, move |_| watch::watch(store, key, watched, sender))
          .await
          .map_err(to_py_io)??;

        let state = answered
          .recv()
          .await
          .ok_or_else(|| crate::store::to_py(the::store::StoreError::Cancelled))??;

        let deliver: Deliver = Box::new(move |py| Ok(state.into_pyobject(py)?.into_any().unbind()));

        Ok(deliver)
      })?
    };

    let result = Bound::new(py, task)?.call_method0("result")?;

    // An await the loop cancels (a cancelled task, `asyncio.wait_for`) fires the await's token, never the run's.
    let given_up = PyCFunction::new_closure(
      py,
      None,
      None,
      move |args: &Bound<'_, PyTuple>, _: Option<&Bound<'_, PyDict>>| -> PyResult<()> {
        if args.get_item(0)?.call_method0("cancelled")?.is_truthy()? {
          cancel.cancel();
          watch::wake();
        }

        Ok(())
      },
    )?;
    result.call_method1("add_done_callback", (given_up,))?;

    result.call_method0("__await__")
  }
}
