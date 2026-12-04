//! Operations the page starts: training, evaluation, checks, store sync, model and dataset work, each a child process
//! of the `the` binary, run as a job. A job is queued, started when a slot of its kind frees (training jobs share the
//! usable devices, the rest a few slots of their own), read through pipes on the runtime into a bounded ring,
//! announced on the event stream, and paused, resumed or cancelled from the page: a job that trains a known run
//! through that run's own control, any other through its process group's signals. When the server stops, it admits
//! no job, asks each to stop, waits a grace period and kills what is left.
//!
//! ```text
//! GET  /api/ops/options?parts=...    what the launch forms need, with defaults for this machine
//! GET  /api/ops/command?action=JSON  the command an action runs, as the server would run it
//! POST /api/jobs                     {"action": {"kind": ..., ...}}: a job, queued or started
//! GET  /api/jobs                     every job, newest first
//! GET  /api/jobs/{id}                one job
//! GET  /api/jobs/{id}/log?from=N     its output from offset N
//! POST /api/jobs/{id}/cancel | /pause | /resume
//! ```

mod action;
mod child;
mod estimate;
mod host;
mod job;
mod jobs;
mod name;
mod options;
mod routes;
mod stop;

use std::time::Duration;

pub use action::{Feed, Group, Kind, LensMethod, LensRole};
pub use host::{Catalogue, Dataset, Experiment, HostError, Workspace};
pub use job::{JobId, JobState};
pub use name::Name;
pub use options::Part;
pub use routes::Verb;

pub(crate) use jobs::Jobs;
pub(crate) use options::{Encoder, options, recommended, trainers};
pub(crate) use routes::{admit_resume, command, control, job, list, log, submit};
pub(crate) use stop::{shutdown, stop_now};

// Each job that trains nothing is a whole process that fans out over every core itself (a parse, a verify, a push), so
// two at once keep the machine busy and a quick one never waits behind a long one; more would fight over memory.
/// Jobs that train nothing running at once by default: the default of [`crate::Limits::jobs`].
pub const JOBS: usize = 2;

// A trainer takes a whole device; past a few, the host's memory and the store's disk run out before the devices do.
/// The most training jobs running at once, however many devices the machine has.
pub const TRAINERS: usize = 8;

/// Jobs waiting for a slot at once; a job past it is refused with 409.
pub(crate) const QUEUED: usize = 32;

/// Finished jobs kept for the page, the newest; an older one is forgotten with its log.
pub(crate) const FINISHED: usize = 32;

// Enough for the last few screens of a long run's progress lines; a client that needs more reads it as it arrives.
/// The bytes of output each job keeps: the newest, in a ring.
pub(crate) const LOG_BYTES: usize = 256 << 10;

/// How often a job's new output is announced on the event stream, at most.
pub(crate) const LOG_EVERY: Duration = Duration::from_millis(250);

/// The most bytes one read of `/api/jobs/{id}/log` returns.
pub(crate) const LOG_READ: usize = LOG_BYTES;

/// The bytes one read of a child's pipe takes at most.
pub(crate) const PIPE_READ: usize = 16 << 10;

// A trainer asked to stop finishes its update and publishes a state, which a slow device takes a while to reach.
/// How long a stopped job has to exit before its process group is killed: the default of
/// [`crate::Limits::job_grace`].
pub const GRACE: Duration = Duration::from_secs(30);

/// How long a job's pipes are still read after its process exits, for output a grandchild still writes.
pub(crate) const DRAIN: Duration = Duration::from_secs(2);

/// How often a training job looks for the run its process holds, until it finds it.
pub(crate) const DISCOVER_EVERY: Duration = Duration::from_millis(500);

/// How long a training job looks for the run its process holds before it gives up and is controlled by signals.
pub(crate) const DISCOVER_FOR: Duration = Duration::from_mins(30);

/// How often a training job whose run is known reads the run's state, so a pause made anywhere shows on the job.
pub(crate) const FOLLOW_EVERY: Duration = Duration::from_secs(1);

/// How often the server's stop looks whether its jobs have ended.
pub(crate) const STOP_POLL: Duration = Duration::from_millis(50);

/// The longest name or value a job's action may carry, in bytes.
pub(crate) const NAME_BYTES: usize = 256;

/// The longest folder path a job's action may carry, in bytes.
pub(crate) const PATH_BYTES: usize = 4 << 10;

/// The most models one `models_fetch` names, and the most `set` fields, arms, folds, seeds or devices one action
/// carries.
pub(crate) const MANY: usize = 64;
