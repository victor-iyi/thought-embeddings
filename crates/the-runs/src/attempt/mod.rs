//! The protocol of an attempt, written once: [`begin`] joins a run's chain and writes the attempt's first lines;
//! [`seal`] closes the open stretch into the next segment and moves the pins. The trainer and the synthetic runs both
//! call these two, so every run's log follows the same steps.
//!
//! # Examples
//!
//! ```
//! use the_runs::attempt::{self, Seal};
//! use the_runs::event::{Event, Why};
//! use the_runs::live::{Live, Opened};
//! use the_runs::pins::Keep;
//! use the_store::{Key, Store};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let root = tempfile::tempdir()?;
//! let store = Store::open(root.path())?;
//! let run: Key = "ab".repeat(32).parse()?;
//! let Opened::Mine(live) = Live::open(&store, &run)? else { return Err("busy".into()) };
//!
//! // `begin` names the run and the attempt in the open file the closure returns; a trainer fills the rest from its
//! // recipe, this example takes a test's.
//! let open = |_: &the_runs::segment::Joined| the_runs::testing::open_file(run, "demo", "here", "epoch");
//! let mut begun = attempt::begin(&store, &store, &live, "epoch", open)?;
//! assert_eq!((begun.joined.attempt.number, begun.unit), (1, 0), "the first attempt of an empty chain");
//!
//! begun.sink.emit(1, Event::Note { text: "one unit".to_owned() })?;
//! let seal = Seal { why: Why::Cadence, unit: 1, state: None, best: None, keep: Keep::Best };
//! let sealed = attempt::seal(&store, &mut begun.joined, &mut begun.sink, "epoch", &seal)?;
//!
//! assert_eq!(sealed.ordinal, 0);
//! assert_eq!(store.pinned(&the_runs::pins::Pin::Head.name(&run))?, Some(sealed.segment.manifest.key));
//! # Ok(())
//! # }
//! ```

mod begin;
mod seal;

pub use begin::{Begun, begin};
pub use seal::{Seal, Sealed, seal};
