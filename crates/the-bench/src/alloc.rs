//! Heap measurement: a global allocator that counts while it is asked to.
//!
//! [`Tracking`] hands every request to the system allocator. Between the start and the end of
//! [`Tracking::measure`] it also counts: how far the heap grew at its peak, how many allocations were made, and how
//! many bytes they asked for. Every thread is counted, so the work a body hands to rayon is part of its figure.
//!
//! Only the heap is counted. A memory-mapped file is not heap: mapping a 1 GiB array adds nothing here.
//!
//! A bench target installs the allocator through [`main!`](crate::main!). In a process that has not installed it,
//! [`Tracking::measure`] still runs the body and reports no figures, which a table shows as "n/a".
//!
//! ```
//! use the_bench::Tracking;
//!
//! let (sum, heap) = Tracking::measure(|| (0..1000_u64).collect::<Vec<_>>().iter().sum::<u64>());
//! assert_eq!(sum, 499_500);
//!
//! // This doctest does not install the allocator, so there are no figures to report.
//! assert_eq!(Tracking::installed(), heap.is_some());
//! ```

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

/// Whether allocations are being counted now. Off outside a measurement, so the allocator's cost is then one load.
static COUNTING: AtomicBool = AtomicBool::new(false);

/// Whether a measurement is running: the counters are process-wide, so there is one at a time.
static BUSY: AtomicBool = AtomicBool::new(false);

// Signed: a body may free a block that was allocated before counting began, which takes this below where it started.
/// Bytes allocated minus bytes freed, over the periods counting was on.
static LIVE: AtomicIsize = AtomicIsize::new(0);

/// The highest [`LIVE`] has been since the running measurement began.
static PEAK: AtomicIsize = AtomicIsize::new(0);

/// Allocations counted since the process started.
static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

/// Bytes those allocations asked for.
static ALLOCATED: AtomicU64 = AtomicU64::new(0);

/// What one run of a body did to the heap, from [`Tracking::measure`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Heap {
  /// The most the heap grew above its size at the start, in bytes; 0 for a body that only frees.
  pub peak_bytes: u64,
  /// Calls that obtained memory: every allocation, and every reallocation.
  pub allocations: u64,
  /// Bytes those calls asked for; a reallocation counts its whole new size.
  pub allocated_bytes: u64,
}

/// The system allocator, counting what [`Tracking::measure`] asks it to count.
///
/// Install it as the global allocator of an executable (which [`main!`](crate::main!) does for a bench target):
///
/// ```
/// use std::hint::black_box;
///
/// use the_bench::Tracking;
///
/// #[global_allocator]
/// static ALLOCATOR: Tracking = Tracking;
///
/// fn main() {
///   let (block, heap) = Tracking::measure(|| black_box(Vec::<u8>::with_capacity(4096)));
///   let heap = heap.expect("the allocator is installed above");
///
///   assert_eq!((heap.peak_bytes, heap.allocations, heap.allocated_bytes), (4096, 1, 4096));
///   assert_eq!(block.capacity(), 4096);
/// }
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub struct Tracking;

impl Tracking {
  // Asked of the allocator itself: only its own code moves the counter, so a process that links this crate without
  // installing the allocator is told apart from one whose body happens to allocate nothing.
  /// Whether this process's global allocator is [`Tracking`].
  #[must_use]
  pub fn installed() -> bool {
    static INSTALLED: OnceLock<bool> = OnceLock::new();

    *INSTALLED.get_or_init(|| {
      let before = ALLOCATIONS.load(Ordering::Relaxed);

      COUNTING.store(true, Ordering::Relaxed);
      drop(std::hint::black_box(Box::new(0_u8)));
      COUNTING.store(false, Ordering::Relaxed);

      ALLOCATIONS.load(Ordering::Relaxed) != before
    })
  }

  /// Allocations counted since the process started; it moves only while a measurement runs.
  #[must_use]
  pub fn counted() -> u64 {
    ALLOCATIONS.load(Ordering::Relaxed)
  }

  /// Runs `body` once and reports what it did to the heap, on every thread.
  ///
  /// The figures are `None` when the allocator is not installed, and when another measurement is already running
  /// (the counters are process-wide); `body` runs either way.
  pub fn measure<T>(body: impl FnOnce() -> T) -> (T, Option<Heap>) {
    // Probed before counting starts, so the probe can never run inside a measurement.
    if !Self::installed() || BUSY.swap(true, Ordering::AcqRel) {
      return (body(), None);
    }

    let session = Session::start();
    let value = body();
    let heap = session.read();

    (value, Some(heap))
  }
}

/// One running measurement: counting is on from [`Session::start`] until this is dropped.
struct Session {
  /// [`LIVE`] when counting began.
  live: isize,
  /// [`ALLOCATIONS`] when counting began.
  allocations: u64,
  /// [`ALLOCATED`] when counting began.
  allocated: u64,
}

impl Session {
  /// Notes where the counters stand, resets the peak to the live value and switches counting on.
  fn start() -> Self {
    let live = LIVE.load(Ordering::Relaxed);
    PEAK.store(live, Ordering::Relaxed);

    let session = Self {
      live,
      allocations: ALLOCATIONS.load(Ordering::Relaxed),
      allocated: ALLOCATED.load(Ordering::Relaxed),
    };

    COUNTING.store(true, Ordering::Relaxed);

    session
  }

  /// Switches counting off and returns what was counted since [`Session::start`].
  fn read(&self) -> Heap {
    COUNTING.store(false, Ordering::Relaxed);

    // The peak starts at the live value and only rises, so the difference is never negative.
    let growth = PEAK.load(Ordering::Relaxed).saturating_sub(self.live);

    Heap {
      peak_bytes: u64::try_from(growth).unwrap_or(0),
      allocations: ALLOCATIONS.load(Ordering::Relaxed) - self.allocations,
      allocated_bytes: ALLOCATED.load(Ordering::Relaxed) - self.allocated,
    }
  }
}

// On drop, so a body that panics does not leave counting on for the rest of the process.
impl Drop for Session {
  fn drop(&mut self) {
    COUNTING.store(false, Ordering::Relaxed);
    BUSY.store(false, Ordering::Release);
  }
}

/// Counts one block of `bytes` handed out.
fn grew(bytes: usize) {
  ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
  ALLOCATED.fetch_add(bytes as u64, Ordering::Relaxed);

  // A layout's size never exceeds `isize::MAX`, so the cast keeps the value.
  let bytes = bytes.cast_signed();
  let live = LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes;
  PEAK.fetch_max(live, Ordering::Relaxed);
}

/// Counts one block of `bytes` given back.
fn shrank(bytes: usize) {
  LIVE.fetch_sub(bytes.cast_signed(), Ordering::Relaxed);
}

// The only `unsafe` in the crate, and there is no safe form: a global allocator must implement `GlobalAlloc`, an
// unsafe trait. It buys the heap columns of every report. Each method passes its arguments to `System` untouched and
// only reads atomics around the call, so it allocates nothing itself and cannot re-enter.
// SAFETY: every method returns exactly what `System`, a correct allocator, returns for the same arguments; the
// counters never touch the memory handed out.
unsafe impl GlobalAlloc for Tracking {
  unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
    // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract for `layout`, which is passed on unchanged.
    let block = unsafe { System.alloc(layout) };

    if !block.is_null() && COUNTING.load(Ordering::Relaxed) {
      grew(layout.size());
    }

    block
  }

  unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
    // SAFETY: the caller upholds `GlobalAlloc::alloc_zeroed`'s contract for `layout`, which is passed on unchanged.
    let block = unsafe { System.alloc_zeroed(layout) };

    if !block.is_null() && COUNTING.load(Ordering::Relaxed) {
      grew(layout.size());
    }

    block
  }

  unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
    // SAFETY: the caller says `block` came from this allocator with `layout`; every block of this allocator came
    // from `System` with the same layout.
    unsafe { System.dealloc(block, layout) };

    if COUNTING.load(Ordering::Relaxed) {
      shrank(layout.size());
    }
  }

  unsafe fn realloc(&self, block: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
    // SAFETY: the caller says `block` came from this allocator with `layout` and that `new_size` is valid for its
    // alignment; every block of this allocator came from `System` with the same layout.
    let moved = unsafe { System.realloc(block, layout, new_size) };

    if !moved.is_null() && COUNTING.load(Ordering::Relaxed) {
      shrank(layout.size());
      grew(new_size);
    }

    moved
  }
}
