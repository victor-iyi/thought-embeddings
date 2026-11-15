//! The scheduler: which test binary starts next, longest first, so the memory budgets of those running never pass the
//! machine's.

/// One binary waiting to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
  /// Its position in the caller's list.
  pub index: usize,
  /// Its memory budget, in bytes.
  pub memory: u64,
  /// Its time budget, in seconds: the longest binaries start first so the run does not end on one of them.
  pub wall_secs: u64,
}

/// Hands out items longest time budget first (then largest memory budget), while the budgets of those running stay under a capacity and their
/// count stays under a limit.
#[derive(Debug)]
pub struct Scheduler {
  /// Items not yet started, longest budget first, then largest memory (ties in list order).
  pending: Vec<Item>,
  /// Sum of the budgets of the items running.
  running_bytes: u64,
  /// How many items are running.
  running: usize,
  /// The most budget bytes allowed to run at once.
  capacity: u64,
  /// The most items allowed to run at once.
  max_running: usize,
}

impl Scheduler {
  /// A scheduler over `items`, never running more than `max_running` of them or more than `capacity` budget bytes.
  #[must_use]
  pub fn new(mut items: Vec<Item>, capacity: u64, max_running: usize) -> Self {
    // A stable sort keeps the list order among equal budgets, so a run is the same every time.
    items.sort_by_key(|item| std::cmp::Reverse((item.wall_secs, item.memory)));

    Self {
      pending: items,
      running_bytes: 0,
      running: 0,
      capacity,
      max_running: max_running.max(1),
    }
  }

  /// The next item to start, or `None` if nothing fits right now (or nothing is left).
  ///
  /// The first pending item that fits goes first. An item bigger than the whole capacity still runs, but alone:
  /// refusing it would stall the run for good.
  pub fn start(&mut self) -> Option<Item> {
    if self.running >= self.max_running {
      return None;
    }

    let position = self
      .pending
      .iter()
      .position(|item| self.running == 0 || self.running_bytes.saturating_add(item.memory) <= self.capacity)?;

    let item = self.pending.remove(position);

    self.running += 1;
    self.running_bytes = self.running_bytes.saturating_add(item.memory);

    Some(item)
  }

  /// Records that `item` ended, freeing its share.
  pub fn finish(&mut self, item: Item) {
    self.running = self.running.saturating_sub(1);
    self.running_bytes = self.running_bytes.saturating_sub(item.memory);
  }

  /// How many items are running.
  #[must_use]
  pub fn running(&self) -> usize {
    self.running
  }

  /// Whether every item has started.
  #[must_use]
  pub fn is_drained(&self) -> bool {
    self.pending.is_empty()
  }
}

#[cfg(test)]
mod tests;
