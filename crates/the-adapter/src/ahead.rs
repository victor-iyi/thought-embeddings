//! Decoding one item ahead of the code that uses it.
//!
//! A parse is often a chain of two stages: a reader that decodes items one after another (inflating a compressed
//! stream, say, which cannot be split across threads) and a consumer that does something with each item (counts it,
//! hashes it, writes it). Run in one loop, each stage waits for the other. [`ahead`] lets them overlap: while the
//! consumer handles one item, the reader may decode the next on another thread, when one is free.
//!
//! # Examples
//!
//! ```
//! use the_adapter::ahead;
//!
//! // The producer: any iterator of results. Here, numbers parsed from text.
//! let parsed = ["1", "2", "3"].into_iter().map(str::parse::<u32>);
//!
//! // The consumer sees the items in order; it runs on the calling thread and may borrow freely.
//! let mut total = 0;
//! ahead(parsed, |number| {
//!   total += number;
//!   Ok(())
//! })?;
//!
//! assert_eq!(total, 6);
//! # Ok::<(), std::num::ParseIntError>(())
//! ```

// The two stages meet once per item, in a rayon scope: the scope spawns the next `produce` step and runs `consume` on
// the calling thread. A queue between two free-running loops would let the producer run further ahead, but a thread
// blocked on a queue is a pool worker that neither works nor steals: with every worker of a pool waiting on its own
// queue, the tasks that would fill them are never taken. A scope cannot stall that way: a worker waiting for its
// spawned task runs that task itself when no other thread has taken it.
/// Runs `produce` one item ahead of `consume`: each item is consumed while the next one is being produced.
///
/// `consume` gets the items in order, on the calling thread. While it handles an item, the next call of
/// `produce.next()` is offered to the other threads of the current rayon pool. It overlaps `consume` only when one of
/// them is free to take it; otherwise, and always in a pool of one thread, the calling thread runs it after `consume`,
/// and the two simply take turns. Either way the result is the same as that of the plain loop
/// `for item in produce { consume(item?)?; }`.
///
/// At most one item is produced ahead, so two items are alive at a time: the one being consumed and the one being
/// produced. It pays when both stages take much longer than handing a task to another thread: decoding a record of
/// megabytes, not adding two numbers.
///
/// # Arguments
///
/// * `produce` - The items, each a result. It moves to other threads, one `next` call at a time, so it must be
///   [`Send`]; pass `&mut iterator` to keep the iterator.
/// * `consume` - Called once per item, in order. It stays on the calling thread and need not be [`Send`].
///
/// # Errors
///
/// The first error a plain loop would meet: an item's error from `produce`, or the error `consume` returns. After
/// an error neither is called again. When `consume` fails, the item produced meanwhile (or its error) is dropped,
/// so `produce` may have been asked for one item more than the plain loop would have asked for.
///
/// # Panics
///
/// If `produce` or `consume` panics, with that panic, once both have returned.
///
/// # Examples
///
/// An error from either stage stops the run, and the items before it have been consumed:
///
/// ```
/// use the_adapter::ahead;
///
/// let mut seen = Vec::new();
/// let parsed = ["1", "2", "x", "4"].into_iter().map(str::parse::<u32>);
/// let result = ahead(parsed, |number| {
///   seen.push(number);
///   Ok(())
/// });
///
/// assert!(result.is_err());
/// assert_eq!(seen, [1, 2]);
/// ```
pub fn ahead<T, E, I, F>(mut produce: I, mut consume: F) -> Result<(), E>
where
  T: Send,
  E: Send,
  I: Iterator<Item = Result<T, E>> + Send,
  F: FnMut(T) -> Result<(), E>,
{
  // With one thread there is nobody to produce ahead: the plain loop does the same work without the hand-over.
  if rayon::current_num_threads() < 2 {
    return produce.try_for_each(|item| consume(item?));
  }

  let mut next = produce.next();

  while let Some(item) = next.take() {
    let item = item?;

    let consumed = rayon::in_place_scope(|scope| {
      scope.spawn(|_| next = produce.next());

      consume(item)
    });

    consumed?;
  }

  Ok(())
}
