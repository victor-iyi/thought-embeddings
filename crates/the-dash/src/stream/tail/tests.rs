//! The tailer's promises: where a tail starts, which journals it tails, and that kept columns miss no line.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write as _;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Mutex;

use the_runs::event::{Event, Line, ScalarName};
use the_store::{Key, Store};

use super::{BACK_CHUNK, Tail, plan_tails, read_new, stretch_ends, whole_end};
use crate::api::{Columns, RunColumns};
use crate::stream::hub::Hub;

/// What every test returns.
type Checked = Result<(), Box<dyn std::error::Error>>;

#[test]
fn whole_end_is_past_the_last_line_break_and_never_inside_a_torn_line() -> Checked {
  let dir = tempfile::tempdir()?;
  let path = dir.path().join("events-000000.jsonl");
  let long = "x".repeat(usize::try_from(3 * BACK_CHUNK)?);

  for (bytes, end) in [
    (String::new(), 0),
    ("{}\n".to_owned(), 3),
    ("{}\n{\"torn".to_owned(), 3),
    (format!("{{}}\n{long}"), 3),
    (format!("{long}\n{long}\n"), 2 * long.len() + 2),
    (long.clone(), 0),
  ] {
    std::fs::write(&path, &bytes)?;
    assert_eq!(whole_end(&path)?, end as u64, "{} bytes", bytes.len());
  }

  Ok(())
}

#[test]
fn a_stream_tail_starts_at_zero_and_one_for_kept_columns_alone_where_their_read_ended() {
  let [streamed, kept, sealed, running, gone] = [1, 2, 3, 4, 5].map(|byte| Key::from_bytes([byte; 32]));
  let from = |offset: u64| BTreeMap::from([(PathBuf::from("events-000000.jsonl"), offset)]);

  let mut columns = Columns::new(8, usize::MAX);

  for (run, offset, is_sealed) in [
    (streamed, 10, false),
    (kept, 20, false),
    (sealed, 30, true),
    (running, 40, false),
  ] {
    let _ = columns.insert(run, RunColumns::default().tailed_from(from(offset), is_sealed));
  }

  let mut tails = HashMap::from([
    (
      running,
      Tail {
        offsets: from(90),
        columns: None,
      },
    ),
    (gone, Tail::default()),
  ]);
  plan_tails(&mut tails, BTreeSet::from([streamed]), &columns);

  let mut planned: Vec<Key> = tails.keys().copied().collect();
  planned.sort();
  assert_eq!(
    planned,
    [streamed, kept, running],
    "the sealed run and the run no one wants are not tailed"
  );

  assert!(
    tails[&streamed].offsets.is_empty(),
    "a stream's tail starts at the open stretch's start"
  );
  assert_eq!(
    tails[&kept].offsets,
    from(20),
    "a tail for kept columns alone starts where their read ended"
  );
  assert!(tails[&kept].columns.is_some(), "and starts caught up with them");
  assert_eq!(
    tails[&running].offsets,
    from(90),
    "a tail already running stays where it is"
  );
}

#[test]
fn a_tail_that_read_on_while_columns_were_built_catches_up_and_they_miss_no_line() -> Checked {
  let root = tempfile::tempdir()?;
  let store = Store::open(root.path())?;
  let run = Key::from_bytes([7; 32]);
  let folder = the_runs::live::folder(&store, &run)?;
  std::fs::create_dir_all(&folder)?;
  let path = folder.join("events-000000.jsonl");

  let loss = ScalarName::new("loss/total")?;
  let line = |seq: u64| Line {
    seq,
    t: 0.0,
    u: seq,
    event: Event::Scalars {
      epoch: None,
      v: BTreeMap::from([(loss.clone(), 1.0)]),
    },
  };
  let write = |seqs: Range<u64>| -> Checked {
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&path)?;

    for seq in seqs {
      file.write_all(&line(seq).encode()?)?;
    }

    Ok(())
  };

  let columns = Mutex::new(Columns::new(4, usize::MAX));
  let hub = Hub::new(16);
  let mut tail = Tail::default();

  // A stream's tail reads the first lines; no columns are kept yet.
  write(0..5)?;
  read_new(&store, &columns, &hub, &run, &mut tail);

  // A series request reads the journal to line 4; while it builds, the tail reads lines 5 to 7, which no columns take.
  let tail_from = stretch_ends(&store, &run);
  let mut built = RunColumns::default();

  for seq in 0..5 {
    built.push(&line(seq), false, None);
  }

  write(5..8)?;
  read_new(&store, &columns, &hub, &run, &mut tail);
  let _ = columns
    .lock()
    .map_err(|_| "poisoned")?
    .insert(run, built.tailed_from(tail_from, false));

  // The tail's next read catches up with the columns kept since.
  write(8..10)?;
  read_new(&store, &columns, &hub, &run, &mut tail);

  let mut columns = columns.lock().map_err(|_| "poisoned")?;
  let seqs: Vec<u64> = columns
    .read(&run)
    .ok_or("the columns are kept")?
    .series("loss/total")
    .iter()
    .map(|point| point.seq)
    .collect();
  assert_eq!(seqs, (0..10).collect::<Vec<_>>(), "every line once, in order");

  Ok(())
}
