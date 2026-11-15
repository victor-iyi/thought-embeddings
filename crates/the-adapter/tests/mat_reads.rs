//! Navigating a MAT file reads no source byte twice: listing, finding and then streaming a variable costs one pass.

#![expect(clippy::unwrap_used, reason = "a test fails loudly on any error")]

mod common;

use std::cell::Cell;
use std::io::{self, BufRead, Cursor, Read, Seek, SeekFrom};
use std::rc::Rc;

use common::noisy_trials;
use the_adapter::mat::testing::{WriteOptions, write_mat};
use the_adapter::mat::{ByteOrder, Data, FILE_BUFFER, MatFile, Numeric, Value};

/// A file held in memory that counts every byte it hands out.
struct Counted {
  /// The file.
  inner: Cursor<Vec<u8>>,
  /// Bytes handed out by `read`, plus bytes taken from its buffer with `consume`; shared with the test.
  bytes: Rc<Cell<u64>>,
}

impl Counted {
  /// `bytes` as a file with nothing read yet, and its counter.
  fn new(bytes: Vec<u8>) -> (Self, Rc<Cell<u64>>) {
    let counter = Rc::new(Cell::new(0));

    let file = Self {
      inner: Cursor::new(bytes),
      bytes: Rc::clone(&counter),
    };

    (file, counter)
  }
}

impl Read for Counted {
  fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
    let read = self.inner.read(buf)?;
    self.bytes.set(self.bytes.get() + read as u64);

    Ok(read)
  }
}

impl BufRead for Counted {
  fn fill_buf(&mut self) -> io::Result<&[u8]> {
    self.inner.fill_buf()
  }

  fn consume(&mut self, amount: usize) {
    self.bytes.set(self.bytes.get() + amount as u64);
    self.inner.consume(amount);
  }
}

impl Seek for Counted {
  fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
    self.inner.seek(to)
  }
}

#[test]
fn listing_finding_and_streaming_a_file_reads_each_of_its_bytes_from_disk_once() {
  // The first file fits the reader's buffer many times over; the second spans several buffers.
  for (elements, width) in [(4, 1000), (8, 60_000)] {
    for compress in [false, true] {
      let options = WriteOptions {
        order: ByteOrder::Little,
        compress,
        small_elements: true,
      };

      let bytes = write_mat(&[("t", &noisy_trials(elements, width))], options).unwrap();
      let len = bytes.len() as u64;

      assert_eq!(
        len > FILE_BUFFER as u64,
        width > 1000,
        "the sizes the two cases are meant to have"
      );

      // The reader's own buffer sits on the counted file, as it sits on a file on disk.
      let (source, read) = Counted::new(bytes);
      let mut file = MatFile::buffered(source).unwrap();

      // What a parse of a one-variable file does: list it, find the variable, stream it to the end.
      assert_eq!(file.list().unwrap().len(), 1);

      let variable = file.find("t").unwrap().unwrap();

      assert!(variable.is_last());

      let streamed = variable.into_struct_array().unwrap().map(Result::unwrap).count();

      assert_eq!(streamed, elements as usize);
      assert_eq!(read.get(), len, "compress {compress}, {elements} x {width}");
    }
  }
}

#[test]
fn finding_a_variable_opens_it_once() {
  let plain = WriteOptions {
    order: ByteOrder::Little,
    compress: false,
    small_elements: true,
  };

  let wanted = Value::Numeric(Numeric::new([1, 4], Data::F64(vec![1.0, 2.0, 3.0, 4.0])));
  let other = Value::Numeric(Numeric::new([1, 2], Data::F64(vec![5.0, 6.0])));
  let bytes = write_mat(&[("other", &other), ("wanted", &wanted)], plain).unwrap();
  let len = bytes.len() as u64;

  // No buffer of the reader's own here: every byte the reader takes is counted.
  let (source, taken) = Counted::new(bytes);
  let mut file = MatFile::from_reader(source).unwrap();
  let found = file.find("wanted").unwrap().unwrap();

  assert!(found.is_last());
  assert_eq!(found.read().unwrap(), wanted);

  // The header, then each variable's tag and (small) element, each taken once: the file, exactly.
  assert_eq!(taken.get(), len);
}

/// Streams the variable `wanted` of `file` when it is the file's only variable; else lists what the file holds.
///
/// The shape a parse of a one-variable file takes: the common case opens the variable once, and only a refusal pays
/// for a listing.
fn stream_the_only_variable<R: BufRead + Seek>(file: &mut MatFile<R>, wanted: &str) -> Result<usize, Vec<String>> {
  let first = file.next_variable().unwrap();

  let alone = first
    .as_ref()
    .is_some_and(|variable| variable.name() == wanted && variable.is_last());

  let Some(variable) = first.filter(|_| alone) else {
    return Err(file.list().unwrap().into_iter().map(|header| header.name).collect());
  };

  Ok(variable.into_struct_array().unwrap().map(Result::unwrap).count())
}

#[test]
fn a_file_of_one_variable_is_checked_and_streamed_from_a_single_open() {
  let plain = WriteOptions {
    order: ByteOrder::Little,
    compress: false,
    small_elements: true,
  };

  let value = noisy_trials(3, 100);
  let bytes = write_mat(&[("t", &value)], plain).unwrap();
  let len = bytes.len() as u64;

  let (source, taken) = Counted::new(bytes);
  let mut file = MatFile::from_reader(source).unwrap();

  assert_eq!(stream_the_only_variable(&mut file, "t"), Ok(3));
  assert_eq!(taken.get(), len, "every byte of the file was taken once");

  // A second variable, or another name, is refused with the names the file holds.
  let bytes = write_mat(&[("t", &value), ("u", &value)], plain).unwrap();
  let mut file = MatFile::from_reader(Cursor::new(bytes)).unwrap();

  assert_eq!(
    stream_the_only_variable(&mut file, "t"),
    Err(vec!["t".to_owned(), "u".to_owned()])
  );

  assert_eq!(
    stream_the_only_variable(&mut file, "u"),
    Err(vec!["t".to_owned(), "u".to_owned()])
  );
}

#[test]
fn only_the_files_last_variable_says_it_is_last() {
  let one = Value::Numeric(Numeric::new([1, 1], Data::F64(vec![1.0])));

  for compress in [false, true] {
    let options = WriteOptions {
      order: ByteOrder::Little,
      compress,
      small_elements: true,
    };

    let bytes = write_mat(&[("a", &one), ("b", &one), ("c", &one)], options).unwrap();
    let mut file = MatFile::from_reader(Cursor::new(bytes)).unwrap();
    let mut last = Vec::new();

    while let Some(variable) = file.next_variable().unwrap() {
      last.push((variable.name().to_owned(), variable.is_last()));
    }

    assert_eq!(
      last,
      [("a".to_owned(), false), ("b".to_owned(), false), ("c".to_owned(), true)]
    );
  }
}
