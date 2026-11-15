//! Rebuilds a value tree from an L2 artifact's tables alone, to check L2 against the MAT reader value for value.

#![expect(clippy::unwrap_used, reason = "tests fail loudly on any unexpected error")]

use std::fs;
use std::path::Path;

use the_adapter::mat::{ArrayClass, Cell, Char, Data, DataType, Dims, Logical, Numeric, NumericClass, Struct, Value};
use the_data::zuco::L2File;
use the_data::zuco::layout::{self, NO_REF, SegmentKind, Source, kind, node, segment, sentence};

/// Rebuilds the value tree from an L2 artifact's tables alone: the inverse of the writer, column by column.
struct Rebuild<'a> {
  /// The artifact being read.
  l2: &'a L2File,
  /// The struct field sets of `schema.json`, by id.
  sets: Vec<Vec<String>>,
  /// The fields-index row of the next value: values are rebuilt in file order.
  next: usize,
}

/// Little-endian `bytes` as the data of a numeric array of `class`.
fn data_of(class: NumericClass, bytes: &[u8]) -> Data {
  /// `bytes` as a `Data` of one variant, read in that variant's element type.
  macro_rules! le {
    ($variant:ident, $t:ty) => {
      Data::$variant(
        bytes
          .chunks_exact(size_of::<$t>())
          .map(|c| <$t>::from_le_bytes(c.try_into().unwrap()))
          .collect(),
      )
    };
  }

  match class {
    NumericClass::Double => le!(F64, f64),
    NumericClass::Single => le!(F32, f32),
    NumericClass::Int8 => le!(I8, i8),
    NumericClass::UInt8 => le!(U8, u8),
    NumericClass::Int16 => le!(I16, i16),
    NumericClass::UInt16 => le!(U16, u16),
    NumericClass::Int32 => le!(I32, i32),
    NumericClass::UInt32 => le!(U32, u32),
    NumericClass::Int64 => le!(I64, i64),
    NumericClass::UInt64 => le!(U64, u64),
  }
}

impl Rebuild<'_> {
  /// The data bytes of the leaf value at fields-index `row`, read through the column its source names; checks the
  /// segment table's columns for that kind on the way.
  fn leaf_bytes(&self, row: &[u32; node::WIDTH], kinds: [u8; kind::WIDTH]) -> Vec<u8> {
    let reference = row[node::REF] as usize;
    let count = |s: &[i64; segment::WIDTH], column: usize| u64::try_from(s[column]).unwrap();

    match Source::from_code(kinds[kind::SOURCE]).unwrap() {
      Source::None => Vec::new(),
      Source::Block => self.l2.block(row[node::REF]).unwrap().to_vec(),
      Source::Sentence => {
        let s = self.l2.sentences()[reference];
        assert_eq!(s[sentence::HAS_RAW], 1);

        self
          .l2
          .eeg_bytes(s[sentence::EEG_START], s[sentence::ROWS])
          .unwrap()
          .to_vec()
      }
      Source::Segment => {
        let s = &self.l2.segments()[reference];
        let (rows_in, own_rows) = (count(s, segment::ROWS_IN), count(s, segment::OWN_ROWS));

        match SegmentKind::from_code(s[segment::KIND]).unwrap() {
          SegmentKind::Slice => {
            assert_eq!(own_rows, 0, "a slice has no rows of its own");

            self.l2.eeg_bytes(count(s, segment::START), rows_in).unwrap().to_vec()
          }
          SegmentKind::Own => {
            assert_eq!((rows_in, s[segment::PREFIX_START]), (0, layout::NONE));

            self
              .l2
              .eeg_own_bytes(count(s, segment::OWN_START), own_rows)
              .unwrap()
              .to_vec()
          }
          SegmentKind::PrefixSlice => {
            assert!(rows_in > 0 && own_rows > 0, "a prefix slice has a head and a tail");

            assert_eq!(
              s[segment::OWN_START],
              layout::NONE,
              "a prefix slice has nothing in eeg_own"
            );

            let whole = self
              .l2
              .eeg_prefix_bytes(count(s, segment::PREFIX_START), rows_in + own_rows)
              .unwrap();

            let head = self.l2.eeg_bytes(count(s, segment::START), rows_in).unwrap();
            assert_eq!(&whole[..head.len()], head, "the stored head repeats the buffer's end");

            whole.to_vec()
          }
          kind => panic!("segment {reference} of kind {kind:?} holds no samples"),
        }
      }
      Source::Et => {
        let s = &self.l2.segments()[reference];

        self
          .l2
          .et_bytes(count(s, segment::ET_START), count(s, segment::ET_ROWS))
          .unwrap()
          .to_vec()
      }
    }
  }

  /// Rebuilds the next value and everything inside it; checks that its row names `parent`, `sentence_index` and
  /// `element`.
  fn value(&mut self, parent: u32, sentence_index: u32, element: u32) -> Value {
    let id = self.next;
    self.next += 1;

    let row = self.l2.nodes()[id];
    let kinds = self.l2.kinds()[id];

    assert_eq!(row[node::PARENT], parent, "row {id}: parent");
    assert_eq!(row[node::SENTENCE], sentence_index, "row {id}: sentence");
    assert_eq!(row[node::ELEMENT], element, "row {id}: element");

    let id = u32::try_from(id).unwrap();
    // The root's children are the sentences: their own index is the sentence below them.
    let child_sentence = |index: u32| if parent == NO_REF { index } else { sentence_index };

    if kinds[kind::CLASS] == 0 {
      assert_eq!(row[node::NDIMS], 0, "a zero-byte [] has no dims");

      return Value::Empty;
    }

    let dims = Dims::new(self.l2.dims_of(&row).unwrap());
    let storage = |code: u8| DataType::from_code(u32::from(code)).unwrap();

    match ArrayClass::from_code(kinds[kind::CLASS]).unwrap() {
      ArrayClass::Cell => {
        let items = (0..dims.numel())
          .map(|i| {
            let i = u32::try_from(i).unwrap();
            self.value(id, child_sentence(i), i)
          })
          .collect();

        Value::Cell(Cell { dims, items })
      }
      ArrayClass::Struct => {
        let fields = self.sets[row[node::AUX] as usize].clone();
        let mut values = Vec::new();

        for e in 0..u32::try_from(dims.numel()).unwrap() {
          for _ in &fields {
            values.push(self.value(id, child_sentence(e), e));
          }
        }

        Value::Struct(Struct { dims, fields, values })
      }
      ArrayClass::Char => {
        let bytes = self.leaf_bytes(&row, kinds);

        let units = bytes
          .as_chunks::<2>()
          .0
          .iter()
          .map(|&unit| u16::from_le_bytes(unit))
          .collect();

        Value::Char(Char {
          dims,
          storage: storage(kinds[kind::STORAGE]),
          units,
        })
      }
      ArrayClass::Numeric(class) => {
        let bytes = self.leaf_bytes(&row, kinds);

        if kinds[kind::FLAGS] & kind::LOGICAL != 0 {
          return Value::Logical(Logical {
            dims,
            storage: storage(kinds[kind::STORAGE]),
            data: bytes.iter().map(|&b| b == 1).collect(),
          });
        }

        let imag = (kinds[kind::FLAGS] & kind::COMPLEX != 0).then(|| {
          let imag = if row[node::AUX] == NO_REF {
            Vec::new()
          } else {
            self.l2.block(row[node::AUX]).unwrap().to_vec()
          };

          (storage(kinds[kind::IMAG_STORAGE]), data_of(class, &imag))
        });

        Value::Numeric(Numeric {
          dims,
          storage: storage(kinds[kind::STORAGE]),
          real: data_of(class, &bytes),
          imag,
        })
      }
      other => panic!("row {id}: class {other:?} cannot be in L2"),
    }
  }
}

/// The value tree an L2 artifact holds, checking every linkage column on the way.
pub fn rebuild(dir: &Path) -> Value {
  let l2 = L2File::open(dir).unwrap();
  let schema: serde_json::Value = serde_json::from_slice(&fs::read(dir.join(layout::SCHEMA)).unwrap()).unwrap();
  let sets = serde_json::from_value(schema["field_sets"].clone()).unwrap();
  let mut rebuild = Rebuild { l2: &l2, sets, next: 0 };
  let value = rebuild.value(NO_REF, NO_REF, NO_REF);

  assert_eq!(rebuild.next, l2.nodes().len(), "every row belongs to the tree");

  value
}
