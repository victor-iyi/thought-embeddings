//! Walks one value tree into rows of the fields index: one row per value, with its dims and where its data went.

use the_adapter::IngestError;
use the_adapter::mat::{CELL, Dims, Value};
use the_store::StoreError;

use super::L2Writer;
use crate::zuco::dense;
use crate::zuco::layout::{self, Frame, NO_REF, Source, kind, node};

/// What a path pattern means to the sample layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Special {
  /// An ordinary value: a block, or nothing.
  None,
  /// `sentenceData.rawData`: a sentence buffer for `samples/eeg.npy`.
  Sentence,
  /// `sentenceData.word.rawEEG{}`: a fixation's EEG segment, placed against the sentence buffers.
  Eeg,
  /// `sentenceData.word.rawET{}`: a fixation's eye tracking, for `samples/et.npy`.
  Et,
}

impl L2Writer {
  /// What path id `path` means to the sample layout, classifying every path up to it on first use.
  fn special(&mut self, path: u32) -> Special {
    // A path no pattern has means nothing to the layout; never grow the table up to an id the census does not know.
    if path as usize >= self.census.paths().len() {
      return Special::None;
    }

    while self.special.len() <= path as usize {
      let pattern = self.census.pattern(dense(self.special.len()));

      self.special.push(match pattern {
        layout::RAW_DATA => Special::Sentence,
        layout::RAW_EEG => Special::Eeg,
        layout::RAW_ET => Special::Et,
        _ => Special::None,
      });
    }

    self.special[path as usize]
  }

  /// Appends `dims` (`None` for a zero-byte `[]`) to the dims column; returns its start and length.
  pub(super) fn push_dims(&mut self, dims: Option<&Dims>) -> Result<(u32, u32), StoreError> {
    let start = dense(self.dims.len());
    let Some(dims) = dims else { return Ok((start, 0)) };

    for &dim in dims.iter() {
      self.dims.push([dim])?;
    }

    Ok((start, dense(dims.len())))
  }

  /// Writes `value` (and, for a container, everything inside it) as rows of the fields index; returns its row.
  ///
  /// # Arguments
  ///
  /// * `value` - the value to write, consumed: sample matrices move into the sample files without a copy.
  /// * `path` - its path id in the census.
  /// * `parent` - the fields-index row of the struct or cell holding it.
  /// * `sentence` - the sentence (root element) it belongs to.
  /// * `element` - its position in its parent: the struct element index, or the cell index.
  /// * `owner` - the struct element that owns it: for a cell item, the cell's own element (for `rawEEG{}`, the word),
  ///   which keys its fixation slot together with `element`.
  pub(super) fn emit(
    &mut self,
    value: Value,
    path: u32,
    parent: u32,
    sentence: u32,
    element: u32,
    owner: u32,
  ) -> Result<u32, IngestError> {
    let id = dense(self.nodes.len());
    self.census.record(path, &value);

    let (dims_start, ndims) = self.push_dims(value.dims())?;
    let mut row = [NO_REF; node::WIDTH];
    row[node::PATH] = path;
    row[node::PARENT] = parent;
    row[node::SENTENCE] = sentence;
    row[node::ELEMENT] = element;
    row[node::DIMS_START] = dims_start;
    row[node::NDIMS] = ndims;

    let mut kinds = [0; kind::WIDTH];
    kinds[kind::CLASS] = value.class().map_or(0, the_adapter::mat::ArrayClass::code);

    let numel = value.numel();
    let frame = Frame::of(matches!(value, Value::Char(_)), numel);
    let special = self.special(path);
    let mut samples = false;

    match value {
      Value::Empty => self.leaf(row, kinds)?,
      Value::Numeric(numeric) => {
        kinds[kind::STORAGE] = storage_code(numeric.storage);

        if let Some((storage, _)) = &numeric.imag {
          kinds[kind::FLAGS] |= kind::COMPLEX;
          kinds[kind::IMAG_STORAGE] = storage_code(*storage);
        }

        if numel > 0 {
          let (source, reference) = match self.samples(numeric, special, sentence, owner, element, id)? {
            Ok(placed) => {
              samples = true;
              placed
            }
            Err(numeric) => {
              if let Some((_, imag)) = &numeric.imag {
                row[node::AUX] = self.block(imag.as_bytes(), frame)?;
              }

              (Source::Block, self.block(numeric.real.as_bytes(), frame)?)
            }
          };

          kinds[kind::SOURCE] = source as u8;
          row[node::REF] = reference;
        }

        self.leaf(row, kinds)?;
      }
      Value::Logical(logical) => {
        kinds[kind::FLAGS] |= kind::LOGICAL;
        kinds[kind::STORAGE] = storage_code(logical.storage);

        if numel > 0 {
          // A `bool` is one byte, 0 or 1: the block borrows the values as they are.
          row[node::REF] = self.block(bytemuck::cast_slice(&logical.data), frame)?;
          kinds[kind::SOURCE] = Source::Block as u8;
        }

        self.leaf(row, kinds)?;
      }
      Value::Char(text) => {
        kinds[kind::STORAGE] = storage_code(text.storage);

        if numel > 0 {
          row[node::REF] = self.block(bytemuck::cast_slice(&text.units), frame)?;
          kinds[kind::SOURCE] = Source::Block as u8;
        }

        self.leaf(row, kinds)?;
      }
      Value::Cell(cell) => {
        self.leaf(row, kinds)?;

        let items = self.census.child(path, CELL);

        for (index, item) in cell.items.into_iter().enumerate() {
          // A cell item's owner is the cell's own element: for `rawEEG{}`, the word.
          self.emit(item, items, id, sentence, dense(index), element)?;
        }
      }
      Value::Struct(s) => {
        let set = self.census.field_set(&s.fields);
        self.census.record_struct(path, set, s.len());
        row[node::AUX] = set;
        self.leaf(row, kinds)?;

        let ids: Vec<u32> = s.fields.iter().map(|name| self.census.child(path, name)).collect();

        if !ids.is_empty() {
          for (index, item) in s.values.into_iter().enumerate() {
            let (item_element, field) = (dense(index / ids.len()), index % ids.len());
            self.emit(item, ids[field], id, sentence, item_element, item_element)?;
          }
        }
      }
    }

    // A fixation slot whose value is not a sample matrix (a `1 x 1` double NaN, say) still gets its segment row, so
    // cell order lines up with `fixPositions`.
    if !samples && matches!(special, Special::Eeg | Special::Et) {
      self.note_other(special, sentence, owner, element, id);
    }

    Ok(id)
  }

  /// Appends one value's fields-index `row` and its `kinds` row.
  pub(super) fn leaf(&mut self, row: [u32; node::WIDTH], kinds: [u8; kind::WIDTH]) -> Result<(), StoreError> {
    self.nodes.push(row)?;
    self.kinds.push(kinds)
  }
}

/// A MAT storage type's code, as one byte.
fn storage_code(storage: the_adapter::mat::DataType) -> u8 {
  u8::try_from(storage.code()).unwrap_or(u8::MAX)
}
