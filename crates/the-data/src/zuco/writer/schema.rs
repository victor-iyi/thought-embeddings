//! The two JSON files of an artifact: `schema.json` (paths, field sets, column names and codes) and `report.json` (the
//! counts gathered while writing).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::Serialize;
use the_adapter::IngestError;
use the_store::{FileEntry, Key};

use super::L2Writer;
use crate::zuco::layout::{
  self, ALIGNMENT_NONE, EtKind, Frame, LAYOUT_VERSION, NO_REF, NONE, SegmentKind, Source, block, kind, node, segment,
  sentence,
};
use crate::zuco::report::{BlockCounts, FieldCounts, FileReport, SampleCounts, SegmentCounts};

/// `fields/schema.json`.
#[derive(Serialize)]
pub(super) struct Schema<'a> {
  /// [`LAYOUT_VERSION`].
  layout: u32,
  /// The root variable.
  variable: &'a str,
  /// Every path pattern, by id.
  paths: Vec<SchemaPath<'a>>,
  /// Every struct field set, by id.
  field_sets: &'a [Vec<String>],
  /// Struct elements per (path, field set).
  struct_elements: Vec<StructElements>,
  /// Column names of every table.
  columns: Columns,
  /// What the small codes in the tables mean.
  codes: Codes,
}

/// One path pattern of `schema.json`.
#[derive(Serialize)]
struct SchemaPath<'a> {
  /// The path id the fields index uses.
  id: usize,
  /// The pattern, such as `sentenceData.word.content`.
  pattern: &'a str,
  /// Values per MATLAB class.
  classes: &'a BTreeMap<String, u64>,
  /// Each dimension's range, by position.
  dims: &'a BTreeMap<usize, the_adapter::mat::DimsRange>,
}

/// How many elements the structs of one path and field set hold.
#[derive(Serialize)]
struct StructElements {
  /// The path id.
  path: u32,
  /// The field set id.
  field_set: u32,
  /// Struct elements, summed over values.
  elements: u64,
}

/// Column names of every table, as `schema.json` repeats them.
#[derive(Serialize)]
struct Columns {
  /// [`sentence::NAMES`].
  sentences: &'static [&'static str],
  /// [`segment::NAMES`].
  segments: &'static [&'static str],
  /// [`node::NAMES`].
  fields_index: &'static [&'static str],
  /// [`kind::NAMES`].
  fields_kinds: &'static [&'static str],
  /// [`block::NAMES`].
  blocks: &'static [&'static str],
}

/// What the codes stored in the tables mean, as `schema.json` lists them.
#[derive(Serialize)]
struct Codes {
  /// [`Source`] names, by code.
  source: [&'static str; 5],
  /// [`SegmentKind`] names, by code.
  segment_kind: [&'static str; 5],
  /// [`Frame`] files, by code.
  frame: [&'static str; 2],
  /// [`EtKind`] names, by code.
  et_kind: [&'static str; 3],
  /// [`ALIGNMENT_NONE`].
  alignment_none: i64,
  /// [`NONE`].
  none: i64,
  /// [`NO_REF`].
  no_ref: u32,
  /// The kind-row flag bits, by name.
  flags: [(&'static str, u8); 2],
}

impl L2Writer {
  /// The file's `report.json`, from the counts gathered while writing.
  pub(super) fn report(&self) -> FileReport {
    let mut segments = SegmentCounts {
      slots: self.segments.len() as u64,
      ..SegmentCounts::default()
    };

    // Counted by code and named once at the end: no name is built per segment row.
    let mut eeg = [0_u64; SegmentKind::ALL.len()];
    let mut et = [0_u64; EtKind::ALL.len()];
    let mut alignment: BTreeMap<i64, u64> = BTreeMap::new();

    for row in &self.segments {
      let kind = SegmentKind::from_code(row[segment::KIND]);

      if let Some(kind) = kind {
        eeg[kind as usize] += 1;
      }

      if let Some(kind) = EtKind::from_code(row[segment::ET_KIND]) {
        et[kind as usize] += 1;
      }

      if matches!(
        kind,
        Some(SegmentKind::Slice | SegmentKind::PrefixSlice | SegmentKind::Own)
      ) {
        *alignment.entry(row[segment::ALIGNMENT]).or_default() += 1;
      }
    }

    segments.eeg = named(SegmentKind::ALL.map(SegmentKind::name), eeg);
    segments.et = named(EtKind::ALL.map(EtKind::name), et);

    segments.alignment = alignment
      .into_iter()
      .map(|(alignment, slots)| (alignment_name(alignment), slots))
      .collect();

    segments.shifted_sentences = self
      .shifted
      .iter()
      .map(|(&alignment, sentences)| (alignment_name(alignment), sentences.clone()))
      .collect();

    let words = self
      .census
      .paths()
      .iter()
      .position(|p| p.pattern == layout::WORD)
      .map_or(0, |path| {
        self
          .census
          .struct_elements()
          .iter()
          .filter(|((p, _), _)| *p as usize == path)
          .map(|(_, &elements)| elements)
          .sum()
      });

    FileReport {
      layout: LAYOUT_VERSION,
      variable: self.census.pattern(self.root).to_owned(),
      sentences: self.sentences.len() as u64,
      sentences_with_raw: self.sentences.iter().filter(|s| s[sentence::HAS_RAW] == 1).count() as u64,
      words,
      values: self.nodes.len() as u64,
      samples: SampleCounts {
        eeg_rows: self.eeg_rows,
        eeg_own_rows: self.own_rows,
        eeg_prefix_rows: self.prefix_rows,
        et_rows: self.et_rows,
        segment_rows: self.segment_rows,
      },
      segments,
      blocks: BlockCounts {
        values: self.block_values,
        bytes: self.block_bytes,
        unique: self.blocks.len() as u64,
        unique_bytes: self.frames.iter().map(|f| f.len).sum(),
        small_unique_bytes: self.frames[Frame::Small as usize].len,
      },
      fields: self
        .census
        .paths()
        .iter()
        .map(|p| {
          (
            p.pattern.clone(),
            FieldCounts {
              present: p.present,
              zero: p.zero,
              empty: p.empty,
              missing: p.missing,
              nan: p.nan,
              with_nan: p.with_nan,
              non_ascii: p.non_ascii,
              replacement: p.replacement,
            },
          )
        })
        .collect(),
    }
  }

  /// The file's `schema.json`.
  pub(super) fn schema(&self) -> Schema<'_> {
    Schema {
      layout: LAYOUT_VERSION,
      variable: self.census.pattern(self.root),
      paths: self
        .census
        .paths()
        .iter()
        .enumerate()
        .map(|(id, p)| SchemaPath {
          id,
          pattern: &p.pattern,
          classes: &p.classes,
          dims: &p.dims,
        })
        .collect(),
      field_sets: self.census.field_sets(),
      struct_elements: self
        .census
        .struct_elements()
        .iter()
        .map(|(&(path, field_set), &elements)| StructElements {
          path,
          field_set,
          elements,
        })
        .collect(),
      columns: Columns {
        sentences: &sentence::NAMES,
        segments: &segment::NAMES,
        fields_index: &node::NAMES,
        fields_kinds: &kind::NAMES,
        blocks: &block::NAMES,
      },
      codes: Codes {
        source: Source::ALL.map(|s| match s {
          Source::None => "none",
          Source::Block => "block",
          Source::Sentence => "sentence",
          Source::Segment => "segment",
          Source::Et => "et",
        }),
        segment_kind: SegmentKind::ALL.map(SegmentKind::name),
        frame: Frame::ALL.map(Frame::path),
        et_kind: EtKind::ALL.map(EtKind::name),
        alignment_none: ALIGNMENT_NONE,
        none: NONE,
        no_ref: NO_REF,
        flags: [("logical", kind::LOGICAL), ("complex", kind::COMPLEX)],
      },
    }
  }
}

/// The non-zero `counts` by name: `names[code]` names `counts[code]`.
fn named<const N: usize>(names: [&str; N], counts: [u64; N]) -> BTreeMap<String, u64> {
  names
    .into_iter()
    .zip(counts)
    .filter(|&(_, count)| count > 0)
    .map(|(name, count)| (name.to_owned(), count))
    .collect()
}

/// An alignment as the report names it: `none`, `+1`, `0` or `-1`.
fn alignment_name(alignment: i64) -> String {
  match alignment {
    ALIGNMENT_NONE => "none".to_owned(),
    a if a > 0 => format!("+{a}"),
    a => a.to_string(),
  }
}

// The entry is hashed from the bytes in hand, so the store does not read the file back to hash it.
/// Writes `value` as pretty JSON with a trailing newline at `relative` in `dir`; returns the file's manifest entry.
pub(super) fn write_json(dir: &Path, relative: &str, value: &impl Serialize) -> Result<FileEntry, IngestError> {
  let path = dir.join(relative);

  let mut text = serde_json::to_vec_pretty(value).map_err(|source| IngestError::Json {
    path: path.clone(),
    source,
  })?;

  text.push(b'\n');

  fs::write(&path, &text).map_err(|source| IngestError::io(&path, source))?;

  Ok(FileEntry {
    path: relative.to_owned(),
    bytes: text.len() as u64,
    blake3: Key::from(blake3::hash(&text)),
  })
}
