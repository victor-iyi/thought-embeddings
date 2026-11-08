//! ZuCo 1.0 (Hollenstein et al. 2018): 12 subjects reading English sentences with simultaneous 105-channel EEG and
//! eye tracking, in three tasks. [`Zuco1`] is its adapter: the engine fetches its results files from OSF, parses each
//! into L2 once, checks L2 against `tools/parity` and lowers it into THE-IR.
//!
//! L2 is the canonical form of one `results*.mat` file: lossless, generic, schema-driven, and digested.
//!
//! Every value of every field is kept in its MATLAB class, storage type and dims, with its presence (`missing`,
//! a zero-byte `[]`, or a value); NaNs are kept bit for bit. The files fall in three groups, each with its own
//! group hash for early cutoff: `samples/` (sentence EEG, own segments no sentence buffer holds, prefix slices
//! stored whole, eye tracking), `index/` (one row per sentence and per fixation slot; a slot's EEG is a verified
//! view into its own, the next or the previous sentence's buffer, and `alignment` says which), and `fields/` (the
//! whole value tree, one row per value, every non-sample value as a deduplicated block in one of two zstd frames,
//! a small one for text and one-element values and a bulk one for the rest, and `schema.json`).
//! [`digest()`] recomputes from the artifact alone the per-pattern digests `tools/parity` computes with scipy, and
//! [`lower_file`] lowers the artifact into one THE-IR recording (the [`card`] says what ZuCo 1.0 is, [`montage()`]
//! where its 105 channels sit).
//!
//! # Examples
//!
//! A one-sentence results file written with the MAT test writer, parsed into L2, read back and digested:
//!
//! ```
//! use the_data::zuco1::{self, L2File};
//! use the_ingest::mat::testing::{WriteOptions, write_mat};
//! use the_ingest::mat::{Char, Data, Numeric, Struct, Value};
//! use the_store::Cancel;
//!
//! let sentences = Value::Struct(Struct {
//!   dims: [1, 1].into(),
//!   fields: vec!["content".to_owned(), "rawData".to_owned()],
//!   values: vec![
//!     Value::Char(Char::from_text("Hello there")),
//!     Value::Numeric(Numeric::new([105, 2], Data::F32(vec![0.5; 210]))),
//!   ],
//! });
//! let bytes = write_mat(&[("sentenceData", &sentences)], WriteOptions::default())?;
//! let work = tempfile::tempdir()?;
//! let source = work.path().join("resultsZAB_NR.mat");
//! let l2_dir = work.path().join("l2");
//!
//! let (_entries, report) =
//!   zuco1::write_l2(std::io::Cursor::new(bytes), &source, &l2_dir, &Cancel::new(), &mut |_| {})?;
//! assert_eq!((report.sentences, report.sentences_with_raw, report.samples.eeg_rows), (1, 1, 2));
//!
//! let l2 = L2File::open(&l2_dir)?;
//! let nodes = l2.nodes()?;
//! let kinds = l2.kinds()?;
//! let texts: Vec<String> =
//!   nodes.iter().zip(kinds).filter_map(|(row, &kind)| l2.text(row, kind).transpose()).collect::<Result<_, _>>()?;
//! assert_eq!(texts, ["Hello there"]);
//!
//! let digest = zuco1::digest(&l2, &Cancel::new())?;
//! assert_eq!(digest["sentenceData.content"].count, 1);
//! assert_eq!(digest["sentenceData.rawData"].count, 1);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

// ZuCo 2.0 (`crate::zuco2`) holds the same results-file schema, so the L2 layout, writer, reader, placement, digest and
// lowering below serve both corpora; only reading the file (MAT v5 here, v7.3 there) and the corpus's identity differ.
pub mod adapter;
pub mod digest;
pub mod l2;
pub mod layout;
pub mod lower;
pub mod montage;
pub mod placement;
pub mod report;
pub mod writer;

pub use adapter::{DIGEST_SPEC, OSF_PROJECT, Summary, Task, Zuco1, parse_name, write_l2};
pub use digest::{Agreement, Digest, Parity, PatternDigest, PatternParity, compare, digest};
pub use l2::L2File;
pub use layout::{EtKind, LAYOUT_VERSION, Precision, SegmentKind, Source};
pub use lower::{ADAPTER_VERSION, DATASET, card, lower_file};
pub use montage::montage;
pub use placement::{Bits, Placement, place};
pub use report::{BlockCounts, FieldCounts, FileReport, SampleCounts, SegmentCounts};
pub use writer::L2Writer;
