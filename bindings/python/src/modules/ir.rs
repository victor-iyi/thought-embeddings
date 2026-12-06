//! The `ir` submodule of the native module: its exports and the type aliases of its closed sets.

use pyo3::prelude::*;

/// THE-IR: every dataset, whatever its format, lowered into the same streams, events, extents, features and texts.
#[pymodule(submodule, module = "_native", gil_used = false)]
pub(crate) mod ir {
  /// What an event is; see `EVENT_KINDS` for the codes.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const EventKind: crate::choice::Alias<the::ir::EventKind> = crate::choice::Alias::NEW;
  /// The level of a text unit.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Level: crate::choice::Alias<the::ir::Level> = crate::choice::Alias::NEW;
  /// How the source knows when an event happened; see `TIMINGS` for the codes.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Timing: crate::choice::Alias<the::ir::Timing> = crate::choice::Alias::NEW;
  /// An event's part among concurrent stimuli; see `ROLES` for the codes.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Role: crate::choice::Alias<the::ir::Role> = crate::choice::Alias::NEW;
  /// What a stream carries; only `'neural'` streams count towards a dataset's neural capabilities.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const StreamKind: crate::choice::Alias<the::ir::StreamKind> = crate::choice::Alias::NEW;
  /// A capability a dataset can have, by its dotted name.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Capability: crate::choice::Alias<the::ir::Capability> = crate::choice::Alias::NEW;
  /// A recording modality a dataset card names.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Modality: crate::choice::Alias<the::ir::Modality> = crate::choice::Alias::NEW;
  /// The experimental paradigm a dataset card names.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Paradigm: crate::choice::Alias<the::ir::Paradigm> = crate::choice::Alias::NEW;
  /// How a dataset can be obtained.
  #[expect(non_upper_case_globals, reason = "a type alias, named as Python names its types")]
  #[pymodule_export]
  const Access: crate::choice::Alias<the::ir::Access> = crate::choice::Alias::NEW;

  #[pymodule_export]
  use crate::ir::{
    IrError, content_id, dataset_index, normalize, open_dataset, open_recording, open_recordings, start_dataset_index,
    unmet,
  };
  use the::ir::layout::{self, event, event_text, extent, span, unit};
  use the::ir::{Capability, EventKind, Level, Role, Timing};

  /// The IR version these constants describe.
  #[pymodule_export]
  const IR_VERSION: u32 = layout::IR_VERSION;
  /// A recording's description.
  #[pymodule_export]
  const RECORDING_JSON: &str = layout::RECORDING_JSON;
  /// A dataset's index.
  #[pymodule_export]
  const DATASET_JSON: &str = layout::DATASET_JSON;
  /// Event rows, `(events, len(EVENT_COLUMNS))` int64, columns `EVENT_COLUMNS`.
  #[pymodule_export]
  const EVENTS_PATH: &str = layout::EVENTS;
  /// The texts each event names, `(events, len(EVENT_TEXT_COLUMNS))` uint64, columns `EVENT_TEXT_COLUMNS`.
  #[pymodule_export]
  const EVENT_TEXTS_PATH: &str = layout::EVENT_TEXTS;
  /// Where events lie in the streams, `(extents, len(EXTENT_COLUMNS))` int64, columns `EXTENT_COLUMNS`.
  #[pymodule_export]
  const EXTENTS_PATH: &str = layout::EXTENTS;
  /// Per-event feature values, `(events, features)` float32, NaN where absent.
  #[pymodule_export]
  const FEATURES_PATH: &str = layout::FEATURES;
  /// Text units, `(units, len(UNIT_COLUMNS))` uint64, columns `UNIT_COLUMNS`.
  #[pymodule_export]
  const TEXT_UNITS_PATH: &str = layout::TEXT_UNITS;
  /// UTF-8 bytes of every text unit, `(bytes,)` uint8.
  #[pymodule_export]
  const TEXT_BYTES_PATH: &str = layout::TEXT_BYTES;
  /// Marks an absent row reference in the int64 tables.
  #[pymodule_export]
  const NONE: i64 = layout::NONE;
  /// Marks an absent text in the event text table.
  #[pymodule_export]
  const NO_TEXT: u64 = layout::NO_TEXT;
  /// Column names of a stream's span table.
  #[pymodule_export]
  const SPAN_COLUMNS: [&str; span::WIDTH] = span::NAMES;
  /// Column names of the event table.
  #[pymodule_export]
  const EVENT_COLUMNS: [&str; event::WIDTH] = event::NAMES;
  /// Column names of the event text table.
  #[pymodule_export]
  const EVENT_TEXT_COLUMNS: [&str; event_text::WIDTH] = event_text::NAMES;
  /// Column names of the extent table.
  #[pymodule_export]
  const EXTENT_COLUMNS: [&str; extent::WIDTH] = extent::NAMES;
  /// Column names of the text unit table.
  #[pymodule_export]
  const UNIT_COLUMNS: [&str; unit::WIDTH] = unit::NAMES;
  /// Event kinds by code: `sentence`, `word`, `fixation`, `word_onset`, `trial`.
  #[pymodule_export]
  const EVENT_KINDS: crate::choice::Names<EventKind> = crate::choice::Names::ALL;
  /// Text levels by code: `passage`, `sentence`, `word`, `label`, `character`, `phoneme`.
  #[pymodule_export]
  const LEVELS: crate::choice::Names<Level> = crate::choice::Names::ALL;
  /// How events are timed, by code: `unknown`, `eye_tracker`, `trigger`, `photodiode`, `forced_alignment`,
  /// `manual`, `derived`, `interpolated`.
  #[pymodule_export]
  const TIMINGS: crate::choice::Names<Timing> = crate::choice::Names::ALL;
  /// Event roles among concurrent stimuli, by code: `sole`, `attended`, `unattended`, `mixture`, `distractor`.
  #[pymodule_export]
  const ROLES: crate::choice::Names<Role> = crate::choice::Names::ALL;
  /// What a stream carries, as a recording's `kind` names it: `neural`, `gaze`, `audio`, `auxiliary`.
  #[pymodule_export]
  const STREAM_KINDS: crate::choice::Names<the::ir::StreamKind> = crate::choice::Names::ALL;
  /// Every capability a dataset can have, by its dotted name.
  #[pymodule_export]
  const CAPABILITIES: crate::choice::Names<Capability> = crate::choice::Names::ALL;
}
