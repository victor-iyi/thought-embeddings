//! [`Read`]: the store artifacts a frame reads, so a caller can name exactly the bytes a batch comes from.

use std::str::FromStr;

use the_ir::layout::spans_path;
use the_store::Key;

use super::Frame;

/// One store artifact a frame reads, and the file group inside it that it reads.
///
/// `group` is a path prefix inside the artifact (its files whose paths start with it), or `None` for the whole
/// artifact. The roles are [`Read::EPOCHS`], [`Read::SAMPLES`], [`Read::SPANS`], [`Read::RESAMPLED`],
/// [`Read::MASKS`] and [`Read::SPLITS`].
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_view::{Epoch, Read, Signal, View, testing};
///
/// let root = the_view::testing::tempdir()?;
/// let store = the_store::Store::open(root.path())?;
/// testing::reading(&store, "reading")?;
///
/// let view = View::open(&store, "reading")?;
/// let epochs = view.epochs(&Epoch::new(EventKind::Fixation, "eeg"))?;
/// let frame = view.frame(&epochs, &Signal::default())?;
///
/// // The epochs, then each recording's EEG parts: no resampling, and no fold.
/// let reads = frame.reads();
/// let roles: Vec<&str> = reads.iter().map(|read| read.role).collect();
/// assert_eq!(roles, [Read::EPOCHS, Read::SAMPLES, Read::SAMPLES]);
/// assert_eq!(reads[1].group.as_deref(), Some("streams/eeg/"));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Read {
  /// What the frame reads it for.
  pub role: &'static str,
  /// The artifact's key.
  pub key: Key,
  /// The file group read, as a path prefix inside the artifact; `None` for all of it.
  pub group: Option<String>,
}

impl Read {
  /// The epochs artifact: which rows each epoch covers.
  pub const EPOCHS: &'static str = "epochs";
  /// A recording artifact, of which the frame reads one stream's sample parts and spans.
  pub const SAMPLES: &'static str = "samples";
  /// A recording artifact of a resampled stream, of which the frame reads the stream's spans table only.
  pub const SPANS: &'static str = "spans";
  /// A resampled stream, read in place of the recording's parts.
  pub const RESAMPLED: &'static str = "resampled";
  /// The masks of a fold: which unit each epoch belongs to.
  pub const MASKS: &'static str = "masks";
  /// The split of a fold: which units train, validate, test or calibrate.
  pub const SPLITS: &'static str = "splits";
}

impl Frame {
  /// Every artifact this frame reads, in a fixed order: the epochs, then per selected recording the sample parts
  /// of the stream (or, resampled, the stream's spans table and the resampled artifact), then in a fold the masks
  /// and the splits. A fit is passed beside it.
  ///
  /// # Examples
  ///
  /// See [`Read`].
  #[must_use]
  pub fn reads(&self) -> Vec<Read> {
    let read = |role, key| Read { role, key, group: None };

    let mut reads = vec![read(Read::EPOCHS, self.epochs.key())];

    for source in self.sources.iter() {
      let stream = &source.recording.streams()[source.stream].meta.name;

      // A recording is opened from its store folder, which the store names by the recording's key.
      let key = source
        .recording
        .dir()
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| Key::from_str(name).ok());

      // A resampled stream's rows are found through the recording's spans table; its samples are the artifact's.
      let (role, group) = match &source.resampled {
        None => (Read::SAMPLES, format!("streams/{stream}/")),
        Some(_) => (Read::SPANS, spans_path(stream)),
      };

      reads.extend(key.map(|key| Read {
        role,
        key,
        group: Some(group),
      }));

      reads.extend(
        source
          .resampled
          .as_ref()
          .map(|resampled| read(Read::RESAMPLED, resampled.key())),
      );
    }

    if let Some(fold) = self.folded() {
      let (masks, splits, _) = fold.identity();

      reads.push(read(Read::MASKS, masks));
      reads.push(read(Read::SPLITS, splits));
    }

    reads
  }
}
