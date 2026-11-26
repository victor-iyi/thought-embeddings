//! [`Read`]: the store artifacts a frame reads, so a caller can name exactly the bytes a batch comes from.

use std::str::FromStr;

use the_ir::layout::spans_path;
use the_store::{Closed, Key};

use super::Frame;

/// One store artifact a frame reads, and the file group inside it that it reads.
///
/// `group` is a path prefix inside the artifact (its files whose paths start with it), or `None` for the whole
/// artifact. Its [`ReadRole`] says what the frame reads it for.
///
/// # Examples
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// use the_ir::EventKind;
/// use the_view::{Epoch, ReadRole, Signal, View, testing};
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
/// let roles: Vec<ReadRole> = reads.iter().map(|read| read.role).collect();
/// assert_eq!(roles, [ReadRole::Epochs, ReadRole::Samples, ReadRole::Samples]);
/// assert_eq!(reads[1].group.as_deref(), Some("streams/eeg/"));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Read {
  /// What the frame reads it for.
  pub role: ReadRole,
  /// The artifact's key.
  pub key: Key,
  /// The file group read, as a path prefix inside the artifact; `None` for all of it.
  pub group: Option<String>,
}

/// What a frame reads an artifact for; its name is the role an inputs bill records (`epochs`, `samples`, ...).
///
/// # Examples
///
/// ```
/// use the_view::ReadRole;
///
/// assert_eq!(ReadRole::Resampled.name(), "resampled");
/// assert_eq!(ReadRole::NAMES, ["epochs", "samples", "spans", "resampled", "masks", "splits"]);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Closed)]
#[closed(rename_all = "snake_case")]
pub enum ReadRole {
  /// The epochs artifact: which rows each epoch covers.
  Epochs,
  /// A recording artifact, of which the frame reads one stream's sample parts and spans.
  Samples,
  /// A recording artifact of a resampled stream, of which the frame reads the stream's spans table only.
  Spans,
  /// A resampled stream, read in place of the recording's parts.
  Resampled,
  /// The masks of a fold: which unit each epoch belongs to.
  Masks,
  /// The split of a fold: which units train, validate, test or calibrate.
  Splits,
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

    let mut reads = vec![read(ReadRole::Epochs, self.epochs.key())];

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
        None => (ReadRole::Samples, format!("streams/{stream}/")),
        Some(_) => (ReadRole::Spans, spans_path(stream)),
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
          .map(|resampled| read(ReadRole::Resampled, resampled.key())),
      );
    }

    if let Some(fold) = self.folded() {
      let (masks, splits, _) = fold.identity();

      reads.push(read(ReadRole::Masks, masks));
      reads.push(read(ReadRole::Splits, splits));
    }

    reads
  }
}
