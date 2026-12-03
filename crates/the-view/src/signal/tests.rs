//! Unit tests of how a frame reads its stream: the channels it keeps, the references it subtracts, the rows it keeps.

use the_ir::{Channel, ChannelKind, Unit};

use super::*;

/// The default signal at `reference`.
fn signal(reference: Reference) -> Signal {
  Signal::default().reference(reference)
}

/// A montage of two EEG channels, an EOG channel between them, and a bad EEG channel.
fn montage() -> Montage {
  let channel = |name: &str, kind| Channel::new(name, kind, Unit::Microvolt);
  let bad = Channel {
    status: ChannelStatus::Bad,
    ..channel("Oz", ChannelKind::Eeg)
  };

  Montage::new(
    "test",
    vec![
      channel("Fz", ChannelKind::Eeg),
      channel("EOG", ChannelKind::Eog),
      channel("Cz", ChannelKind::Eeg),
      bad,
    ],
  )
}

#[test]
fn a_neural_stream_keeps_its_neural_channels_and_a_bad_one_reads_zero() -> Result<(), String> {
  let kept = Kept::new(StreamKind::Neural, &montage(), &signal(Reference::Native))?;
  let mut out = [9.0; 3];

  assert!(kept.row(&[1.0, 50.0, 3.0, 7.0], &mut out));
  assert_eq!(out, [1.0, 3.0, 0.0], "EOG dropped, Oz bad");

  let all = Kept::new(StreamKind::Auxiliary, &montage(), &signal(Reference::Native))?;
  assert_eq!(all.good().len(), 4, "another kind of stream keeps every channel");

  Ok(())
}

#[test]
fn references_subtract_the_good_channels_mean_or_one_channel() -> Result<(), String> {
  let mut out = [0.0; 3];

  let average = Kept::new(StreamKind::Neural, &montage(), &signal(Reference::Average))?;
  assert!(average.row(&[1.0, 50.0, 3.0, 7.0], &mut out));
  assert_eq!(out, [-1.0, 1.0, 0.0], "the mean of Fz and Cz, not of the bad Oz");

  let cz = Kept::new(StreamKind::Neural, &montage(), &signal(Reference::Channel("Cz".into())))?;
  assert!(cz.row(&[1.0, 50.0, 3.0, 7.0], &mut out));
  assert_eq!(out, [-2.0, 0.0, 0.0]);

  assert!(
    Kept::new(
      StreamKind::Neural,
      &montage(),
      &signal(Reference::Channel("EOG".into()))
    )
    .is_err(),
    "not kept"
  );
  assert!(
    Kept::new(StreamKind::Neural, &montage(), &signal(Reference::Channel("Oz".into()))).is_err(),
    "bad"
  );

  Ok(())
}

#[test]
fn a_row_with_a_gap_in_a_good_channel_is_invalid_and_a_gap_in_a_bad_one_is_not() -> Result<(), String> {
  let kept = Kept::new(StreamKind::Neural, &montage(), &signal(Reference::Average))?;
  let mut out = [0.0; 3];

  assert!(!kept.row(&[f32::NAN, 0.0, 1.0, 1.0], &mut out));
  assert!(
    kept.row(&[1.0, f32::NAN, 1.0, f32::NAN], &mut out),
    "EOG is not kept, Oz is bad"
  );

  // Validity alone agrees with reading the row.
  for input in [
    [f32::NAN, 0.0, 1.0, 1.0],
    [1.0, f32::NAN, 1.0, f32::NAN],
    [1.0, 2.0, f32::INFINITY, 0.0],
  ] {
    assert_eq!(kept.valid(&input), kept.row(&input, &mut out), "{input:?}");
  }

  Ok(())
}

#[test]
fn an_eog_signal_keeps_only_the_eog_channels_and_may_be_re_referenced_among_them() -> Result<(), String> {
  let eog = Signal::default().channels(Channels::Eog);
  let kept = Kept::new(StreamKind::Neural, &montage(), &eog)?;
  let mut out = [9.0; 1];

  assert!(kept.row(&[1.0, 50.0, 3.0, 7.0], &mut out));
  assert_eq!(out, [50.0], "the EOG channel alone");
  assert!(
    Kept::new(
      StreamKind::Neural,
      &montage(),
      &eog.reference(Reference::Channel("Fz".into()))
    )
    .is_err(),
    "an EEG channel is not kept"
  );

  Ok(())
}
