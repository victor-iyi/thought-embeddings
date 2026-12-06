//! Tests of the filter pipeline run in reverse.

use super::*;

#[test]
fn a_pipeline_is_named_by_the_filters_its_chunk_does_not_skip() {
  let matlab = [Filter::Shuffle(8), Filter::Deflate];
  assert_eq!(pipeline(&matlab, 0), Pipeline::DeflateShuffle(8));
  assert_eq!(pipeline(&matlab, 0b01), Pipeline::Deflate);
  assert_eq!(pipeline(&matlab, 0b10), Pipeline::Shuffle(8));
  assert_eq!(pipeline(&matlab, 0b11), Pipeline::Plain);
  assert_eq!(pipeline(&[Filter::Shuffle(1), Filter::Deflate], 0), Pipeline::Deflate);
  assert_eq!(pipeline(&[Filter::Deflate, Filter::Deflate], 0), Pipeline::Other);
  assert_eq!(pipeline(&[Filter::Deflate, Filter::Shuffle(4)], 0), Pipeline::Other);
  assert!(!masked(u32::MAX, 40), "a mask has no bit for a 41st filter");
}

#[test]
fn a_shuffled_chunk_shorter_than_one_element_is_kept_as_it_is() {
  let mut out = Vec::new();
  unshuffle(&[1, 2, 3], 8, &mut out);

  assert_eq!(out, [1, 2, 3]);

  unshuffle(&[1, 3, 2, 4, 9], 2, &mut out);
  assert_eq!(out, [1, 2, 3, 4, 9]);
}

#[test]
fn shuffled_deflated_data_unfilters_to_its_elements() {
  use std::io::Write as _;

  let values: Vec<u8> = [1_u32, 2, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
  let mut shuffled = vec![0; values.len()];

  for (element, bytes) in values.as_chunks::<4>().0.iter().enumerate() {
    for (byte, &b) in bytes.iter().enumerate() {
      shuffled[byte * 3 + element] = b;
    }
  }

  let mut encoder = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
  encoder.write_all(&shuffled).unwrap_or_default();

  let packed = encoder.finish().unwrap_or_default();

  let filters = [Filter::Shuffle(4), Filter::Deflate];
  assert_eq!(unfilter(packed.clone(), &filters, 0, 12, 0).ok(), Some(values));

  assert!(
    unfilter(packed, &filters, 0, 16, 0).is_err(),
    "a chunk of the wrong size"
  );
}

#[test]
fn a_chunk_shape_its_stored_bytes_cannot_inflate_to_is_refused_before_its_buffer_is_made() {
  let mut chunks = Chunks::default();
  chunks
    .chunk_raw
    .extend_from_slice(&[0x78, 0x9c, 0, 0, 0, 0, 0, 0, 0, 0]);

  // Ten stored bytes inflate to 10,320 at the very most; a forged chunk shape claims a gigabyte.
  for pipeline in [Pipeline::Deflate, Pipeline::DeflateShuffle(8)] {
    let forged = decode_chunk(&mut chunks, pipeline, &[], 0, 1 << 30, 7).map(<[u8]>::len);

    assert!(
      matches!(&forged, Err(Hdf5Error::Malformed { offset: 7, what }) if what.contains("cannot inflate")),
      "{forged:?}"
    );

    assert_eq!((chunks.chunk.capacity(), chunks.shuffled.capacity()), (0, 0));
  }

  // At the bound the chunk is inflated, and refused for what it is: no zlib stream of that size.
  let within = decode_chunk(&mut chunks, Pipeline::Deflate, &[], 0, 10 * DEFLATE_MAX_RATIO, 7).map(<[u8]>::len);

  assert!(
    matches!(&within, Err(Hdf5Error::Malformed { what, .. }) if !what.contains("cannot inflate")),
    "{within:?}"
  );
}
