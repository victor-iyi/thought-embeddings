//! `Encoder` and `Tokenizer`: a registry model opened once and held by the caller, serving many calls; and the
//! one-shot `encode` and `tokenize`, which open and serve in one job.

mod encoder;
mod open;
mod openers;
mod tokenizer;
mod vectors;

pub(crate) use encoder::PyEncoder;
pub(super) use open::{Encoded, encode_with, open_text_encoder, open_text_tokenizer};
pub(crate) use openers::{open_encoder, open_tokenizer, start_open_encoder, start_open_tokenizer};
pub(crate) use tokenizer::PyTokenizer;
pub(super) use vectors::{Vectors, delivered_ids, delivered_vectors, vectors_of};
