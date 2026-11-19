//! The pickle of a state dict: protocol 2, only what `torch.load(weights_only=True)` allows.
//!
//! The opcodes used are `PROTO`, `GLOBAL`, `REDUCE`, `BINPERSID`, the container builders (`EMPTY_DICT`,
//! `EMPTY_LIST`, `MARK`, `SETITEMS`, `APPENDS`, `TUPLE`, `EMPTY_TUPLE`) and the scalar ones (`NONE`, `NEWTRUE`,
//! `NEWFALSE`, `BININT1`, `BININT2`, `BININT`, `LONG1`, `BINFLOAT`, `BINUNICODE`). Every tensor is a call of
//! `torch._utils._rebuild_tensor_v2` on a persistent storage `('storage', <StorageClass>, '<n>', 'cpu', numel)`.

use super::Plain;
use crate::{Dtype, FormatsError, TensorView};

/// A pickle being written, and the storages its tensors name, in order.
pub(super) struct Pickler<'a> {
  /// The pickle's bytes so far.
  pub(super) out: Vec<u8>,
  /// The bytes of storage `n`, for `n` in order.
  pub(super) storages: Vec<&'a [u8]>,
}

impl<'a> Pickler<'a> {
  /// A pickle holding only the protocol header.
  pub(super) fn new() -> Self {
    Self {
      out: vec![0x80, 2],
      storages: Vec::new(),
    }
  }

  /// Ends the pickle with `STOP`.
  pub(super) fn finish(mut self) -> (Vec<u8>, Vec<&'a [u8]>) {
    self.out.push(b'.');

    (self.out, self.storages)
  }

  /// `GLOBAL module name`.
  fn global(&mut self, module: &str, name: &str) {
    self.out.push(b'c');
    self.out.extend_from_slice(module.as_bytes());
    self.out.push(b'\n');
    self.out.extend_from_slice(name.as_bytes());
    self.out.push(b'\n');
  }

  /// An integer in the shortest opcode that holds it.
  fn int(&mut self, value: i64) {
    if let Ok(byte) = u8::try_from(value) {
      self.out.extend_from_slice(&[b'K', byte]);
    } else if let Ok(short) = u16::try_from(value) {
      self.out.push(b'M');
      self.out.extend_from_slice(&short.to_le_bytes());
    } else if let Ok(int) = i32::try_from(value) {
      self.out.push(b'J');
      self.out.extend_from_slice(&int.to_le_bytes());
    } else {
      // LONG1: the shortest two's-complement little-endian bytes that keep the sign.
      let bytes = value.to_le_bytes();
      let mut len = 8;
      while len > 1
        && ((bytes[len - 1] == 0 && bytes[len - 2] & 0x80 == 0)
          || (bytes[len - 1] == 0xff && bytes[len - 2] & 0x80 != 0))
      {
        len -= 1;
      }

      // `len` is between 1 and 8.
      self.out.extend_from_slice(&[0x8a, u8::try_from(len).unwrap_or(8)]);
      self.out.extend_from_slice(&bytes[..len]);
    }
  }

  /// A `BINUNICODE` string; refused above 4 GiB, which no name reaches.
  fn str(&mut self, text: &str) -> Result<(), FormatsError> {
    let len = u32::try_from(text.len()).map_err(|_| FormatsError::tensor(text, "a string above 4 GiB"))?;
    self.out.push(b'X');
    self.out.extend_from_slice(&len.to_le_bytes());
    self.out.extend_from_slice(text.as_bytes());

    Ok(())
  }

  /// A tuple of integers.
  fn int_tuple(&mut self, items: &[i64]) {
    if items.is_empty() {
      self.out.push(b')');
      return;
    }

    self.out.push(b'(');
    for &item in items {
      self.int(item);
    }

    self.out.push(b't');
  }

  /// `collections.OrderedDict()`.
  fn empty_ordered_dict(&mut self) {
    self.global("collections", "OrderedDict");
    self.out.extend_from_slice(b")R");
  }

  /// The tensors as an `OrderedDict`, in the order given.
  pub(super) fn state_dict(&mut self, tensors: &[TensorView<'a>]) -> Result<(), FormatsError> {
    self.empty_ordered_dict();
    if tensors.is_empty() {
      return Ok(());
    }

    self.out.push(b'(');
    for tensor in tensors {
      self.str(tensor.name)?;
      self.tensor(tensor)?;
    }

    self.out.push(b'u');

    Ok(())
  }

  /// A dict whose first entry is `first` (written by `write_first`), then `rest` in order.
  pub(super) fn dict_with<'p>(
    &mut self,
    first: &str,
    write_first: impl FnOnce(&mut Self) -> Result<(), FormatsError>,
    rest: impl IntoIterator<Item = (&'p String, &'p Plain)>,
  ) -> Result<(), FormatsError> {
    self.out.extend_from_slice(b"}(");
    self.str(first)?;
    write_first(self)?;
    for (key, value) in rest {
      self.str(key)?;
      self.plain(value)?;
    }

    self.out.push(b'u');

    Ok(())
  }

  /// One tensor: `_rebuild_tensor_v2(storage, 0, shape, stride, False, OrderedDict())`.
  fn tensor(&mut self, tensor: &TensorView<'a>) -> Result<(), FormatsError> {
    let too_big = || FormatsError::tensor(tensor.name, "a dimension above the largest pickle integer");
    let shape: Vec<i64> = tensor
      .shape
      .iter()
      .map(|&dim| i64::try_from(dim))
      .collect::<Result<_, _>>()
      .map_err(|_| too_big())?;
    let numel = tensor
      .numel()
      .and_then(|numel| i64::try_from(numel).ok())
      .ok_or_else(too_big)?;

    let mut stride = vec![1_i64; shape.len()];
    for index in (0..shape.len().saturating_sub(1)).rev() {
      stride[index] = stride[index + 1].checked_mul(shape[index + 1]).ok_or_else(too_big)?;
    }

    let key = self.storages.len();
    self.storages.push(tensor.bytes);

    self.global("torch._utils", "_rebuild_tensor_v2");
    self.out.push(b'(');
    self.out.push(b'(');
    self.str("storage")?;
    self.global("torch", storage_class(tensor.dtype));
    self.str(&key.to_string())?;
    self.str("cpu")?;
    self.int(numel);
    self.out.extend_from_slice(b"tQ");
    self.int(0);
    self.int_tuple(&shape);
    self.int_tuple(&stride);
    self.out.push(0x89);
    self.empty_ordered_dict();
    self.out.extend_from_slice(b"tR");

    Ok(())
  }

  /// A plain value.
  fn plain(&mut self, value: &Plain) -> Result<(), FormatsError> {
    match value {
      Plain::None => self.out.push(b'N'),
      Plain::Bool(flag) => self.out.push(if *flag { 0x88 } else { 0x89 }),
      Plain::Int(number) => self.int(*number),
      Plain::Float(number) => {
        self.out.push(b'G');
        self.out.extend_from_slice(&number.to_be_bytes());
      }
      Plain::Str(text) => self.str(text)?,
      Plain::List(items) => {
        self.out.push(b']');
        if !items.is_empty() {
          self.out.push(b'(');
          for item in items {
            self.plain(item)?;
          }

          self.out.push(b'e');
        }
      }
      Plain::Dict(entries) => {
        self.out.push(b'}');
        if !entries.is_empty() {
          self.out.push(b'(');
          for (key, value) in entries {
            self.str(key)?;
            self.plain(value)?;
          }

          self.out.push(b'u');
        }
      }
    }

    Ok(())
  }
}

/// The legacy typed-storage class torch pickles for a dtype.
const fn storage_class(dtype: Dtype) -> &'static str {
  match dtype {
    Dtype::F64 => "DoubleStorage",
    Dtype::F32 => "FloatStorage",
    Dtype::F16 => "HalfStorage",
    Dtype::Bf16 => "BFloat16Storage",
    Dtype::I64 => "LongStorage",
    Dtype::I32 => "IntStorage",
    Dtype::I16 => "ShortStorage",
    Dtype::I8 => "CharStorage",
    Dtype::U8 => "ByteStorage",
    Dtype::Bool => "BoolStorage",
  }
}
