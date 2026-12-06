//! A walker of pickle opcodes (protocols 0 to 5) that keeps every string they hold, for a pickle alone, a torch
//! archive's `data.pkl` and an object-dtype `.npy`.

/// How a pickle opcode's argument is laid out.
enum Argument {
  /// No argument.
  None,
  /// A fixed number of bytes, skipped.
  Fixed(usize),
  /// A length of this many little-endian bytes, then that many bytes; `true` when they are a string to scan.
  Sized(usize, bool),
  /// This many newline-terminated lines; `true` when they are strings to scan.
  Lines(usize, bool),
}

/// The argument of pickle opcode `op` (protocols 0 to 5), or `None` for an opcode the walker does not know.
fn argument(op: u8) -> Option<Argument> {
  Some(match op {
    // SHORT_BINUNICODE, SHORT_BINSTRING, SHORT_BINBYTES.
    0x8c | b'U' | b'C' => Argument::Sized(1, true),
    // BINUNICODE, BINSTRING, BINBYTES.
    b'X' | b'T' | b'B' => Argument::Sized(4, true),
    // BINUNICODE8, BINBYTES8.
    0x8d | 0x8e => Argument::Sized(8, true),
    // LONG1, LONG4, BYTEARRAY8.
    0x8a => Argument::Sized(1, false),
    0x8b => Argument::Sized(4, false),
    0x96 => Argument::Sized(8, false),
    // STRING, UNICODE; GLOBAL's module and name.
    b'S' | b'V' => Argument::Lines(1, true),
    b'c' => Argument::Lines(2, true),
    // FLOAT, INT, LONG, PERSID, GET, PUT; INST.
    b'F' | b'I' | b'L' | b'P' | b'g' | b'p' => Argument::Lines(1, false),
    b'i' => Argument::Lines(2, false),
    // BININT1, BINGET, BINPUT, PROTO, EXT1; BININT2, EXT2; BININT, LONG_BINGET, LONG_BINPUT, EXT4; BINFLOAT, FRAME.
    b'K' | b'h' | b'q' | 0x80 | 0x82 => Argument::Fixed(1),
    b'M' | 0x83 => Argument::Fixed(2),
    b'J' | b'j' | b'r' | 0x84 => Argument::Fixed(4),
    b'G' | 0x95 => Argument::Fixed(8),
    // Every opcode with no argument.
    b'('
    | b'.'
    | b'0'
    | b'1'
    | b'2'
    | b'N'
    | b'Q'
    | b'R'
    | b'a'
    | b'b'
    | b'd'
    | b'}'
    | b'e'
    | b'l'
    | b']'
    | b'o'
    | b's'
    | b't'
    | b')'
    | b'u'
    | 0x81
    | 0x85..=0x89
    | 0x8f..=0x94
    | 0x97
    | 0x98 => Argument::None,
    _ => return None,
  })
}

/// The strings a pickle's string opcodes hold, and whether the walk reached `STOP`; it stops at an opcode it does not
/// know or an argument that runs past the end, keeping what it read.
pub(crate) fn pickle_strings(bytes: &[u8]) -> (Vec<Vec<u8>>, bool) {
  let mut strings = Vec::new();
  let mut at = 0;

  while let Some(&op) = bytes.get(at) {
    at += 1;

    if op == b'.' {
      return (strings, true);
    }

    let Some(argument) = argument(op) else {
      return (strings, false);
    };

    let read = match argument {
      Argument::None => Some(at),
      Argument::Fixed(len) => at.checked_add(len).filter(|&end| end <= bytes.len()),
      Argument::Sized(width, scan) => sized(bytes, at, width).map(|(start, end)| {
        if scan {
          strings.push(bytes[start..end].to_vec());
        }

        end
      }),
      Argument::Lines(count, scan) => lines(bytes, at, count).map(|(found, end)| {
        if scan {
          strings.extend(found);
        }

        end
      }),
    };

    let Some(next) = read else {
      return (strings, false);
    };

    at = next;
  }

  (strings, false)
}

/// The data range of a length-prefixed argument at `at` whose length takes `width` bytes, if it fits.
fn sized(bytes: &[u8], at: usize, width: usize) -> Option<(usize, usize)> {
  let prefix = bytes.get(at..at.checked_add(width)?)?;
  let mut wide = [0_u8; 8];
  wide[..width].copy_from_slice(prefix);

  let start = at + width;
  let end = start.checked_add(usize::try_from(u64::from_le_bytes(wide)).ok()?)?;

  (end <= bytes.len()).then_some((start, end))
}

/// `count` newline-terminated lines from `at`, and where the next opcode starts, if they all end.
fn lines(bytes: &[u8], at: usize, count: usize) -> Option<(Vec<Vec<u8>>, usize)> {
  let mut found = Vec::with_capacity(count);
  let mut start = at;

  for _ in 0..count {
    let len = bytes.get(start..)?.iter().position(|&byte| byte == b'\n')?;
    found.push(bytes[start..start + len].to_vec());
    start += len + 1;
  }

  Some((found, start))
}
