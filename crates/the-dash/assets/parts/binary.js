// The binary payload of a large numeric read: a `u32` little-endian length, that many bytes of JSON
// (`{ header, columns: [{ name, dtype, len }] }`), zero padding to four bytes, then each column's little-endian bytes,
// each padded to four bytes. Every column is a typed array over the reply's own buffer: no parse, no copy.

import { ApiError } from '../api.js';
import { inlined } from '../snapshot.js';

/** The boundary the header and every column end on. */
const ALIGN = 4;

/** The typed array of each element type the header names. */
const TYPES = { f32: Float32Array, i16: Int16Array, u16: Uint16Array, u8: Uint8Array, u32: Uint32Array };

/** Whether this machine stores numbers little-endian, as the payload does; when not, columns are copied and swapped. */
const LITTLE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;

/** `n` up to the next multiple of {@link ALIGN}. */
function aligned(n) {
  return Math.ceil(n / ALIGN) * ALIGN;
}

/** The column of `Type` over `length` elements at `offset` of `buffer`, read little-endian on any machine. */
function column(Type, buffer, offset, length) {
  if (LITTLE) {
    return new Type(buffer, offset, length);
  }

  const view = new DataView(buffer, offset, length * Type.BYTES_PER_ELEMENT);
  const out = new Type(length);
  const getter = {
    Float32Array: (i) => view.getFloat32(i * 4, true),
    Int16Array: (i) => view.getInt16(i * 2, true),
    Uint16Array: (i) => view.getUint16(i * 2, true),
    Uint8Array: (i) => view.getUint8(i),
    Uint32Array: (i) => view.getUint32(i * 4, true),
  }[Type.name];

  for (let i = 0; i < length; i += 1) {
    out[i] = getter(i);
  }

  return out;
}

/**
 * The payload in `buffer` (an `ArrayBuffer`): `{ header, columns: { name: TypedArray } }`, each column a view over
 * `buffer`. Throws when the buffer ends early or names an element type this reader does not know.
 */
export function readFrame(buffer) {
  if (buffer.byteLength < 4) {
    throw new Error(`a binary reply of ${buffer.byteLength} bytes has no header`);
  }

  const length = new DataView(buffer).getUint32(0, true);

  if (4 + length > buffer.byteLength) {
    throw new Error(`a binary reply's header of ${length} bytes passes its end`);
  }

  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  const columns = {};
  let at = aligned(4 + length);

  for (const { name, dtype, len } of head.columns ?? []) {
    const Type = TYPES[dtype];

    if (!Type) {
      throw new Error(`a binary reply names the unknown element type ${dtype}`);
    }

    const bytes = len * Type.BYTES_PER_ELEMENT;

    if (at + bytes > buffer.byteLength) {
      throw new Error(`a binary reply's column ${name} passes its end`);
    }

    columns[name] = column(Type, buffer, at, len);
    at = aligned(at + bytes);
  }

  return { header: head.header, columns };
}

/**
 * `GET /api/<path>` as a binary payload, read by {@link readFrame}. A refusal throws an {@link ApiError} with the
 * server's words; a snapshot holds no binary reply, so there it throws a 404 that says so.
 */
export async function getFrame(path, { signal } = {}) {
  if (inlined()) {
    throw new ApiError(404, 'not in this snapshot: it holds no binary reply', path);
  }

  const url = `/api/${path.replace(/^\/+/, '')}`;
  const response = await fetch(url, { credentials: 'same-origin', headers: { Accept: 'application/octet-stream, application/json' }, signal });

  if (!response.ok) {
    const body = await response.json().catch(() => null);

    throw new ApiError(response.status, body?.error ?? response.statusText, url);
  }

  return readFrame(await response.arrayBuffer());
}
