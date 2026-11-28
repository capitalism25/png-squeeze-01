// png-squeeze-01: a lossless PNG compressor for 1280x720 RGBA screenshots.
//
// Strategy (written from scratch for this entry):
//   1. Decode the stored input PNG to RGBA.
//   2. Try the lossless forms that can hold the image exactly: a palette
//      (colour type 3, ordered by count and by luminance, transparent
//      entries first so tRNS stays short) when the image has at most 256
//      colours; grey (type 0) / grey+alpha (type 4) when every pixel is
//      grey; RGB (type 2) / RGBA (type 6) otherwise; a single fully
//      transparent value can be keyed with tRNS instead of an alpha
//      channel when no opaque pixel uses that value.
//   3. For each form, try filter choices per row: fixed filters, the
//      minimum-signed-sum heuristic, the fewest-distinct-pairs heuristic,
//      and brute force (each of the five filters compressed by zlib after
//      the 32 KiB written before it, smallest kept). The winner is the
//      smallest at zlib level 6, then re-deflated at level 9 and also by
//      the custom optimal-parse DEFLATE below; the smaller of the two is
//      kept (the custom one only after it round-trips exactly).
//   4. Write the PNG with only IHDR, PLTE, tRNS, IDAT and IEND chunks.
//
// Deterministic: no clock, no randomness, no network, no files outside
// /bot, /input, /output and /tmp. Runs as `node /bot/main.ts` on Node 22.

import { inflateSync, deflateSync, constants } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------- PNG codec

const SIGNATURE = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);

const CRC_TABLE: Int32Array = (() => {
  const t = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    t[n] = c;
  }
  return t;
})();

function crc32(bytes: Uint8Array, start = 0, end = bytes.length): number {
  let c = -1;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; ) {
    const end = Math.min(bytes.length, i + 5552);
    for (; i < end; i++) {
      a += bytes[i];
      b += a;
    }
    a %= 65521;
    b %= 65521;
  }
  return ((b << 16) | a) >>> 0;
}

function pngOf(chunks: Array<[string, Uint8Array]>): Uint8Array {
  let size = SIGNATURE.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(SIGNATURE, 0);
  let at = SIGNATURE.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    for (let i = 0; i < 4; i++) out[at + 4 + i] = type.charCodeAt(i);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return out;
}

function ihdrOf(width: number, height: number, colourType: number): Uint8Array {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8;
  d[9] = colourType;
  return d;
}

const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paeth(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = p > a ? p - a : a - p;
  const pb = p > b ? p - b : b - p;
  const pc = p > c ? p - c : c - p;
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

interface Decoded {
  ok: boolean;
  why?: string;
  width: number;
  height: number;
  rgba: Uint8Array;
}

function decodePng(bytes: Uint8Array): Decoded {
  const bad = (why: string): Decoded => ({ ok: false, why, width: 0, height: 0, rgba: new Uint8Array(0) });
  if (bytes.length < 8 || SIGNATURE.some((b, i) => bytes[i] !== b)) return bad('not a PNG');
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 8;
  let header: { width: number; height: number; colourType: number } | null = null;
  let palette: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idat: Uint8Array[] = [];
  let ended = false;
  while (at < bytes.length) {
    if (ended) return bad('bytes after IEND');
    if (at + 12 > bytes.length) return bad('chunk cut short');
    const len = view.getUint32(at);
    if (len > 0x7fffffff || at + 12 + len > bytes.length) return bad('chunk length out of range');
    const type = String.fromCharCode(bytes[at + 4], bytes[at + 5], bytes[at + 6], bytes[at + 7]);
    if (crc32(bytes, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) return bad(`${type} CRC`);
    const data = bytes.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (!['IHDR', 'PLTE', 'tRNS', 'IDAT', 'IEND'].includes(type)) return bad(`chunk ${type} not read`);
    if (header === null && type !== 'IHDR') return bad('first chunk is not IHDR');
    if (type === 'IHDR') {
      if (len !== 13) return bad('IHDR not 13 bytes');
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), colourType: data[9] };
      if (data[8] !== 8 || data[10] !== 0 || data[11] !== 0 || data[12] !== 0) return bad('unsupported IHDR');
      if (!(header.colourType in CHANNELS)) return bad('unsupported colour type');
    } else if (type === 'PLTE') {
      if (header!.colourType !== 3 || len === 0 || len % 3 !== 0 || len > 768) return bad('bad PLTE');
      palette = data;
    } else if (type === 'tRNS') {
      if (idat.length > 0) return bad('tRNS after IDAT');
      trns = data;
    } else if (type === 'IDAT') {
      idat.push(data);
    } else {
      if (len !== 0) return bad('IEND not empty');
      ended = true;
    }
  }
  if (!ended || idat.length === 0 || header === null) return bad('missing IEND/IDAT/IHDR');
  const { width, height, colourType } = header;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  let raw: Uint8Array;
  try {
    raw = inflateSync(idat.length === 1 ? idat[0] : Buffer.concat(idat), { maxOutputLength: expected + 1 });
  } catch {
    return bad('IDAT does not inflate');
  }
  if (raw.length !== expected) return bad('IDAT inflates to wrong size');
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) return bad(`row ${y} filter ${ft}`);
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) samples.set(raw.subarray(src, src + stride), o);
    else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] = raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paeth(a, b, c);
      }
    }
  }
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) rgba.set(samples);
  else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    if (palette === null) return bad('palette missing');
    const entries = palette.length / 3;
    const lut = new Uint8Array(entries * 4);
    for (let e = 0; e < entries; e++) {
      lut[e * 4] = palette[e * 3];
      lut[e * 4 + 1] = palette[e * 3 + 1];
      lut[e * 4 + 2] = palette[e * 3 + 2];
      lut[e * 4 + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) return bad('palette index out of range');
      rgba[d] = lut[e * 4];
      rgba[d + 1] = lut[e * 4 + 1];
      rgba[d + 2] = lut[e * 4 + 2];
      rgba[d + 3] = lut[e * 4 + 3];
    }
  }
  return { ok: true, width, height, rgba };
}

// ---------------------------------------------------------------- analysis

interface Colour {
  rgba: [number, number, number, number];
  word: number;
  count: number;
}

function analyse(rgba: Uint8Array): { opaque: boolean; grey: boolean; colours: Colour[] | null } {
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true;
  let grey = true;
  const counts = new Map<number, number>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = u32[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  if (many) return { opaque, grey, colours: null };
  const colours: Colour[] = [...counts.keys()].map((c) => {
    const b = new Uint8Array(Uint32Array.of(c).buffer);
    return { rgba: [b[0], b[1], b[2], b[3]] as [number, number, number, number], word: c, count: counts.get(c)! };
  });
  return { opaque, grey, colours };
}

function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

function samplesOf(rgba: Uint8Array, ct: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

// ---------------------------------------------------------------- palette

function paletteOrder(colours: Colour[], order: string): Colour[] {
  const lum = (c: Colour) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];
  return [...colours].sort((x, y) => {
    const ta = x.rgba[3] === 255 ? 1 : 0;
    const tb = y.rgba[3] === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb;
    if (ta === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return lum(x) - lum(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
}

interface PaletteForm {
  plte: Uint8Array;
  trns: Uint8Array | null;
  indices: Uint8Array;
}

function paletteForm(rgba: Uint8Array, colours: Colour[], order: string): PaletteForm {
  const entries = paletteOrder(colours, order);
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const u32 = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(u32[i])!;
  return { plte, trns, indices };
}

// ---------------------------------------------------------------- filters

function filterRow(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  const n = cur.length;
  if (type === 0) out.set(cur);
  else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paeth(a, b, c);
    }
  }
}

function signedSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

function pairsOf(row: Uint8Array, seen: Uint32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

const BRUTE_CONTEXT = 32768;
const BRUTE_LEVEL = 4;

type FilterChoice = number | 'minsum' | 'pairs' | 'brute';

function filtered(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  choice: FilterChoice,
  raw: Uint8Array,
): Uint8Array {
  const stride = width * bpp;
  const trial: Uint8Array[] = Array.from({ length: 5 }, () => new Uint8Array(stride + 1));
  for (let t = 0; t < 5; t++) trial[t][0] = t;
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRow(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRow(t, cur, prev, bpp, trial[t].subarray(1));
      let cost: number;
      if (choice === 'minsum') cost = signedSum(trial[t].subarray(1));
      else if (choice === 'pairs') cost = pairsOf(trial[t].subarray(1), seen, ++stamp);
      else {
        cost = deflateSync(
          trial[t],
          before.length === 0
            ? { level: BRUTE_LEVEL, memLevel: 9 }
            : { level: BRUTE_LEVEL, memLevel: 9, dictionary: before },
        ).length;
      }
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw.set(trial[type], at);
  }
  return raw;
}

// ---------------------------------------------------------------- forms

interface Form {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  filters: FilterChoice[];
}

function formsOf(rgba: Uint8Array): Form[] {
  const { opaque, grey, colours } = analyse(rgba);
  const forms: Form[] = [];
  if (colours !== null) {
    for (const [order, filters] of [
      ['count', [0] as FilterChoice[]],
      ['luminance', [0, 'minsum', 'brute'] as FilterChoice[]],
    ] as const) {
      const p = paletteForm(rgba, colours, order);
      forms.push({ colourType: 3, bpp: 1, samples: p.indices, plte: p.plte, trns: p.trns, filters });
    }
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct: number;
  let trns: Uint8Array | null = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct]!;
  forms.push({
    colourType: ct,
    bpp,
    samples: samplesOf(rgba, ct),
    plte: null,
    trns,
    filters: [0, 1, 2, 4, 'minsum', 'pairs', 'brute'],
  });
  return forms;
}

function chunkBytes(form: Form): number {
  return (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);
}

function pngOfForm(width: number, height: number, form: Form, idat: Uint8Array): Uint8Array {
  const chunks: Array<[string, Uint8Array]> = [['IHDR', ihdrOf(width, height, form.colourType)]];
  if (form.plte !== null) chunks.push(['PLTE', form.plte]);
  if (form.trns !== null) chunks.push(['tRNS', form.trns]);
  chunks.push(['IDAT', idat]);
  chunks.push(['IEND', new Uint8Array(0)]);
  return pngOf(chunks);
}

// ---------------------------------------------------------------- custom DEFLATE
//
// A from-scratch optimal-parse DEFLATE (zopfli-style, lean): the longest
// match at every position is found once with hash chains, a shortest-path
// parse minimises the bit cost under the current Huffman lengths, the
// lengths are rebuilt from the parse and the parse is repeated. The result
// is wrapped as a zlib stream (0x78 0x9c + adler32). Used only when it beats
// the stock zlib level-9 stream for the same filtered data, and its output
// is verified by inflating it before it is ever written out.
// ---- DEFLATE tables ----
const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
function lenCodeOf(len) {
  // largest code whose base <= len
  let lo = 0, hi = 28;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (LEN_BASE[mid] <= len) lo = mid; else hi = mid - 1; }
  return 257 + lo;
}
function distCodeOf(dist) {
  let lo = 0, hi = 29;
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (DIST_BASE[mid] <= dist) lo = mid; else hi = mid - 1; }
  return lo;
}

// ---- Huffman lengths from frequencies (heap tree + length limit 15) ----
function huffmanLengths(freq, maxLen = 15) {
  const n = freq.length;
  const lens = new Uint8Array(n);
  // collect used symbols
  const used = [];
  for (let i = 0; i < n; i++) if (freq[i] > 0) used.push(i);
  if (used.length === 0) return lens;
  if (used.length === 1) { lens[used[0]] = 1; return lens; }
  // heap of [freq, symbol|nodeIndex]; nodes stored in arrays
  const nodeFreq = [];
  const nodeSym = []; // >=0 leaf symbol, -1 internal
  const left = [], right = [];
  const heap = [];
  const push = (idx) => {
    heap.push(idx);
    let i = heap.length - 1;
    while (i > 0) { const p = (i - 1) >> 1; if (nodeFreq[heap[p]] <= nodeFreq[heap[i]]) break; [heap[p], heap[i]] = [heap[i], heap[p]]; i = p; }
  };
  const pop = () => {
    const top = heap[0];
    const last = heap.pop();
    if (heap.length > 0) {
      heap[0] = last;
      let i = 0;
      for (;;) {
        const l = i * 2 + 1, r = l + 1;
        let m = i;
        if (l < heap.length && nodeFreq[heap[l]] < nodeFreq[heap[m]]) m = l;
        if (r < heap.length && nodeFreq[heap[r]] < nodeFreq[heap[m]]) m = r;
        if (m === i) break;
        [heap[m], heap[i]] = [heap[i], heap[m]]; i = m;
      }
    }
    return top;
  };
  for (const s of used) { nodeFreq.push(freq[s]); nodeSym.push(s); left.push(-1); right.push(-1); push(nodeFreq.length - 1); }
  while (heap.length > 1) {
    const a = pop(), b = pop();
    nodeFreq.push(nodeFreq[a] + nodeFreq[b]); nodeSym.push(-1); left.push(a); right.push(b);
    push(nodeFreq.length - 1);
  }
  const root = heap[0];
  // depths via stack
  const stack = [[root, 0]];
  const depth = new Int32Array(nodeFreq.length);
  while (stack.length) {
    const [idx, d] = stack.pop();
    depth[idx] = d;
    if (nodeSym[idx] >= 0) lens[nodeSym[idx]] = d;
    else { stack.push([left[idx], d + 1]); stack.push([right[idx], d + 1]); }
  }
  // Length limit: repair the clamped length multiset until its Kraft sum
  // is exactly 1 (a complete prefix code). Clamping overflow leaves to
  // maxLen overstates Kraft by sum(2^-maxLen - 2^-depth); each repair step
  // below lowers Kraft by exactly 2^-maxLen, so run it exactly `excess`
  // times, where excess is measured in units of 2^-maxLen.
  let overflow = 0;
  for (let i = 0; i < n; i++) if (lens[i] > maxLen) overflow++;
  if (overflow > 0) {
    const blCount = new Int32Array(maxLen + 1);
    for (let i = 0; i < n; i++) if (lens[i] > 0) blCount[Math.min(lens[i], maxLen)]++;
    let excess = 0;
    for (let l = 1; l <= maxLen; l++) excess += blCount[l] * (1 << (maxLen - l));
    excess -= 1 << maxLen;
    while (excess > 0) {
      let bits = maxLen - 1;
      while (blCount[bits] === 0) bits--;
      blCount[bits]--;
      blCount[bits + 1] += 2;
      blCount[maxLen]--;
      excess--;
    }
    // reassign lengths by frequency order
    const order = used.slice().sort((a, b) => freq[b] - freq[a] || a - b);
    let k = 0;
    for (let bits = 1; bits <= maxLen; bits++) {
      for (let j = 0; j < blCount[bits]; j++) lens[order[k++]] = bits;
    }
    for (; k < order.length; k++) lens[order[k]] = 0; // should not happen
  }
  return lens;
}

// canonical codes from lengths: returns {codes: Uint16Array, lens}
function canonicalCodes(lens) {
  const n = lens.length;
  const blCount = new Int32Array(16);
  for (let i = 0; i < n; i++) blCount[lens[i]]++;
  blCount[0] = 0;
  const nextCode = new Int32Array(16);
  let code = 0;
  for (let bits = 1; bits < 16; bits++) { code = (code + blCount[bits - 1]) << 1; nextCode[bits] = code; }
  const codes = new Uint16Array(n);
  for (let i = 0; i < n; i++) {
    const l = lens[i];
    if (l > 0) codes[i] = nextCode[l]++;
  }
  return codes;
}

// reverse bits of `code` (length bits) for DEFLATE emission
function reverseBits(code, len) {
  let r = 0;
  for (let i = 0; i < len; i++) { r = (r << 1) | (code & 1); code >>>= 1; }
  return r;
}

// ---- bit writer ----
class BitWriter {
  constructor(capacity) { this.out = new Uint8Array(capacity); this.pos = 0; this.bitbuf = 0; this.bitcnt = 0; }
  putBits(value, len) {
    this.bitbuf |= value << this.bitcnt;
    this.bitcnt += len;
    while (this.bitcnt >= 8) {
      if (this.pos >= this.out.length) this.grow();
      this.out[this.pos++] = this.bitbuf & 0xff;
      this.bitbuf >>>= 8;
      this.bitcnt -= 8;
    }
  }
  putCode(code, len) { // Huffman code: emit MSB first
    for (let i = len - 1; i >= 0; i--) this.putBits((code >>> i) & 1, 1);
  }
  align() {
    if (this.bitcnt > 0) {
      if (this.pos >= this.out.length) this.grow();
      this.out[this.pos++] = this.bitbuf & 0xff;
      this.bitbuf = 0; this.bitcnt = 0;
    }
  }
  grow() {
    const n = new Uint8Array(this.out.length * 2);
    n.set(this.out); this.out = n;
  }
  bytes() { return this.out.subarray(0, this.pos); }
}

// head[h] is the latest position < current parse position with hash h;
// prev[p] is the previous position with the same hash. A match source is
// always strictly behind the parse position, so dist >= 1 by construction.
const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;
const HASH_MASK = HASH_SIZE - 1;
const MAX_DIST = 32768;

function hashAt(data, p) {
  return ((data[p] << 10) ^ (data[p + 1] << 5) ^ data[p + 2]) & HASH_MASK;
}

// longest match at pos, walking the chain from `cand` (latest position < pos
// with the same hash). Returns [len, dist]; len 0 when no match of >= 3.
function longestMatch(data, pos, cand, prev, limit, maxLen) {
  const n = data.length;
  const maxLenHere = Math.min(maxLen, n - pos);
  if (maxLenHere < 3) return [0, 0];
  let bestLen = 2, bestDist = 0;
  let tried = 0;
  const d0 = data[pos], d1 = data[pos + 1];
  while (cand >= 0 && pos - cand <= MAX_DIST && tried < limit) {
    tried++;
    if (data[cand] === d0 && data[cand + 1] === d1 && data[cand + bestLen] === data[pos + bestLen]) {
      let len = 2;
      const maxCheck = Math.min(maxLenHere, n - cand);
      while (len < maxCheck && data[cand + len] === data[pos + len]) len++;
      if (len > bestLen) {
        bestLen = len; bestDist = pos - cand;
        if (len >= maxLenHere) break;
      }
    }
    cand = prev[cand];
  }
  return [bestLen >= 3 ? bestLen : 0, bestDist];
}

// fixed Huffman costs (for the seed pass)
const FIXED_LIT_LEN = new Uint8Array(288);
{ for (let i = 0; i < 144; i++) FIXED_LIT_LEN[i] = 8; for (let i = 144; i < 256; i++) FIXED_LIT_LEN[i] = 9; for (let i = 256; i < 280; i++) FIXED_LIT_LEN[i] = 7; for (let i = 280; i < 288; i++) FIXED_LIT_LEN[i] = 8; }
const FIXED_DIST_LEN = new Uint8Array(30).fill(5);
function costArrays(litLens, distLens) {
  // A code the previous pass never used has length 0: price it at 12 bits,
  // not 0, or the parser would chase phantom-free matches and literals.
  const litCost = new Float64Array(256);
  for (let i = 0; i < 256; i++) litCost[i] = litLens[i] || 12;
  const lenCost = new Float64Array(29);
  for (let c = 0; c < 29; c++) lenCost[c] = (litLens[257 + c] || 12) + LEN_EXTRA[c];
  const distCost = new Float64Array(30);
  for (let c = 0; c < 30; c++) distCost[c] = (distLens[c] || 12) + DIST_EXTRA[c];
  return { litCost, lenCost, distCost };
}
function countFreq(tok, from, to, freqLit, freqDist) {
  for (let i = from; i < to; i++) {
    const t = tok[i];
    if (t & 0x40000000) {
      const len = (t >>> 16) & 0x3ff;
      const dist = t & 0xffff;
      freqLit[lenCodeOf(len)]++;
      freqDist[distCodeOf(dist)]++;
    } else freqLit[t]++;
  }
}

// encode one block's tokens as a dynamic Huffman block
function encodeBlock(bw, tok, from, to, isLast, litLens, distLens) {
  const litCodes = canonicalCodes(litLens);
  const distCodes = canonicalCodes(distLens);
  // number of codes to declare
  let nLit = 257;
  for (let i = 286 - 1; i >= 257; i--) if (litLens[i] > 0) { nLit = i + 1; break; }
  let nDist = 1;
  for (let i = 29; i >= 0; i--) if (distLens[i] > 0) { nDist = i + 1; break; }
  // length sequence for lit+dist
  const seq = [];
  for (let i = 0; i < nLit; i++) seq.push(litLens[i]);
  for (let i = 0; i < nDist; i++) seq.push(distLens[i]);
  // RLE the sequence into (sym, extra) with cl symbols
  const clFreq = new Int32Array(19);
  const items = []; // {sym, extra, extraBits}
  let i = 0;
  while (i < seq.length) {
    const v = seq[i];
    if (v === 0) {
      let run = 0;
      while (i + run < seq.length && seq[i + run] === 0 && run < 138) run++;
      if (run >= 11) {
        const take = Math.min(run, 138);
        items.push({ sym: 18, extra: take - 11, extraBits: 7 }); clFreq[18]++;
        i += take;
      } else if (run >= 3) {
        const take = Math.min(run, 10);
        items.push({ sym: 17, extra: take - 3, extraBits: 3 }); clFreq[17]++;
        i += take;
      } else {
        for (let k = 0; k < run; k++) { items.push({ sym: 0, extra: 0, extraBits: 0 }); clFreq[0]++; }
        i += run;
      }
    } else {
      items.push({ sym: v, extra: 0, extraBits: 0 }); clFreq[v]++;
      i++;
      let run = 0;
      while (i + run < seq.length && seq[i + run] === v && run < 6) run++;
      while (run >= 3) {
        const take = Math.min(run, 6);
        items.push({ sym: 16, extra: take - 3, extraBits: 2 }); clFreq[16]++;
        i += take; run -= take;
      }
    }
  }
  const clLens = huffmanLengths(clFreq, 7);
  const clCodes = canonicalCodes(clLens);
  let nCl = 19;
  for (let k = 18; k >= 4; k--) if (clLens[CL_ORDER[k]] > 0) { nCl = k + 1; break; }
  bw.putBits(isLast ? 1 : 0, 1);
  bw.putBits(2, 2); // dynamic
  bw.putBits(nLit - 257, 5);
  bw.putBits(nDist - 1, 5);
  bw.putBits(nCl - 4, 4);
  for (let k = 0; k < nCl; k++) bw.putBits(clLens[CL_ORDER[k]], 3);
  for (const it of items) {
    bw.putCode(clCodes[it.sym], clLens[it.sym]);
    if (it.extraBits > 0) bw.putBits(it.extra, it.extraBits);
  }
  for (let j = from; j < to; j++) {
    const t = tok[j];
    if (t & 0x40000000) {
      const len = (t >>> 16) & 0x3ff;
      const dist = t & 0xffff;
      const lc = lenCodeOf(len);
      bw.putCode(litCodes[lc], litLens[lc]);
      if (LEN_EXTRA[lc - 257] > 0) bw.putBits(len - LEN_BASE[lc - 257], LEN_EXTRA[lc - 257]);
      const dc = distCodeOf(dist);
      bw.putCode(distCodes[dc], distLens[dc]);
      if (DIST_EXTRA[dc] > 0) bw.putBits(dist - DIST_BASE[dc], DIST_EXTRA[dc]);
    } else {
      bw.putCode(litCodes[t], litLens[t]);
    }
  }
  bw.putCode(litCodes[256], litLens[256]);
}

// Longest match at every position, computed once and reused by all DP passes.
function computeMatches(data, maxChain) {
  const n = data.length;
  const lenAt = new Int32Array(n);
  const distAt = new Int32Array(n);
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  let inserted = 0;
  for (let p = 0; p + 2 < n; p++) {
    while (inserted < p) {
      const q = inserted;
      const h = hashAt(data, q);
      prev[q] = head[h];
      head[h] = q;
      inserted++;
    }
    const [len, dist] = longestMatch(data, p, head[hashAt(data, p)], prev, maxChain, 258);
    lenAt[p] = len;
    distAt[p] = dist;
  }
  return { lenAt, distAt };
}

// Length options a DP step considers for a longest match of `len`: the full
// length, the largest length-code base below it, and 3.
function matchOptions(len) {
  const opts = [len];
  for (let c = 28; c >= 0; c--) {
    if (LEN_BASE[c] < len && LEN_BASE[c] >= 3) { if (LEN_BASE[c] !== len) opts.push(LEN_BASE[c]); break; }
  }
  if (len > 3) opts.push(3);
  return opts;
}

// DP over [start, limit): tokens start before `limit` but may extend past it.
// Returns { tokEnd, consumed } with tokens appended to `tok` from tokPos.
// When `allLengths` is set, every match length 3..len is considered (the
// zopfli way); otherwise only the full length, the largest length-code base
// below it, and 3.
function dpParse(data, start, limit, matches, litCost, lenCost, distCost, tok, tokPos, allLengths = false) {
  const { lenAt, distAt } = matches;
  const span = limit - start;
  const size = span + 259;
  const costs = new Float64Array(size).fill(Infinity);
  const from = new Int32Array(size).fill(-1);
  const tokAt = new Int32Array(size);
  costs[0] = 0;
  for (let o = 0; o < span; o++) {
    const c0 = costs[o];
    if (c0 === Infinity) continue;
    const pos = start + o;
    // literal
    const nc = c0 + litCost[data[pos]];
    if (nc < costs[o + 1]) { costs[o + 1] = nc; from[o + 1] = o; tokAt[o + 1] = data[pos]; }
    // matches: the longest at this position
    const candMatches = [];
    if (lenAt[pos] >= 3) candMatches.push([lenAt[pos], distAt[pos]]);
    for (const [len, dist] of candMatches) {
      const dc = distCost[distCodeOf(dist)];
      if (allLengths) {
        for (let L = len; L >= 3; L--) {
          const mc = c0 + lenCost[lenCodeOf(L) - 257] + dc;
          if (mc < costs[o + L]) { costs[o + L] = mc; from[o + L] = o; tokAt[o + L] = 0x40000000 | (L << 16) | dist; }
        }
      } else {
        for (const L of matchOptions(len)) {
          const mc = c0 + lenCost[lenCodeOf(L) - 257] + dc;
          if (mc < costs[o + L]) { costs[o + L] = mc; from[o + L] = o; tokAt[o + L] = 0x40000000 | (L << 16) | dist; }
        }
      }
    }
  }
  // cheapest landing at or past the limit
  let endOff = span;
  let best = costs[span];
  const maxOff = Math.min(size - 1, span + 258);
  for (let o = span + 1; o <= maxOff; o++) {
    if (costs[o] < best) { best = costs[o]; endOff = o; }
  }
  // backtrack
  const rev = [];
  let o = endOff;
  while (o > 0) {
    rev.push(tokAt[o]);
    o = from[o];
  }
  for (let k = rev.length - 1; k >= 0; k--) tok[tokPos++] = rev[k];
  return { tokEnd: tokPos, consumed: start + endOff };
}

// deflate with optimal parsing: seed DP on fixed costs, rebuild Huffman
// lengths per block, DP again, encode. Returns a zlib stream.
function deflateDP(data, { blockSize = 131072, maxChain = 256, iterations = 2, allLengths = false } = {}) {
  const n = data.length;
  const tok = new Int32Array(n + 1);
  const bounds = [];
  for (let s = blockSize; s < n; s += blockSize) bounds.push(s);
  const nBlocks = bounds.length + 1;
  const matches = computeMatches(data, maxChain);
  const blockOf = (pos) => {
    let b = 0;
    while (b < bounds.length && pos >= bounds[b]) b++;
    return b;
  };
  let ranges;
  let blockLens;
  const runDP = (models) => {
    const rs = [];
    let pos = 0;
    let resume = 0;
    for (let b = 0; b < nBlocks; b++) {
      const limit = b + 1 < nBlocks ? bounds[b] : n;
      const { litCost, lenCost, distCost } = models[b];
      const from = pos;
      const r = dpParse(data, resume, limit, matches, litCost, lenCost, distCost, tok, pos, allLengths);
      pos = r.tokEnd;
      rs.push([from, pos]);
      resume = r.consumed;
      if (resume >= n) {
        // remaining blocks are empty
        for (let b2 = b + 1; b2 < nBlocks; b2++) rs.push([pos, pos]);
        break;
      }
    }
    return rs;
  };
  const rebuild = (rs) => {
    const bl = [];
    for (let b = 0; b < nBlocks; b++) {
      const freqLit = new Int32Array(286);
      const freqDist = new Int32Array(30);
      countFreq(tok, rs[b][0], rs[b][1], freqLit, freqDist);
      freqLit[256] += 1;
      if (freqDist.every((v) => v === 0)) freqDist[0] = 1;
      let usedLit = 0;
      for (let i = 0; i < 286; i++) if (freqLit[i] > 0) usedLit++;
      if (usedLit < 2) freqLit[0] += 1;
      bl.push([huffmanLengths(freqLit), huffmanLengths(freqDist)]);
    }
    return bl;
  };
  const fixedModel = costArrays(FIXED_LIT_LEN, FIXED_DIST_LEN);
  ranges = runDP(Array.from({ length: nBlocks }, () => fixedModel));
  blockLens = rebuild(ranges);
  for (let it = 1; it < iterations; it++) {
    const models = blockLens.map(([ll, dl]) => costArrays(ll, dl));
    ranges = runDP(models);
    blockLens = rebuild(ranges);
  }
  const bw = new BitWriter(Math.max(1024, n));
  for (let b = 0; b < nBlocks; b++) {
    encodeBlock(bw, tok, ranges[b][0], ranges[b][1], b === nBlocks - 1, blockLens[b][0], blockLens[b][1]);
  }
  bw.align();
  const raw = bw.bytes();
  let a = 1, bb = 0;
  for (let i = 0; i < n;) {
    const end = Math.min(n, i + 5552);
    for (; i < end; i++) { a += data[i]; bb += a; }
    a %= 65521; bb %= 65521;
  }
  const out = new Uint8Array(raw.length + 6);
  out[0] = 0x78; out[1] = 0x9c;
  out.set(raw, 2);
  const ad = ((bb << 16) | a) >>> 0;
  out[out.length - 4] = (ad >>> 24) & 0xff;
  out[out.length - 3] = (ad >>> 16) & 0xff;
  out[out.length - 2] = (ad >>> 8) & 0xff;
  out[out.length - 1] = ad & 0xff;
  return out;
}
function verifyZlib(zlibBytes, original) {
  try {
    const back = inflateSync(zlibBytes);
    if (back.length !== original.length) return false;
    for (let i = 0; i < back.length; i++) if (back[i] !== original[i]) return false;
    return true;
  } catch { return false; }
}

// ---------------------------------------------------------------- compress

const SCREEN = { level: 6, memLevel: 8, strategy: constants.Z_DEFAULT_STRATEGY };

function compressImage(rgba: Uint8Array, width: number, height: number): Uint8Array {
  let best: { form: Form; data: Uint8Array; bytes: number } | null = null;
  let spare: Uint8Array | null = null;
  for (const form of formsOf(rgba)) {
    const size = height * (width * form.bpp + 1);
    const chunks = chunkBytes(form);
    for (const choice of form.filters) {
      const data = filtered(
        form.samples,
        width,
        height,
        form.bpp,
        choice,
        spare !== null && spare.length === size ? spare : new Uint8Array(size),
      );
      spare = null;
      const zlib = deflateSync(data, SCREEN);
      const bytes = zlib.length + chunks;
      if (best === null || bytes < best.bytes) {
        if (best !== null) spare = best.data;
        best = { form, data, bytes };
      } else spare = data;
    }
  }
  const win = best!;
  let idat = deflateSync(win.data, { level: 9, memLevel: 9 });
  try {
    const custom = deflateDP(win.data);
    if (custom.length < idat.length && verifyZlib(custom, win.data)) idat = custom;
  } catch {
    // fall back to the stock zlib stream
  }
  return pngOfForm(width, height, win.form, idat);
}

// ---------------------------------------------------------------- main

for (const id of readdirSync(INPUT_DIR).sort()) {
  const image = decodePng(new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png'))));
  if (!image.ok) throw new Error(`${id}/image.png: ${image.why}`);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), compressImage(image.rgba, image.width, image.height));
}
