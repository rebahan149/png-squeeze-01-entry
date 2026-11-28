// png-squeeze: re-encode each screenshot PNG losslessly, as small as possible.
//
// Pipeline (all deterministic, Node stdlib only):
//   1. Decode the stored input PNG (colour type 6, unfiltered rows) to RGBA.
//   2. Screen the exact representations of the image and keep the smallest:
//      a palette (type 3 + tRNS) when it holds at most 256 distinct RGBA
//      tuples, its entries ordered by count or by luminance; grey (type 0)
//      or grey+alpha (type 4) when every pixel is grey; RGB (type 2) when
//      alpha is everywhere opaque; RGBA (type 6) otherwise; and, when every
//      transparent pixel shares one colour no opaque pixel uses, that
//      colour keyed by tRNS over a grey or RGB form instead of an alpha
//      channel. Fully transparent pixels keep their colour throughout:
//      representations key on the whole RGBA tuple, never on RGB alone.
//   3. Each form is filtered several ways (each row unfiltered, one fixed
//      filter for all rows, and per-row choices by least sum of |signed
//      bytes|, least estimated entropy, and fewest distinct byte pairs),
//      screened by zlib at level 6 with its PLTE/tRNS chunk bytes counted,
//      and the winning stream is then deflated for real: the better of
//      zlib level 9 and a built-in optimal-parse deflate (LZ77 with a
//      shortest-path parse under a Huffman cost model fitted to the
//      stream itself, in the manner of zopfli).
//   4. Write IHDR, PLTE/tRNS when used, one IDAT, IEND, CRCs correct.

import { deflateSync, inflateSync } from 'node:zlib';
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ------------------------------------------------------------------ CRC32

const CRC_TABLE = new Int32Array(256);
for (let n = 0; n < 256; n++) {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  CRC_TABLE[n] = c;
}
function crc32(bytes: Uint8Array, start: number, end: number): number {
  let c = 0xffffffff;
  for (let i = start; i < end; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

// ------------------------------------------------------------------ decode

/** Decode a stored type-6 PNG (any row filters) to { width, height, rgba }. */
function decodePng(buf: Uint8Array): { width: number; height: number; rgba: Uint8Array } {
  let width = 0;
  let height = 0;
  const idat: Uint8Array[] = [];
  let idatLen = 0;
  for (let pos = 8; pos < buf.length; ) {
    const len = ((buf[pos] << 24) | (buf[pos + 1] << 16) | (buf[pos + 2] << 8) | buf[pos + 3]) >>> 0;
    const type = String.fromCharCode(buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]);
    if (type === 'IHDR') {
      width = ((buf[pos + 8] << 24) | (buf[pos + 9] << 16) | (buf[pos + 10] << 8) | buf[pos + 11]) >>> 0;
      height = ((buf[pos + 12] << 24) | (buf[pos + 13] << 16) | (buf[pos + 14] << 8) | buf[pos + 15]) >>> 0;
    } else if (type === 'IDAT') {
      idat.push(buf.subarray(pos + 8, pos + 8 + len));
      idatLen += len;
    }
    pos += 12 + len;
  }
  const joined = new Uint8Array(idatLen);
  let off = 0;
  for (const part of idat) {
    joined.set(part, off);
    off += part.length;
  }
  const raw = inflateSync(joined);
  const rgba = new Uint8Array(width * height * 4);
  const stride = width * 4;
  let rp = 0;
  for (let yy = 0; yy < height; yy++) {
    const filter = raw[rp++];
    const rowOff = yy * stride;
    const upOff = rowOff - stride;
    if (filter === 0) {
      rgba.set(raw.subarray(rp, rp + stride), rowOff);
    } else {
      for (let x = 0; x < stride; x++) {
        const v = raw[rp + x];
        const left = x >= 4 ? rgba[rowOff + x - 4] : 0;
        const up = yy > 0 ? rgba[upOff + x] : 0;
        const upLeft = yy > 0 && x >= 4 ? rgba[upOff + x - 4] : 0;
        let pred = 0;
        if (filter === 1) pred = left;
        else if (filter === 2) pred = up;
        else if (filter === 3) pred = (left + up) >> 1;
        else if (filter === 4) {
          const pp = left + up - upLeft;
          const pa = Math.abs(pp - left);
          const pb = Math.abs(pp - up);
          const pc = Math.abs(pp - upLeft);
          pred = pa <= pb && pa <= pc ? left : pb <= pc ? up : upLeft;
        }
        rgba[rowOff + x] = (v + pred) & 0xff;
      }
    }
    rp += stride;
  }
  return { width, height, rgba };
}

// ------------------------------------------------------------------ forms

interface Plan {
  colorType: number;
  bpp: number; // bytes per pixel in the encoded stream
  rowBytes: number;
  pixels: Uint8Array; // height * rowBytes, unfiltered encoded rows
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  chunkBytes: number; // PLTE + tRNS chunk sizes, counted by the screen
}

interface Analysis {
  counts: Map<number, number> | null; // null when more than 256 colours
  allGrey: boolean;
  allOpaque: boolean;
  key: number; // the single transparent RGBA value, or -1
  keyUsable: boolean; // no opaque pixel shares the key's colour
}

function analyse(npix: number, rgba: Uint8Array): Analysis {
  const counts = new Map<number, number>();
  let many = false;
  let allGrey = true;
  let allOpaque = true;
  let key = -1;
  let keyBad = false;
  for (let i = 0; i < npix; i++) {
    const r = rgba[4 * i];
    const g = rgba[4 * i + 1];
    const b = rgba[4 * i + 2];
    const a = rgba[4 * i + 3];
    if (r !== g || g !== b) allGrey = false;
    if (a !== 255) {
      allOpaque = false;
      if (a !== 0) keyBad = true;
      else {
        const word = ((r << 24) | (g << 16) | (b << 8)) >>> 0;
        if (key === -1) key = word;
        else if (key !== word) keyBad = true;
      }
    }
    if (!many) {
      const word = ((r << 24) | (g << 16) | (b << 8) | a) >>> 0;
      const c = counts.get(word);
      if (c === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(word, 1);
      } else counts.set(word, c + 1);
    }
  }
  let keyUsable = key !== -1 && !keyBad;
  if (keyUsable) {
    for (let i = 0; i < npix; i++) {
      if (rgba[4 * i + 3] !== 255) continue;
      const word = ((rgba[4 * i] << 24) | (rgba[4 * i + 1] << 16) | (rgba[4 * i + 2] << 8)) >>> 0;
      if (word === key) {
        keyUsable = false;
        break;
      }
    }
  }
  return { counts: many ? null : counts, allGrey, allOpaque, key, keyUsable };
}

function palettePlan(npix: number, rgba: Uint8Array, counts: Map<number, number>, order: 'count' | 'luminance', width: number): Plan {
  const lum = (word: number) => 299 * ((word >>> 24) & 0xff) + 587 * ((word >>> 16) & 0xff) + 114 * ((word >>> 8) & 0xff);
  const entries = [...counts.entries()].sort((p, q) => {
    const ta = (p[0] & 0xff) === 255 ? 1 : 0;
    const tb = (q[0] & 0xff) === 255 ? 1 : 0;
    if (ta !== tb) return ta - tb; // transparent entries first: short tRNS
    if (ta === 0 && (p[0] & 0xff) !== (q[0] & 0xff)) return (p[0] & 0xff) - (q[0] & 0xff);
    if (order === 'luminance') return lum(p[0]) - lum(q[0]) || p[0] - q[0];
    return q[1] - p[1] || p[0] - q[0];
  });
  const indexOf = new Map<number, number>();
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach(([word], idx) => {
    indexOf.set(word, idx);
    plte[3 * idx] = (word >>> 24) & 0xff;
    plte[3 * idx + 1] = (word >>> 16) & 0xff;
    plte[3 * idx + 2] = (word >>> 8) & 0xff;
    if ((word & 0xff) !== 255) transparent = idx + 1;
  });
  const pixels = new Uint8Array(npix);
  for (let i = 0; i < npix; i++) {
    const word = ((rgba[4 * i] << 24) | (rgba[4 * i + 1] << 16) | (rgba[4 * i + 2] << 8) | rgba[4 * i + 3]) >>> 0;
    pixels[i] = indexOf.get(word) as number;
  }
  let trns: Uint8Array | null = null;
  if (transparent > 0) {
    trns = new Uint8Array(transparent);
    for (let i = 0; i < transparent; i++) trns[i] = entries[i][0] & 0xff;
  }
  return {
    colorType: 3,
    bpp: 1,
    rowBytes: width,
    pixels,
    plte,
    trns,
    chunkBytes: 12 + plte.length + (trns ? 12 + trns.length : 0),
  };
}

function channelPlan(npix: number, rgba: Uint8Array, an: Analysis, width: number): Plan {
  const { allGrey, allOpaque, key, keyUsable } = an;
  if (allGrey) {
    if (allOpaque || keyUsable) {
      const pixels = new Uint8Array(npix);
      for (let i = 0; i < npix; i++) pixels[i] = rgba[4 * i];
      const trns = keyUsable ? Uint8Array.of(0, keyByte(key)) : null;
      return { colorType: 0, bpp: 1, rowBytes: width, pixels, plte: null, trns, chunkBytes: trns ? 12 + trns.length : 0 };
    }
    const pixels = new Uint8Array(npix * 2);
    for (let i = 0; i < npix; i++) {
      pixels[2 * i] = rgba[4 * i];
      pixels[2 * i + 1] = rgba[4 * i + 3];
    }
    return { colorType: 4, bpp: 2, rowBytes: width * 2, pixels, plte: null, trns: null, chunkBytes: 0 };
  }
  if (allOpaque || keyUsable) {
    const pixels = new Uint8Array(npix * 3);
    for (let i = 0; i < npix; i++) {
      pixels[3 * i] = rgba[4 * i];
      pixels[3 * i + 1] = rgba[4 * i + 1];
      pixels[3 * i + 2] = rgba[4 * i + 2];
    }
    let trns: Uint8Array | null = null;
    if (keyUsable) {
      trns = new Uint8Array(6);
      trns[1] = (key >>> 16) & 0xff;
      trns[3] = (key >>> 8) & 0xff;
      trns[5] = key & 0xff;
    }
    return { colorType: 2, bpp: 3, rowBytes: width * 3, pixels, plte: null, trns, chunkBytes: trns ? 12 + trns.length : 0 };
  }
  return { colorType: 6, bpp: 4, rowBytes: width * 4, pixels: rgba, plte: null, trns: null, chunkBytes: 0 };
}

function keyByte(key: number): number {
  return (key >>> 16) & 0xff; // grey: r = g = b, any channel holds the value
}

/** All plans worth screening for an image. */
function plansOf(width: number, height: number, rgba: Uint8Array): Plan[] {
  const npix = width * height;
  const an = analyse(npix, rgba);
  const plans: Plan[] = [];
  if (an.counts !== null) {
    plans.push(palettePlan(npix, rgba, an.counts, 'count', width));
    plans.push(palettePlan(npix, rgba, an.counts, 'luminance', width));
    if (!an.allGrey) return plans;
  }
  plans.push(channelPlan(npix, rgba, an, width));
  return plans;
}

// ------------------------------------------------------------- filtering

const signedAbs = new Int16Array(256);
for (let i = 0; i < 256; i++) signedAbs[i] = i < 128 ? i : 256 - i;

type Choice = number | 'minsum' | 'entropy' | 'pairs';

/**
 * Every screened stream of a plan, in the screening order encodeImage
 * weighs them. One pass over the rows computes all five filters per row
 * (their bytes feed the fixed streams and the three adaptive scores), so
 * the streams are byte for byte the ones filterStream built one at a
 * time: same per-row scores, same strict-first-minimum choice.
 */
function filterStreams(plan: Plan, height: number): { choice: Choice; stream: Uint8Array }[] {
  const { pixels, rowBytes, bpp } = plan;
  const palette = plan.colorType === 3;
  const outLen = (rowBytes + 1) * height;
  const sFixed0 = new Uint8Array(outLen);
  const sFixed2 = palette ? null : new Uint8Array(outLen);
  const sFixed4 = palette ? null : new Uint8Array(outLen);
  const sMinsum = new Uint8Array(outLen);
  const sEntropy = palette ? null : new Uint8Array(outLen);
  const sPairs = palette ? null : new Uint8Array(outLen);
  const cand: Uint8Array[] = [
    new Uint8Array(rowBytes),
    new Uint8Array(rowBytes),
    new Uint8Array(rowBytes),
    new Uint8Array(rowBytes),
    new Uint8Array(rowBytes),
  ];
  const sumAbs = new Float64Array(5);
  const hist = new Int32Array(256 * 5);
  const pairSeen: Uint32Array[] = [];
  for (let f = 0; f < 5; f++) pairSeen.push(new Uint32Array(65536));
  const pairStamp = new Int32Array(5);
  const pairScore = new Float64Array(5);
  const entScore = new Float64Array(5);
  for (let yy = 0; yy < height; yy++) {
    const rowOff = yy * rowBytes;
    const upOff = rowOff - rowBytes;
    const outOff = yy * (rowBytes + 1);
    sumAbs.fill(0);
    pairScore.fill(0);
    if (sEntropy) hist.fill(0);
    for (let f = 0; f < 5; f++) pairStamp[f]++;
    const c0 = cand[0];
    const c1 = cand[1];
    const c2 = cand[2];
    const c3 = cand[3];
    const c4 = cand[4];
    for (let x = 0; x < rowBytes; x++) {
      const v = pixels[rowOff + x];
      const left = x >= bpp ? pixels[rowOff + x - bpp] : 0;
      const up = yy > 0 ? pixels[upOff + x] : 0;
      const upLeft = yy > 0 && x >= bpp ? pixels[upOff + x - bpp] : 0;
      const d0 = v;
      const d1 = (v - left) & 0xff;
      const d2 = (v - up) & 0xff;
      const d3 = (v - ((left + up) >> 1)) & 0xff;
      const pp = left + up - upLeft;
      const pa = Math.abs(pp - left);
      const pb = Math.abs(pp - up);
      const pc = Math.abs(pp - upLeft);
      const d4 = (v - (pa <= pb && pa <= pc ? left : pb <= pc ? up : upLeft)) & 0xff;
      c0[x] = d0;
      c1[x] = d1;
      c2[x] = d2;
      c3[x] = d3;
      c4[x] = d4;
      sumAbs[0] += signedAbs[d0];
      sumAbs[1] += signedAbs[d1];
      sumAbs[2] += signedAbs[d2];
      sumAbs[3] += signedAbs[d3];
      sumAbs[4] += signedAbs[d4];
      if (sEntropy) {
        hist[d0]++;
        hist[256 + d1]++;
        hist[512 + d2]++;
        hist[768 + d3]++;
        hist[1024 + d4]++;
      }
      if (sPairs && x > 0) {
        let pair = (c0[x - 1] << 8) | d0;
        if (pairSeen[0][pair] !== pairStamp[0]) {
          pairSeen[0][pair] = pairStamp[0];
          pairScore[0]++;
        }
        pair = (c1[x - 1] << 8) | d1;
        if (pairSeen[1][pair] !== pairStamp[1]) {
          pairSeen[1][pair] = pairStamp[1];
          pairScore[1]++;
        }
        pair = (c2[x - 1] << 8) | d2;
        if (pairSeen[2][pair] !== pairStamp[2]) {
          pairSeen[2][pair] = pairStamp[2];
          pairScore[2]++;
        }
        pair = (c3[x - 1] << 8) | d3;
        if (pairSeen[3][pair] !== pairStamp[3]) {
          pairSeen[3][pair] = pairStamp[3];
          pairScore[3]++;
        }
        pair = (c4[x - 1] << 8) | d4;
        if (pairSeen[4][pair] !== pairStamp[4]) {
          pairSeen[4][pair] = pairStamp[4];
          pairScore[4]++;
        }
      }
    }
    // Winners per score, filters in order, first strict minimum.
    let bestMin = 0;
    for (let f = 1; f < 5; f++) if (sumAbs[f] < sumAbs[bestMin]) bestMin = f;
    sFixed0[outOff] = 0;
    sFixed0.set(c0, outOff + 1);
    sMinsum[outOff] = bestMin;
    sMinsum.set(cand[bestMin], outOff + 1);
    if (!palette) {
      (sFixed2 as Uint8Array)[outOff] = 2;
      (sFixed2 as Uint8Array).set(c2, outOff + 1);
      (sFixed4 as Uint8Array)[outOff] = 4;
      (sFixed4 as Uint8Array).set(c4, outOff + 1);
      for (let f = 0; f < 5; f++) {
        let score = 0;
        const base = f * 256;
        for (let s = 0; s < 256; s++) {
          const c = hist[base + s];
          if (c > 0) score -= c * Math.log2(c);
        }
        entScore[f] = score;
      }
      let bestEnt = 0;
      for (let f = 1; f < 5; f++) if (entScore[f] < entScore[bestEnt]) bestEnt = f;
      (sEntropy as Uint8Array)[outOff] = bestEnt;
      (sEntropy as Uint8Array).set(cand[bestEnt], outOff + 1);
      let bestPair = 0;
      for (let f = 1; f < 5; f++) if (pairScore[f] < pairScore[bestPair]) bestPair = f;
      (sPairs as Uint8Array)[outOff] = bestPair;
      (sPairs as Uint8Array).set(cand[bestPair], outOff + 1);
    }
  }
  const out: { choice: Choice; stream: Uint8Array }[] = [
    { choice: 0, stream: sFixed0 },
  ];
  if (!palette) {
    out.push({ choice: 2, stream: sFixed2 as Uint8Array });
    out.push({ choice: 4, stream: sFixed4 as Uint8Array });
  }
  out.push({ choice: 'minsum', stream: sMinsum });
  if (!palette) {
    out.push({ choice: 'entropy', stream: sEntropy as Uint8Array });
    out.push({ choice: 'pairs', stream: sPairs as Uint8Array });
  }
  return out;
}

// ------------------------------------------------------------------ write

function chunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(data.length + 12);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, data.length);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(data, 8);
  dv.setUint32(8 + data.length, crc32(out, 4, 8 + data.length));
  return out;
}

function pngOf(plan: Plan, width: number, height: number, idat: Uint8Array): Uint8Array {
  const ihdr = new Uint8Array(13);
  const dv = new DataView(ihdr.buffer);
  dv.setUint32(0, width);
  dv.setUint32(4, height);
  ihdr[8] = 8; // bit depth
  ihdr[9] = plan.colorType;
  const parts: Uint8Array[] = [
    new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]),
    chunk('IHDR', ihdr),
  ];
  if (plan.plte) parts.push(chunk('PLTE', plan.plte));
  if (plan.trns) parts.push(chunk('tRNS', plan.trns));
  parts.push(chunk('IDAT', idat));
  parts.push(chunk('IEND', new Uint8Array(0)));
  let total = 0;
  for (const p of parts) total += p.length;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.length;
  }
  return out;
}

// ------------------------------------------------- optimal-parse deflate
//
// A zopfli-style deflater: LZ77 matches from hash chains, then a shortest-
// path parse (forward dynamic program) under Huffman code costs fitted to
// the stream — one greedy parse to fit the first model, then two optimal
// parses, refitting between them. Emits one dynamic-Huffman block and
// returns a complete zlib stream. All costs are exact bit counts.

const LEN_BASE = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
const LEN_EXTRA = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
const DIST_BASE = [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
const DIST_EXTRA = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
const LEN_SYM = new Int16Array(259); // length -> symbol index into LEN_BASE
const DIST_SYM = new Int16Array(32769); // distance -> symbol index
for (let s = 0; s < 29; s++) {
  const hi = s === 28 ? 258 : LEN_BASE[s + 1] - 1;
  for (let l = LEN_BASE[s]; l <= hi; l++) LEN_SYM[l] = s;
}
for (let s = 0; s < 30; s++) {
  const hi = s === 29 ? 32768 : DIST_BASE[s + 1] - 1;
  for (let d = DIST_BASE[s]; d <= hi; d++) DIST_SYM[d] = s;
}
// For a match of maxLen under one distance, the lengths worth pricing: the
// top of each length-symbol range at or below maxLen (inside a range the
// symbol cost is flat and progress is free, so the top always wins there).
const LEN_CANDS: number[][] = [];
for (let ml = 0; ml <= 258; ml++) {
  const list: number[] = [];
  for (let s = 0; s < 29; s++) {
    const lo = LEN_BASE[s];
    if (lo > ml) break;
    const hi = s === 28 ? 258 : LEN_BASE[s + 1] - 1;
    list.push(Math.min(hi, ml));
  }
  LEN_CANDS.push(list);
}
// Whether a length is the top of its length-symbol range (or 258).
const LEN_TOP = new Uint8Array(259);
for (let l = 3; l <= 258; l++) LEN_TOP[l] = l === 258 || LEN_SYM[l + 1] !== LEN_SYM[l] ? 1 : 0;

/** Length-limited Huffman code lengths by package-merge (freq 0 -> 0). */
function codeLengths(freq: ArrayLike<number>, maxLen: number): Int32Array {
  const n = freq.length;
  const lengths = new Int32Array(n);
  const syms: number[] = [];
  for (let s = 0; s < n; s++) if (freq[s] > 0) syms.push(s);
  if (syms.length === 0) return lengths;
  if (syms.length === 1) {
    lengths[syms[0]] = 1;
    return lengths;
  }
  interface Item {
    w: number;
    s: number[];
  }
  const leaves: Item[] = syms.map((s) => ({ w: freq[s], s: [s] })).sort((a, b) => a.w - b.w || a.s[0] - b.s[0]);
  let items: Item[] = leaves;
  for (let level = 1; level < maxLen; level++) {
    const packaged: Item[] = [];
    for (let i = 0; i + 1 < items.length; i += 2) {
      packaged.push({ w: items[i].w + items[i + 1].w, s: items[i].s.concat(items[i + 1].s) });
    }
    const merged: Item[] = [];
    let a = 0;
    let b = 0;
    while (a < packaged.length || b < leaves.length) {
      if (b >= leaves.length || (a < packaged.length && (packaged[a].w < leaves[b].w || (packaged[a].w === leaves[b].w && packaged[a].s[0] < leaves[b].s[0])))) {
        merged.push(packaged[a++]);
      } else merged.push(leaves[b++]);
    }
    items = merged;
  }
  const take = 2 * syms.length - 2;
  for (let i = 0; i < take && i < items.length; i++) {
    for (const s of items[i].s) lengths[s]++;
  }
  return lengths;
}

/** Canonical codes for a length array: returns [code, len] pairs per symbol. */
function canonicalCodes(lengths: Int32Array): Int32Array {
  const codes = new Int32Array(lengths.length);
  const blCount = new Int32Array(16);
  for (let i = 0; i < lengths.length; i++) if (lengths[i] > 0) blCount[lengths[i]]++;
  let code = 0;
  const nextCode = new Int32Array(16);
  for (let bits = 1; bits < 16; bits++) {
    code = (code + blCount[bits - 1]) << 1;
    nextCode[bits] = code;
  }
  for (let i = 0; i < lengths.length; i++) {
    if (lengths[i] > 0) codes[i] = nextCode[lengths[i]]++;
  }
  return codes;
}

function reverseBits(code: number, len: number): number {
  let r = 0;
  for (let i = 0; i < len; i++) r = (r << 1) | ((code >>> i) & 1);
  return r;
}

const HASH_BITS = 15;
const HASH_SIZE = 1 << HASH_BITS;

interface Parse {
  choiceLen: Int32Array; // 0 = literal at i, else match length
  choiceDist: Int32Array;
}

/**
 * The candidate search of one parse, recorded for the next: per position,
 * the raw (distance, length) candidates the hash-chain walk found, packed
 * as (dist << 9) | len. The search reads only the data, never the costs,
 * so a second parse over the same data finds the same lists and can
 * replay this recording instead of walking the chains again.
 */
interface CandCache {
  counts: Uint8Array;
  packed: Int32Array;
  used: number;
}

/**
 * Length of data[j..] against data[i..], at most maxLen; compares stop at
 * cap unless reached. Four bytes at a time through a DataView (equality
 * does not care about endianness); the tail is finished byte by byte, so
 * the result is the same length the byte loop returns.
 */
function matchLen(data: Uint8Array, dv: DataView, j: number, i: number, maxLen: number, cap: number): number {
  let len = 0;
  const first = Math.min(maxLen, cap);
  while (len + 4 <= first && dv.getUint32(j + len) === dv.getUint32(i + len)) len += 4;
  while (len < first && data[j + len] === data[i + len]) len++;
  if (len < first) return len;
  while (len + 4 <= maxLen && dv.getUint32(j + len) === dv.getUint32(i + len)) len += 4;
  while (len < maxLen && data[j + len] === data[i + len]) len++;
  return len;
}

/** One shortest-path parse of data under the given per-symbol bit costs. */
function optimalParse(data: Uint8Array, litCost: Float64Array, lenCost: Float64Array, distCost: Float64Array, chainLimit: number, maxCand: number, cache: CandCache | null, record: boolean): Parse {
  const n = data.length;
  const dv = new DataView(data.buffer, data.byteOffset, data.length);
  const cost = new Float64Array(n + 1).fill(Infinity);
  const choiceLen = new Int32Array(n + 1);
  const choiceDist = new Int32Array(n + 1);
  const walking = record || cache === null;
  const head = walking ? new Int32Array(HASH_SIZE).fill(-1) : null;
  const prev = walking ? new Int32Array(n).fill(-1) : null;
  const candDist = new Int32Array(maxCand + 1);
  const candLen = new Int32Array(maxCand + 1);
  const candDc = new Float64Array(maxCand + 1);
  cost[0] = 0;
  let contDist = 0; // the previous position's longest match, continued
  let contLen = 0;
  let readPtr = 0; // replay position in the recorded candidates
  for (let i = 0; i < n; i++) {
    const ci = cost[i];
    if (ci === Infinity) continue;
    // Literal step.
    const lc = ci + litCost[data[i]];
    if (lc < cost[i + 1]) {
      cost[i + 1] = lc;
      choiceLen[i + 1] = 0;
    }
    // Match candidates: walked from the hash chain at i (and recorded),
    // or replayed from the recording of an identical earlier search.
    if (i + 3 <= n) {
      let ncand = 0;
      if (!walking && cache !== null) {
        ncand = cache.counts[i];
        for (let c = 0; c < ncand; c++) {
          const packed = cache.packed[readPtr++];
          candDist[c] = packed >>> 9;
          candLen[c] = packed & 511;
        }
      } else {
      const hash = (((data[i] << 16) ^ (data[i + 1] << 8) ^ data[i + 2]) * 0x9e3779b1 >>> (32 - HASH_BITS)) & (HASH_SIZE - 1);
      let longDist = 0;
      let longLen = 2;
      const maxPossible = Math.min(258, n - i);
      // Continuation: the previous position's longest match, one shorter,
      // is guaranteed at the same distance; matchLen extends it (its
      // first contLen bytes are known to agree, which only speeds the
      // compares — the length it returns is the true one).
      if (contLen >= 4 && contDist <= i) {
        const len = matchLen(data, dv, i - contDist, i, maxPossible, contLen);
        if (len >= 3) {
          candDist[ncand] = contDist;
          candLen[ncand] = len;
          ncand++;
          longDist = contDist;
          longLen = len;
        }
      }
      let j = head[hash];
      let steps = 0;
      while (j !== -1 && steps < chainLimit) {
        steps++;
        const dist = i - j;
        if (dist > 32768) break;
        if (dist === contDist) {
          j = prev[j];
          continue;
        }
        // Only a longer match than the best so far can improve on it; cap
        // the comparison there and finish it only when the cap is reached.
        const len = matchLen(data, dv, j, i, maxPossible, longLen + 1);
        if (len >= 3) {
          if (len > longLen) {
            longLen = len;
            longDist = dist;
          }
          if (ncand < maxCand) {
            candDist[ncand] = dist;
            candLen[ncand] = len;
            ncand++;
          }
          if (longLen >= maxPossible) break;
          if (longLen >= 64 && steps >= 4) break;
          if (longLen >= 24 && steps >= 16) break;
        }
        j = prev[j];
      }
      // The longest match of the walk joins as one extra candidate.
      if (longDist > 0 && longDist !== contDist) {
        let present = false;
        for (let c = 0; c < ncand; c++) if (candDist[c] === longDist) present = true;
        if (!present && ncand < candDist.length) {
          candDist[ncand] = longDist;
          candLen[ncand] = longLen;
          ncand++;
        }
      }
      // Record the raw candidate list for a later parse to replay.
      if (cache !== null) {
        if (cache.used + ncand > cache.packed.length) {
          let cap = cache.packed.length * 2;
          while (cap < cache.used + ncand) cap *= 2;
          const grown = new Int32Array(cap);
          grown.set(cache.packed);
          cache.packed = grown;
        }
        cache.counts[i] = ncand;
        for (let c = 0; c < ncand; c++) {
          cache.packed[cache.used++] = (candDist[c] << 9) | candLen[c];
        }
      }
      contDist = longDist;
      contLen = longLen;
      // Insert i into the chain for later positions.
      (prev as Int32Array)[i] = (head as Int32Array)[hash];
      (head as Int32Array)[hash] = i;
      }
      // Drop candidates an earlier candidate dominates: with a length at
      // least as long and a distance cost no higher, the earlier one
      // makes every relaxation the later one could, at the same or a
      // lower cost, and wins ties by coming first. The one length the
      // longer candidate does not offer is the shorter one's own length
      // when it stops mid-range, so domination needs that length to be
      // a range top or the lengths equal. The parse is unchanged.
      let nkept = 0;
      for (let c = 0; c < ncand; c++) {
        const dist = candDist[c];
        const dsym = DIST_SYM[dist];
        const dc = distCost[dsym] + DIST_EXTRA[dsym];
        const len = candLen[c];
        let dominated = false;
        for (let a = 0; a < nkept; a++) {
          if (candLen[a] >= len && candDc[a] <= dc && (candLen[a] === len || LEN_TOP[len] === 1)) {
            dominated = true;
            break;
          }
        }
        if (!dominated) {
          candDist[nkept] = dist;
          candLen[nkept] = len;
          candDc[nkept] = dc;
          nkept++;
        }
      }
      for (let c = 0; c < nkept; c++) {
        const dist = candDist[c];
        const dc = candDc[c];
        const lens = LEN_CANDS[candLen[c]];
        for (let li = 0; li < lens.length; li++) {
          const len = lens[li];
          const mc = ci + lenCost[len] + dc;
          if (mc < cost[i + len]) {
            cost[i + len] = mc;
            choiceLen[i + len] = len;
            choiceDist[i + len] = dist;
          }
        }
      }
    } else {
      contDist = 0;
      contLen = 0;
    }
  }
  // The choices were recorded at their end positions; convert to a parse
  // indexed by start position by walking back from n.
  const startLen = new Int32Array(n + 1);
  const startDist = new Int32Array(n + 1);
  let pos = n;
  while (pos > 0) {
    const len = choiceLen[pos];
    if (len === 0) {
      startLen[pos - 1] = 0;
      pos -= 1;
    } else {
      startLen[pos - len] = len;
      startDist[pos - len] = choiceDist[pos];
      pos -= len;
    }
  }
  return { choiceLen: startLen, choiceDist: startDist };
}

/** Histograms of a parse (literals/lengths into litFreq, distances into distFreq). */
function parseHistograms(data: Uint8Array, parse: Parse, litFreq: Int32Array, distFreq: Int32Array): void {
  litFreq.fill(0);
  distFreq.fill(0);
  const n = data.length;
  let i = 0;
  while (i < n) {
    const len = parse.choiceLen[i];
    if (len === 0) {
      litFreq[data[i]]++;
      i += 1;
    } else {
      litFreq[257 + LEN_SYM[len]]++;
      distFreq[DIST_SYM[parse.choiceDist[i]]]++;
      i += len;
    }
  }
  litFreq[256] = 1;
}

/** Per-symbol bit costs from histograms; symbols without a code get a ceiling cost. */
function costsOf(litFreq: Int32Array, distFreq: Int32Array): { litCost: Float64Array; lenCost: Float64Array; distCost: Float64Array } {
  const litLengths = codeLengths(litFreq, 15);
  const distLengths = codeLengths(distFreq, 15);
  const litCost = new Float64Array(288);
  for (let s = 0; s < 288; s++) litCost[s] = litLengths[s] > 0 ? litLengths[s] : 24;
  const lenCost = new Float64Array(259);
  for (let len = 3; len <= 258; len++) {
    const s = LEN_SYM[len];
    lenCost[len] = litCost[257 + s] + LEN_EXTRA[s];
  }
  const distCost = new Float64Array(30);
  for (let s = 0; s < 30; s++) distCost[s] = distLengths[s] > 0 ? distLengths[s] : 24;
  return { litCost, lenCost, distCost };
}

class BitWriter {
  bytes: number[] = [];
  private buf = 0;
  private bits = 0;
  put(value: number, len: number): void {
    this.buf |= value << this.bits;
    this.bits += len;
    while (this.bits >= 8) {
      this.bytes.push(this.buf & 0xff);
      this.buf >>>= 8;
      this.bits -= 8;
    }
  }
  putCode(code: number, len: number): void {
    this.put(reverseBits(code, len), len);
  }
  finish(): Uint8Array {
    if (this.bits > 0) this.bytes.push(this.buf & 0xff);
    return new Uint8Array(this.bytes);
  }
}

/** Emit the parse as one dynamic-Huffman deflate block (a raw stream). */
function emitBlock(data: Uint8Array, parse: Parse): Uint8Array {
  const litFreq = new Int32Array(288);
  const distFreq = new Int32Array(30);
  parseHistograms(data, parse, litFreq, distFreq);
  const litLengths = codeLengths(litFreq, 15);
  let distLengths = codeLengths(distFreq, 15);
  if (distLengths.every((l) => l === 0)) {
    distLengths = new Int32Array(30);
    distLengths[0] = 1; // the one-distance-code form
  }
  const litCodes = canonicalCodes(litLengths);
  const distCodes = canonicalCodes(distLengths);
  let hlit = 286;
  while (hlit > 257 && litLengths[hlit - 1] === 0) hlit--;
  let hdist = 30;
  while (hdist > 1 && distLengths[hdist - 1] === 0) hdist--;
  const seq: number[] = [];
  for (let i = 0; i < hlit; i++) seq.push(litLengths[i]);
  for (let i = 0; i < hdist; i++) seq.push(distLengths[i]);
  // Run-length encode the length sequence with symbols 0..18.
  const rleSym: number[] = [];
  const rleExtraVal: number[] = [];
  const rleExtraBits: number[] = [];
  let i = 0;
  while (i < seq.length) {
    const v = seq[i];
    let run = 1;
    while (i + run < seq.length && seq[i + run] === v) run++;
    let left = run;
    if (v === 0) {
      while (left >= 11) {
        const take = Math.min(138, left);
        rleSym.push(18);
        rleExtraVal.push(take - 11);
        rleExtraBits.push(7);
        left -= take;
      }
      if (left >= 3) {
        rleSym.push(17);
        rleExtraVal.push(left - 3);
        rleExtraBits.push(3);
        left = 0;
      }
      while (left > 0) {
        rleSym.push(0);
        rleExtraVal.push(0);
        rleExtraBits.push(0);
        left--;
      }
    } else {
      rleSym.push(v);
      rleExtraVal.push(0);
      rleExtraBits.push(0);
      left--;
      while (left >= 3) {
        const take = Math.min(6, left);
        rleSym.push(16);
        rleExtraVal.push(take - 3);
        rleExtraBits.push(2);
        left -= take;
      }
      while (left > 0) {
        rleSym.push(v);
        rleExtraVal.push(0);
        rleExtraBits.push(0);
        left--;
      }
    }
    i += run;
  }
  const clFreq = new Int32Array(19);
  for (const s of rleSym) clFreq[s]++;
  const clLengths = codeLengths(clFreq, 7);
  const clCodes = canonicalCodes(clLengths);
  const CL_ORDER = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];
  let hclen = 19;
  while (hclen > 4 && clLengths[CL_ORDER[hclen - 1]] === 0) hclen--;

  const w = new BitWriter();
  w.put(1, 1); // BFINAL
  w.put(2, 2); // BTYPE: dynamic Huffman
  w.put(hlit - 257, 5);
  w.put(hdist - 1, 5);
  w.put(hclen - 4, 4);
  for (let k = 0; k < hclen; k++) w.put(clLengths[CL_ORDER[k]], 3);
  for (let k = 0; k < rleSym.length; k++) {
    const s = rleSym[k];
    w.putCode(clCodes[s], clLengths[s]);
    if (rleExtraBits[k] > 0) w.put(rleExtraVal[k], rleExtraBits[k]);
  }
  const n = data.length;
  let pos = 0;
  while (pos < n) {
    const len = parse.choiceLen[pos];
    if (len === 0) {
      const s = data[pos];
      w.putCode(litCodes[s], litLengths[s]);
      pos += 1;
    } else {
      const ls = LEN_SYM[len];
      w.putCode(litCodes[257 + ls], litLengths[257 + ls]);
      if (LEN_EXTRA[ls] > 0) w.put(len - LEN_BASE[ls], LEN_EXTRA[ls]);
      const dist = parse.choiceDist[pos];
      const ds = DIST_SYM[dist];
      w.putCode(distCodes[ds], distLengths[ds]);
      if (DIST_EXTRA[ds] > 0) w.put(dist - DIST_BASE[ds], DIST_EXTRA[ds]);
      pos += len;
    }
  }
  w.putCode(litCodes[256], litLengths[256]);
  return w.finish();
}

function adler32(data: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (let i = 0; i < data.length; i++) {
    a += data[i];
    b += a;
    if ((i & 0xfff) === 0xfff) {
      a %= 65521;
      b %= 65521;
    }
  }
  a %= 65521;
  b %= 65521;
  return ((b << 16) | a) >>> 0;
}

/** A complete zlib stream of data from the optimal-parse deflater. */
function optimalDeflate(data: Uint8Array): Uint8Array {
  const n = data.length;
  const chainLimit = 48;
  const maxCand = 10;
  // First model: a greedy longest-match parse.
  const greedy = greedyParse(data, chainLimit);
  const litFreq = new Int32Array(288);
  const distFreq = new Int32Array(30);
  parseHistograms(data, greedy, litFreq, distFreq);
  let costs = costsOf(litFreq, distFreq);
  // The first parse records its candidate search; the second parse's
  // search over the same data would find the same candidates, so it
  // replays the recording and spends its time on the pricing alone.
  const cache: CandCache = { counts: new Uint8Array(n), packed: new Int32Array(1 << 16), used: 0 };
  let parse = optimalParse(data, costs.litCost, costs.lenCost, costs.distCost, chainLimit, maxCand, cache, true);
  if (n <= 3_000_000) {
    // A second pass under the refitted model (skipped for the largest
    // streams, where one pass already runs long).
    parseHistograms(data, parse, litFreq, distFreq);
    costs = costsOf(litFreq, distFreq);
    parse = optimalParse(data, costs.litCost, costs.lenCost, costs.distCost, chainLimit, maxCand, cache, false);
  }
  const raw = emitBlock(data, parse);
  const out = new Uint8Array(raw.length + 6);
  out[0] = 0x78;
  out[1] = 0xda;
  out.set(raw, 2);
  const ad = adler32(data);
  out[raw.length + 2] = (ad >>> 24) & 0xff;
  out[raw.length + 3] = (ad >>> 16) & 0xff;
  out[raw.length + 4] = (ad >>> 8) & 0xff;
  out[raw.length + 5] = ad & 0xff;
  return out;
}

/** Greedy longest-match parse, used only to fit the first cost model. */
function greedyParse(data: Uint8Array, chainLimit: number): Parse {
  const n = data.length;
  const dv = new DataView(data.buffer, data.byteOffset, data.length);
  const choiceLen = new Int32Array(n + 1);
  const choiceDist = new Int32Array(n + 1);
  const head = new Int32Array(HASH_SIZE).fill(-1);
  const prev = new Int32Array(n).fill(-1);
  let i = 0;
  while (i < n) {
    let bestLen = 0;
    let bestDist = 0;
    if (i + 3 <= n) {
      const hash = (((data[i] << 16) ^ (data[i + 1] << 8) ^ data[i + 2]) * 0x9e3779b1 >>> (32 - HASH_BITS)) & (HASH_SIZE - 1);
      let j = head[hash];
      let steps = 0;
      const maxPossible = Math.min(258, n - i);
      while (j !== -1 && steps < chainLimit) {
        steps++;
        const dist = i - j;
        if (dist > 32768) break;
        const len = matchLen(data, dv, j, i, maxPossible, bestLen + 1);
        if (len >= 3 && len > bestLen) {
          bestLen = len;
          bestDist = dist;
          if (len >= maxPossible) break;
          if (bestLen >= 64 && steps >= 4) break;
          if (bestLen >= 24 && steps >= 16) break;
        }
        j = prev[j];
      }
      prev[i] = head[hash];
      head[hash] = i;
    }
    if (bestLen >= 3) {
      choiceLen[i] = bestLen;
      choiceDist[i] = bestDist;
      // Index the positions inside the match too, so later matches can
      // start there (keeps the model honest about reachable matches).
      for (let k = i + 1; k < i + bestLen; k++) {
        if (k + 3 <= n) {
          const h2 = (((data[k] << 16) ^ (data[k + 1] << 8) ^ data[k + 2]) * 0x9e3779b1 >>> (32 - HASH_BITS)) & (HASH_SIZE - 1);
          prev[k] = head[h2];
          head[h2] = k;
        }
      }
      i += bestLen;
    } else {
      i += 1;
    }
  }
  return { choiceLen, choiceDist };
}

// ------------------------------------------------------------------ main

const SCREEN_LEVEL = 6;

function encodeImage(width: number, height: number, rgba: Uint8Array): Uint8Array {
  const plans = plansOf(width, height, rgba);
  let bestPlan: Plan | null = null;
  let bestStream: Uint8Array | null = null;
  let bestWeight = Infinity;
  for (const plan of plans) {
    for (const { stream } of filterStreams(plan, height)) {
      const weight = deflateSync(stream, { level: SCREEN_LEVEL }).length + plan.chunkBytes;
      if (weight < bestWeight) {
        bestWeight = weight;
        bestPlan = plan;
        bestStream = stream;
      }
    }
  }
  const stream = bestStream as Uint8Array;
  let deflated = new Uint8Array(deflateSync(stream, { level: 9 }));
  try {
    const optimal = optimalDeflate(stream);
    // Keep the built-in stream only when it round-trips and is smaller.
    if (optimal.length < deflated.length && inflateSync(optimal).equals(Buffer.from(stream))) {
      deflated = optimal;
    }
  } catch {
    // The zlib stream stands.
  }
  return pngOf(bestPlan as Plan, width, height, deflated);
}

for (const id of readdirSync(INPUT_DIR).sort()) {
  const { width, height, rgba } = decodePng(new Uint8Array(readFileSync(join(INPUT_DIR, id, 'image.png'))));
  const png = encodeImage(width, height, rgba);
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'image.png'), png);
}
