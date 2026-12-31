//! LZW decoder & encoder (GIF + TIFF modes) — port of
//! `FFmpeg/libavcodec/lzw.c` and `lzwenc.c`.

use crate::fferror::{Error, Result};

const LZW_MAXBITS: usize = 12;
const LZW_SIZTABLE: usize = 1 << LZW_MAXBITS;
const LZW_HASH_SIZE: usize = 16411;
const LZW_HASH_SHIFT: usize = 6;
const LZW_PREFIX_EMPTY: i32 = -1;
const LZW_PREFIX_FREE: i32 = -2;

const MASK: [u32; 17] = [
    0x0000, 0x0001, 0x0003, 0x0007, 0x000F, 0x001F, 0x003F, 0x007F, 0x00FF, 0x01FF, 0x03FF, 0x07FF,
    0x0FFF, 0x1FFF, 0x3FFF, 0x7FFF, 0xFFFF,
];

/// `enum FF_LZW_MODES`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LzwMode {
    Gif,
    Tiff,
}

/// `LZWState` decoder (`lzw.c`).
pub struct LzwDecoder<'a> {
    buf: &'a [u8],
    pos: usize,
    bbits: usize,
    bbuf: u32,
    mode: LzwMode,
    cursize: usize,
    curmask: u32,
    codesize: usize,
    clear_code: i32,
    end_code: i32,
    newcodes: i32,
    top_slot: i32,
    extra_slot: i32,
    slot: i32,
    fc: i32,
    oc: i32,
    sp: usize,
    stack: [u8; LZW_SIZTABLE],
    suffix: [u8; LZW_SIZTABLE],
    prefix: [u16; LZW_SIZTABLE],
    bs: usize,
}

impl<'a> LzwDecoder<'a> {
    /// `ff_lzw_decode_init`.
    pub fn new(csize: usize, buf: &'a [u8], mode: LzwMode) -> Result<Self> {
        if !(1..LZW_MAXBITS).contains(&csize) {
            return Err(Error::InvalidData(format!("invalid LZW code size {csize}")));
        }
        let cursize = csize + 1;
        let clear_code = 1i32 << csize;
        let end_code = clear_code + 1;
        let newcodes = clear_code + 2;
        Ok(Self {
            buf,
            pos: 0,
            bbits: 0,
            bbuf: 0,
            mode,
            cursize,
            curmask: MASK[cursize],
            codesize: csize,
            clear_code,
            end_code,
            newcodes,
            top_slot: 1 << cursize,
            extra_slot: i32::from(mode == LzwMode::Tiff),
            slot: newcodes,
            fc: -1,
            oc: -1,
            sp: 0,
            stack: [0; LZW_SIZTABLE],
            suffix: [0; LZW_SIZTABLE],
            prefix: [0; LZW_SIZTABLE],
            bs: 0,
        })
    }

    #[inline]
    fn get_byte(&mut self) -> u8 {
        if self.pos < self.buf.len() {
            let b = self.buf[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }

    fn get_code(&mut self) -> i32 {
        if self.bbits < self.cursize && self.pos >= self.buf.len() {
            return self.end_code;
        }
        let c = if self.mode == LzwMode::Gif {
            while self.bbits < self.cursize {
                if self.bs == 0 {
                    self.bs = self.get_byte() as usize;
                }
                self.bbuf |= (self.get_byte() as u32) << self.bbits;
                self.bbits += 8;
                self.bs = self.bs.saturating_sub(1);
            }
            let v = self.bbuf;
            self.bbuf >>= self.cursize;
            v
        } else {
            while self.bbits < self.cursize {
                self.bbuf = (self.bbuf << 8) | (self.get_byte() as u32);
                self.bbits += 8;
            }
            self.bbuf >> (self.bbits - self.cursize)
        };
        self.bbits -= self.cursize;
        (c & self.curmask) as i32
    }

    /// `ff_lzw_decode` — decode up to `out.len()` bytes; returns bytes decoded.
    pub fn decode(&mut self, out: &mut [u8]) -> usize {
        if self.end_code < 0 {
            return 0;
        }
        let mut written = 0usize;
        let len = out.len();

        loop {
            while self.sp > 0 {
                self.sp -= 1;
                out[written] = self.stack[self.sp];
                written += 1;
                if written == len {
                    return written;
                }
            }
            let c = self.get_code();
            if c == self.end_code {
                break;
            } else if c == self.clear_code {
                self.cursize = self.codesize + 1;
                self.curmask = MASK[self.cursize];
                self.slot = self.newcodes;
                self.top_slot = 1 << self.cursize;
                self.fc = -1;
                self.oc = -1;
            } else {
                let mut code = c;
                if code == self.slot && self.fc >= 0 {
                    if self.sp < LZW_SIZTABLE {
                        self.stack[self.sp] = self.fc as u8;
                        self.sp += 1;
                    }
                    code = self.oc;
                } else if code >= self.slot {
                    break;
                }
                while code >= self.newcodes {
                    if self.sp >= LZW_SIZTABLE {
                        break;
                    }
                    self.stack[self.sp] = self.suffix[code as usize];
                    self.sp += 1;
                    code = self.prefix[code as usize] as i32;
                }
                if self.sp < LZW_SIZTABLE {
                    self.stack[self.sp] = code as u8;
                    self.sp += 1;
                }
                if self.slot < self.top_slot && self.oc >= 0 {
                    self.suffix[self.slot as usize] = code as u8;
                    self.prefix[self.slot as usize] = self.oc as u16;
                    self.slot += 1;
                }
                self.fc = code;
                self.oc = c;
                if self.slot >= self.top_slot - self.extra_slot && self.cursize < LZW_MAXBITS {
                    self.top_slot <<= 1;
                    self.cursize += 1;
                    self.curmask = MASK[self.cursize];
                }
            }
        }
        self.end_code = -1;
        written
    }

    /// `ff_lzw_decode_tail` — consume remaining GIF sub-blocks and return total
    /// bytes read from `buf`.
    pub fn decode_tail(&mut self) -> usize {
        if self.mode == LzwMode::Gif {
            while self.bs > 0 && self.pos < self.buf.len() {
                self.pos = (self.pos + self.bs).min(self.buf.len());
                self.bs = self.get_byte() as usize;
            }
        } else {
            self.pos = self.buf.len();
        }
        self.pos
    }
}

#[derive(Clone, Copy)]
struct CodeEntry {
    hash_prefix: i32,
    code: i32,
    suffix: u8,
}

/// `LZWEncodeState` (`lzwenc.c`).
pub struct LzwEncoder {
    clear_code: i32,
    end_code: i32,
    tab: Vec<CodeEntry>,
    tabsize: i32,
    bits: usize,
    maxcode: i32,
    last_code: i32,
    mode: LzwMode,
    little_endian: bool,
    bit_buf: u64,
    bit_count: usize,
    out: Vec<u8>,
}

impl LzwEncoder {
    /// `ff_lzw_encode_init`.
    pub fn new(maxbits: usize, mode: LzwMode, little_endian: bool) -> Self {
        assert!((9..=LZW_MAXBITS).contains(&maxbits));
        Self {
            clear_code: 256,
            end_code: 257,
            tab: vec![
                CodeEntry {
                    hash_prefix: LZW_PREFIX_FREE,
                    code: 0,
                    suffix: 0,
                };
                LZW_HASH_SIZE
            ],
            tabsize: 258,
            bits: 9,
            maxcode: 1 << maxbits,
            last_code: LZW_PREFIX_EMPTY,
            mode,
            little_endian,
            bit_buf: 0,
            bit_count: 0,
            out: Vec::new(),
        }
    }

    #[inline]
    fn hash(head: i32, add: u8) -> usize {
        let mut h = (head as usize) ^ ((add as usize) << LZW_HASH_SHIFT);
        if h >= LZW_HASH_SIZE {
            h -= LZW_HASH_SIZE;
        }
        h
    }

    #[inline]
    fn hash_next(head: usize, offset: usize) -> usize {
        if head >= offset {
            head - offset
        } else {
            head + LZW_HASH_SIZE - offset
        }
    }

    #[inline]
    fn hash_offset(head: usize) -> usize {
        if head != 0 { LZW_HASH_SIZE - head } else { 1 }
    }

    #[inline]
    fn put_bits(&mut self, n: usize, val: u32) {
        if self.little_endian {
            self.bit_buf |= (val as u64) << self.bit_count;
            self.bit_count += n;
            while self.bit_count >= 8 {
                self.out.push((self.bit_buf & 0xFF) as u8);
                self.bit_buf >>= 8;
                self.bit_count -= 8;
            }
        } else {
            self.bit_buf = (self.bit_buf << n) | (val as u64);
            self.bit_count += n;
            while self.bit_count >= 8 {
                self.bit_count -= 8;
                self.out
                    .push(((self.bit_buf >> self.bit_count) & 0xFF) as u8);
            }
            self.bit_buf &= (1u64 << self.bit_count) - 1;
        }
    }

    #[inline]
    fn write_code(&mut self, c: i32) {
        self.put_bits(self.bits, c as u32);
    }

    fn find_code(&self, c: u8, hash_prefix: i32) -> usize {
        let mut h = Self::hash(hash_prefix.max(0), c);
        let offset = Self::hash_offset(h);
        while self.tab[h].hash_prefix != LZW_PREFIX_FREE {
            if self.tab[h].suffix == c && self.tab[h].hash_prefix == hash_prefix {
                return h;
            }
            h = Self::hash_next(h, offset);
        }
        h
    }

    fn add_code(&mut self, c: u8, hash_prefix: i32, hash_code: usize) {
        self.tab[hash_code] = CodeEntry {
            hash_prefix,
            code: self.tabsize,
            suffix: c,
        };
        self.tabsize += 1;
        let threshold = (1 << self.bits) + i32::from(self.mode == LzwMode::Gif);
        if self.tabsize >= threshold {
            self.bits += 1;
        }
    }

    fn clear_table(&mut self) {
        self.write_code(self.clear_code);
        self.bits = 9;
        for entry in &mut self.tab {
            entry.hash_prefix = LZW_PREFIX_FREE;
        }
        for i in 0..256usize {
            let h = Self::hash(0, i as u8);
            self.tab[h] = CodeEntry {
                hash_prefix: LZW_PREFIX_EMPTY,
                code: i as i32,
                suffix: i as u8,
            };
        }
        self.tabsize = 258;
    }

    /// `ff_lzw_encode` — compress `inbuf` into the internal buffer.
    pub fn encode(&mut self, inbuf: &[u8]) {
        if self.last_code == LZW_PREFIX_EMPTY {
            self.clear_table();
        }
        for &c in inbuf {
            let mut h = self.find_code(c, self.last_code);
            if self.tab[h].hash_prefix == LZW_PREFIX_FREE {
                self.write_code(self.last_code);
                self.add_code(c, self.last_code, h);
                h = Self::hash(0, c);
            }
            self.last_code = self.tab[h].code;
            if self.tabsize >= self.maxcode - 1 {
                self.clear_table();
            }
        }
    }

    /// `ff_lzw_encode_flush` — emit final code, end code, flush bits, and
    /// return the encoded byte stream.
    pub fn finish(mut self) -> Vec<u8> {
        if self.last_code != -1 {
            self.write_code(self.last_code);
        }
        self.write_code(self.end_code);
        if self.mode == LzwMode::Gif {
            self.put_bits(1, 0);
        }
        if self.bit_count > 0 {
            if self.little_endian {
                self.out.push((self.bit_buf & 0xFF) as u8);
            } else {
                self.out
                    .push(((self.bit_buf << (8 - self.bit_count)) & 0xFF) as u8);
            }
            self.bit_count = 0;
            self.bit_buf = 0;
        }
        self.out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gif_lzw_round_trip() {
        let mut src = Vec::new();
        for i in 0..4096usize {
            src.push(((i / 7 + (i % 13)) & 0xFF) as u8);
        }
        let mut enc = LzwEncoder::new(12, LzwMode::Gif, true);
        enc.encode(&src);
        let compressed = enc.finish();

        // Wrap compressed stream into GIF sub-blocks (<= 255 bytes each).
        let mut subblocks = Vec::new();
        for chunk in compressed.chunks(255) {
            subblocks.push(chunk.len() as u8);
            subblocks.extend_from_slice(chunk);
        }
        subblocks.push(0);

        let mut dec = LzwDecoder::new(8, &subblocks, LzwMode::Gif).unwrap();
        let mut decoded = vec![0u8; src.len()];
        let n = dec.decode(&mut decoded);
        assert_eq!(n, src.len());
        assert_eq!(decoded, src);
    }

    #[test]
    fn tiff_lzw_round_trip() {
        let src: Vec<u8> = (0..1024)
            .map(|i| ((i * 3 + (i >> 4)) & 0xFF) as u8)
            .collect();
        let mut enc = LzwEncoder::new(12, LzwMode::Tiff, false);
        enc.encode(&src);
        let compressed = enc.finish();

        let mut dec = LzwDecoder::new(8, &compressed, LzwMode::Tiff).unwrap();
        let mut decoded = vec![0u8; src.len()];
        let n = dec.decode(&mut decoded);
        assert_eq!(n, src.len());
        assert_eq!(decoded, src);
    }
}
