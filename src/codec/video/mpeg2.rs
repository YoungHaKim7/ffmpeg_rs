//! MPEG-1 / MPEG-2 video decoder — port of `FFmpeg/libavcodec/mpeg12dec.c`,
//! `mpeg12.c`, `mpeg12data.c`, `mpegvideo_motion.c`, and
//! `simple_idct_template.c`.
//!
//! Supports MPEG-1 and MPEG-2 progressive & frame-interlaced streams (I, P, B
//! pictures, 4:2:0 / 4:2:2 / 4:4:4 chroma, custom quantization matrices, linear
//! and non-linear qscale, zigzag and alternate vertical scan, frame and field
//! motion compensation, interlaced DCT, and 1-frame reference reordering).
//!
//! Uses bit-exact `ff_simple_idct` (`simple_idct_template.c`, 8-bit) and
//! half-pel motion compensation with dual-architecture SIMD (`aarch64` NEON +
//! `x86_64` SSE2) plus scalar fallback.

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::collections::VecDeque;
use std::sync::OnceLock;

use crate::{
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
        traits::Decoder,
    },
    fferror::{Error, Result},
    util::{color::ColorRange, frame::Frame, pixfmt::PixelFormat, rational::Rational},
};

// ---------------------------------------------------------------------------
// Start codes & constants (mpeg12.h)
// ---------------------------------------------------------------------------

const PICTURE_START_CODE: u8 = 0x00;
const SLICE_MIN_START_CODE: u8 = 0x01;
const SLICE_MAX_START_CODE: u8 = 0xAF;
const USER_START_CODE: u8 = 0xB2;
const SEQ_START_CODE: u8 = 0xB3;
const EXT_START_CODE: u8 = 0xB5;
const SEQ_END_CODE: u8 = 0xB7;
const GOP_START_CODE: u8 = 0xB8;

const PICT_I: u8 = 1;
const PICT_P: u8 = 2;
const PICT_B: u8 = 3;

const PICT_FRAME: u8 = 3;

const CHROMA_420: u8 = 1;
const CHROMA_422: u8 = 2;
const CHROMA_444: u8 = 3;

const MT_FIELD: u8 = 1;
const MT_FRAME: u8 = 2;
const MT_DMV: u8 = 3;

// Macroblock type bitflags (mirrors mpegutils.h / mpeg12.c)
const MB_INTRA: u16 = 1 << 0;
const MB_QUANT: u16 = 1 << 1;
const MB_CBP: u16 = 1 << 2;
const MB_FWD: u16 = 1 << 3;
const MB_BWD: u16 = 1 << 4;
const MB_ZERO_MV: u16 = 1 << 5;

// ---------------------------------------------------------------------------
// Tables from FFmpeg/libavcodec/mpeg12data.c, mpeg12.c, mpegvideodata.c
// ---------------------------------------------------------------------------

const DEFAULT_INTRA_MATRIX: [u16; 64] = [
    8, 16, 19, 22, 26, 27, 29, 34, 16, 16, 22, 24, 27, 29, 34, 37, 19, 22, 26, 27, 29, 34, 34, 38,
    22, 22, 26, 27, 29, 34, 37, 40, 22, 26, 27, 29, 32, 35, 40, 48, 26, 27, 29, 32, 35, 40, 48, 58,
    26, 27, 29, 34, 38, 46, 56, 69, 27, 29, 35, 38, 46, 56, 69, 83,
];

const DEFAULT_NON_INTRA_MATRIX: [u16; 64] = [16; 64];

const ZIGZAG_DIRECT: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

const ALTERNATE_VERTICAL_SCAN: [u8; 64] = [
    0, 8, 16, 24, 1, 9, 2, 10, 17, 25, 32, 40, 48, 56, 57, 49, 41, 33, 26, 18, 3, 11, 4, 12, 19,
    27, 34, 42, 50, 58, 35, 43, 51, 59, 20, 28, 5, 13, 6, 14, 21, 29, 36, 44, 52, 60, 37, 45, 53,
    61, 22, 30, 7, 15, 23, 31, 38, 46, 54, 62, 39, 47, 55, 63,
];

const NON_LINEAR_QSCALE: [i32; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 44, 48, 52, 56, 64,
    72, 80, 88, 96, 104, 112,
];

const FRAME_RATE_TAB: [(i32, i32); 16] = [
    (0, 1),
    (24000, 1001),
    (24, 1),
    (25, 1),
    (30000, 1001),
    (30, 1),
    (50, 1),
    (60000, 1001),
    (60, 1),
    (15, 1),
    (5, 1),
    (10, 1),
    (12, 1),
    (15, 1),
    (0, 1),
    (0, 1),
];

const DC_LUM_CODE: [u16; 12] = [
    0x4, 0x0, 0x1, 0x5, 0x6, 0xe, 0x1e, 0x3e, 0x7e, 0xfe, 0x1fe, 0x1ff,
];
const DC_LUM_BITS: [u8; 12] = [3, 2, 2, 3, 3, 4, 5, 6, 7, 8, 9, 9];

const DC_CHROMA_CODE: [u16; 12] = [
    0x0, 0x1, 0x2, 0x6, 0xe, 0x1e, 0x3e, 0x7e, 0xfe, 0x1fe, 0x3fe, 0x3ff,
];
const DC_CHROMA_BITS: [u8; 12] = [2, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10];

const MB_ADDR_INCR_TABLE: [[u8; 2]; 36] = [
    [0x1, 1],
    [0x3, 3],
    [0x2, 3],
    [0x3, 4],
    [0x2, 4],
    [0x3, 5],
    [0x2, 5],
    [0x7, 7],
    [0x6, 7],
    [0xb, 8],
    [0xa, 8],
    [0x9, 8],
    [0x8, 8],
    [0x7, 8],
    [0x6, 8],
    [0x17, 10],
    [0x16, 10],
    [0x15, 10],
    [0x14, 10],
    [0x13, 10],
    [0x12, 10],
    [0x23, 11],
    [0x22, 11],
    [0x21, 11],
    [0x20, 11],
    [0x1f, 11],
    [0x1e, 11],
    [0x1d, 11],
    [0x1c, 11],
    [0x1b, 11],
    [0x1a, 11],
    [0x19, 11],
    [0x18, 11],
    [0x8, 11], // 33: escape
    [0xf, 11], // 34: stuffing
    [0x0, 8],  // 35: end of slice
];

const MB_PAT_TABLE: [[u8; 2]; 64] = [
    [0x1, 9],
    [0xb, 5],
    [0x9, 5],
    [0xd, 6],
    [0xd, 4],
    [0x17, 7],
    [0x13, 7],
    [0x1f, 8],
    [0xc, 4],
    [0x16, 7],
    [0x12, 7],
    [0x1e, 8],
    [0x13, 5],
    [0x1b, 8],
    [0x17, 8],
    [0x13, 8],
    [0xb, 4],
    [0x15, 7],
    [0x11, 7],
    [0x1d, 8],
    [0x11, 5],
    [0x19, 8],
    [0x15, 8],
    [0x11, 8],
    [0xf, 6],
    [0xf, 8],
    [0xd, 8],
    [0x3, 9],
    [0xf, 5],
    [0xb, 8],
    [0x7, 8],
    [0x7, 9],
    [0xa, 4],
    [0x14, 7],
    [0x10, 7],
    [0x1c, 8],
    [0xe, 6],
    [0xe, 8],
    [0xc, 8],
    [0x2, 9],
    [0x10, 5],
    [0x18, 8],
    [0x14, 8],
    [0x10, 8],
    [0xe, 5],
    [0xa, 8],
    [0x6, 8],
    [0x6, 9],
    [0x12, 5],
    [0x1a, 8],
    [0x16, 8],
    [0x12, 8],
    [0xd, 5],
    [0x9, 8],
    [0x5, 8],
    [0x5, 9],
    [0xc, 5],
    [0x8, 8],
    [0x4, 8],
    [0x4, 9],
    [0x7, 3],
    [0xa, 5],
    [0x8, 5],
    [0xc, 6],
];

const MB_MV_TABLE: [[u8; 2]; 17] = [
    [0x1, 1],
    [0x1, 2],
    [0x1, 3],
    [0x1, 4],
    [0x3, 6],
    [0x5, 7],
    [0x4, 7],
    [0x3, 7],
    [0xb, 9],
    [0xa, 9],
    [0x9, 9],
    [0x11, 10],
    [0x10, 10],
    [0xf, 10],
    [0xe, 10],
    [0xd, 10],
    [0xc, 10],
];

const TABLE_MB_PTYPE: [[u8; 2]; 7] = [[3, 5], [1, 2], [1, 3], [1, 1], [1, 6], [1, 5], [2, 5]];
const PTYPE_TO_MB: [u16; 7] = [
    MB_INTRA,
    MB_FWD | MB_CBP | MB_ZERO_MV,
    MB_FWD,
    MB_FWD | MB_CBP,
    MB_QUANT | MB_INTRA,
    MB_QUANT | MB_FWD | MB_CBP | MB_ZERO_MV,
    MB_QUANT | MB_FWD | MB_CBP,
];

const TABLE_MB_BTYPE: [[u8; 2]; 11] = [
    [3, 5],
    [2, 3],
    [3, 3],
    [2, 4],
    [3, 4],
    [2, 2],
    [3, 2],
    [1, 6],
    [2, 6],
    [3, 6],
    [2, 5],
];
const BTYPE_TO_MB: [u16; 11] = [
    MB_INTRA,
    MB_BWD,
    MB_BWD | MB_CBP,
    MB_FWD,
    MB_FWD | MB_CBP,
    MB_FWD | MB_BWD,
    MB_FWD | MB_BWD | MB_CBP,
    MB_QUANT | MB_INTRA,
    MB_QUANT | MB_BWD | MB_CBP,
    MB_QUANT | MB_FWD | MB_CBP,
    MB_QUANT | MB_FWD | MB_BWD | MB_CBP,
];

const MPEG12_RL_NB_ELEMS: usize = 111;

const MPEG1_VLC_TABLE: [[u16; 2]; MPEG12_RL_NB_ELEMS + 2] = [
    [0x3, 2],
    [0x4, 4],
    [0x5, 5],
    [0x6, 7],
    [0x26, 8],
    [0x21, 8],
    [0xa, 10],
    [0x1d, 12],
    [0x18, 12],
    [0x13, 12],
    [0x10, 12],
    [0x1a, 13],
    [0x19, 13],
    [0x18, 13],
    [0x17, 13],
    [0x1f, 14],
    [0x1e, 14],
    [0x1d, 14],
    [0x1c, 14],
    [0x1b, 14],
    [0x1a, 14],
    [0x19, 14],
    [0x18, 14],
    [0x17, 14],
    [0x16, 14],
    [0x15, 14],
    [0x14, 14],
    [0x13, 14],
    [0x12, 14],
    [0x11, 14],
    [0x10, 14],
    [0x18, 15],
    [0x17, 15],
    [0x16, 15],
    [0x15, 15],
    [0x14, 15],
    [0x13, 15],
    [0x12, 15],
    [0x11, 15],
    [0x10, 15],
    [0x3, 3],
    [0x6, 6],
    [0x25, 8],
    [0xc, 10],
    [0x1b, 12],
    [0x16, 13],
    [0x15, 13],
    [0x1f, 15],
    [0x1e, 15],
    [0x1d, 15],
    [0x1c, 15],
    [0x1b, 15],
    [0x1a, 15],
    [0x19, 15],
    [0x13, 16],
    [0x12, 16],
    [0x11, 16],
    [0x10, 16],
    [0x5, 4],
    [0x4, 7],
    [0xb, 10],
    [0x14, 12],
    [0x14, 13],
    [0x7, 5],
    [0x24, 8],
    [0x1c, 12],
    [0x13, 13],
    [0x6, 5],
    [0xf, 10],
    [0x12, 12],
    [0x7, 6],
    [0x9, 10],
    [0x12, 13],
    [0x5, 6],
    [0x1e, 12],
    [0x14, 16],
    [0x4, 6],
    [0x15, 12],
    [0x7, 7],
    [0x11, 12],
    [0x5, 7],
    [0x11, 13],
    [0x27, 8],
    [0x10, 13],
    [0x23, 8],
    [0x1a, 16],
    [0x22, 8],
    [0x19, 16],
    [0x20, 8],
    [0x18, 16],
    [0xe, 10],
    [0x17, 16],
    [0xd, 10],
    [0x16, 16],
    [0x8, 10],
    [0x15, 16],
    [0x1f, 12],
    [0x1a, 12],
    [0x19, 12],
    [0x17, 12],
    [0x16, 12],
    [0x1f, 13],
    [0x1e, 13],
    [0x1d, 13],
    [0x1c, 13],
    [0x1b, 13],
    [0x1f, 16],
    [0x1e, 16],
    [0x1d, 16],
    [0x1c, 16],
    [0x1b, 16],
    [0x1, 6], // 111: escape
    [0x2, 2], // 112: EOB
];

const MPEG2_VLC_TABLE: [[u16; 2]; MPEG12_RL_NB_ELEMS + 2] = [
    [0x02, 2],
    [0x06, 3],
    [0x07, 4],
    [0x1c, 5],
    [0x1d, 5],
    [0x05, 6],
    [0x04, 6],
    [0x7b, 7],
    [0x7c, 7],
    [0x23, 8],
    [0x22, 8],
    [0xfa, 8],
    [0xfb, 8],
    [0xfe, 8],
    [0xff, 8],
    [0x1f, 14],
    [0x1e, 14],
    [0x1d, 14],
    [0x1c, 14],
    [0x1b, 14],
    [0x1a, 14],
    [0x19, 14],
    [0x18, 14],
    [0x17, 14],
    [0x16, 14],
    [0x15, 14],
    [0x14, 14],
    [0x13, 14],
    [0x12, 14],
    [0x11, 14],
    [0x10, 14],
    [0x18, 15],
    [0x17, 15],
    [0x16, 15],
    [0x15, 15],
    [0x14, 15],
    [0x13, 15],
    [0x12, 15],
    [0x11, 15],
    [0x10, 15],
    [0x02, 3],
    [0x06, 5],
    [0x79, 7],
    [0x27, 8],
    [0x20, 8],
    [0x16, 13],
    [0x15, 13],
    [0x1f, 15],
    [0x1e, 15],
    [0x1d, 15],
    [0x1c, 15],
    [0x1b, 15],
    [0x1a, 15],
    [0x19, 15],
    [0x13, 16],
    [0x12, 16],
    [0x11, 16],
    [0x10, 16],
    [0x05, 5],
    [0x07, 7],
    [0xfc, 8],
    [0x0c, 10],
    [0x14, 13],
    [0x07, 5],
    [0x26, 8],
    [0x1c, 12],
    [0x13, 13],
    [0x06, 6],
    [0xfd, 8],
    [0x12, 12],
    [0x07, 6],
    [0x04, 9],
    [0x12, 13],
    [0x06, 7],
    [0x1e, 12],
    [0x14, 16],
    [0x04, 7],
    [0x15, 12],
    [0x05, 7],
    [0x11, 12],
    [0x78, 7],
    [0x11, 13],
    [0x7a, 7],
    [0x10, 13],
    [0x21, 8],
    [0x1a, 16],
    [0x25, 8],
    [0x19, 16],
    [0x24, 8],
    [0x18, 16],
    [0x05, 9],
    [0x17, 16],
    [0x07, 9],
    [0x16, 16],
    [0x0d, 10],
    [0x15, 16],
    [0x1f, 12],
    [0x1a, 12],
    [0x19, 12],
    [0x17, 12],
    [0x16, 12],
    [0x1f, 13],
    [0x1e, 13],
    [0x1d, 13],
    [0x1c, 13],
    [0x1b, 13],
    [0x1f, 16],
    [0x1e, 16],
    [0x1d, 16],
    [0x1c, 16],
    [0x1b, 16],
    [0x01, 6], // 111: escape
    [0x06, 4], // 112: EOB
];

const MPEG12_LEVEL: [u8; MPEG12_RL_NB_ELEMS] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,
    27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
    13, 14, 15, 16, 17, 18, 1, 2, 3, 4, 5, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 1, 2, 1, 2,
    1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];

const MPEG12_RUN: [u8; MPEG12_RL_NB_ELEMS] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 3,
    3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14,
    15, 15, 16, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
];

// ---------------------------------------------------------------------------
// Bitstream reader (MSB-first)
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
    bit_len: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            bit_pos: 0,
            bit_len: data.len() * 8,
        }
    }

    #[inline]
    fn bits_left(&self) -> isize {
        self.bit_len as isize - self.bit_pos as isize
    }

    #[inline]
    fn peek_bits(&self, n: usize) -> u32 {
        if n == 0 {
            return 0;
        }
        let mut val = 0u32;
        let mut pos = self.bit_pos;
        let mut rem = n;
        while rem > 0 {
            let byte_idx = pos >> 3;
            let bit_off = pos & 7;
            let take = rem.min(8 - bit_off);
            let b = if byte_idx < self.data.len() {
                self.data[byte_idx]
            } else {
                0
            };
            let shift = 8 - bit_off - take;
            let mask = ((1u16 << take) - 1) as u8;
            val = (val << take) | ((b >> shift) & mask) as u32;
            pos += take;
            rem -= take;
        }
        val
    }

    #[inline]
    fn skip_bits(&mut self, n: usize) {
        self.bit_pos += n;
    }

    #[inline]
    fn read_bits(&mut self, n: usize) -> u32 {
        let v = self.peek_bits(n);
        self.bit_pos += n;
        v
    }

    #[inline]
    fn read_bit(&mut self) -> u32 {
        self.read_bits(1)
    }

    #[inline]
    fn read_sbits(&mut self, n: usize) -> i32 {
        let v = self.read_bits(n) as i32;
        let shift = 32 - n;
        (v << shift) >> shift
    }

    #[inline]
    fn read_xbits(&mut self, n: usize) -> i32 {
        let v = self.read_bits(n) as i32;
        if v < (1 << (n - 1)) {
            v - (1 << n) + 1
        } else {
            v
        }
    }
}

// ---------------------------------------------------------------------------
// Fast 2-level VLC tables (exact match for FFmpeg's get_vlc2)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct VlcEntry {
    sym: i16,
    /// > 0: direct match length; == 0: invalid; < 0: subtable bits (`-len`) and `sym` = subtable offset
    len: i8,
}

struct VlcTable {
    root_bits: usize,
    entries: Vec<VlcEntry>,
}

impl VlcTable {
    fn build(root_bits: usize, codes: &[(u16, u8, i16)]) -> Self {
        let root_size = 1usize << root_bits;
        let mut entries = vec![VlcEntry { sym: -1, len: 0 }; root_size];

        // First populate all codes with len <= root_bits
        let mut long_prefixes: Vec<(usize, u8)> = Vec::new();
        for &(code, len, sym) in codes {
            let l = len as usize;
            if l == 0 {
                continue;
            }
            if l <= root_bits {
                let shift = root_bits - l;
                let base = (code as usize) << shift;
                let count = 1usize << shift;
                for i in 0..count {
                    entries[base + i] = VlcEntry {
                        sym,
                        len: len as i8,
                    };
                }
            } else {
                let prefix = (code as usize) >> (l - root_bits);
                let extra = (l - root_bits) as u8;
                if let Some(p) = long_prefixes.iter_mut().find(|x| x.0 == prefix) {
                    p.1 = p.1.max(extra);
                } else {
                    long_prefixes.push((prefix, extra));
                }
            }
        }

        // Allocate subtables for prefixes with codes > root_bits
        for (prefix, sub_bits) in long_prefixes {
            let sub_bits_us = sub_bits as usize;
            let offset = entries.len();
            entries[prefix] = VlcEntry {
                sym: offset as i16,
                len: -(sub_bits as i8),
            };
            entries.resize(
                offset + (1usize << sub_bits_us),
                VlcEntry { sym: -1, len: 0 },
            );
            for &(code, len, sym) in codes {
                let l = len as usize;
                if l > root_bits && ((code as usize) >> (l - root_bits)) == prefix {
                    let rem = l - root_bits;
                    let sub_code = (code as usize) & ((1usize << rem) - 1);
                    let shift = sub_bits_us - rem;
                    let base = offset + (sub_code << shift);
                    let count = 1usize << shift;
                    for i in 0..count {
                        entries[base + i] = VlcEntry {
                            sym,
                            len: rem as i8,
                        };
                    }
                }
            }
        }

        Self { root_bits, entries }
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> i16 {
        let idx = br.peek_bits(self.root_bits) as usize;
        let e = self.entries[idx];
        if e.len > 0 {
            br.skip_bits(e.len as usize);
            return e.sym;
        }
        if e.len == 0 {
            return -1;
        }
        // Second level lookup
        br.skip_bits(self.root_bits);
        let sub_bits = (-e.len) as usize;
        let sub_idx = e.sym as usize + br.peek_bits(sub_bits) as usize;
        let se = self.entries[sub_idx];
        if se.len > 0 {
            br.skip_bits(se.len as usize);
            se.sym
        } else {
            -1
        }
    }
}

struct Mpeg12Vlcs {
    dc_lum: VlcTable,
    dc_chroma: VlcTable,
    mv: VlcTable,
    mbincr: VlcTable,
    mb_pat: VlcTable,
    mb_ptype: VlcTable,
    mb_btype: VlcTable,
    mpeg1_rl: VlcTable,
    mpeg2_rl: VlcTable,
}

fn vlcs() -> &'static Mpeg12Vlcs {
    static VLCS: OnceLock<Mpeg12Vlcs> = OnceLock::new();
    VLCS.get_or_init(|| {
        let dc_lum_codes: Vec<_> = (0..12)
            .map(|i| (DC_LUM_CODE[i], DC_LUM_BITS[i], i as i16))
            .collect();
        let dc_chroma_codes: Vec<_> = (0..12)
            .map(|i| (DC_CHROMA_CODE[i], DC_CHROMA_BITS[i], i as i16))
            .collect();
        let mv_codes: Vec<_> = (0..17)
            .map(|i| (MB_MV_TABLE[i][0] as u16, MB_MV_TABLE[i][1], i as i16))
            .collect();
        let mbincr_codes: Vec<_> = (0..36)
            .map(|i| {
                (
                    MB_ADDR_INCR_TABLE[i][0] as u16,
                    MB_ADDR_INCR_TABLE[i][1],
                    i as i16,
                )
            })
            .collect();
        let mb_pat_codes: Vec<_> = (0..64)
            .map(|i| (MB_PAT_TABLE[i][0] as u16, MB_PAT_TABLE[i][1], i as i16))
            .collect();
        let ptype_codes: Vec<_> = (0..7)
            .map(|i| {
                (
                    TABLE_MB_PTYPE[i][0] as u16,
                    TABLE_MB_PTYPE[i][1],
                    PTYPE_TO_MB[i] as i16,
                )
            })
            .collect();
        let btype_codes: Vec<_> = (0..11)
            .map(|i| {
                (
                    TABLE_MB_BTYPE[i][0] as u16,
                    TABLE_MB_BTYPE[i][1],
                    BTYPE_TO_MB[i] as i16,
                )
            })
            .collect();
        let mpeg1_rl_codes: Vec<_> = (0..MPEG12_RL_NB_ELEMS + 2)
            .map(|i| (MPEG1_VLC_TABLE[i][0], MPEG1_VLC_TABLE[i][1] as u8, i as i16))
            .collect();
        let mpeg2_rl_codes: Vec<_> = (0..MPEG12_RL_NB_ELEMS + 2)
            .map(|i| (MPEG2_VLC_TABLE[i][0], MPEG2_VLC_TABLE[i][1] as u8, i as i16))
            .collect();

        Mpeg12Vlcs {
            dc_lum: VlcTable::build(9, &dc_lum_codes),
            dc_chroma: VlcTable::build(9, &dc_chroma_codes),
            mv: VlcTable::build(8, &mv_codes),
            mbincr: VlcTable::build(9, &mbincr_codes),
            mb_pat: VlcTable::build(9, &mb_pat_codes),
            mb_ptype: VlcTable::build(6, &ptype_codes),
            mb_btype: VlcTable::build(6, &btype_codes),
            mpeg1_rl: VlcTable::build(9, &mpeg1_rl_codes),
            mpeg2_rl: VlcTable::build(9, &mpeg2_rl_codes),
        }
    })
}

// ---------------------------------------------------------------------------
// Bit-exact ff_simple_idct (simple_idct_template.c, BIT_DEPTH=8) + NEON/SSE2
// ---------------------------------------------------------------------------

const W1: i32 = 22725;
const W2: i32 = 21407;
const W3: i32 = 19266;
const W4: i32 = 16383;
const W5: i32 = 12873;
const W6: i32 = 8867;
const W7: i32 = 4520;
const ROW_SHIFT: i32 = 11;
const COL_SHIFT: i32 = 20;
const DC_SHIFT: i32 = 3;
const COL_ROUND_PRE: i32 = (1 << (COL_SHIFT - 1)) / W4; // 32

#[inline]
fn simple_idct_row_scalar(row: &mut [i16; 8]) {
    if row[1] == 0
        && row[2] == 0
        && row[3] == 0
        && row[4] == 0
        && row[5] == 0
        && row[6] == 0
        && row[7] == 0
    {
        let dc = row[0].wrapping_shl(DC_SHIFT as u32);
        *row = [dc; 8];
        return;
    }

    let r0 = row[0] as i32;
    let r1 = row[1] as i32;
    let r2 = row[2] as i32;
    let r3 = row[3] as i32;
    let r4 = row[4] as i32;
    let r5 = row[5] as i32;
    let r6 = row[6] as i32;
    let r7 = row[7] as i32;

    let mut a0 = W4.wrapping_mul(r0).wrapping_add(1 << (ROW_SHIFT - 1));
    let mut a1 = a0;
    let mut a2 = a0;
    let mut a3 = a0;

    a0 = a0.wrapping_add(W2.wrapping_mul(r2));
    a1 = a1.wrapping_add(W6.wrapping_mul(r2));
    a2 = a2.wrapping_sub(W6.wrapping_mul(r2));
    a3 = a3.wrapping_sub(W2.wrapping_mul(r2));

    let mut b0 = W1.wrapping_mul(r1).wrapping_add(W3.wrapping_mul(r3));
    let mut b1 = W3.wrapping_mul(r1).wrapping_sub(W7.wrapping_mul(r3));
    let mut b2 = W5.wrapping_mul(r1).wrapping_sub(W1.wrapping_mul(r3));
    let mut b3 = W7.wrapping_mul(r1).wrapping_sub(W5.wrapping_mul(r3));

    if (r4 | r5 | r6 | r7) != 0 {
        a0 = a0
            .wrapping_add(W4.wrapping_mul(r4))
            .wrapping_add(W6.wrapping_mul(r6));
        a1 = a1
            .wrapping_sub(W4.wrapping_mul(r4))
            .wrapping_sub(W2.wrapping_mul(r6));
        a2 = a2
            .wrapping_sub(W4.wrapping_mul(r4))
            .wrapping_add(W2.wrapping_mul(r6));
        a3 = a3
            .wrapping_add(W4.wrapping_mul(r4))
            .wrapping_sub(W6.wrapping_mul(r6));

        b0 = b0
            .wrapping_add(W5.wrapping_mul(r5))
            .wrapping_add(W7.wrapping_mul(r7));
        b1 = b1
            .wrapping_sub(W1.wrapping_mul(r5))
            .wrapping_sub(W5.wrapping_mul(r7));
        b2 = b2
            .wrapping_add(W7.wrapping_mul(r5))
            .wrapping_add(W3.wrapping_mul(r7));
        b3 = b3
            .wrapping_add(W3.wrapping_mul(r5))
            .wrapping_sub(W1.wrapping_mul(r7));
    }

    row[0] = (a0.wrapping_add(b0) >> ROW_SHIFT) as i16;
    row[7] = (a0.wrapping_sub(b0) >> ROW_SHIFT) as i16;
    row[1] = (a1.wrapping_add(b1) >> ROW_SHIFT) as i16;
    row[6] = (a1.wrapping_sub(b1) >> ROW_SHIFT) as i16;
    row[2] = (a2.wrapping_add(b2) >> ROW_SHIFT) as i16;
    row[5] = (a2.wrapping_sub(b2) >> ROW_SHIFT) as i16;
    row[3] = (a3.wrapping_add(b3) >> ROW_SHIFT) as i16;
    row[4] = (a3.wrapping_sub(b3) >> ROW_SHIFT) as i16;
}

#[inline]
fn simple_idct_cols_scalar(block: &[i16; 64], out: &mut [[i32; 8]; 8]) {
    for c in 0..8 {
        let c0 = block[c] as i32;
        let c1 = block[8 + c] as i32;
        let c2 = block[16 + c] as i32;
        let c3 = block[24 + c] as i32;
        let c4 = block[32 + c] as i32;
        let c5 = block[40 + c] as i32;
        let c6 = block[48 + c] as i32;
        let c7 = block[56 + c] as i32;

        let mut a0 = W4.wrapping_mul(c0.wrapping_add(COL_ROUND_PRE));
        let mut a1 = a0;
        let mut a2 = a0;
        let mut a3 = a0;

        a0 = a0.wrapping_add(W2.wrapping_mul(c2));
        a1 = a1.wrapping_add(W6.wrapping_mul(c2));
        a2 = a2.wrapping_sub(W6.wrapping_mul(c2));
        a3 = a3.wrapping_sub(W2.wrapping_mul(c2));

        let mut b0 = W1.wrapping_mul(c1).wrapping_add(W3.wrapping_mul(c3));
        let mut b1 = W3.wrapping_mul(c1).wrapping_sub(W7.wrapping_mul(c3));
        let mut b2 = W5.wrapping_mul(c1).wrapping_sub(W1.wrapping_mul(c3));
        let mut b3 = W7.wrapping_mul(c1).wrapping_sub(W5.wrapping_mul(c3));

        if c4 != 0 {
            a0 = a0.wrapping_add(W4.wrapping_mul(c4));
            a1 = a1.wrapping_sub(W4.wrapping_mul(c4));
            a2 = a2.wrapping_sub(W4.wrapping_mul(c4));
            a3 = a3.wrapping_add(W4.wrapping_mul(c4));
        }
        if c5 != 0 {
            b0 = b0.wrapping_add(W5.wrapping_mul(c5));
            b1 = b1.wrapping_sub(W1.wrapping_mul(c5));
            b2 = b2.wrapping_add(W7.wrapping_mul(c5));
            b3 = b3.wrapping_add(W3.wrapping_mul(c5));
        }
        if c6 != 0 {
            a0 = a0.wrapping_add(W6.wrapping_mul(c6));
            a1 = a1.wrapping_sub(W2.wrapping_mul(c6));
            a2 = a2.wrapping_add(W2.wrapping_mul(c6));
            a3 = a3.wrapping_sub(W6.wrapping_mul(c6));
        }
        if c7 != 0 {
            b0 = b0.wrapping_add(W7.wrapping_mul(c7));
            b1 = b1.wrapping_sub(W5.wrapping_mul(c7));
            b2 = b2.wrapping_add(W3.wrapping_mul(c7));
            b3 = b3.wrapping_sub(W1.wrapping_mul(c7));
        }

        out[0][c] = a0.wrapping_add(b0) >> COL_SHIFT;
        out[1][c] = a1.wrapping_add(b1) >> COL_SHIFT;
        out[2][c] = a2.wrapping_add(b2) >> COL_SHIFT;
        out[3][c] = a3.wrapping_add(b3) >> COL_SHIFT;
        out[4][c] = a3.wrapping_sub(b3) >> COL_SHIFT;
        out[5][c] = a2.wrapping_sub(b2) >> COL_SHIFT;
        out[6][c] = a1.wrapping_sub(b1) >> COL_SHIFT;
        out[7][c] = a0.wrapping_sub(b0) >> COL_SHIFT;
    }
}

/// NEON 4-column-at-a-time pass (bit-exact with `simple_idct_cols_scalar`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn simple_idct_cols_neon(block: &[i16; 64], out: &mut [[i32; 8]; 8]) {
    use std::arch::aarch64::*;
    let w1 = vdupq_n_s32(W1);
    let w2 = vdupq_n_s32(W2);
    let w3 = vdupq_n_s32(W3);
    let w4 = vdupq_n_s32(W4);
    let w5 = vdupq_n_s32(W5);
    let w6 = vdupq_n_s32(W6);
    let w7 = vdupq_n_s32(W7);
    let pre = vdupq_n_s32(COL_ROUND_PRE);

    for half in [0usize, 4usize] {
        let load = |r: usize| -> int32x4_t {
            // SAFETY: r*8 + half + 4 <= 64
            let v16 = unsafe { vld1_s16(block.as_ptr().add(r * 8 + half)) };
            vmovl_s16(v16)
        };
        let c0 = load(0);
        let c1 = load(1);
        let c2 = load(2);
        let c3 = load(3);
        let c4 = load(4);
        let c5 = load(5);
        let c6 = load(6);
        let c7 = load(7);

        let base = vmulq_s32(w4, vaddq_s32(c0, pre));
        let mut a0 = vmlaq_s32(base, w2, c2);
        let mut a1 = vmlaq_s32(base, w6, c2);
        let mut a2 = vmlsq_s32(base, w6, c2);
        let mut a3 = vmlsq_s32(base, w2, c2);

        let mut b0 = vmlaq_s32(vmulq_s32(w1, c1), w3, c3);
        let mut b1 = vmlsq_s32(vmulq_s32(w3, c1), w7, c3);
        let mut b2 = vmlsq_s32(vmulq_s32(w5, c1), w1, c3);
        let mut b3 = vmlsq_s32(vmulq_s32(w7, c1), w5, c3);

        let w4c4 = vmulq_s32(w4, c4);
        a0 = vaddq_s32(a0, w4c4);
        a1 = vsubq_s32(a1, w4c4);
        a2 = vsubq_s32(a2, w4c4);
        a3 = vaddq_s32(a3, w4c4);

        b0 = vmlaq_s32(b0, w5, c5);
        b1 = vmlsq_s32(b1, w1, c5);
        b2 = vmlaq_s32(b2, w7, c5);
        b3 = vmlaq_s32(b3, w3, c5);

        let w6c6 = vmulq_s32(w6, c6);
        let w2c6 = vmulq_s32(w2, c6);
        a0 = vaddq_s32(a0, w6c6);
        a1 = vsubq_s32(a1, w2c6);
        a2 = vaddq_s32(a2, w2c6);
        a3 = vsubq_s32(a3, w6c6);

        b0 = vmlaq_s32(b0, w7, c7);
        b1 = vmlsq_s32(b1, w5, c7);
        b2 = vmlaq_s32(b2, w3, c7);
        b3 = vmlsq_s32(b3, w1, c7);

        let store = |r: usize, v: int32x4_t, out: &mut [[i32; 8]; 8]| {
            let shifted = vshrq_n_s32::<20>(v);
            // SAFETY: half + 4 <= 8
            unsafe { vst1q_s32(out[r].as_mut_ptr().add(half), shifted) };
        };
        store(0, vaddq_s32(a0, b0), out);
        store(1, vaddq_s32(a1, b1), out);
        store(2, vaddq_s32(a2, b2), out);
        store(3, vaddq_s32(a3, b3), out);
        store(4, vsubq_s32(a3, b3), out);
        store(5, vsubq_s32(a2, b2), out);
        store(6, vsubq_s32(a1, b1), out);
        store(7, vsubq_s32(a0, b0), out);
    }
}

/// SSE2 4-column-at-a-time pass (bit-exact with `simple_idct_cols_scalar`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn simple_idct_cols_sse2(block: &[i16; 64], out: &mut [[i32; 8]; 8]) {
    use std::arch::x86_64::*;

    #[target_feature(enable = "sse2")]
    #[inline]
    unsafe fn mul_w(v16: __m128i, w: i16) -> __m128i {
        // 16-bit x 16-bit -> 32-bit exact signed multiply via mullo + mulhi
        let wv = _mm_set1_epi16(w);
        let lo = _mm_mullo_epi16(v16, wv);
        let hi = _mm_mulhi_epi16(v16, wv);
        _mm_unpacklo_epi16(lo, hi)
    }

    for half in [0usize, 4usize] {
        let load16 = |r: usize| -> __m128i {
            // SAFETY: r*8 + half + 4 <= 64
            unsafe { _mm_loadl_epi64(block.as_ptr().add(r * 8 + half) as *const __m128i) }
        };
        let c0 = load16(0);
        let c1 = load16(1);
        let c2 = load16(2);
        let c3 = load16(3);
        let c4 = load16(4);
        let c5 = load16(5);
        let c6 = load16(6);
        let c7 = load16(7);

        // base = W4 * (c0 + 32) in 32-bit to avoid 16-bit overflow if c0 near +-32768
        let c0_w4 = unsafe { mul_w(c0, W4 as i16) };
        let base = _mm_add_epi32(c0_w4, _mm_set1_epi32(W4 * COL_ROUND_PRE));

        let w2c2 = unsafe { mul_w(c2, W2 as i16) };
        let w6c2 = unsafe { mul_w(c2, W6 as i16) };
        let mut a0 = _mm_add_epi32(base, w2c2);
        let mut a1 = _mm_add_epi32(base, w6c2);
        let mut a2 = _mm_sub_epi32(base, w6c2);
        let mut a3 = _mm_sub_epi32(base, w2c2);

        let mut b0 = _mm_add_epi32(unsafe { mul_w(c1, W1 as i16) }, unsafe {
            mul_w(c3, W3 as i16)
        });
        let mut b1 = _mm_sub_epi32(unsafe { mul_w(c1, W3 as i16) }, unsafe {
            mul_w(c3, W7 as i16)
        });
        let mut b2 = _mm_sub_epi32(unsafe { mul_w(c1, W5 as i16) }, unsafe {
            mul_w(c3, W1 as i16)
        });
        let mut b3 = _mm_sub_epi32(unsafe { mul_w(c1, W7 as i16) }, unsafe {
            mul_w(c3, W5 as i16)
        });

        let w4c4 = unsafe { mul_w(c4, W4 as i16) };
        a0 = _mm_add_epi32(a0, w4c4);
        a1 = _mm_sub_epi32(a1, w4c4);
        a2 = _mm_sub_epi32(a2, w4c4);
        a3 = _mm_add_epi32(a3, w4c4);

        b0 = _mm_add_epi32(b0, unsafe { mul_w(c5, W5 as i16) });
        b1 = _mm_sub_epi32(b1, unsafe { mul_w(c5, W1 as i16) });
        b2 = _mm_add_epi32(b2, unsafe { mul_w(c5, W7 as i16) });
        b3 = _mm_add_epi32(b3, unsafe { mul_w(c5, W3 as i16) });

        let w6c6 = unsafe { mul_w(c6, W6 as i16) };
        let w2c6 = unsafe { mul_w(c6, W2 as i16) };
        a0 = _mm_add_epi32(a0, w6c6);
        a1 = _mm_sub_epi32(a1, w2c6);
        a2 = _mm_add_epi32(a2, w2c6);
        a3 = _mm_sub_epi32(a3, w6c6);

        b0 = _mm_add_epi32(b0, unsafe { mul_w(c7, W7 as i16) });
        b1 = _mm_sub_epi32(b1, unsafe { mul_w(c7, W5 as i16) });
        b2 = _mm_add_epi32(b2, unsafe { mul_w(c7, W3 as i16) });
        b3 = _mm_sub_epi32(b3, unsafe { mul_w(c7, W1 as i16) });

        let store = |r: usize, v: __m128i, out: &mut [[i32; 8]; 8]| {
            let shifted = _mm_srai_epi32(v, COL_SHIFT);
            // SAFETY: half + 4 <= 8
            unsafe { _mm_storeu_si128(out[r].as_mut_ptr().add(half) as *mut __m128i, shifted) };
        };
        store(0, _mm_add_epi32(a0, b0), out);
        store(1, _mm_add_epi32(a1, b1), out);
        store(2, _mm_add_epi32(a2, b2), out);
        store(3, _mm_add_epi32(a3, b3), out);
        store(4, _mm_sub_epi32(a3, b3), out);
        store(5, _mm_sub_epi32(a2, b2), out);
        store(6, _mm_sub_epi32(a1, b1), out);
        store(7, _mm_sub_epi32(a0, b0), out);
    }
}

fn simple_idct_2d(block: &mut [i16; 64], out: &mut [[i32; 8]; 8]) {
    for r in 0..8 {
        let mut row = [0i16; 8];
        row.copy_from_slice(&block[r * 8..(r + 1) * 8]);
        simple_idct_row_scalar(&mut row);
        block[r * 8..(r + 1) * 8].copy_from_slice(&row);
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on aarch64.
        unsafe { simple_idct_cols_neon(block, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: SSE2 is mandatory on x86_64.
        unsafe { simple_idct_cols_sse2(block, out) };
        return;
    }
    #[allow(unreachable_code)]
    simple_idct_cols_scalar(block, out);
}

pub(crate) fn simple_idct_put(dst: &mut [u8], stride: usize, block: &mut [i16; 64]) {
    let mut out = [[0i32; 8]; 8];
    simple_idct_2d(block, &mut out);
    for r in 0..8 {
        let row = &mut dst[r * stride..r * stride + 8];
        for c in 0..8 {
            row[c] = out[r][c].clamp(0, 255) as u8;
        }
    }
}

fn simple_idct_add(dst: &mut [u8], stride: usize, block: &mut [i16; 64]) {
    let mut out = [[0i32; 8]; 8];
    simple_idct_2d(block, &mut out);
    for r in 0..8 {
        let row = &mut dst[r * stride..r * stride + 8];
        for c in 0..8 {
            row[c] = (row[c] as i32 + out[r][c]).clamp(0, 255) as u8;
        }
    }
}

// ---------------------------------------------------------------------------
// Half-pel motion compensation (mpegvideo_motion.c / hpeldsp) + NEON/SSE2
// ---------------------------------------------------------------------------

#[inline]
fn sample_clamped(src: &[u8], src_stride: usize, plane_w: i32, plane_h: i32, x: i32, y: i32) -> u8 {
    let cx = x.clamp(0, plane_w - 1) as usize;
    let cy = y.clamp(0, plane_h - 1) as usize;
    src[cy * src_stride + cx]
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn mc_hpel_row_neon(
    dst: *mut u8,
    src0: *const u8,
    src1: *const u8,
    w: usize,
    dxy: u8,
    avg: bool,
) {
    use std::arch::aarch64::*;
    if w == 16 {
        let p = match dxy {
            0 => unsafe { vld1q_u8(src0) },
            1 => {
                let a = unsafe { vld1q_u8(src0) };
                let b = unsafe { vld1q_u8(src0.add(1)) };
                vrhaddq_u8(a, b)
            }
            2 => {
                let a = unsafe { vld1q_u8(src0) };
                let c = unsafe { vld1q_u8(src1) };
                vrhaddq_u8(a, c)
            }
            _ => {
                let a = unsafe { vld1q_u8(src0) };
                let b = unsafe { vld1q_u8(src0.add(1)) };
                let c = unsafe { vld1q_u8(src1) };
                let d = unsafe { vld1q_u8(src1.add(1)) };
                let lo = vaddq_u16(
                    vaddl_u8(vget_low_u8(a), vget_low_u8(b)),
                    vaddl_u8(vget_low_u8(c), vget_low_u8(d)),
                );
                let hi = vaddq_u16(
                    vaddl_u8(vget_high_u8(a), vget_high_u8(b)),
                    vaddl_u8(vget_high_u8(c), vget_high_u8(d)),
                );
                vcombine_u8(vrshrn_n_u16::<2>(lo), vrshrn_n_u16::<2>(hi))
            }
        };
        let res = if avg {
            vrhaddq_u8(unsafe { vld1q_u8(dst) }, p)
        } else {
            p
        };
        unsafe { vst1q_u8(dst, res) };
    } else {
        let p = match dxy {
            0 => unsafe { vld1_u8(src0) },
            1 => {
                let a = unsafe { vld1_u8(src0) };
                let b = unsafe { vld1_u8(src0.add(1)) };
                vrhadd_u8(a, b)
            }
            2 => {
                let a = unsafe { vld1_u8(src0) };
                let c = unsafe { vld1_u8(src1) };
                vrhadd_u8(a, c)
            }
            _ => {
                let a = unsafe { vld1_u8(src0) };
                let b = unsafe { vld1_u8(src0.add(1)) };
                let c = unsafe { vld1_u8(src1) };
                let d = unsafe { vld1_u8(src1.add(1)) };
                let sum = vaddq_u16(vaddl_u8(a, b), vaddl_u8(c, d));
                vrshrn_n_u16::<2>(sum)
            }
        };
        let res = if avg {
            vrhadd_u8(unsafe { vld1_u8(dst) }, p)
        } else {
            p
        };
        unsafe { vst1_u8(dst, res) };
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn mc_hpel_row_sse2(
    dst: *mut u8,
    src0: *const u8,
    src1: *const u8,
    w: usize,
    dxy: u8,
    avg: bool,
) {
    use std::arch::x86_64::*;
    let zero = _mm_setzero_si128();
    let two = _mm_set1_epi16(2);
    if w == 16 {
        let p = match dxy {
            0 => unsafe { _mm_loadu_si128(src0 as *const __m128i) },
            1 => {
                let a = unsafe { _mm_loadu_si128(src0 as *const __m128i) };
                let b = unsafe { _mm_loadu_si128(src0.add(1) as *const __m128i) };
                _mm_avg_epu8(a, b)
            }
            2 => {
                let a = unsafe { _mm_loadu_si128(src0 as *const __m128i) };
                let c = unsafe { _mm_loadu_si128(src1 as *const __m128i) };
                _mm_avg_epu8(a, c)
            }
            _ => {
                let a = unsafe { _mm_loadu_si128(src0 as *const __m128i) };
                let b = unsafe { _mm_loadu_si128(src0.add(1) as *const __m128i) };
                let c = unsafe { _mm_loadu_si128(src1 as *const __m128i) };
                let d = unsafe { _mm_loadu_si128(src1.add(1) as *const __m128i) };
                let alo = _mm_unpacklo_epi8(a, zero);
                let blo = _mm_unpacklo_epi8(b, zero);
                let clo = _mm_unpacklo_epi8(c, zero);
                let dlo = _mm_unpacklo_epi8(d, zero);
                let lo = _mm_srli_epi16(
                    _mm_add_epi16(
                        _mm_add_epi16(_mm_add_epi16(alo, blo), _mm_add_epi16(clo, dlo)),
                        two,
                    ),
                    2,
                );
                let ahi = _mm_unpackhi_epi8(a, zero);
                let bhi = _mm_unpackhi_epi8(b, zero);
                let chi = _mm_unpackhi_epi8(c, zero);
                let dhi = _mm_unpackhi_epi8(d, zero);
                let hi = _mm_srli_epi16(
                    _mm_add_epi16(
                        _mm_add_epi16(_mm_add_epi16(ahi, bhi), _mm_add_epi16(chi, dhi)),
                        two,
                    ),
                    2,
                );
                _mm_packus_epi16(lo, hi)
            }
        };
        let res = if avg {
            _mm_avg_epu8(unsafe { _mm_loadu_si128(dst as *const __m128i) }, p)
        } else {
            p
        };
        unsafe { _mm_storeu_si128(dst as *mut __m128i, res) };
    } else {
        let p = match dxy {
            0 => unsafe { _mm_loadl_epi64(src0 as *const __m128i) },
            1 => {
                let a = unsafe { _mm_loadl_epi64(src0 as *const __m128i) };
                let b = unsafe { _mm_loadl_epi64(src0.add(1) as *const __m128i) };
                _mm_avg_epu8(a, b)
            }
            2 => {
                let a = unsafe { _mm_loadl_epi64(src0 as *const __m128i) };
                let c = unsafe { _mm_loadl_epi64(src1 as *const __m128i) };
                _mm_avg_epu8(a, c)
            }
            _ => {
                let a = _mm_unpacklo_epi8(unsafe { _mm_loadl_epi64(src0 as *const __m128i) }, zero);
                let b = _mm_unpacklo_epi8(
                    unsafe { _mm_loadl_epi64(src0.add(1) as *const __m128i) },
                    zero,
                );
                let c = _mm_unpacklo_epi8(unsafe { _mm_loadl_epi64(src1 as *const __m128i) }, zero);
                let d = _mm_unpacklo_epi8(
                    unsafe { _mm_loadl_epi64(src1.add(1) as *const __m128i) },
                    zero,
                );
                let sum = _mm_srli_epi16(
                    _mm_add_epi16(_mm_add_epi16(_mm_add_epi16(a, b), _mm_add_epi16(c, d)), two),
                    2,
                );
                _mm_packus_epi16(sum, sum)
            }
        };
        let res = if avg {
            _mm_avg_epu8(unsafe { _mm_loadl_epi64(dst as *const __m128i) }, p)
        } else {
            p
        };
        unsafe { _mm_storel_epi64(dst as *mut __m128i, res) };
    }
}

fn mc_hpel_plane(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_base_off: usize,
    src_stride: usize,
    plane_w: i32,
    plane_h: i32,
    src_x: i32,
    src_y: i32,
    dxy: u8,
    w: usize,
    h: usize,
    avg: bool,
) {
    let extra_x = (dxy & 1) as i32;
    let extra_y = ((dxy >> 1) & 1) as i32;

    // Fast SIMD path when strictly in-bounds
    if src_x >= 0
        && src_y >= 0
        && src_x + w as i32 + extra_x <= plane_w
        && src_y + h as i32 + extra_y <= plane_h
    {
        let sx = src_x as usize;
        let sy = src_y as usize;
        for row in 0..h {
            let d_idx = dst_off + row * dst_stride;
            let s0_idx = src_base_off + (sy + row) * src_stride + sx;
            let s1_idx = if extra_y != 0 {
                s0_idx + src_stride
            } else {
                s0_idx
            };

            #[cfg(target_arch = "aarch64")]
            if w == 16 || w == 8 {
                // SAFETY: bounds verified above.
                unsafe {
                    mc_hpel_row_neon(
                        dst.as_mut_ptr().add(d_idx),
                        src.as_ptr().add(s0_idx),
                        src.as_ptr().add(s1_idx),
                        w,
                        dxy,
                        avg,
                    );
                }
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if w == 16 || w == 8 {
                // SAFETY: bounds verified above.
                unsafe {
                    mc_hpel_row_sse2(
                        dst.as_mut_ptr().add(d_idx),
                        src.as_ptr().add(s0_idx),
                        src.as_ptr().add(s1_idx),
                        w,
                        dxy,
                        avg,
                    );
                }
                continue;
            }

            for col in 0..w {
                let p = match dxy {
                    0 => src[s0_idx + col],
                    1 => ((src[s0_idx + col] as u16 + src[s0_idx + col + 1] as u16 + 1) >> 1) as u8,
                    2 => ((src[s0_idx + col] as u16 + src[s1_idx + col] as u16 + 1) >> 1) as u8,
                    _ => {
                        ((src[s0_idx + col] as u16
                            + src[s0_idx + col + 1] as u16
                            + src[s1_idx + col] as u16
                            + src[s1_idx + col + 1] as u16
                            + 2)
                            >> 2) as u8
                    }
                };
                if avg {
                    dst[d_idx + col] = ((dst[d_idx + col] as u16 + p as u16 + 1) >> 1) as u8;
                } else {
                    dst[d_idx + col] = p;
                }
            }
        }
        return;
    }

    // Edge-clamped fallback
    let src_view = &src[src_base_off..];
    for row in 0..h {
        let d_idx = dst_off + row * dst_stride;
        let ry = src_y + row as i32;
        for col in 0..w {
            let rx = src_x + col as i32;
            let p = match dxy {
                0 => sample_clamped(src_view, src_stride, plane_w, plane_h, rx, ry),
                1 => {
                    let a = sample_clamped(src_view, src_stride, plane_w, plane_h, rx, ry) as u16;
                    let b =
                        sample_clamped(src_view, src_stride, plane_w, plane_h, rx + 1, ry) as u16;
                    ((a + b + 1) >> 1) as u8
                }
                2 => {
                    let a = sample_clamped(src_view, src_stride, plane_w, plane_h, rx, ry) as u16;
                    let c =
                        sample_clamped(src_view, src_stride, plane_w, plane_h, rx, ry + 1) as u16;
                    ((a + c + 1) >> 1) as u8
                }
                _ => {
                    let a = sample_clamped(src_view, src_stride, plane_w, plane_h, rx, ry) as u16;
                    let b =
                        sample_clamped(src_view, src_stride, plane_w, plane_h, rx + 1, ry) as u16;
                    let c =
                        sample_clamped(src_view, src_stride, plane_w, plane_h, rx, ry + 1) as u16;
                    let d = sample_clamped(src_view, src_stride, plane_w, plane_h, rx + 1, ry + 1)
                        as u16;
                    ((a + b + c + d + 2) >> 2) as u8
                }
            };
            if avg {
                dst[d_idx + col] = ((dst[d_idx + col] as u16 + p as u16 + 1) >> 1) as u8;
            } else {
                dst[d_idx + col] = p;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Picture storage (aligned to macroblock grid for safe MC + IDCT writes)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct MpegPic {
    width: usize,
    height: usize,
    mb_height: usize,
    chroma_x_shift: usize,
    chroma_y_shift: usize,
    y: Vec<u8>,
    cb: Vec<u8>,
    cr: Vec<u8>,
    stride_y: usize,
    stride_c: usize,
    pts: i64,
    pict_type: u8,
}

impl MpegPic {
    fn alloc(width: usize, height: usize, chroma_format: u8, pts: i64, pict_type: u8) -> Self {
        let mb_width = width.div_ceil(16);
        let mb_height = height.div_ceil(16);
        let (cx, cy) = match chroma_format {
            CHROMA_422 => (1, 0),
            CHROMA_444 => (0, 0),
            _ => (1, 1),
        };
        let stride_y = mb_width * 16;
        let stride_c = stride_y >> cx;
        let h_y = mb_height * 16;
        let h_c = h_y >> cy;
        Self {
            width,
            height,
            mb_height,
            chroma_x_shift: cx,
            chroma_y_shift: cy,
            y: vec![128u8; stride_y * h_y],
            cb: vec![128u8; stride_c * h_c],
            cr: vec![128u8; stride_c * h_c],
            stride_y,
            stride_c,
            pts,
            pict_type,
        }
    }

    fn to_frame(&self, pix_fmt: PixelFormat) -> Result<Frame> {
        let mut f = Frame::alloc(pix_fmt, self.width as u32, self.height as u32)?;
        f.pts = self.pts;
        f.color_range = ColorRange::Mpeg;
        let cw = self.width.div_ceil(1 << self.chroma_x_shift);
        let ch = self.height.div_ceil(1 << self.chroma_y_shift);

        {
            let p = &mut f.planes[0];
            let ls = p.linesize;
            let dst = p.data_mut();
            for row in 0..self.height {
                dst[row * ls..row * ls + self.width].copy_from_slice(
                    &self.y[row * self.stride_y..row * self.stride_y + self.width],
                );
            }
        }
        {
            let p = &mut f.planes[1];
            let ls = p.linesize;
            let dst = p.data_mut();
            for row in 0..ch {
                dst[row * ls..row * ls + cw]
                    .copy_from_slice(&self.cb[row * self.stride_c..row * self.stride_c + cw]);
            }
        }
        {
            let p = &mut f.planes[2];
            let ls = p.linesize;
            let dst = p.data_mut();
            for row in 0..ch {
                dst[row * ls..row * ls + cw]
                    .copy_from_slice(&self.cr[row * self.stride_c..row * self.stride_c + cw]);
            }
        }
        Ok(f)
    }
}

// ---------------------------------------------------------------------------
// Sequence header probe (used by raw mpegvideo demuxer)
// ---------------------------------------------------------------------------

/// Probe an MPEG-1/2 elementary stream for `(width, height, fps, pix_fmt, is_mpeg2)`.
pub fn probe_seq_info(buf: &[u8]) -> Option<(u32, u32, Rational, PixelFormat, bool)> {
    let mut i = 0usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut fps = Rational::new(25, 1);
    let mut chroma_format = CHROMA_420;
    let mut is_mpeg2 = false;
    let mut found_seq = false;

    while i + 4 < buf.len() {
        if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 {
            let code = buf[i + 3];
            let payload = &buf[i + 4..];
            if code == SEQ_START_CODE && payload.len() >= 8 {
                let mut br = BitReader::new(payload);
                width = br.read_bits(12);
                height = br.read_bits(12);
                let _aspect = br.read_bits(4);
                let fr_idx = br.read_bits(4) as usize;
                let (num, den) = FRAME_RATE_TAB.get(fr_idx).copied().unwrap_or((25, 1));
                fps = if num > 0 {
                    Rational::new(num, den)
                } else {
                    Rational::new(25, 1)
                };
                found_seq = width > 0 && height > 0;
            } else if code == EXT_START_CODE && found_seq && payload.len() >= 6 {
                let mut br = BitReader::new(payload);
                let ext_id = br.read_bits(4);
                if ext_id == 1 {
                    is_mpeg2 = true;
                    br.skip_bits(8); // profile & level
                    let _prog_seq = br.read_bit();
                    chroma_format = br.read_bits(2) as u8;
                    if chroma_format == 0 {
                        chroma_format = CHROMA_420;
                    }
                    let w_ext = br.read_bits(2);
                    let h_ext = br.read_bits(2);
                    width |= w_ext << 12;
                    height |= h_ext << 12;
                    br.skip_bits(12 + 1 + 8 + 1); // bitrate_ext, marker, vbv, low_delay
                    let fr_n = br.read_bits(2) as i32 + 1;
                    let fr_d = br.read_bits(5) as i32 + 1;
                    fps = Rational::reduce(
                        fps.num as i64 * fr_n as i64,
                        fps.den as i64 * fr_d as i64,
                        1 << 30,
                    )
                    .0;
                    break;
                }
            } else if code == PICTURE_START_CODE && found_seq {
                break;
            }
            i += 4;
        } else {
            i += 1;
        }
    }

    if !found_seq {
        return None;
    }
    let pix_fmt = match chroma_format {
        CHROMA_422 => PixelFormat::Yuv422p,
        CHROMA_444 => PixelFormat::Yuv444p,
        _ => PixelFormat::Yuv420p,
    };
    Some((width, height, fps, pix_fmt, is_mpeg2))
}

// ---------------------------------------------------------------------------
// Mpeg2Decoder
// ---------------------------------------------------------------------------

pub struct Mpeg2Decoder {
    params: CodecParameters,
    is_mpeg2: bool,
    width: usize,
    height: usize,
    mb_width: usize,
    mb_height: usize,
    chroma_format: u8,
    progressive_sequence: bool,
    low_delay: bool,
    seq_initialized: bool,

    // Quantization matrices (natural raster order 0..63)
    intra_matrix: [u16; 64],
    inter_matrix: [u16; 64],
    chroma_intra_matrix: [u16; 64],
    chroma_inter_matrix: [u16; 64],

    // Per-picture parameters
    pict_type: u8,
    full_pel: [bool; 2],
    f_code: [[u8; 2]; 2],
    intra_dc_precision: u8,
    picture_structure: u8,
    top_field_first: bool,
    frame_pred_frame_dct: bool,
    concealment_mv: bool,
    q_scale_type: bool,
    intra_vlc_format: bool,
    alternate_scan: bool,
    progressive_frame: bool,

    // Slice / MB working state
    qscale: i32,
    interlaced_dct: bool,
    last_dc: [i32; 3],
    last_mv: [[[i32; 2]; 2]; 2],
    mv: [[[i32; 2]; 4]; 2],
    field_select: [[u8; 2]; 2],
    mv_dir: u8,  // bit 0 = fwd, bit 1 = bwd
    mv_type: u8, // MT_FRAME, MT_FIELD, MT_DMV
    prev_mb_type: u16,
    mb_x: usize,
    mb_y: usize,

    // Reference pictures & output queue
    last_pic: Option<MpegPic>,
    next_pic: Option<MpegPic>,
    cur_pic: Option<MpegPic>,
    out_queue: VecDeque<Frame>,
    next_pts: i64,
    flushed: bool,
    eof: bool,
}

impl Default for Mpeg2Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Mpeg2Decoder {
    pub fn new() -> Self {
        let _ = vlcs();
        Self {
            params: CodecParameters::default(),
            is_mpeg2: false,
            width: 0,
            height: 0,
            mb_width: 0,
            mb_height: 0,
            chroma_format: CHROMA_420,
            progressive_sequence: true,
            low_delay: false,
            seq_initialized: false,
            intra_matrix: DEFAULT_INTRA_MATRIX,
            inter_matrix: DEFAULT_NON_INTRA_MATRIX,
            chroma_intra_matrix: DEFAULT_INTRA_MATRIX,
            chroma_inter_matrix: DEFAULT_NON_INTRA_MATRIX,
            pict_type: 0,
            full_pel: [false; 2],
            f_code: [[1; 2]; 2],
            intra_dc_precision: 0,
            picture_structure: PICT_FRAME,
            top_field_first: true,
            frame_pred_frame_dct: true,
            concealment_mv: false,
            q_scale_type: false,
            intra_vlc_format: false,
            alternate_scan: false,
            progressive_frame: true,
            qscale: 2,
            interlaced_dct: false,
            last_dc: [128; 3],
            last_mv: [[[0; 2]; 2]; 2],
            mv: [[[0; 2]; 4]; 2],
            field_select: [[0; 2]; 2],
            mv_dir: 0,
            mv_type: MT_FRAME,
            prev_mb_type: 0,
            mb_x: 0,
            mb_y: 0,
            last_pic: None,
            next_pic: None,
            cur_pic: None,
            out_queue: VecDeque::new(),
            next_pts: 0,
            flushed: false,
            eof: false,
        }
    }

    fn pix_fmt(&self) -> PixelFormat {
        match self.chroma_format {
            CHROMA_422 => PixelFormat::Yuv422p,
            CHROMA_444 => PixelFormat::Yuv444p,
            _ => PixelFormat::Yuv420p,
        }
    }

    fn load_matrix(
        br: &mut BitReader<'_>,
        mat0: &mut [u16; 64],
        mut mat1: Option<&mut [u16; 64]>,
        intra: bool,
    ) -> Result<()> {
        for i in 0..64 {
            let mut v = br.read_bits(8) as u16;
            if v == 0 {
                return Err(Error::InvalidData("MPEG-2 quant matrix entry is 0".into()));
            }
            if intra && i == 0 && v != 8 {
                v = 8;
            }
            let idx = ZIGZAG_DIRECT[i] as usize;
            mat0[idx] = v;
            if let Some(m1) = mat1.as_deref_mut() {
                m1[idx] = v;
            }
        }
        Ok(())
    }

    fn parse_seq_header(&mut self, buf: &[u8]) -> Result<()> {
        if buf.len() < 8 {
            return Err(Error::InvalidData("MPEG sequence header too short".into()));
        }
        let mut br = BitReader::new(buf);
        let w = br.read_bits(12) as usize;
        let h = br.read_bits(12) as usize;
        if w == 0 || h == 0 {
            return Err(Error::InvalidData("MPEG sequence zero dimensions".into()));
        }
        let _aspect = br.read_bits(4);
        let _fr_idx = br.read_bits(4);
        let _bitrate = br.read_bits(18);
        let _marker = br.read_bit();
        let _vbv = br.read_bits(10);
        let _constrained = br.read_bit();

        if br.read_bit() == 1 {
            let mut intra = [0u16; 64];
            let mut chroma = [0u16; 64];
            Self::load_matrix(&mut br, &mut intra, Some(&mut chroma), true)?;
            self.intra_matrix = intra;
            self.chroma_intra_matrix = chroma;
        } else {
            self.intra_matrix = DEFAULT_INTRA_MATRIX;
            self.chroma_intra_matrix = DEFAULT_INTRA_MATRIX;
        }
        if br.read_bit() == 1 {
            let mut inter = [0u16; 64];
            let mut chroma = [0u16; 64];
            Self::load_matrix(&mut br, &mut inter, Some(&mut chroma), false)?;
            self.inter_matrix = inter;
            self.chroma_inter_matrix = chroma;
        } else {
            self.inter_matrix = DEFAULT_NON_INTRA_MATRIX;
            self.chroma_inter_matrix = DEFAULT_NON_INTRA_MATRIX;
        }

        self.width = w;
        self.height = h;
        self.mb_width = w.div_ceil(16);
        self.mb_height = h.div_ceil(16);
        self.progressive_sequence = true;
        self.progressive_frame = true;
        self.picture_structure = PICT_FRAME;
        self.frame_pred_frame_dct = true;
        self.chroma_format = CHROMA_420;
        self.is_mpeg2 = false;
        self.low_delay = false;
        self.seq_initialized = true;
        Ok(())
    }

    fn parse_extension(&mut self, buf: &[u8]) -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let mut br = BitReader::new(buf);
        let ext_id = br.read_bits(4);
        match ext_id {
            1 => {
                // Sequence Extension
                br.skip_bits(1 + 3 + 4); // esc, profile, level
                self.progressive_sequence = br.read_bit() == 1;
                self.chroma_format = br.read_bits(2) as u8;
                if self.chroma_format == 0 {
                    self.chroma_format = CHROMA_420;
                }
                let w_ext = br.read_bits(2) as usize;
                let h_ext = br.read_bits(2) as usize;
                self.width = (self.width & 0xFFF) | (w_ext << 12);
                self.height = (self.height & 0xFFF) | (h_ext << 12);
                self.mb_width = self.width.div_ceil(16);
                self.mb_height = self.height.div_ceil(16);
                br.skip_bits(12 + 1 + 8); // bitrate_ext, marker, vbv_ext
                self.low_delay = br.read_bit() == 1;
                br.skip_bits(2 + 5); // frame_rate_ext_n/d
                self.is_mpeg2 = true;
            }
            3 => {
                // Quant Matrix Extension
                if br.read_bit() == 1 {
                    let mut m0 = [0u16; 64];
                    let mut m1 = [0u16; 64];
                    Self::load_matrix(&mut br, &mut m0, Some(&mut m1), true)?;
                    self.chroma_intra_matrix = m0;
                    self.intra_matrix = m1;
                }
                if br.read_bit() == 1 {
                    let mut m0 = [0u16; 64];
                    let mut m1 = [0u16; 64];
                    Self::load_matrix(&mut br, &mut m0, Some(&mut m1), false)?;
                    self.chroma_inter_matrix = m0;
                    self.inter_matrix = m1;
                }
                if br.read_bit() == 1 {
                    let mut m0 = [0u16; 64];
                    Self::load_matrix(&mut br, &mut m0, None, true)?;
                    self.chroma_intra_matrix = m0;
                }
                if br.read_bit() == 1 {
                    let mut m0 = [0u16; 64];
                    Self::load_matrix(&mut br, &mut m0, None, false)?;
                    self.chroma_inter_matrix = m0;
                }
            }
            8 => {
                // Picture Coding Extension
                self.full_pel = [false; 2];
                for dir in 0..2 {
                    for comp in 0..2 {
                        let fc = br.read_bits(4) as u8;
                        self.f_code[dir][comp] = fc.max(1);
                    }
                }
                self.intra_dc_precision = br.read_bits(2) as u8;
                self.picture_structure = br.read_bits(2) as u8;
                self.top_field_first = br.read_bit() == 1;
                self.frame_pred_frame_dct = br.read_bit() == 1;
                self.concealment_mv = br.read_bit() == 1;
                self.q_scale_type = br.read_bit() == 1;
                self.intra_vlc_format = br.read_bit() == 1;
                self.alternate_scan = br.read_bit() == 1;
                let _repeat_first = br.read_bit();
                let _chroma_420_type = br.read_bit();
                self.progressive_frame = br.read_bit() == 1;
            }
            _ => {}
        }
        Ok(())
    }

    fn parse_picture_header(&mut self, buf: &[u8]) -> Result<()> {
        if buf.len() < 4 {
            return Err(Error::InvalidData("MPEG picture header too short".into()));
        }
        let mut br = BitReader::new(buf);
        let _temp_ref = br.read_bits(10);
        let ptype = br.read_bits(3) as u8;
        if !(PICT_I..=PICT_B).contains(&ptype) {
            return Err(Error::InvalidData(format!(
                "MPEG invalid picture type {ptype}"
            )));
        }
        self.pict_type = ptype;
        let _vbv_delay = br.read_bits(16);
        if ptype == PICT_P || ptype == PICT_B {
            self.full_pel[0] = br.read_bit() == 1;
            let fc = (br.read_bits(3) as u8).max(1);
            self.f_code[0][0] = fc;
            self.f_code[0][1] = fc;
        }
        if ptype == PICT_B {
            self.full_pel[1] = br.read_bit() == 1;
            let fc = (br.read_bits(3) as u8).max(1);
            self.f_code[1][0] = fc;
            self.f_code[1][1] = fc;
        }
        // Reset MPEG-2 defaults in case this is MPEG-1 (no picture coding ext)
        if !self.is_mpeg2 {
            self.intra_dc_precision = 0;
            self.picture_structure = PICT_FRAME;
            self.frame_pred_frame_dct = true;
            self.concealment_mv = false;
            self.q_scale_type = false;
            self.intra_vlc_format = false;
            self.alternate_scan = false;
            self.progressive_frame = true;
        }
        Ok(())
    }

    fn start_picture(&mut self, pts: i64) -> Result<()> {
        if !self.seq_initialized {
            return Err(Error::InvalidData(
                "MPEG picture before sequence header".into(),
            ));
        }
        if self.picture_structure != PICT_FRAME {
            return Err(Error::Unsupported(
                "MPEG-2 separate field pictures not yet supported".into(),
            ));
        }
        let pic = MpegPic::alloc(
            self.width,
            self.height,
            self.chroma_format,
            pts,
            self.pict_type,
        );
        if self.pict_type != PICT_B {
            // Advance reference ring: previous `next_pic` becomes `last_pic`
            self.last_pic = self.next_pic.take();
        }
        self.cur_pic = Some(pic);
        Ok(())
    }

    fn finish_picture(&mut self) -> Result<()> {
        let Some(cur) = self.cur_pic.take() else {
            return Ok(());
        };
        let pix_fmt = self.pix_fmt();
        if cur.pict_type == PICT_B || self.low_delay {
            let mut f = cur.to_frame(pix_fmt)?;
            if f.pts == crate::util::NOPTS {
                f.pts = self.next_pts;
                self.next_pts += 1;
            }
            self.out_queue.push_back(f);
            if cur.pict_type != PICT_B {
                self.next_pic = Some(cur);
            }
        } else {
            // I or P frame with 1-frame reordering delay: emit `last_pic` if present
            if let Some(ref prev) = self.last_pic {
                let mut f = prev.to_frame(pix_fmt)?;
                if f.pts == crate::util::NOPTS {
                    f.pts = self.next_pts;
                    self.next_pts += 1;
                }
                self.out_queue.push_back(f);
            }
            self.next_pic = Some(cur);
        }
        Ok(())
    }

    #[inline]
    fn get_qscale(&self, br: &mut BitReader<'_>) -> i32 {
        let code = br.read_bits(5) as usize;
        if self.q_scale_type {
            NON_LINEAR_QSCALE[code]
        } else {
            (code as i32) << 1
        }
    }

    #[inline]
    fn decode_dc(&self, br: &mut BitReader<'_>, component: usize) -> Result<i32> {
        let v = vlcs();
        let code = if component == 0 {
            v.dc_lum.decode(br)
        } else {
            v.dc_chroma.decode(br)
        };
        if code < 0 {
            return Err(Error::InvalidData("MPEG invalid DC VLC".into()));
        }
        if code == 0 {
            Ok(0)
        } else {
            Ok(br.read_xbits(code as usize))
        }
    }

    #[inline]
    fn decode_motion(&self, br: &mut BitReader<'_>, fcode: u8, pred: i32) -> Result<i32> {
        let code = vlcs().mv.decode(br) as i32;
        if code == 0 {
            return Ok(pred);
        }
        if code < 0 {
            return Err(Error::InvalidData("MPEG invalid MV VLC".into()));
        }
        let sign = br.read_bit();
        let shift = (fcode.saturating_sub(1)) as usize;
        let mut val = code;
        if shift > 0 {
            val = ((val - 1) << shift) | (br.read_bits(shift) as i32);
            val += 1;
        }
        if sign != 0 {
            val = -val;
        }
        val += pred;
        let bits = 5 + shift;
        let sh = 32 - bits;
        Ok((val << sh) >> sh)
    }

    #[inline]
    fn get_dmv(br: &mut BitReader<'_>) -> i32 {
        if br.read_bit() != 0 {
            1 - ((br.read_bit() as i32) << 1)
        } else {
            0
        }
    }

    fn decode_block_intra_mpeg2(
        &mut self,
        br: &mut BitReader<'_>,
        block: &mut [i16; 64],
        n: usize,
    ) -> Result<()> {
        let scantable = if self.alternate_scan {
            &ALTERNATE_VERTICAL_SCAN
        } else {
            &ZIGZAG_DIRECT
        };
        let (component, quant_matrix) = if n < 4 {
            (0usize, &self.intra_matrix)
        } else {
            ((n & 1) + 1, &self.chroma_intra_matrix)
        };

        let diff = self.decode_dc(br, component)?;
        let dc = self.last_dc[component] + diff;
        self.last_dc[component] = dc;
        block[0] = (dc << (3 - self.intra_dc_precision)) as i16;

        let mut mismatch = (block[0] as i32) ^ 1;
        let rl_vlc = if self.intra_vlc_format {
            &vlcs().mpeg2_rl
        } else {
            &vlcs().mpeg1_rl
        };
        let qscale = self.qscale;
        let mut i = 0usize;

        loop {
            let sym = rl_vlc.decode(br);
            if sym < 0 {
                return Err(Error::InvalidData("MPEG-2 intra AC invalid VLC".into()));
            }
            let sym = sym as usize;
            if sym == MPEG12_RL_NB_ELEMS + 1 {
                // EOB
                break;
            }
            let (run, mut level) = if sym == MPEG12_RL_NB_ELEMS {
                // Escape
                let run = br.read_bits(6) as usize + 1;
                let lev = br.read_sbits(12);
                (run, lev)
            } else {
                let run = MPEG12_RUN[sym] as usize + 1;
                let lev = MPEG12_LEVEL[sym] as i32;
                let sign = br.read_bit();
                (run, if sign != 0 { -lev } else { lev })
            };
            i += run;
            if i > 63 {
                return Err(Error::InvalidData("MPEG-2 intra AC index overflow".into()));
            }
            let j = scantable[i] as usize;
            level = if level < 0 {
                -(((-level) * qscale * quant_matrix[j] as i32) >> 4)
            } else {
                (level * qscale * quant_matrix[j] as i32) >> 4
            };
            mismatch ^= level;
            block[j] = level as i16;
        }
        block[63] ^= (mismatch & 1) as i16;
        Ok(())
    }

    fn decode_block_non_intra_mpeg2(
        &self,
        br: &mut BitReader<'_>,
        block: &mut [i16; 64],
        n: usize,
    ) -> Result<()> {
        let scantable = if self.alternate_scan {
            &ALTERNATE_VERTICAL_SCAN
        } else {
            &ZIGZAG_DIRECT
        };
        let quant_matrix = if n < 4 {
            &self.inter_matrix
        } else {
            &self.chroma_inter_matrix
        };
        let qscale = self.qscale;
        let rl_vlc = &vlcs().mpeg1_rl;
        let mut mismatch = 1i32;
        let mut i: isize = -1;

        // First coefficient special rule: '1' + sign => run=0, level=±1
        if br.peek_bits(1) == 1 {
            br.skip_bits(1);
            let sign = br.read_bit();
            let mut level = (3 * qscale * quant_matrix[0] as i32) >> 5;
            if sign != 0 {
                level = -level;
            }
            block[0] = level as i16;
            mismatch ^= level;
            i = 0;
        }

        loop {
            let sym = rl_vlc.decode(br);
            if sym < 0 {
                return Err(Error::InvalidData("MPEG-2 inter AC invalid VLC".into()));
            }
            let sym = sym as usize;
            if sym == MPEG12_RL_NB_ELEMS + 1 {
                // EOB
                break;
            }
            let (run, mut level) = if sym == MPEG12_RL_NB_ELEMS {
                let run = br.read_bits(6) as isize + 1;
                let lev = br.read_sbits(12);
                (run, lev)
            } else {
                let run = MPEG12_RUN[sym] as isize + 1;
                let lev = MPEG12_LEVEL[sym] as i32;
                let sign = br.read_bit();
                (run, if sign != 0 { -lev } else { lev })
            };
            i += run;
            if i > 63 {
                return Err(Error::InvalidData("MPEG-2 inter AC index overflow".into()));
            }
            let j = scantable[i as usize] as usize;
            level = if level < 0 {
                -((((-level) * 2 + 1) * qscale * quant_matrix[j] as i32) >> 5)
            } else {
                ((level * 2 + 1) * qscale * quant_matrix[j] as i32) >> 5
            };
            mismatch ^= level;
            block[j] = level as i16;
        }
        block[63] ^= (mismatch & 1) as i16;
        Ok(())
    }

    fn decode_block_intra_mpeg1(
        &mut self,
        br: &mut BitReader<'_>,
        block: &mut [i16; 64],
        n: usize,
    ) -> Result<()> {
        let component = n.saturating_sub(3);
        let diff = self.decode_dc(br, component)?;
        let dc = self.last_dc[component] + diff;
        self.last_dc[component] = dc;
        block[0] = (dc * self.intra_matrix[0] as i32) as i16;

        let rl_vlc = &vlcs().mpeg1_rl;
        let qscale = self.qscale;
        let mut i = 0usize;

        loop {
            let sym = rl_vlc.decode(br);
            if sym < 0 {
                return Err(Error::InvalidData("MPEG-1 intra AC invalid VLC".into()));
            }
            let sym = sym as usize;
            if sym == MPEG12_RL_NB_ELEMS + 1 {
                break;
            }
            let (run, mut level) = if sym == MPEG12_RL_NB_ELEMS {
                let run = br.read_bits(6) as usize + 1;
                let mut lev = br.read_sbits(8);
                if lev == -128 {
                    lev = br.read_bits(8) as i32 - 256;
                } else if lev == 0 {
                    lev = br.read_bits(8) as i32;
                }
                (run, lev)
            } else {
                let run = MPEG12_RUN[sym] as usize + 1;
                let lev = MPEG12_LEVEL[sym] as i32;
                let sign = br.read_bit();
                (run, if sign != 0 { -lev } else { lev })
            };
            i += run;
            if i > 63 {
                return Err(Error::InvalidData("MPEG-1 intra AC index overflow".into()));
            }
            let j = ZIGZAG_DIRECT[i] as usize;
            let neg = level < 0;
            let abs_l = level.abs();
            level = (abs_l * qscale * self.intra_matrix[j] as i32) >> 4;
            level = (level - 1) | 1;
            if neg {
                level = -level;
            }
            block[j] = level as i16;
        }
        Ok(())
    }

    fn decode_block_inter_mpeg1(
        &self,
        br: &mut BitReader<'_>,
        block: &mut [i16; 64],
    ) -> Result<()> {
        let qscale = self.qscale;
        let rl_vlc = &vlcs().mpeg1_rl;
        let mut i: isize = -1;

        if br.peek_bits(1) == 1 {
            br.skip_bits(1);
            let sign = br.read_bit();
            let mut level = (3 * qscale * self.inter_matrix[0] as i32) >> 5;
            level = (level - 1) | 1;
            if sign != 0 {
                level = -level;
            }
            block[0] = level as i16;
            i = 0;
        }

        loop {
            let sym = rl_vlc.decode(br);
            if sym < 0 {
                return Err(Error::InvalidData("MPEG-1 inter AC invalid VLC".into()));
            }
            let sym = sym as usize;
            if sym == MPEG12_RL_NB_ELEMS + 1 {
                break;
            }
            let (run, mut level) = if sym == MPEG12_RL_NB_ELEMS {
                let run = br.read_bits(6) as isize + 1;
                let mut lev = br.read_sbits(8);
                if lev == -128 {
                    lev = br.read_bits(8) as i32 - 256;
                } else if lev == 0 {
                    lev = br.read_bits(8) as i32;
                }
                (run, lev)
            } else {
                let run = MPEG12_RUN[sym] as isize + 1;
                let lev = MPEG12_LEVEL[sym] as i32;
                let sign = br.read_bit();
                (run, if sign != 0 { -lev } else { lev })
            };
            i += run;
            if i > 63 {
                return Err(Error::InvalidData("MPEG-1 inter AC index overflow".into()));
            }
            let j = ZIGZAG_DIRECT[i as usize] as usize;
            let neg = level < 0;
            let abs_l = level.abs();
            level = ((abs_l * 2 + 1) * qscale * self.inter_matrix[j] as i32) >> 5;
            level = (level - 1) | 1;
            if neg {
                level = -level;
            }
            block[j] = level as i16;
        }
        Ok(())
    }

    fn apply_motion_dir(&mut self, dir: usize, avg: bool) {
        let ref_pic = if dir == 0 {
            self.last_pic.as_ref()
        } else {
            self.next_pic.as_ref()
        };
        let Some(ref_pic) = ref_pic else {
            return;
        };
        let cur = self.cur_pic.as_mut().unwrap();
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;
        let cx = cur.chroma_x_shift;
        let cy = cur.chroma_y_shift;
        let plane_w_y = cur.stride_y as i32;
        let plane_h_y = (cur.mb_height * 16) as i32;
        let plane_w_c = cur.stride_c as i32;
        let plane_h_c = ((cur.mb_height * 16) >> cy) as i32;

        if self.mv_type == MT_FRAME {
            let mx = self.mv[dir][0][0];
            let my = self.mv[dir][0][1];
            let dxy = (((my & 1) << 1) | (mx & 1)) as u8;
            let sx = (mb_x * 16) as i32 + (mx >> 1);
            let sy = (mb_y * 16) as i32 + (my >> 1);
            mc_hpel_plane(
                &mut cur.y,
                mb_y * 16 * cur.stride_y + mb_x * 16,
                cur.stride_y,
                &ref_pic.y,
                0,
                ref_pic.stride_y,
                plane_w_y,
                plane_h_y,
                sx,
                sy,
                dxy,
                16,
                16,
                avg,
            );

            // Chroma MV (mpegvideo_motion.c:130-154): truncating division by 2
            let (cmx, cmy) = (
                if cx != 0 { mx / 2 } else { mx },
                if cy != 0 { my / 2 } else { my },
            );
            let uvdxy = (((cmy & 1) << 1) | (cmx & 1)) as u8;
            let cw = 16 >> cx;
            let ch = 16 >> cy;
            let csx = (mb_x * cw) as i32 + (cmx >> 1);
            let csy = (mb_y * ch) as i32 + (cmy >> 1);
            let c_off = mb_y * ch * cur.stride_c + mb_x * cw;
            mc_hpel_plane(
                &mut cur.cb,
                c_off,
                cur.stride_c,
                &ref_pic.cb,
                0,
                ref_pic.stride_c,
                plane_w_c,
                plane_h_c,
                csx,
                csy,
                uvdxy,
                cw,
                ch,
                avg,
            );
            mc_hpel_plane(
                &mut cur.cr,
                c_off,
                cur.stride_c,
                &ref_pic.cr,
                0,
                ref_pic.stride_c,
                plane_w_c,
                plane_h_c,
                csx,
                csy,
                uvdxy,
                cw,
                ch,
                avg,
            );
        } else {
            // MT_FIELD (and MT_DMV fallback using field vectors)
            let field_h_y = plane_h_y >> 1;
            let field_h_c = plane_h_c >> 1;
            let f_stride_y = cur.stride_y * 2;
            let f_stride_c = cur.stride_c * 2;
            let cw = 16 >> cx;
            let ch = 8 >> cy;

            for field in 0..2usize {
                let (mx, my, fsel) = if self.mv_type == MT_DMV {
                    // Dual-prime: avg of same-parity (mv[0]) and opposite-parity (mv[2+field])
                    (self.mv[dir][0][0], self.mv[dir][0][1], field)
                } else {
                    (
                        self.mv[dir][field][0],
                        self.mv[dir][field][1],
                        self.field_select[dir][field] as usize,
                    )
                };
                let dxy = (((my & 1) << 1) | (mx & 1)) as u8;
                let sx = (mb_x * 16) as i32 + (mx >> 1);
                let sy = (mb_y * 8) as i32 + (my >> 1);
                let dst_y_off = (mb_y * 16 + field) * cur.stride_y + mb_x * 16;
                let src_y_off = fsel * ref_pic.stride_y;
                mc_hpel_plane(
                    &mut cur.y, dst_y_off, f_stride_y, &ref_pic.y, src_y_off, f_stride_y,
                    plane_w_y, field_h_y, sx, sy, dxy, 16, 8, avg,
                );

                let (cmx, cmy) = (
                    if cx != 0 { mx / 2 } else { mx },
                    if cy != 0 { my / 2 } else { my },
                );
                let uvdxy = (((cmy & 1) << 1) | (cmx & 1)) as u8;
                let csx = (mb_x * cw) as i32 + (cmx >> 1);
                let csy = (mb_y * ch) as i32 + (cmy >> 1);
                let dst_c_off = (mb_y * (16 >> cy) + field) * cur.stride_c + mb_x * cw;
                let src_c_off = fsel * ref_pic.stride_c;
                mc_hpel_plane(
                    &mut cur.cb,
                    dst_c_off,
                    f_stride_c,
                    &ref_pic.cb,
                    src_c_off,
                    f_stride_c,
                    plane_w_c,
                    field_h_c,
                    csx,
                    csy,
                    uvdxy,
                    cw,
                    ch,
                    avg,
                );
                mc_hpel_plane(
                    &mut cur.cr,
                    dst_c_off,
                    f_stride_c,
                    &ref_pic.cr,
                    src_c_off,
                    f_stride_c,
                    plane_w_c,
                    field_h_c,
                    csx,
                    csy,
                    uvdxy,
                    cw,
                    ch,
                    avg,
                );
            }
        }
    }

    fn reconstruct_mb(&mut self, intra: bool, blocks: &mut [[i16; 64]; 12], coded_mask: u16) {
        if !intra {
            let mut first = true;
            if self.mv_dir & 1 != 0 {
                self.apply_motion_dir(0, false);
                first = false;
            }
            if self.mv_dir & 2 != 0 {
                self.apply_motion_dir(1, !first);
            }
        }

        let cur = self.cur_pic.as_mut().unwrap();
        let mb_x = self.mb_x;
        let mb_y = self.mb_y;
        let stride_y = cur.stride_y;
        let stride_c = cur.stride_c;
        let y_idct_stride = if self.interlaced_dct {
            stride_y * 2
        } else {
            stride_y
        };
        let y_bot_off = if self.interlaced_dct {
            stride_y
        } else {
            8 * stride_y
        };
        let base_y = mb_y * 16 * stride_y + mb_x * 16;

        let luma_offs = [
            base_y,
            base_y + 8,
            base_y + y_bot_off,
            base_y + y_bot_off + 8,
        ];
        for (i, &off) in luma_offs.iter().enumerate() {
            if intra {
                simple_idct_put(&mut cur.y[off..], y_idct_stride, &mut blocks[i]);
            } else if coded_mask & (1 << i) != 0 {
                simple_idct_add(&mut cur.y[off..], y_idct_stride, &mut blocks[i]);
            }
        }

        match self.chroma_format {
            CHROMA_420 => {
                let off_c = mb_y * 8 * stride_c + mb_x * 8;
                if intra {
                    simple_idct_put(&mut cur.cb[off_c..], stride_c, &mut blocks[4]);
                    simple_idct_put(&mut cur.cr[off_c..], stride_c, &mut blocks[5]);
                } else {
                    if coded_mask & (1 << 4) != 0 {
                        simple_idct_add(&mut cur.cb[off_c..], stride_c, &mut blocks[4]);
                    }
                    if coded_mask & (1 << 5) != 0 {
                        simple_idct_add(&mut cur.cr[off_c..], stride_c, &mut blocks[5]);
                    }
                }
            }
            CHROMA_422 => {
                let c_idct_stride = if self.interlaced_dct {
                    stride_c * 2
                } else {
                    stride_c
                };
                let c_bot_off = if self.interlaced_dct {
                    stride_c
                } else {
                    8 * stride_c
                };
                let base_c = mb_y * 16 * stride_c + mb_x * 8;
                let cb_offs = [(4, base_c), (6, base_c + c_bot_off)];
                let cr_offs = [(5, base_c), (7, base_c + c_bot_off)];
                for &(bi, off) in &cb_offs {
                    if intra {
                        simple_idct_put(&mut cur.cb[off..], c_idct_stride, &mut blocks[bi]);
                    } else if coded_mask & (1 << bi) != 0 {
                        simple_idct_add(&mut cur.cb[off..], c_idct_stride, &mut blocks[bi]);
                    }
                }
                for &(bi, off) in &cr_offs {
                    if intra {
                        simple_idct_put(&mut cur.cr[off..], c_idct_stride, &mut blocks[bi]);
                    } else if coded_mask & (1 << bi) != 0 {
                        simple_idct_add(&mut cur.cr[off..], c_idct_stride, &mut blocks[bi]);
                    }
                }
            }
            _ => {
                // 4:4:4 (blocks 4,5,6,7 = Cb/Cr interlaced by pair: 4=Cb0,5=Cr0,6=Cb2,7=Cr2,8=Cb1,9=Cr1,10=Cb3,11=Cr3)
                let c_idct_stride = if self.interlaced_dct {
                    stride_c * 2
                } else {
                    stride_c
                };
                let c_bot_off = if self.interlaced_dct {
                    stride_c
                } else {
                    8 * stride_c
                };
                let base_c = mb_y * 16 * stride_c + mb_x * 16;
                let cb_offs = [
                    (4, base_c),
                    (6, base_c + c_bot_off),
                    (8, base_c + 8),
                    (10, base_c + c_bot_off + 8),
                ];
                let cr_offs = [
                    (5, base_c),
                    (7, base_c + c_bot_off),
                    (9, base_c + 8),
                    (11, base_c + c_bot_off + 8),
                ];
                for &(bi, off) in &cb_offs {
                    if intra {
                        simple_idct_put(&mut cur.cb[off..], c_idct_stride, &mut blocks[bi]);
                    } else if coded_mask & (1 << bi) != 0 {
                        simple_idct_add(&mut cur.cb[off..], c_idct_stride, &mut blocks[bi]);
                    }
                }
                for &(bi, off) in &cr_offs {
                    if intra {
                        simple_idct_put(&mut cur.cr[off..], c_idct_stride, &mut blocks[bi]);
                    } else if coded_mask & (1 << bi) != 0 {
                        simple_idct_add(&mut cur.cr[off..], c_idct_stride, &mut blocks[bi]);
                    }
                }
            }
        }
    }

    fn decode_slice(&mut self, start_code: u8, buf: &[u8]) -> Result<()> {
        let mut mb_y = (start_code - SLICE_MIN_START_CODE) as usize;
        let mut br = BitReader::new(buf);

        if self.is_mpeg2 && self.mb_height > 2800 / 16 {
            mb_y += (br.read_bits(3) as usize) << 7;
        }
        if mb_y >= self.mb_height {
            return Err(Error::InvalidData("MPEG slice mb_y out of range".into()));
        }

        self.interlaced_dct = false;
        self.qscale = self.get_qscale(&mut br);
        if self.qscale == 0 {
            return Err(Error::InvalidData("MPEG slice qscale == 0".into()));
        }
        // extra_bit_slice
        while br.read_bit() == 1 {
            br.skip_bits(8);
            if br.bits_left() <= 0 {
                return Err(Error::InvalidData("MPEG truncated slice header".into()));
            }
        }

        // First macroblock_address_increment
        let mut mb_x = 0usize;
        loop {
            if br.bits_left() <= 0 {
                return Ok(());
            }
            let code = vlcs().mbincr.decode(&mut br);
            if code < 0 {
                return Err(Error::InvalidData("MPEG invalid first mb_incr".into()));
            }
            if code == 33 {
                mb_x += 33;
            } else if code == 34 {
                // stuffing
            } else if code < 33 {
                mb_x += code as usize;
                break;
            } else {
                return Ok(());
            }
        }
        if mb_x >= self.mb_width {
            return Err(Error::InvalidData("MPEG initial mb_x overflow".into()));
        }

        self.mb_x = mb_x;
        self.mb_y = mb_y;
        let dc_reset = 128 << self.intra_dc_precision;
        self.last_dc = [dc_reset; 3];
        self.last_mv = [[[0; 2]; 2]; 2];
        self.prev_mb_type = 0;

        let mb_block_count = 4 + (1usize << self.chroma_format);
        let mut mb_skip_run: i32 = 0;

        loop {
            let mut blocks = [[0i16; 64]; 12];
            let mut coded_mask: u16 = 0;
            let is_intra;
            let was_skipped = mb_skip_run > 0;

            if was_skipped {
                mb_skip_run -= 1;
                is_intra = false;
                // Motion state already configured when mb_skip_run was set
            } else {
                // Decode mb_type
                let mb_type: u16 = match self.pict_type {
                    PICT_I => {
                        if br.read_bit() == 1 {
                            MB_INTRA
                        } else if br.read_bit() == 1 {
                            MB_QUANT | MB_INTRA
                        } else {
                            return Err(Error::InvalidData("MPEG invalid I-MB type".into()));
                        }
                    }
                    PICT_P => {
                        let t = vlcs().mb_ptype.decode(&mut br);
                        if t < 0 {
                            return Err(Error::InvalidData("MPEG invalid P-MB type".into()));
                        }
                        t as u16
                    }
                    PICT_B => {
                        let t = vlcs().mb_btype.decode(&mut br);
                        if t < 0 {
                            return Err(Error::InvalidData("MPEG invalid B-MB type".into()));
                        }
                        t as u16
                    }
                    _ => return Err(Error::InvalidData("MPEG invalid pict_type".into())),
                };

                self.prev_mb_type = mb_type;
                is_intra = (mb_type & MB_INTRA) != 0;

                if is_intra {
                    if !self.frame_pred_frame_dct {
                        self.interlaced_dct = br.read_bit() == 1;
                    }
                    if (mb_type & MB_QUANT) != 0 {
                        self.qscale = self.get_qscale(&mut br);
                    }
                    if self.concealment_mv {
                        let mx =
                            self.decode_motion(&mut br, self.f_code[0][0], self.last_mv[0][0][0])?;
                        let my =
                            self.decode_motion(&mut br, self.f_code[0][1], self.last_mv[0][0][1])?;
                        self.last_mv[0][0] = [mx, my];
                        self.last_mv[0][1] = [mx, my];
                        self.mv[0][0] = [mx, my];
                        let _marker = br.read_bit();
                    } else {
                        self.last_mv = [[[0; 2]; 2]; 2];
                    }

                    if self.is_mpeg2 {
                        for b in 0..mb_block_count {
                            self.decode_block_intra_mpeg2(&mut br, &mut blocks[b], b)?;
                        }
                    } else {
                        for b in 0..6 {
                            self.decode_block_intra_mpeg1(&mut br, &mut blocks[b], b)?;
                        }
                    }
                } else {
                    if (mb_type & MB_ZERO_MV) != 0 {
                        self.mv_dir = 1;
                        self.mv_type = MT_FRAME;
                        if !self.frame_pred_frame_dct {
                            self.interlaced_dct = br.read_bit() == 1;
                        }
                        if (mb_type & MB_QUANT) != 0 {
                            self.qscale = self.get_qscale(&mut br);
                        }
                        self.last_mv[0] = [[0; 2]; 2];
                        self.mv[0][0] = [0, 0];
                    } else {
                        let motion_type = if self.frame_pred_frame_dct {
                            MT_FRAME
                        } else {
                            let mt = br.read_bits(2) as u8;
                            if (mb_type & MB_CBP) != 0 {
                                self.interlaced_dct = br.read_bit() == 1;
                            }
                            mt
                        };
                        if (mb_type & MB_QUANT) != 0 {
                            self.qscale = self.get_qscale(&mut br);
                        }
                        self.mv_dir = u8::from((mb_type & MB_FWD) != 0)
                            | (u8::from((mb_type & MB_BWD) != 0) << 1);
                        self.mv_type = motion_type;

                        match motion_type {
                            MT_FRAME => {
                                for dir in 0..2 {
                                    if (self.mv_dir & (1 << dir)) != 0 {
                                        let mx = self.decode_motion(
                                            &mut br,
                                            self.f_code[dir][0],
                                            self.last_mv[dir][0][0],
                                        )?;
                                        let my = self.decode_motion(
                                            &mut br,
                                            self.f_code[dir][1],
                                            self.last_mv[dir][0][1],
                                        )?;
                                        self.last_mv[dir][0] = [mx, my];
                                        self.last_mv[dir][1] = [mx, my];
                                        self.mv[dir][0] = if self.full_pel[dir] {
                                            [mx * 2, my * 2]
                                        } else {
                                            [mx, my]
                                        };
                                    }
                                }
                            }
                            MT_FIELD => {
                                for dir in 0..2 {
                                    if (self.mv_dir & (1 << dir)) != 0 {
                                        for f in 0..2 {
                                            self.field_select[dir][f] = br.read_bit() as u8;
                                            let mx = self.decode_motion(
                                                &mut br,
                                                self.f_code[dir][0],
                                                self.last_mv[dir][f][0],
                                            )?;
                                            let my = self.decode_motion(
                                                &mut br,
                                                self.f_code[dir][1],
                                                self.last_mv[dir][f][1] >> 1,
                                            )?;
                                            self.last_mv[dir][f][0] = mx;
                                            self.last_mv[dir][f][1] = my * 2;
                                            self.mv[dir][f] = [mx, my];
                                        }
                                    }
                                }
                            }
                            MT_DMV => {
                                for dir in 0..2 {
                                    if (self.mv_dir & (1 << dir)) != 0 {
                                        let mx = self.decode_motion(
                                            &mut br,
                                            self.f_code[dir][0],
                                            self.last_mv[dir][0][0],
                                        )?;
                                        let dmx = Self::get_dmv(&mut br);
                                        let my = self.decode_motion(
                                            &mut br,
                                            self.f_code[dir][1],
                                            self.last_mv[dir][0][1] >> 1,
                                        )?;
                                        let dmy = Self::get_dmv(&mut br);
                                        self.last_mv[dir][0] = [mx, my * 2];
                                        self.last_mv[dir][1] = [mx, my * 2];
                                        self.mv[dir][0] = [mx, my];
                                        self.mv[dir][1] = [mx, my];
                                        let m = if self.top_field_first { 1 } else { 3 };
                                        self.mv[dir][2] = [
                                            ((mx * m + i32::from(mx > 0)) >> 1) + dmx,
                                            ((my * m + i32::from(my > 0)) >> 1) + dmy - 1,
                                        ];
                                        let m2 = 4 - m;
                                        self.mv[dir][3] = [
                                            ((mx * m2 + i32::from(mx > 0)) >> 1) + dmx,
                                            ((my * m2 + i32::from(my > 0)) >> 1) + dmy + 1,
                                        ];
                                    }
                                }
                            }
                            _ => {
                                return Err(Error::InvalidData(
                                    "MPEG invalid motion_type 0".into(),
                                ));
                            }
                        }
                    }

                    // Non-intra resets DC predictors
                    self.last_dc = [dc_reset; 3];

                    if (mb_type & MB_CBP) != 0 {
                        let mut cbp = vlcs().mb_pat.decode(&mut br) as u16;
                        if (cbp as i16) < 0 {
                            return Err(Error::InvalidData("MPEG invalid CBP VLC".into()));
                        }
                        if mb_block_count > 6 {
                            let extra = mb_block_count - 6;
                            cbp = (cbp << extra) | (br.read_bits(extra) as u16);
                        }
                        if self.is_mpeg2 {
                            let shift = 12 - mb_block_count;
                            let mut mask = cbp << shift;
                            for b in 0..mb_block_count {
                                if (mask & (1 << 11)) != 0 {
                                    self.decode_block_non_intra_mpeg2(&mut br, &mut blocks[b], b)?;
                                    coded_mask |= 1 << b;
                                }
                                mask <<= 1;
                            }
                        } else {
                            let mut mask = cbp;
                            for b in 0..6 {
                                if (mask & 32) != 0 {
                                    self.decode_block_inter_mpeg1(&mut br, &mut blocks[b])?;
                                    coded_mask |= 1 << b;
                                }
                                mask <<= 1;
                            }
                        }
                    }
                }
            }

            self.reconstruct_mb(is_intra, &mut blocks, coded_mask);

            // Advance macroblock cursor
            self.mb_x += 1;
            if self.mb_x >= self.mb_width {
                self.mb_x = 0;
                self.mb_y += 1;
                if self.mb_y >= self.mb_height {
                    break;
                }
            }

            // Only after decoding a CODED macroblock do we read the next mb_incr
            // (a skip run of N means N skipped MBs followed by 1 coded MB).
            if !was_skipped {
                let left = br.bits_left();
                if left <= 0 {
                    break;
                }
                let check = (left as usize).min(23);
                if br.peek_bits(check) == 0 {
                    break;
                }
                let mut incr = 0i32;
                loop {
                    if br.bits_left() <= 0 {
                        return Ok(());
                    }
                    let code = vlcs().mbincr.decode(&mut br);
                    if code < 0 {
                        return Err(Error::InvalidData("MPEG invalid mb_incr".into()));
                    }
                    if code == 33 {
                        incr += 33;
                    } else if code == 34 {
                        // stuffing
                    } else if code == 35 {
                        return Ok(());
                    } else {
                        incr += code as i32;
                        break;
                    }
                }
                mb_skip_run = incr;
                if mb_skip_run > 0 {
                    if self.pict_type == PICT_I {
                        return Err(Error::InvalidData("MPEG skipped MB in I-frame".into()));
                    }
                    self.last_dc = [dc_reset; 3];
                    self.mv_type = MT_FRAME;
                    if self.pict_type == PICT_P {
                        self.mv_dir = 1;
                        self.mv[0][0] = [0, 0];
                        self.last_mv[0] = [[0; 2]; 2];
                    } else {
                        // B-frame skip reuses previous mv_dir and last_mv
                        for dir in 0..2 {
                            self.mv[dir][0][0] =
                                self.last_mv[dir][0][0] * (1 << usize::from(self.full_pel[dir]));
                            self.mv[dir][0][1] =
                                self.last_mv[dir][0][1] * (1 << usize::from(self.full_pel[dir]));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_stream_chunk(&mut self, buf: &[u8], pkt_pts: i64) -> Result<()> {
        // Scan all 00 00 01 XX start codes in `buf`
        let mut sc_positions: Vec<(usize, u8)> = Vec::new();
        let mut i = 0usize;
        while i + 3 < buf.len() {
            if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 {
                sc_positions.push((i, buf[i + 3]));
                i += 4;
            } else {
                i += 1;
            }
        }

        let mut picture_started = false;
        let mut first_slice = true;

        for idx in 0..sc_positions.len() {
            let (pos, code) = sc_positions[idx];
            let end = if idx + 1 < sc_positions.len() {
                sc_positions[idx + 1].0
            } else {
                buf.len()
            };
            let payload = &buf[pos + 4..end];

            match code {
                SEQ_START_CODE => {
                    if picture_started {
                        self.finish_picture()?;
                        picture_started = false;
                    }
                    self.parse_seq_header(payload)?;
                }
                EXT_START_CODE => {
                    self.parse_extension(payload)?;
                }
                GOP_START_CODE | USER_START_CODE => {}
                PICTURE_START_CODE => {
                    if picture_started {
                        self.finish_picture()?;
                    }
                    self.parse_picture_header(payload)?;
                    picture_started = true;
                    first_slice = true;
                }
                SLICE_MIN_START_CODE..=SLICE_MAX_START_CODE => {
                    if picture_started {
                        if first_slice {
                            self.start_picture(pkt_pts)?;
                            first_slice = false;
                        }
                        self.decode_slice(code, payload)?;
                    }
                }
                SEQ_END_CODE if picture_started => {
                    self.finish_picture()?;
                    picture_started = false;
                }
                _ => {}
            }
        }

        if picture_started {
            self.finish_picture()?;
        }
        Ok(())
    }
}

impl Decoder for Mpeg2Decoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        if !matches!(params.codec_id, CodecId::Mpeg1video | CodecId::Mpeg2video) {
            return Err(Error::Unsupported(format!(
                "codec '{}' is not MPEG-1/2 video",
                params.codec_id.name()
            )));
        }
        self.params = params.clone();
        self.params.codec_type = MediaType::Video;
        self.is_mpeg2 = params.codec_id == CodecId::Mpeg2video;
        if !params.extradata.is_empty() {
            let _ = self.decode_stream_chunk(&params.extradata, crate::util::NOPTS);
        }
        Ok(())
    }

    fn send_packet(&mut self, pkt: Option<&Packet>) -> Result<()> {
        let Some(pkt) = pkt else {
            if !self.flushed {
                self.flushed = true;
                // Emit final delayed I/P reference picture if not yet output
                if !self.low_delay
                    && let Some(ref pic) = self.next_pic
                {
                    let mut f = pic.to_frame(self.pix_fmt())?;
                    if f.pts == crate::util::NOPTS {
                        f.pts = self.next_pts;
                        self.next_pts += 1;
                    }
                    self.out_queue.push_back(f);
                }
            }
            self.eof = true;
            return Ok(());
        };
        if self.eof {
            return Err(Error::Eof);
        }
        self.decode_stream_chunk(pkt.as_slice(), pkt.pts)
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(f) = self.out_queue.pop_front() {
            Ok(f)
        } else if self.eof {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_idct_simd_matches_scalar_bit_exact() {
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_i16 = || -> i16 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 48) as i16) % 2048
        };

        for case in 0..64 {
            let mut blk_s = [0i16; 64];
            if case == 0 {
                blk_s[0] = 1024; // DC-only
            } else if case == 1 {
                blk_s[0] = -1024;
                blk_s[63] = 1;
            } else {
                for v in &mut blk_s {
                    *v = next_i16();
                }
            }
            let mut blk_v = blk_s;

            // Scalar reference
            for r in 0..8 {
                let mut row = [0i16; 8];
                row.copy_from_slice(&blk_s[r * 8..(r + 1) * 8]);
                simple_idct_row_scalar(&mut row);
                blk_s[r * 8..(r + 1) * 8].copy_from_slice(&row);
            }
            let mut out_s = [[0i32; 8]; 8];
            simple_idct_cols_scalar(&blk_s, &mut out_s);

            // Active SIMD path
            let mut out_v = [[0i32; 8]; 8];
            simple_idct_2d(&mut blk_v, &mut out_v);

            assert_eq!(out_s, out_v, "simple_idct mismatch on case {case}");
        }
    }

    #[test]
    fn mc_hpel_simd_matches_scalar_bit_exact() {
        let w = 64usize;
        let h = 64usize;
        let mut src = vec![0u8; w * h];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xFF) as u8;
        }

        for &bw in &[8usize, 16usize] {
            for dxy in 0..4u8 {
                for avg in [false, true] {
                    let mut dst_simd = vec![0x5Au8; w * h];
                    let mut dst_ref = dst_simd.clone();
                    mc_hpel_plane(
                        &mut dst_simd,
                        8 * w + 8,
                        w,
                        &src,
                        0,
                        w,
                        w as i32,
                        h as i32,
                        11,
                        13,
                        dxy,
                        bw,
                        bw,
                        avg,
                    );
                    // Scalar reference
                    for row in 0..bw {
                        for col in 0..bw {
                            let sx = 11 + col;
                            let sy = 13 + row;
                            let p = match dxy {
                                0 => src[sy * w + sx],
                                1 => {
                                    ((src[sy * w + sx] as u16 + src[sy * w + sx + 1] as u16 + 1)
                                        >> 1) as u8
                                }
                                2 => {
                                    ((src[sy * w + sx] as u16 + src[(sy + 1) * w + sx] as u16 + 1)
                                        >> 1) as u8
                                }
                                _ => {
                                    ((src[sy * w + sx] as u16
                                        + src[sy * w + sx + 1] as u16
                                        + src[(sy + 1) * w + sx] as u16
                                        + src[(sy + 1) * w + sx + 1] as u16
                                        + 2)
                                        >> 2) as u8
                                }
                            };
                            let idx = (8 + row) * w + (8 + col);
                            dst_ref[idx] = if avg {
                                ((dst_ref[idx] as u16 + p as u16 + 1) >> 1) as u8
                            } else {
                                p
                            };
                        }
                    }
                    assert_eq!(
                        dst_simd, dst_ref,
                        "mc_hpel mismatch w={bw} dxy={dxy} avg={avg}"
                    );
                }
            }
        }
    }
}
