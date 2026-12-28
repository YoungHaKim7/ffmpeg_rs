//! ADPCM audio decoder family — full 59-codec port of
//! `FFmpeg/libavcodec/adpcm.c` + `adpcm_data.c` (FFmpeg 9.1, including IMA
//! Xbox, IMA Citrix, Rhetorex, Sanyo, MS, IMA WAV, Yamaha, Creative, EA, THP,
//! XA, PSX, Argo, Zork, Circus, SWF, Sound Blaster Pro, etc.).
//!
//! Matches FFmpeg's `adpcm_decode_init`, `get_nb_samples`,
//! `adpcm_decode_frame`, and `adpcm_flush` bit-for-bit, including exact
//! packed (`S16`) vs planar (`S16p`) output layouts and multi-block packet
//! iteration (as `libavcodec/decode.c:decode_simple_internal` drives it).

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::collections::VecDeque;

use crate::{
    NOPTS,
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
        traits::AudioDecoder,
    },
    fferror::{Error, Result},
    util::{audio_frame::AudioFrame, samplefmt::SampleFormat},
};

// ---------------------------------------------------------------------------
// Tables (FFmpeg/libavcodec/adpcm_data.c + adpcm.c)
// ---------------------------------------------------------------------------

const IMA_BLOCK_SIZES: [usize; 4] = [4, 12, 4, 20];
const IMA_BLOCK_SAMPLES: [usize; 4] = [16, 32, 8, 32];

const ADPCM_INDEX_TABLE: [i8; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

const ADPCM_STEP_TABLE: [i16; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];

const ADAPTATION_TABLE: [i16; 16] = [
    230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230,
];

const ADAPT_COEFF1: [u8; 7] = [64, 128, 0, 48, 60, 115, 98];
const ADAPT_COEFF2: [i8; 7] = [0, -64, 0, 16, 0, -52, -58];

const YAMAHA_INDEXSCALE: [i16; 16] = [
    230, 230, 230, 230, 307, 409, 512, 614, 230, 230, 230, 230, 307, 409, 512, 614,
];
const YAMAHA_DIFFLOOKUP: [i8; 16] = [1, 3, 5, 7, 9, 11, 13, 15, -1, -3, -5, -7, -9, -11, -13, -15];

const XA_ADPCM_TABLE: [[i8; 2]; 5] = [[0, 0], [60, 0], [115, -52], [98, -55], [122, -60]];

const AFC_COEFFS: [[i16; 16]; 2] = [
    [
        0, 2048, 0, 1024, 4096, 3584, 3072, 4608, 4200, 4800, 5120, 2048, 1024, -1024, -1024, -2048,
    ],
    [
        0, 0, 2048, 1024, -2048, -1536, -1024, -2560, -2248, -2300, -3072, -2048, -1024, 1024, 0, 0,
    ],
];

const EA_ADPCM_TABLE: [i16; 20] = [
    0, 240, 460, 392, 0, 0, -208, -220, 0, 1, 3, 4, 7, 8, 10, 11, 0, -1, -3, -4,
];

const IMA_CUNNING_INDEX_TABLE: [i8; 9] = [-1, -1, -1, -1, 1, 2, 3, 4, -1];
const IMA_CUNNING_STEP_TABLE: [i16; 61] = [
    1, 1, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96,
    112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048,
    2560, 3072, 3584, 4096, 5120, 6144, 7168, 8192, 10240, 12288, 14336, 16384, 20480, 24576,
    28672, 0,
];

const ADPCM_INDEX_TABLE2: [i8; 4] = [-1, 2, -1, 2];
const ADPCM_INDEX_TABLE3: [i8; 8] = [-1, -1, 1, 2, -1, -1, 1, 2];
const ADPCM_INDEX_TABLE5: [i8; 32] = [
    -1, -1, -1, -1, -1, -1, -1, -1, 1, 2, 4, 6, 8, 10, 13, 16, -1, -1, -1, -1, -1, -1, -1, -1, 1,
    2, 4, 6, 8, 10, 13, 16,
];

const MTAF_STEPSIZE: [[i16; 16]; 32] = [
    [
        1, 5, 9, 13, 16, 20, 24, 28, -1, -5, -9, -13, -16, -20, -24, -28,
    ],
    [
        2, 6, 11, 15, 20, 24, 29, 33, -2, -6, -11, -15, -20, -24, -29, -33,
    ],
    [
        2, 7, 13, 18, 23, 28, 34, 39, -2, -7, -13, -18, -23, -28, -34, -39,
    ],
    [
        3, 9, 15, 21, 28, 34, 40, 46, -3, -9, -15, -21, -28, -34, -40, -46,
    ],
    [
        3, 11, 18, 26, 33, 41, 48, 56, -3, -11, -18, -26, -33, -41, -48, -56,
    ],
    [
        4, 13, 22, 31, 40, 49, 58, 67, -4, -13, -22, -31, -40, -49, -58, -67,
    ],
    [
        5, 16, 26, 37, 48, 59, 69, 80, -5, -16, -26, -37, -48, -59, -69, -80,
    ],
    [
        6, 19, 31, 44, 57, 70, 82, 95, -6, -19, -31, -44, -57, -70, -82, -95,
    ],
    [
        7, 22, 38, 53, 68, 83, 99, 114, -7, -22, -38, -53, -68, -83, -99, -114,
    ],
    [
        9, 27, 45, 63, 81, 99, 117, 135, -9, -27, -45, -63, -81, -99, -117, -135,
    ],
    [
        10, 32, 53, 75, 96, 118, 139, 161, -10, -32, -53, -75, -96, -118, -139, -161,
    ],
    [
        12, 38, 64, 90, 115, 141, 167, 193, -12, -38, -64, -90, -115, -141, -167, -193,
    ],
    [
        15, 45, 76, 106, 137, 167, 198, 228, -15, -45, -76, -106, -137, -167, -198, -228,
    ],
    [
        18, 54, 91, 127, 164, 200, 237, 273, -18, -54, -91, -127, -164, -200, -237, -273,
    ],
    [
        21, 65, 108, 152, 195, 239, 282, 326, -21, -65, -108, -152, -195, -239, -282, -326,
    ],
    [
        25, 77, 129, 181, 232, 284, 336, 388, -25, -77, -129, -181, -232, -284, -336, -388,
    ],
    [
        30, 92, 153, 215, 276, 338, 399, 461, -30, -92, -153, -215, -276, -338, -399, -461,
    ],
    [
        36, 109, 183, 256, 329, 402, 476, 549, -36, -109, -183, -256, -329, -402, -476, -549,
    ],
    [
        43, 130, 218, 305, 392, 479, 567, 654, -43, -130, -218, -305, -392, -479, -567, -654,
    ],
    [
        52, 156, 260, 364, 468, 572, 676, 780, -52, -156, -260, -364, -468, -572, -676, -780,
    ],
    [
        62, 186, 310, 434, 558, 682, 806, 930, -62, -186, -310, -434, -558, -682, -806, -930,
    ],
    [
        73, 221, 368, 516, 663, 811, 958, 1106, -73, -221, -368, -516, -663, -811, -958, -1106,
    ],
    [
        87, 263, 439, 615, 790, 966, 1142, 1318, -87, -263, -439, -615, -790, -966, -1142, -1318,
    ],
    [
        104, 314, 523, 733, 942, 1152, 1361, 1571, -104, -314, -523, -733, -942, -1152, -1361,
        -1571,
    ],
    [
        124, 374, 623, 873, 1122, 1372, 1621, 1871, -124, -374, -623, -873, -1122, -1372, -1621,
        -1871,
    ],
    [
        148, 445, 743, 1040, 1337, 1634, 1932, 2229, -148, -445, -743, -1040, -1337, -1634, -1932,
        -2229,
    ],
    [
        177, 531, 885, 1239, 1593, 1947, 2301, 2655, -177, -531, -885, -1239, -1593, -1947, -2301,
        -2655,
    ],
    [
        210, 632, 1053, 1475, 1896, 2318, 2739, 3161, -210, -632, -1053, -1475, -1896, -2318,
        -2739, -3161,
    ],
    [
        251, 753, 1255, 1757, 2260, 2762, 3264, 3766, -251, -753, -1255, -1757, -2260, -2762,
        -3264, -3766,
    ],
    [
        299, 897, 1495, 2093, 2692, 3290, 3888, 4486, -299, -897, -1495, -2093, -2692, -3290,
        -3888, -4486,
    ],
    [
        356, 1068, 1781, 2493, 3206, 3918, 4631, 5343, -356, -1068, -1781, -2493, -3206, -3918,
        -4631, -5343,
    ],
    [
        424, 1273, 2121, 2970, 3819, 4668, 5516, 6365, -424, -1273, -2121, -2970, -3819, -4668,
        -5516, -6365,
    ],
];

const OKI_STEP_TABLE: [i16; 49] = [
    16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130,
    143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796,
    876, 963, 1060, 1166, 1282, 1411, 1552,
];

const SWF_INDEX_TABLES: [[i8; 16]; 4] = [
    [-1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [-1, -1, 2, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [-1, -1, -1, -1, 2, 4, 6, 8, 0, 0, 0, 0, 0, 0, 0, 0],
    [-1, -1, -1, -1, -1, -1, -1, -1, 1, 2, 4, 6, 8, 10, 13, 16],
];

const ZORK_INDEX_TABLE: [i8; 8] = [-1, -1, -1, 1, 4, 7, 10, 12];

const MTF_INDEX_TABLE: [i8; 16] = [8, 6, 4, 2, -1, -1, -1, -1, -1, -1, -1, -1, 2, 4, 6, 8];

const RHETOREX_STEP: [i16; 128] = [
    40, 130, 232, 350, 493, 673, 927, 1382, 60, 195, 348, 526, 740, 1010, 1391, 2074, 85, 277, 494,
    745, 1048, 1431, 1971, 2938, 121, 391, 697, 1052, 1480, 2021, 2782, 4148, 176, 570, 1017, 1535,
    2158, 2947, 4058, 6050, 257, 831, 1482, 2236, 3145, 4295, 5913, 8815, 373, 1206, 2151, 3245,
    4564, 6232, 8579, 12791, 534, 1728, 3082, 4649, 6538, 8928, 12290, 18323, 782, 2527, 4507,
    6798, 9560, 13055, 17971, 26793, 1115, 3603, 6426, 9692, 13631, 18614, 25623, 32767, 1620,
    5233, 9334, 14078, 19799, 27036, 32767, 32767, 2361, 7630, 13608, 20526, 28866, 32767, 32767,
    32767, 3447, 11136, 19860, 29955, 32767, 32767, 32767, 32767, 4865, 15717, 28031, 32767, 32767,
    32767, 32767, 32767, 6888, 22255, 32767, 32767, 32767, 32767, 32767, 32767, -10336, 32144,
    5984, -24288, 4752, 24112, 24688, -26336,
];

const RHETOREX_INDEX: [i16; 8] = [-83, -55, -27, 163, 374, 677, 1864, 3408];
const CITRIX_INDEX_TABLE: [i8; 4] = [-1, 1, -1, 1];

// ---------------------------------------------------------------------------
// Helpers: clip, sign_extend, safe ByteReader, MSB/LSB BitReaders
// ---------------------------------------------------------------------------

#[inline]
fn clip_i16(v: i32) -> i16 {
    v.clamp(i16::MIN as i32, i16::MAX as i32) as i16
}

#[inline]
fn clip_intp2(v: i32, p: u32) -> i32 {
    let lim = 1i32 << p;
    v.clamp(-lim, lim - 1)
}

#[inline]
fn clip_uintp2(v: i32, p: u32) -> i32 {
    v.clamp(0, (1i32 << p) - 1)
}

#[inline]
fn sign_extend(v: u32, bits: u32) -> i32 {
    let sh = 32 - bits;
    ((v as i32) << sh) >> sh
}

struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    #[inline]
    fn tell(&self) -> usize {
        self.pos
    }
    #[inline]
    fn left(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
    #[inline]
    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.buf.len());
    }
    #[inline]
    fn seek_set(&mut self, p: usize) {
        self.pos = p.min(self.buf.len());
    }
    #[inline]
    fn seek_end(&mut self) {
        self.pos = self.buf.len();
    }
    #[inline]
    fn byte(&mut self) -> u8 {
        if self.pos < self.buf.len() {
            let b = self.buf[self.pos];
            self.pos += 1;
            b
        } else {
            0
        }
    }
    #[inline]
    fn le16(&mut self) -> u16 {
        let b0 = self.byte() as u16;
        let b1 = self.byte() as u16;
        b0 | (b1 << 8)
    }
    #[inline]
    fn be16(&mut self) -> u16 {
        let b0 = self.byte() as u16;
        let b1 = self.byte() as u16;
        (b0 << 8) | b1
    }
    #[inline]
    fn le32(&mut self) -> u32 {
        let b0 = self.byte() as u32;
        let b1 = self.byte() as u32;
        let b2 = self.byte() as u32;
        let b3 = self.byte() as u32;
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    }
    #[inline]
    fn be32(&mut self) -> u32 {
        let b0 = self.byte() as u32;
        let b1 = self.byte() as u32;
        let b2 = self.byte() as u32;
        let b3 = self.byte() as u32;
        (b0 << 24) | (b1 << 16) | (b2 << 8) | b3
    }
    #[inline]
    fn peek_be64(&self) -> u64 {
        let mut v = 0u64;
        for i in 0..8 {
            let b = self.buf.get(self.pos + i).copied().unwrap_or(0) as u64;
            v = (v << 8) | b;
        }
        v
    }
}

struct BitReaderLe<'a> {
    buf: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReaderLe<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, bit_pos: 0 }
    }
    #[inline]
    fn read(&mut self, n: usize) -> u32 {
        let mut v = 0u32;
        for i in 0..n {
            let idx = self.bit_pos >> 3;
            let bit = self.bit_pos & 7;
            let b = self.buf.get(idx).copied().unwrap_or(0);
            v |= (((b >> bit) & 1) as u32) << i;
            self.bit_pos += 1;
        }
        v
    }
    #[inline]
    fn bytes_consumed_aligned(&self) -> usize {
        self.bit_pos.div_ceil(8)
    }
}

struct BitReaderBe<'a> {
    buf: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReaderBe<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, bit_pos: 0 }
    }
    #[inline]
    fn count(&self) -> usize {
        self.bit_pos
    }
    #[inline]
    fn read(&mut self, n: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            let idx = self.bit_pos >> 3;
            let bit = 7 - (self.bit_pos & 7);
            let b = self.buf.get(idx).copied().unwrap_or(0);
            v = (v << 1) | ((b >> bit) & 1) as u32;
            self.bit_pos += 1;
        }
        v
    }
    #[inline]
    fn read_signed(&mut self, n: usize) -> i32 {
        sign_extend(self.read(n), n as u32)
    }
}

// ---------------------------------------------------------------------------
// Per-channel state & expand_nibble kernels (verbatim from adpcm.c)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct ChannelStatus {
    predictor: i32,
    step_index: i16,
    step: i32,
    prev_sample: i32,
    sample1: i32,
    sample2: i32,
    coeff1: i32,
    coeff2: i32,
    idelta: i32,
}

#[inline]
fn agm_expand_nibble(c: &mut ChannelStatus, nibble: u8) -> i16 {
    let mut pred = c.predictor;
    let delta = (nibble & 7) as i32;
    let mut step = c.step;
    let mut add = (delta * 2 + 1) * step;
    if add < 0 {
        add += 7;
    }
    if (nibble & 8) == 0 {
        pred = (pred + (add >> 3)).clamp(-32767, 32767);
    } else {
        pred = (pred - (add >> 3)).clamp(-32767, 32767);
    }
    match delta {
        7 => step *= 0x99,
        6 => {
            c.step = (c.step * 2).clamp(127, 24576);
            c.predictor = pred;
            return pred as i16;
        }
        5 => step *= 0x66,
        4 => step *= 0x4d,
        _ => step *= 0x39,
    }
    if step < 0 {
        step += 0x3f;
    }
    c.step = (step >> 6).clamp(127, 24576);
    c.predictor = pred;
    pred as i16
}

#[inline]
fn ima_escape_expand_nibble(c: &mut ChannelStatus, nibble: u8) -> i16 {
    let step = ADPCM_STEP_TABLE[c.step_index as usize] as i32;
    let step_index = (c.step_index as i32 + ADPCM_INDEX_TABLE[(nibble & 0xF) as usize] as i32)
        .clamp(0, 88) as i16;
    let sign = nibble & 8;
    let delta = (nibble & 7) as i32;
    let diff = (delta * step) >> 2;
    let predictor = if sign != 0 {
        c.predictor - diff
    } else {
        c.predictor + diff
    };
    c.predictor = clip_i16(predictor) as i32;
    c.step_index = step_index;
    c.predictor as i16
}

#[inline]
fn ima_expand_nibble(c: &mut ChannelStatus, nibble: u8, shift: u32) -> i16 {
    let step = ADPCM_STEP_TABLE[c.step_index as usize] as i32;
    let step_index = (c.step_index as i32 + ADPCM_INDEX_TABLE[(nibble & 0xF) as usize] as i32)
        .clamp(0, 88) as i16;
    let sign = nibble & 8;
    let delta = (nibble & 7) as i32;
    let diff = ((2 * delta + 1) * step) >> shift;
    let predictor = if sign != 0 {
        c.predictor - diff
    } else {
        c.predictor + diff
    };
    c.predictor = clip_i16(predictor) as i32;
    c.step_index = step_index;
    c.predictor as i16
}

#[inline]
fn ima_alp_expand_nibble(c: &mut ChannelStatus, nibble: u8, shift: u32) -> i16 {
    let step = ADPCM_STEP_TABLE[c.step_index as usize] as i32;
    let step_index = (c.step_index as i32 + ADPCM_INDEX_TABLE[(nibble & 0xF) as usize] as i32)
        .clamp(0, 88) as i16;
    let sign = nibble & 8;
    let delta = (nibble & 7) as i32;
    let diff = (delta * step) >> shift;
    let predictor = if sign != 0 {
        c.predictor - diff
    } else {
        c.predictor + diff
    };
    c.predictor = clip_i16(predictor) as i32;
    c.step_index = step_index;
    c.predictor as i16
}

#[inline]
fn ima_mtf_expand_nibble(c: &mut ChannelStatus, nibble: u8) -> i16 {
    let step = ADPCM_STEP_TABLE[c.step_index as usize] as i32;
    let delta = step * (2 * (nibble & 0xF) as i32 - 15);
    let predictor = c.predictor + delta;
    let step_index =
        (c.step_index as i32 + MTF_INDEX_TABLE[(nibble & 0xF) as usize] as i32).clamp(0, 88) as i16;
    c.predictor = clip_i16(predictor >> 4) as i32;
    c.step_index = step_index;
    c.predictor as i16
}

#[inline]
fn ima_cunning_expand_nibble(c: &mut ChannelStatus, nibble: u8) -> i16 {
    let nib = sign_extend((nibble & 0xF) as u32, 4);
    let step = IMA_CUNNING_STEP_TABLE[c.step_index as usize] as i32;
    let step_index = (c.step_index as i32
        + IMA_CUNNING_INDEX_TABLE[nib.unsigned_abs() as usize] as i32)
        .clamp(0, 60) as i16;
    c.predictor = clip_i16(c.predictor + step * nib) as i32;
    c.step_index = step_index;
    c.predictor as i16
}

#[inline]
fn ima_wav_expand_nibble(c: &mut ChannelStatus, gb: &mut BitReaderLe<'_>, bps: usize) -> i16 {
    let shift = bps - 1;
    let nibble = gb.read(bps) as usize;
    let step = ADPCM_STEP_TABLE[c.step_index as usize] as i32;
    let idx_delta = match bps {
        2 => ADPCM_INDEX_TABLE2[nibble],
        3 => ADPCM_INDEX_TABLE3[nibble],
        4 => ADPCM_INDEX_TABLE[nibble],
        _ => ADPCM_INDEX_TABLE5[nibble],
    };
    let step_index = (c.step_index as i32 + idx_delta as i32).clamp(0, 88) as i16;
    let sign = nibble & (1 << shift);
    let delta = nibble & ((1 << shift) - 1);
    let mut diff = step >> shift;
    for i in 0..shift {
        if delta & (1 << i) != 0 {
            diff += step >> (shift - 1 - i);
        }
    }
    let predictor = if sign != 0 {
        c.predictor - diff
    } else {
        c.predictor + diff
    };
    c.predictor = clip_i16(predictor) as i32;
    c.step_index = step_index;
    c.predictor as i16
}

#[inline]
fn ima_qt_expand_nibble(c: &mut ChannelStatus, nibble: u8) -> i16 {
    let n = (nibble & 0xF) as usize;
    let step = ADPCM_STEP_TABLE[c.step_index as usize] as i32;
    let step_index = (c.step_index as i32 + ADPCM_INDEX_TABLE[n] as i32).clamp(0, 88) as i16;
    let mut diff = step >> 3;
    if n & 4 != 0 {
        diff += step;
    }
    if n & 2 != 0 {
        diff += step >> 1;
    }
    if n & 1 != 0 {
        diff += step >> 2;
    }
    let predictor = if n & 8 != 0 {
        c.predictor - diff
    } else {
        c.predictor + diff
    };
    c.predictor = clip_i16(predictor) as i32;
    c.step_index = step_index;
    c.predictor as i16
}

#[inline]
fn ms_expand_nibble(c: &mut ChannelStatus, nibble: u8) -> i16 {
    let n = (nibble & 0xF) as i32;
    let mut predictor = ((c.sample1 * c.coeff1) + (c.sample2 * c.coeff2)) >> 6;
    predictor += if n & 0x08 != 0 { n - 0x10 } else { n } * c.idelta;
    c.sample2 = c.sample1;
    c.sample1 = clip_i16(predictor) as i32;
    c.idelta = ((ADAPTATION_TABLE[n as usize] as i32 * c.idelta) >> 8).clamp(16, i32::MAX / 768);
    c.sample1 as i16
}

#[inline]
fn ima_oki_expand_nibble(c: &mut ChannelStatus, nibble: u8) -> i16 {
    let n = (nibble & 0xF) as usize;
    let step = OKI_STEP_TABLE[c.step_index as usize] as i32;
    let step_index = (c.step_index as i32 + ADPCM_INDEX_TABLE[n] as i32).clamp(0, 48) as i16;
    let sign = n & 8;
    let delta = (n & 7) as i32;
    let diff = ((2 * delta + 1) * step) >> 3;
    let predictor = if sign != 0 {
        c.predictor - diff
    } else {
        c.predictor + diff
    };
    c.predictor = clip_intp2(predictor, 11);
    c.step_index = step_index;
    (c.predictor * 16) as i16
}

#[inline]
fn ct_expand_nibble(c: &mut ChannelStatus, nibble: u8) -> i16 {
    let sign = nibble & 8;
    let delta = (nibble & 7) as i32;
    let diff = ((2 * delta + 1) * c.step) >> 3;
    c.predictor = ((c.predictor * 254) >> 8) + if sign != 0 { -diff } else { diff };
    c.predictor = clip_i16(c.predictor) as i32;
    let new_step = (ADAPTATION_TABLE[(nibble & 7) as usize] as i32 * c.step) >> 8;
    c.step = new_step.clamp(511, 32767);
    c.predictor as i16
}

#[inline]
fn rhetorex_expand_nibble(c: &mut ChannelStatus, nibble: u8) -> i16 {
    let delta = (nibble & 7) as usize;
    let idx = (((c.step_index as i32 >> 8) & 0xF8) as usize + delta) & 0x7F;
    let mut add = RHETOREX_STEP[idx] as i32;
    if nibble & 0x8 != 0 {
        add = -add;
    }
    let sample = clip_i16(c.predictor + add);

    let a = 32768i32
        .wrapping_mul(c.coeff1)
        .wrapping_add((add >> 1).wrapping_mul(c.sample2));
    c.coeff1 = clip_i16((a.wrapping_sub((a >> 7) & !0xFF)) >> 15) as i32;

    let b = 32768i32
        .wrapping_mul(c.coeff2)
        .wrapping_add((add >> 1).wrapping_mul(c.sample1));
    c.coeff2 = clip_i16((b.wrapping_sub((b >> 7) & !0xFF).wrapping_add(0x800000)) >> 15) as i32;

    c.predictor = clip_i16(
        (c.coeff1
            .wrapping_mul(c.sample1)
            .wrapping_add(c.coeff2.wrapping_mul(sample as i32)))
            >> 15,
    ) as i32;

    c.sample2 = c.sample1;
    c.sample1 = sample as i32;

    let acc = 64512u32
        .wrapping_mul(c.step_index as i32 as u32)
        .wrapping_add(65536u32.wrapping_mul(RHETOREX_INDEX[delta] as i32 as u32))
        as i32;
    c.step_index = (acc.wrapping_abs() >> 16) as i16;
    sample
}

#[inline]
fn sbpro_expand_nibble(c: &mut ChannelStatus, nibble: u8, size: i32, shift: i32) -> i16 {
    let sign = (nibble as i32) & (1 << (size - 1));
    let delta = (nibble as i32) & ((1 << (size - 1)) - 1);
    let diff = delta << (7 + c.step + shift);
    c.predictor = (c.predictor + if sign != 0 { -diff } else { diff }).clamp(-16384, 16256);
    if delta >= (2 * size - 3) && c.step < 3 {
        c.step += 1;
    } else if delta == 0 && c.step > 0 {
        c.step -= 1;
    }
    c.predictor as i16
}

#[inline]
fn yamaha_expand_nibble(c: &mut ChannelStatus, nibble: u8) -> i16 {
    let n = (nibble & 0xF) as usize;
    if c.step == 0 {
        c.predictor = 0;
        c.step = 127;
    }
    c.predictor += (c.step * YAMAHA_DIFFLOOKUP[n] as i32) / 8;
    c.predictor = clip_i16(c.predictor) as i32;
    c.step = ((c.step * YAMAHA_INDEXSCALE[n] as i32) >> 8).clamp(127, 24576);
    c.predictor as i16
}

#[inline]
fn mtaf_expand_nibble(c: &mut ChannelStatus, nibble: u8) -> i16 {
    let n = (nibble & 0xF) as usize;
    c.predictor = clip_i16(c.predictor + MTAF_STEPSIZE[c.step as usize][n] as i32) as i32;
    c.step = clip_uintp2(c.step + ADPCM_INDEX_TABLE[n] as i32, 5);
    c.predictor as i16
}

#[inline]
fn circus_expand_nibble(c: &mut ChannelStatus, nibble: u8) -> i16 {
    let mut sample = c.predictor;
    let mut scale = c.step;
    let code = sign_extend(nibble as u32, 8);
    sample += code * (1 << scale);
    if code == 0 {
        scale -= 1;
    } else if code == 127 || code == -128 {
        scale += 1;
    }
    scale = scale.clamp(0, 8);
    sample = clip_i16(sample) as i32;
    c.predictor = sample;
    c.step = scale;
    sample as i16
}

#[inline]
fn zork_expand_nibble(c: &mut ChannelStatus, nibble: u8) -> i16 {
    let mut index = c.step_index;
    let lookup_sample = ADPCM_STEP_TABLE[index as usize] as u32;
    let mut sample: i32 = 0;
    if nibble & 0x40 != 0 {
        sample += lookup_sample as i32;
    }
    if nibble & 0x20 != 0 {
        sample += (lookup_sample >> 1) as i32;
    }
    if nibble & 0x10 != 0 {
        sample += (lookup_sample >> 2) as i32;
    }
    if nibble & 0x08 != 0 {
        sample += (lookup_sample >> 3) as i32;
    }
    if nibble & 0x04 != 0 {
        sample += (lookup_sample >> 4) as i32;
    }
    if nibble & 0x02 != 0 {
        sample += (lookup_sample >> 5) as i32;
    }
    if nibble & 0x01 != 0 {
        sample += (lookup_sample >> 6) as i32;
    }
    if nibble & 0x80 != 0 {
        sample = -sample;
    }
    sample = clip_i16(sample + c.predictor) as i32;
    index =
        (index as i32 + ZORK_INDEX_TABLE[((nibble >> 4) & 7) as usize] as i32).clamp(0, 88) as i16;
    c.predictor = sample;
    c.step_index = index;
    sample as i16
}

#[inline]
fn argo_expand_nibble(cs: &mut ChannelStatus, nibble: u8, shift: u32, flag: bool) -> i16 {
    let mut sample = sign_extend((nibble & 0xF) as u32, 4) * (1 << shift);
    if flag {
        sample += (8 * cs.sample1) - (4 * cs.sample2);
    } else {
        sample += 4 * cs.sample1;
    }
    let out = clip_i16(sample >> 2);
    cs.sample2 = cs.sample1;
    cs.sample1 = out as i32;
    out
}

#[inline]
fn sanyo_expand3(c: &mut ChannelStatus, bits: u32) -> i16 {
    let sign = bits & 4;
    let delta = if sign != 0 { 4 - (bits & 3) } else { bits };
    let mut add = match delta {
        0 => {
            c.step = (3 * c.step) >> 2;
            0
        }
        1 => {
            let a = c.step;
            c.step = (4 * c.step - (c.step >> 1)) >> 2;
            a
        }
        2 => {
            let a = 2 * c.step;
            c.step = ((c.step >> 1) + a) >> 1;
            a
        }
        3 => {
            let a = 4 * c.step - (c.step >> 1);
            c.step *= 2;
            a
        }
        _ => {
            let a = (11 * c.step) >> 1;
            c.step *= 3;
            a
        }
    };
    if sign != 0 {
        add = -add;
    }
    c.predictor = clip_i16(c.predictor + add) as i32;
    c.step = c.step.clamp(1, 7281);
    c.predictor as i16
}

#[inline]
fn sanyo_expand4(c: &mut ChannelStatus, bits: u32) -> i16 {
    let sign = bits & 8;
    let delta = if sign != 0 { 8 - (bits & 7) } else { bits };
    let mut add = match delta {
        0 => {
            c.step = (3 * c.step) >> 2;
            0
        }
        1 => {
            let a = c.step;
            c.step = (3 * c.step) >> 2;
            a
        }
        2 => 2 * c.step,
        3 => 3 * c.step,
        4 => 4 * c.step,
        5 => {
            let a = (11 * c.step) >> 1;
            c.step += c.step >> 2;
            a
        }
        6 => {
            let a = (15 * c.step) >> 1;
            c.step *= 2;
            a
        }
        7 => {
            let a = if sign != 0 {
                (19 * c.step) >> 1
            } else {
                (21 * c.step) >> 1
            };
            c.step = (c.step >> 1) + 2 * c.step;
            a
        }
        _ => {
            let a = (25 * c.step) >> 1;
            c.step *= 5;
            a
        }
    };
    if sign != 0 {
        add = -add;
    }
    c.predictor = clip_i16(c.predictor + add) as i32;
    c.step = c.step.clamp(1, 2621);
    c.predictor as i16
}

#[inline]
fn sanyo_expand5(c: &mut ChannelStatus, bits: u32) -> i16 {
    let sign = bits & 0x10;
    let delta = if sign != 0 { 16 - (bits & 0xF) } else { bits };
    let mut add = delta as i32 * c.step;
    match delta {
        0 => c.step += (c.step >> 2) - (c.step >> 1),
        1..=3 => c.step += (c.step >> 3) - (c.step >> 2),
        4..=5 => c.step += (c.step >> 4) - (c.step >> 3),
        6 => {}
        7 => c.step += c.step >> 3,
        8 => c.step += c.step >> 2,
        9 => c.step += c.step >> 1,
        10 => c.step = 2 * c.step - (c.step >> 3),
        11 => c.step = 2 * c.step + (c.step >> 3),
        12 => c.step = 2 * c.step + (c.step >> 1) - (c.step >> 3),
        13 => c.step = 3 * c.step - (c.step >> 2),
        14 => c.step *= 3,
        _ => c.step = (7 * c.step) >> 1,
    }
    if sign != 0 {
        add = -add;
    }
    c.predictor = clip_i16(c.predictor + add) as i32;
    c.step = c.step.clamp(1, 1024);
    c.predictor as i16
}

#[inline]
fn citrix_expand(c: &mut ChannelStatus, bits: u8) -> i16 {
    let b = (bits & 3) as usize;
    let step = ADPCM_STEP_TABLE[c.step_index as usize] as i32;
    let mut add = step >> 1;
    if b & 1 != 0 {
        add += step;
    }
    if b & 2 != 0 {
        add = -add;
    }
    c.step_index = (c.step_index as i32 + CITRIX_INDEX_TABLE[b] as i32).clamp(0, 88) as i16;
    c.predictor = clip_i16(c.predictor + add) as i32;
    c.predictor as i16
}

// ---------------------------------------------------------------------------
// Output sample format query (matches adpcm_decode_init lines 609-646)
// ---------------------------------------------------------------------------

/// Return the output [`SampleFormat`] (`S16` or `S16p`) that FFmpeg's
/// `adpcm_decode_init` configures for the given ADPCM codec.
pub fn output_sample_fmt(
    codec_id: CodecId,
    channels: usize,
    extradata: &[u8],
) -> Option<SampleFormat> {
    if !codec_id.is_adpcm() {
        return None;
    }
    Some(match codec_id {
        CodecId::AdpcmAica
        | CodecId::AdpcmImaCunning
        | CodecId::AdpcmImaDat4
        | CodecId::AdpcmImaQt
        | CodecId::AdpcmImaWav
        | CodecId::AdpcmImaXbox
        | CodecId::Adpcm4xm
        | CodecId::AdpcmXa
        | CodecId::AdpcmXmd
        | CodecId::AdpcmEaR1
        | CodecId::AdpcmEaR2
        | CodecId::AdpcmEaR3
        | CodecId::AdpcmEaXas
        | CodecId::AdpcmThp
        | CodecId::AdpcmThpLe
        | CodecId::AdpcmAfc
        | CodecId::AdpcmDtk
        | CodecId::AdpcmPsx
        | CodecId::AdpcmPsxc
        | CodecId::AdpcmSanyo
        | CodecId::AdpcmMtaf
        | CodecId::AdpcmArgo
        | CodecId::AdpcmImaMoflex
        | CodecId::AdpcmN64 => SampleFormat::S16p,
        CodecId::AdpcmImaWs => {
            let vqa_ver = if extradata.len() >= 2 {
                u16::from_le_bytes([extradata[0], extradata[1]])
            } else {
                0
            };
            if vqa_ver == 3 {
                SampleFormat::S16p
            } else {
                SampleFormat::S16
            }
        }
        CodecId::AdpcmMs => {
            if channels > 2 {
                SampleFormat::S16p
            } else {
                SampleFormat::S16
            }
        }
        _ => SampleFormat::S16,
    })
}

// ---------------------------------------------------------------------------
// AdpcmDecoder
// ---------------------------------------------------------------------------

pub struct AdpcmDecoder {
    params: CodecParameters,
    status: [ChannelStatus; 14],
    vqa_version: i32,
    has_status: bool,
    out_queue: VecDeque<AudioFrame>,
    next_pts: i64,
    eof: bool,
}

impl Default for AdpcmDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl AdpcmDecoder {
    pub fn new() -> Self {
        Self {
            params: CodecParameters::default(),
            status: [ChannelStatus::default(); 14],
            vqa_version: 0,
            has_status: false,
            out_queue: VecDeque::new(),
            next_pts: 0,
            eof: false,
        }
    }

    pub fn flush(&mut self) {
        self.status = [ChannelStatus::default(); 14];
        self.vqa_version = 0;
        self.has_status = false;
        self.out_queue.clear();
        self.eof = false;
        let ed = &self.params.extradata;
        match self.params.codec_id {
            CodecId::AdpcmCt => {
                self.status[0].step = 511;
                self.status[1].step = 511;
                self.has_status = true;
            }
            CodecId::AdpcmImaApc => {
                if ed.len() >= 8 {
                    let p0 = i32::from_le_bytes([ed[0], ed[1], ed[2], ed[3]]);
                    let p1 = i32::from_le_bytes([ed[4], ed[5], ed[6], ed[7]]);
                    self.status[0].predictor = clip_intp2(p0, 18);
                    self.status[1].predictor = clip_intp2(p1, 18);
                }
                self.has_status = true;
            }
            CodecId::AdpcmImaApm => {
                if ed.len() >= 28 {
                    let p0 = i32::from_le_bytes([ed[16], ed[17], ed[18], ed[19]]);
                    let si0 = i32::from_le_bytes([ed[20], ed[21], ed[22], ed[23]]);
                    let p1 = i32::from_le_bytes([ed[4], ed[5], ed[6], ed[7]]);
                    let si1 = i32::from_le_bytes([ed[8], ed[9], ed[10], ed[11]]);
                    self.status[0].predictor = clip_intp2(p0, 18);
                    self.status[0].step_index = si0.clamp(0, 88) as i16;
                    self.status[1].predictor = clip_intp2(p1, 18);
                    self.status[1].step_index = si1.clamp(0, 88) as i16;
                }
                self.has_status = true;
            }
            CodecId::AdpcmImaWs => {
                if ed.len() >= 2 {
                    self.vqa_version = u16::from_le_bytes([ed[0], ed[1]]) as i32;
                }
                self.has_status = true;
            }
            _ => {}
        }
    }

    pub fn sample_fmt(&self) -> SampleFormat {
        self.params.sample_fmt
    }

    fn get_nb_samples(
        &self,
        gb: &mut ByteReader<'_>,
        mut buf_size: usize,
    ) -> Result<(usize, usize, bool)> {
        let ch = self.params.ch_layout.nb_channels;
        if ch == 0 || buf_size > (i32::MAX as usize) / 14 {
            return Ok((0, 0, false));
        }
        let ba = self.params.block_align.max(0) as usize;
        let bps = self.params.bits_per_coded_sample;
        let mut coded_samples: usize = 0;
        let mut has_coded = false;
        let mut approx = false;
        let nb_samples: usize;

        match self.params.codec_id {
            CodecId::AdpcmEaXas => {
                if buf_size < 76 * ch {
                    return Ok((0, 0, false));
                }
                nb_samples = 128;
            }
            CodecId::AdpcmImaQt => {
                if buf_size < 34 * ch {
                    return Ok((0, 0, false));
                }
                nb_samples = 64;
            }
            CodecId::AdpcmN64 => {
                nb_samples = (buf_size / 9) * 16;
            }
            CodecId::AdpcmCt
            | CodecId::AdpcmImaApc
            | CodecId::AdpcmImaCunning
            | CodecId::AdpcmImaEaSead
            | CodecId::AdpcmImaEscape
            | CodecId::AdpcmImaOki
            | CodecId::AdpcmImaWs
            | CodecId::AdpcmYamaha
            | CodecId::AdpcmAica
            | CodecId::AdpcmImaSsi
            | CodecId::AdpcmImaApm
            | CodecId::AdpcmImaAlp
            | CodecId::AdpcmImaMtf => {
                nb_samples = buf_size * 2 / ch;
            }
            CodecId::Adpcm4xm
            | CodecId::AdpcmAgm
            | CodecId::AdpcmImaAcorn
            | CodecId::AdpcmImaDat4
            | CodecId::AdpcmImaMoflex
            | CodecId::AdpcmImaIss
            | CodecId::AdpcmImaSmjpeg => {
                let hdr = 4 * ch;
                if buf_size < hdr {
                    return Ok((0, 0, false));
                }
                nb_samples = (buf_size - hdr) * 2 / ch;
            }
            CodecId::AdpcmImaAmv => {
                if buf_size < 8 {
                    return Ok((0, 0, false));
                }
                gb.skip(4);
                has_coded = true;
                coded_samples = gb.le32() as usize;
                nb_samples = ((buf_size - 8) * 2).min(coded_samples);
                gb.seek_set(0);
            }
            CodecId::AdpcmEa => {
                if buf_size < 12 {
                    return Ok((0, 0, false));
                }
                has_coded = true;
                let cs = gb.le32() as usize;
                coded_samples = cs - (cs % 28);
                nb_samples = (buf_size - 12) / if ch == 2 { 30 } else { 15 } * 28;
            }
            CodecId::AdpcmImaHvqm2 => {
                nb_samples = ((gb.peek_be64() >> 16) & 0xFFFF) as usize;
            }
            CodecId::AdpcmImaHvqm4 => {
                let fmt = gb.be16();
                let mut skip = 6usize;
                if fmt == 1 {
                    skip += 2 * ch;
                } else if fmt == 3 {
                    skip += 3 * ch;
                }
                gb.seek_set(0);
                if buf_size < skip {
                    return Ok((0, 0, false));
                }
                nb_samples = (buf_size - skip) * 2 / ch;
            }
            CodecId::AdpcmImaEaEacs => {
                if buf_size < 4 + 8 * ch {
                    return Ok((0, 0, false));
                }
                has_coded = true;
                coded_samples = gb.le32() as usize;
                nb_samples = (buf_size - (4 + 8 * ch)) * 2 / ch;
            }
            CodecId::AdpcmEaMaxisXa => {
                if buf_size < ch {
                    return Ok((0, 0, false));
                }
                nb_samples = (buf_size - ch) / ch * 2;
            }
            CodecId::AdpcmEaR1 | CodecId::AdpcmEaR2 | CodecId::AdpcmEaR3 => {
                has_coded = true;
                let hdr = match self.params.codec_id {
                    CodecId::AdpcmEaR1 => {
                        coded_samples = gb.le32() as usize;
                        4 + 9 * ch
                    }
                    CodecId::AdpcmEaR2 => {
                        coded_samples = gb.le32() as usize;
                        4 + 5 * ch
                    }
                    _ => {
                        coded_samples = gb.be32() as usize;
                        4 + 5 * ch
                    }
                };
                if buf_size < hdr {
                    return Err(Error::InvalidData("EA R1/R2/R3 packet too short".into()));
                }
                coded_samples -= coded_samples % 28;
                let mut n = (buf_size - hdr) * 2 / ch;
                n -= n % 28;
                nb_samples = n;
                approx = true;
            }
            CodecId::AdpcmImaDk3 => {
                if ba > 0 {
                    buf_size = buf_size.min(ba);
                }
                if buf_size < 16 {
                    return Ok((0, 0, false));
                }
                nb_samples = ((buf_size - 16) * 2 / 3 * 4) / ch;
            }
            CodecId::AdpcmImaDk4 => {
                if ba > 0 {
                    buf_size = buf_size.min(ba);
                }
                if buf_size < 4 * ch {
                    return Err(Error::InvalidData("ADPCM IMA DK4 short block".into()));
                }
                nb_samples = 1 + (buf_size - 4 * ch) * 2 / ch;
            }
            CodecId::AdpcmImaRad | CodecId::AdpcmImaPda => {
                if ba > 0 {
                    buf_size = buf_size.min(ba);
                }
                if buf_size < 4 * ch {
                    return Ok((0, 0, false));
                }
                nb_samples = (buf_size - 4 * ch) * 2 / ch;
            }
            CodecId::AdpcmImaMagix => {
                if ba > 0 {
                    buf_size = buf_size.min(ba);
                }
                if ch == 1 {
                    return Err(Error::Unsupported("mono ADPCM IMA Magix".into()));
                }
                if buf_size < 4 * ch {
                    return Ok((0, 0, false));
                }
                nb_samples = (buf_size - 4 * ch) * 2 / ch;
            }
            CodecId::AdpcmImaWav | CodecId::AdpcmImaXbox => {
                let idx = (bps - 2) as usize;
                let bsize = IMA_BLOCK_SIZES[idx];
                let bsamples = IMA_BLOCK_SAMPLES[idx];
                if ba > 0 {
                    buf_size = buf_size.min(ba);
                }
                if buf_size < 4 * ch {
                    return Err(Error::InvalidData("ADPCM IMA WAV/Xbox short block".into()));
                }
                nb_samples = 1 + (buf_size - 4 * ch) / (bsize * ch) * bsamples;
            }
            CodecId::AdpcmMs => {
                if ba > 0 {
                    buf_size = buf_size.min(ba);
                }
                if buf_size < 6 * ch {
                    return Ok((0, 0, false));
                }
                nb_samples = (buf_size - 6 * ch) * 2 / ch;
            }
            CodecId::AdpcmMtaf => {
                if ba > 0 {
                    buf_size = buf_size.min(ba);
                }
                if buf_size < 16 * (ch / 2) {
                    return Ok((0, 0, false));
                }
                nb_samples = (buf_size - 16 * (ch / 2)) * 2 / ch;
            }
            CodecId::AdpcmSbpro2 | CodecId::AdpcmSbpro3 | CodecId::AdpcmSbpro4 => {
                let spb = match self.params.codec_id {
                    CodecId::AdpcmSbpro2 => 4,
                    CodecId::AdpcmSbpro3 => 3,
                    _ => 2,
                };
                let mut n = 0usize;
                if self.status[0].step_index == 0 {
                    if buf_size < ch {
                        return Err(Error::InvalidData("SBPRO short initial packet".into()));
                    }
                    n += 1;
                    buf_size -= ch;
                }
                n += buf_size * spb / ch;
                nb_samples = n;
            }
            CodecId::AdpcmSwf => {
                if buf_size == 0 {
                    return Ok((0, 0, false));
                }
                let buf_bits = buf_size * 8 - 2;
                let nbits = ((gb.byte() >> 6) as usize) + 2;
                let block_hdr_size = 22 * ch;
                let block_size = block_hdr_size + nbits * ch * 4095;
                let nblocks = buf_bits / block_size;
                let bits_left = buf_bits - nblocks * block_size;
                let mut n = nblocks * 4096;
                if bits_left >= block_hdr_size {
                    n += 1 + (bits_left - block_hdr_size) / (nbits * ch);
                }
                nb_samples = n;
            }
            CodecId::AdpcmThp | CodecId::AdpcmThpLe => {
                if !self.params.extradata.is_empty() {
                    nb_samples = buf_size * 14 / (8 * ch);
                } else {
                    if buf_size < 8 + 36 * ch {
                        return Err(Error::InvalidData("ADPCM THP packet too short".into()));
                    }
                    has_coded = true;
                    gb.skip(4);
                    coded_samples = if self.params.codec_id == CodecId::AdpcmThpLe {
                        gb.le32() as usize
                    } else {
                        gb.be32() as usize
                    };
                    let rem = (buf_size - (8 + 36 * ch)) / ch;
                    let mut n = rem / 8 * 14;
                    if rem % 8 > 1 {
                        n += (rem % 8 - 1) * 2;
                    }
                    nb_samples = n;
                    approx = true;
                }
            }
            CodecId::AdpcmAfc => nb_samples = buf_size / (9 * ch) * 16,
            CodecId::AdpcmXa => nb_samples = (buf_size / 128) * 224 / ch,
            CodecId::AdpcmXmd => nb_samples = buf_size / (21 * ch) * 32,
            CodecId::AdpcmDtk | CodecId::AdpcmPsx => nb_samples = buf_size / (16 * ch) * 28,
            CodecId::AdpcmPsxc => {
                if buf_size < 1 {
                    return Ok((0, 0, false));
                }
                nb_samples = ((buf_size - 1) / ch) * 2;
            }
            CodecId::AdpcmRhetorex => nb_samples = buf_size * 2,
            CodecId::AdpcmArgo => nb_samples = (buf_size / ba) * 32,
            CodecId::AdpcmCircus | CodecId::AdpcmZork => nb_samples = buf_size / ch,
            CodecId::AdpcmSanyo => {
                if self.params.extradata.len() != 2 {
                    return Err(Error::InvalidData(
                        "ADPCM Sanyo missing 2-byte extradata".into(),
                    ));
                }
                nb_samples =
                    u16::from_le_bytes([self.params.extradata[0], self.params.extradata[1]])
                        as usize;
            }
            CodecId::AdpcmImaCitrix => {
                if buf_size < ba {
                    return Ok((0, 0, false));
                }
                nb_samples = (buf_size / ba) * (1 + ((ba / ch) - 4) * 4);
            }
            _ => return Err(Error::Unsupported("not an ADPCM codec".into())),
        }

        if has_coded && (coded_samples == 0 || coded_samples > nb_samples) {
            return Err(Error::InvalidData(
                "ADPCM coded sample count invalid".into(),
            ));
        }
        Ok((nb_samples, coded_samples, approx))
    }

    fn decode_block(&mut self, buf: &[u8], pkt_pts: i64) -> Result<(usize, AudioFrame)> {
        let mut gb = ByteReader::new(buf);
        let (nb_alloc, coded_samples, _approx) = self.get_nb_samples(&mut gb, buf.len())?;
        if nb_alloc == 0 {
            return Err(Error::InvalidData(
                "ADPCM invalid number of samples in packet".into(),
            ));
        }
        let channels = self.params.ch_layout.nb_channels;
        let st = usize::from(channels == 2);
        let planar = self.params.sample_fmt.is_planar();

        let mut nb_samples = if coded_samples > 0 {
            coded_samples
        } else {
            nb_alloc
        };
        let mut out_packed: Vec<i16> = if planar {
            Vec::new()
        } else {
            vec![0i16; nb_alloc * channels]
        };
        let mut out_planar: Vec<Vec<i16>> = if planar {
            (0..channels).map(|_| vec![0i16; nb_alloc]).collect()
        } else {
            Vec::new()
        };
        let mut out_idx = 0usize;

        match self.params.codec_id {
            CodecId::AdpcmImaQt => {
                for ch in 0..channels {
                    let cs = &mut self.status[ch];
                    let mut predictor = sign_extend(gb.be16() as u32, 16);
                    let step_index = (predictor & 0x7F) as i16;
                    predictor &= !0x7F;
                    if cs.step_index != step_index || (predictor - cs.predictor).abs() > 0x7F {
                        cs.step_index = step_index;
                        cs.predictor = predictor;
                    }
                    if cs.step_index as u16 > 88 {
                        return Err(Error::InvalidData("ADPCM IMA QT invalid step_index".into()));
                    }
                    let dst = &mut out_planar[ch];
                    for m in (0..64).step_by(2) {
                        let byte = gb.byte();
                        dst[m] = ima_qt_expand_nibble(cs, byte & 0x0F);
                        dst[m + 1] = ima_qt_expand_nibble(cs, byte >> 4);
                    }
                }
            }
            CodecId::AdpcmImaWav => {
                for ch in 0..channels {
                    let cs = &mut self.status[ch];
                    let pred = sign_extend(gb.le16() as u32, 16);
                    cs.predictor = pred;
                    out_planar[ch][0] = pred as i16;
                    cs.step_index = gb.byte() as i16;
                    gb.skip(1);
                    if cs.step_index as u16 > 88 {
                        return Err(Error::InvalidData(
                            "ADPCM IMA WAV invalid step_index".into(),
                        ));
                    }
                }
                let bps = self.params.bits_per_coded_sample as usize;
                if bps != 4 {
                    let samples_per_block = IMA_BLOCK_SAMPLES[bps - 2];
                    let block_size = IMA_BLOCK_SIZES[bps - 2];
                    let mut temp = [0u8; 20];
                    for n in 0..(nb_samples - 1) / samples_per_block {
                        for i in 0..channels {
                            let cs = &mut self.status[i];
                            let dst = &mut out_planar[i][1 + n * samples_per_block..];
                            for j in 0..block_size {
                                let idx = 4 * channels
                                    + block_size * n * channels
                                    + (j % 4)
                                    + (j / 4) * (channels * 4)
                                    + i * 4;
                                temp[j] = buf.get(idx).copied().unwrap_or(0);
                            }
                            let mut g = BitReaderLe::new(&temp[..block_size]);
                            for m in 0..samples_per_block {
                                dst[m] = ima_wav_expand_nibble(cs, &mut g, bps);
                            }
                        }
                    }
                    let ba = self.params.block_align.max(0) as usize;
                    if ba > channels * 4 {
                        gb.skip(ba - channels * 4);
                    }
                } else {
                    for n in 0..(nb_samples - 1) / 8 {
                        for i in 0..channels {
                            let cs = &mut self.status[i];
                            let dst = &mut out_planar[i][1 + n * 8..];
                            for m in (0..8).step_by(2) {
                                let v = gb.byte();
                                dst[m] = ima_qt_expand_nibble(cs, v & 0x0F);
                                dst[m + 1] = ima_qt_expand_nibble(cs, v >> 4);
                            }
                        }
                    }
                }
            }
            CodecId::AdpcmImaXbox => {
                for i in 0..channels {
                    let cs = &mut self.status[i];
                    let pred = sign_extend(gb.le16() as u32, 16);
                    cs.predictor = pred;
                    out_planar[i][0] = pred as i16;
                    cs.step_index = sign_extend(gb.le16() as u32, 16) as i16;
                    if cs.step_index as u16 > 88 {
                        return Err(Error::InvalidData(
                            "ADPCM IMA Xbox invalid step_index".into(),
                        ));
                    }
                }
                for n in 0..(nb_samples - 1) / 8 {
                    for i in 0..channels {
                        let cs = &mut self.status[i];
                        let dst = &mut out_planar[i][1 + n * 8..];
                        for m in (0..8).step_by(2) {
                            let v = gb.byte();
                            dst[m] = ima_expand_nibble(cs, v & 0x0F, 3);
                            dst[m + 1] = ima_expand_nibble(cs, v >> 4, 3);
                        }
                    }
                }
                nb_samples -= 1;
            }
            CodecId::Adpcm4xm => {
                for i in 0..channels {
                    self.status[i].predictor = sign_extend(gb.le16() as u32, 16);
                }
                for i in 0..channels {
                    self.status[i].step_index = sign_extend(gb.le16() as u32, 16) as i16;
                    if self.status[i].step_index as u16 > 88 {
                        return Err(Error::InvalidData("ADPCM 4XM invalid step_index".into()));
                    }
                }
                for i in 0..channels {
                    let cs = &mut self.status[i];
                    let dst = &mut out_planar[i];
                    for n in 0..(nb_samples >> 1) {
                        let v = gb.byte();
                        dst[n * 2] = ima_expand_nibble(cs, v & 0x0F, 4);
                        dst[n * 2 + 1] = ima_expand_nibble(cs, v >> 4, 4);
                    }
                }
            }
            CodecId::AdpcmAgm => {
                for i in 0..channels {
                    self.status[i].predictor = sign_extend(gb.le16() as u32, 16);
                }
                for i in 0..channels {
                    self.status[i].step = sign_extend(gb.le16() as u32, 16);
                }
                for _ in 0..(nb_samples >> (1 - st)) {
                    let v = gb.byte();
                    out_packed[out_idx] = agm_expand_nibble(&mut self.status[0], v & 0xF);
                    out_idx += 1;
                    out_packed[out_idx] = agm_expand_nibble(&mut self.status[st], v >> 4);
                    out_idx += 1;
                }
            }
            CodecId::AdpcmMs => {
                if channels > 2 {
                    for ch in 0..channels {
                        let dst = &mut out_planar[ch];
                        let bp = gb.byte() as usize;
                        if bp > 6 {
                            return Err(Error::InvalidData(
                                "ADPCM MS invalid block_predictor".into(),
                            ));
                        }
                        let cs = &mut self.status[ch];
                        cs.coeff1 = ADAPT_COEFF1[bp] as i32;
                        cs.coeff2 = ADAPT_COEFF2[bp] as i32;
                        cs.idelta = sign_extend(gb.le16() as u32, 16);
                        cs.sample1 = sign_extend(gb.le16() as u32, 16);
                        cs.sample2 = sign_extend(gb.le16() as u32, 16);
                        dst[0] = cs.sample2 as i16;
                        dst[1] = cs.sample1 as i16;
                        let mut k = 2usize;
                        for _ in 0..((nb_samples - 2) >> 1) {
                            let byte = gb.byte();
                            dst[k] = ms_expand_nibble(cs, byte >> 4);
                            dst[k + 1] = ms_expand_nibble(cs, byte & 0x0F);
                            k += 2;
                        }
                    }
                } else {
                    let bp0 = gb.byte() as usize;
                    if bp0 > 6 {
                        return Err(Error::InvalidData(
                            "ADPCM MS invalid block_predictor[0]".into(),
                        ));
                    }
                    self.status[0].coeff1 = ADAPT_COEFF1[bp0] as i32;
                    self.status[0].coeff2 = ADAPT_COEFF2[bp0] as i32;
                    if st != 0 {
                        let bp1 = gb.byte() as usize;
                        if bp1 > 6 {
                            return Err(Error::InvalidData(
                                "ADPCM MS invalid block_predictor[1]".into(),
                            ));
                        }
                        self.status[1].coeff1 = ADAPT_COEFF1[bp1] as i32;
                        self.status[1].coeff2 = ADAPT_COEFF2[bp1] as i32;
                    }
                    self.status[0].idelta = sign_extend(gb.le16() as u32, 16);
                    if st != 0 {
                        self.status[1].idelta = sign_extend(gb.le16() as u32, 16);
                    }
                    self.status[0].sample1 = sign_extend(gb.le16() as u32, 16);
                    if st != 0 {
                        self.status[1].sample1 = sign_extend(gb.le16() as u32, 16);
                    }
                    self.status[0].sample2 = sign_extend(gb.le16() as u32, 16);
                    if st != 0 {
                        self.status[1].sample2 = sign_extend(gb.le16() as u32, 16);
                    }
                    out_packed[out_idx] = self.status[0].sample2 as i16;
                    out_idx += 1;
                    if st != 0 {
                        out_packed[out_idx] = self.status[1].sample2 as i16;
                        out_idx += 1;
                    }
                    out_packed[out_idx] = self.status[0].sample1 as i16;
                    out_idx += 1;
                    if st != 0 {
                        out_packed[out_idx] = self.status[1].sample1 as i16;
                        out_idx += 1;
                    }
                    for _ in 0..((nb_samples - 2) >> (1 - st)) {
                        let byte = gb.byte();
                        out_packed[out_idx] = ms_expand_nibble(&mut self.status[0], byte >> 4);
                        out_idx += 1;
                        out_packed[out_idx] = ms_expand_nibble(&mut self.status[st], byte & 0x0F);
                        out_idx += 1;
                    }
                }
            }
            CodecId::AdpcmMtaf => {
                for ch in (0..channels).step_by(2) {
                    gb.skip(4);
                    self.status[ch].step = (gb.le16() & 0x1F) as i32;
                    self.status[ch + 1].step = (gb.le16() & 0x1F) as i32;
                    self.status[ch].predictor = sign_extend(gb.le16() as u32, 16);
                    gb.skip(2);
                    self.status[ch + 1].predictor = sign_extend(gb.le16() as u32, 16);
                    gb.skip(2);
                    for n in (0..nb_samples).step_by(2) {
                        let v = gb.byte();
                        out_planar[ch][n] = mtaf_expand_nibble(&mut self.status[ch], v & 0x0F);
                        out_planar[ch][n + 1] = mtaf_expand_nibble(&mut self.status[ch], v >> 4);
                    }
                    for n in (0..nb_samples).step_by(2) {
                        let v = gb.byte();
                        out_planar[ch + 1][n] =
                            mtaf_expand_nibble(&mut self.status[ch + 1], v & 0x0F);
                        out_planar[ch + 1][n + 1] =
                            mtaf_expand_nibble(&mut self.status[ch + 1], v >> 4);
                    }
                }
            }
            CodecId::AdpcmImaDk4 => {
                for ch in 0..channels {
                    let cs = &mut self.status[ch];
                    let pred = sign_extend(gb.le16() as u32, 16);
                    cs.predictor = pred;
                    out_packed[out_idx] = pred as i16;
                    out_idx += 1;
                    cs.step_index = sign_extend(gb.le16() as u32, 16) as i16;
                    if cs.step_index as u16 > 88 {
                        return Err(Error::InvalidData(
                            "ADPCM IMA DK4 invalid step_index".into(),
                        ));
                    }
                }
                for _ in 0..((nb_samples - 1) >> (1 - st)) {
                    let v = gb.byte();
                    out_packed[out_idx] = ima_expand_nibble(&mut self.status[0], v >> 4, 3);
                    out_idx += 1;
                    out_packed[out_idx] = ima_expand_nibble(&mut self.status[st], v & 0x0F, 3);
                    out_idx += 1;
                }
            }
            CodecId::AdpcmImaDk3 => {
                let mut last_byte = 0u8;
                let mut decode_top_next = false;
                let end = channels * nb_samples;
                gb.skip(10);
                self.status[0].predictor = sign_extend(gb.le16() as u32, 16);
                self.status[1].predictor = sign_extend(gb.le16() as u32, 16);
                self.status[0].step_index = gb.byte() as i16;
                self.status[1].step_index = gb.byte() as i16;
                if self.status[0].step_index as u16 > 88 || self.status[1].step_index as u16 > 88 {
                    return Err(Error::InvalidData(
                        "ADPCM IMA DK3 invalid step_index".into(),
                    ));
                }
                let mut next_nib = |gb: &mut ByteReader<'_>| -> u8 {
                    if decode_top_next {
                        decode_top_next = false;
                        last_byte >> 4
                    } else {
                        last_byte = gb.byte();
                        decode_top_next = true;
                        last_byte & 0x0F
                    }
                };
                while out_idx + 4 <= end {
                    let n0 = next_nib(&mut gb);
                    ima_expand_nibble(&mut self.status[0], n0, 3);
                    let n1 = next_nib(&mut gb);
                    ima_expand_nibble(&mut self.status[1], n1, 3);
                    out_packed[out_idx] = self.status[0]
                        .predictor
                        .wrapping_add(self.status[1].predictor)
                        as i16;
                    out_packed[out_idx + 1] = self.status[0]
                        .predictor
                        .wrapping_sub(self.status[1].predictor)
                        as i16;
                    let n2 = next_nib(&mut gb);
                    ima_expand_nibble(&mut self.status[0], n2, 3);
                    out_packed[out_idx + 2] = self.status[0]
                        .predictor
                        .wrapping_add(self.status[1].predictor)
                        as i16;
                    out_packed[out_idx + 3] = self.status[0]
                        .predictor
                        .wrapping_sub(self.status[1].predictor)
                        as i16;
                    out_idx += 4;
                }
                if gb.tell() & 1 != 0 {
                    gb.skip(1);
                }
            }
            CodecId::AdpcmImaMagix => {
                for ch in 0..channels {
                    let cs = &mut self.status[ch];
                    cs.predictor = sign_extend(gb.le16() as u32, 16);
                    cs.step_index = sign_extend(gb.le16() as u32, 16) as i16;
                    if cs.step_index as u16 > 88 {
                        return Err(Error::InvalidData(
                            "ADPCM IMA Magix invalid step_index".into(),
                        ));
                    }
                }
                for _ in 0..(channels * nb_samples / 16) {
                    let mut v0 = gb.le32();
                    let mut v1 = gb.le32();
                    for _ in 0..8 {
                        out_packed[out_idx] =
                            ima_expand_nibble(&mut self.status[0], (v0 & 15) as u8, 3);
                        out_packed[out_idx + 1] =
                            ima_expand_nibble(&mut self.status[1], (v1 & 15) as u8, 3);
                        v0 >>= 4;
                        v1 >>= 4;
                        out_idx += 2;
                    }
                }
            }
            CodecId::AdpcmImaIss => {
                for ch in 0..channels {
                    let cs = &mut self.status[ch];
                    cs.predictor = sign_extend(gb.le16() as u32, 16);
                    cs.step_index = sign_extend(gb.le16() as u32, 16) as i16;
                    if cs.step_index as u16 > 88 {
                        return Err(Error::InvalidData(
                            "ADPCM IMA ISS invalid step_index".into(),
                        ));
                    }
                }
                for _ in 0..(nb_samples >> (1 - st)) {
                    let v = gb.byte();
                    let (v1, v2) = if st != 0 {
                        (v >> 4, v & 0x0F)
                    } else {
                        (v & 0x0F, v >> 4)
                    };
                    out_packed[out_idx] = ima_expand_nibble(&mut self.status[0], v1, 3);
                    out_packed[out_idx + 1] = ima_expand_nibble(&mut self.status[st], v2, 3);
                    out_idx += 2;
                }
            }
            CodecId::AdpcmImaMoflex => {
                for ch in 0..channels {
                    let cs = &mut self.status[ch];
                    cs.step_index = sign_extend(gb.le16() as u32, 16) as i16;
                    cs.predictor = sign_extend(gb.le16() as u32, 16);
                    if cs.step_index as u16 > 88 {
                        return Err(Error::InvalidData(
                            "ADPCM IMA MOFLEX invalid step_index".into(),
                        ));
                    }
                }
                for sf in 0..nb_samples / 256 {
                    for ch in 0..channels {
                        let dst = &mut out_planar[ch][256 * sf..];
                        for n in (0..256).step_by(2) {
                            let v = gb.byte();
                            dst[n] = ima_expand_nibble(&mut self.status[ch], v & 0x0F, 3);
                            dst[n + 1] = ima_expand_nibble(&mut self.status[ch], v >> 4, 3);
                        }
                    }
                }
            }
            CodecId::AdpcmImaDat4 => {
                for ch in 0..channels {
                    gb.skip(4);
                    let dst = &mut out_planar[ch];
                    for n in (0..nb_samples).step_by(2) {
                        let v = gb.byte();
                        dst[n] = ima_expand_nibble(&mut self.status[ch], v >> 4, 3);
                        dst[n + 1] = ima_expand_nibble(&mut self.status[ch], v & 0x0F, 3);
                    }
                }
            }
            CodecId::AdpcmImaApc => {
                for _ in 0..(nb_samples >> (1 - st)) {
                    let v = gb.byte();
                    out_packed[out_idx] = ima_expand_nibble(&mut self.status[0], v >> 4, 3);
                    out_packed[out_idx + 1] = ima_expand_nibble(&mut self.status[st], v & 0x0F, 3);
                    out_idx += 2;
                }
            }
            CodecId::AdpcmImaHvqm2 => {
                let format = gb.be16();
                gb.skip(4);
                let mut to_do = nb_samples;
                for ch in 0..channels {
                    if format == 0 {
                        let tmp = gb.be16() as u32;
                        self.status[ch].predictor = sign_extend(tmp & 0xFF80, 16);
                        self.status[ch].step_index = (tmp & 0x7F) as i16;
                        out_packed[out_idx] = self.status[ch].predictor as i16;
                        out_idx += 1;
                        to_do = to_do.saturating_sub(1);
                    }
                    self.status[ch].step_index = self.status[ch].step_index.clamp(0, 88);
                }
                let mut nibble = 0u8;
                for i in 0..to_do {
                    if i & 1 == 0 {
                        nibble = gb.byte();
                        out_packed[out_idx] =
                            ima_qt_expand_nibble(&mut self.status[st], nibble >> 4);
                    } else {
                        out_packed[out_idx] =
                            ima_qt_expand_nibble(&mut self.status[0], nibble & 0xF);
                    }
                    out_idx += 1;
                }
                gb.seek_end();
            }
            CodecId::AdpcmImaHvqm4 => {
                let format = gb.be16();
                gb.skip(4);
                let mut to_do = nb_samples;
                for ch in 0..channels {
                    match format {
                        1 => {
                            let tmp = gb.be16() as u32;
                            self.status[ch].predictor = sign_extend(tmp & 0xFF80, 16);
                            self.status[ch].step_index = (tmp & 0x7F) as i16;
                        }
                        3 => {
                            let tmp = gb.be16() as u32;
                            self.status[ch].predictor = sign_extend(tmp, 16);
                            self.status[ch].step_index = gb.byte() as i16;
                        }
                        _ => {}
                    }
                    self.status[ch].step_index = self.status[ch].step_index.clamp(0, 88);
                }
                if format == 1 || format == 3 {
                    for ch in 0..channels {
                        out_packed[out_idx] = self.status[st - ch].predictor as i16;
                        out_idx += 1;
                    }
                    to_do = to_do.saturating_sub(1);
                }
                let step = 1 + usize::from(st == 0);
                let mut i = 0usize;
                while i < to_do {
                    let nibble = gb.byte();
                    out_packed[out_idx] = ima_qt_expand_nibble(&mut self.status[st], nibble & 0xF);
                    out_packed[out_idx + 1] =
                        ima_qt_expand_nibble(&mut self.status[0], nibble >> 4);
                    out_idx += 2;
                    i += step;
                }
                gb.seek_end();
            }
            CodecId::AdpcmImaSsi => {
                for _ in 0..(nb_samples >> (1 - st)) {
                    let v = gb.byte();
                    out_packed[out_idx] = ima_qt_expand_nibble(&mut self.status[0], v >> 4);
                    out_packed[out_idx + 1] = ima_qt_expand_nibble(&mut self.status[st], v & 0x0F);
                    out_idx += 2;
                }
            }
            CodecId::AdpcmImaApm => {
                for _ in 0..nb_samples / 2 {
                    for ch in 0..channels {
                        let v = gb.byte();
                        out_packed[out_idx] = ima_qt_expand_nibble(&mut self.status[ch], v >> 4);
                        out_idx += 1;
                        out_packed[out_idx + st] =
                            ima_qt_expand_nibble(&mut self.status[ch], v & 0x0F);
                    }
                    out_idx += channels;
                }
            }
            CodecId::AdpcmImaAlp => {
                for _ in 0..nb_samples / 2 {
                    for ch in 0..channels {
                        let v = gb.byte();
                        out_packed[out_idx] =
                            ima_alp_expand_nibble(&mut self.status[ch], v >> 4, 2);
                        out_idx += 1;
                        out_packed[out_idx + st] =
                            ima_alp_expand_nibble(&mut self.status[ch], v & 0x0F, 2);
                    }
                    out_idx += channels;
                }
            }
            CodecId::AdpcmImaCunning => {
                for ch in 0..channels {
                    let dst = &mut out_planar[ch];
                    for n in 0..nb_samples / 2 {
                        let v = gb.byte();
                        dst[n * 2] = ima_cunning_expand_nibble(&mut self.status[ch], v & 0x0F);
                        dst[n * 2 + 1] = ima_cunning_expand_nibble(&mut self.status[ch], v >> 4);
                    }
                }
            }
            CodecId::AdpcmImaOki => {
                for _ in 0..(nb_samples >> (1 - st)) {
                    let v = gb.byte();
                    out_packed[out_idx] = ima_oki_expand_nibble(&mut self.status[0], v >> 4);
                    out_packed[out_idx + 1] = ima_oki_expand_nibble(&mut self.status[st], v & 0x0F);
                    out_idx += 2;
                }
            }
            CodecId::AdpcmImaRad => {
                for ch in 0..channels {
                    let cs = &mut self.status[ch];
                    cs.step_index = sign_extend(gb.le16() as u32, 16) as i16;
                    cs.predictor = sign_extend(gb.le16() as u32, 16);
                    if cs.step_index as u16 > 88 {
                        return Err(Error::InvalidData(
                            "ADPCM IMA RAD invalid step_index".into(),
                        ));
                    }
                }
                for _ in 0..nb_samples / 2 {
                    let mut b = [0u8; 2];
                    b[0] = gb.byte();
                    if st != 0 {
                        b[1] = gb.byte();
                    }
                    for ch in 0..channels {
                        out_packed[out_idx] =
                            ima_expand_nibble(&mut self.status[ch], b[ch] & 0x0F, 3);
                        out_idx += 1;
                    }
                    for ch in 0..channels {
                        out_packed[out_idx] =
                            ima_expand_nibble(&mut self.status[ch], b[ch] >> 4, 3);
                        out_idx += 1;
                    }
                }
            }
            CodecId::AdpcmImaWs => {
                if self.vqa_version == 3 {
                    for ch in 0..channels {
                        let dst = &mut out_planar[ch];
                        for n in 0..nb_samples / 2 {
                            let v = gb.byte();
                            dst[n * 2] = ima_expand_nibble(&mut self.status[ch], v & 0x0F, 3);
                            dst[n * 2 + 1] = ima_expand_nibble(&mut self.status[ch], v >> 4, 3);
                        }
                    }
                } else {
                    for _ in 0..nb_samples / 2 {
                        for ch in 0..channels {
                            let v = gb.byte();
                            out_packed[out_idx] =
                                ima_expand_nibble(&mut self.status[ch], v & 0x0F, 3);
                            out_idx += 1;
                            out_packed[out_idx + st] =
                                ima_expand_nibble(&mut self.status[ch], v >> 4, 3);
                        }
                        out_idx += channels;
                    }
                }
                gb.seek_end();
            }
            CodecId::AdpcmXmd => {
                let mut block = 0usize;
                while gb.left() >= 21 * channels {
                    for ch in 0..channels {
                        let out = &mut out_planar[ch][block * 32..];
                        let mut hist1 = sign_extend(gb.le16() as u32, 16) as i16;
                        let mut hist0 = sign_extend(gb.le16() as u32, 16) as i16;
                        let scale = gb.le16() as i32;
                        out[0] = hist1;
                        out[1] = hist0;
                        for n in 0..15 {
                            let byte = gb.byte() as u32;
                            let n0 = sign_extend(byte & 15, 4);
                            let n1 = sign_extend(byte >> 4, 4);
                            let s0 = (n0 * scale
                                + ((hist0 as i32 * 3667 - hist1 as i32 * 1642) >> 11))
                                as i16;
                            out[2 + n * 2] = s0;
                            hist1 = hist0;
                            hist0 = s0;
                            let s1 = (n1 * scale
                                + ((hist0 as i32 * 3667 - hist1 as i32 * 1642) >> 11))
                                as i16;
                            out[2 + n * 2 + 1] = s1;
                            hist1 = hist0;
                            hist0 = s1;
                        }
                    }
                    block += 1;
                }
                gb.seek_end();
            }
            CodecId::AdpcmXa => {
                let spb = 28 * (3 - channels) * 4;
                let mut sample_offset = 0usize;
                while gb.left() >= 128 {
                    let blk = &buf[gb.tell()..gb.tell() + 128];
                    let mut off0 = sample_offset;
                    let mut off1 = if channels == 1 {
                        sample_offset + 28
                    } else {
                        sample_offset
                    };
                    for i in 0..4 {
                        let b0 = blk[4 + i * 2];
                        let shift0 = (12 - (b0 & 15) as i32).max(0);
                        let f0_idx = if ((b0 >> 4) as usize) < XA_ADPCM_TABLE.len() {
                            (b0 >> 4) as usize
                        } else {
                            0
                        };
                        let (f0, f1) = (
                            XA_ADPCM_TABLE[f0_idx][0] as i32,
                            XA_ADPCM_TABLE[f0_idx][1] as i32,
                        );
                        let mut s1 = self.status[0].sample1;
                        let mut s2 = self.status[0].sample2;
                        for j in 0..28 {
                            let d = blk[16 + i + j * 4] as u32;
                            let t = sign_extend(d, 4);
                            let s = t * (1 << shift0) + ((s1 * f0 + s2 * f1 + 32) >> 6);
                            s2 = s1;
                            s1 = clip_i16(s) as i32;
                            out_planar[0][off0 + j] = s1 as i16;
                        }
                        if channels == 2 {
                            self.status[0].sample1 = s1;
                            self.status[0].sample2 = s2;
                            s1 = self.status[1].sample1;
                            s2 = self.status[1].sample2;
                        }
                        let b1 = blk[5 + i * 2];
                        let raw_shift1 = 12 - (b1 & 15) as i32;
                        let raw_f1_idx = (b1 >> 4) as usize;
                        let f1_idx = if raw_f1_idx >= XA_ADPCM_TABLE.len() || raw_shift1 < 0 {
                            0
                        } else {
                            raw_f1_idx
                        };
                        let shift1 = raw_shift1.max(0);
                        let (g0, g1) = (
                            XA_ADPCM_TABLE[f1_idx][0] as i32,
                            XA_ADPCM_TABLE[f1_idx][1] as i32,
                        );
                        for j in 0..28 {
                            let d = blk[16 + i + j * 4] as u32;
                            let t = sign_extend(d >> 4, 4);
                            let s = t * (1 << shift1) + ((s1 * g0 + s2 * g1 + 32) >> 6);
                            s2 = s1;
                            s1 = clip_i16(s) as i32;
                            if channels == 2 {
                                out_planar[1][off1 + j] = s1 as i16;
                            } else {
                                out_planar[0][off1 + j] = s1 as i16;
                            }
                        }
                        if channels == 2 {
                            self.status[1].sample1 = s1;
                            self.status[1].sample2 = s2;
                        } else {
                            self.status[0].sample1 = s1;
                            self.status[0].sample2 = s2;
                        }
                        off0 += 28 * (3 - channels);
                        off1 += 28 * (3 - channels);
                    }
                    gb.skip(128);
                    sample_offset += spb;
                }
                gb.seek_end();
            }
            CodecId::AdpcmImaEscape => {
                for _ in 0..(nb_samples >> (1 - st)) {
                    let byte = gb.byte();
                    out_packed[out_idx] = ima_escape_expand_nibble(&mut self.status[0], byte >> 4);
                    out_packed[out_idx + 1] =
                        ima_escape_expand_nibble(&mut self.status[st], byte & 0xF);
                    out_idx += 2;
                }
            }
            CodecId::AdpcmImaEaEacs => {
                for i in 0..=st {
                    self.status[i].step_index = gb.le32() as i16;
                    if self.status[i].step_index as u16 > 88 {
                        return Err(Error::InvalidData(
                            "ADPCM IMA EA EACS invalid step_index".into(),
                        ));
                    }
                }
                for i in 0..=st {
                    let p = gb.le32() as i32;
                    if (p as i64).abs() > (1 << 16) {
                        return Err(Error::InvalidData(
                            "ADPCM IMA EA EACS predictor overflow".into(),
                        ));
                    }
                    self.status[i].predictor = p;
                }
                for _ in 0..(nb_samples >> (1 - st)) {
                    let byte = gb.byte();
                    out_packed[out_idx] = ima_expand_nibble(&mut self.status[0], byte >> 4, 3);
                    out_packed[out_idx + 1] =
                        ima_expand_nibble(&mut self.status[st], byte & 0x0F, 3);
                    out_idx += 2;
                }
            }
            CodecId::AdpcmImaEaSead => {
                for _ in 0..(nb_samples >> (1 - st)) {
                    let byte = gb.byte();
                    out_packed[out_idx] = ima_expand_nibble(&mut self.status[0], byte >> 4, 6);
                    out_packed[out_idx + 1] =
                        ima_expand_nibble(&mut self.status[st], byte & 0x0F, 6);
                    out_idx += 2;
                }
            }
            CodecId::AdpcmEa => {
                if channels != 1 && channels != 2 {
                    return Err(Error::InvalidData("ADPCM EA invalid channel count".into()));
                }
                let mut cur_l = sign_extend(gb.le16() as u32, 16);
                let mut prev_l = sign_extend(gb.le16() as u32, 16);
                let mut cur_r = sign_extend(gb.le16() as u32, 16);
                let mut prev_r = sign_extend(gb.le16() as u32, 16);
                for _ in 0..nb_samples / 28 {
                    let mut byte = gb.byte() as usize;
                    let coeff1l = EA_ADPCM_TABLE[byte >> 4] as i32;
                    let coeff2l = EA_ADPCM_TABLE[(byte >> 4) + 4] as i32;
                    let coeff1r = EA_ADPCM_TABLE[byte & 0x0F] as i32;
                    let coeff2r = EA_ADPCM_TABLE[(byte & 0x0F) + 4] as i32;
                    let (shift_l, shift_r) = if channels == 2 {
                        byte = gb.byte() as usize;
                        (20 - (byte >> 4) as i32, 20 - (byte & 0x0F) as i32)
                    } else {
                        (20 - (byte & 0x0F) as i32, 0)
                    };
                    let inner = if channels == 2 { 28 } else { 14 };
                    for _ in 0..inner {
                        let b = gb.byte() as u32;
                        let mut nl = sign_extend(b >> 4, 4).wrapping_shl(shift_l as u32);
                        nl = (nl
                            .wrapping_add(cur_l * coeff1l)
                            .wrapping_add(prev_l * coeff2l)
                            + 0x80)
                            >> 8;
                        prev_l = cur_l;
                        cur_l = clip_i16(nl) as i32;
                        out_packed[out_idx] = cur_l as i16;
                        out_idx += 1;

                        if channels == 2 {
                            let mut nr = sign_extend(b, 4).wrapping_shl(shift_r as u32);
                            nr = (nr
                                .wrapping_add(cur_r * coeff1r)
                                .wrapping_add(prev_r * coeff2r)
                                + 0x80)
                                >> 8;
                            prev_r = cur_r;
                            cur_r = clip_i16(nr) as i32;
                            out_packed[out_idx] = cur_r as i16;
                            out_idx += 1;
                        } else {
                            let mut nl2 = sign_extend(b, 4).wrapping_shl(shift_l as u32);
                            nl2 = (nl2
                                .wrapping_add(cur_l * coeff1l)
                                .wrapping_add(prev_l * coeff2l)
                                + 0x80)
                                >> 8;
                            prev_l = cur_l;
                            cur_l = clip_i16(nl2) as i32;
                            out_packed[out_idx] = cur_l as i16;
                            out_idx += 1;
                        }
                    }
                }
                gb.skip(if channels == 2 { 2 } else { 3 });
            }
            CodecId::AdpcmEaMaxisXa => {
                let mut coeff = [[0i32; 2]; 2];
                let mut shift = [0i32; 2];
                for ch in 0..channels {
                    let byte = gb.byte() as usize;
                    coeff[ch][0] = EA_ADPCM_TABLE[byte >> 4] as i32;
                    coeff[ch][1] = EA_ADPCM_TABLE[(byte >> 4) + 4] as i32;
                    shift[ch] = 20 - (byte & 0x0F) as i32;
                }
                for _ in 0..nb_samples / 2 {
                    let mut b = [0u8; 2];
                    b[0] = gb.byte();
                    if st != 0 {
                        b[1] = gb.byte();
                    }
                    for sh in [4u32, 0u32] {
                        for ch in 0..channels {
                            let mut s =
                                sign_extend((b[ch] >> sh) as u32, 4).wrapping_shl(shift[ch] as u32);
                            s = (s
                                .wrapping_add(self.status[ch].sample1 * coeff[ch][0])
                                .wrapping_add(self.status[ch].sample2 * coeff[ch][1])
                                + 0x80)
                                >> 8;
                            self.status[ch].sample2 = self.status[ch].sample1;
                            self.status[ch].sample1 = clip_i16(s) as i32;
                            out_packed[out_idx] = self.status[ch].sample1 as i16;
                            out_idx += 1;
                        }
                    }
                }
                gb.seek_end();
            }
            CodecId::AdpcmEaR1 | CodecId::AdpcmEaR2 | CodecId::AdpcmEaR3 => {
                let be = self.params.codec_id == CodecId::AdpcmEaR3;
                let mut offsets = [0usize; 6];
                for ch in 0..channels {
                    let raw = if be { gb.be32() } else { gb.le32() };
                    offsets[ch] = (raw as usize).wrapping_add((channels + 1) * 4);
                }
                let mut count = 0usize;
                for ch in 0..channels {
                    gb.seek_set(offsets[ch]);
                    let dst = &mut out_planar[ch];
                    let mut pos = 0usize;
                    let (mut cur_s, mut prev_s) = if self.params.codec_id == CodecId::AdpcmEaR1 {
                        (
                            sign_extend(gb.le16() as u32, 16),
                            sign_extend(gb.le16() as u32, 16),
                        )
                    } else {
                        (self.status[ch].predictor, self.status[ch].prev_sample)
                    };
                    let mut c1 = 0usize;
                    while c1 < nb_samples / 28 {
                        let mut byte = gb.byte();
                        if byte == 0xEE {
                            cur_s = sign_extend(gb.be16() as u32, 16);
                            prev_s = sign_extend(gb.be16() as u32, 16);
                            for _ in 0..28 {
                                dst[pos] = sign_extend(gb.be16() as u32, 16) as i16;
                                pos += 1;
                            }
                        } else {
                            let coeff1 = EA_ADPCM_TABLE[(byte >> 4) as usize] as i32;
                            let coeff2 = EA_ADPCM_TABLE[((byte >> 4) as usize) + 4] as i32;
                            let shift = 20 - (byte & 0x0F) as u32;
                            for c2 in 0..28 {
                                let ns = if c2 & 1 != 0 {
                                    (sign_extend(byte as u32, 4) as u32).wrapping_shl(shift) as i32
                                } else {
                                    byte = gb.byte();
                                    (sign_extend((byte >> 4) as u32, 4) as u32).wrapping_shl(shift)
                                        as i32
                                };
                                let s = clip_i16(
                                    (ns.wrapping_add(cur_s * coeff1)
                                        .wrapping_add(prev_s * coeff2))
                                        >> 8,
                                ) as i32;
                                prev_s = cur_s;
                                cur_s = s;
                                dst[pos] = cur_s as i16;
                                pos += 1;
                            }
                        }
                        c1 += 1;
                    }
                    count = count.max(c1);
                    if self.params.codec_id != CodecId::AdpcmEaR1 {
                        self.status[ch].predictor = cur_s;
                        self.status[ch].prev_sample = prev_s;
                    }
                }
                nb_samples = count * 28;
                gb.seek_end();
            }
            CodecId::AdpcmEaXas => {
                for ch in 0..channels {
                    let mut coeff = [[0i32; 4]; 2];
                    let mut shift = [0u32; 4];
                    let dst = &mut out_planar[ch];
                    for n in 0..4 {
                        let base = n * 32;
                        let val = sign_extend(gb.le16() as u32, 16);
                        coeff[0][n] = EA_ADPCM_TABLE[(val & 0x0F) as usize] as i32;
                        coeff[1][n] = EA_ADPCM_TABLE[((val & 0x0F) + 4) as usize] as i32;
                        dst[base] = (val & !0x0F) as i16;
                        let val2 = sign_extend(gb.le16() as u32, 16);
                        shift[n] = (20 - (val2 & 0x0F)) as u32;
                        dst[base + 1] = (val2 & !0x0F) as i16;
                    }
                    for m in (2..32).step_by(2) {
                        for n in 0..4 {
                            let base = n * 32 + m;
                            let byte = gb.byte() as u32;
                            let level0 = sign_extend(byte >> 4, 4).wrapping_shl(shift[n]);
                            let pred0 = dst[base - 1] as i32 * coeff[0][n]
                                + dst[base - 2] as i32 * coeff[1][n];
                            dst[base] = clip_i16((level0.wrapping_add(pred0) + 0x80) >> 8);
                            let level1 = sign_extend(byte, 4).wrapping_shl(shift[n]);
                            let pred1 =
                                dst[base] as i32 * coeff[0][n] + dst[base - 1] as i32 * coeff[1][n];
                            dst[base + 1] = clip_i16((level1.wrapping_add(pred1) + 0x80) >> 8);
                        }
                    }
                }
            }
            CodecId::AdpcmImaAcorn => {
                for ch in 0..channels {
                    let cs = &mut self.status[ch];
                    cs.predictor = sign_extend(gb.le16() as u32, 16);
                    cs.step_index = (gb.le16() & 0xFF) as i16;
                    if cs.step_index as u16 > 88 {
                        return Err(Error::InvalidData(
                            "ADPCM IMA Acorn invalid step_index".into(),
                        ));
                    }
                }
                for _ in 0..(nb_samples >> (1 - st)) {
                    let byte = gb.byte();
                    out_packed[out_idx] = ima_expand_nibble(&mut self.status[0], byte & 0x0F, 3);
                    out_packed[out_idx + 1] = ima_expand_nibble(&mut self.status[st], byte >> 4, 3);
                    out_idx += 2;
                }
            }
            CodecId::AdpcmImaAmv => {
                self.status[0].predictor = sign_extend(gb.le16() as u32, 16);
                self.status[0].step_index = gb.byte() as i16;
                gb.skip(5);
                if self.status[0].step_index as u16 > 88 {
                    return Err(Error::InvalidData(
                        "ADPCM IMA AMV invalid step_index".into(),
                    ));
                }
                for _ in 0..(nb_samples >> 1) {
                    let v = gb.byte();
                    out_packed[out_idx] = ima_expand_nibble(&mut self.status[0], v >> 4, 3);
                    out_packed[out_idx + 1] = ima_expand_nibble(&mut self.status[0], v & 0xF, 3);
                    out_idx += 2;
                }
                if nb_samples & 1 != 0 {
                    let v = gb.byte();
                    out_packed[out_idx] = ima_expand_nibble(&mut self.status[0], v >> 4, 3);
                }
            }
            CodecId::AdpcmImaPda => {
                for i in 0..channels {
                    self.status[i].predictor = sign_extend(gb.le16() as u32, 16);
                    self.status[i].step_index = gb.byte() as i16;
                    gb.skip(1);
                    if self.status[i].step_index as u16 > 88 {
                        return Err(Error::InvalidData(
                            "ADPCM IMA PDA invalid step_index".into(),
                        ));
                    }
                }
                for _ in 0..(nb_samples >> (1 - st)) {
                    let v = gb.byte();
                    out_packed[out_idx] = ima_qt_expand_nibble(&mut self.status[0], v >> 4);
                    out_packed[out_idx + 1] = ima_qt_expand_nibble(&mut self.status[st], v & 0xF);
                    out_idx += 2;
                }
            }
            CodecId::AdpcmImaSmjpeg => {
                for i in 0..channels {
                    self.status[i].predictor = sign_extend(gb.be16() as u32, 16);
                    self.status[i].step_index = gb.byte() as i16;
                    gb.skip(1);
                    if self.status[i].step_index as u16 > 88 {
                        return Err(Error::InvalidData(
                            "ADPCM IMA SMJPEG invalid step_index".into(),
                        ));
                    }
                }
                for _ in 0..(nb_samples >> (1 - st)) {
                    let v = gb.byte();
                    out_packed[out_idx] = ima_qt_expand_nibble(&mut self.status[0], v >> 4);
                    out_packed[out_idx + 1] = ima_qt_expand_nibble(&mut self.status[st], v & 0xF);
                    out_idx += 2;
                }
            }
            CodecId::AdpcmCt => {
                for _ in 0..(nb_samples >> (1 - st)) {
                    let v = gb.byte();
                    out_packed[out_idx] = ct_expand_nibble(&mut self.status[0], v >> 4);
                    out_packed[out_idx + 1] = ct_expand_nibble(&mut self.status[st], v & 0x0F);
                    out_idx += 2;
                }
            }
            CodecId::AdpcmSbpro4 | CodecId::AdpcmSbpro3 | CodecId::AdpcmSbpro2 => {
                let mut rem = nb_samples;
                if self.status[0].step_index == 0 {
                    out_packed[out_idx] = (128 * (gb.byte() as i32 - 0x80)) as i16;
                    out_idx += 1;
                    if st != 0 {
                        out_packed[out_idx] = (128 * (gb.byte() as i32 - 0x80)) as i16;
                        out_idx += 1;
                    }
                    self.status[0].step_index = 1;
                    rem -= 1;
                }
                match self.params.codec_id {
                    CodecId::AdpcmSbpro4 => {
                        for _ in 0..(rem >> (1 - st)) {
                            let byte = gb.byte();
                            out_packed[out_idx] =
                                sbpro_expand_nibble(&mut self.status[0], byte >> 4, 4, 0);
                            out_packed[out_idx + 1] =
                                sbpro_expand_nibble(&mut self.status[st], byte & 0x0F, 4, 0);
                            out_idx += 2;
                        }
                    }
                    CodecId::AdpcmSbpro3 => {
                        for _ in 0..((rem << st) / 3) {
                            let byte = gb.byte();
                            out_packed[out_idx] =
                                sbpro_expand_nibble(&mut self.status[0], byte >> 5, 3, 0);
                            out_packed[out_idx + 1] =
                                sbpro_expand_nibble(&mut self.status[0], (byte >> 2) & 0x07, 3, 0);
                            out_packed[out_idx + 2] =
                                sbpro_expand_nibble(&mut self.status[0], byte & 0x03, 2, 0);
                            out_idx += 3;
                        }
                    }
                    _ => {
                        for _ in 0..(rem >> (2 - st)) {
                            let byte = gb.byte();
                            out_packed[out_idx] =
                                sbpro_expand_nibble(&mut self.status[0], byte >> 6, 2, 2);
                            out_packed[out_idx + 1] =
                                sbpro_expand_nibble(&mut self.status[st], (byte >> 4) & 0x03, 2, 2);
                            out_packed[out_idx + 2] =
                                sbpro_expand_nibble(&mut self.status[0], (byte >> 2) & 0x03, 2, 2);
                            out_packed[out_idx + 3] =
                                sbpro_expand_nibble(&mut self.status[st], byte & 0x03, 2, 2);
                            out_idx += 4;
                        }
                    }
                }
            }
            CodecId::AdpcmSwf => {
                let mut br = BitReaderBe::new(buf);
                let size_bits = buf.len() * 8;
                let nb_bits = br.read(2) as usize + 2;
                let table = &SWF_INDEX_TABLES[nb_bits - 2];
                let k0 = 1usize << (nb_bits - 2);
                let signmask = 1usize << (nb_bits - 1);
                while br.count() + 22 * channels <= size_bits {
                    for i in 0..channels {
                        let p = br.read_signed(16);
                        self.status[i].predictor = p;
                        out_packed[out_idx] = p as i16;
                        out_idx += 1;
                        self.status[i].step_index = br.read(6) as i16;
                    }
                    let mut count = 0usize;
                    while br.count() + nb_bits * channels <= size_bits && count < 4095 {
                        for i in 0..channels {
                            let delta = br.read(nb_bits) as usize;
                            let mut step =
                                ADPCM_STEP_TABLE[self.status[i].step_index as usize] as i32;
                            let mut vpdiff = 0i32;
                            let mut k = k0;
                            while k != 0 {
                                if delta & k != 0 {
                                    vpdiff += step;
                                }
                                step >>= 1;
                                k >>= 1;
                            }
                            vpdiff += step;
                            if delta & signmask != 0 {
                                self.status[i].predictor -= vpdiff;
                            } else {
                                self.status[i].predictor += vpdiff;
                            }
                            self.status[i].step_index = (self.status[i].step_index as i32
                                + table[delta & !signmask] as i32)
                                .clamp(0, 88)
                                as i16;
                            self.status[i].predictor = clip_i16(self.status[i].predictor) as i32;
                            out_packed[out_idx] = self.status[i].predictor as i16;
                            out_idx += 1;
                        }
                        count += 1;
                    }
                }
                gb.seek_end();
            }
            CodecId::AdpcmYamaha => {
                for _ in 0..(nb_samples >> (1 - st)) {
                    let v = gb.byte();
                    out_packed[out_idx] = yamaha_expand_nibble(&mut self.status[0], v & 0x0F);
                    out_packed[out_idx + 1] = yamaha_expand_nibble(&mut self.status[st], v >> 4);
                    out_idx += 2;
                }
            }
            CodecId::AdpcmAica => {
                for ch in 0..channels {
                    let dst = &mut out_planar[ch];
                    for n in 0..(nb_samples >> 1) {
                        let v = gb.byte();
                        dst[n * 2] = yamaha_expand_nibble(&mut self.status[ch], v & 0x0F);
                        dst[n * 2 + 1] = yamaha_expand_nibble(&mut self.status[ch], v >> 4);
                    }
                }
            }
            CodecId::AdpcmAfc => {
                let (samples_per_block, blocks) =
                    if self.params.extradata.len() == 1 && self.params.extradata[0] != 0 {
                        let e0 = self.params.extradata[0] as usize;
                        (e0 / 16, nb_samples / e0)
                    } else {
                        (nb_samples / 16, 1)
                    };
                for m in 0..blocks {
                    for ch in 0..channels {
                        let mut prev1 = self.status[ch].sample1;
                        let mut prev2 = self.status[ch].sample2;
                        let dst = &mut out_planar[ch];
                        let mut pos = m * 16;
                        for _ in 0..samples_per_block {
                            let mut byte = gb.byte();
                            let scale = 1i32 << (byte >> 4);
                            let idx = (byte & 0xF) as usize;
                            let f1 = AFC_COEFFS[0][idx] as i32;
                            let f2 = AFC_COEFFS[1][idx] as i32;
                            for n in 0..16 {
                                let sd = if n & 1 != 0 {
                                    sign_extend(byte as u32, 4)
                                } else {
                                    byte = gb.byte();
                                    sign_extend((byte >> 4) as u32, 4)
                                };
                                let sample =
                                    clip_i16(((prev1 * f1 + prev2 * f2) >> 11) + sd * scale);
                                dst[pos] = sample;
                                pos += 1;
                                prev2 = prev1;
                                prev1 = sample as i32;
                            }
                        }
                        self.status[ch].sample1 = prev1;
                        self.status[ch].sample2 = prev2;
                    }
                }
                gb.seek_end();
            }
            CodecId::AdpcmThp | CodecId::AdpcmThpLe => {
                let le = self.params.codec_id == CodecId::AdpcmThpLe;
                let mut table = [[0i32; 16]; 14];
                if !self.params.extradata.is_empty() {
                    if self.params.extradata.len() < 32 * channels {
                        return Err(Error::InvalidData("ADPCM THP missing coeff table".into()));
                    }
                    let mut tb = ByteReader::new(&self.params.extradata);
                    for i in 0..channels {
                        for n in 0..16 {
                            table[i][n] =
                                sign_extend(if le { tb.le16() } else { tb.be16() } as u32, 16);
                        }
                    }
                } else {
                    for i in 0..channels {
                        for n in 0..16 {
                            table[i][n] =
                                sign_extend(if le { gb.le16() } else { gb.be16() } as u32, 16);
                        }
                    }
                    if !self.has_status {
                        for i in 0..channels {
                            self.status[i].sample1 =
                                sign_extend(if le { gb.le16() } else { gb.be16() } as u32, 16);
                            self.status[i].sample2 =
                                sign_extend(if le { gb.le16() } else { gb.be16() } as u32, 16);
                        }
                        self.has_status = true;
                    } else {
                        gb.skip(channels * 4);
                    }
                }
                for ch in 0..channels {
                    let dst = &mut out_planar[ch];
                    let mut pos = 0usize;
                    for i in 0..nb_samples.div_ceil(14) {
                        let mut byte = gb.byte();
                        let index = ((byte >> 4) & 7) as usize;
                        let exp = (byte & 0x0F) as u32;
                        let f1 = table[ch][index * 2] as i64;
                        let f2 = table[ch][index * 2 + 1] as i64;
                        for n in 0..14 {
                            if i * 14 + n >= nb_samples {
                                break;
                            }
                            let sd = if n & 1 != 0 {
                                sign_extend(byte as u32, 4)
                            } else {
                                byte = gb.byte();
                                sign_extend((byte >> 4) as u32, 4)
                            };
                            let val = ((self.status[ch].sample1 as i64 * f1
                                + self.status[ch].sample2 as i64 * f2)
                                >> 11) as i32
                                + sd * (1i32 << exp);
                            let s = clip_i16(val);
                            dst[pos] = s;
                            pos += 1;
                            self.status[ch].sample2 = self.status[ch].sample1;
                            self.status[ch].sample1 = s as i32;
                        }
                    }
                }
            }
            CodecId::AdpcmDtk => {
                for ch in 0..channels {
                    let dst = &mut out_planar[ch];
                    let mut pos = 0usize;
                    for _ in 0..nb_samples / 28 {
                        if ch != 0 {
                            gb.skip(1);
                        }
                        let header = gb.byte();
                        gb.skip(3 - ch);
                        for _ in 0..28 {
                            let prev = match header >> 4 {
                                1 => self.status[ch].sample1 * 0x3c,
                                2 => {
                                    self.status[ch].sample1 * 0x73 - self.status[ch].sample2 * 0x34
                                }
                                3 => {
                                    self.status[ch].sample1 * 0x62 - self.status[ch].sample2 * 0x37
                                }
                                _ => 0,
                            };
                            let prev = clip_intp2((prev + 0x20) >> 6, 21);
                            let byte = gb.byte() as u32;
                            let sd = if ch == 0 {
                                sign_extend(byte, 4)
                            } else {
                                sign_extend(byte >> 4, 4)
                            };
                            let sampledat =
                                (((sd * (1 << 12)) >> (header & 0xF)) * (1 << 6)) + prev;
                            dst[pos] = clip_i16(sampledat >> 6);
                            pos += 1;
                            self.status[ch].sample2 = self.status[ch].sample1;
                            self.status[ch].sample1 = sampledat;
                        }
                    }
                    if ch == 0 {
                        gb.seek_set(0);
                    }
                }
            }
            CodecId::AdpcmN64 => {
                let mut coefs = [0i32; 8 * 2 * 8];
                if !self.params.extradata.is_empty() {
                    let mut cb = ByteReader::new(&self.params.extradata);
                    let version = cb.be16();
                    let order = cb.be16();
                    let entries = cb.be16();
                    if version != 1 || order != 2 || entries > 8 {
                        return Err(Error::InvalidData("ADPCM N64 invalid extradata".into()));
                    }
                    for n in 0..(order as usize * entries as usize * 8) {
                        coefs[n] = sign_extend(cb.be16() as u32, 16);
                    }
                }
                let cs = &mut self.status[0];
                let dst = &mut out_planar[0];
                for block in 0..buf.len() / 9 {
                    let b = &buf[block * 9..block * 9 + 9];
                    let mut hist = [0i16; 8];
                    hist[6] = cs.sample2 as i16;
                    hist[7] = cs.sample1 as i16;
                    let scale = 1i32 << ((b[0] >> 4) & 0xF);
                    let _index = (b[0] & 0xF).min(8);
                    let mut codes = [0i32; 16];
                    for j in 0..8 {
                        let mut n0 = ((b[j + 1] >> 4) & 0xF) as i32;
                        let mut n1 = (b[j + 1] & 0xF) as i32;
                        if n0 & 8 != 0 {
                            n0 -= 16;
                        }
                        if n1 & 8 != 0 {
                            n1 -= 16;
                        }
                        codes[j * 2] = n0 * scale;
                        codes[j * 2 + 1] = n1 * scale;
                    }
                    let mut out16 = [0i16; 16];
                    for j in 0..2 {
                        let sf_codes = &codes[j * 8..j * 8 + 8];
                        for i in 0..8 {
                            let mut delta = 0u32;
                            for o in 0..2 {
                                delta = delta
                                    .wrapping_add((coefs[o * 8 + i] * hist[6 + o] as i32) as u32);
                            }
                            for k in (0..i).rev() {
                                delta = delta.wrapping_add(
                                    (sf_codes[(i - 1) - k] as u32)
                                        .wrapping_mul(coefs[8 + k] as u32),
                                );
                            }
                            let sample = ((sf_codes[i].wrapping_mul(2048))
                                .wrapping_add(delta as i32))
                                / 2048;
                            out16[j * 8 + i] = clip_i16(sample);
                        }
                        hist[6] = out16[j * 8 + 6];
                        hist[7] = out16[j * 8 + 7];
                    }
                    dst[block * 16..block * 16 + 16].copy_from_slice(&out16);
                    cs.sample2 = hist[6] as i32;
                    cs.sample1 = hist[7] as i32;
                }
                gb.seek_end();
            }
            CodecId::AdpcmPsx => {
                let blk_sz = (self.params.block_align.max(0) as usize).max(16 * channels);
                let spb = 28 * blk_sz / (16 * channels);
                for block in 0..buf.len() / blk_sz {
                    for ch in 0..channels {
                        let dst = &mut out_planar[ch];
                        let mut pos = block * spb;
                        for _ in 0..spb / 28 {
                            let fbyte = gb.byte();
                            let shift = (fbyte & 0xF) as u32;
                            let filter = (fbyte >> 4) as usize;
                            if filter >= XA_ADPCM_TABLE.len() {
                                return Err(Error::InvalidData("ADPCM PSX invalid filter".into()));
                            }
                            let flag = gb.byte() & 0x7;
                            let mut byte = 0u8;
                            for n in 0..28 {
                                let scale = if n & 1 != 0 {
                                    sign_extend((byte >> 4) as u32, 4)
                                } else {
                                    byte = gb.byte();
                                    sign_extend(byte as u32, 4)
                                };
                                let sample = if flag < 7 {
                                    ((scale * (1 << 12)) >> shift)
                                        + (self.status[ch].sample1
                                            * XA_ADPCM_TABLE[filter][0] as i32
                                            + self.status[ch].sample2
                                                * XA_ADPCM_TABLE[filter][1] as i32)
                                            / 64
                                } else {
                                    0
                                };
                                dst[pos] = clip_i16(sample);
                                pos += 1;
                                self.status[ch].sample2 = self.status[ch].sample1;
                                self.status[ch].sample1 = sample;
                            }
                        }
                    }
                }
            }
            CodecId::AdpcmPsxc => {
                let ba = self.params.block_align as usize;
                let spb = ((ba - 1) / channels) * 2;
                for block in 0..buf.len() / ba {
                    for ch in 0..channels {
                        let dst = &mut out_planar[ch];
                        let base = block * spb;
                        let fbyte = gb.byte();
                        let shift = (fbyte & 0xF) as u32;
                        let filter = (fbyte >> 4) as usize;
                        if filter >= XA_ADPCM_TABLE.len() {
                            return Err(Error::InvalidData("ADPCM PSXC invalid filter".into()));
                        }
                        let mut byte = 0u8;
                        for n in 0..spb {
                            let scale = if n & 1 != 0 {
                                sign_extend((byte >> 4) as u32, 4)
                            } else {
                                byte = gb.byte();
                                sign_extend((byte & 0xF) as u32, 4)
                            };
                            let sample = ((scale * (1 << 12)) >> shift)
                                + (self.status[ch].sample1 * XA_ADPCM_TABLE[filter][0] as i32
                                    + self.status[ch].sample2 * XA_ADPCM_TABLE[filter][1] as i32)
                                    / 64;
                            dst[base + n] = clip_i16(sample);
                            self.status[ch].sample2 = self.status[ch].sample1;
                            self.status[ch].sample1 = sample;
                        }
                    }
                }
            }
            CodecId::AdpcmSanyo => {
                let bps = self.params.bits_per_coded_sample as usize;
                for ch in 0..channels {
                    self.status[ch].predictor = sign_extend(gb.le16() as u32, 16);
                    self.status[ch].step = sign_extend(gb.le16() as u32, 16);
                }
                let mut g = BitReaderLe::new(&buf[gb.tell()..]);
                for i in 0..nb_samples {
                    for ch in 0..channels {
                        let bits = g.read(bps);
                        out_planar[ch][i] = match bps {
                            3 => sanyo_expand3(&mut self.status[ch], bits),
                            4 => sanyo_expand4(&mut self.status[ch], bits),
                            _ => sanyo_expand5(&mut self.status[ch], bits),
                        };
                    }
                }
                gb.skip(g.bytes_consumed_aligned());
            }
            CodecId::AdpcmRhetorex => {
                for _ in 0..nb_samples / 2 {
                    let byte = gb.byte();
                    out_packed[out_idx] = rhetorex_expand_nibble(&mut self.status[0], byte >> 4);
                    out_packed[out_idx + 1] = rhetorex_expand_nibble(&mut self.status[0], byte);
                    out_idx += 2;
                }
            }
            CodecId::AdpcmArgo => {
                let ba = self.params.block_align as usize;
                for block in 0..buf.len() / ba {
                    for ch in 0..channels {
                        let cs = &mut self.status[ch];
                        let dst = &mut out_planar[ch][block * 32..];
                        let control = gb.byte();
                        let shift = ((control >> 4) + 2) as u32;
                        let flag = (control & 0x04) != 0;
                        for n in 0..16 {
                            let s = gb.byte();
                            dst[n * 2] = argo_expand_nibble(cs, s >> 4, shift, flag);
                            dst[n * 2 + 1] = argo_expand_nibble(cs, s, shift, flag);
                        }
                    }
                }
            }
            CodecId::AdpcmCircus => {
                for _ in 0..nb_samples {
                    for ch in 0..channels {
                        let v = gb.byte();
                        out_packed[out_idx] = circus_expand_nibble(&mut self.status[ch], v);
                        out_idx += 1;
                    }
                }
            }
            CodecId::AdpcmZork => {
                for n in 0..nb_samples * channels {
                    let v = gb.byte();
                    out_packed[out_idx] = zork_expand_nibble(&mut self.status[n % channels], v);
                    out_idx += 1;
                }
            }
            CodecId::AdpcmImaMtf => {
                for _ in 0..nb_samples / 2 {
                    for ch in 0..channels {
                        let v = gb.byte();
                        out_packed[out_idx] = ima_mtf_expand_nibble(&mut self.status[ch], v >> 4);
                        out_idx += 1;
                        out_packed[out_idx + st] =
                            ima_mtf_expand_nibble(&mut self.status[ch], v & 0x0F);
                    }
                    out_idx += channels;
                }
            }
            CodecId::AdpcmImaCitrix => {
                let ba = self.params.block_align as usize;
                while gb.left() >= ba {
                    for ch in 0..channels {
                        let p = sign_extend(gb.le16() as u32, 16);
                        self.status[ch].predictor = p;
                        out_packed[out_idx] = p as i16;
                        out_idx += 1;
                        let si = gb.byte() as i16;
                        if si > 88 {
                            return Err(Error::InvalidData(
                                "ADPCM IMA Citrix invalid step_index".into(),
                            ));
                        }
                        self.status[ch].step_index = si;
                        gb.skip(1);
                    }
                    if channels == 1 {
                        for _ in 0..(ba - 4) {
                            let bits = gb.byte();
                            out_packed[out_idx] = citrix_expand(&mut self.status[0], bits & 3);
                            out_packed[out_idx + 1] =
                                citrix_expand(&mut self.status[0], (bits >> 2) & 3);
                            out_packed[out_idx + 2] =
                                citrix_expand(&mut self.status[0], (bits >> 4) & 3);
                            out_packed[out_idx + 3] =
                                citrix_expand(&mut self.status[0], (bits >> 6) & 3);
                            out_idx += 4;
                        }
                    } else {
                        for _ in 0..(ba - 4 * channels) / (4 * channels) {
                            for ch in 0..channels {
                                let bits = gb.le32();
                                for j in 0..16 {
                                    out_packed[out_idx + j * channels + ch] = citrix_expand(
                                        &mut self.status[ch],
                                        ((bits >> (2 * j)) & 3) as u8,
                                    );
                                }
                            }
                            out_idx += 16 * channels;
                        }
                    }
                }
            }
            _ => return Err(Error::Unsupported("not an ADPCM codec".into())),
        }

        let consumed = gb.tell();
        if !buf.is_empty() && consumed == 0 {
            return Err(Error::InvalidData("ADPCM nothing consumed".into()));
        }

        let mut frame =
            AudioFrame::alloc(self.params.sample_fmt, self.params.ch_layout, nb_samples)?;
        frame.sample_rate = self.params.sample_rate;
        if planar {
            for ch in 0..channels {
                let dst = frame.plane_mut(ch);
                for (i, &s) in out_planar[ch][..nb_samples].iter().enumerate() {
                    let le = s.to_le_bytes();
                    dst[i * 2] = le[0];
                    dst[i * 2 + 1] = le[1];
                }
            }
        } else {
            let dst = frame.plane_mut(0);
            for (i, &s) in out_packed[..nb_samples * channels].iter().enumerate() {
                let le = s.to_le_bytes();
                dst[i * 2] = le[0];
                dst[i * 2 + 1] = le[1];
            }
        }
        frame.pts = if pkt_pts != NOPTS {
            pkt_pts
        } else {
            let p = self.next_pts;
            self.next_pts += nb_samples as i64;
            p
        };
        Ok((consumed.min(buf.len()), frame))
    }
}

impl AudioDecoder for AdpcmDecoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        if !params.codec_id.is_adpcm() {
            return Err(Error::Unsupported(format!(
                "codec '{}' is not ADPCM",
                params.codec_id.name()
            )));
        }
        self.params = params.clone();
        self.params.codec_type = MediaType::Audio;
        self.flush();

        let ch = params.ch_layout.nb_channels;
        let (min_ch, max_ch) = match params.codec_id {
            CodecId::AdpcmImaAmv | CodecId::AdpcmN64 | CodecId::AdpcmRhetorex => (1, 1),
            CodecId::AdpcmSanyo => (1, 2),
            CodecId::AdpcmAfc
            | CodecId::AdpcmEaR1
            | CodecId::AdpcmEaR2
            | CodecId::AdpcmEaR3
            | CodecId::AdpcmEaXas
            | CodecId::AdpcmMs => (1, 6),
            CodecId::AdpcmMtaf => {
                if ch & 1 != 0 {
                    return Err(Error::Unsupported("odd MTAF channel count".into()));
                }
                (2, 8)
            }
            CodecId::AdpcmDtk => (2, 2),
            CodecId::AdpcmPsx => {
                if ch == 0 || params.block_align % (16 * ch as i32) != 0 {
                    return Err(Error::InvalidData("ADPCM PSX invalid block_align".into()));
                }
                (1, 8)
            }
            CodecId::AdpcmPsxc => {
                if ch == 0 || params.block_align <= 0 || params.block_align % ch as i32 != 0 {
                    return Err(Error::InvalidData("ADPCM PSXC invalid block_align".into()));
                }
                (1, 8)
            }
            CodecId::AdpcmImaDat4 | CodecId::AdpcmThp | CodecId::AdpcmThpLe => (1, 14),
            _ => (1, 2),
        };
        if ch < min_ch || ch > max_ch {
            return Err(Error::InvalidArgument(format!(
                "ADPCM '{}': invalid channel count {ch} (expected {min_ch}..={max_ch})",
                params.codec_id.name()
            )));
        }

        let bps = params.bits_per_coded_sample;
        let ba = params.block_align;
        match params.codec_id {
            CodecId::AdpcmImaWav => {
                if !(2..=5).contains(&bps) {
                    return Err(Error::InvalidData("ADPCM IMA WAV bps must be 2..=5".into()));
                }
            }
            CodecId::AdpcmArgo => {
                if bps != 4 || ba != 17 * ch as i32 {
                    return Err(Error::InvalidData(
                        "ADPCM Argo invalid bps/block_align".into(),
                    ));
                }
            }
            CodecId::AdpcmSanyo => {
                if !(3..=5).contains(&bps) {
                    return Err(Error::InvalidData("ADPCM Sanyo bps must be 3..=5".into()));
                }
            }
            CodecId::AdpcmImaXbox => {
                if bps != 4 {
                    return Err(Error::InvalidData("ADPCM IMA Xbox bps must be 4".into()));
                }
            }
            CodecId::AdpcmZork => {
                if bps != 8 {
                    return Err(Error::InvalidData("ADPCM Zork bps must be 8".into()));
                }
            }
            CodecId::AdpcmImaCitrix
                if bps != 2 || ba < 4 * ch as i32 || (ch == 2 && ba % 8 != 0) =>
            {
                return Err(Error::InvalidData(
                    "ADPCM IMA Citrix invalid bps/block_align".into(),
                ));
            }
            _ => {}
        }

        self.params.sample_fmt =
            output_sample_fmt(params.codec_id, ch, &params.extradata).unwrap_or(SampleFormat::S16);
        self.next_pts = 0;
        Ok(())
    }

    fn send_packet(&mut self, pkt: Option<&Packet>) -> Result<()> {
        let Some(pkt) = pkt else {
            self.eof = true;
            return Ok(());
        };
        if self.eof {
            return Err(Error::Eof);
        }
        let data = pkt.as_slice();
        if data.is_empty() {
            return Ok(());
        }
        let mut off = 0usize;
        let mut first = true;
        while off < data.len() {
            let pts = if first { pkt.pts } else { NOPTS };
            match self.decode_block(&data[off..], pts) {
                Ok((consumed, frame)) => {
                    self.out_queue.push_back(frame);
                    off += consumed;
                    first = false;
                }
                Err(e) => {
                    if first {
                        return Err(e);
                    }
                    // Trailing partial padding after valid blocks in multi-block WAV packet
                    break;
                }
            }
        }
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<AudioFrame> {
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
    use crate::util::channel_layout::ChannelLayout;

    #[test]
    fn adpcm_ima_xbox_citrix_rhetorex_smoke() {
        // Rhetorex mono 4-bit: 2 bytes -> 4 samples
        let mut dec = AdpcmDecoder::new();
        let par = CodecParameters {
            codec_type: MediaType::Audio,
            codec_id: CodecId::AdpcmRhetorex,
            sample_rate: 8000,
            ch_layout: ChannelLayout::MONO,
            bits_per_coded_sample: 4,
            block_align: 1,
            ..CodecParameters::default()
        };
        dec.init(&par).unwrap();
        dec.send_packet(Some(&Packet::from_vec(vec![0x12, 0x89])))
            .unwrap();
        let f = dec.receive_frame().unwrap();
        assert_eq!(f.nb_samples, 4);
        assert_eq!(f.format, SampleFormat::S16);

        // IMA Xbox mono: 36-byte block -> 64 samples (65 - 1 per adpcm.c:1696)
        let mut dec_x = AdpcmDecoder::new();
        let par_x = CodecParameters {
            codec_type: MediaType::Audio,
            codec_id: CodecId::AdpcmImaXbox,
            sample_rate: 44100,
            ch_layout: ChannelLayout::MONO,
            bits_per_coded_sample: 4,
            block_align: 36,
            ..CodecParameters::default()
        };
        dec_x.init(&par_x).unwrap();
        dec_x
            .send_packet(Some(&Packet::from_vec(vec![0u8; 36])))
            .unwrap();
        let fx = dec_x.receive_frame().unwrap();
        assert_eq!(fx.nb_samples, 64);
        assert_eq!(fx.format, SampleFormat::S16p);

        // IMA Citrix mono: 36-byte block -> 1 + (36-4)*4 = 129 samples
        let mut dec_c = AdpcmDecoder::new();
        let par_c = CodecParameters {
            codec_type: MediaType::Audio,
            codec_id: CodecId::AdpcmImaCitrix,
            sample_rate: 8000,
            ch_layout: ChannelLayout::MONO,
            bits_per_coded_sample: 2,
            block_align: 36,
            ..CodecParameters::default()
        };
        dec_c.init(&par_c).unwrap();
        dec_c
            .send_packet(Some(&Packet::from_vec(vec![0u8; 36])))
            .unwrap();
        let fc = dec_c.receive_frame().unwrap();
        assert_eq!(fc.nb_samples, 129);
        assert_eq!(fc.format, SampleFormat::S16);
    }
}
