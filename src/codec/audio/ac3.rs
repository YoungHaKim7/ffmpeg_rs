//! ATSC A/52 (AC-3 / Dolby Digital) audio decoder — port of
//! `FFmpeg/libavcodec/ac3dec.c`, `ac3.c`, `ac3tab.c`, `ac3dec_data.c`,
//! `ac3dsp.c`, and `ac3_parser.c`.
//!
//! Uses [`crate::util::float_dsp::FloatDspContext`] (NEON on `aarch64`,
//! SSE/AVX/FMA3 on `x86_64`) for coefficient scaling, IMDCT inner products,
//! and Kaiser-Bessel derived overlap-add windowing (`vector_fmul_window`).

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use std::sync::OnceLock;

use crate::{
    codec::{
        packet::Packet,
        params::{CodecId, CodecParameters, MediaType},
        traits::AudioDecoder,
    },
    fferror::{Error, Result},
    swresample::resample::bessel_i0,
    util::{
        audio_frame::AudioFrame, channel_layout::ChannelLayout, float_dsp::FloatDspContext,
        samplefmt::SampleFormat,
    },
};

const AC3_MAX_CHANNELS: usize = 7; // 0 = CPL_CH, 1..=6 = audio channels
const AC3_MAX_COEFS: usize = 256;
const AC3_BLOCK_SIZE: usize = 256;
const AC3_CRITICAL_BANDS: usize = 50;
const CPL_CH: usize = 0;

const EXP_REUSE: u8 = 0;
const EXP_D45: u8 = 3;

const DBA_REUSE: u8 = 0;
const DBA_NEW: u8 = 1;
const DBA_NONE: u8 = 2;
const DBA_RESERVED: u8 = 3;

const AC3_CHMODE_DUALMONO: u8 = 0;
const AC3_CHMODE_MONO: u8 = 1;
const AC3_CHMODE_STEREO: u8 = 2;

// ---------------------------------------------------------------------------
// Static tables (ATSC A/52 / FFmpeg ac3tab.c, ac3.c, ac3dec_data.c)
// ---------------------------------------------------------------------------

static FRAME_SIZE_TAB: [[u16; 3]; 38] = [
    [64, 69, 96],
    [64, 70, 96],
    [80, 87, 120],
    [80, 88, 120],
    [96, 104, 144],
    [96, 105, 144],
    [112, 121, 168],
    [112, 122, 168],
    [128, 139, 192],
    [128, 140, 192],
    [160, 174, 240],
    [160, 175, 240],
    [192, 208, 288],
    [192, 209, 288],
    [224, 243, 336],
    [224, 244, 336],
    [256, 278, 384],
    [256, 279, 384],
    [320, 348, 480],
    [320, 349, 480],
    [384, 417, 576],
    [384, 418, 576],
    [448, 487, 672],
    [448, 488, 672],
    [512, 557, 768],
    [512, 558, 768],
    [640, 696, 960],
    [640, 697, 960],
    [768, 835, 1152],
    [768, 836, 1152],
    [896, 975, 1344],
    [896, 976, 1344],
    [1024, 1114, 1536],
    [1024, 1115, 1536],
    [1152, 1253, 1728],
    [1152, 1254, 1728],
    [1280, 1393, 1920],
    [1280, 1394, 1920],
];

static SAMPLE_RATE_TAB: [u32; 4] = [48000, 44100, 32000, 0];
static CHANNELS_TAB: [u8; 8] = [2, 1, 2, 3, 3, 4, 4, 5];
static BITRATE_TAB: [u32; 19] = [
    32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640,
];

/// `ff_ac3_dec_channel_map[channel_mode][lfe][out_ch]` -> AC-3 0-based channel.
static DEC_CHANNEL_MAP: [[[u8; 6]; 2]; 8] = [
    [[0, 1, 0, 0, 0, 0], [0, 1, 2, 0, 0, 0]],
    [[0, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]],
    [[0, 1, 0, 0, 0, 0], [0, 1, 2, 0, 0, 0]],
    [[0, 2, 1, 0, 0, 0], [0, 2, 1, 3, 0, 0]],
    [[0, 1, 2, 0, 0, 0], [0, 1, 3, 2, 0, 0]],
    [[0, 2, 1, 3, 0, 0], [0, 2, 1, 4, 3, 0]],
    [[0, 1, 2, 3, 0, 0], [0, 1, 4, 2, 3, 0]],
    [[0, 2, 1, 3, 4, 0], [0, 2, 1, 5, 3, 4]],
];

static REMATRIX_BAND_TAB: [usize; 5] = [13, 25, 37, 61, 253];
static DEFAULT_CPL_BAND_STRUCT: [u8; 18] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1];

static BAP_TAB: [u8; 64] = [
    0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9,
    10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14,
    15, 15, 15, 15, 15, 15, 15, 15, 15,
];

static QUANTIZATION_TAB: [u8; 16] = [0, 3, 5, 7, 11, 15, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16];
static SLOW_DECAY_TAB: [i32; 4] = [0x0f, 0x11, 0x13, 0x15];
static FAST_DECAY_TAB: [i32; 4] = [0x3f, 0x53, 0x67, 0x7b];
static SLOW_GAIN_TAB: [i32; 4] = [0x540, 0x4d8, 0x478, 0x410];
static DB_PER_BIT_TAB: [i32; 4] = [0x000, 0x700, 0x900, 0xb00];
static FLOOR_TAB: [i32; 8] = [0x2f0, 0x2b0, 0x270, 0x230, 0x1f0, 0x170, 0x0f0, -0x800];
static FAST_GAIN_TAB: [i32; 8] = [0x080, 0x100, 0x180, 0x200, 0x280, 0x300, 0x380, 0x400];

static BAND_START_TAB: [usize; AC3_CRITICAL_BANDS + 1] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 31, 34, 37, 40, 43, 46, 49, 55, 61, 67, 73, 79, 85, 97, 109, 121, 133, 157, 181,
    205, 229, 253,
];

static BIN_TO_BAND_TAB: [u8; 253] = {
    let mut t = [0u8; 253];
    let mut band = 0usize;
    while band < AC3_CRITICAL_BANDS {
        let mut b = BAND_START_TAB[band];
        while b < BAND_START_TAB[band + 1] {
            t[b] = band as u8;
            b += 1;
        }
        band += 1;
    }
    t
};

static LOG_ADD_TAB: [i16; 260] = [
    0x40, 0x3f, 0x3e, 0x3d, 0x3c, 0x3b, 0x3a, 0x39, 0x38, 0x37, 0x36, 0x35, 0x34, 0x34, 0x33, 0x32,
    0x31, 0x30, 0x2f, 0x2f, 0x2e, 0x2d, 0x2c, 0x2c, 0x2b, 0x2a, 0x29, 0x29, 0x28, 0x27, 0x26, 0x26,
    0x25, 0x24, 0x24, 0x23, 0x23, 0x22, 0x21, 0x21, 0x20, 0x20, 0x1f, 0x1e, 0x1e, 0x1d, 0x1d, 0x1c,
    0x1c, 0x1b, 0x1b, 0x1a, 0x1a, 0x19, 0x19, 0x18, 0x18, 0x17, 0x17, 0x16, 0x16, 0x15, 0x15, 0x15,
    0x14, 0x14, 0x13, 0x13, 0x13, 0x12, 0x12, 0x12, 0x11, 0x11, 0x11, 0x10, 0x10, 0x10, 0x0f, 0x0f,
    0x0f, 0x0e, 0x0e, 0x0e, 0x0d, 0x0d, 0x0d, 0x0d, 0x0c, 0x0c, 0x0c, 0x0c, 0x0b, 0x0b, 0x0b, 0x0b,
    0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x09, 0x09, 0x09, 0x09, 0x09, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
    0x07, 0x07, 0x07, 0x07, 0x07, 0x07, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x05, 0x05,
    0x05, 0x05, 0x05, 0x05, 0x05, 0x05, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04,
    0x04, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x02,
    0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
    0x02, 0x02, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
    0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00,
];

static HEARING_THRESHOLD_TAB: [[i16; 3]; AC3_CRITICAL_BANDS] = [
    [0x04d0, 0x04f0, 0x0580],
    [0x04d0, 0x04f0, 0x0580],
    [0x0440, 0x0460, 0x04b0],
    [0x0400, 0x0410, 0x0450],
    [0x03e0, 0x03e0, 0x0420],
    [0x03c0, 0x03d0, 0x03f0],
    [0x03b0, 0x03c0, 0x03e0],
    [0x03b0, 0x03b0, 0x03d0],
    [0x03a0, 0x03b0, 0x03c0],
    [0x03a0, 0x03a0, 0x03b0],
    [0x03a0, 0x03a0, 0x03b0],
    [0x03a0, 0x03a0, 0x03b0],
    [0x03a0, 0x03a0, 0x03a0],
    [0x0390, 0x03a0, 0x03a0],
    [0x0390, 0x0390, 0x03a0],
    [0x0390, 0x0390, 0x03a0],
    [0x0380, 0x0390, 0x03a0],
    [0x0380, 0x0380, 0x03a0],
    [0x0370, 0x0380, 0x03a0],
    [0x0370, 0x0380, 0x03a0],
    [0x0360, 0x0370, 0x0390],
    [0x0360, 0x0370, 0x0390],
    [0x0350, 0x0360, 0x0390],
    [0x0350, 0x0360, 0x0390],
    [0x0340, 0x0350, 0x0380],
    [0x0340, 0x0350, 0x0380],
    [0x0330, 0x0340, 0x0380],
    [0x0320, 0x0340, 0x0370],
    [0x0310, 0x0320, 0x0360],
    [0x0300, 0x0310, 0x0350],
    [0x02f0, 0x0300, 0x0340],
    [0x02f0, 0x02f0, 0x0330],
    [0x02f0, 0x02f0, 0x0320],
    [0x02f0, 0x02f0, 0x0310],
    [0x0300, 0x02f0, 0x0300],
    [0x0310, 0x0300, 0x02f0],
    [0x0340, 0x0320, 0x02f0],
    [0x0390, 0x0350, 0x02f0],
    [0x03e0, 0x0390, 0x0300],
    [0x0420, 0x03e0, 0x0310],
    [0x0460, 0x0420, 0x0330],
    [0x0490, 0x0450, 0x0350],
    [0x04a0, 0x04a0, 0x03c0],
    [0x0460, 0x0490, 0x0410],
    [0x0440, 0x0460, 0x0470],
    [0x0440, 0x0440, 0x04a0],
    [0x0520, 0x0480, 0x0460],
    [0x0800, 0x0630, 0x0440],
    [0x0840, 0x0840, 0x0450],
    [0x0840, 0x0840, 0x04e0],
];

const fn sym_dequant(code: i32, levels: i32) -> i32 {
    ((code - (levels >> 1)) * (1 << 24)) / levels
}

static BAP3_MANTISSAS: [i32; 8] = [
    sym_dequant(0, 7),
    sym_dequant(1, 7),
    sym_dequant(2, 7),
    sym_dequant(3, 7),
    sym_dequant(4, 7),
    sym_dequant(5, 7),
    sym_dequant(6, 7),
    0,
];

static BAP5_MANTISSAS: [i32; 16] = [
    sym_dequant(0, 15),
    sym_dequant(1, 15),
    sym_dequant(2, 15),
    sym_dequant(3, 15),
    sym_dequant(4, 15),
    sym_dequant(5, 15),
    sym_dequant(6, 15),
    sym_dequant(7, 15),
    sym_dequant(8, 15),
    sym_dequant(9, 15),
    sym_dequant(10, 15),
    sym_dequant(11, 15),
    sym_dequant(12, 15),
    sym_dequant(13, 15),
    sym_dequant(14, 15),
    0,
];

struct Ac3Tables {
    ungroup_3_in_7: [[u8; 3]; 128],
    bap1: [[i32; 3]; 32],
    bap2: [[i32; 3]; 128],
    bap4: [[i32; 2]; 128],
    scale_factors: [f32; 25],
    dynamic_range: [f32; 256],
    window: [f32; 256],
    /// Precomputed cosine rows for SIMD IMDCT-256 (128 `d` + 128 `u` rows of 256 f32s)
    imdct256_d: Vec<[f32; 256]>,
    imdct256_u: Vec<[f32; 256]>,
    /// Precomputed cosine rows for SIMD IMDCT-128 (64 `d` + 64 `u` rows of 128 f32s)
    imdct128_d: Vec<[f32; 128]>,
    imdct128_u: Vec<[f32; 128]>,
}

fn tables() -> &'static Ac3Tables {
    static T: OnceLock<Ac3Tables> = OnceLock::new();
    T.get_or_init(|| {
        let mut ungroup_3_in_7 = [[0u8; 3]; 128];
        for i in 0..128usize {
            ungroup_3_in_7[i] = [(i / 25) as u8, ((i % 25) / 5) as u8, ((i % 25) % 5) as u8];
        }
        let mut bap1 = [[0i32; 3]; 32];
        for i in 0..32usize {
            let a = (i / 9) as i32;
            let b = ((i % 9) / 3) as i32;
            let c = ((i % 9) % 3) as i32;
            bap1[i] = [sym_dequant(a, 3), sym_dequant(b, 3), sym_dequant(c, 3)];
        }
        let mut bap2 = [[0i32; 3]; 128];
        let mut bap4 = [[0i32; 2]; 128];
        for i in 0..128usize {
            bap2[i] = [
                sym_dequant(ungroup_3_in_7[i][0] as i32, 5),
                sym_dequant(ungroup_3_in_7[i][1] as i32, 5),
                sym_dequant(ungroup_3_in_7[i][2] as i32, 5),
            ];
            bap4[i] = [
                sym_dequant((i / 11) as i32, 11),
                sym_dequant((i % 11) as i32, 11),
            ];
        }
        let mut scale_factors = [0f32; 25];
        for i in 0..25usize {
            scale_factors[i] = 2.0f32.powi(-(i as i32));
        }
        let mut dynamic_range = [0f32; 256];
        for i in 0..256usize {
            let v = (i as i32 >> 5) - ((i as i32 >> 7) << 3) - 5;
            dynamic_range[i] = 2.0f32.powi(v) * ((i & 0x1F) | 0x20) as f32;
        }
        // ff_kbd_window_init(window, 5.0, 256) (kbdwin.c:26)
        let mut window = [0f32; 256];
        let n = 256usize;
        let alpha2 = 4.0 * (5.0 * std::f64::consts::PI / n as f64).powi(2);
        let mut temp = [0f64; 129];
        let mut scale = 0.0f64;
        for i in 0..=n / 2 {
            temp[i] = bessel_i0(((i * (n - i)) as f64 * alpha2).sqrt());
            scale += temp[i] * if i > 0 && i < n / 2 { 2.0 } else { 1.0 };
        }
        scale = 1.0 / (scale + 1.0);
        let mut sum = 0.0f64;
        for i in 0..=n / 2 {
            sum += temp[i];
            window[i] = (sum * scale).sqrt() as f32;
        }
        for i in (n / 2 + 1)..n {
            sum += temp[n - i];
            window[i] = (sum * scale).sqrt() as f32;
        }

        // Precompute IMDCT-256 and IMDCT-128 cosine rows (`ff_tx_mdct_naive_inv`,
        // tx_template.c:1169 with scale = 1.0).
        let mut imdct256_d = vec![[0f32; 256]; 128];
        let mut imdct256_u = vec![[0f32; 256]; 128];
        let phase256 = std::f64::consts::PI / (4.0 * 256.0);
        for i in 0..128usize {
            let id = phase256 * (4 * 128 - 2 * i - 1) as f64;
            let iu = phase256 * (3 * 256 + 2 * i + 1) as f64;
            for j in 0..256usize {
                let a = (2 * j + 1) as f64;
                imdct256_d[i][j] = (a * id).cos() as f32;
                imdct256_u[i][j] = -(a * iu).cos() as f32;
            }
        }
        let mut imdct128_d = vec![[0f32; 128]; 64];
        let mut imdct128_u = vec![[0f32; 128]; 64];
        let phase128 = std::f64::consts::PI / (4.0 * 128.0);
        for i in 0..64usize {
            let id = phase128 * (4 * 64 - 2 * i - 1) as f64;
            let iu = phase128 * (3 * 128 + 2 * i + 1) as f64;
            for j in 0..128usize {
                let a = (2 * j + 1) as f64;
                imdct128_d[i][j] = (a * id).cos() as f32;
                imdct128_u[i][j] = -(a * iu).cos() as f32;
            }
        }

        Ac3Tables {
            ungroup_3_in_7,
            bap1,
            bap2,
            bap4,
            scale_factors,
            dynamic_range,
            window,
            imdct256_d,
            imdct256_u,
            imdct128_d,
            imdct128_u,
        }
    })
}

// ---------------------------------------------------------------------------
// Bit reader & Header parser (ac3_parser.c)
// ---------------------------------------------------------------------------

struct BitReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn bits_left(&self) -> usize {
        (self.buf.len() * 8).saturating_sub(self.pos)
    }
    fn read(&mut self, n: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            let bi = self.pos >> 3;
            let bit = if bi < self.buf.len() {
                (self.buf[bi] >> (7 - (self.pos & 7))) & 1
            } else {
                0
            };
            v = (v << 1) | bit as u32;
            self.pos += 1;
        }
        v
    }
    fn read_signed(&mut self, n: usize) -> i32 {
        let v = self.read(n);
        let shift = 32 - n;
        ((v << shift) as i32) >> shift
    }
    fn read_bit(&mut self) -> u32 {
        self.read(1)
    }
    fn skip(&mut self, n: usize) {
        self.pos += n;
    }
    fn peek(&self, n: usize) -> u32 {
        let mut clone = BitReader {
            buf: self.buf,
            pos: self.pos,
        };
        clone.read(n)
    }
}

/// Parsed ATSC A/52 AC-3 frame header (`AC3HeaderInfo`).
#[derive(Clone, Debug)]
pub struct Ac3Header {
    pub bitstream_id: u8,
    pub sr_code: u8,
    pub sr_shift: u8,
    pub sample_rate: u32,
    pub bit_rate: u32,
    pub channel_mode: u8,
    pub lfe_on: bool,
    pub channels: u8,
    pub frame_size: usize,
    pub header_bits: usize,
}

/// Parse an AC-3 syncframe header (plain AC-3, `bsid <= 10`).
pub fn parse_ac3_header(buf: &[u8]) -> Result<Ac3Header> {
    if buf.len() < 7 {
        return Err(Error::InvalidData("AC-3 header truncated".into()));
    }
    let mut gb = BitReader::new(buf);
    if gb.read(16) != 0x0B77 {
        return Err(Error::InvalidData("AC-3 missing 0x0B77 syncword".into()));
    }
    let bsid = (gb.peek(29) & 0x1F) as u8;
    if bsid > 10 {
        return Err(Error::Unsupported(format!("E-AC-3 (bsid={bsid})")));
    }
    let _crc1 = gb.read(16);
    let sr_code = gb.read(2) as u8;
    if sr_code == 3 {
        return Err(Error::InvalidData("AC-3 invalid sr_code".into()));
    }
    let fscod = gb.read(6) as usize;
    if fscod > 37 {
        return Err(Error::InvalidData("AC-3 invalid frame_size_code".into()));
    }
    let _bsid_skip = gb.read(5);
    let _bsmod = gb.read(3);
    let channel_mode = gb.read(3) as u8;
    if channel_mode == AC3_CHMODE_STEREO {
        let _dsurmod = gb.read(2);
    } else {
        if (channel_mode & 1) != 0 && channel_mode != AC3_CHMODE_MONO {
            let _cmixlev = gb.read(2);
        }
        if (channel_mode & 4) != 0 {
            let _surmixlev = gb.read(2);
        }
    }
    let lfe_on = gb.read_bit() != 0;

    // Rest of BSI (ac3_parser.c:82)
    let n_dial = if channel_mode == AC3_CHMODE_DUALMONO {
        2
    } else {
        1
    };
    for _ in 0..n_dial {
        let _dialnorm = gb.read(5);
        if gb.read_bit() != 0 {
            let _compr = gb.read(8);
        }
        if gb.read_bit() != 0 {
            gb.skip(8);
        }
        if gb.read_bit() != 0 {
            gb.skip(7);
        }
    }
    gb.skip(2); // copyright + orig
    if bsid != 6 {
        if gb.read_bit() != 0 {
            gb.skip(14);
        }
        if gb.read_bit() != 0 {
            gb.skip(14);
        }
    } else {
        if gb.read_bit() != 0 {
            gb.skip(14);
        }
        if gb.read_bit() != 0 {
            gb.skip(14);
        }
    }
    if gb.read_bit() != 0 {
        let addbsil = gb.read(6) as usize;
        gb.skip((addbsil + 1) * 8);
    }

    let sr_shift = bsid.max(8) - 8;
    let sample_rate = SAMPLE_RATE_TAB[sr_code as usize] >> sr_shift;
    let bit_rate = (BITRATE_TAB[fscod >> 1] * 1000) >> sr_shift;
    let channels = CHANNELS_TAB[channel_mode as usize] + lfe_on as u8;
    let frame_size = FRAME_SIZE_TAB[fscod][sr_code as usize] as usize * 2;
    Ok(Ac3Header {
        bitstream_id: bsid,
        sr_code,
        sr_shift,
        sample_rate,
        bit_rate,
        channel_mode,
        lfe_on,
        channels,
        frame_size,
        header_bits: gb.pos,
    })
}

// ---------------------------------------------------------------------------
// Bit allocation (ac3.c & ac3dsp.c)
// ---------------------------------------------------------------------------

#[derive(Default, Clone)]
struct BitAllocParams {
    sr_code: usize,
    sr_shift: usize,
    slow_gain: i32,
    slow_decay: i32,
    fast_decay: i32,
    db_per_bit: i32,
    floor: i32,
    cpl_fast_leak: i32,
    cpl_slow_leak: i32,
}

#[inline]
fn calc_lowcomp1(mut a: i32, b0: i32, b1: i32, c: i32) -> i32 {
    if b0 + 256 == b1 {
        a = c;
    } else if b0 > b1 {
        a = (a - 64).max(0);
    }
    a
}

#[inline]
fn calc_lowcomp(a: i32, b0: i32, b1: i32, bin: usize) -> i32 {
    if bin < 7 {
        calc_lowcomp1(a, b0, b1, 384)
    } else if bin < 20 {
        calc_lowcomp1(a, b0, b1, 320)
    } else {
        (a - 128).max(0)
    }
}

fn bit_alloc_calc_psd(
    exp: &[i8; 256],
    start: usize,
    end: usize,
    psd: &mut [i16; 256],
    band_psd: &mut [i16; AC3_CRITICAL_BANDS],
) {
    for bin in start..end {
        psd[bin] = (3072 - ((exp[bin] as i32) << 7)) as i16;
    }
    let mut bin = start;
    while bin < end.min(28) {
        band_psd[bin] = psd[bin];
        bin += 1;
    }
    if bin >= end {
        return;
    }
    let mut band = BIN_TO_BAND_TAB[bin] as usize;
    loop {
        let mut v = psd[bin] as i32;
        bin += 1;
        let band_end = BAND_START_TAB[band + 1].min(end);
        while bin < band_end {
            let p = psd[bin] as i32;
            let mx = v.max(p);
            let adr = (mx - ((v + p + 1) >> 1)).clamp(0, 255) as usize;
            v = mx + LOG_ADD_TAB[adr] as i32;
            bin += 1;
        }
        band_psd[band] = v as i16;
        band += 1;
        if end <= BAND_START_TAB[band] {
            break;
        }
    }
}

fn bit_alloc_calc_mask(
    s: &BitAllocParams,
    band_psd: &[i16; AC3_CRITICAL_BANDS],
    start: usize,
    end: usize,
    fast_gain: i32,
    is_lfe: bool,
    dba_mode: u8,
    dba_nsegs: usize,
    dba_offsets: &[u8; 8],
    dba_lengths: &[u8; 8],
    dba_values: &[u8; 8],
    mask: &mut [i16; AC3_CRITICAL_BANDS],
) -> Result<()> {
    if end == 0 || end > 253 {
        return Err(Error::InvalidData("AC-3 invalid bit-alloc end".into()));
    }
    let mut excite = [0i32; AC3_CRITICAL_BANDS];
    let band_start = BIN_TO_BAND_TAB[start] as usize;
    let band_end = BIN_TO_BAND_TAB[end - 1] as usize + 1;
    let mut fastleak = 0i32;
    let mut slowleak = 0i32;
    let mut begin;

    if band_start == 0 {
        let mut lowcomp = calc_lowcomp1(0, band_psd[0] as i32, band_psd[1] as i32, 384);
        excite[0] = band_psd[0] as i32 - fast_gain - lowcomp;
        lowcomp = calc_lowcomp1(lowcomp, band_psd[1] as i32, band_psd[2] as i32, 384);
        excite[1] = band_psd[1] as i32 - fast_gain - lowcomp;
        begin = 7;
        for band in 2..7usize {
            if !(is_lfe && band == 6) {
                lowcomp = calc_lowcomp1(
                    lowcomp,
                    band_psd[band] as i32,
                    band_psd[band + 1] as i32,
                    384,
                );
            }
            fastleak = band_psd[band] as i32 - fast_gain;
            slowleak = band_psd[band] as i32 - s.slow_gain;
            excite[band] = fastleak - lowcomp;
            if !(is_lfe && band == 6) && band_psd[band] <= band_psd[band + 1] {
                begin = band + 1;
                break;
            }
        }
        let end1 = band_end.min(22);
        for band in begin..end1 {
            if !(is_lfe && band == 6) {
                lowcomp = calc_lowcomp(
                    lowcomp,
                    band_psd[band] as i32,
                    band_psd[band + 1] as i32,
                    band,
                );
            }
            fastleak = (fastleak - s.fast_decay).max(band_psd[band] as i32 - fast_gain);
            slowleak = (slowleak - s.slow_decay).max(band_psd[band] as i32 - s.slow_gain);
            excite[band] = (fastleak - lowcomp).max(slowleak);
        }
        begin = 22;
    } else {
        begin = band_start;
        fastleak = (s.cpl_fast_leak << 8) + 768;
        slowleak = (s.cpl_slow_leak << 8) + 768;
    }

    for band in begin..band_end {
        fastleak = (fastleak - s.fast_decay).max(band_psd[band] as i32 - fast_gain);
        slowleak = (slowleak - s.slow_decay).max(band_psd[band] as i32 - s.slow_gain);
        excite[band] = fastleak.max(slowleak);
    }

    for band in band_start..band_end {
        let tmp = s.db_per_bit - band_psd[band] as i32;
        if tmp > 0 {
            excite[band] += tmp >> 2;
        }
        let hth = HEARING_THRESHOLD_TAB[band >> s.sr_shift][s.sr_code] as i32;
        mask[band] = hth.max(excite[band]) as i16;
    }

    if dba_mode == DBA_REUSE || dba_mode == DBA_NEW {
        if dba_nsegs > 8 {
            return Err(Error::InvalidData("AC-3 dba_nsegs > 8".into()));
        }
        let mut band = band_start;
        for seg in 0..dba_nsegs {
            band += dba_offsets[seg] as usize;
            let len = dba_lengths[seg] as usize;
            if band >= AC3_CRITICAL_BANDS || len > AC3_CRITICAL_BANDS - band {
                return Err(Error::InvalidData("AC-3 dba band overflow".into()));
            }
            let v = dba_values[seg] as i32;
            let delta = if v >= 4 { (v - 3) * 128 } else { (v - 4) * 128 };
            for _ in 0..len {
                mask[band] = (mask[band] as i32 + delta) as i16;
                band += 1;
            }
        }
    }
    Ok(())
}

fn bit_alloc_calc_bap(
    mask: &[i16; AC3_CRITICAL_BANDS],
    psd: &[i16; 256],
    start: usize,
    end: usize,
    snr_offset: i32,
    floor: i32,
    bap: &mut [u8; 256],
) {
    if snr_offset == -960 {
        bap.fill(0);
        return;
    }
    let mut bin = start;
    while bin < end.min(28) {
        let m = ((mask[bin] as i32 - snr_offset - floor).max(0) & 0x1FE0) + floor;
        let addr = ((psd[bin] as i32 - m) >> 5).clamp(0, 63) as usize;
        bap[bin] = BAP_TAB[addr];
        bin += 1;
    }
    if bin >= end {
        return;
    }
    let mut band = BIN_TO_BAND_TAB[bin] as usize;
    loop {
        let m = ((mask[band] as i32 - snr_offset - floor).max(0) & 0x1FE0) + floor;
        band += 1;
        let band_end = BAND_START_TAB[band].min(end);
        while bin < band_end {
            let addr = ((psd[bin] as i32 - m) >> 5).clamp(0, 63) as usize;
            bap[bin] = BAP_TAB[addr];
            bin += 1;
        }
        if end <= band_end {
            break;
        }
    }
}

// ---------------------------------------------------------------------------
// AC-3 Decoder
// ---------------------------------------------------------------------------

struct MantGroups {
    b1_mant: [i32; 2],
    b2_mant: [i32; 2],
    b4_mant: i32,
    b1: u8,
    b2: u8,
    b4: u8,
}

pub struct Ac3Decoder {
    params: CodecParameters,
    fdsp: FloatDspContext,
    pending: Option<AudioFrame>,
    eof: bool,

    // Per-stream / per-frame state
    channel_mode: u8,
    lfe_on: bool,
    channels: usize,
    fbw_channels: usize,
    lfe_ch: usize,
    bap_params: BitAllocParams,
    dynamic_range: [f32; 2],

    // Per-block persistent state
    block_switch: [bool; AC3_MAX_CHANNELS],
    dither_flag: [bool; AC3_MAX_CHANNELS],
    cpl_in_use: [bool; 6],
    channel_in_cpl: [bool; AC3_MAX_CHANNELS],
    phase_flags_in_use: bool,
    phase_flags: [bool; 18],
    num_cpl_bands: usize,
    cpl_band_sizes: [usize; 18],
    cpl_band_struct: [u8; 18],
    cpl_coords: [[i32; 18]; AC3_MAX_CHANNELS],
    num_rematrixing_bands: usize,
    rematrixing_flags: [bool; 4],

    start_freq: [usize; AC3_MAX_CHANNELS],
    end_freq: [usize; AC3_MAX_CHANNELS],
    num_exp_groups: [usize; AC3_MAX_CHANNELS],
    exp_strategy: [u8; AC3_MAX_CHANNELS],
    dexps: [[i8; 256]; AC3_MAX_CHANNELS],
    psd: [[i16; 256]; AC3_MAX_CHANNELS],
    band_psd: [[i16; AC3_CRITICAL_BANDS]; AC3_MAX_CHANNELS],
    mask: [[i16; AC3_CRITICAL_BANDS]; AC3_MAX_CHANNELS],
    bap: [[u8; 256]; AC3_MAX_CHANNELS],
    snr_offset: [i32; AC3_MAX_CHANNELS],
    fast_gain: [i32; AC3_MAX_CHANNELS],

    dba_mode: [u8; AC3_MAX_CHANNELS],
    dba_nsegs: [usize; AC3_MAX_CHANNELS],
    dba_offsets: [[u8; 8]; AC3_MAX_CHANNELS],
    dba_lengths: [[u8; 8]; AC3_MAX_CHANNELS],
    dba_values: [[u8; 8]; AC3_MAX_CHANNELS],

    coeffs: [[f32; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    transform_coeffs: [[f32; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
    delay: [[f32; 128]; AC3_MAX_CHANNELS],

    /// Deterministic PRNG for zero-bit-allocated dither (matches range ±0.707).
    dith_state: u32,
}

impl Default for Ac3Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Ac3Decoder {
    pub fn new() -> Self {
        Self {
            params: CodecParameters::default(),
            fdsp: FloatDspContext::new(),
            pending: None,
            eof: false,
            channel_mode: 0,
            lfe_on: false,
            channels: 0,
            fbw_channels: 0,
            lfe_ch: 0,
            bap_params: BitAllocParams::default(),
            dynamic_range: [1.0; 2],
            block_switch: [false; AC3_MAX_CHANNELS],
            dither_flag: [true; AC3_MAX_CHANNELS],
            cpl_in_use: [false; 6],
            channel_in_cpl: [false; AC3_MAX_CHANNELS],
            phase_flags_in_use: false,
            phase_flags: [false; 18],
            num_cpl_bands: 0,
            cpl_band_sizes: [0; 18],
            cpl_band_struct: DEFAULT_CPL_BAND_STRUCT,
            cpl_coords: [[0; 18]; AC3_MAX_CHANNELS],
            num_rematrixing_bands: 0,
            rematrixing_flags: [false; 4],
            start_freq: [0; AC3_MAX_CHANNELS],
            end_freq: [0; AC3_MAX_CHANNELS],
            num_exp_groups: [0; AC3_MAX_CHANNELS],
            exp_strategy: [0; AC3_MAX_CHANNELS],
            dexps: [[0; 256]; AC3_MAX_CHANNELS],
            psd: [[0; 256]; AC3_MAX_CHANNELS],
            band_psd: [[0; AC3_CRITICAL_BANDS]; AC3_MAX_CHANNELS],
            mask: [[0; AC3_CRITICAL_BANDS]; AC3_MAX_CHANNELS],
            bap: [[0; 256]; AC3_MAX_CHANNELS],
            snr_offset: [0; AC3_MAX_CHANNELS],
            fast_gain: [0; AC3_MAX_CHANNELS],
            dba_mode: [DBA_NONE; AC3_MAX_CHANNELS],
            dba_nsegs: [0; AC3_MAX_CHANNELS],
            dba_offsets: [[0; 8]; AC3_MAX_CHANNELS],
            dba_lengths: [[0; 8]; AC3_MAX_CHANNELS],
            dba_values: [[0; 8]; AC3_MAX_CHANNELS],
            coeffs: [[0.0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            transform_coeffs: [[0.0; AC3_MAX_COEFS]; AC3_MAX_CHANNELS],
            delay: [[0.0; 128]; AC3_MAX_CHANNELS],
            dith_state: 0x1234_5678,
        }
    }

    #[inline]
    fn next_dither(&mut self, exp: i8) -> f32 {
        // Simple xorshift32 scaled to AC-3 dither range (±0.707 * 2^23 * 2^-exp)
        let mut x = self.dith_state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.dith_state = x;
        let m = ((((x >> 8) as i64 * 181) >> 8) as i32) - 5_931_008;
        m as f32 * tables().scale_factors[(exp as usize).min(24)]
    }

    fn decode_exponents(
        gb: &mut BitReader<'_>,
        exp_strategy: u8,
        ngrps: usize,
        absexp: i8,
        dexps: &mut [i8],
    ) -> Result<()> {
        let t = tables();
        let group_size = exp_strategy as usize + usize::from(exp_strategy == EXP_D45);
        let mut dexp = [0u8; 256];
        let mut idx = 0usize;
        for _ in 0..ngrps {
            let expacc = gb.read(7) as usize;
            if expacc >= 125 {
                return Err(Error::InvalidData(format!("AC-3 expacc {expacc} >= 125")));
            }
            dexp[idx] = t.ungroup_3_in_7[expacc][0];
            dexp[idx + 1] = t.ungroup_3_in_7[expacc][1];
            dexp[idx + 2] = t.ungroup_3_in_7[expacc][2];
            idx += 3;
        }
        let mut prev = absexp as i32;
        let mut j = 0usize;
        for i in 0..ngrps * 3 {
            prev += dexp[i] as i32 - 2;
            if !(0..=24).contains(&prev) {
                return Err(Error::InvalidData(format!("AC-3 exponent {prev} invalid")));
            }
            for _ in 0..group_size {
                if j < dexps.len() {
                    dexps[j] = prev as i8;
                }
                j += 1;
            }
        }
        Ok(())
    }

    fn decode_transform_coeffs_ch(
        &mut self,
        gb: &mut BitReader<'_>,
        ch: usize,
        m: &mut MantGroups,
    ) {
        let t = tables();
        let start = self.start_freq[ch];
        let end = self.end_freq[ch];
        let dither = ch != CPL_CH && self.dither_flag[ch];

        for freq in start..end {
            let bap = self.bap[ch][freq] as usize;
            let exp = self.dexps[ch][freq];
            let mant = match bap {
                0 => {
                    if dither {
                        self.coeffs[ch][freq] = self.next_dither(exp);
                        continue;
                    }
                    0
                }
                1 => {
                    if m.b1 > 0 {
                        m.b1 -= 1;
                        m.b1_mant[m.b1 as usize]
                    } else {
                        let bits = gb.read(5) as usize;
                        m.b1_mant[1] = t.bap1[bits][1];
                        m.b1_mant[0] = t.bap1[bits][2];
                        m.b1 = 2;
                        t.bap1[bits][0]
                    }
                }
                2 => {
                    if m.b2 > 0 {
                        m.b2 -= 1;
                        m.b2_mant[m.b2 as usize]
                    } else {
                        let bits = gb.read(7) as usize;
                        m.b2_mant[1] = t.bap2[bits][1];
                        m.b2_mant[0] = t.bap2[bits][2];
                        m.b2 = 2;
                        t.bap2[bits][0]
                    }
                }
                3 => BAP3_MANTISSAS[gb.read(3) as usize],
                4 => {
                    if m.b4 > 0 {
                        m.b4 = 0;
                        m.b4_mant
                    } else {
                        let bits = gb.read(7) as usize;
                        m.b4_mant = t.bap4[bits][1];
                        m.b4 = 1;
                        t.bap4[bits][0]
                    }
                }
                5 => BAP5_MANTISSAS[gb.read(4) as usize],
                _ => {
                    let b = bap.min(15);
                    let qbits = QUANTIZATION_TAB[b] as usize;
                    gb.read_signed(qbits).wrapping_shl((24 - qbits) as u32)
                }
            };
            self.coeffs[ch][freq] = mant as f32 * t.scale_factors[(exp as usize).min(24)];
        }
    }

    fn calc_transform_coeffs_cpl(&mut self) {
        let mut bin = self.start_freq[CPL_CH];
        for band in 0..self.num_cpl_bands {
            let band_start = bin;
            let band_end = bin + self.cpl_band_sizes[band];
            for ch in 1..=self.fbw_channels {
                if self.channel_in_cpl[ch] {
                    let cpl_coord = self.cpl_coords[ch][band] as f32 * (1.0f32 / (1 << 23) as f32);
                    for b in band_start..band_end {
                        let coeff = if self.bap[CPL_CH][b] == 0 {
                            if !self.dither_flag[ch] {
                                0.0
                            } else {
                                self.next_dither(self.dexps[CPL_CH][b])
                            }
                        } else {
                            self.coeffs[CPL_CH][b]
                        };
                        self.coeffs[ch][b] = coeff * cpl_coord;
                    }
                    if ch == 2 && self.phase_flags[band] {
                        for b in band_start..band_end {
                            if self.bap[CPL_CH][b] != 0 || self.dither_flag[2] {
                                self.coeffs[2][b] = -self.coeffs[2][b];
                            }
                        }
                    }
                }
            }
            bin = band_end;
        }
    }

    fn imdct_256(&self, coeffs: &[f32; 256], out: &mut [f32; 256]) {
        let t = tables();
        for i in 0..128usize {
            out[i] = self.fdsp.scalarproduct_float(&t.imdct256_d[i], coeffs);
            out[i + 128] = self.fdsp.scalarproduct_float(&t.imdct256_u[i], coeffs);
        }
    }

    fn imdct_128(&self, coeffs: &[f32; 128], out: &mut [f32; 128]) {
        let t = tables();
        for i in 0..64usize {
            out[i] = self.fdsp.scalarproduct_float(&t.imdct128_d[i], coeffs);
            out[i + 64] = self.fdsp.scalarproduct_float(&t.imdct128_u[i], coeffs);
        }
    }

    fn decode_audio_block(
        &mut self,
        gb: &mut BitReader<'_>,
        blk: usize,
        out_ch_bufs: &mut [[f32; 1536]],
    ) -> Result<()> {
        let t = tables();
        let fbw = self.fbw_channels;
        let mut bit_alloc_stages = [0u8; AC3_MAX_CHANNELS];

        // 1. Block switch & dither flags
        for ch in 1..=fbw {
            self.block_switch[ch] = gb.read_bit() != 0;
        }
        for ch in 1..=fbw {
            self.dither_flag[ch] = gb.read_bit() != 0;
        }

        // 2. Dynamic range control
        let mut i_dyn = usize::from(self.channel_mode == AC3_CHMODE_DUALMONO);
        loop {
            if gb.read_bit() != 0 {
                let bits = gb.read(8) as usize;
                self.dynamic_range[i_dyn] = t.dynamic_range[bits];
            } else if blk == 0 {
                self.dynamic_range[i_dyn] = 1.0;
            }
            if i_dyn == 0 {
                break;
            }
            i_dyn -= 1;
        }

        // 3. Coupling strategy
        if gb.read_bit() != 0 {
            bit_alloc_stages.fill(3);
            self.cpl_in_use[blk] = gb.read_bit() != 0;
            if self.cpl_in_use[blk] {
                if self.channel_mode < AC3_CHMODE_STEREO {
                    return Err(Error::InvalidData("AC-3 coupling in mono".into()));
                }
                for ch in 1..=fbw {
                    self.channel_in_cpl[ch] = gb.read_bit() != 0;
                }
                if self.channel_mode == AC3_CHMODE_STEREO {
                    self.phase_flags_in_use = gb.read_bit() != 0;
                }
                let cpl_start_subband = gb.read(4) as usize;
                let cpl_end_subband = gb.read(4) as usize + 3;
                if cpl_start_subband >= cpl_end_subband || cpl_end_subband > 18 {
                    return Err(Error::InvalidData("AC-3 invalid coupling range".into()));
                }
                self.start_freq[CPL_CH] = cpl_start_subband * 12 + 37;
                self.end_freq[CPL_CH] = cpl_end_subband * 12 + 37;
                let n_subbands = cpl_end_subband - cpl_start_subband;
                if blk == 0 {
                    self.cpl_band_struct = DEFAULT_CPL_BAND_STRUCT;
                }
                for sb in 0..n_subbands.saturating_sub(1) {
                    self.cpl_band_struct[cpl_start_subband + 1 + sb] = gb.read_bit() as u8;
                }
                let mut n_bands = n_subbands;
                let mut bnd_sz = [0usize; 18];
                bnd_sz[0] = 12;
                let mut bnd = 0usize;
                for sb in 1..n_subbands {
                    if self.cpl_band_struct[cpl_start_subband + sb] != 0 {
                        bnd_sz[bnd] += 12;
                        n_bands -= 1;
                    } else {
                        bnd += 1;
                        bnd_sz[bnd] = 12;
                    }
                }
                self.num_cpl_bands = n_bands;
                self.cpl_band_sizes[..n_bands].copy_from_slice(&bnd_sz[..n_bands]);
            } else {
                for ch in 1..=fbw {
                    self.channel_in_cpl[ch] = false;
                }
                self.phase_flags_in_use = false;
            }
        } else if blk == 0 {
            return Err(Error::InvalidData(
                "AC-3 missing coupling strategy in block 0".into(),
            ));
        } else {
            self.cpl_in_use[blk] = self.cpl_in_use[blk - 1];
        }
        let cpl_in_use = self.cpl_in_use[blk];

        // 4. Coupling coordinates
        if cpl_in_use {
            let mut cpl_coords_exist = false;
            for ch in 1..=fbw {
                if self.channel_in_cpl[ch] {
                    if gb.read_bit() != 0 {
                        cpl_coords_exist = true;
                        let master = 3 * gb.read(2) as i32;
                        for bnd in 0..self.num_cpl_bands {
                            let exp = gb.read(4) as i32;
                            let mant = gb.read(4) as i32;
                            let v = if exp == 15 {
                                mant << 22
                            } else {
                                (mant + 16) << 21
                            };
                            self.cpl_coords[ch][bnd] = v >> (exp + master);
                        }
                    } else if blk == 0 {
                        return Err(Error::InvalidData(
                            "AC-3 missing coupling coords in block 0".into(),
                        ));
                    }
                }
            }
            if self.channel_mode == AC3_CHMODE_STEREO && cpl_coords_exist {
                for bnd in 0..self.num_cpl_bands {
                    self.phase_flags[bnd] = self.phase_flags_in_use && gb.read_bit() != 0;
                }
            }
        }

        // 5. Stereo rematrixing
        if self.channel_mode == AC3_CHMODE_STEREO {
            if gb.read_bit() != 0 {
                let mut nb = 4usize;
                if cpl_in_use && self.start_freq[CPL_CH] <= 61 {
                    nb -= 1 + usize::from(self.start_freq[CPL_CH] == 37);
                }
                self.num_rematrixing_bands = nb;
                for bnd in 0..nb {
                    self.rematrixing_flags[bnd] = gb.read_bit() != 0;
                }
            } else if blk == 0 {
                self.num_rematrixing_bands = 0;
            }
        }

        // 6. Exponent strategies
        let first_ch = usize::from(!cpl_in_use);
        for ch in first_ch..=self.channels {
            let bits = if self.lfe_on && ch == self.lfe_ch {
                1
            } else {
                2
            };
            self.exp_strategy[ch] = gb.read(bits) as u8;
            if self.exp_strategy[ch] != EXP_REUSE {
                bit_alloc_stages[ch] = 3;
            }
        }

        // 7. Channel bandwidths & exponent group counts
        for ch in 1..=fbw {
            self.start_freq[ch] = 0;
            if self.exp_strategy[ch] != EXP_REUSE {
                let prev = self.end_freq[ch];
                if self.channel_in_cpl[ch] {
                    self.end_freq[ch] = self.start_freq[CPL_CH];
                } else {
                    let bw = gb.read(6) as usize;
                    if bw > 60 {
                        return Err(Error::InvalidData("AC-3 bandwidth > 60".into()));
                    }
                    self.end_freq[ch] = bw * 3 + 73;
                }
                let gs = 3usize << (self.exp_strategy[ch] - 1);
                self.num_exp_groups[ch] = (self.end_freq[ch] + gs - 4) / gs;
                if blk > 0 && self.end_freq[ch] != prev {
                    bit_alloc_stages.fill(3);
                }
            }
        }
        if cpl_in_use && self.exp_strategy[CPL_CH] != EXP_REUSE {
            self.num_exp_groups[CPL_CH] = (self.end_freq[CPL_CH] - self.start_freq[CPL_CH])
                / (3usize << (self.exp_strategy[CPL_CH] - 1));
        }

        // 8. Decode exponents
        for ch in first_ch..=self.channels {
            if self.exp_strategy[ch] != EXP_REUSE {
                let absexp = (gb.read(4) << usize::from(ch == CPL_CH)) as i8;
                self.dexps[ch][0] = absexp;
                let off = self.start_freq[ch] + usize::from(ch != CPL_CH);
                Self::decode_exponents(
                    gb,
                    self.exp_strategy[ch],
                    self.num_exp_groups[ch],
                    absexp,
                    &mut self.dexps[ch][off..],
                )?;
                if ch != CPL_CH && !(self.lfe_on && ch == self.lfe_ch) {
                    gb.skip(2); // gainrng
                }
            }
        }

        // 9. Bit allocation parameters
        if gb.read_bit() != 0 {
            self.bap_params.slow_decay =
                SLOW_DECAY_TAB[gb.read(2) as usize] >> self.bap_params.sr_shift;
            self.bap_params.fast_decay =
                FAST_DECAY_TAB[gb.read(2) as usize] >> self.bap_params.sr_shift;
            self.bap_params.slow_gain = SLOW_GAIN_TAB[gb.read(2) as usize];
            self.bap_params.db_per_bit = DB_PER_BIT_TAB[gb.read(2) as usize];
            self.bap_params.floor = FLOOR_TAB[gb.read(3) as usize];
            for ch in first_ch..=self.channels {
                bit_alloc_stages[ch] = bit_alloc_stages[ch].max(2);
            }
        } else if blk == 0 {
            return Err(Error::InvalidData(
                "AC-3 missing bit-alloc info in block 0".into(),
            ));
        }

        // 10. SNR offsets & fast gains
        if gb.read_bit() != 0 {
            let csnr = (gb.read(6) as i32 - 15) << 4;
            for ch in first_ch..=self.channels {
                let snr = (csnr + gb.read(4) as i32) << 2;
                if blk > 0 && self.snr_offset[ch] != snr {
                    bit_alloc_stages[ch] = bit_alloc_stages[ch].max(1);
                }
                self.snr_offset[ch] = snr;
                let prev_fg = self.fast_gain[ch];
                self.fast_gain[ch] = FAST_GAIN_TAB[gb.read(3) as usize];
                if blk > 0 && prev_fg != self.fast_gain[ch] {
                    bit_alloc_stages[ch] = bit_alloc_stages[ch].max(2);
                }
            }
        } else if blk == 0 {
            return Err(Error::InvalidData(
                "AC-3 missing SNR offsets in block 0".into(),
            ));
        }

        // 11. Coupling leak info
        if cpl_in_use {
            if gb.read_bit() != 0 {
                let fl = gb.read(3) as i32;
                let sl = gb.read(3) as i32;
                if blk > 0
                    && (fl != self.bap_params.cpl_fast_leak || sl != self.bap_params.cpl_slow_leak)
                {
                    bit_alloc_stages[CPL_CH] = bit_alloc_stages[CPL_CH].max(2);
                }
                self.bap_params.cpl_fast_leak = fl;
                self.bap_params.cpl_slow_leak = sl;
            } else if blk == 0 {
                return Err(Error::InvalidData(
                    "AC-3 missing coupling leak in block 0".into(),
                ));
            }
        }

        // 12. Delta bit allocation
        if gb.read_bit() != 0 {
            for ch in first_ch..=fbw {
                self.dba_mode[ch] = gb.read(2) as u8;
                if self.dba_mode[ch] == DBA_RESERVED {
                    return Err(Error::InvalidData("AC-3 DBA reserved".into()));
                }
                bit_alloc_stages[ch] = bit_alloc_stages[ch].max(2);
            }
            for ch in first_ch..=fbw {
                if self.dba_mode[ch] == DBA_NEW {
                    self.dba_nsegs[ch] = gb.read(3) as usize + 1;
                    for seg in 0..self.dba_nsegs[ch] {
                        self.dba_offsets[ch][seg] = gb.read(5) as u8;
                        self.dba_lengths[ch][seg] = gb.read(4) as u8;
                        self.dba_values[ch][seg] = gb.read(3) as u8;
                    }
                    bit_alloc_stages[ch] = bit_alloc_stages[ch].max(2);
                }
            }
        } else if blk == 0 {
            for ch in 0..=self.channels {
                self.dba_mode[ch] = DBA_NONE;
            }
        }

        // 13. Run bit allocation stages
        for ch in first_ch..=self.channels {
            if bit_alloc_stages[ch] > 2 {
                bit_alloc_calc_psd(
                    &self.dexps[ch],
                    self.start_freq[ch],
                    self.end_freq[ch],
                    &mut self.psd[ch],
                    &mut self.band_psd[ch],
                );
            }
            if bit_alloc_stages[ch] > 1 {
                bit_alloc_calc_mask(
                    &self.bap_params,
                    &self.band_psd[ch],
                    self.start_freq[ch],
                    self.end_freq[ch],
                    self.fast_gain[ch],
                    self.lfe_on && ch == self.lfe_ch,
                    self.dba_mode[ch],
                    self.dba_nsegs[ch],
                    &self.dba_offsets[ch],
                    &self.dba_lengths[ch],
                    &self.dba_values[ch],
                    &mut self.mask[ch],
                )?;
            }
            if bit_alloc_stages[ch] > 0 {
                bit_alloc_calc_bap(
                    &self.mask[ch],
                    &self.psd[ch],
                    self.start_freq[ch],
                    self.end_freq[ch],
                    self.snr_offset[ch],
                    self.bap_params.floor,
                    &mut self.bap[ch],
                );
            }
        }

        // 14. Skip dummy data
        if gb.read_bit() != 0 {
            let skipl = gb.read(9) as usize;
            gb.skip(8 * skipl);
        }

        // 15. Unpack mantissas & uncouple
        let mut mg = MantGroups {
            b1_mant: [0; 2],
            b2_mant: [0; 2],
            b4_mant: 0,
            b1: 0,
            b2: 0,
            b4: 0,
        };
        let mut got_cpl = false;
        for ch in 1..=self.channels {
            self.decode_transform_coeffs_ch(gb, ch, &mut mg);
            let end = if self.channel_in_cpl[ch] {
                if !got_cpl {
                    self.decode_transform_coeffs_ch(gb, CPL_CH, &mut mg);
                    self.calc_transform_coeffs_cpl();
                    got_cpl = true;
                }
                self.end_freq[CPL_CH]
            } else {
                self.end_freq[ch]
            };
            self.coeffs[ch][end..256].fill(0.0);
        }

        // 16. Stereo rematrixing
        if self.channel_mode == AC3_CHMODE_STEREO {
            let end = self.end_freq[1].min(self.end_freq[2]);
            for bnd in 0..self.num_rematrixing_bands {
                if self.rematrixing_flags[bnd] {
                    let bnd_end = end.min(REMATRIX_BAND_TAB[bnd + 1]);
                    for bin in REMATRIX_BAND_TAB[bnd]..bnd_end {
                        let c1 = self.coeffs[1][bin];
                        let c2 = self.coeffs[2][bin];
                        self.coeffs[1][bin] = c1 + c2;
                        self.coeffs[2][bin] = c1 - c2;
                    }
                }
            }
        }

        // 17. Scale coefficients (SIMD vector_fmul_scalar) & IMDCT + overlap-add windowing
        let ch_map = &DEC_CHANNEL_MAP[self.channel_mode as usize][usize::from(self.lfe_on)];
        for out_ch in 0..self.channels {
            let ch = ch_map[out_ch] as usize + 1;
            let audio_ch = if self.channel_mode == AC3_CHMODE_DUALMONO && ch <= 2 {
                2 - ch
            } else {
                0
            };
            let gain = self.dynamic_range[audio_ch] * (1.0f32 / 4_194_304.0f32);
            self.fdsp
                .vector_fmul_scalar(&mut self.transform_coeffs[ch], &self.coeffs[ch], gain);

            let dst = &mut out_ch_bufs[out_ch][blk * AC3_BLOCK_SIZE..(blk + 1) * AC3_BLOCK_SIZE];
            let mut tmp = [0f32; 256];
            if self.block_switch[ch] {
                let mut x = [0f32; 128];
                let mut half_out = [0f32; 128];
                for i in 0..128 {
                    x[i] = self.transform_coeffs[ch][2 * i];
                }
                self.imdct_128(&x, &mut half_out);
                self.fdsp
                    .vector_fmul_window(dst, &self.delay[ch - 1], &half_out, &t.window, 128);
                for i in 0..128 {
                    x[i] = self.transform_coeffs[ch][2 * i + 1];
                }
                self.imdct_128(&x, &mut half_out);
                self.delay[ch - 1].copy_from_slice(&half_out);
            } else {
                self.imdct_256(&self.transform_coeffs[ch], &mut tmp);
                self.fdsp
                    .vector_fmul_window(dst, &self.delay[ch - 1], &tmp[..128], &t.window, 128);
                self.delay[ch - 1].copy_from_slice(&tmp[128..256]);
            }
        }
        Ok(())
    }
}

impl AudioDecoder for Ac3Decoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        if params.codec_id != CodecId::Ac3 {
            return Err(Error::Unsupported(format!(
                "codec '{}' is not AC-3",
                params.codec_id.name()
            )));
        }
        self.params = params.clone();
        self.params.codec_type = MediaType::Audio;
        self.params.sample_fmt = SampleFormat::Fltp;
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
        let buf = pkt.as_slice();
        let hdr = parse_ac3_header(buf)?;
        if buf.len() < hdr.frame_size {
            return Err(Error::InvalidData("AC-3 truncated frame".into()));
        }

        self.channel_mode = hdr.channel_mode;
        self.lfe_on = hdr.lfe_on;
        self.channels = hdr.channels as usize;
        self.fbw_channels = self.channels - usize::from(self.lfe_on);
        self.lfe_ch = self.fbw_channels + 1;
        self.bap_params.sr_code = hdr.sr_code as usize;
        self.bap_params.sr_shift = hdr.sr_shift as usize;
        if self.lfe_on {
            self.start_freq[self.lfe_ch] = 0;
            self.end_freq[self.lfe_ch] = 7;
            self.num_exp_groups[self.lfe_ch] = 2;
            self.channel_in_cpl[self.lfe_ch] = false;
        }
        self.block_switch.fill(false);

        let mut gb = BitReader::new(&buf[..hdr.frame_size]);
        gb.pos = hdr.header_bits;

        let mut out_bufs = vec![[0f32; 1536]; self.channels];
        for blk in 0..6usize {
            if gb.bits_left() == 0 {
                return Err(Error::InvalidData("AC-3 premature end of frame".into()));
            }
            self.decode_audio_block(&mut gb, blk, &mut out_bufs)?;
        }

        let layout = ChannelLayout::default_for(self.channels);
        let mut frame = AudioFrame::alloc(SampleFormat::Fltp, layout, 1536)?;
        frame.sample_rate = hdr.sample_rate as i32;
        frame.pts = pkt.pts;
        frame.duration = 1536;
        frame.time_base = pkt.time_base;
        for ch in 0..self.channels {
            let dst = frame.plane_mut(ch);
            for (i, &s) in out_bufs[ch].iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&s.to_ne_bytes());
            }
        }
        self.pending = Some(frame);
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<AudioFrame> {
        match self.pending.take() {
            Some(f) => Ok(f),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
}
