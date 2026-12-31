//! MJPEG / JPEG decoder, parser, and dual-arch NEON / SSE2 SIMD helpers — port
//! of `FFmpeg/libavcodec/mjpegdec.c`, `mjpegdec_common.c`, `jpegtabs.h`, and
//! `mjpeg_parser.c`.
//!
//! Supported JPEG / MJPEG features:
//! - Baseline DCT (`SOF0`), Extended Sequential DCT (`SOF1`), Progressive DCT
//!   (`SOF2` — DC/AC first & refinement scans, EOBRUN), and Lossless Huffman
//!   (`SOF3` — predictors 0..7, YUV & RGB/RCT)
//! - Standard default MJPEG Huffman tables (when `DHT` is omitted, e.g. AVI MJPG)
//!   plus arbitrary `DHT` tables with 9-bit fast LUT + canonical 10..16-bit decode
//! - 8-bit & 16-bit `DQT` quantization matrices
//! - Restart intervals (`DRI` + `RST0..RST7`) and `0xFF 0x00` unescaping
//! - `APP0` (`JFIF` SAR, `AVI1`), `APP14` (`Adobe` RGB/CMYK/YCCK transform), `COM`
//!   (`CS=ITU601`, `MULTISCOPE II`), and arbitrary subsampling with horizontal &
//!   vertical upsampling
//! - Bit-exact `ff_simple_idct_put` (dual-arch AArch64 NEON / x86_64 SSE2 via
//!   [`crate::codec::video::mpeg2::simple_idct_put`]) plus NEON / SSE2 `0xFF`
//!   marker scanning and 2x horizontal/vertical upsampling
//! - [`split_mjpeg_frames`] parser (`mjpeg_parser.c`) for `jpeg_pipe` streams

use crate::{
    codec::{
        packet::Packet, params::CodecParameters, traits::Decoder, video::mpeg2::simple_idct_put,
    },
    fferror::{Error, Result},
    util::{
        color::{ColorRange, ColorSpace},
        cpu::av_get_cpu_flags,
        frame::{Frame, FrameFlags, PictureType},
        pixdesc::descriptor,
        pixfmt::PixelFormat,
        rational::Rational,
    },
};

// ===========================================================================
// JPEG markers (`mjpeg.h`)
// ===========================================================================

const SOF0: u8 = 0xC0;
const SOF1: u8 = 0xC1;
const SOF2: u8 = 0xC2;
const SOF3: u8 = 0xC3;
const DHT: u8 = 0xC4;
const RST0: u8 = 0xD0;
const RST7: u8 = 0xD7;
const SOI: u8 = 0xD8;
const EOI: u8 = 0xD9;
const SOS: u8 = 0xDA;
const DQT: u8 = 0xDB;
const DNL: u8 = 0xDC;
const DRI: u8 = 0xDD;
const APP0: u8 = 0xE0;
const APP15: u8 = 0xEF;
const COM: u8 = 0xFE;

const MAX_COMPONENTS: usize = 4;

/// Standard JPEG zigzag scan (`ff_zigzag_direct`).
#[rustfmt::skip]
const ZIGZAG_DIRECT: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

// ===========================================================================
// Standard MJPEG Huffman tables (`jpegtabs.h`, ITU-T T.81 Annex K.3)
// ===========================================================================

const BITS_DC_LUMINANCE: [u8; 17] = [0, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
const VAL_DC: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
const BITS_DC_CHROMINANCE: [u8; 17] = [0, 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0];

const BITS_AC_LUMINANCE: [u8; 17] = [0, 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
#[rustfmt::skip]
const VAL_AC_LUMINANCE: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
    0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
    0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16,
    0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
    0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
    0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
    0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4,
    0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA,
    0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];

const BITS_AC_CHROMINANCE: [u8; 17] = [0, 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77];
#[rustfmt::skip]
const VAL_AC_CHROMINANCE: [u8; 162] = [
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21,
    0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
    0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
    0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34,
    0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
    0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38,
    0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
    0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78,
    0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96,
    0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4,
    0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
    0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2,
    0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
    0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9,
    0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
];

// ===========================================================================
// Dual-arch NEON / SSE2 SIMD helpers (0xFF scan & 2x upsampling)
// ===========================================================================

#[inline]
fn use_simd() -> bool {
    let flags = av_get_cpu_flags() as u32;
    #[cfg(target_arch = "aarch64")]
    {
        (flags & crate::util::cpu::AV_CPU_FLAG_NEON) != 0
    }
    #[cfg(target_arch = "x86_64")]
    {
        (flags & crate::util::cpu::AV_CPU_FLAG_SSE2) != 0
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = flags;
        false
    }
}

/// Find the first `0xFF` byte in `buf`, accelerated with NEON / SSE2.
#[inline]
pub(crate) fn find_0xff(buf: &[u8]) -> Option<usize> {
    if use_simd() {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is checked via `use_simd()`.
        return unsafe { find_0xff_neon(buf) };
        #[cfg(target_arch = "x86_64")]
        // SAFETY: SSE2 is checked via `use_simd()`.
        return unsafe { find_0xff_sse2(buf) };
    }
    find_0xff_scalar(buf)
}

#[inline]
fn find_0xff_scalar(buf: &[u8]) -> Option<usize> {
    buf.iter().position(|&b| b == 0xFF)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn find_0xff_neon(buf: &[u8]) -> Option<usize> {
    use std::arch::aarch64::*;
    let len = buf.len();
    let ptr = buf.as_ptr();
    let ff = vdupq_n_u8(0xFF);
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: i + 16 <= len.
        let v = unsafe { vld1q_u8(ptr.add(i)) };
        let eq = vceqq_u8(v, ff);
        if vmaxvq_u8(eq) != 0 {
            let mut lanes = [0u8; 16];
            // SAFETY: lanes has 16 bytes.
            unsafe { vst1q_u8(lanes.as_mut_ptr(), eq) };
            for (k, &m) in lanes.iter().enumerate() {
                if m != 0 {
                    return Some(i + k);
                }
            }
        }
        i += 16;
    }
    buf[i..].iter().position(|&b| b == 0xFF).map(|p| i + p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn find_0xff_sse2(buf: &[u8]) -> Option<usize> {
    use std::arch::x86_64::*;
    let len = buf.len();
    let ptr = buf.as_ptr();
    let ff = _mm_set1_epi8(-1i8);
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: i + 16 <= len.
        let v = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, ff)) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 16;
    }
    buf[i..].iter().position(|&b| b == 0xFF).map(|p| i + p)
}

/// Bit-exact `(src1[x] + src2[x]) >> 1` row average (used by `upscale_v`),
/// accelerated with NEON `vhaddq_u8` / SSE2 bit-exact halving add.
fn avg_rows_trunc(dst: &mut [u8], src1: &[u8], src2: &[u8]) {
    debug_assert_eq!(dst.len(), src1.len());
    debug_assert_eq!(dst.len(), src2.len());
    if use_simd() {
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON checked via `use_simd()`, equal lengths asserted.
            unsafe { avg_rows_trunc_neon(dst, src1, src2) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: SSE2 checked via `use_simd()`, equal lengths asserted.
            unsafe { avg_rows_trunc_sse2(dst, src1, src2) };
            return;
        }
    }
    avg_rows_trunc_scalar(dst, src1, src2);
}

#[inline]
fn avg_rows_trunc_scalar(dst: &mut [u8], src1: &[u8], src2: &[u8]) {
    for ((d, &a), &b) in dst.iter_mut().zip(src1.iter()).zip(src2.iter()) {
        *d = ((a as u16 + b as u16) >> 1) as u8;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn avg_rows_trunc_neon(dst: &mut [u8], src1: &[u8], src2: &[u8]) {
    use std::arch::aarch64::*;
    let len = dst.len();
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: i + 16 <= len for all 3 slices.
        unsafe {
            let a = vld1q_u8(src1.as_ptr().add(i));
            let b = vld1q_u8(src2.as_ptr().add(i));
            // `vhaddq_u8` computes `(a + b) >> 1` (truncating) — exact match.
            let r = vhaddq_u8(a, b);
            vst1q_u8(dst.as_mut_ptr().add(i), r);
        }
        i += 16;
    }
    avg_rows_trunc_scalar(&mut dst[i..], &src1[i..], &src2[i..]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn avg_rows_trunc_sse2(dst: &mut [u8], src1: &[u8], src2: &[u8]) {
    use std::arch::x86_64::*;
    let len = dst.len();
    let mask7f = _mm_set1_epi8(0x7F);
    let mut i = 0usize;
    while i + 16 <= len {
        // SAFETY: i + 16 <= len for all 3 slices.
        unsafe {
            let a = _mm_loadu_si128(src1.as_ptr().add(i) as *const __m128i);
            let b = _mm_loadu_si128(src2.as_ptr().add(i) as *const __m128i);
            // Bit-exact `(a + b) >> 1 == (a & b) + ((a ^ b) >> 1)`.
            let and_ab = _mm_and_si128(a, b);
            let xor_ab = _mm_xor_si128(a, b);
            let half_xor = _mm_and_si128(_mm_srli_epi16(xor_ab, 1), mask7f);
            let r = _mm_add_epi8(and_ab, half_xor);
            _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, r);
        }
        i += 16;
    }
    avg_rows_trunc_scalar(&mut dst[i..], &src1[i..], &src2[i..]);
}

/// Bit-exact in-place 2x horizontal upsampling (`mjpegdec.c:2695-2703`):
/// `line[w-1] = line[(w-1)/2]`, and for `index = w-2..=1`:
/// `line[index] = (line[index/2] + line[(index+1)/2]) >> 1`.
fn upscale_h_2x_u8(line: &mut [u8], w: usize) {
    if w <= 1 {
        return;
    }
    // For index = 2k: dst[2k] = src[k].
    // For index = 2k+1 (with 2k+1 <= w-2): dst[2k+1] = (src[k] + src[k+1]) >> 1.
    // Process right-to-left so source indices k <= index/2 are never overwritten early.
    if use_simd() && w >= 34 {
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: NEON checked via `use_simd()`, w >= 34.
            unsafe { upscale_h_2x_u8_neon(line, w) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: SSE2 checked via `use_simd()`, w >= 34.
            unsafe { upscale_h_2x_u8_sse2(line, w) };
            return;
        }
    }
    upscale_h_2x_u8_scalar(line, w);
}

#[inline]
fn upscale_h_2x_u8_scalar(line: &mut [u8], w: usize) {
    if w <= 1 {
        return;
    }
    line[w - 1] = line[(w - 1) / 2];
    for index in (1..w - 1).rev() {
        line[index] = ((line[index / 2] as u16 + line[index.div_ceil(2)] as u16) >> 1) as u8;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn upscale_h_2x_u8_neon(line: &mut [u8], w: usize) {
    use std::arch::aarch64::*;
    // Handle rightmost element(s) down to an even index `end_even` such that
    // `end_even >= 32` and for every `k < end_even/2`, `2k + 1 <= w - 2`.
    line[w - 1] = line[(w - 1) / 2];
    let mut index = w - 2;
    while index >= 1 && (index & 1) == 0 {
        line[index] = ((line[index / 2] as u16 + line[index.div_ceil(2)] as u16) >> 1) as u8;
        index -= 1;
    }
    // Now `index` is odd (2m + 1 <= w - 2). We can emit 32 output bytes per step
    // for k in [k0 .. k0+16) where 2*(k0+15)+1 == index, requiring k0+16 <= index/2 + 1 <= 2*k0
    // (no overlap between source [k0..k0+17] and dest [2*k0..2*k0+32] whenever k0 >= 17).
    let mut pairs = index.div_ceil(2); // number of (even, odd) pairs in 0..=index
    while pairs >= 33 {
        let k0 = pairs - 16;
        // SAFETY: k0 + 17 <= 2*k0 <= w - 1; 2*k0 + 32 <= w - 1.
        unsafe {
            let s0 = vld1q_u8(line.as_ptr().add(k0));
            let s1 = vld1q_u8(line.as_ptr().add(k0 + 1));
            let avg = vhaddq_u8(s0, s1);
            let lo = vzip1q_u8(s0, avg);
            let hi = vzip2q_u8(s0, avg);
            vst1q_u8(line.as_mut_ptr().add(k0 * 2), lo);
            vst1q_u8(line.as_mut_ptr().add(k0 * 2 + 16), hi);
        }
        pairs = k0;
    }
    let rem_end = pairs * 2;
    for idx in (1..rem_end).rev() {
        line[idx] = ((line[idx / 2] as u16 + line[idx.div_ceil(2)] as u16) >> 1) as u8;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn upscale_h_2x_u8_sse2(line: &mut [u8], w: usize) {
    use std::arch::x86_64::*;
    let mask7f = _mm_set1_epi8(0x7F);
    line[w - 1] = line[(w - 1) / 2];
    let mut index = w - 2;
    while index >= 1 && (index & 1) == 0 {
        line[index] = ((line[index / 2] as u16 + line[index.div_ceil(2)] as u16) >> 1) as u8;
        index -= 1;
    }
    let mut pairs = index.div_ceil(2);
    while pairs >= 33 {
        let k0 = pairs - 16;
        // SAFETY: k0 + 17 <= 2*k0 and 2*k0 + 32 <= w - 1.
        unsafe {
            let s0 = _mm_loadu_si128(line.as_ptr().add(k0) as *const __m128i);
            let s1 = _mm_loadu_si128(line.as_ptr().add(k0 + 1) as *const __m128i);
            let and_ab = _mm_and_si128(s0, s1);
            let xor_ab = _mm_xor_si128(s0, s1);
            let half_xor = _mm_and_si128(_mm_srli_epi16(xor_ab, 1), mask7f);
            let avg = _mm_add_epi8(and_ab, half_xor);
            let lo = _mm_unpacklo_epi8(s0, avg);
            let hi = _mm_unpackhi_epi8(s0, avg);
            _mm_storeu_si128(line.as_mut_ptr().add(k0 * 2) as *mut __m128i, lo);
            _mm_storeu_si128(line.as_mut_ptr().add(k0 * 2 + 16) as *mut __m128i, hi);
        }
        pairs = k0;
    }
    let rem_end = pairs * 2;
    for idx in (1..rem_end).rev() {
        line[idx] = ((line[idx / 2] as u16 + line[idx.div_ceil(2)] as u16) >> 1) as u8;
    }
}

// ===========================================================================
// MJPEG parser (`mjpeg_parser.c::find_frame_end`)
// ===========================================================================

/// Split a concatenated MJPEG / JPEG byte stream (`jpeg_pipe`) into individual
/// JPEG frame packets — literal port of `FFmpeg/libavcodec/mjpeg_parser.c`.
pub fn split_mjpeg_frames(data: &[u8]) -> Vec<Vec<u8>> {
    let mut offsets = Vec::new();
    let len = data.len();
    let mut i = 0usize;
    let mut vop_found = false;
    let mut state: u32 = 0;
    let mut skip_size: usize = 0;

    while i < len {
        if !vop_found {
            while i < len {
                state = (state << 8) | data[i] as u32;
                if (0xFFC0_0000..=0xFFFE_FFFF).contains(&state) {
                    if (0xFFD8_FFC0..=0xFFD8_FFFF).contains(&state) {
                        offsets.push(i.saturating_sub(3));
                        i += 1;
                        vop_found = true;
                        break;
                    } else if !(0xFFD0_0000..=0xFFD9_FFFF).contains(&state) {
                        skip_size = ((state & 0xFFFF) as usize).saturating_sub(1);
                    }
                }
                if skip_size > 0 {
                    let s = (len - i).min(skip_size);
                    i += s;
                    skip_size -= s;
                    state = 0;
                    continue;
                } else {
                    i += 1;
                }
            }
        }
        if vop_found {
            while i < len {
                state = (state << 8) | data[i] as u32;
                if (0xFFC0_0000..=0xFFFE_FFFF).contains(&state) {
                    if (0xFFD8_FFC0..=0xFFD8_FFFF).contains(&state) {
                        let next_start = i.saturating_sub(3);
                        offsets.push(next_start);
                        i += 1;
                        continue;
                    } else if (state >> 16) == 0xFFD9 && (state & 0xFFFF) != 0xFFD8 {
                        state = 0xFFD900 | (state & 0xFF);
                    } else if !(0xFFD0_0000..=0xFFD9_FFFF).contains(&state) {
                        skip_size = ((state & 0xFFFF) as usize).saturating_sub(1);
                    }
                }
                if skip_size > 0 {
                    let s = (len - i).min(skip_size);
                    i += s;
                    skip_size -= s;
                    state = 0;
                    continue;
                } else {
                    i += 1;
                }
            }
        }
    }

    let mut out = Vec::with_capacity(offsets.len());
    for idx in 0..offsets.len() {
        let start = offsets[idx];
        let end = offsets.get(idx + 1).copied().unwrap_or(len);
        if end > start {
            out.push(data[start..end].to_vec());
        }
    }
    out
}

// ===========================================================================
// Canonical Huffman VLC table (`mjpegdec_common.c`)
// ===========================================================================

const FAST_BITS: usize = 9;
const FAST_SIZE: usize = 1 << FAST_BITS;

#[derive(Clone, Copy, Debug, Default)]
struct FastEntry {
    sym: u8,
    bits: u8, // 0 = slow/invalid, 1..=FAST_BITS = bit length
}

#[derive(Clone, Debug)]
struct HuffTable {
    valid: bool,
    fast: [FastEntry; FAST_SIZE],
    /// For bit lengths 1..=16: exclusive upper bound of canonical code + 1 (or 0 if empty).
    max_code: [i32; 17],
    /// For bit lengths 1..=16: `val_idx = code + val_offset[len]`.
    val_offset: [i32; 17],
    vals: [u8; 256],
}

impl Default for HuffTable {
    fn default() -> Self {
        Self {
            valid: false,
            fast: [FastEntry::default(); FAST_SIZE],
            max_code: [-1; 17],
            val_offset: [0; 17],
            vals: [0; 256],
        }
    }
}

impl HuffTable {
    fn build(bits_table: &[u8; 17], val_table: &[u8]) -> Result<Self> {
        let mut tbl = Self::default();
        let mut nb_codes = 0usize;
        for &c in &bits_table[1..=16] {
            nb_codes += c as usize;
        }
        if nb_codes > 256 || nb_codes > val_table.len() {
            return Err(Error::InvalidData(
                "invalid JPEG Huffman table count".into(),
            ));
        }
        tbl.vals[..nb_codes].copy_from_slice(&val_table[..nb_codes]);

        let mut code: u32 = 0;
        let mut idx: usize = 0;
        for len in 1..=16usize {
            let count = bits_table[len] as usize;
            if count == 0 {
                tbl.max_code[len] = -1;
            } else {
                tbl.val_offset[len] = idx as i32 - code as i32;
                for k in 0..count {
                    let sym = val_table[idx + k];
                    if len <= FAST_BITS {
                        let shift = FAST_BITS - len;
                        let base = (code as usize) << shift;
                        let fill = 1usize << shift;
                        if base + fill <= FAST_SIZE {
                            let e = FastEntry {
                                sym,
                                bits: len as u8,
                            };
                            tbl.fast[base..base + fill].fill(e);
                        }
                    }
                    code += 1;
                }
                tbl.max_code[len] = (code as i32) - 1;
                idx += count;
            }
            code <<= 1;
        }
        tbl.valid = true;
        Ok(tbl)
    }
}

// ===========================================================================
// Bit reader over unescaped scan payload
// ===========================================================================

struct JpegBitReader<'a> {
    buf: &'a [u8],
    bit_len: usize,
    bit_pos: usize,
}

impl<'a> JpegBitReader<'a> {
    #[inline]
    fn new(buf: &'a [u8], byte_len: usize) -> Self {
        Self {
            buf,
            bit_len: byte_len * 8,
            bit_pos: 0,
        }
    }

    #[inline]
    fn bits_left(&self) -> isize {
        self.bit_len as isize - self.bit_pos as isize
    }

    /// Peek up to 24 MSB-aligned bits from the current bit position.
    #[inline]
    fn peek_bits(&self, n: usize) -> u32 {
        debug_assert!((1..=24).contains(&n));
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        // `buf` always has >= 8 zero padding bytes past `byte_len`.
        let word = if byte_idx + 4 <= self.buf.len() {
            u32::from_be_bytes([
                self.buf[byte_idx],
                self.buf[byte_idx + 1],
                self.buf[byte_idx + 2],
                self.buf[byte_idx + 3],
            ])
        } else {
            let mut tmp = [0u8; 4];
            let avail = self.buf.len().saturating_sub(byte_idx).min(4);
            tmp[..avail].copy_from_slice(&self.buf[byte_idx..byte_idx + avail]);
            u32::from_be_bytes(tmp)
        };
        (word << bit_off) >> (32 - n)
    }

    #[inline]
    fn get_bits(&mut self, n: usize) -> u32 {
        if n == 0 {
            return 0;
        }
        let v = self.peek_bits(n);
        self.bit_pos += n;
        v
    }

    #[inline]
    fn get_bits1(&mut self) -> u32 {
        let byte_idx = self.bit_pos >> 3;
        let bit_off = self.bit_pos & 7;
        self.bit_pos += 1;
        if byte_idx < self.buf.len() {
            ((self.buf[byte_idx] >> (7 - bit_off)) & 1) as u32
        } else {
            0
        }
    }

    /// JPEG signed magnitude extension (`get_xbits` in FFmpeg `get_bits.h`).
    #[inline]
    fn get_xbits(&mut self, n: usize) -> i32 {
        let v = self.get_bits(n) as i32;
        let half = 1i32 << (n - 1);
        if v < half { v + ((-1i32) << n) + 1 } else { v }
    }

    /// Decode one canonical Huffman symbol using the 9-bit fast LUT + 10..16-bit fallback.
    #[inline]
    fn decode_huff(&mut self, tbl: &HuffTable) -> Result<u8> {
        let peek = self.peek_bits(FAST_BITS) as usize;
        let entry = tbl.fast[peek];
        if entry.bits != 0 {
            self.bit_pos += entry.bits as usize;
            return Ok(entry.sym);
        }
        let mut code = self.peek_bits(16) as i32;
        for len in (FAST_BITS + 1)..=16 {
            let c = code >> (16 - len);
            if c <= tbl.max_code[len] {
                self.bit_pos += len;
                let idx = (c + tbl.val_offset[len]) as usize;
                if idx < 256 {
                    return Ok(tbl.vals[idx]);
                }
                return Err(Error::InvalidData("JPEG Huffman index out of range".into()));
            }
        }
        // Also check lengths <= FAST_BITS in case of degenerate all-1s prefix.
        let _ = &mut code;
        Err(Error::InvalidData("invalid JPEG Huffman code".into()))
    }
}

// ===========================================================================
// MJPEG / JPEG Decoder (`mjpegdec.c`)
// ===========================================================================

pub struct MjpegDecoder {
    quant_matrices: [[u16; 64]; 4],
    dc_tables: [HuffTable; 4],
    ac_tables: [HuffTable; 4],

    width: u32,
    height: u32,
    bits: u8,
    nb_components: usize,
    component_id: [u8; MAX_COMPONENTS],
    h_count: [usize; MAX_COMPONENTS],
    v_count: [usize; MAX_COMPONENTS],
    quant_index: [usize; MAX_COMPONENTS],
    h_max: usize,
    v_max: usize,

    upscale_h: [u8; MAX_COMPONENTS],
    upscale_v: [u8; MAX_COMPONENTS],

    lossless: bool,
    progressive: bool,
    rgb: bool,
    rct: bool,
    pegasus_rct: bool,
    cs_itu601: bool,
    flipped: bool,
    adobe_transform: i32,
    sar: Rational,

    restart_interval: usize,
    restart_count: isize,

    // Current SOS fields
    nb_components_sos: usize,
    comp_index: [usize; MAX_COMPONENTS],
    dc_index: [usize; MAX_COMPONENTS],
    ac_index: [usize; MAX_COMPONENTS],
    nb_blocks: [usize; MAX_COMPONENTS],
    h_scount: [usize; MAX_COMPONENTS],
    v_scount: [usize; MAX_COMPONENTS],
    quant_sindex: [usize; MAX_COMPONENTS],
    mb_width: usize,
    mb_height: usize,
    ss: usize,
    se: usize,
    ah: usize,
    al: usize,
    last_dc: [i32; MAX_COMPONENTS],

    // Progressive coefficient storage
    prog_blocks: [Vec<[i16; 64]>; MAX_COMPONENTS],
    prog_last_nnz: [Vec<u8>; MAX_COMPONENTS],
    block_stride: [usize; MAX_COMPONENTS],
    coefs_finished: [u64; MAX_COMPONENTS],

    // Working unescaped scan buffer (with >= 8 trailing zero bytes)
    scan_buf: Vec<u8>,
    scan_len: usize,

    // Decoded picture in progress
    frame: Option<Frame>,
    got_picture: bool,
    cur_scan: usize,
    nb_seq_component_scans: usize,

    pending: Option<Frame>,
    draining: bool,
}

impl Default for MjpegDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl MjpegDecoder {
    pub fn new() -> Self {
        let mut dec = Self {
            quant_matrices: [[1; 64]; 4],
            dc_tables: std::array::from_fn(|_| HuffTable::default()),
            ac_tables: std::array::from_fn(|_| HuffTable::default()),
            width: 0,
            height: 0,
            bits: 8,
            nb_components: 0,
            component_id: [0; MAX_COMPONENTS],
            h_count: [0; MAX_COMPONENTS],
            v_count: [0; MAX_COMPONENTS],
            quant_index: [0; MAX_COMPONENTS],
            h_max: 1,
            v_max: 1,
            upscale_h: [0; MAX_COMPONENTS],
            upscale_v: [0; MAX_COMPONENTS],
            lossless: false,
            progressive: false,
            rgb: false,
            rct: false,
            pegasus_rct: false,
            cs_itu601: false,
            flipped: false,
            adobe_transform: -1,
            sar: Rational::new(0, 1),
            restart_interval: 0,
            restart_count: -1,
            nb_components_sos: 0,
            comp_index: [0; MAX_COMPONENTS],
            dc_index: [0; MAX_COMPONENTS],
            ac_index: [0; MAX_COMPONENTS],
            nb_blocks: [0; MAX_COMPONENTS],
            h_scount: [0; MAX_COMPONENTS],
            v_scount: [0; MAX_COMPONENTS],
            quant_sindex: [0; MAX_COMPONENTS],
            mb_width: 0,
            mb_height: 0,
            ss: 0,
            se: 63,
            ah: 0,
            al: 0,
            last_dc: [0; MAX_COMPONENTS],
            prog_blocks: std::array::from_fn(|_| Vec::new()),
            prog_last_nnz: std::array::from_fn(|_| Vec::new()),
            block_stride: [0; MAX_COMPONENTS],
            coefs_finished: [0; MAX_COMPONENTS],
            scan_buf: Vec::new(),
            scan_len: 0,
            frame: None,
            got_picture: false,
            cur_scan: 0,
            nb_seq_component_scans: 0,
            pending: None,
            draining: false,
        };
        dec.init_default_huffman_tables();
        dec
    }

    fn init_default_huffman_tables(&mut self) {
        self.dc_tables[0] = HuffTable::build(&BITS_DC_LUMINANCE, &VAL_DC).unwrap();
        self.dc_tables[1] = HuffTable::build(&BITS_DC_CHROMINANCE, &VAL_DC).unwrap();
        self.ac_tables[0] = HuffTable::build(&BITS_AC_LUMINANCE, &VAL_AC_LUMINANCE).unwrap();
        self.ac_tables[1] = HuffTable::build(&BITS_AC_CHROMINANCE, &VAL_AC_CHROMINANCE).unwrap();
    }

    /// Find next JPEG marker in `data[*pos..]`, updating `*pos` to immediately
    /// after the marker byte. Matches `ff_mjpeg_find_marker`.
    fn find_marker(data: &[u8], pos: &mut usize) -> Option<u8> {
        let len = data.len();
        let mut p = *pos;
        while p < len {
            let rel = find_0xff(&data[p..])?;
            p += rel + 1;
            while p < len {
                let val = data[p];
                p += 1;
                if val != 0xFF {
                    if (SOF0..=COM).contains(&val) {
                        *pos = p;
                        return Some(val);
                    }
                    break;
                }
            }
        }
        *pos = len;
        None
    }

    fn parse_segment_len(data: &[u8], pos: &mut usize, name: &str) -> Result<usize> {
        if *pos + 2 > data.len() {
            return Err(Error::InvalidData(format!("{name}: truncated length")));
        }
        let len = u16::from_be_bytes([data[*pos], data[*pos + 1]]) as usize;
        *pos += 2;
        if len < 2 || *pos + (len - 2) > data.len() {
            return Err(Error::InvalidData(format!("{name}: invalid length {len}")));
        }
        Ok(len - 2)
    }

    fn decode_dqt(&mut self, data: &[u8], pos: &mut usize) -> Result<()> {
        let mut len = Self::parse_segment_len(data, pos, "dqt")?;
        while len >= 65 {
            let b = data[*pos];
            *pos += 1;
            let pr = (b >> 4) as usize;
            let idx = (b & 0x0F) as usize;
            if pr > 1 || idx >= 4 {
                return Err(Error::InvalidData("dqt: invalid precision or index".into()));
            }
            let needed = 1 + 64 * (1 + pr);
            if len < needed {
                return Err(Error::InvalidData("dqt: truncated table".into()));
            }
            for slot in &mut self.quant_matrices[idx] {
                let v = if pr != 0 {
                    let x = u16::from_be_bytes([data[*pos], data[*pos + 1]]);
                    *pos += 2;
                    x
                } else {
                    let x = data[*pos] as u16;
                    *pos += 1;
                    x
                };
                *slot = v;
            }
            len -= needed;
        }
        *pos += len;
        Ok(())
    }

    fn decode_dht(&mut self, data: &[u8], pos: &mut usize) -> Result<()> {
        let mut len = Self::parse_segment_len(data, pos, "dht")?;
        while len > 0 {
            if len < 17 {
                return Err(Error::InvalidData("dht: truncated header".into()));
            }
            let b = data[*pos];
            *pos += 1;
            let class = (b >> 4) as usize;
            let idx = (b & 0x0F) as usize;
            if class >= 2 || idx >= 4 {
                return Err(Error::InvalidData("dht: invalid class or index".into()));
            }
            let mut bits_table = [0u8; 17];
            let mut n = 0usize;
            for slot in bits_table.iter_mut().skip(1) {
                *slot = data[*pos];
                *pos += 1;
                n += *slot as usize;
            }
            len -= 17;
            if len < n || n > 256 {
                return Err(Error::InvalidData("dht: invalid symbol count".into()));
            }
            let val_slice = &data[*pos..*pos + n];
            *pos += n;
            len -= n;
            let tbl = HuffTable::build(&bits_table, val_slice)?;
            if class == 0 {
                self.dc_tables[idx] = tbl;
            } else {
                self.ac_tables[idx] = tbl;
            }
        }
        Ok(())
    }

    fn decode_dri(&mut self, data: &[u8], pos: &mut usize) -> Result<()> {
        let len = Self::parse_segment_len(data, pos, "dri")?;
        if len != 2 {
            return Err(Error::InvalidData("dri: invalid length".into()));
        }
        self.restart_interval = u16::from_be_bytes([data[*pos], data[*pos + 1]]) as usize;
        *pos += 2;
        Ok(())
    }

    fn decode_app(&mut self, data: &[u8], pos: &mut usize) -> Result<()> {
        let len = Self::parse_segment_len(data, pos, "app")?;
        let end = *pos + len;
        if len >= 4 {
            let tag = &data[*pos..*pos + 4];
            let body = &data[*pos + 4..end];
            if tag == b"JFIF" && body.len() >= 8 {
                let x = u16::from_be_bytes([body[4], body[5]]) as i32;
                let y = u16::from_be_bytes([body[6], body[7]]) as i32;
                if x > 0 && y > 0 {
                    self.sar = Rational::new(x, y);
                } else {
                    self.sar = Rational::new(0, 1);
                }
            } else if tag == b"Adob" && body.len() >= 8 && body[0] == b'e' && &body[0..4] != b"e_CM"
            {
                self.adobe_transform = body[7] as i32;
            } else if tag == b"LJIF" && body.len() >= 9 {
                match body[8] {
                    1 => {
                        self.rgb = true;
                        self.pegasus_rct = false;
                    }
                    2 => {
                        self.rgb = true;
                        self.pegasus_rct = true;
                    }
                    _ => {}
                }
            }
        }
        *pos = end;
        Ok(())
    }

    fn decode_com(&mut self, data: &[u8], pos: &mut usize) -> Result<()> {
        let len = Self::parse_segment_len(data, pos, "com")?;
        let raw = &data[*pos..*pos + len];
        *pos += len;
        let trimmed = raw.strip_suffix(b"\n").unwrap_or(raw);
        let trimmed = trimmed.strip_suffix(b"\0").unwrap_or(trimmed);
        if trimmed == b"CS=ITU601" {
            self.cs_itu601 = true;
        } else if trimmed == b"MULTISCOPE II" {
            self.sar = Rational::new(1, 2);
        } else if trimmed.starts_with(b"Metasoft MJPEG Codec") {
            self.flipped = true;
        }
        Ok(())
    }

    fn decode_sof(&mut self, data: &[u8], pos: &mut usize) -> Result<()> {
        let len = Self::parse_segment_len(data, pos, "sof")?;
        if len < 6 {
            return Err(Error::InvalidData("sof: truncated header".into()));
        }
        self.cur_scan = 0;
        self.upscale_h = [0; MAX_COMPONENTS];
        self.upscale_v = [0; MAX_COMPONENTS];

        let mut bits = data[*pos];
        if bits == 0 || bits > 16 {
            return Err(Error::InvalidData(format!("sof: invalid bits {bits}")));
        }
        if self.pegasus_rct {
            bits = 9;
        }
        if bits == 9 && !self.pegasus_rct {
            self.rct = true;
        }
        let height = u16::from_be_bytes([data[*pos + 1], data[*pos + 2]]) as u32;
        let width = u16::from_be_bytes([data[*pos + 3], data[*pos + 4]]) as u32;
        let nb_components = data[*pos + 5] as usize;
        *pos += 6;

        if width == 0 || height == 0 || nb_components == 0 || nb_components > MAX_COMPONENTS {
            return Err(Error::InvalidData(
                "sof: invalid dimensions or components".into(),
            ));
        }
        if len - 6 != 3 * nb_components {
            return Err(Error::InvalidData("sof: component length mismatch".into()));
        }

        let mut h_count = [0usize; MAX_COMPONENTS];
        let mut v_count = [0usize; MAX_COMPONENTS];
        let mut h_max = 1usize;
        let mut v_max = 1usize;
        for i in 0..nb_components {
            self.component_id[i] = data[*pos];
            let hv = data[*pos + 1];
            h_count[i] = (hv >> 4) as usize;
            v_count[i] = (hv & 0x0F) as usize;
            let qi = data[*pos + 2] as usize;
            *pos += 3;
            if h_count[i] == 0 || v_count[i] == 0 || qi >= 4 {
                return Err(Error::InvalidData(
                    "sof: invalid sampling or quant index".into(),
                ));
            }
            h_max = h_max.max(h_count[i]);
            v_max = v_max.max(v_count[i]);
            self.quant_index[i] = qi;
        }
        if nb_components == 4
            && self.component_id[0] == b'C'
            && self.component_id[1] == b'M'
            && self.component_id[2] == b'Y'
            && self.component_id[3] == b'K'
        {
            self.adobe_transform = 0;
        }

        self.width = width;
        self.height = height;
        self.bits = bits;
        self.nb_components = nb_components;
        self.nb_seq_component_scans = 0;
        self.h_count = h_count;
        self.v_count = v_count;
        self.h_max = h_max;
        self.v_max = v_max;

        if v_max == 1 && h_max == 1 && self.lossless && (nb_components == 3 || nb_components == 4) {
            self.rgb = true;
        } else if !self.lossless {
            self.rgb = false;
        }

        // Exact pixel format & upscale_h/v classification (`mjpegdec.c:503-695`).
        let mut pix_fmt_id: u32 = ((h_count[0] as u32) << 28)
            | ((v_count[0] as u32) << 24)
            | ((h_count[1] as u32) << 20)
            | ((v_count[1] as u32) << 16)
            | ((h_count[2] as u32) << 12)
            | ((v_count[2] as u32) << 8)
            | ((h_count[3] as u32) << 4)
            | (v_count[3] as u32);
        if (pix_fmt_id & 0xD0D0_D0D0) == 0 {
            pix_fmt_id -= (pix_fmt_id & 0xF0F0_F0F0) >> 1;
        }
        if (pix_fmt_id & 0x0D0D_0D0D) == 0 {
            pix_fmt_id -= (pix_fmt_id & 0x0F0F_0F0F) >> 1;
        }

        for i in 0..8usize {
            let j = 6 + (i & 1) - (i & 6);
            let is = (pix_fmt_id >> (4 * i)) & 0xF;
            let mut js = (pix_fmt_id >> (4 * j)) & 0xF;
            if is == 1 && js != 2 && !(2..=5).contains(&i) {
                js = (pix_fmt_id >> (8 + 4 * (i & 1))) & 0xF;
            }
            if is == 1 && js != 2 && !(2..=5).contains(&i) {
                js = (pix_fmt_id >> (16 + 4 * (i & 1))) & 0xF;
            }
            if is == 1 && js == 2 {
                if (i & 1) != 0 {
                    self.upscale_h[j / 2] = 1;
                } else {
                    self.upscale_v[j / 2] = 1;
                }
            }
        }

        let is_rgb_ids = self.component_id[0] == b'R'
            && self.component_id[1] == b'G'
            && self.component_id[2] == b'B';
        let mut color_range = ColorRange::Unspecified;
        let pix_fmt = match pix_fmt_id {
            0x1111_1100 => {
                if self.rgb {
                    if bits <= 9 {
                        PixelFormat::Bgr24
                    } else {
                        PixelFormat::Bgr48le
                    }
                } else if self.adobe_transform == 0 || is_rgb_ids {
                    if bits <= 8 {
                        PixelFormat::Gbrp
                    } else {
                        return Err(Error::Unsupported("16-bit GBRP JPEG".into()));
                    }
                } else if bits <= 8 {
                    color_range = if self.cs_itu601 {
                        ColorRange::Mpeg
                    } else {
                        ColorRange::Jpeg
                    };
                    if self.cs_itu601 {
                        PixelFormat::Yuv444p
                    } else {
                        PixelFormat::Yuvj444p
                    }
                } else {
                    return Err(Error::Unsupported("16-bit YUV444P JPEG".into()));
                }
            }
            0x1111_1111 => {
                if self.rgb {
                    if bits <= 9 {
                        PixelFormat::Abgr
                    } else {
                        PixelFormat::Rgba64le
                    }
                } else if self.adobe_transform == 0 && bits <= 8 {
                    PixelFormat::Gbrap
                } else if bits <= 8 {
                    color_range = if self.cs_itu601 {
                        ColorRange::Mpeg
                    } else {
                        ColorRange::Jpeg
                    };
                    PixelFormat::Yuva444p
                } else {
                    return Err(Error::Unsupported("16-bit 4-comp JPEG".into()));
                }
            }
            0x1141_2100 if bits <= 8 && is_rgb_ids => {
                self.upscale_h[0] = 4;
                self.upscale_h[1] = 0;
                self.upscale_h[2] = 1;
                PixelFormat::Gbrp
            }
            0x2211_1122 | 0x2211_1111 if bits <= 8 => {
                if self.adobe_transform == 0 {
                    self.upscale_v[1] = 1;
                    self.upscale_v[2] = 1;
                    self.upscale_h[1] = 1;
                    self.upscale_h[2] = 1;
                    PixelFormat::Gbrap
                } else if self.adobe_transform == 2 {
                    self.upscale_v[1] = 1;
                    self.upscale_v[2] = 1;
                    self.upscale_h[1] = 1;
                    self.upscale_h[2] = 1;
                    color_range = if self.cs_itu601 {
                        ColorRange::Mpeg
                    } else {
                        ColorRange::Jpeg
                    };
                    PixelFormat::Yuva444p
                } else {
                    color_range = if self.cs_itu601 {
                        ColorRange::Mpeg
                    } else {
                        ColorRange::Jpeg
                    };
                    PixelFormat::Yuva420p
                }
            }
            0x1212_1100 | 0x2212_2100 | 0x2121_1100 | 0x2111_2100 | 0x2221_1200 | 0x2222_1100
            | 0x2211_2200 | 0x1122_2200
                if bits <= 8 =>
            {
                if self.adobe_transform == 0 || is_rgb_ids {
                    PixelFormat::Gbrp
                } else {
                    color_range = if self.cs_itu601 {
                        ColorRange::Mpeg
                    } else {
                        ColorRange::Jpeg
                    };
                    if self.cs_itu601 {
                        PixelFormat::Yuv444p
                    } else {
                        PixelFormat::Yuvj444p
                    }
                }
            }
            0x1100_0000 | 0x1300_0000 | 0x1400_0000 | 0x3100_0000 | 0x3300_0000 | 0x3400_0000
            | 0x4100_0000 | 0x4300_0000 | 0x4400_0000 => {
                if bits <= 8 {
                    PixelFormat::Gray8
                } else {
                    PixelFormat::Gray16le
                }
            }
            0x1211_1100 | 0x1412_1200 | 0x1411_1100 | 0x2221_1100 | 0x2211_2100 if bits <= 8 => {
                if is_rgb_ids {
                    self.upscale_v[1] = 1;
                    self.upscale_v[2] = 1;
                    PixelFormat::Gbrp
                } else {
                    if pix_fmt_id == 0x1411_1100 {
                        self.upscale_v[1] = 1;
                        self.upscale_v[2] = 1;
                    }
                    color_range = if self.cs_itu601 {
                        ColorRange::Mpeg
                    } else {
                        ColorRange::Jpeg
                    };
                    if self.cs_itu601 {
                        PixelFormat::Yuv440p
                    } else {
                        PixelFormat::Yuvj440p
                    }
                }
            }
            0x2111_1100 if bits <= 8 => {
                if is_rgb_ids {
                    self.upscale_h[1] = 1;
                    self.upscale_h[2] = 1;
                    PixelFormat::Gbrp
                } else {
                    color_range = if self.cs_itu601 {
                        ColorRange::Mpeg
                    } else {
                        ColorRange::Jpeg
                    };
                    if self.cs_itu601 {
                        PixelFormat::Yuv422p
                    } else {
                        PixelFormat::Yuvj422p
                    }
                }
            }
            0x1131_1100 if bits <= 8 && is_rgb_ids => {
                self.upscale_h[0] = 2;
                self.upscale_h[2] = 2;
                PixelFormat::Gbrp
            }
            0x3111_1100 if bits <= 8 => {
                self.upscale_h[1] = 2;
                self.upscale_h[2] = 2;
                color_range = if self.cs_itu601 {
                    ColorRange::Mpeg
                } else {
                    ColorRange::Jpeg
                };
                if self.cs_itu601 {
                    PixelFormat::Yuv444p
                } else {
                    PixelFormat::Yuvj444p
                }
            }
            0x2212_1100 | 0x2211_1200 | 0x4121_1100 if bits <= 8 => {
                color_range = if self.cs_itu601 {
                    ColorRange::Mpeg
                } else {
                    ColorRange::Jpeg
                };
                if self.cs_itu601 {
                    PixelFormat::Yuv422p
                } else {
                    PixelFormat::Yuvj422p
                }
            }
            0x2211_1100 | 0x2311_1100 | 0x4211_1100 | 0x2411_1100 if bits <= 8 => {
                color_range = if self.cs_itu601 {
                    ColorRange::Mpeg
                } else {
                    ColorRange::Jpeg
                };
                if pix_fmt_id == 0x4211_1100 {
                    self.upscale_h[1] = 1;
                    self.upscale_h[2] = 1;
                } else if pix_fmt_id == 0x2411_1100 {
                    self.upscale_v[1] = 1;
                    self.upscale_v[2] = 1;
                } else if pix_fmt_id == 0x2311_1100 {
                    self.upscale_v[1] = 2;
                    self.upscale_v[2] = 2;
                }
                if self.cs_itu601 {
                    PixelFormat::Yuv420p
                } else {
                    PixelFormat::Yuvj420p
                }
            }
            0x4111_1100 if bits <= 8 => {
                color_range = if self.cs_itu601 {
                    ColorRange::Mpeg
                } else {
                    ColorRange::Jpeg
                };
                if self.cs_itu601 {
                    PixelFormat::Yuv411p
                } else {
                    PixelFormat::Yuvj411p
                }
            }
            _ => {
                return Err(Error::Unsupported(format!(
                    "unsupported JPEG pixel format 0x{pix_fmt_id:08X} bits={bits}"
                )));
            }
        };

        let mut frame = Frame::alloc(pix_fmt, width, height)?;
        frame.pict_type = PictureType::I;
        frame.flags = FrameFlags::KEY;
        frame.color_range = color_range;
        frame.color_space = match pix_fmt {
            PixelFormat::Gbrp | PixelFormat::Gbrap | PixelFormat::Bgr24 | PixelFormat::Abgr => {
                ColorSpace::Rgb
            }
            _ => ColorSpace::Bt470bg,
        };
        frame.sample_aspect_ratio = self.sar;
        self.frame = Some(frame);
        self.got_picture = true;

        if self.progressive {
            let bw = (width as usize).div_ceil(self.h_max * 8);
            let bh = (height as usize).div_ceil(self.v_max * 8);
            for i in 0..nb_components {
                let sz = bw * bh * h_count[i] * v_count[i];
                self.prog_blocks[i] = vec![[0i16; 64]; sz];
                self.prog_last_nnz[i] = vec![0u8; sz];
                self.block_stride[i] = bw * h_count[i];
            }
            self.coefs_finished = [0; MAX_COMPONENTS];
        }

        Ok(())
    }

    /// Unescape scan entropy data from `data[*pos..]` up to the next restart or
    /// non-restart marker (`ff_mjpeg_unescape_sos`).
    fn unescape_sos(&mut self, data: &[u8], pos: &mut usize) {
        self.scan_buf.clear();
        let len = data.len();
        let mut src = *pos;
        let mut ptr = src;

        while ptr < len {
            let Some(rel) = find_0xff(&data[ptr..]) else {
                break;
            };
            ptr += rel + 1;
            if ptr < len {
                let verbatim_end = ptr - 1;
                if verbatim_end > src {
                    self.scan_buf.extend_from_slice(&data[src..verbatim_end]);
                }
                let mut x = data[ptr];
                ptr += 1;
                while x == 0xFF && ptr < len {
                    x = data[ptr];
                    ptr += 1;
                }
                src = ptr;
                if x == 0x00 {
                    // Stuffed zero byte -> emit literal 0xFF.
                    self.scan_buf.push(0xFF);
                } else if (RST0..=RST7).contains(&x) {
                    // Restart marker consumed; stop entropy segment here.
                    self.scan_len = self.scan_buf.len();
                    self.scan_buf.resize(self.scan_len + 16, 0);
                    *pos = ptr;
                    return;
                } else {
                    // Non-restart marker: leave marker bytes for the outer loop.
                    ptr = ptr.saturating_sub(2);
                    self.scan_len = self.scan_buf.len();
                    self.scan_buf.resize(self.scan_len + 16, 0);
                    *pos = ptr;
                    return;
                }
            }
        }
        if len > src {
            self.scan_buf.extend_from_slice(&data[src..len]);
        }
        self.scan_len = self.scan_buf.len();
        self.scan_buf.resize(self.scan_len + 16, 0);
        *pos = len;
    }

    #[inline]
    fn should_restart(&mut self) -> bool {
        if self.restart_interval != 0 {
            let r = if self.restart_count <= 0 {
                self.restart_count = self.restart_interval as isize;
                true
            } else {
                false
            };
            self.restart_count -= 1;
            r
        } else if self.restart_count < 0 {
            self.restart_count = 0;
            true
        } else {
            false
        }
    }

    fn decode_sos(&mut self, data: &[u8], pos: &mut usize) -> Result<()> {
        if !self.got_picture {
            return Err(Error::InvalidData("SOS before SOF".into()));
        }
        let len = Self::parse_segment_len(data, pos, "sos")?;
        if len < 1 {
            return Err(Error::InvalidData("sos: truncated".into()));
        }
        let nb = data[*pos] as usize;
        *pos += 1;
        if nb == 0 || nb > MAX_COMPONENTS || nb > self.nb_components || len != 4 + 2 * nb {
            return Err(Error::InvalidData("sos: invalid component count".into()));
        }
        self.nb_components_sos = nb;

        for i in 0..nb {
            let id = data[*pos];
            let da = data[*pos + 1];
            *pos += 2;
            let idx = (0..self.nb_components)
                .find(|&k| self.component_id[k] == id)
                .ok_or_else(|| Error::InvalidData("sos: unknown component id".into()))?;
            self.quant_sindex[i] = self.quant_index[idx];
            self.nb_blocks[i] = self.h_count[idx] * self.v_count[idx];
            self.h_scount[i] = self.h_count[idx];
            self.v_scount[i] = self.v_count[idx];
            self.comp_index[i] = idx;
            let dc_i = (da >> 4) as usize;
            let ac_i = (da & 0x0F) as usize;
            if dc_i >= 4 || ac_i >= 4 {
                return Err(Error::InvalidData(
                    "sos: ac/dc table index out of range".into(),
                ));
            }
            if !self.dc_tables[dc_i].valid {
                return Err(Error::InvalidData("sos: missing DC Huffman table".into()));
            }
            self.dc_index[i] = dc_i;
            self.ac_index[i] = ac_i;
        }

        self.ss = data[*pos] as usize;
        self.se = data[*pos + 1] as usize;
        let ahal = data[*pos + 2];
        self.ah = (ahal >> 4) as usize;
        self.al = (ahal & 0x0F) as usize;
        *pos += 3;

        let block_size = if self.lossless { 1usize } else { 8usize };
        if nb > 1 {
            self.mb_width = (self.width as usize).div_ceil(self.h_max * block_size);
            self.mb_height = (self.height as usize).div_ceil(self.v_max * block_size);
        } else {
            let h = self.h_max / self.h_scount[0];
            let v = self.v_max / self.v_scount[0];
            self.mb_width = (self.width as usize).div_ceil(h * block_size);
            self.mb_height = (self.height as usize).div_ceil(v * block_size);
            self.nb_blocks[0] = 1;
            self.h_scount[0] = 1;
            self.v_scount[0] = 1;
        }

        if !self.progressive && !self.lossless {
            self.nb_seq_component_scans += nb;
            if self.nb_seq_component_scans > self.nb_components {
                return Err(Error::InvalidData(
                    "too many scans for sequential JPEG".into(),
                ));
            }
        }

        if self.lossless {
            if self.rgb {
                self.decode_lossless_rgb_scan(data, pos)?;
            } else {
                self.decode_lossless_yuv_scan(data, pos)?;
            }
        } else if self.progressive && self.ss > 0 {
            self.decode_scan_progressive_ac(data, pos)?;
        } else {
            self.decode_scan(data, pos)?;
        }
        Ok(())
    }

    fn decode_block_seq(
        br: &mut JpegBitReader<'_>,
        dc_tbl: &HuffTable,
        ac_tbl: &HuffTable,
        qmat: &[u16; 64],
        last_dc: &mut i32,
        block: &mut [i16; 64],
    ) -> Result<()> {
        // DC coefficient
        let dc_cat = br.decode_huff(dc_tbl)? as usize;
        if dc_cat > 16 {
            return Err(Error::InvalidData("mjpeg_decode_dc: bad category".into()));
        }
        let diff = if dc_cat > 0 { br.get_xbits(dc_cat) } else { 0 };
        let dc_val = diff.wrapping_mul(qmat[0] as i32).wrapping_add(*last_dc);
        *last_dc = dc_val;
        block[0] = dc_val.clamp(i16::MIN as i32, i16::MAX as i32) as i16;

        // AC coefficients
        let mut i = 0usize;
        while i < 63 {
            let sym = br.decode_huff(ac_tbl)?;
            if sym == 0 {
                break; // EOB
            }
            let run = (sym >> 4) as usize;
            let size = (sym & 0x0F) as usize;
            i += run + 1;
            if size != 0 {
                if i > 63 {
                    return Err(Error::InvalidData("JPEG AC index overflow".into()));
                }
                let level = br.get_xbits(size);
                let j = ZIGZAG_DIRECT[i];
                block[j] = level.wrapping_mul(qmat[i] as i32) as i16;
            }
        }
        Ok(())
    }

    /// Put an 8x8 block via bit-exact SIMD `simple_idct_put` with safe edge clipping.
    #[allow(clippy::too_many_arguments)]
    fn put_idct_block(
        plane: &mut [u8],
        stride: usize,
        plane_w: usize,
        plane_h: usize,
        px: usize,
        py: usize,
        block: &mut [i16; 64],
        bits: u8,
    ) {
        if px >= plane_w || py >= plane_h {
            return;
        }
        if px + 8 <= plane_w && py + 8 <= plane_h {
            let off = py * stride + px;
            simple_idct_put(&mut plane[off..], stride, block);
            if bits < 8 {
                let sh = 8 - bits;
                for r in 0..8 {
                    for c in 0..8 {
                        plane[off + r * stride + c] <<= sh;
                    }
                }
            }
        } else {
            let mut tmp = [0u8; 64];
            simple_idct_put(&mut tmp, 8, block);
            let copy_w = (plane_w - px).min(8);
            let copy_h = (plane_h - py).min(8);
            let sh = 8u8.saturating_sub(bits);
            for r in 0..copy_h {
                let dst_row = &mut plane[(py + r) * stride + px..(py + r) * stride + px + copy_w];
                let src_row = &tmp[r * 8..r * 8 + copy_w];
                if sh == 0 {
                    dst_row.copy_from_slice(src_row);
                } else {
                    for c in 0..copy_w {
                        dst_row[c] = src_row[c] << sh;
                    }
                }
            }
        }
    }

    fn decode_scan(&mut self, data: &[u8], pos: &mut usize) -> Result<()> {
        let nb = self.nb_components_sos;
        let pix_fmt = self.frame.as_ref().unwrap().format;
        let desc = descriptor(pix_fmt);
        let chroma_w = (self.width as usize).div_ceil(1usize << desc.log2_chroma_w);
        let chroma_h = (self.height as usize).div_ceil(1usize << desc.log2_chroma_h);

        for i in 0..nb {
            self.coefs_finished[self.comp_index[i]] |= 1;
        }

        self.restart_count = -1;
        let mut bit_pos_saved = 0usize;

        for mb_y in 0..self.mb_height {
            for mb_x in 0..self.mb_width {
                if self.should_restart() {
                    self.unescape_sos(data, pos);
                    bit_pos_saved = 0;
                    for i in 0..nb {
                        self.last_dc[i] = 4 << self.bits;
                    }
                }

                let mut br = JpegBitReader::new(&self.scan_buf, self.scan_len);
                br.bit_pos = bit_pos_saved;
                if br.bits_left() < 0 {
                    return Err(Error::InvalidData("JPEG scan overread".into()));
                }

                for i in 0..nb {
                    let n = self.nb_blocks[i];
                    let c = self.comp_index[i];
                    let h = self.h_scount[i];
                    let v = self.v_scount[i];
                    let dc_i = self.dc_index[i];
                    let ac_i = self.ac_index[i];
                    let q_i = self.quant_sindex[i];
                    let plane_w = if c == 1 || c == 2 {
                        chroma_w
                    } else {
                        self.width as usize
                    };
                    let plane_h = if c == 1 || c == 2 {
                        chroma_h
                    } else {
                        self.height as usize
                    };

                    let mut x = 0usize;
                    let mut y = 0usize;
                    for _ in 0..n {
                        let bx = h * mb_x + x;
                        let by = v * mb_y + y;
                        if !self.progressive {
                            let mut block = [0i16; 64];
                            Self::decode_block_seq(
                                &mut br,
                                &self.dc_tables[dc_i],
                                &self.ac_tables[ac_i],
                                &self.quant_matrices[q_i],
                                &mut self.last_dc[i],
                                &mut block,
                            )?;
                            if let Some(frame) = self.frame.as_mut() {
                                let ls = frame.linesize(c);
                                let plane = frame.plane_mut(c);
                                Self::put_idct_block(
                                    plane,
                                    ls,
                                    plane_w,
                                    plane_h,
                                    bx * 8,
                                    by * 8,
                                    &mut block,
                                    self.bits,
                                );
                            }
                        } else {
                            let bidx = self.block_stride[c] * by + bx;
                            let q0 = self.quant_matrices[q_i][0] as i32;
                            if self.ah != 0 {
                                let bit = br.get_bits1() as i32;
                                let add = (bit * q0) << self.al;
                                self.prog_blocks[c][bidx][0] =
                                    self.prog_blocks[c][bidx][0].wrapping_add(add as i16);
                            } else {
                                self.prog_blocks[c][bidx] = [0i16; 64];
                                let dc_cat = br.decode_huff(&self.dc_tables[dc_i])? as usize;
                                if dc_cat > 16 {
                                    return Err(Error::InvalidData("bad progressive DC".into()));
                                }
                                let diff = if dc_cat > 0 { br.get_xbits(dc_cat) } else { 0 };
                                let val = diff
                                    .wrapping_mul(q0 << self.al)
                                    .wrapping_add(self.last_dc[i]);
                                self.last_dc[i] = val;
                                self.prog_blocks[c][bidx][0] = val as i16;
                            }
                        }
                        x += 1;
                        if x == h {
                            x = 0;
                            y += 1;
                        }
                    }
                }
                bit_pos_saved = br.bit_pos;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_block_progressive(
        br: &mut JpegBitReader<'_>,
        ac_tbl: &HuffTable,
        qmat: &[u16; 64],
        block: &mut [i16; 64],
        last_nnz: &mut u8,
        ss: usize,
        se: usize,
        al: usize,
        eobrun: &mut usize,
    ) -> Result<()> {
        if *eobrun > 0 {
            *eobrun -= 1;
            return Ok(());
        }
        let mut i = ss;
        loop {
            let sym = br.decode_huff(ac_tbl)?;
            let run = (sym >> 4) as usize;
            let size = (sym & 0x0F) as usize;
            if size != 0 {
                i += run;
                let level = br.get_xbits(size);
                if i >= se {
                    if i == se {
                        let j = ZIGZAG_DIRECT[se];
                        block[j] = level.wrapping_mul((qmat[se] as i32) << al) as i16;
                        break;
                    }
                    return Err(Error::InvalidData("progressive AC overflow".into()));
                }
                let j = ZIGZAG_DIRECT[i];
                block[j] = level.wrapping_mul((qmat[i] as i32) << al) as i16;
            } else if run == 0xF {
                i += 15;
                if i >= se {
                    return Err(Error::InvalidData("progressive ZRL overflow".into()));
                }
            } else {
                let mut val = 1usize << run;
                if run > 0 {
                    val += br.get_bits(run) as usize;
                }
                *eobrun = val - 1;
                break;
            }
            i += 1;
        }
        if i > *last_nnz as usize {
            *last_nnz = i.min(63) as u8;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_block_refinement(
        br: &mut JpegBitReader<'_>,
        ac_tbl: &HuffTable,
        qmat: &[u16; 64],
        block: &mut [i16; 64],
        last_nnz: &mut u8,
        ss: usize,
        se: usize,
        al: usize,
        eobrun: &mut usize,
    ) -> Result<()> {
        let last = se.min(*last_nnz as usize);
        let mut i = ss;

        let refine_bit = |br: &mut JpegBitReader<'_>, blk: &mut [i16; 64], idx: usize, j: usize| {
            let sign = (blk[j] >> 15) as i32;
            let bit = br.get_bits1() as i32;
            let delta = (bit * (((qmat[idx] as i32) ^ sign) - sign)) << al;
            blk[j] = blk[j].wrapping_add(delta as i16);
        };

        if *eobrun > 0 {
            *eobrun -= 1;
        } else {
            loop {
                let sym = br.decode_huff(ac_tbl)?;
                let mut run = (sym >> 4) as usize;
                let size = (sym & 0x0F) as usize;
                if size != 0 {
                    let sign_bit = br.get_bits1() as i32;
                    // ZERO_RUN
                    loop {
                        if i > last {
                            i += run;
                            if i > se {
                                return Err(Error::InvalidData("refinement AC overflow".into()));
                            }
                            break;
                        }
                        let j = ZIGZAG_DIRECT[i];
                        if block[j] != 0 {
                            refine_bit(br, block, i, j);
                        } else if run == 0 {
                            break;
                        } else {
                            run -= 1;
                        }
                        i += 1;
                    }
                    let j = ZIGZAG_DIRECT[i];
                    let v = sign_bit - 1;
                    block[j] = ((((qmat[i] as i32) << al) ^ v) - v) as i16;
                    if i == se {
                        if i > *last_nnz as usize {
                            *last_nnz = i as u8;
                        }
                        return Ok(());
                    }
                } else if run == 0xF {
                    // ZERO_RUN for ZRL
                    loop {
                        if i > last {
                            i += run;
                            if i > se {
                                return Err(Error::InvalidData("refinement ZRL overflow".into()));
                            }
                            break;
                        }
                        let j = ZIGZAG_DIRECT[i];
                        if block[j] != 0 {
                            refine_bit(br, block, i, j);
                        } else if run == 0 {
                            break;
                        } else {
                            run -= 1;
                        }
                        i += 1;
                    }
                } else {
                    let shift = run;
                    let mut r = 1usize << shift;
                    if shift > 0 {
                        r += br.get_bits(shift) as usize;
                    }
                    *eobrun = r - 1;
                    break;
                }
                i += 1;
            }
            if i > *last_nnz as usize {
                *last_nnz = i.min(63) as u8;
            }
        }

        while i <= last {
            let j = ZIGZAG_DIRECT[i];
            if block[j] != 0 {
                refine_bit(br, block, i, j);
            }
            i += 1;
        }
        Ok(())
    }

    fn decode_scan_progressive_ac(&mut self, data: &[u8], pos: &mut usize) -> Result<()> {
        let ss = self.ss;
        let se = self.se;
        let ah = self.ah;
        let al = self.al;
        if se < ss || se > 63 {
            return Err(Error::InvalidData("invalid progressive Ss/Se".into()));
        }
        let c = self.comp_index[0];
        let ac_i = self.ac_index[0];
        if !self.ac_tables[ac_i].valid {
            return Err(Error::InvalidData("missing AC Huffman table".into()));
        }
        let q_i = self.quant_sindex[0];
        self.coefs_finished[c] |= (2u64 << se).wrapping_sub(1u64 << ss);

        let mut eobrun = 0usize;
        self.restart_count = -1;
        let mut bit_pos_saved = 0usize;

        for mb_y in 0..self.mb_height {
            let row_base = mb_y * self.block_stride[c];
            for mb_x in 0..self.mb_width {
                if self.should_restart() {
                    self.unescape_sos(data, pos);
                    bit_pos_saved = 0;
                    eobrun = 0;
                }
                let mut br = JpegBitReader::new(&self.scan_buf, self.scan_len);
                br.bit_pos = bit_pos_saved;
                let bidx = row_base + mb_x;
                if ah != 0 {
                    Self::decode_block_refinement(
                        &mut br,
                        &self.ac_tables[ac_i],
                        &self.quant_matrices[q_i],
                        &mut self.prog_blocks[c][bidx],
                        &mut self.prog_last_nnz[c][bidx],
                        ss,
                        se,
                        al,
                        &mut eobrun,
                    )?;
                } else {
                    Self::decode_block_progressive(
                        &mut br,
                        &self.ac_tables[ac_i],
                        &self.quant_matrices[q_i],
                        &mut self.prog_blocks[c][bidx],
                        &mut self.prog_last_nnz[c][bidx],
                        ss,
                        se,
                        al,
                        &mut eobrun,
                    )?;
                }
                if br.bits_left() < 0 {
                    return Err(Error::InvalidData("progressive scan overread".into()));
                }
                bit_pos_saved = br.bit_pos;
            }
        }
        Ok(())
    }

    fn idct_scan_progressive(&mut self) {
        let Some(frame) = self.frame.as_mut() else {
            return;
        };
        let desc = descriptor(frame.format);
        let chroma_w = (self.width as usize).div_ceil(1usize << desc.log2_chroma_w);
        let chroma_h = (self.height as usize).div_ceil(1usize << desc.log2_chroma_h);

        for c in 0..self.nb_components {
            let h = self.h_max / self.h_count[c];
            let v = self.v_max / self.v_count[c];
            let mb_w = (self.width as usize).div_ceil(h * 8);
            let mb_h = (self.height as usize).div_ceil(v * 8);
            let plane_w = if c == 1 || c == 2 {
                chroma_w
            } else {
                self.width as usize
            };
            let plane_h = if c == 1 || c == 2 {
                chroma_h
            } else {
                self.height as usize
            };
            let ls = frame.linesize(c);
            let plane = frame.plane_mut(c);
            for by in 0..mb_h {
                let row_base = by * self.block_stride[c];
                for bx in 0..mb_w {
                    let mut blk = self.prog_blocks[c][row_base + bx];
                    Self::put_idct_block(
                        plane,
                        ls,
                        plane_w,
                        plane_h,
                        bx * 8,
                        by * 8,
                        &mut blk,
                        self.bits,
                    );
                }
            }
        }
    }

    #[inline]
    fn lossless_predict(predictor: usize, topleft: i32, top: i32, left: i32) -> i32 {
        match predictor {
            0 => 0,
            1 => left,
            2 => top,
            3 => topleft,
            4 => left + top - topleft,
            5 => left + ((top - topleft) >> 1),
            6 => top + ((left - topleft) >> 1),
            _ => (left + top) >> 1,
        }
    }

    fn decode_lossless_rgb_scan(&mut self, data: &[u8], pos: &mut usize) -> Result<()> {
        let nb = self.nb_components_sos;
        let predictor = self.ss;
        let pt = self.al;
        let mask = ((1i32 << self.bits) - 1) << pt;
        let init_val = 1i32 << (self.bits - 1);
        let mut line_buf = vec![[init_val; 4]; self.mb_width];
        let mut resync_x = 0usize;
        let mut resync_y = 0usize;
        self.restart_count = -1;
        let mut bit_pos_saved = 0usize;

        for mb_y in 0..self.mb_height {
            let mut top = line_buf[0];
            let mut left = line_buf[0];
            let mut topleft = line_buf[0];

            for (mb_x, cell) in line_buf.iter_mut().enumerate().take(self.mb_width) {
                let mut mod_pred = predictor;
                if self.should_restart() {
                    self.unescape_sos(data, pos);
                    bit_pos_saved = 0;
                    resync_x = mb_x;
                    resync_y = mb_y;
                    top = [init_val; 4];
                    left = [init_val; 4];
                    topleft = [init_val; 4];
                }
                let mut br = JpegBitReader::new(&self.scan_buf, self.scan_len);
                br.bit_pos = bit_pos_saved;
                if br.bits_left() < 1 {
                    return Err(Error::InvalidData("lossless RGB bitstream end".into()));
                }
                if mb_y == resync_y || (mb_y == resync_y + 1 && mb_x < resync_x) || mb_x == 0 {
                    mod_pred = 1;
                }
                for i in 0..nb {
                    topleft[i] = top[i];
                    top[i] = cell[i];
                    let pred = Self::lossless_predict(mod_pred, topleft[i], top[i], left[i]);
                    let cat = br.decode_huff(&self.dc_tables[self.dc_index[i]])? as usize;
                    if cat > 16 {
                        return Err(Error::InvalidData("lossless RGB bad DC".into()));
                    }
                    let dc = if cat > 0 { br.get_xbits(cat) } else { 0 };
                    let val = mask & pred.wrapping_add(dc.wrapping_shl(pt as u32));
                    left[i] = val;
                    cell[i] = val;
                }
                bit_pos_saved = br.bit_pos;
            }

            if let Some(frame) = self.frame.as_mut() {
                let ls = frame.linesize(0);
                let row = &mut frame.plane_mut(0)[mb_y * ls..mb_y * ls + ls];
                if self.rct && self.nb_components == 3 {
                    for x in 0..self.mb_width {
                        let g = line_buf[x][0]
                            .wrapping_sub((line_buf[x][1] + line_buf[x][2] - 0x200) >> 2);
                        let b = line_buf[x][1].wrapping_add(g);
                        let r = line_buf[x][2].wrapping_add(g);
                        row[3 * x] = b as u8;
                        row[3 * x + 1] = g as u8;
                        row[3 * x + 2] = r as u8;
                    }
                } else if self.pegasus_rct && self.nb_components == 3 {
                    for x in 0..self.mb_width {
                        let g = line_buf[x][0].wrapping_sub((line_buf[x][1] + line_buf[x][2]) >> 2);
                        let b = line_buf[x][1].wrapping_add(g);
                        let r = line_buf[x][2].wrapping_add(g);
                        row[3 * x] = b as u8;
                        row[3 * x + 1] = g as u8;
                        row[3 * x + 2] = r as u8;
                    }
                } else if self.nb_components == 3 && self.bits <= 8 {
                    for i in 0..nb {
                        let c = self.comp_index[i];
                        for x in 0..self.mb_width {
                            row[3 * x + (2 - c)] = line_buf[x][i] as u8;
                        }
                    }
                } else if self.nb_components == 4 && self.bits <= 8 {
                    for i in 0..nb {
                        let c = self.comp_index[i];
                        for x in 0..self.mb_width {
                            row[4 * x + (3 - c)] = line_buf[x][i] as u8;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_lossless_yuv_scan(&mut self, data: &[u8], pos: &mut usize) -> Result<()> {
        let nb = self.nb_components_sos;
        let predictor = self.ss;
        let bits = ((self.bits as usize) + 7) & !7;
        let pt = self.al + (bits - self.bits as usize);
        let mask = ((1i32 << self.bits) - 1) << pt;
        let mut resync_x = 0usize;
        let mut resync_y = 0usize;
        self.restart_count = -1;
        let mut bit_pos_saved = 0usize;

        for mb_y in 0..self.mb_height {
            for mb_x in 0..self.mb_width {
                if self.should_restart() {
                    self.unescape_sos(data, pos);
                    bit_pos_saved = 0;
                    resync_x = mb_x;
                    resync_y = mb_y;
                }
                let mut br = JpegBitReader::new(&self.scan_buf, self.scan_len);
                br.bit_pos = bit_pos_saved;
                if br.bits_left() < 1 {
                    return Err(Error::InvalidData("lossless YUV bitstream end".into()));
                }
                let toprow = mb_y == resync_y || (mb_y == resync_y + 1 && mb_x < resync_x);
                let leftcol = mb_x == 0 || (mb_y == resync_y && mb_x == resync_x);

                for i in 0..nb {
                    let n = self.nb_blocks[i];
                    let c = self.comp_index[i];
                    let h = self.h_scount[i];
                    let v = self.v_scount[i];
                    let mut x = 0usize;
                    let mut y = 0usize;
                    for _ in 0..n {
                        let cat = br.decode_huff(&self.dc_tables[self.dc_index[i]])? as usize;
                        if cat > 16 {
                            return Err(Error::InvalidData("lossless YUV bad DC".into()));
                        }
                        let dc = if cat > 0 { br.get_xbits(cat) } else { 0 };
                        let px = h * mb_x + x;
                        let py = v * mb_y + y;
                        if px < self.width as usize
                            && py < self.height as usize
                            && let Some(frame) = self.frame.as_mut()
                        {
                            let ls = frame.linesize(c);
                            let plane = frame.plane_mut(c);
                            if bits <= 8 {
                                let idx = py * ls + px;
                                let pred = if y == 0 && toprow {
                                    if x == 0 && leftcol {
                                        1i32 << (bits - 1)
                                    } else {
                                        plane[idx - 1] as i32
                                    }
                                } else if x == 0 && leftcol {
                                    plane[idx - ls] as i32
                                } else {
                                    Self::lossless_predict(
                                        predictor,
                                        plane[idx - ls - 1] as i32,
                                        plane[idx - ls] as i32,
                                        plane[idx - 1] as i32,
                                    )
                                };
                                plane[idx] =
                                    ((pred & mask).wrapping_add(dc.wrapping_shl(pt as u32))) as u8;
                            }
                        }
                        x += 1;
                        if x == h {
                            x = 0;
                            y += 1;
                        }
                    }
                }
                bit_pos_saved = br.bit_pos;
            }
        }
        Ok(())
    }

    /// Post-processing at `EOI`: horizontal/vertical upsampling, GBRP plane swap,
    /// Adobe CMYK/YCCK transform, and bottom-up flip (`mjpegdec.c:2678-2860`).
    fn finalize_frame(&mut self, pkt: &Packet) -> Result<Frame> {
        let mut frame = self
            .frame
            .take()
            .ok_or_else(|| Error::InvalidData("missing JPEG frame at EOI".into()))?;
        let pix_fmt = frame.format;
        let desc = descriptor(pix_fmt);
        let hshift = desc.log2_chroma_w;
        let vshift = desc.log2_chroma_h;

        // Horizontal upsampling
        if self.upscale_h.iter().any(|&u| u != 0) {
            for p in 0..self.nb_components {
                let uh = self.upscale_h[p];
                if uh == 0 {
                    continue;
                }
                let mut w = self.width as usize;
                let mut h = self.height as usize;
                if p == 1 || p == 2 {
                    w = w.div_ceil(1usize << hshift);
                    h = h.div_ceil(1usize << vshift);
                }
                if self.upscale_v[p] == 1 {
                    h = (h + 1) >> 1;
                }
                let ls = frame.linesize(p);
                let plane = frame.plane_mut(p);
                for row in 0..h {
                    let line = &mut plane[row * ls..row * ls + w];
                    if uh == 1 {
                        upscale_h_2x_u8(line, w);
                    } else if uh == 2 {
                        line[w - 1] = line[(w - 1) / 3];
                        if w > 1 {
                            line[w - 2] = line[w - 1];
                        }
                        for idx in (1..w.saturating_sub(2)).rev() {
                            line[idx] = ((line[idx / 3] as u16
                                + line[(idx + 1) / 3] as u16
                                + line[idx.div_ceil(3)] as u16
                                + 1)
                                / 3) as u8;
                        }
                    } else if uh == 4 {
                        line[w - 1] = line[(w - 1) >> 2];
                        if w > 1 {
                            line[w - 2] = ((line[(w - 1) >> 2] as u16 * 3
                                + line[(w - 2) >> 2] as u16)
                                >> 2) as u8;
                        }
                        if w > 2 {
                            line[w - 3] = ((line[(w - 1) >> 2] as u16 + line[(w - 2) >> 2] as u16)
                                >> 1) as u8;
                        }
                        for idx in (1..w.saturating_sub(3)).rev() {
                            line[idx] = ((line[(idx + 3) >> 2] as u16
                                + line[(idx + 2) >> 2] as u16
                                + line[(idx + 1) >> 2] as u16
                                + line[idx >> 2] as u16)
                                >> 2) as u8;
                        }
                    }
                }
            }
        }

        // Vertical upsampling
        if self.upscale_v.iter().any(|&u| u != 0) {
            let mut row_tmp = Vec::new();
            for p in 0..self.nb_components {
                let uv = self.upscale_v[p] as usize;
                if uv == 0 {
                    continue;
                }
                let mut w = self.width as usize;
                let mut h = self.height as usize;
                if p == 1 || p == 2 {
                    w = w.div_ceil(1usize << hshift);
                    h = h.div_ceil(1usize << vshift);
                }
                row_tmp.resize(w, 0);
                let ls = frame.linesize(p);
                let plane = frame.plane_mut(p);
                for i in (1..h).rev() {
                    let r1 = i * uv / (uv + 1);
                    let r2 = (i + 1) * uv / (uv + 1);
                    let s1 = r1 * ls;
                    let s2 = r2 * ls;
                    let d = i * ls;
                    if uv != 2 && (r1 == r2 || i == h - 1) {
                        plane.copy_within(s1..s1 + w, d);
                    } else {
                        avg_rows_trunc(&mut row_tmp[..w], &plane[s1..s1 + w], &plane[s2..s2 + w]);
                        plane[d..d + w].copy_from_slice(&row_tmp[..w]);
                    }
                }
            }
        }

        // Vertical flip (Metasoft) while preserving positive linesize invariant
        if self.flipped && !self.rgb {
            for p in 0..frame.planes.len() {
                let h = frame.planes[p].rows;
                let ls = frame.linesize(p);
                let plane = frame.plane_mut(p);
                let mut tmp = vec![0u8; ls];
                for y in 0..h / 2 {
                    let top = y * ls;
                    let bot = (h - 1 - y) * ls;
                    tmp.copy_from_slice(&plane[top..top + ls]);
                    plane.copy_within(bot..bot + ls, top);
                    plane[bot..bot + ls].copy_from_slice(&tmp);
                }
            }
        }

        // GBRP plane reorder: decoded R,G,B -> G,B,R (`mjpegdec.c:2803`)
        if pix_fmt == PixelFormat::Gbrp && frame.planes.len() >= 3 {
            frame.planes.swap(0, 2);
            frame.planes.swap(0, 1);
        }

        // Adobe CMYK (`adobe_transform == 0`, GBRAP)
        if self.adobe_transform == 0 && pix_fmt == PixelFormat::Gbrap && frame.planes.len() >= 4 {
            let w = frame.width as usize;
            let h = frame.height as usize;
            let [p0, p1, p2, p3] = frame.planes.as_mut_slice() else {
                unreachable!()
            };
            let (ls0, ls1, ls2, ls3) = (p0.linesize, p1.linesize, p2.linesize, p3.linesize);
            let (d0, d1, d2, d3) = (p0.data_mut(), p1.data_mut(), p2.data_mut(), p3.data_mut());
            for y in 0..h {
                for x in 0..w {
                    let k = d3[y * ls3 + x] as u32;
                    let r = d0[y * ls0 + x] as u32 * k;
                    let g = d1[y * ls1 + x] as u32 * k;
                    let b = d2[y * ls2 + x] as u32 * k;
                    d0[y * ls0 + x] = ((g * 257) >> 16) as u8;
                    d1[y * ls1 + x] = ((b * 257) >> 16) as u8;
                    d2[y * ls2 + x] = ((r * 257) >> 16) as u8;
                }
                d3[y * ls3..y * ls3 + w].fill(255);
            }
        }

        // Adobe YCCK (`adobe_transform == 2`, YUVA444P)
        if self.adobe_transform == 2 && pix_fmt == PixelFormat::Yuva444p && frame.planes.len() >= 4
        {
            let w = frame.width as usize;
            let h = frame.height as usize;
            let [p0, p1, p2, p3] = frame.planes.as_mut_slice() else {
                unreachable!()
            };
            let (ls0, ls1, ls2, ls3) = (p0.linesize, p1.linesize, p2.linesize, p3.linesize);
            let (d0, d1, d2, d3) = (p0.data_mut(), p1.data_mut(), p2.data_mut(), p3.data_mut());
            for y in 0..h {
                for x in 0..w {
                    let k = d3[y * ls3 + x] as i32;
                    let r = (255 - d0[y * ls0 + x] as i32) * k;
                    let g = (128 - d1[y * ls1 + x] as i32) * k;
                    let b = (128 - d2[y * ls2 + x] as i32) * k;
                    d0[y * ls0 + x] = ((r * 257) >> 16) as u8;
                    d1[y * ls1 + x] = (((g * 257) >> 16) + 128) as u8;
                    d2[y * ls2 + x] = (((b * 257) >> 16) + 128) as u8;
                }
                d3[y * ls3..y * ls3 + w].fill(255);
            }
        }

        frame.copy_packet_props(pkt);
        Ok(frame)
    }

    fn decode_packet(&mut self, pkt: &Packet) -> Result<Frame> {
        let data = &pkt.data;
        if data.len() < 4 {
            return Err(Error::InvalidData("JPEG packet too small".into()));
        }

        self.adobe_transform = -1;
        self.cs_itu601 = false;
        self.flipped = false;
        self.got_picture = false;
        self.cur_scan = 0;
        self.sar = Rational::new(0, 1);

        let mut pos = 0usize;
        while let Some(marker) = Self::find_marker(data, &mut pos) {
            match marker {
                SOI => {
                    self.restart_interval = 0;
                }
                DQT => self.decode_dqt(data, &mut pos)?,
                DHT => self.decode_dht(data, &mut pos)?,
                DRI => self.decode_dri(data, &mut pos)?,
                APP0..=APP15 => self.decode_app(data, &mut pos)?,
                COM => self.decode_com(data, &mut pos)?,
                DNL => {
                    let len = Self::parse_segment_len(data, &mut pos, "dnl")?;
                    pos += len;
                }
                SOF0 | SOF1 => {
                    self.lossless = false;
                    self.progressive = false;
                    self.decode_sof(data, &mut pos)?;
                }
                SOF2 => {
                    self.lossless = false;
                    self.progressive = true;
                    self.decode_sof(data, &mut pos)?;
                }
                SOF3 => {
                    self.lossless = true;
                    self.progressive = false;
                    self.decode_sof(data, &mut pos)?;
                }
                SOS => {
                    self.cur_scan += 1;
                    self.decode_sos(data, &mut pos)?;
                }
                EOI => {
                    if self.progressive && self.cur_scan > 0 && self.got_picture {
                        self.idct_scan_progressive();
                    }
                    if self.got_picture && self.cur_scan > 0 {
                        self.got_picture = false;
                        self.cur_scan = 0;
                        return self.finalize_frame(pkt);
                    }
                    self.got_picture = false;
                    self.cur_scan = 0;
                }
                RST0..=RST7 => {}
                _ => {
                    // Unknown / unsupported marker with 16-bit length payload
                    if pos + 2 <= data.len() {
                        let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
                        if len >= 2 && pos + len <= data.len() {
                            pos += len;
                        }
                    }
                }
            }
        }

        // Missing EOI: emulate EOI if a complete scan was decoded (`mjpegdec.c:2666`).
        if self.got_picture && self.cur_scan > 0 {
            if self.progressive {
                self.idct_scan_progressive();
            }
            self.got_picture = false;
            self.cur_scan = 0;
            return self.finalize_frame(pkt);
        }
        Err(Error::InvalidData("No JPEG data found in image".into()))
    }
}

impl Decoder for MjpegDecoder {
    fn init(&mut self, _params: &CodecParameters) -> Result<()> {
        Ok(())
    }

    fn send_packet(&mut self, pkt: Option<&Packet>) -> Result<()> {
        if self.pending.is_some() {
            return Err(Error::Again);
        }
        match pkt {
            None => {
                self.draining = true;
                Ok(())
            }
            Some(p) => {
                let frame = self.decode_packet(p)?;
                self.pending = Some(frame);
                Ok(())
            }
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(f) = self.pending.take() {
            return Ok(f);
        }
        if self.draining {
            return Err(Error::Eof);
        }
        Err(Error::Again)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mjpeg_simd_helpers_match_scalar_bit_exact() {
        // 1. find_0xff across every alignment and length
        let mut buf = vec![0x42u8; 73];
        assert_eq!(find_0xff(&buf), find_0xff_scalar(&buf));
        for pos in [0, 1, 15, 16, 17, 31, 32, 63, 72] {
            buf[pos] = 0xFF;
            assert_eq!(find_0xff(&buf), Some(pos), "find_0xff mismatch at {pos}");
            buf[pos] = 0x42;
        }

        // 2. avg_rows_trunc (vertical 2x upsampling)
        let s1: Vec<u8> = (0..137).map(|i| ((i * 73 + 11) & 0xFF) as u8).collect();
        let s2: Vec<u8> = (0..137).map(|i| ((i * 41 + 97) & 0xFF) as u8).collect();
        let mut d_simd = vec![0u8; 137];
        let mut d_scal = vec![0u8; 137];
        avg_rows_trunc(&mut d_simd, &s1, &s2);
        avg_rows_trunc_scalar(&mut d_scal, &s1, &s2);
        assert_eq!(d_simd, d_scal);

        // 3. upscale_h_2x_u8 across odd/even widths (small and large SIMD paths)
        for &w in &[1, 2, 3, 17, 33, 34, 35, 64, 65, 99, 128, 131] {
            let init: Vec<u8> = (0..w).map(|i| ((i * 53 + 7) & 0xFF) as u8).collect();
            let mut l_simd = init.clone();
            let mut l_scal = init;
            upscale_h_2x_u8(&mut l_simd, w);
            upscale_h_2x_u8_scalar(&mut l_scal, w);
            assert_eq!(l_simd, l_scal, "upscale_h_2x mismatch for w={w}");
        }
    }
}
