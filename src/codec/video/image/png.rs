//! PNG (Portable Network Graphics) decoder, encoder, parser, and dual-arch
//! NEON / SSE2 prediction DSP — port of `FFmpeg/libavcodec/png.c`, `pngdsp.c`,
//! `aarch64/pngdsp_neon.S`, `pngdec.c`, `pngenc.c`, and `png_parser.c`.

use crate::{
    NOPTS,
    codec::{
        packet::{Packet, PacketFlags},
        params::CodecParameters,
        traits::{Decoder, Encoder},
    },
    fferror::{Error, Result},
    util::{
        color::{ColorPrimaries, ColorRange, ColorSpace, ColorTrc},
        cpu::av_get_cpu_flags,
        frame::{Frame, FrameFlags, PictureType},
        imgutils,
        pixfmt::PixelFormat,
        rational::Rational,
    },
};

use super::zlib_ffi::{
    Z_DEFAULT_COMPRESSION, Z_FINISH, Z_NO_FLUSH, ZlibDeflater, ZlibInflater, zlib_crc32,
};

pub const PNGSIG: u64 = 0x8950_4E47_0D0A_1A0A;
pub const MNGSIG: u64 = 0x8A4D_4E47_0D0A_1A0A;

const PNG_COLOR_MASK_PALETTE: u8 = 1;
const PNG_COLOR_MASK_COLOR: u8 = 2;
const PNG_COLOR_MASK_ALPHA: u8 = 4;

const PNG_COLOR_TYPE_GRAY: u8 = 0;
const PNG_COLOR_TYPE_PALETTE: u8 = PNG_COLOR_MASK_COLOR | PNG_COLOR_MASK_PALETTE;
const PNG_COLOR_TYPE_RGB: u8 = PNG_COLOR_MASK_COLOR;
const PNG_COLOR_TYPE_RGB_ALPHA: u8 = PNG_COLOR_MASK_COLOR | PNG_COLOR_MASK_ALPHA;
const PNG_COLOR_TYPE_GRAY_ALPHA: u8 = PNG_COLOR_MASK_ALPHA;

const PNG_FILTER_TYPE_LOCO: u8 = 64;
pub const PNG_FILTER_VALUE_NONE: u8 = 0;
pub const PNG_FILTER_VALUE_SUB: u8 = 1;
pub const PNG_FILTER_VALUE_UP: u8 = 2;
pub const PNG_FILTER_VALUE_AVG: u8 = 3;
pub const PNG_FILTER_VALUE_PAETH: u8 = 4;
pub const PNG_FILTER_VALUE_MIXED: u8 = 5;

const NB_PASSES: usize = 7;
const IOBUF_SIZE: usize = 4096;

const PNG_PASS_YMASK: [u8; NB_PASSES] = [0x80, 0x80, 0x08, 0x88, 0x22, 0xAA, 0x55];
const PNG_PASS_XMIN: [usize; NB_PASSES] = [0, 4, 0, 2, 0, 1, 0];
const PNG_PASS_XSHIFT: [usize; NB_PASSES] = [3, 3, 2, 2, 1, 1, 0];
const PNG_PASS_MASK: [u8; NB_PASSES] = [0x01, 0x01, 0x11, 0x11, 0x55, 0x55, 0xFF];
const PNG_PASS_DSP_YMASK: [u8; NB_PASSES] = [0xFF, 0xFF, 0x0F, 0xFF, 0x33, 0xFF, 0x55];
const PNG_PASS_DSP_MASK: [u8; NB_PASSES] = [0xFF, 0x0F, 0xFF, 0x33, 0xFF, 0x55, 0xFF];

fn png_nb_channels(color_type: u8) -> usize {
    let mut ch = 1usize;
    if (color_type & (PNG_COLOR_MASK_COLOR | PNG_COLOR_MASK_PALETTE)) == PNG_COLOR_MASK_COLOR {
        ch = 3;
    }
    if (color_type & PNG_COLOR_MASK_ALPHA) != 0 {
        ch += 1;
    }
    ch
}

fn png_pass_row_size(pass: usize, bits_per_pixel: usize, width: usize) -> usize {
    let xmin = PNG_PASS_XMIN[pass];
    if width <= xmin {
        return 0;
    }
    let shift = PNG_PASS_XSHIFT[pass];
    let pass_w = (width - xmin + (1 << shift) - 1) >> shift;
    (pass_w * bits_per_pixel + 7) >> 3
}

// ===========================================================================
// PNG Parser (`libavcodec/png_parser.c`)
// ===========================================================================

/// `ff_png_parser` — split a concatenated byte stream of PNG images (`png_pipe`)
/// into individual PNG frames bounded by `PNGSIG`/`MNGSIG` .. `IEND` + CRC.
pub fn split_png_frames(buf: &[u8]) -> Vec<Vec<u8>> {
    let mut frames = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= buf.len() {
        let mut sig_start = None;
        for i in pos..=buf.len() - 8 {
            let s = u64::from_be_bytes([
                buf[i],
                buf[i + 1],
                buf[i + 2],
                buf[i + 3],
                buf[i + 4],
                buf[i + 5],
                buf[i + 6],
                buf[i + 7],
            ]);
            if s == PNGSIG || s == MNGSIG {
                sig_start = Some(i);
                break;
            }
        }
        let Some(start) = sig_start else {
            break;
        };
        let mut p = start + 8;
        let mut end = None;
        while p + 12 <= buf.len() {
            let clen = u32::from_be_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]) as usize;
            let tag = &buf[p + 4..p + 8];
            if clen > 0x7FFF_FFFF || p + 12 + clen > buf.len() {
                break;
            }
            p += 12 + clen;
            if tag == b"IEND" {
                end = Some(p);
                break;
            }
        }
        match end {
            Some(e) => {
                frames.push(buf[start..e].to_vec());
                pos = e;
            }
            None => {
                frames.push(buf[start..].to_vec());
                break;
            }
        }
    }
    frames
}

// ===========================================================================
// PNG SIMD DSP (`pngdsp.c`, `aarch64/pngdsp_neon.S`, SSE2)
// ===========================================================================

/// Scalar `add_bytes_l2_c` (`pngdsp.c:41`) — byte-wise wrapping add using
/// 64-bit SWAR (`dst[i] = src1[i].wrapping_add(src2[i])`).
pub fn add_bytes_l2_scalar(dst: &mut [u8], src1: &[u8], src2: &[u8]) {
    let w = dst.len().min(src1.len()).min(src2.len());
    const PB_7F: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const PB_80: u64 = 0x8080_8080_8080_8080;
    let mut i = 0usize;
    while i + 8 <= w {
        let a = u64::from_ne_bytes(src1[i..i + 8].try_into().unwrap());
        let b = u64::from_ne_bytes(src2[i..i + 8].try_into().unwrap());
        let sum = ((a & PB_7F) + (b & PB_7F)) ^ ((a ^ b) & PB_80);
        dst[i..i + 8].copy_from_slice(&sum.to_ne_bytes());
        i += 8;
    }
    while i < w {
        dst[i] = src1[i].wrapping_add(src2[i]);
        i += 1;
    }
}

/// Scalar `ff_png_add_paeth_prediction` (`pngdsp.c:54`).
/// `dst` holds the full output row (first `bpp` bytes already decoded); `src`
/// and `top` are the full row slices of the same length.
pub fn add_paeth_prediction_scalar(dst: &mut [u8], src: &[u8], top: &[u8], bpp: usize) {
    let size = dst.len().min(src.len()).min(top.len());
    for i in bpp..size {
        let a = dst[i - bpp] as i32;
        let b = top[i] as i32;
        let c = top[i - bpp] as i32;
        let p = b - c;
        let pc_tmp = a - c;
        let pa = p.abs();
        let pb = pc_tmp.abs();
        let pc = (p + pc_tmp).abs();
        let pred = if pa <= pb && pa <= pc {
            a
        } else if pb <= pc {
            b
        } else {
            c
        };
        dst[i] = (pred as u8).wrapping_add(src[i]);
    }
}

/// Scalar `diff_bytes` (`dst[i] = src1[i].wrapping_sub(src2[i])`).
pub fn diff_bytes_scalar(dst: &mut [u8], src1: &[u8], src2: &[u8]) {
    let w = dst.len().min(src1.len()).min(src2.len());
    for i in 0..w {
        dst[i] = src1[i].wrapping_sub(src2[i]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn add_bytes_l2_neon(dst: &mut [u8], src1: &[u8], src2: &[u8]) {
    use std::arch::aarch64::*;
    let w = dst.len().min(src1.len()).min(src2.len());
    let mut i = 0usize;
    unsafe {
        while i + 64 <= w {
            let a0 = vld1q_u8(src1.as_ptr().add(i));
            let a1 = vld1q_u8(src1.as_ptr().add(i + 16));
            let a2 = vld1q_u8(src1.as_ptr().add(i + 32));
            let a3 = vld1q_u8(src1.as_ptr().add(i + 48));
            let b0 = vld1q_u8(src2.as_ptr().add(i));
            let b1 = vld1q_u8(src2.as_ptr().add(i + 16));
            let b2 = vld1q_u8(src2.as_ptr().add(i + 32));
            let b3 = vld1q_u8(src2.as_ptr().add(i + 48));
            vst1q_u8(dst.as_mut_ptr().add(i), vaddq_u8(a0, b0));
            vst1q_u8(dst.as_mut_ptr().add(i + 16), vaddq_u8(a1, b1));
            vst1q_u8(dst.as_mut_ptr().add(i + 32), vaddq_u8(a2, b2));
            vst1q_u8(dst.as_mut_ptr().add(i + 48), vaddq_u8(a3, b3));
            i += 64;
        }
        while i + 16 <= w {
            let a = vld1q_u8(src1.as_ptr().add(i));
            let b = vld1q_u8(src2.as_ptr().add(i));
            vst1q_u8(dst.as_mut_ptr().add(i), vaddq_u8(a, b));
            i += 16;
        }
    }
    while i < w {
        dst[i] = src1[i].wrapping_add(src2[i]);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn diff_bytes_neon(dst: &mut [u8], src1: &[u8], src2: &[u8]) {
    use std::arch::aarch64::*;
    let w = dst.len().min(src1.len()).min(src2.len());
    let mut i = 0usize;
    unsafe {
        while i + 16 <= w {
            let a = vld1q_u8(src1.as_ptr().add(i));
            let b = vld1q_u8(src2.as_ptr().add(i));
            vst1q_u8(dst.as_mut_ptr().add(i), vsubq_u8(a, b));
            i += 16;
        }
    }
    while i < w {
        dst[i] = src1[i].wrapping_sub(src2[i]);
        i += 1;
    }
}

/// AArch64 NEON Paeth predictor (`ff_png_add_paeth_prediction_neon` algorithm
/// from `aarch64/pngdsp_neon.S`): evaluates all channels of a pixel (bpp = 3, 4,
/// 6, or 8) in parallel using `vabd_u8`, `vaddl_u8`, `vabdq_u16`, `vqmovn_u16`,
/// `vcge_u8`, `vbsl_u8`, `vadd_u8`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn add_paeth_prediction_neon(dst: &mut [u8], src: &[u8], top: &[u8], bpp: usize) {
    use std::arch::aarch64::*;
    let size = dst.len().min(src.len()).min(top.len());
    if !(3..=8).contains(&bpp) || size < bpp + 8 {
        add_paeth_prediction_scalar(dst, src, top, bpp);
        return;
    }
    let mut i = bpp;
    unsafe {
        // Keep `v0` holding the last decoded pixel (`a = dst[i - bpp ..]`).
        let mut a_buf = [0u8; 8];
        a_buf[..bpp].copy_from_slice(&dst[..bpp]);
        let mut va = vld1_u8(a_buf.as_ptr());

        // Safe bound so 8-byte unaligned loads from `top[i..i+8]` & `src[i..i+8]`
        // and 8-byte stores (or 4-byte stores for bpp<=4) never exceed `size`.
        let simd_limit = size.saturating_sub(8);
        while i <= simd_limit {
            let vc = vld1_u8(top.as_ptr().add(i - bpp));
            let vb = vld1_u8(top.as_ptr().add(i));
            let vs = vld1_u8(src.as_ptr().add(i));

            let pa = vabd_u8(vb, vc); // |b - c|
            let pb = vabd_u8(va, vc); // |a - c|
            let c2 = vaddl_u8(vc, vc); // 2 * c (u16x8)
            let ab = vaddl_u8(va, vb); // a + b (u16x8)
            let pc = vqmovn_u16(vabdq_u16(ab, c2)); // sat_u8(|a + b - 2c|)

            let pb_ge_pa = vcge_u8(pb, pa); // pb >= pa
            let min_ab = vmin_u8(pa, pb);
            let sel_ab = vbsl_u8(pb_ge_pa, va, vb);
            let pc_ge_min = vcge_u8(pc, min_ab);
            let pred = vbsl_u8(pc_ge_min, sel_ab, vc);
            va = vadd_u8(pred, vs);

            let mut tmp = [0u8; 8];
            vst1_u8(tmp.as_mut_ptr(), va);
            dst[i..i + bpp].copy_from_slice(&tmp[..bpp]);
            i += bpp;
        }
    }
    // Scalar tail for the final pixel(s).
    for j in i..size {
        let a = dst[j - bpp] as i32;
        let b = top[j] as i32;
        let c = top[j - bpp] as i32;
        let p = b - c;
        let pc_tmp = a - c;
        let pa = p.abs();
        let pb = pc_tmp.abs();
        let pc = (p + pc_tmp).abs();
        let pred = if pa <= pb && pa <= pc {
            a
        } else if pb <= pc {
            b
        } else {
            c
        };
        dst[j] = (pred as u8).wrapping_add(src[j]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn add_bytes_l2_sse2(dst: &mut [u8], src1: &[u8], src2: &[u8]) {
    use std::arch::x86_64::*;
    let w = dst.len().min(src1.len()).min(src2.len());
    let mut i = 0usize;
    unsafe {
        while i + 16 <= w {
            let a = _mm_loadu_si128(src1.as_ptr().add(i).cast());
            let b = _mm_loadu_si128(src2.as_ptr().add(i).cast());
            _mm_storeu_si128(dst.as_mut_ptr().add(i).cast(), _mm_add_epi8(a, b));
            i += 16;
        }
    }
    while i < w {
        dst[i] = src1[i].wrapping_add(src2[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn diff_bytes_sse2(dst: &mut [u8], src1: &[u8], src2: &[u8]) {
    use std::arch::x86_64::*;
    let w = dst.len().min(src1.len()).min(src2.len());
    let mut i = 0usize;
    unsafe {
        while i + 16 <= w {
            let a = _mm_loadu_si128(src1.as_ptr().add(i).cast());
            let b = _mm_loadu_si128(src2.as_ptr().add(i).cast());
            _mm_storeu_si128(dst.as_mut_ptr().add(i).cast(), _mm_sub_epi8(a, b));
            i += 16;
        }
    }
    while i < w {
        dst[i] = src1[i].wrapping_sub(src2[i]);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn add_paeth_prediction_sse2(dst: &mut [u8], src: &[u8], top: &[u8], bpp: usize) {
    use std::arch::x86_64::*;
    let size = dst.len().min(src.len()).min(top.len());
    if !(3..=8).contains(&bpp) || size < bpp + 8 {
        add_paeth_prediction_scalar(dst, src, top, bpp);
        return;
    }
    let mut i = bpp;
    unsafe {
        let zero = _mm_setzero_si128();
        let abs16 = |x: __m128i| -> __m128i { _mm_max_epi16(x, _mm_sub_epi16(zero, x)) };
        let mut a_buf = [0u8; 8];
        a_buf[..bpp].copy_from_slice(&dst[..bpp]);
        let mut va = _mm_unpacklo_epi8(_mm_loadl_epi64(a_buf.as_ptr().cast()), zero);
        let simd_limit = size.saturating_sub(8);
        while i <= simd_limit {
            let vc = _mm_unpacklo_epi8(_mm_loadl_epi64(top.as_ptr().add(i - bpp).cast()), zero);
            let vb = _mm_unpacklo_epi8(_mm_loadl_epi64(top.as_ptr().add(i).cast()), zero);
            let vs = _mm_unpacklo_epi8(_mm_loadl_epi64(src.as_ptr().add(i).cast()), zero);

            let p = _mm_sub_epi16(vb, vc);
            let q = _mm_sub_epi16(va, vc);
            let pa = abs16(p);
            let pb = abs16(q);
            let pc = abs16(_mm_add_epi16(p, q));

            // pa <= pb && pa <= pc -> a; else pb <= pc -> b; else c.
            let pa_gt_pb = _mm_cmpgt_epi16(pa, pb);
            let pa_gt_pc = _mm_cmpgt_epi16(pa, pc);
            let pick_a = _mm_andnot_si128(_mm_or_si128(pa_gt_pb, pa_gt_pc), _mm_set1_epi16(-1));
            let pb_gt_pc = _mm_cmpgt_epi16(pb, pc);
            let sel_bc = _mm_or_si128(_mm_and_si128(pb_gt_pc, vc), _mm_andnot_si128(pb_gt_pc, vb));
            let pred = _mm_or_si128(_mm_and_si128(pick_a, va), _mm_andnot_si128(pick_a, sel_bc));
            let sum = _mm_and_si128(_mm_add_epi16(pred, vs), _mm_set1_epi16(0xFF));
            va = sum;
            let packed = _mm_packus_epi16(sum, zero);
            let mut tmp = [0u8; 8];
            _mm_storel_epi64(tmp.as_mut_ptr().cast(), packed);
            dst[i..i + bpp].copy_from_slice(&tmp[..bpp]);
            i += bpp;
        }
    }
    for j in i..size {
        let a = dst[j - bpp] as i32;
        let b = top[j] as i32;
        let c = top[j - bpp] as i32;
        let p = b - c;
        let pc_tmp = a - c;
        let pa = p.abs();
        let pb = pc_tmp.abs();
        let pc = (p + pc_tmp).abs();
        let pred = if pa <= pb && pa <= pc {
            a
        } else if pb <= pc {
            b
        } else {
            c
        };
        dst[j] = (pred as u8).wrapping_add(src[j]);
    }
}

/// Runtime-dispatched PNG DSP context (`PNGDSPContext`).
#[derive(Debug, Clone, Copy)]
pub struct PngDsp {
    use_simd: bool,
}

impl Default for PngDsp {
    fn default() -> Self {
        Self::new()
    }
}

impl PngDsp {
    pub fn new() -> Self {
        let flags = av_get_cpu_flags() as u32;
        #[cfg(target_arch = "aarch64")]
        let use_simd = (flags & crate::util::cpu::AV_CPU_FLAG_NEON) != 0;
        #[cfg(target_arch = "x86_64")]
        let use_simd = (flags & crate::util::cpu::AV_CPU_FLAG_SSE2) != 0;
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let use_simd = {
            let _ = flags;
            false
        };
        Self { use_simd }
    }

    pub fn add_bytes_l2(&self, dst: &mut [u8], src1: &[u8], src2: &[u8]) {
        if self.use_simd {
            #[cfg(target_arch = "aarch64")]
            {
                unsafe { add_bytes_l2_neon(dst, src1, src2) };
                return;
            }
            #[cfg(target_arch = "x86_64")]
            {
                unsafe { add_bytes_l2_sse2(dst, src1, src2) };
                return;
            }
        }
        add_bytes_l2_scalar(dst, src1, src2);
    }

    pub fn add_paeth_prediction(&self, dst: &mut [u8], src: &[u8], top: &[u8], bpp: usize) {
        if self.use_simd && (3..=8).contains(&bpp) {
            #[cfg(target_arch = "aarch64")]
            {
                unsafe { add_paeth_prediction_neon(dst, src, top, bpp) };
                return;
            }
            #[cfg(target_arch = "x86_64")]
            {
                unsafe { add_paeth_prediction_sse2(dst, src, top, bpp) };
                return;
            }
        }
        add_paeth_prediction_scalar(dst, src, top, bpp);
    }

    pub fn diff_bytes(&self, dst: &mut [u8], src1: &[u8], src2: &[u8]) {
        if self.use_simd {
            #[cfg(target_arch = "aarch64")]
            {
                unsafe { diff_bytes_neon(dst, src1, src2) };
                return;
            }
            #[cfg(target_arch = "x86_64")]
            {
                unsafe { diff_bytes_sse2(dst, src1, src2) };
                return;
            }
        }
        diff_bytes_scalar(dst, src1, src2);
    }
}

/// `ff_png_filter_row` (`pngdec.c:236`) — reconstruct one filtered PNG scanline.
pub fn png_unfilter_row(
    dsp: &PngDsp,
    dst: &mut [u8],
    filter_type: u8,
    src: &[u8],
    last: &[u8],
    bpp: usize,
) -> Result<()> {
    let size = dst.len();
    match filter_type {
        PNG_FILTER_VALUE_NONE => {
            dst.copy_from_slice(&src[..size]);
        }
        PNG_FILTER_VALUE_SUB => {
            let lead = bpp.min(size);
            dst[..lead].copy_from_slice(&src[..lead]);
            for i in lead..size {
                dst[i] = dst[i - bpp].wrapping_add(src[i]);
            }
        }
        PNG_FILTER_VALUE_UP => {
            dsp.add_bytes_l2(dst, &src[..size], &last[..size]);
        }
        PNG_FILTER_VALUE_AVG => {
            let lead = bpp.min(size);
            for i in 0..lead {
                dst[i] = (last[i] >> 1).wrapping_add(src[i]);
            }
            for i in lead..size {
                let avg = ((dst[i - bpp] as u16 + last[i] as u16) >> 1) as u8;
                dst[i] = avg.wrapping_add(src[i]);
            }
        }
        PNG_FILTER_VALUE_PAETH => {
            let lead = bpp.min(size);
            for i in 0..lead {
                dst[i] = last[i].wrapping_add(src[i]);
            }
            if size > lead {
                dsp.add_paeth_prediction(dst, &src[..size], &last[..size], bpp);
            }
        }
        _ => {
            return Err(Error::InvalidData(format!(
                "invalid PNG row filter {filter_type}"
            )));
        }
    }
    Ok(())
}

fn deloco_rgb8(row: &mut [u8], has_alpha: bool) {
    let step = if has_alpha { 4 } else { 3 };
    let mut i = 0;
    while i + 2 < row.len() {
        let g = row[i + 1];
        row[i] = row[i].wrapping_add(g);
        row[i + 2] = row[i + 2].wrapping_add(g);
        i += step;
    }
}

fn deloco_rgb16(row: &mut [u8], has_alpha: bool) {
    let step = if has_alpha { 8 } else { 6 };
    let mut i = 0;
    while i + 5 < row.len() {
        let g = u16::from_ne_bytes([row[i + 2], row[i + 3]]);
        let r = u16::from_ne_bytes([row[i], row[i + 1]]).wrapping_add(g);
        let b = u16::from_ne_bytes([row[i + 4], row[i + 5]]).wrapping_add(g);
        row[i..i + 2].copy_from_slice(&r.to_ne_bytes());
        row[i + 4..i + 6].copy_from_slice(&b.to_ne_bytes());
        i += step;
    }
}

fn png_put_interlaced_row(
    dst: &mut [u8],
    width: usize,
    bits_per_pixel: usize,
    pass: usize,
    src: &[u8],
) {
    let mask = PNG_PASS_MASK[pass];
    let dsp_mask = PNG_PASS_DSP_MASK[pass];
    match bits_per_pixel {
        1 => {
            let mut src_x = 0usize;
            for x in 0..width {
                let j = x & 7;
                if ((dsp_mask << j) & 0x80) != 0 {
                    let b = (src[src_x >> 3] >> (7 - (src_x & 7))) & 1;
                    dst[x >> 3] &= !(0x80u8 >> j);
                    dst[x >> 3] |= b << (7 - j);
                }
                if ((mask << j) & 0x80) != 0 {
                    src_x += 1;
                }
            }
        }
        2 => {
            let mut src_x = 0usize;
            for x in 0..width {
                let j = x & 7;
                let j2 = 2 * (x & 3);
                if ((dsp_mask << j) & 0x80) != 0 {
                    let b = (src[src_x >> 2] >> (6 - 2 * (src_x & 3))) & 3;
                    dst[x >> 2] &= !(0xC0u8 >> j2);
                    dst[x >> 2] |= b << (6 - j2);
                }
                if ((mask << j) & 0x80) != 0 {
                    src_x += 1;
                }
            }
        }
        4 => {
            let mut src_x = 0usize;
            for x in 0..width {
                let j = x & 7;
                let j2 = 4 * (x & 1);
                if ((dsp_mask << j) & 0x80) != 0 {
                    let b = (src[src_x >> 1] >> (4 - 4 * (src_x & 1))) & 0x0F;
                    dst[x >> 1] &= !(0xF0u8 >> j2);
                    dst[x >> 1] |= b << (4 - j2);
                }
                if ((mask << j) & 0x80) != 0 {
                    src_x += 1;
                }
            }
        }
        _ => {
            let bpp = bits_per_pixel >> 3;
            let mut s = 0usize;
            for x in 0..width {
                let j = x & 7;
                if ((dsp_mask << j) & 0x80) != 0 {
                    dst[x * bpp..x * bpp + bpp].copy_from_slice(&src[s..s + bpp]);
                }
                if ((mask << j) & 0x80) != 0 {
                    s += bpp;
                }
            }
        }
    }
}

fn unpack_small_row(pd: &mut [u8], width: usize, bits_per_pixel: usize, color_type: u8) {
    let is_pal = color_type == PNG_COLOR_TYPE_PALETTE;
    if bits_per_pixel == 1 && is_pal {
        let mut i = width / 8;
        for k in (1..=7).rev() {
            if (width & 7) >= k {
                pd[8 * i + k - 1] = (pd[i] >> (8 - k)) & 1;
            }
        }
        while i > 0 {
            i -= 1;
            let b = pd[i];
            pd[8 * i + 7] = b & 1;
            pd[8 * i + 6] = (b >> 1) & 1;
            pd[8 * i + 5] = (b >> 2) & 1;
            pd[8 * i + 4] = (b >> 3) & 1;
            pd[8 * i + 3] = (b >> 4) & 1;
            pd[8 * i + 2] = (b >> 5) & 1;
            pd[8 * i + 1] = (b >> 6) & 1;
            pd[8 * i] = b >> 7;
        }
    } else if bits_per_pixel == 2 {
        let mul: u8 = if is_pal { 1 } else { 0x55 };
        let mut i = width / 4;
        if (width & 3) >= 3 {
            pd[4 * i + 2] = ((pd[i] >> 2) & 3) * mul;
        }
        if (width & 3) >= 2 {
            pd[4 * i + 1] = ((pd[i] >> 4) & 3) * mul;
        }
        if (width & 3) >= 1 {
            pd[4 * i] = (pd[i] >> 6) * mul;
        }
        while i > 0 {
            i -= 1;
            let b = pd[i];
            pd[4 * i + 3] = (b & 3) * mul;
            pd[4 * i + 2] = ((b >> 2) & 3) * mul;
            pd[4 * i + 1] = ((b >> 4) & 3) * mul;
            pd[4 * i] = (b >> 6) * mul;
        }
    } else if bits_per_pixel == 4 {
        let mul: u8 = if is_pal { 1 } else { 0x11 };
        let mut i = width / 2;
        if (width & 1) != 0 {
            pd[2 * i] = (pd[i] >> 4) * mul;
        }
        while i > 0 {
            i -= 1;
            let b = pd[i];
            pd[2 * i + 1] = (b & 15) * mul;
            pd[2 * i] = (b >> 4) * mul;
        }
    }
}

// ===========================================================================
// PngDecoder (`libavcodec/pngdec.c`)
// ===========================================================================

/// `ff_png_decoder`.
pub struct PngDecoder {
    dsp: PngDsp,
    inflater: Option<ZlibInflater>,
    pending: Option<Frame>,
    eof: bool,
}

impl Default for PngDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl PngDecoder {
    pub fn new() -> Self {
        Self {
            dsp: PngDsp::new(),
            inflater: None,
            pending: None,
            eof: false,
        }
    }
}

impl Decoder for PngDecoder {
    fn init(&mut self, _params: &CodecParameters) -> Result<()> {
        self.dsp = PngDsp::new();
        self.inflater = Some(ZlibInflater::new()?);
        self.pending = None;
        self.eof = false;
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
        if self.inflater.is_none() {
            self.inflater = Some(ZlibInflater::new()?);
        }
        let inflater = self.inflater.as_mut().unwrap();
        inflater.reset()?;

        let buf = &pkt.data;
        if buf.len() < 8 {
            return Err(Error::InvalidData("PNG packet too small".into()));
        }
        let sig = u64::from_be_bytes(buf[..8].try_into().unwrap());
        if sig != PNGSIG && sig != MNGSIG {
            return Err(Error::InvalidData("invalid PNG signature".into()));
        }

        let mut pos = 8usize;
        let mut have_ihdr = false;
        let mut have_plte = false;
        let mut have_trns = false;
        let mut width = 0u32;
        let mut height = 0u32;
        let mut bit_depth = 0u8;
        let mut color_type = 0u8;
        let mut filter_type = 0u8;
        let mut interlace_type = 0u8;
        let mut palette = [0xFF00_0000u32; 256];
        let mut transparent_color_be = [0u8; 6];
        let mut sar = Rational::UNKNOWN;
        let mut have_srgb = false;
        let mut gamma = 0u32;
        let mut idat_all = Vec::new();

        while pos + 12 <= buf.len() {
            let length = u32::from_be_bytes(buf[pos..pos + 4].try_into().unwrap()) as usize;
            let tag = &buf[pos + 4..pos + 8];
            if length > 0x7FFF_FFFF || pos + 12 + length > buf.len() {
                return Err(Error::InvalidData("PNG chunk out of bounds".into()));
            }
            let chunk = &buf[pos + 8..pos + 8 + length];
            pos += 12 + length;

            match tag {
                b"IHDR" => {
                    if length != 13 {
                        return Err(Error::InvalidData("invalid IHDR length".into()));
                    }
                    width = u32::from_be_bytes(chunk[0..4].try_into().unwrap());
                    height = u32::from_be_bytes(chunk[4..8].try_into().unwrap());
                    bit_depth = chunk[8];
                    color_type = chunk[9];
                    let compression_type = chunk[10];
                    filter_type = chunk[11];
                    interlace_type = chunk[12];
                    if compression_type != 0
                        || (filter_type != 0 && filter_type != PNG_FILTER_TYPE_LOCO)
                        || interlace_type > 1
                    {
                        return Err(Error::InvalidData("unsupported PNG IHDR parameters".into()));
                    }
                    imgutils::check_size(width, height)?;
                    have_ihdr = true;
                }
                b"PLTE" => {
                    if length % 3 != 0 || length > 256 * 3 {
                        return Err(Error::InvalidData("invalid PLTE chunk".into()));
                    }
                    let n = length / 3;
                    for i in 0..n {
                        palette[i] = (0xFFu32 << 24)
                            | ((chunk[i * 3] as u32) << 16)
                            | ((chunk[i * 3 + 1] as u32) << 8)
                            | (chunk[i * 3 + 2] as u32);
                    }
                    for entry in &mut palette[n..256] {
                        *entry = 0xFF00_0000;
                    }
                    have_plte = true;
                }
                b"tRNS" => {
                    if !have_ihdr {
                        return Err(Error::InvalidData("tRNS before IHDR".into()));
                    }
                    if color_type == PNG_COLOR_TYPE_PALETTE {
                        if !have_plte || length > 256 {
                            return Err(Error::InvalidData("invalid paletted tRNS".into()));
                        }
                        for (i, &a) in chunk.iter().enumerate() {
                            palette[i] = (palette[i] & 0x00FF_FFFF) | ((a as u32) << 24);
                        }
                    } else if color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_RGB
                    {
                        if (color_type == PNG_COLOR_TYPE_GRAY && length != 2)
                            || (color_type == PNG_COLOR_TYPE_RGB && length != 6)
                            || bit_depth == 1
                        {
                            return Err(Error::InvalidData("invalid color-key tRNS".into()));
                        }
                        let mask = (1u16 << bit_depth.min(16)) - 1;
                        for i in 0..(length / 2) {
                            let v = u16::from_be_bytes([chunk[2 * i], chunk[2 * i + 1]]) & mask;
                            if bit_depth > 8 {
                                transparent_color_be[2 * i..2 * i + 2]
                                    .copy_from_slice(&v.to_be_bytes());
                            } else {
                                transparent_color_be[i] = v as u8;
                            }
                        }
                    } else {
                        return Err(Error::InvalidData("tRNS with alpha color type".into()));
                    }
                    have_trns = true;
                }
                b"pHYs" => {
                    if length == 9 {
                        let x = u32::from_be_bytes(chunk[0..4].try_into().unwrap());
                        let y = u32::from_be_bytes(chunk[4..8].try_into().unwrap());
                        if x > 0 && y > 0 && x <= i32::MAX as u32 && y <= i32::MAX as u32 {
                            // PNG pHYs stores pixels-per-unit; SAR is y/x (matches pngdec.c).
                            sar = Rational::new(y as i32, x as i32);
                        }
                    }
                }
                b"sRGB" => {
                    have_srgb = true;
                }
                b"gAMA" => {
                    if length == 4 {
                        gamma = u32::from_be_bytes(chunk[0..4].try_into().unwrap());
                    }
                }
                b"IDAT" => {
                    if !have_ihdr {
                        return Err(Error::InvalidData("IDAT before IHDR".into()));
                    }
                    idat_all.extend_from_slice(chunk);
                }
                b"IEND" => break,
                _ => {}
            }
        }

        if !have_ihdr || idat_all.is_empty() {
            return Err(Error::InvalidData("PNG missing IHDR or IDAT".into()));
        }

        let channels = png_nb_channels(color_type);
        let bits_per_pixel = (bit_depth as usize) * channels;
        let raw_bpp = bits_per_pixel.div_ceil(8);
        let w = width as usize;
        let h = height as usize;
        let row_size = (w * bits_per_pixel + 7) >> 3;

        let mut pix_fmt = match (bit_depth, color_type) {
            (2 | 4 | 8, PNG_COLOR_TYPE_RGB) => PixelFormat::Rgb24,
            (2 | 4 | 8, PNG_COLOR_TYPE_RGB_ALPHA) => PixelFormat::Rgba,
            (2 | 4 | 8, PNG_COLOR_TYPE_GRAY) => PixelFormat::Gray8,
            (16, PNG_COLOR_TYPE_GRAY) => PixelFormat::Gray16be,
            (16, PNG_COLOR_TYPE_RGB) => PixelFormat::Rgb48be,
            (16, PNG_COLOR_TYPE_RGB_ALPHA) => PixelFormat::Rgba64be,
            (1 | 2 | 4 | 8, PNG_COLOR_TYPE_PALETTE) => PixelFormat::Pal8,
            (1, PNG_COLOR_TYPE_GRAY) => PixelFormat::Monoblack,
            (8, PNG_COLOR_TYPE_GRAY_ALPHA) => PixelFormat::Ya8,
            (16, PNG_COLOR_TYPE_GRAY_ALPHA) => PixelFormat::Ya16be,
            _ => {
                return Err(Error::Unsupported(format!(
                    "unsupported PNG bit_depth={bit_depth} color_type={color_type}"
                )));
            }
        };

        let byte_depth = if bit_depth > 8 { 2usize } else { 1usize };
        let mut final_bpp = raw_bpp;
        if have_trns && color_type != PNG_COLOR_TYPE_PALETTE {
            pix_fmt = match pix_fmt {
                PixelFormat::Rgb24 => PixelFormat::Rgba,
                PixelFormat::Rgb48be => PixelFormat::Rgba64be,
                PixelFormat::Gray8 => PixelFormat::Ya8,
                PixelFormat::Gray16be => PixelFormat::Ya16be,
                _ => return Err(Error::InvalidData("invalid PNG format with tRNS".into())),
            };
            final_bpp += byte_depth;
        }

        let mut frame = Frame::alloc(pix_fmt, width, height)?;
        frame.pict_type = PictureType::I;
        frame.flags = FrameFlags::KEY;
        if interlace_type != 0 {
            frame.flags = frame.flags.union(FrameFlags::INTERLACED);
        }
        frame.sample_aspect_ratio = sar;
        frame.color_space = ColorSpace::Rgb;
        frame.color_range = ColorRange::Jpeg;
        if have_srgb {
            frame.color_primaries = ColorPrimaries::Bt709;
            frame.color_trc = ColorTrc::Iec61966_2_1;
        } else if gamma != 0 {
            if (45356..45555).contains(&gamma) {
                frame.color_trc = ColorTrc::Gamma22;
            } else if (35615..35814).contains(&gamma) {
                frame.color_trc = ColorTrc::Gamma28;
            } else if (99901..100100).contains(&gamma) {
                frame.color_trc = ColorTrc::Linear;
            }
        }
        frame.copy_packet_props(pkt);

        if pix_fmt == PixelFormat::Pal8 {
            let pal_dst = frame.palette_mut().unwrap();
            for (i, &c) in palette.iter().enumerate() {
                pal_dst[i * 4..i * 4 + 4].copy_from_slice(&c.to_ne_bytes());
            }
        }

        // Inflate IDAT stream into filtered scanlines.
        let expected_raw_len = if interlace_type == 0 {
            h * (row_size + 1)
        } else {
            let mut total = 0usize;
            for (pass, &ymask) in PNG_PASS_YMASK.iter().enumerate().take(NB_PASSES) {
                let prs = png_pass_row_size(pass, bits_per_pixel, w);
                if prs > 0 {
                    for y in 0..h {
                        if ((ymask << (y & 7)) & 0x80) != 0 {
                            total += prs + 1;
                        }
                    }
                }
            }
            total
        };

        let mut inflated = vec![0u8; expected_raw_len];
        let mut in_off = 0usize;
        let mut out_off = 0usize;
        while in_off < idat_all.len() && out_off < inflated.len() {
            let (ci, po, ended) =
                inflater.inflate_chunk(&idat_all[in_off..], &mut inflated[out_off..])?;
            in_off += ci;
            out_off += po;
            if ended || (ci == 0 && po == 0) {
                break;
            }
        }
        if out_off < expected_raw_len {
            return Err(Error::InvalidData("truncated PNG IDAT stream".into()));
        }

        let ls = frame.linesize(0);
        let plane = frame.plane_mut(0);

        if interlace_type == 0 {
            let mut prev_row = vec![0u8; row_size];
            let mut cur_row = vec![0u8; row_size];
            let mut rpos = 0usize;
            for y in 0..h {
                let ftype = inflated[rpos];
                let fdata = &inflated[rpos + 1..rpos + 1 + row_size];
                rpos += row_size + 1;
                png_unfilter_row(&self.dsp, &mut cur_row, ftype, fdata, &prev_row, raw_bpp)?;
                plane[y * ls..y * ls + row_size].copy_from_slice(&cur_row);
                std::mem::swap(&mut prev_row, &mut cur_row);
            }
            if filter_type == PNG_FILTER_TYPE_LOCO {
                let has_alpha = color_type == PNG_COLOR_TYPE_RGB_ALPHA;
                for y in 0..h {
                    let row = &mut plane[y * ls..y * ls + row_size];
                    if bit_depth == 16 {
                        deloco_rgb16(row, has_alpha);
                    } else {
                        deloco_rgb8(row, has_alpha);
                    }
                }
            }
        } else {
            let mut last_row = vec![0u8; row_size];
            let mut tmp_row = vec![0u8; row_size];
            let mut rpos = 0usize;
            for pass in 0..NB_PASSES {
                let prs = png_pass_row_size(pass, bits_per_pixel, w);
                if prs == 0 {
                    continue;
                }
                last_row[..prs].fill(0);
                for y in 0..h {
                    if ((PNG_PASS_YMASK[pass] << (y & 7)) & 0x80) != 0 {
                        let ftype = inflated[rpos];
                        let fdata = &inflated[rpos + 1..rpos + 1 + prs];
                        rpos += prs + 1;
                        png_unfilter_row(
                            &self.dsp,
                            &mut tmp_row[..prs],
                            ftype,
                            fdata,
                            &last_row[..prs],
                            raw_bpp,
                        )?;
                        last_row[..prs].copy_from_slice(&tmp_row[..prs]);
                    }
                    if ((PNG_PASS_DSP_YMASK[pass] << (y & 7)) & 0x80) != 0 {
                        png_put_interlaced_row(
                            &mut plane[y * ls..y * ls + ls],
                            w,
                            bits_per_pixel,
                            pass,
                            &last_row[..prs],
                        );
                    }
                }
            }
        }

        if bits_per_pixel <= 4 {
            for y in 0..h {
                unpack_small_row(
                    &mut plane[y * ls..y * ls + ls],
                    w,
                    bits_per_pixel,
                    color_type,
                );
            }
        }

        // Expand non-paletted tRNS color-key transparency into an alpha channel.
        if have_trns && color_type != PNG_COLOR_TYPE_PALETTE {
            for y in 0..h {
                let row = &mut plane[y * ls..y * ls + w * final_bpp];
                for x in (0..w).rev() {
                    let src_off = x * raw_bpp;
                    let dst_off = x * final_bpp;
                    let mut tmp = [0u8; 6];
                    tmp[..raw_bpp].copy_from_slice(&row[src_off..src_off + raw_bpp]);
                    row[dst_off..dst_off + raw_bpp].copy_from_slice(&tmp[..raw_bpp]);
                    let is_trans = tmp[..raw_bpp] == transparent_color_be[..raw_bpp];
                    let alpha_byte = if is_trans { 0x00 } else { 0xFF };
                    row[dst_off + raw_bpp..dst_off + final_bpp].fill(alpha_byte);
                }
            }
        }

        self.pending = Some(frame);
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        match self.pending.take() {
            Some(f) => Ok(f),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
}

// ===========================================================================
// PngEncoder (`libavcodec/pngenc.c`)
// ===========================================================================

fn sub_paeth_row(dst: &mut [u8], src: &[u8], top: &[u8], bpp: usize) {
    let size = dst.len();
    let lead = bpp.min(size);
    for i in 0..lead {
        dst[i] = src[i].wrapping_sub(top[i]);
    }
    for i in lead..size {
        let a = src[i - bpp] as i32;
        let b = top[i] as i32;
        let c = top[i - bpp] as i32;
        let p = b - c;
        let q = a - c;
        let pa = p.abs();
        let pb = q.abs();
        let pc = (p + q).abs();
        let pred = if pa <= pb && pa <= pc {
            a
        } else if pb <= pc {
            b
        } else {
            c
        };
        dst[i] = src[i].wrapping_sub(pred as u8);
    }
}

fn png_filter_encode_row(
    dsp: &PngDsp,
    dst: &mut [u8],
    filter_type: u8,
    src: &[u8],
    top: Option<&[u8]>,
    bpp: usize,
) {
    let size = dst.len();
    match filter_type {
        PNG_FILTER_VALUE_NONE => dst.copy_from_slice(&src[..size]),
        PNG_FILTER_VALUE_SUB => {
            let lead = bpp.min(size);
            dst[..lead].copy_from_slice(&src[..lead]);
            if size > lead {
                dsp.diff_bytes(&mut dst[lead..], &src[lead..size], &src[..size - lead]);
            }
        }
        PNG_FILTER_VALUE_UP => {
            let t = top.unwrap();
            dsp.diff_bytes(dst, &src[..size], &t[..size]);
        }
        PNG_FILTER_VALUE_AVG => {
            let t = top.unwrap();
            let lead = bpp.min(size);
            for i in 0..lead {
                dst[i] = src[i].wrapping_sub(t[i] >> 1);
            }
            for i in lead..size {
                let avg = ((src[i - bpp] as u16 + t[i] as u16) >> 1) as u8;
                dst[i] = src[i].wrapping_sub(avg);
            }
        }
        PNG_FILTER_VALUE_PAETH => {
            let t = top.unwrap();
            sub_paeth_row(dst, &src[..size], &t[..size], bpp);
        }
        _ => unreachable!(),
    }
}

fn png_write_chunk(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) -> Result<()> {
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(payload);
    let crc = zlib_crc32(0, tag)?;
    let crc = zlib_crc32(crc, payload)?;
    out.extend_from_slice(&crc.to_be_bytes());
    Ok(())
}

/// `ff_png_encoder` (`libavcodec/pngenc.c`).
pub struct PngEncoder {
    /// Prediction method (`PNG_FILTER_VALUE_*`; FFmpeg default is `PAETH`).
    pub filter_type: u8,
    /// Compression level (`-1` = `Z_DEFAULT_COMPRESSION`, or `0..=9`).
    pub compression_level: i32,
    dsp: PngDsp,
    deflater: Option<ZlibDeflater>,
    time_base: Rational,
    pending: Option<Packet>,
    eof: bool,
}

impl Default for PngEncoder {
    fn default() -> Self {
        Self::new()
    }
}

impl PngEncoder {
    pub fn new() -> Self {
        Self {
            filter_type: PNG_FILTER_VALUE_PAETH,
            compression_level: Z_DEFAULT_COMPRESSION,
            dsp: PngDsp::new(),
            deflater: None,
            time_base: Rational::new(1, 25),
            pending: None,
            eof: false,
        }
    }
}

impl Encoder for PngEncoder {
    fn init(&mut self, params: &CodecParameters) -> Result<()> {
        self.dsp = PngDsp::new();
        self.deflater = Some(ZlibDeflater::new(self.compression_level)?);
        self.time_base = if params.framerate.num > 0 {
            params.framerate.inv()
        } else {
            Rational::new(1, 25)
        };
        self.pending = None;
        self.eof = false;
        Ok(())
    }

    fn send_frame(&mut self, frame: Option<&Frame>) -> Result<()> {
        let Some(frame) = frame else {
            self.eof = true;
            return Ok(());
        };
        if self.eof {
            return Err(Error::Eof);
        }
        if self.deflater.is_none() {
            self.deflater = Some(ZlibDeflater::new(self.compression_level)?);
        }
        let deflater = self.deflater.as_mut().unwrap();
        deflater.reset()?;

        let (bit_depth, color_type): (u8, u8) = match frame.format {
            PixelFormat::Rgba64be => (16, PNG_COLOR_TYPE_RGB_ALPHA),
            PixelFormat::Rgb48be => (16, PNG_COLOR_TYPE_RGB),
            PixelFormat::Rgba => (8, PNG_COLOR_TYPE_RGB_ALPHA),
            PixelFormat::Rgb24 => (8, PNG_COLOR_TYPE_RGB),
            PixelFormat::Gray16be => (16, PNG_COLOR_TYPE_GRAY),
            PixelFormat::Gray8 => (8, PNG_COLOR_TYPE_GRAY),
            PixelFormat::Ya8 => (8, PNG_COLOR_TYPE_GRAY_ALPHA),
            PixelFormat::Ya16be => (16, PNG_COLOR_TYPE_GRAY_ALPHA),
            PixelFormat::Monoblack => (1, PNG_COLOR_TYPE_GRAY),
            PixelFormat::Pal8 => (8, PNG_COLOR_TYPE_PALETTE),
            other => {
                return Err(Error::Unsupported(format!(
                    "PNG encoder does not support pixel format '{}'",
                    other.name()
                )));
            }
        };

        let bits_per_pixel = png_nb_channels(color_type) * (bit_depth as usize);
        let bpp = bits_per_pixel >> 3;
        let filter_type = if frame.format == PixelFormat::Monoblack {
            PNG_FILTER_VALUE_NONE
        } else {
            self.filter_type
        };

        let w = frame.width as usize;
        let h = frame.height as usize;
        let row_size = (w * bits_per_pixel + 7) >> 3;

        let mut out = Vec::with_capacity(row_size * h + 1024);
        out.extend_from_slice(&PNGSIG.to_be_bytes());

        // IHDR
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&frame.width.to_be_bytes());
        ihdr[4..8].copy_from_slice(&frame.height.to_be_bytes());
        ihdr[8] = bit_depth;
        ihdr[9] = color_type;
        ihdr[10] = 0; // deflate
        ihdr[11] = 0; // adaptive filter
        ihdr[12] = 0; // non-interlaced
        png_write_chunk(&mut out, b"IHDR", &ihdr)?;

        // pHYs (matches pngenc.c: write SAR num/den with unit 0)
        let mut phys = [0u8; 9];
        let sar_num = frame.sample_aspect_ratio.num.max(0) as u32;
        let sar_den = if frame.sample_aspect_ratio.den > 0 {
            frame.sample_aspect_ratio.den as u32
        } else {
            1
        };
        phys[0..4].copy_from_slice(&sar_num.to_be_bytes());
        phys[4..8].copy_from_slice(&sar_den.to_be_bytes());
        phys[8] = 0;
        png_write_chunk(&mut out, b"pHYs", &phys)?;

        if frame.color_primaries == ColorPrimaries::Bt709
            && frame.color_trc == ColorTrc::Iec61966_2_1
        {
            png_write_chunk(&mut out, b"sRGB", &[1])?;
        }

        // PLTE (+ tRNS if any entry has alpha != 255)
        if color_type == PNG_COLOR_TYPE_PALETTE {
            let pal = frame
                .palette()
                .ok_or_else(|| Error::InvalidData("PAL8 frame missing palette".into()))?;
            let mut plte = [0u8; 256 * 3];
            let mut trns = [0xFFu8; 256];
            let mut has_alpha = false;
            for i in 0..256 {
                let v = u32::from_ne_bytes(pal[i * 4..i * 4 + 4].try_into().unwrap());
                let a = (v >> 24) as u8;
                if a != 0xFF {
                    has_alpha = true;
                }
                trns[i] = a;
                plte[i * 3] = ((v >> 16) & 0xFF) as u8;
                plte[i * 3 + 1] = ((v >> 8) & 0xFF) as u8;
                plte[i * 3 + 2] = (v & 0xFF) as u8;
            }
            png_write_chunk(&mut out, b"PLTE", &plte)?;
            if has_alpha {
                png_write_chunk(&mut out, b"tRNS", &trns)?;
            }
        }

        // Filter and deflate rows in chunks of IOBUF_SIZE = 4096 into IDAT chunks.
        let ls = frame.linesize(0);
        let plane = frame.plane(0);
        let mut crow = vec![0u8; row_size + 1];
        let mut crow_alt = vec![0u8; row_size + 1];
        let mut zbuf = [0u8; IOBUF_SIZE];
        let mut zbuf_pos = 0usize;

        for y in 0..h {
            let src = &plane[y * ls..y * ls + row_size];
            let top = if y > 0 {
                Some(&plane[(y - 1) * ls..(y - 1) * ls + row_size])
            } else {
                None
            };
            let eff_pred = if top.is_none() && filter_type != PNG_FILTER_VALUE_NONE {
                PNG_FILTER_VALUE_SUB
            } else {
                filter_type
            };

            let chosen: &[u8] = if eff_pred == PNG_FILTER_VALUE_MIXED {
                let mut best_cost = u64::MAX;
                let mut best_in_alt = false;
                for pred in 0u8..5 {
                    let cand = if best_in_alt {
                        &mut crow
                    } else {
                        &mut crow_alt
                    };
                    cand[0] = pred;
                    png_filter_encode_row(&self.dsp, &mut cand[1..], pred, src, top, bpp);
                    let cost: u64 = cand.iter().map(|&b| (b as i8).unsigned_abs() as u64).sum();
                    if cost < best_cost {
                        best_cost = cost;
                        best_in_alt = !best_in_alt;
                    }
                }
                if best_in_alt { &crow_alt } else { &crow }
            } else {
                crow[0] = eff_pred;
                png_filter_encode_row(&self.dsp, &mut crow[1..], eff_pred, src, top, bpp);
                &crow
            };

            let mut in_pos = 0usize;
            while in_pos < chosen.len() {
                let (ci, po, _) =
                    deflater.deflate_chunk(&chosen[in_pos..], &mut zbuf[zbuf_pos..], Z_NO_FLUSH)?;
                in_pos += ci;
                zbuf_pos += po;
                if zbuf_pos == IOBUF_SIZE {
                    png_write_chunk(&mut out, b"IDAT", &zbuf[..IOBUF_SIZE])?;
                    zbuf_pos = 0;
                }
            }
        }

        // Flush deflate stream.
        loop {
            let (_, po, ended) = deflater.deflate_chunk(&[], &mut zbuf[zbuf_pos..], Z_FINISH)?;
            zbuf_pos += po;
            if zbuf_pos > 0 && (zbuf_pos == IOBUF_SIZE || ended) {
                png_write_chunk(&mut out, b"IDAT", &zbuf[..zbuf_pos])?;
                zbuf_pos = 0;
            }
            if ended {
                break;
            }
        }

        png_write_chunk(&mut out, b"IEND", &[])?;

        let mut pkt = Packet::from_vec(out);
        pkt.pts = if frame.pts != NOPTS { frame.pts } else { 0 };
        pkt.dts = pkt.pts;
        pkt.duration = if frame.duration > 0 {
            frame.duration
        } else {
            1
        };
        pkt.time_base = if frame.time_base.num > 0 {
            frame.time_base
        } else {
            self.time_base
        };
        pkt.flags = PacketFlags::KEY;
        self.pending = Some(pkt);
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        match self.pending.take() {
            Some(p) => Ok(p),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_dsp_simd_matches_scalar_bit_exact() {
        let dsp = PngDsp::new();
        for len in [1usize, 3, 7, 15, 16, 31, 64, 79, 131] {
            let s1: Vec<u8> = (0..len).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
            let s2: Vec<u8> = (0..len).map(|i| ((i * 53 + 29) & 0xFF) as u8).collect();
            let mut d_simd = vec![0u8; len];
            let mut d_scal = vec![0u8; len];
            dsp.add_bytes_l2(&mut d_simd, &s1, &s2);
            add_bytes_l2_scalar(&mut d_scal, &s1, &s2);
            assert_eq!(d_simd, d_scal, "add_bytes_l2 mismatch len={len}");

            dsp.diff_bytes(&mut d_simd, &s1, &s2);
            diff_bytes_scalar(&mut d_scal, &s1, &s2);
            assert_eq!(d_simd, d_scal, "diff_bytes mismatch len={len}");
        }

        for bpp in [1usize, 2, 3, 4, 6, 8] {
            let len = bpp * 29;
            let src: Vec<u8> = (0..len).map(|i| ((i * 41 + 7) & 0xFF) as u8).collect();
            let top: Vec<u8> = (0..len).map(|i| ((i * 23 + 97) & 0xFF) as u8).collect();
            let mut d_simd = vec![0u8; len];
            let mut d_scal = vec![0u8; len];
            for i in 0..bpp {
                d_simd[i] = top[i].wrapping_add(src[i]);
                d_scal[i] = top[i].wrapping_add(src[i]);
            }
            dsp.add_paeth_prediction(&mut d_simd, &src, &top, bpp);
            add_paeth_prediction_scalar(&mut d_scal, &src, &top, bpp);
            assert_eq!(d_simd, d_scal, "add_paeth_prediction mismatch bpp={bpp}");
        }
    }
}
