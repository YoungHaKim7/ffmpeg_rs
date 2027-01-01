//! VP8 DSP kernels: inverse DCT/WHT, intra prediction (`pred4x4`/`pred8x8`/
//! `pred16x16`), sub-pixel 6-tap/4-tap epel and bilinear motion compensation,
//! edge emulation, and normal/simple loop filters — with dual-arch AArch64
//! NEON and x86_64 SSE2 SIMD implementations plus bit-exact scalar fallbacks.
//!
//! Ported from `FFmpeg/libavcodec/vp8dsp.c`, `h264pred.c`,
//! `h264pred_template.c`, and `videodsp_template.c`.

use super::tables::*;

/// VP8 subpixel 6-tap / 4-tap interpolation filter coefficients
/// (`subpel_filters[7][6]` in `libavcodec/vp8dsp.c`).
pub const SUBPEL_FILTERS: [[i32; 6]; 7] = [
    [0, 6, 123, 12, 1, 0],
    [2, 11, 108, 36, 8, 1],
    [0, 9, 93, 50, 6, 0],
    [3, 16, 77, 77, 16, 3],
    [0, 6, 50, 93, 9, 0],
    [1, 8, 36, 108, 11, 2],
    [0, 1, 12, 123, 6, 0],
];

/// Subpel index table from `vp8.c`:
/// - `[0]`: number of left/top extra pixels (also filter-tap class: 0=copy, 1=4-tap, 2=6-tap)
/// - `[1]`: total extra pixels required (`left + right`)
/// - `[2]`: number of right/bottom extra pixels
pub const SUBPEL_IDX: [[usize; 8]; 3] = [
    [0, 1, 2, 1, 2, 1, 2, 1],
    [0, 3, 5, 3, 5, 3, 5, 3],
    [0, 2, 3, 2, 3, 2, 3, 2],
];

#[inline(always)]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline(always)]
fn clip_i8(v: i32) -> i32 {
    v.clamp(-128, 127)
}

// ============================================================================
// Inverse Walsh-Hadamard & Inverse DCT (`vp8dsp.c`)
// ============================================================================

/// `vp8_luma_dc_wht_c`: 4×4 inverse Walsh-Hadamard transform scattering the 16
/// luma DC coefficients into `block[y][x][0]`, clearing `dc`.
pub fn vp8_luma_dc_wht(block: &mut [[[i16; 16]; 4]; 4], dc: &mut [i16; 16]) {
    let mut tmp = [0i32; 16];
    for i in 0..4 {
        let a = dc[i] as i32;
        let b = dc[4 + i] as i32;
        let c = dc[8 + i] as i32;
        let d = dc[12 + i] as i32;
        let t0 = a + d;
        let t1 = b + c;
        let t2 = b - c;
        let t3 = a - d;
        tmp[i] = t0 + t1;
        tmp[4 + i] = t3 + t2;
        tmp[8 + i] = t0 - t1;
        tmp[12 + i] = t3 - t2;
    }
    *dc = [0; 16];

    for i in 0..4 {
        let t0 = tmp[i * 4] + tmp[i * 4 + 3] + 3;
        let t1 = tmp[i * 4 + 1] + tmp[i * 4 + 2];
        let t2 = tmp[i * 4 + 1] - tmp[i * 4 + 2];
        let t3 = tmp[i * 4] - tmp[i * 4 + 3] + 3;
        block[i][0][0] = ((t0 + t1) >> 3) as i16;
        block[i][1][0] = ((t3 + t2) >> 3) as i16;
        block[i][2][0] = ((t0 - t1) >> 3) as i16;
        block[i][3][0] = ((t3 - t2) >> 3) as i16;
    }
}

/// `vp8_luma_dc_wht_dc_c`: DC-only luma WHT shortcut.
#[inline]
pub fn vp8_luma_dc_wht_dc(block: &mut [[[i16; 16]; 4]; 4], dc: &mut [i16; 16]) {
    let val = ((dc[0] as i32 + 3) >> 3) as i16;
    dc[0] = 0;
    for row in block.iter_mut() {
        for sub in row.iter_mut() {
            sub[0] = val;
        }
    }
}

#[inline(always)]
fn mul_20091(a: i32) -> i32 {
    ((a * 20091) >> 16) + a
}

#[inline(always)]
fn mul_35468(a: i32) -> i32 {
    (a * 35468) >> 16
}

/// Scalar reference `vp8_idct_add_c`.
pub fn vp8_idct_add_scalar(dst: &mut [u8], dst_off: usize, stride: usize, block: &mut [i16; 16]) {
    let mut tmp = [0i16; 16];
    for i in 0..4 {
        let b0 = block[i] as i32;
        let b1 = block[4 + i] as i32;
        let b2 = block[8 + i] as i32;
        let b3 = block[12 + i] as i32;
        let t0 = b0 + b2;
        let t1 = b0 - b2;
        let t2 = mul_35468(b1) - mul_20091(b3);
        let t3 = mul_20091(b1) + mul_35468(b3);
        block[i] = 0;
        block[4 + i] = 0;
        block[8 + i] = 0;
        block[12 + i] = 0;

        tmp[i * 4] = (t0 + t3) as i16;
        tmp[i * 4 + 1] = (t1 + t2) as i16;
        tmp[i * 4 + 2] = (t1 - t2) as i16;
        tmp[i * 4 + 3] = (t0 - t3) as i16;
    }

    for i in 0..4 {
        let a0 = tmp[i] as i32;
        let a1 = tmp[4 + i] as i32;
        let a2 = tmp[8 + i] as i32;
        let a3 = tmp[12 + i] as i32;
        let t0 = a0 + a2;
        let t1 = a0 - a2;
        let t2 = mul_35468(a1) - mul_20091(a3);
        let t3 = mul_20091(a1) + mul_35468(a3);

        let row = dst_off + i * stride;
        dst[row] = clip_u8(dst[row] as i32 + ((t0 + t3 + 4) >> 3));
        dst[row + 1] = clip_u8(dst[row + 1] as i32 + ((t1 + t2 + 4) >> 3));
        dst[row + 2] = clip_u8(dst[row + 2] as i32 + ((t1 - t2 + 4) >> 3));
        dst[row + 3] = clip_u8(dst[row + 3] as i32 + ((t0 - t3 + 4) >> 3));
    }
}

/// Scalar reference `vp8_idct_dc_add_c`.
#[inline]
pub fn vp8_idct_dc_add_scalar(
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    block: &mut [i16; 16],
) {
    let dc = (block[0] as i32 + 4) >> 3;
    block[0] = 0;
    for y in 0..4 {
        let row = dst_off + y * stride;
        dst[row] = clip_u8(dst[row] as i32 + dc);
        dst[row + 1] = clip_u8(dst[row + 1] as i32 + dc);
        dst[row + 2] = clip_u8(dst[row + 2] as i32 + dc);
        dst[row + 3] = clip_u8(dst[row + 3] as i32 + dc);
    }
}

/// AArch64 NEON bit-exact `vp8_idct_add`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vp8_idct_add_neon(dst: *mut u8, stride: usize, block: &mut [i16; 16]) {
    use std::arch::aarch64::*;

    // Safety: caller guarantees `dst` points to a valid 4x4 region with `stride`.
    unsafe {
        let b0 = vld1_s16(block.as_ptr());
        let b1 = vld1_s16(block.as_ptr().add(4));
        let b2 = vld1_s16(block.as_ptr().add(8));
        let b3 = vld1_s16(block.as_ptr().add(12));
        *block = [0; 16];

        // Exact 32-bit multiplies for mul_20091 / mul_35468:
        // ((a * 35468) >> 16) == a + ((a * -30068) >> 16) for all i16 a.
        let b0_32 = vmovl_s16(b0);
        let b1_32 = vmovl_s16(b1);
        let b2_32 = vmovl_s16(b2);
        let b3_32 = vmovl_s16(b3);

        let t0 = vaddq_s32(b0_32, b2_32);
        let t1 = vsubq_s32(b0_32, b2_32);
        let m35_b1 = vaddq_s32(vshrq_n_s32(vmull_n_s16(b1, -30068), 16), b1_32);
        let m20_b3 = vaddq_s32(vshrq_n_s32(vmull_n_s16(b3, 20091), 16), b3_32);
        let m20_b1 = vaddq_s32(vshrq_n_s32(vmull_n_s16(b1, 20091), 16), b1_32);
        let m35_b3 = vaddq_s32(vshrq_n_s32(vmull_n_s16(b3, -30068), 16), b3_32);
        let t2 = vsubq_s32(m35_b1, m20_b3);
        let t3 = vaddq_s32(m20_b1, m35_b3);

        // Narrow to i16 (matching C `int16_t tmp[16]`) then transpose 4x4.
        let r0 = vmovn_s32(vaddq_s32(t0, t3));
        let r1 = vmovn_s32(vaddq_s32(t1, t2));
        let r2 = vmovn_s32(vsubq_s32(t1, t2));
        let r3 = vmovn_s32(vsubq_s32(t0, t3));

        // 4x4 transpose of (r0, r1, r2, r3) -> (c0, c1, c2, c3).
        let p01 = vtrn_s16(r0, r1);
        let p23 = vtrn_s16(r2, r3);
        let q0 = vtrn_s32(vreinterpret_s32_s16(p01.0), vreinterpret_s32_s16(p23.0));
        let q1 = vtrn_s32(vreinterpret_s32_s16(p01.1), vreinterpret_s32_s16(p23.1));
        let c0 = vreinterpret_s16_s32(q0.0);
        let c1 = vreinterpret_s16_s32(q1.0);
        let c2 = vreinterpret_s16_s32(q0.1);
        let c3 = vreinterpret_s16_s32(q1.1);

        // Pass 2 on columns (which are now rows).
        let c0_32 = vmovl_s16(c0);
        let c1_32 = vmovl_s16(c1);
        let c2_32 = vmovl_s16(c2);
        let c3_32 = vmovl_s16(c3);

        let u0 = vaddq_s32(c0_32, c2_32);
        let u1 = vsubq_s32(c0_32, c2_32);
        let m35_c1 = vaddq_s32(vshrq_n_s32(vmull_n_s16(c1, -30068), 16), c1_32);
        let m20_c3 = vaddq_s32(vshrq_n_s32(vmull_n_s16(c3, 20091), 16), c3_32);
        let m20_c1 = vaddq_s32(vshrq_n_s32(vmull_n_s16(c1, 20091), 16), c1_32);
        let m35_c3 = vaddq_s32(vshrq_n_s32(vmull_n_s16(c3, -30068), 16), c3_32);
        let u2 = vsubq_s32(m35_c1, m20_c3);
        let u3 = vaddq_s32(m20_c1, m35_c3);

        let four = vdupq_n_s32(4);
        let d0 = vshrn_n_s32(vaddq_s32(vaddq_s32(u0, u3), four), 3);
        let d1 = vshrn_n_s32(vaddq_s32(vaddq_s32(u1, u2), four), 3);
        let d2 = vshrn_n_s32(vaddq_s32(vsubq_s32(u1, u2), four), 3);
        let d3 = vshrn_n_s32(vaddq_s32(vsubq_s32(u0, u3), four), 3);

        // Transpose back so each vector is one output row.
        let t01 = vtrn_s16(d0, d1);
        let t23 = vtrn_s16(d2, d3);
        let f0 = vtrn_s32(vreinterpret_s32_s16(t01.0), vreinterpret_s32_s16(t23.0));
        let f1 = vtrn_s32(vreinterpret_s32_s16(t01.1), vreinterpret_s32_s16(t23.1));
        let out_rows = [
            vreinterpret_s16_s32(f0.0),
            vreinterpret_s16_s32(f1.0),
            vreinterpret_s16_s32(f0.1),
            vreinterpret_s16_s32(f1.1),
        ];

        for (y, &res) in out_rows.iter().enumerate() {
            let p = dst.add(y * stride);
            let mut src4 = [0u8; 8];
            std::ptr::copy_nonoverlapping(p, src4.as_mut_ptr(), 4);
            let src16 = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vld1_u8(src4.as_ptr()))));
            let sum = vqadd_s16(src16, res);
            let clamped = vqmovun_s16(vcombine_s16(sum, sum));
            let mut out8 = [0u8; 8];
            vst1_u8(out8.as_mut_ptr(), clamped);
            std::ptr::copy_nonoverlapping(out8.as_ptr(), p, 4);
        }
    }
}

/// AArch64 NEON bit-exact `vp8_idct_dc_add`.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vp8_idct_dc_add_neon(dst: *mut u8, stride: usize, block: &mut [i16; 16]) {
    use std::arch::aarch64::*;

    unsafe {
        let dc = ((block[0] as i32 + 4) >> 3) as i16;
        block[0] = 0;
        let vdc = vdup_n_s16(dc);
        for y in 0..4 {
            let p = dst.add(y * stride);
            let mut src4 = [0u8; 8];
            std::ptr::copy_nonoverlapping(p, src4.as_mut_ptr(), 4);
            let src16 = vreinterpret_s16_u16(vget_low_u16(vmovl_u8(vld1_u8(src4.as_ptr()))));
            let sum = vqadd_s16(src16, vdc);
            let clamped = vqmovun_s16(vcombine_s16(sum, sum));
            let mut out8 = [0u8; 8];
            vst1_u8(out8.as_mut_ptr(), clamped);
            std::ptr::copy_nonoverlapping(out8.as_ptr(), p, 4);
        }
    }
}

/// x86_64 SSE2 bit-exact `vp8_idct_dc_add`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn vp8_idct_dc_add_sse2(dst: *mut u8, stride: usize, block: &mut [i16; 16]) {
    use std::arch::x86_64::*;

    unsafe {
        let dc = ((block[0] as i32 + 4) >> 3) as i16;
        block[0] = 0;
        let vdc = _mm_set1_epi16(dc);
        let zero = _mm_setzero_si128();
        for y in 0..4 {
            let p = dst.add(y * stride);
            let v32 = (p as *const i32).read_unaligned();
            let px = _mm_unpacklo_epi8(_mm_cvtsi32_si128(v32), zero);
            let sum = _mm_adds_epi16(px, vdc);
            let packed = _mm_packus_epi16(sum, sum);
            (p as *mut i32).write_unaligned(_mm_cvtsi128_si32(packed));
        }
    }
}

/// Dispatched `vp8_idct_add` (NEON on AArch64, scalar elsewhere).
#[inline]
pub fn vp8_idct_add(dst: &mut [u8], dst_off: usize, stride: usize, block: &mut [i16; 16]) {
    debug_assert!(dst_off + 3 * stride + 4 <= dst.len());
    #[cfg(target_arch = "aarch64")]
    {
        // Safety: debug_assert guarantees 4x4 region fits inside `dst`.
        unsafe {
            vp8_idct_add_neon(dst.as_mut_ptr().add(dst_off), stride, block);
        }
        return;
    }
    #[allow(unreachable_code)]
    vp8_idct_add_scalar(dst, dst_off, stride, block);
}

/// Dispatched `vp8_idct_dc_add` (NEON on AArch64, SSE2 on x86_64, scalar fallback).
#[inline]
pub fn vp8_idct_dc_add(dst: &mut [u8], dst_off: usize, stride: usize, block: &mut [i16; 16]) {
    debug_assert!(dst_off + 3 * stride + 4 <= dst.len());
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            vp8_idct_dc_add_neon(dst.as_mut_ptr().add(dst_off), stride, block);
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        unsafe {
            vp8_idct_dc_add_sse2(dst.as_mut_ptr().add(dst_off), stride, block);
        }
        return;
    }
    #[allow(unreachable_code)]
    vp8_idct_dc_add_scalar(dst, dst_off, stride, block);
}

/// `vp8_idct_dc_add4y`: apply DC-only IDCT to four horizontal 4×4 luma blocks.
#[inline]
pub fn vp8_idct_dc_add4y(
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    blocks: &mut [[i16; 16]; 4],
) {
    for (i, blk) in blocks.iter_mut().enumerate() {
        vp8_idct_dc_add(dst, dst_off + i * 4, stride, blk);
    }
}

/// `vp8_idct_dc_add4uv`: apply DC-only IDCT to a 2×2 grid of 4×4 chroma blocks.
#[inline]
pub fn vp8_idct_dc_add4uv(
    dst: &mut [u8],
    dst_off: usize,
    stride: usize,
    blocks: &mut [[i16; 16]; 4],
) {
    vp8_idct_dc_add(dst, dst_off, stride, &mut blocks[0]);
    vp8_idct_dc_add(dst, dst_off + 4, stride, &mut blocks[1]);
    vp8_idct_dc_add(dst, dst_off + 4 * stride, stride, &mut blocks[2]);
    vp8_idct_dc_add(dst, dst_off + 4 * stride + 4, stride, &mut blocks[3]);
}

// ============================================================================
// Intra Prediction (`h264pred.c` + `h264pred_template.c` VP8 configuration)
// ============================================================================

/// Execute VP8 4×4 intra prediction into `buf` at offset `off` with row stride
/// `stride`, using explicit 4-byte `topright` edge.
///
/// Note: callers ensure top (`off - stride`), top-left (`off - stride - 1`),
/// and left (`off - 1 + r*stride`) are in bounds whenever the selected `mode`
/// reads them (guaranteed via the 5×8 `copy_dst` boundary buffer in `vp8.rs`).
pub fn pred4x4(mode: u8, buf: &mut [u8], off: usize, topright: [u8; 4], stride: usize) {
    let t = |x: usize| buf[off - stride + x] as u32;
    let l = |y: usize| buf[off + y * stride - 1] as u32;
    let lt = || buf[off - stride - 1] as u32;
    let tr = |x: usize| topright[x] as u32;

    match mode {
        VERT_PRED => {
            // pred4x4_vertical_vp8_c (smoothed)
            let lt = lt();
            let (t0, t1, t2, t3, t4) = (t(0), t(1), t(2), t(3), tr(0));
            let row = [
                ((lt + 2 * t0 + t1 + 2) >> 2) as u8,
                ((t0 + 2 * t1 + t2 + 2) >> 2) as u8,
                ((t1 + 2 * t2 + t3 + 2) >> 2) as u8,
                ((t2 + 2 * t3 + t4 + 2) >> 2) as u8,
            ];
            for y in 0..4 {
                buf[off + y * stride..off + y * stride + 4].copy_from_slice(&row);
            }
        }
        HOR_PRED => {
            // pred4x4_horizontal_vp8_c (smoothed)
            let lt = lt();
            let (l0, l1, l2, l3) = (l(0), l(1), l(2), l(3));
            let vals = [
                ((lt + 2 * l0 + l1 + 2) >> 2) as u8,
                ((l0 + 2 * l1 + l2 + 2) >> 2) as u8,
                ((l1 + 2 * l2 + l3 + 2) >> 2) as u8,
                ((l2 + 2 * l3 + l3 + 2) >> 2) as u8,
            ];
            for (y, &v) in vals.iter().enumerate() {
                buf[off + y * stride..off + y * stride + 4].fill(v);
            }
        }
        DC_PRED => {
            let dc = ((t(0) + t(1) + t(2) + t(3) + l(0) + l(1) + l(2) + l(3) + 4) >> 3) as u8;
            for y in 0..4 {
                buf[off + y * stride..off + y * stride + 4].fill(dc);
            }
        }
        DIAG_DOWN_LEFT_PRED => {
            let (t0, t1, t2, t3) = (t(0), t(1), t(2), t(3));
            let (t4, t5, t6, t7) = (tr(0), tr(1), tr(2), tr(3));
            let d0 = ((t0 + t2 + 2 * t1 + 2) >> 2) as u8;
            let d1 = ((t1 + t3 + 2 * t2 + 2) >> 2) as u8;
            let d2 = ((t2 + t4 + 2 * t3 + 2) >> 2) as u8;
            let d3 = ((t3 + t5 + 2 * t4 + 2) >> 2) as u8;
            let d4 = ((t4 + t6 + 2 * t5 + 2) >> 2) as u8;
            let d5 = ((t5 + t7 + 2 * t6 + 2) >> 2) as u8;
            let d6 = ((t6 + 3 * t7 + 2) >> 2) as u8;
            let rows = [
                [d0, d1, d2, d3],
                [d1, d2, d3, d4],
                [d2, d3, d4, d5],
                [d3, d4, d5, d6],
            ];
            for (y, r) in rows.iter().enumerate() {
                buf[off + y * stride..off + y * stride + 4].copy_from_slice(r);
            }
        }
        DIAG_DOWN_RIGHT_PRED => {
            let lt = lt();
            let (t0, t1, t2, t3) = (t(0), t(1), t(2), t(3));
            let (l0, l1, l2, l3) = (l(0), l(1), l(2), l(3));
            let dm3 = ((l3 + 2 * l2 + l1 + 2) >> 2) as u8;
            let dm2 = ((l2 + 2 * l1 + l0 + 2) >> 2) as u8;
            let dm1 = ((l1 + 2 * l0 + lt + 2) >> 2) as u8;
            let d0 = ((l0 + 2 * lt + t0 + 2) >> 2) as u8;
            let dp1 = ((lt + 2 * t0 + t1 + 2) >> 2) as u8;
            let dp2 = ((t0 + 2 * t1 + t2 + 2) >> 2) as u8;
            let dp3 = ((t1 + 2 * t2 + t3 + 2) >> 2) as u8;
            let rows = [
                [d0, dp1, dp2, dp3],
                [dm1, d0, dp1, dp2],
                [dm2, dm1, d0, dp1],
                [dm3, dm2, dm1, d0],
            ];
            for (y, r) in rows.iter().enumerate() {
                buf[off + y * stride..off + y * stride + 4].copy_from_slice(r);
            }
        }
        VERT_RIGHT_PRED => {
            let lt = lt();
            let (t0, t1, t2, t3) = (t(0), t(1), t(2), t(3));
            let (l0, l1, l2) = (l(0), l(1), l(2));
            let a0 = ((lt + t0 + 1) >> 1) as u8;
            let a1 = ((t0 + t1 + 1) >> 1) as u8;
            let a2 = ((t1 + t2 + 1) >> 1) as u8;
            let a3 = ((t2 + t3 + 1) >> 1) as u8;
            let b0 = ((l0 + 2 * lt + t0 + 2) >> 2) as u8;
            let b1 = ((lt + 2 * t0 + t1 + 2) >> 2) as u8;
            let b2 = ((t0 + 2 * t1 + t2 + 2) >> 2) as u8;
            let b3 = ((t1 + 2 * t2 + t3 + 2) >> 2) as u8;
            let c0 = ((lt + 2 * l0 + l1 + 2) >> 2) as u8;
            let c1 = ((l0 + 2 * l1 + l2 + 2) >> 2) as u8;
            let rows = [
                [a0, a1, a2, a3],
                [b0, b1, b2, b3],
                [c0, a0, a1, a2],
                [c1, b0, b1, b2],
            ];
            for (y, r) in rows.iter().enumerate() {
                buf[off + y * stride..off + y * stride + 4].copy_from_slice(r);
            }
        }
        HOR_DOWN_PRED => {
            let lt = lt();
            let (t0, t1, t2) = (t(0), t(1), t(2));
            let (l0, l1, l2, l3) = (l(0), l(1), l(2), l(3));
            let r00 = ((lt + l0 + 1) >> 1) as u8;
            let r01 = ((l0 + 2 * lt + t0 + 2) >> 2) as u8;
            let r02 = ((lt + 2 * t0 + t1 + 2) >> 2) as u8;
            let r03 = ((t0 + 2 * t1 + t2 + 2) >> 2) as u8;
            let r10 = ((l0 + l1 + 1) >> 1) as u8;
            let r11 = ((lt + 2 * l0 + l1 + 2) >> 2) as u8;
            let r20 = ((l1 + l2 + 1) >> 1) as u8;
            let r21 = ((l0 + 2 * l1 + l2 + 2) >> 2) as u8;
            let r30 = ((l2 + l3 + 1) >> 1) as u8;
            let r31 = ((l1 + 2 * l2 + l3 + 2) >> 2) as u8;
            let rows = [
                [r00, r01, r02, r03],
                [r10, r11, r00, r01],
                [r20, r21, r10, r11],
                [r30, r31, r20, r21],
            ];
            for (y, r) in rows.iter().enumerate() {
                buf[off + y * stride..off + y * stride + 4].copy_from_slice(r);
            }
        }
        VERT_LEFT_PRED => {
            // pred4x4_vertical_left_vp8_c (differs at (3,2) and (3,3) from H.264)
            let (t0, t1, t2, t3) = (t(0), t(1), t(2), t(3));
            let (t4, t5, t6, t7) = (tr(0), tr(1), tr(2), tr(3));
            let a0 = ((t0 + t1 + 1) >> 1) as u8;
            let a1 = ((t1 + t2 + 1) >> 1) as u8;
            let a2 = ((t2 + t3 + 1) >> 1) as u8;
            let a3 = ((t3 + t4 + 1) >> 1) as u8;
            let b0 = ((t0 + 2 * t1 + t2 + 2) >> 2) as u8;
            let b1 = ((t1 + 2 * t2 + t3 + 2) >> 2) as u8;
            let b2 = ((t2 + 2 * t3 + t4 + 2) >> 2) as u8;
            let b3 = ((t3 + 2 * t4 + t5 + 2) >> 2) as u8;
            let c3 = ((t4 + 2 * t5 + t6 + 2) >> 2) as u8;
            let d3 = ((t5 + 2 * t6 + t7 + 2) >> 2) as u8;
            let rows = [
                [a0, a1, a2, a3],
                [b0, b1, b2, b3],
                [a1, a2, a3, c3],
                [b1, b2, b3, d3],
            ];
            for (y, r) in rows.iter().enumerate() {
                buf[off + y * stride..off + y * stride + 4].copy_from_slice(r);
            }
        }
        HOR_UP_PRED => {
            let (l0, l1, l2, l3) = (l(0), l(1), l(2), l(3));
            let a0 = ((l0 + l1 + 1) >> 1) as u8;
            let b0 = ((l0 + 2 * l1 + l2 + 2) >> 2) as u8;
            let a1 = ((l1 + l2 + 1) >> 1) as u8;
            let b1 = ((l1 + 2 * l2 + l3 + 2) >> 2) as u8;
            let a2 = ((l2 + l3 + 1) >> 1) as u8;
            let b2 = ((l2 + 2 * l3 + l3 + 2) >> 2) as u8;
            let c3 = l3 as u8;
            let rows = [
                [a0, b0, a1, b1],
                [a1, b1, a2, b2],
                [a2, b2, c3, c3],
                [c3, c3, c3, c3],
            ];
            for (y, r) in rows.iter().enumerate() {
                buf[off + y * stride..off + y * stride + 4].copy_from_slice(r);
            }
        }
        TM_VP8_PRED => {
            let tl = buf[off - stride - 1] as i32;
            let top = [
                buf[off - stride] as i32,
                buf[off - stride + 1] as i32,
                buf[off - stride + 2] as i32,
                buf[off - stride + 3] as i32,
            ];
            for y in 0..4 {
                let lv = buf[off + y * stride - 1] as i32 - tl;
                let row = off + y * stride;
                for x in 0..4 {
                    buf[row + x] = clip_u8(top[x] + lv);
                }
            }
        }
        VERT_VP8_PRED => {
            let top = [
                buf[off - stride],
                buf[off - stride + 1],
                buf[off - stride + 2],
                buf[off - stride + 3],
            ];
            for y in 0..4 {
                buf[off + y * stride..off + y * stride + 4].copy_from_slice(&top);
            }
        }
        HOR_VP8_PRED => {
            for y in 0..4 {
                let v = buf[off + y * stride - 1];
                buf[off + y * stride..off + y * stride + 4].fill(v);
            }
        }
        DC_127_PRED => {
            for y in 0..4 {
                buf[off + y * stride..off + y * stride + 4].fill(127);
            }
        }
        DC_129_PRED => {
            for y in 0..4 {
                buf[off + y * stride..off + y * stride + 4].fill(129);
            }
        }
        _ => {
            for y in 0..4 {
                buf[off + y * stride..off + y * stride + 4].fill(128);
            }
        }
    }
}

/// Execute VP8 8×8 chroma intra prediction (`h264pred.c` VP8 table: uses single
/// 8×8 DC `pred8x8_dc_rv40`, `pred8x8_left_dc_rv40`, `pred8x8_top_dc_rv40`,
/// and `pred8x8_tm_vp8`).
pub fn pred8x8(mode: u8, buf: &mut [u8], off: usize, stride: usize) {
    match mode {
        DC_PRED8X8 => {
            let mut sum = 0u32;
            for i in 0..8 {
                sum += buf[off - stride + i] as u32 + buf[off + i * stride - 1] as u32;
            }
            let dc = ((sum + 8) >> 4) as u8;
            for y in 0..8 {
                buf[off + y * stride..off + y * stride + 8].fill(dc);
            }
        }
        LEFT_DC_PRED8X8 => {
            let mut sum = 0u32;
            for i in 0..8 {
                sum += buf[off + i * stride - 1] as u32;
            }
            let dc = ((sum + 4) >> 3) as u8;
            for y in 0..8 {
                buf[off + y * stride..off + y * stride + 8].fill(dc);
            }
        }
        TOP_DC_PRED8X8 => {
            let mut sum = 0u32;
            for i in 0..8 {
                sum += buf[off - stride + i] as u32;
            }
            let dc = ((sum + 4) >> 3) as u8;
            for y in 0..8 {
                buf[off + y * stride..off + y * stride + 8].fill(dc);
            }
        }
        VERT_PRED8X8 => {
            let mut top = [0u8; 8];
            top.copy_from_slice(&buf[off - stride..off - stride + 8]);
            for y in 0..8 {
                buf[off + y * stride..off + y * stride + 8].copy_from_slice(&top);
            }
        }
        HOR_PRED8X8 => {
            for y in 0..8 {
                let v = buf[off + y * stride - 1];
                buf[off + y * stride..off + y * stride + 8].fill(v);
            }
        }
        PLANE_PRED8X8 => {
            // pred8x8_tm_vp8_c
            let tl = buf[off - stride - 1] as i32;
            let mut top = [0i32; 8];
            for x in 0..8 {
                top[x] = buf[off - stride + x] as i32 - tl;
            }
            for y in 0..8 {
                let lv = buf[off + y * stride - 1] as i32;
                let row = off + y * stride;
                for x in 0..8 {
                    buf[row + x] = clip_u8(top[x] + lv);
                }
            }
        }
        DC_127_PRED8X8 => {
            for y in 0..8 {
                buf[off + y * stride..off + y * stride + 8].fill(127);
            }
        }
        DC_129_PRED8X8 => {
            for y in 0..8 {
                buf[off + y * stride..off + y * stride + 8].fill(129);
            }
        }
        _ => {
            // DC_128_PRED8X8
            for y in 0..8 {
                buf[off + y * stride..off + y * stride + 8].fill(128);
            }
        }
    }
}

/// Execute VP8 16×16 luma intra prediction (`h264pred.c` VP8 table).
pub fn pred16x16(mode: u8, buf: &mut [u8], off: usize, stride: usize) {
    match mode {
        DC_PRED8X8 => {
            let mut sum = 0u32;
            for i in 0..16 {
                sum += buf[off - stride + i] as u32 + buf[off + i * stride - 1] as u32;
            }
            let dc = ((sum + 16) >> 5) as u8;
            for y in 0..16 {
                buf[off + y * stride..off + y * stride + 16].fill(dc);
            }
        }
        LEFT_DC_PRED8X8 => {
            let mut sum = 0u32;
            for i in 0..16 {
                sum += buf[off + i * stride - 1] as u32;
            }
            let dc = ((sum + 8) >> 4) as u8;
            for y in 0..16 {
                buf[off + y * stride..off + y * stride + 16].fill(dc);
            }
        }
        TOP_DC_PRED8X8 => {
            let mut sum = 0u32;
            for i in 0..16 {
                sum += buf[off - stride + i] as u32;
            }
            let dc = ((sum + 8) >> 4) as u8;
            for y in 0..16 {
                buf[off + y * stride..off + y * stride + 16].fill(dc);
            }
        }
        VERT_PRED8X8 => {
            let mut top = [0u8; 16];
            top.copy_from_slice(&buf[off - stride..off - stride + 16]);
            for y in 0..16 {
                buf[off + y * stride..off + y * stride + 16].copy_from_slice(&top);
            }
        }
        HOR_PRED8X8 => {
            for y in 0..16 {
                let v = buf[off + y * stride - 1];
                buf[off + y * stride..off + y * stride + 16].fill(v);
            }
        }
        PLANE_PRED8X8 => {
            #[cfg(target_arch = "aarch64")]
            {
                // Safety: callers guarantee valid top, top-left, left, and 16x16 dst.
                unsafe {
                    pred16x16_tm_neon(buf.as_mut_ptr().add(off), stride);
                }
                return;
            }
            #[allow(unreachable_code)]
            pred16x16_tm_scalar(buf, off, stride);
        }
        DC_127_PRED8X8 => {
            for y in 0..16 {
                buf[off + y * stride..off + y * stride + 16].fill(127);
            }
        }
        DC_129_PRED8X8 => {
            for y in 0..16 {
                buf[off + y * stride..off + y * stride + 16].fill(129);
            }
        }
        _ => {
            for y in 0..16 {
                buf[off + y * stride..off + y * stride + 16].fill(128);
            }
        }
    }
}

fn pred16x16_tm_scalar(buf: &mut [u8], off: usize, stride: usize) {
    let tl = buf[off - stride - 1] as i32;
    let mut top = [0i32; 16];
    for x in 0..16 {
        top[x] = buf[off - stride + x] as i32 - tl;
    }
    for y in 0..16 {
        let lv = buf[off + y * stride - 1] as i32;
        let row = off + y * stride;
        for x in 0..16 {
            buf[row + x] = clip_u8(top[x] + lv);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pred16x16_tm_neon(dst: *mut u8, stride: usize) {
    use std::arch::aarch64::*;

    unsafe {
        let top_u8 = vld1q_u8(dst.sub(stride));
        let tl = vdupq_n_s16(*dst.sub(stride + 1) as i16);
        let top_lo = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(top_u8))), tl);
        let top_hi = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(top_u8))), tl);
        for y in 0..16 {
            let row = dst.add(y * stride);
            let lv = vdupq_n_s16(*row.sub(1) as i16);
            let lo = vqmovun_s16(vaddq_s16(top_lo, lv));
            let hi = vqmovun_s16(vaddq_s16(top_hi, lv));
            vst1q_u8(row, vcombine_u8(lo, hi));
        }
    }
}

// ============================================================================
// Emulated Edge Motion Compensation (`videodsp_template.c`)
// ============================================================================

/// `ff_emulated_edge_mc_8` — copies a `(block_w x block_h)` region centered at
/// `(src_x, src_y)` from a `(w x h)` plane into `buf` (with `buf_linesize`),
/// clamping out-of-bounds coordinates to the nearest valid edge pixel.
#[allow(clippy::too_many_arguments)]
pub fn emulated_edge_mc_8(
    buf: &mut [u8],
    buf_linesize: usize,
    src: &[u8],
    src_linesize: usize,
    block_w: usize,
    block_h: usize,
    src_x: i32,
    src_y: i32,
    w: usize,
    h: usize,
) {
    if w == 0 || h == 0 {
        return;
    }
    let w_i = w as i32;
    let h_i = h as i32;
    for y in 0..block_h {
        let sy = (src_y + y as i32).clamp(0, h_i - 1) as usize;
        let srow = &src[sy * src_linesize..sy * src_linesize + w];
        let drow = &mut buf[y * buf_linesize..y * buf_linesize + block_w];
        let start_x = (-src_x).clamp(0, block_w as i32) as usize;
        let end_x = (w_i - src_x).clamp(0, block_w as i32) as usize;

        if start_x < end_x {
            let sx = (src_x + start_x as i32) as usize;
            let len = end_x - start_x;
            drow[start_x..end_x].copy_from_slice(&srow[sx..sx + len]);
            if start_x > 0 {
                let left_val = drow[start_x];
                drow[..start_x].fill(left_val);
            }
            if end_x < block_w {
                let right_val = drow[end_x - 1];
                drow[end_x..block_w].fill(right_val);
            }
        } else {
            let val = if src_x >= w_i { srow[w - 1] } else { srow[0] };
            drow.fill(val);
        }
    }
}

// ============================================================================
// Motion Compensation: 6-tap / 4-tap Epel & Bilinear (`vp8dsp.c`)
// ============================================================================

#[inline(always)]
fn filter_6tap_scalar(s: [u8; 6], f: &[i32; 6]) -> u8 {
    let v = f[2] * s[2] as i32 - f[1] * s[1] as i32 + f[0] * s[0] as i32 + f[3] * s[3] as i32
        - f[4] * s[4] as i32
        + f[5] * s[5] as i32
        + 64;
    clip_u8(v >> 7)
}

#[inline(always)]
fn filter_4tap_scalar(s: [u8; 4], f: &[i32; 6]) -> u8 {
    let v = f[2] * s[1] as i32 - f[1] * s[0] as i32 + f[3] * s[2] as i32 - f[4] * s[3] as i32 + 64;
    clip_u8(v >> 7)
}

/// Scalar 1D horizontal 6-tap or 4-tap filter over `w x h`.
#[allow(clippy::too_many_arguments)]
pub fn put_vp8_epel_h_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: usize,
    taps: usize,
) {
    let f = &SUBPEL_FILTERS[mx - 1];
    for y in 0..h {
        let srow = src_off + y * src_stride;
        let drow = dst_off + y * dst_stride;
        if taps == 6 {
            for x in 0..w {
                let p = srow + x;
                dst[drow + x] = filter_6tap_scalar(
                    [
                        src[p - 2],
                        src[p - 1],
                        src[p],
                        src[p + 1],
                        src[p + 2],
                        src[p + 3],
                    ],
                    f,
                );
            }
        } else {
            for x in 0..w {
                let p = srow + x;
                dst[drow + x] = filter_4tap_scalar([src[p - 1], src[p], src[p + 1], src[p + 2]], f);
            }
        }
    }
}

/// Scalar 1D vertical 6-tap or 4-tap filter over `w x h`.
#[allow(clippy::too_many_arguments)]
pub fn put_vp8_epel_v_scalar(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    my: usize,
    taps: usize,
) {
    let f = &SUBPEL_FILTERS[my - 1];
    for y in 0..h {
        let srow = src_off + y * src_stride;
        let drow = dst_off + y * dst_stride;
        if taps == 6 {
            for x in 0..w {
                let p = srow + x;
                dst[drow + x] = filter_6tap_scalar(
                    [
                        src[p - 2 * src_stride],
                        src[p - src_stride],
                        src[p],
                        src[p + src_stride],
                        src[p + 2 * src_stride],
                        src[p + 3 * src_stride],
                    ],
                    f,
                );
            }
        } else {
            for x in 0..w {
                let p = srow + x;
                dst[drow + x] = filter_4tap_scalar(
                    [
                        src[p - src_stride],
                        src[p],
                        src[p + src_stride],
                        src[p + 2 * src_stride],
                    ],
                    f,
                );
            }
        }
    }
}

/// AArch64 NEON 8-pixel-wide 6-tap filter helper (`f[0]*s0 - f[1]*s1 + f[2]*s2 + f[3]*s3 - f[4]*s4 + f[5]*s5 + 64 >> 7`),
/// computed in 32-bit exact integer math (zero intermediate overflow).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn neon_6tap_8px(
    s0: std::arch::aarch64::uint8x8_t,
    s1: std::arch::aarch64::uint8x8_t,
    s2: std::arch::aarch64::uint8x8_t,
    s3: std::arch::aarch64::uint8x8_t,
    s4: std::arch::aarch64::uint8x8_t,
    s5: std::arch::aarch64::uint8x8_t,
    f: &[i32; 6],
) -> std::arch::aarch64::uint8x8_t {
    use std::arch::aarch64::*;

    let mut pos = vmull_u8(s2, vdup_n_u8(f[2] as u8));
    pos = vmlal_u8(pos, s3, vdup_n_u8(f[3] as u8));
    pos = vmlal_u8(pos, s0, vdup_n_u8(f[0] as u8));
    pos = vmlal_u8(pos, s5, vdup_n_u8(f[5] as u8));

    let mut neg = vmull_u8(s1, vdup_n_u8(f[1] as u8));
    neg = vmlal_u8(neg, s4, vdup_n_u8(f[4] as u8));

    let c64 = vdupq_n_s32(64);
    let lo = vaddq_s32(
        vsubq_s32(
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(pos))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(neg))),
        ),
        c64,
    );
    let hi = vaddq_s32(
        vsubq_s32(
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(pos))),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(neg))),
        ),
        c64,
    );
    let s16 = vcombine_s16(
        vqmovn_s32(vshrq_n_s32(lo, 7)),
        vqmovn_s32(vshrq_n_s32(hi, 7)),
    );
    vqmovun_s16(s16)
}

/// AArch64 NEON 8-pixel-wide 4-tap filter helper.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn neon_4tap_8px(
    s1: std::arch::aarch64::uint8x8_t,
    s2: std::arch::aarch64::uint8x8_t,
    s3: std::arch::aarch64::uint8x8_t,
    s4: std::arch::aarch64::uint8x8_t,
    f: &[i32; 6],
) -> std::arch::aarch64::uint8x8_t {
    use std::arch::aarch64::*;

    let mut pos = vmull_u8(s2, vdup_n_u8(f[2] as u8));
    pos = vmlal_u8(pos, s3, vdup_n_u8(f[3] as u8));

    let mut neg = vmull_u8(s1, vdup_n_u8(f[1] as u8));
    neg = vmlal_u8(neg, s4, vdup_n_u8(f[4] as u8));

    let c64 = vdupq_n_s32(64);
    let lo = vaddq_s32(
        vsubq_s32(
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(pos))),
            vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(neg))),
        ),
        c64,
    );
    let hi = vaddq_s32(
        vsubq_s32(
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(pos))),
            vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(neg))),
        ),
        c64,
    );
    let s16 = vcombine_s16(
        vqmovn_s32(vshrq_n_s32(lo, 7)),
        vqmovn_s32(vshrq_n_s32(hi, 7)),
    );
    vqmovun_s16(s16)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn put_vp8_epel_h_neon(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: usize,
    taps: usize,
) {
    use std::arch::aarch64::*;
    let f = &SUBPEL_FILTERS[mx - 1];
    unsafe {
        for y in 0..h {
            let srow = src.add(y * src_stride);
            let drow = dst.add(y * dst_stride);
            let mut x = 0;
            while x + 8 <= w {
                let p = srow.add(x);
                let out = if taps == 6 {
                    neon_6tap_8px(
                        vld1_u8(p.sub(2)),
                        vld1_u8(p.sub(1)),
                        vld1_u8(p),
                        vld1_u8(p.add(1)),
                        vld1_u8(p.add(2)),
                        vld1_u8(p.add(3)),
                        f,
                    )
                } else {
                    neon_4tap_8px(
                        vld1_u8(p.sub(1)),
                        vld1_u8(p),
                        vld1_u8(p.add(1)),
                        vld1_u8(p.add(2)),
                        f,
                    )
                };
                vst1_u8(drow.add(x), out);
                x += 8;
            }
            while x < w {
                let p = srow.add(x);
                let px = if taps == 6 {
                    filter_6tap_scalar(
                        [*p.sub(2), *p.sub(1), *p, *p.add(1), *p.add(2), *p.add(3)],
                        f,
                    )
                } else {
                    filter_4tap_scalar([*p.sub(1), *p, *p.add(1), *p.add(2)], f)
                };
                *drow.add(x) = px;
                x += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn put_vp8_epel_v_neon(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    w: usize,
    h: usize,
    my: usize,
    taps: usize,
) {
    use std::arch::aarch64::*;
    let f = &SUBPEL_FILTERS[my - 1];
    unsafe {
        for y in 0..h {
            let srow = src.add(y * src_stride);
            let drow = dst.add(y * dst_stride);
            let mut x = 0;
            while x + 8 <= w {
                let p = srow.add(x);
                let out = if taps == 6 {
                    neon_6tap_8px(
                        vld1_u8(p.sub(2 * src_stride)),
                        vld1_u8(p.sub(src_stride)),
                        vld1_u8(p),
                        vld1_u8(p.add(src_stride)),
                        vld1_u8(p.add(2 * src_stride)),
                        vld1_u8(p.add(3 * src_stride)),
                        f,
                    )
                } else {
                    neon_4tap_8px(
                        vld1_u8(p.sub(src_stride)),
                        vld1_u8(p),
                        vld1_u8(p.add(src_stride)),
                        vld1_u8(p.add(2 * src_stride)),
                        f,
                    )
                };
                vst1_u8(drow.add(x), out);
                x += 8;
            }
            while x < w {
                let p = srow.add(x);
                let px = if taps == 6 {
                    filter_6tap_scalar(
                        [
                            *p.sub(2 * src_stride),
                            *p.sub(src_stride),
                            *p,
                            *p.add(src_stride),
                            *p.add(2 * src_stride),
                            *p.add(3 * src_stride),
                        ],
                        f,
                    )
                } else {
                    filter_4tap_scalar(
                        [
                            *p.sub(src_stride),
                            *p,
                            *p.add(src_stride),
                            *p.add(2 * src_stride),
                        ],
                        f,
                    )
                };
                *drow.add(x) = px;
                x += 1;
            }
        }
    }
}

/// x86_64 SSE2 8-pixel-wide 6-tap / 4-tap filter helper.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[inline]
unsafe fn sse2_6tap_8px(
    s0: std::arch::x86_64::__m128i,
    s1: std::arch::x86_64::__m128i,
    s2: std::arch::x86_64::__m128i,
    s3: std::arch::x86_64::__m128i,
    s4: std::arch::x86_64::__m128i,
    s5: std::arch::x86_64::__m128i,
    f: &[i32; 6],
) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;

    let z = _mm_setzero_si128();
    let p0 = _mm_mullo_epi16(_mm_unpacklo_epi8(s0, z), _mm_set1_epi16(f[0] as i16));
    let p1 = _mm_mullo_epi16(_mm_unpacklo_epi8(s1, z), _mm_set1_epi16(f[1] as i16));
    let p2 = _mm_mullo_epi16(_mm_unpacklo_epi8(s2, z), _mm_set1_epi16(f[2] as i16));
    let p3 = _mm_mullo_epi16(_mm_unpacklo_epi8(s3, z), _mm_set1_epi16(f[3] as i16));
    let p4 = _mm_mullo_epi16(_mm_unpacklo_epi8(s4, z), _mm_set1_epi16(f[4] as i16));
    let p5 = _mm_mullo_epi16(_mm_unpacklo_epi8(s5, z), _mm_set1_epi16(f[5] as i16));

    // Accumulate in i32 (lo 4 lanes, hi 4 lanes) to avoid i16 overflow (> 32767).
    let pos_lo = _mm_add_epi32(
        _mm_add_epi32(_mm_unpacklo_epi16(p2, z), _mm_unpacklo_epi16(p3, z)),
        _mm_add_epi32(_mm_unpacklo_epi16(p0, z), _mm_unpacklo_epi16(p5, z)),
    );
    let neg_lo = _mm_add_epi32(_mm_unpacklo_epi16(p1, z), _mm_unpacklo_epi16(p4, z));
    let pos_hi = _mm_add_epi32(
        _mm_add_epi32(_mm_unpackhi_epi16(p2, z), _mm_unpackhi_epi16(p3, z)),
        _mm_add_epi32(_mm_unpackhi_epi16(p0, z), _mm_unpackhi_epi16(p5, z)),
    );
    let neg_hi = _mm_add_epi32(_mm_unpackhi_epi16(p1, z), _mm_unpackhi_epi16(p4, z));

    let c64 = _mm_set1_epi32(64);
    let res_lo = _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(pos_lo, neg_lo), c64), 7);
    let res_hi = _mm_srai_epi32(_mm_add_epi32(_mm_sub_epi32(pos_hi, neg_hi), c64), 7);
    let s16 = _mm_packs_epi32(res_lo, res_hi);
    _mm_packus_epi16(s16, s16)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[allow(clippy::too_many_arguments)]
unsafe fn put_vp8_epel_h_sse2(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: usize,
    taps: usize,
) {
    use std::arch::x86_64::*;
    let f = &SUBPEL_FILTERS[mx - 1];
    let z = _mm_setzero_si128();
    unsafe {
        for y in 0..h {
            let srow = src.add(y * src_stride);
            let drow = dst.add(y * dst_stride);
            let mut x = 0;
            while x + 8 <= w {
                let p = srow.add(x);
                let out = if taps == 6 {
                    sse2_6tap_8px(
                        _mm_loadl_epi64(p.sub(2) as *const __m128i),
                        _mm_loadl_epi64(p.sub(1) as *const __m128i),
                        _mm_loadl_epi64(p as *const __m128i),
                        _mm_loadl_epi64(p.add(1) as *const __m128i),
                        _mm_loadl_epi64(p.add(2) as *const __m128i),
                        _mm_loadl_epi64(p.add(3) as *const __m128i),
                        f,
                    )
                } else {
                    sse2_6tap_8px(
                        z,
                        _mm_loadl_epi64(p.sub(1) as *const __m128i),
                        _mm_loadl_epi64(p as *const __m128i),
                        _mm_loadl_epi64(p.add(1) as *const __m128i),
                        _mm_loadl_epi64(p.add(2) as *const __m128i),
                        z,
                        &[0, f[1], f[2], f[3], f[4], 0],
                    )
                };
                _mm_storel_epi64(drow.add(x) as *mut __m128i, out);
                x += 8;
            }
            while x < w {
                let p = srow.add(x);
                *drow.add(x) = if taps == 6 {
                    filter_6tap_scalar(
                        [*p.sub(2), *p.sub(1), *p, *p.add(1), *p.add(2), *p.add(3)],
                        f,
                    )
                } else {
                    filter_4tap_scalar([*p.sub(1), *p, *p.add(1), *p.add(2)], f)
                };
                x += 1;
            }
        }
    }
}

/// Dispatched 1D horizontal epel filter.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn put_vp8_epel_h(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: usize,
    taps: usize,
) {
    #[cfg(target_arch = "aarch64")]
    if w >= 8 {
        unsafe {
            put_vp8_epel_h_neon(
                dst.as_mut_ptr().add(dst_off),
                dst_stride,
                src.as_ptr().add(src_off),
                src_stride,
                w,
                h,
                mx,
                taps,
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if w >= 8 {
        unsafe {
            put_vp8_epel_h_sse2(
                dst.as_mut_ptr().add(dst_off),
                dst_stride,
                src.as_ptr().add(src_off),
                src_stride,
                w,
                h,
                mx,
                taps,
            );
        }
        return;
    }
    put_vp8_epel_h_scalar(
        dst, dst_off, dst_stride, src, src_off, src_stride, w, h, mx, taps,
    );
}

/// Dispatched 1D vertical epel filter.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn put_vp8_epel_v(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    my: usize,
    taps: usize,
) {
    #[cfg(target_arch = "aarch64")]
    if w >= 8 {
        unsafe {
            put_vp8_epel_v_neon(
                dst.as_mut_ptr().add(dst_off),
                dst_stride,
                src.as_ptr().add(src_off),
                src_stride,
                w,
                h,
                my,
                taps,
            );
        }
        return;
    }
    put_vp8_epel_v_scalar(
        dst, dst_off, dst_stride, src, src_off, src_stride, w, h, my, taps,
    );
}

/// Dispatched VP8 motion compensation (copy, epel 6-tap/4-tap, or bilinear for
/// profiles 1–3).
#[allow(clippy::too_many_arguments)]
pub fn put_vp8_mc(
    dst: &mut [u8],
    dst_off: usize,
    dst_stride: usize,
    src: &[u8],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: usize,
    my: usize,
    bilinear: bool,
) {
    if mx == 0 && my == 0 {
        for y in 0..h {
            let s = src_off + y * src_stride;
            let d = dst_off + y * dst_stride;
            dst[d..d + w].copy_from_slice(&src[s..s + w]);
        }
        return;
    }

    if bilinear {
        if my == 0 {
            let a = (8 - mx) as u32;
            let b = mx as u32;
            for y in 0..h {
                let s = src_off + y * src_stride;
                let d = dst_off + y * dst_stride;
                for x in 0..w {
                    dst[d + x] =
                        ((a * src[s + x] as u32 + b * src[s + x + 1] as u32 + 4) >> 3) as u8;
                }
            }
        } else if mx == 0 {
            let c = (8 - my) as u32;
            let d_wt = my as u32;
            for y in 0..h {
                let s = src_off + y * src_stride;
                let d = dst_off + y * dst_stride;
                for x in 0..w {
                    dst[d + x] =
                        ((c * src[s + x] as u32 + d_wt * src[s + x + src_stride] as u32 + 4) >> 3)
                            as u8;
                }
            }
        } else {
            let a = (8 - mx) as u32;
            let b = mx as u32;
            let c = (8 - my) as u32;
            let d_wt = my as u32;
            let mut tmp = [0u8; 17 * 16];
            for y in 0..=h {
                let s = src_off + y * src_stride;
                let t = y * w;
                for x in 0..w {
                    tmp[t + x] =
                        ((a * src[s + x] as u32 + b * src[s + x + 1] as u32 + 4) >> 3) as u8;
                }
            }
            for y in 0..h {
                let t = y * w;
                let d = dst_off + y * dst_stride;
                for x in 0..w {
                    dst[d + x] =
                        ((c * tmp[t + x] as u32 + d_wt * tmp[t + x + w] as u32 + 4) >> 3) as u8;
                }
            }
        }
        return;
    }

    // Epel 6-tap / 4-tap (`SUBPEL_IDX[0][m]` == 1 -> 4-tap, 2 -> 6-tap).
    // Note: width 16 always uses 6-tap in `ff_vp78dsp_init` because for luma
    // `mx = (mv.x * 2) & 7` is always even (0, 2, 4, 6 -> `subpel_idx == 0 or 2`).
    let htaps = if SUBPEL_IDX[0][mx] == 1 { 4 } else { 6 };
    let vtaps = if SUBPEL_IDX[0][my] == 1 { 4 } else { 6 };

    if my == 0 {
        put_vp8_epel_h(
            dst, dst_off, dst_stride, src, src_off, src_stride, w, h, mx, htaps,
        );
    } else if mx == 0 {
        put_vp8_epel_v(
            dst, dst_off, dst_stride, src, src_off, src_stride, w, h, my, vtaps,
        );
    } else {
        let top_extra = if vtaps == 4 { 1 } else { 2 };
        let tmp_h = h + vtaps - 1;
        let mut tmp = [0u8; (16 + 5) * 16];
        put_vp8_epel_h(
            &mut tmp,
            0,
            w,
            src,
            src_off - top_extra * src_stride,
            src_stride,
            w,
            tmp_h,
            mx,
            htaps,
        );
        put_vp8_epel_v(
            dst,
            dst_off,
            dst_stride,
            &tmp,
            top_extra * w,
            w,
            w,
            h,
            my,
            vtaps,
        );
    }
}

// ============================================================================
// Loop Filters: Normal & Simple (`vp8dsp.c`)
// ============================================================================

#[inline(always)]
fn vp8_simple_limit_edge(p1: i32, p0: i32, q0: i32, q1: i32, flim: i32) -> bool {
    2 * (p0 - q0).abs() + ((p1 - q1).abs() >> 1) <= flim
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn vp8_normal_limit_edge(
    p3: i32,
    p2: i32,
    p1: i32,
    p0: i32,
    q0: i32,
    q1: i32,
    q2: i32,
    q3: i32,
    flim_e: i32,
    flim_i: i32,
) -> bool {
    vp8_simple_limit_edge(p1, p0, q0, q1, flim_e)
        && (p3 - p2).abs() <= flim_i
        && (p2 - p1).abs() <= flim_i
        && (p1 - p0).abs() <= flim_i
        && (q3 - q2).abs() <= flim_i
        && (q2 - q1).abs() <= flim_i
        && (q1 - q0).abs() <= flim_i
}

#[inline(always)]
fn vp8_hev(p1: i32, p0: i32, q0: i32, q1: i32, thresh: i32) -> bool {
    (p1 - p0).abs() > thresh || (q1 - q0).abs() > thresh
}

#[inline(always)]
fn vp8_filter_common_px(p1: &mut u8, p0: &mut u8, q0: &mut u8, q1: &mut u8, is4tap: bool) {
    let vp1 = *p1 as i32;
    let vp0 = *p0 as i32;
    let vq0 = *q0 as i32;
    let vq1 = *q1 as i32;
    let mut a = 3 * (vq0 - vp0);
    if is4tap {
        a += clip_i8(vp1 - vq1);
    }
    a = clip_i8(a);
    let f1 = (a + 4).min(127) >> 3;
    let f2 = (a + 3).min(127) >> 3;
    *p0 = clip_u8(vp0 + f2);
    *q0 = clip_u8(vq0 - f1);
    if !is4tap {
        let a2 = (f1 + 1) >> 1;
        *p1 = clip_u8(vp1 + a2);
        *q1 = clip_u8(vq1 - a2);
    }
}

#[inline(always)]
fn vp8_filter_mbedge_px(
    p2: &mut u8,
    p1: &mut u8,
    p0: &mut u8,
    q0: &mut u8,
    q1: &mut u8,
    q2: &mut u8,
) {
    let vp2 = *p2 as i32;
    let vp1 = *p1 as i32;
    let vp0 = *p0 as i32;
    let vq0 = *q0 as i32;
    let vq1 = *q1 as i32;
    let vq2 = *q2 as i32;
    let w = clip_i8(clip_i8(vp1 - vq1) + 3 * (vq0 - vp0));
    let a0 = (27 * w + 63) >> 7;
    let a1 = (18 * w + 63) >> 7;
    let a2 = (9 * w + 63) >> 7;
    *p2 = clip_u8(vp2 + a2);
    *p1 = clip_u8(vp1 + a1);
    *p0 = clip_u8(vp0 + a0);
    *q0 = clip_u8(vq0 - a0);
    *q1 = clip_u8(vq1 - a1);
    *q2 = clip_u8(vq2 - a2);
}

#[inline]
fn filter_edge_scalar(
    buf: &mut [u8],
    pos: usize,
    step: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
    is_inner: bool,
) {
    let p3 = buf[pos - 4 * step] as i32;
    let mut p2 = buf[pos - 3 * step];
    let mut p1 = buf[pos - 2 * step];
    let mut p0 = buf[pos - step];
    let mut q0 = buf[pos];
    let mut q1 = buf[pos + step];
    let mut q2 = buf[pos + 2 * step];
    let q3 = buf[pos + 3 * step] as i32;

    if vp8_normal_limit_edge(
        p3, p2 as i32, p1 as i32, p0 as i32, q0 as i32, q1 as i32, q2 as i32, q3, flim_e, flim_i,
    ) {
        let hv = vp8_hev(p1 as i32, p0 as i32, q0 as i32, q1 as i32, hev_thresh);
        if is_inner {
            vp8_filter_common_px(&mut p1, &mut p0, &mut q0, &mut q1, hv);
            buf[pos - 2 * step] = p1;
            buf[pos - step] = p0;
            buf[pos] = q0;
            buf[pos + step] = q1;
        } else if hv {
            vp8_filter_common_px(&mut p1, &mut p0, &mut q0, &mut q1, true);
            buf[pos - step] = p0;
            buf[pos] = q0;
        } else {
            vp8_filter_mbedge_px(&mut p2, &mut p1, &mut p0, &mut q0, &mut q1, &mut q2);
            buf[pos - 3 * step] = p2;
            buf[pos - 2 * step] = p1;
            buf[pos - step] = p0;
            buf[pos] = q0;
            buf[pos + step] = q1;
            buf[pos + 2 * step] = q2;
        }
    }
}

/// Scalar vertical normal loop filter across `size` columns (8 or 16).
#[allow(clippy::too_many_arguments)]
pub fn vp8_v_loop_filter_scalar(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    size: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
    is_inner: bool,
) {
    for i in 0..size {
        filter_edge_scalar(buf, off + i, stride, flim_e, flim_i, hev_thresh, is_inner);
    }
}

/// Scalar horizontal normal loop filter across `size` rows (8 or 16).
#[allow(clippy::too_many_arguments)]
pub fn vp8_h_loop_filter_scalar(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    size: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
    is_inner: bool,
) {
    for i in 0..size {
        filter_edge_scalar(
            buf,
            off + i * stride,
            1,
            flim_e,
            flim_i,
            hev_thresh,
            is_inner,
        );
    }
}

/// AArch64 NEON 16-lane vertical simple loop filter (`vp8_v_loop_filter_simple`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vp8_v_loop_filter_simple_neon(dst: *mut u8, stride: usize, flim: i32) {
    use std::arch::aarch64::*;

    unsafe {
        let p1 = vld1q_u8(dst.sub(2 * stride));
        let p0 = vld1q_u8(dst.sub(stride));
        let q0 = vld1q_u8(dst);
        let q1 = vld1q_u8(dst.add(stride));

        // Mask: 2 * |p0 - q0| + (|p1 - q1| >> 1) <= flim.
        let abs_p0q0 = vabdq_u8(p0, q0);
        let abs_p1q1 = vabdq_u8(p1, q1);
        let flim_16 = vdupq_n_u16(flim as u16);

        let lhs_lo = vaddq_u16(
            vshlq_n_u16(vmovl_u8(vget_low_u8(abs_p0q0)), 1),
            vshrq_n_u16(vmovl_u8(vget_low_u8(abs_p1q1)), 1),
        );
        let lhs_hi = vaddq_u16(
            vshlq_n_u16(vmovl_u8(vget_high_u8(abs_p0q0)), 1),
            vshrq_n_u16(vmovl_u8(vget_high_u8(abs_p1q1)), 1),
        );
        let mask = vcombine_u8(
            vmovn_u16(vcleq_u16(lhs_lo, flim_16)),
            vmovn_u16(vcleq_u16(lhs_hi, flim_16)),
        );

        // Compute `a = clip_i8(clip_i8(p1 - q1) + 3*(q0 - p0))` in i16.
        let p1_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p1)));
        let p0_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p0)));
        let q0_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q0)));
        let q1_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q1)));

        let p1_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(p1)));
        let p0_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(p0)));
        let q0_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q0)));
        let q1_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q1)));

        let min8 = vdupq_n_s16(-128);
        let max8 = vdupq_n_s16(127);
        let c3 = vdupq_n_s16(3);
        let c4 = vdupq_n_s16(4);

        let d1_lo = vminq_s16(vmaxq_s16(vsubq_s16(p1_lo, q1_lo), min8), max8);
        let a_lo = vminq_s16(
            vmaxq_s16(vmlaq_s16(d1_lo, vsubq_s16(q0_lo, p0_lo), c3), min8),
            max8,
        );
        let f1_lo = vshrq_n_s16(vminq_s16(vaddq_s16(a_lo, c4), max8), 3);
        let f2_lo = vshrq_n_s16(vminq_s16(vaddq_s16(a_lo, c3), max8), 3);

        let d1_hi = vminq_s16(vmaxq_s16(vsubq_s16(p1_hi, q1_hi), min8), max8);
        let a_hi = vminq_s16(
            vmaxq_s16(vmlaq_s16(d1_hi, vsubq_s16(q0_hi, p0_hi), c3), min8),
            max8,
        );
        let f1_hi = vshrq_n_s16(vminq_s16(vaddq_s16(a_hi, c4), max8), 3);
        let f2_hi = vshrq_n_s16(vminq_s16(vaddq_s16(a_hi, c3), max8), 3);

        let new_p0 = vcombine_u8(
            vqmovun_s16(vaddq_s16(p0_lo, f2_lo)),
            vqmovun_s16(vaddq_s16(p0_hi, f2_hi)),
        );
        let new_q0 = vcombine_u8(
            vqmovun_s16(vsubq_s16(q0_lo, f1_lo)),
            vqmovun_s16(vsubq_s16(q0_hi, f1_hi)),
        );

        vst1q_u8(dst.sub(stride), vbslq_u8(mask, new_p0, p0));
        vst1q_u8(dst, vbslq_u8(mask, new_q0, q0));
    }
}

/// AArch64 NEON 16-lane vertical normal loop filter (MB edge and inner edge).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vp8_v_loop_filter16_neon(
    dst: *mut u8,
    stride: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
    is_inner: bool,
) {
    use std::arch::aarch64::*;

    unsafe {
        let p3 = vld1q_u8(dst.sub(4 * stride));
        let p2 = vld1q_u8(dst.sub(3 * stride));
        let p1 = vld1q_u8(dst.sub(2 * stride));
        let p0 = vld1q_u8(dst.sub(stride));
        let q0 = vld1q_u8(dst);
        let q1 = vld1q_u8(dst.add(stride));
        let q2 = vld1q_u8(dst.add(2 * stride));
        let q3 = vld1q_u8(dst.add(3 * stride));

        let vi = vdupq_n_u8(flim_i as u8);
        let mut mask = vcleq_u8(vabdq_u8(p3, p2), vi);
        mask = vandq_u8(mask, vcleq_u8(vabdq_u8(p2, p1), vi));
        mask = vandq_u8(mask, vcleq_u8(vabdq_u8(p1, p0), vi));
        mask = vandq_u8(mask, vcleq_u8(vabdq_u8(q3, q2), vi));
        mask = vandq_u8(mask, vcleq_u8(vabdq_u8(q2, q1), vi));
        mask = vandq_u8(mask, vcleq_u8(vabdq_u8(q1, q0), vi));

        let abs_p0q0 = vabdq_u8(p0, q0);
        let abs_p1q1 = vabdq_u8(p1, q1);
        let fe16 = vdupq_n_u16(flim_e as u16);
        let lhs_lo = vaddq_u16(
            vshlq_n_u16(vmovl_u8(vget_low_u8(abs_p0q0)), 1),
            vshrq_n_u16(vmovl_u8(vget_low_u8(abs_p1q1)), 1),
        );
        let lhs_hi = vaddq_u16(
            vshlq_n_u16(vmovl_u8(vget_high_u8(abs_p0q0)), 1),
            vshrq_n_u16(vmovl_u8(vget_high_u8(abs_p1q1)), 1),
        );
        let e_mask = vcombine_u8(
            vmovn_u16(vcleq_u16(lhs_lo, fe16)),
            vmovn_u16(vcleq_u16(lhs_hi, fe16)),
        );
        mask = vandq_u8(mask, e_mask);

        // Quick exit when all 16 edges skip filtering (very common!).
        if vmaxvq_u8(mask) == 0 {
            return;
        }

        let vhev = vdupq_n_u8(hev_thresh as u8);
        let hev_mask = vorrq_u8(
            vcgtq_u8(vabdq_u8(p1, p0), vhev),
            vcgtq_u8(vabdq_u8(q1, q0), vhev),
        );

        let p2_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p2)));
        let p1_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p1)));
        let p0_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(p0)));
        let q0_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q0)));
        let q1_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q1)));
        let q2_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q2)));

        let p2_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(p2)));
        let p1_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(p1)));
        let p0_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(p0)));
        let q0_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q0)));
        let q1_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q1)));
        let q2_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q2)));

        let min8 = vdupq_n_s16(-128);
        let max8 = vdupq_n_s16(127);
        let c1 = vdupq_n_s16(1);
        let c3 = vdupq_n_s16(3);
        let c4 = vdupq_n_s16(4);

        let d0_lo = vmulq_s16(vsubq_s16(q0_lo, p0_lo), c3);
        let d0_hi = vmulq_s16(vsubq_s16(q0_hi, p0_hi), c3);
        let d1_lo = vminq_s16(vmaxq_s16(vsubq_s16(p1_lo, q1_lo), min8), max8);
        let d1_hi = vminq_s16(vmaxq_s16(vsubq_s16(p1_hi, q1_hi), min8), max8);

        let w4_lo = vminq_s16(vmaxq_s16(vaddq_s16(d0_lo, d1_lo), min8), max8);
        let w4_hi = vminq_s16(vmaxq_s16(vaddq_s16(d0_hi, d1_hi), min8), max8);

        if is_inner {
            let w2_lo = vminq_s16(vmaxq_s16(d0_lo, min8), max8);
            let w2_hi = vminq_s16(vmaxq_s16(d0_hi, min8), max8);
            let hev_lo = vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vget_low_u8(hev_mask))));
            let hev_hi =
                vreinterpretq_u16_s16(vmovl_s8(vreinterpret_s8_u8(vget_high_u8(hev_mask))));

            let a_lo = vbslq_s16(hev_lo, w4_lo, w2_lo);
            let a_hi = vbslq_s16(hev_hi, w4_hi, w2_hi);
            let f1_lo = vshrq_n_s16(vminq_s16(vaddq_s16(a_lo, c4), max8), 3);
            let f2_lo = vshrq_n_s16(vminq_s16(vaddq_s16(a_lo, c3), max8), 3);
            let f1_hi = vshrq_n_s16(vminq_s16(vaddq_s16(a_hi, c4), max8), 3);
            let f2_hi = vshrq_n_s16(vminq_s16(vaddq_s16(a_hi, c3), max8), 3);

            let out_p0 = vcombine_u8(
                vqmovun_s16(vaddq_s16(p0_lo, f2_lo)),
                vqmovun_s16(vaddq_s16(p0_hi, f2_hi)),
            );
            let out_q0 = vcombine_u8(
                vqmovun_s16(vsubq_s16(q0_lo, f1_lo)),
                vqmovun_s16(vsubq_s16(q0_hi, f1_hi)),
            );

            let a2_lo = vshrq_n_s16(vaddq_s16(f1_lo, c1), 1);
            let a2_hi = vshrq_n_s16(vaddq_s16(f1_hi, c1), 1);
            let out_p1 = vcombine_u8(
                vqmovun_s16(vaddq_s16(p1_lo, a2_lo)),
                vqmovun_s16(vaddq_s16(p1_hi, a2_hi)),
            );
            let out_q1 = vcombine_u8(
                vqmovun_s16(vsubq_s16(q1_lo, a2_lo)),
                vqmovun_s16(vsubq_s16(q1_hi, a2_hi)),
            );
            let inner_mask = vbicq_u8(mask, hev_mask);

            vst1q_u8(dst.sub(2 * stride), vbslq_u8(inner_mask, out_p1, p1));
            vst1q_u8(dst.sub(stride), vbslq_u8(mask, out_p0, p0));
            vst1q_u8(dst, vbslq_u8(mask, out_q0, q0));
            vst1q_u8(dst.add(stride), vbslq_u8(inner_mask, out_q1, q1));
        } else {
            // 4-tap path (when hev_mask is set)
            let f1_lo = vshrq_n_s16(vminq_s16(vaddq_s16(w4_lo, c4), max8), 3);
            let f2_lo = vshrq_n_s16(vminq_s16(vaddq_s16(w4_lo, c3), max8), 3);
            let f1_hi = vshrq_n_s16(vminq_s16(vaddq_s16(w4_hi, c4), max8), 3);
            let f2_hi = vshrq_n_s16(vminq_s16(vaddq_s16(w4_hi, c3), max8), 3);

            let hev_p0 = vcombine_u8(
                vqmovun_s16(vaddq_s16(p0_lo, f2_lo)),
                vqmovun_s16(vaddq_s16(p0_hi, f2_hi)),
            );
            let hev_q0 = vcombine_u8(
                vqmovun_s16(vsubq_s16(q0_lo, f1_lo)),
                vqmovun_s16(vsubq_s16(q0_hi, f1_hi)),
            );

            // Wide MB-edge path (when !hev_mask)
            let c63 = vdupq_n_s16(63);
            let c27 = vdupq_n_s16(27);
            let c18 = vdupq_n_s16(18);
            let c9 = vdupq_n_s16(9);

            let a0_lo = vshrq_n_s16(vmlaq_s16(c63, w4_lo, c27), 7);
            let a1_lo = vshrq_n_s16(vmlaq_s16(c63, w4_lo, c18), 7);
            let a2_lo = vshrq_n_s16(vmlaq_s16(c63, w4_lo, c9), 7);
            let a0_hi = vshrq_n_s16(vmlaq_s16(c63, w4_hi, c27), 7);
            let a1_hi = vshrq_n_s16(vmlaq_s16(c63, w4_hi, c18), 7);
            let a2_hi = vshrq_n_s16(vmlaq_s16(c63, w4_hi, c9), 7);

            let mb_p2 = vcombine_u8(
                vqmovun_s16(vaddq_s16(p2_lo, a2_lo)),
                vqmovun_s16(vaddq_s16(p2_hi, a2_hi)),
            );
            let mb_p1 = vcombine_u8(
                vqmovun_s16(vaddq_s16(p1_lo, a1_lo)),
                vqmovun_s16(vaddq_s16(p1_hi, a1_hi)),
            );
            let mb_p0 = vcombine_u8(
                vqmovun_s16(vaddq_s16(p0_lo, a0_lo)),
                vqmovun_s16(vaddq_s16(p0_hi, a0_hi)),
            );
            let mb_q0 = vcombine_u8(
                vqmovun_s16(vsubq_s16(q0_lo, a0_lo)),
                vqmovun_s16(vsubq_s16(q0_hi, a0_hi)),
            );
            let mb_q1 = vcombine_u8(
                vqmovun_s16(vsubq_s16(q1_lo, a1_lo)),
                vqmovun_s16(vsubq_s16(q1_hi, a1_hi)),
            );
            let mb_q2 = vcombine_u8(
                vqmovun_s16(vsubq_s16(q2_lo, a2_lo)),
                vqmovun_s16(vsubq_s16(q2_hi, a2_hi)),
            );

            let wide_mask = vbicq_u8(mask, hev_mask);
            let sel_p0 = vbslq_u8(hev_mask, hev_p0, mb_p0);
            let sel_q0 = vbslq_u8(hev_mask, hev_q0, mb_q0);

            vst1q_u8(dst.sub(3 * stride), vbslq_u8(wide_mask, mb_p2, p2));
            vst1q_u8(dst.sub(2 * stride), vbslq_u8(wide_mask, mb_p1, p1));
            vst1q_u8(dst.sub(stride), vbslq_u8(mask, sel_p0, p0));
            vst1q_u8(dst, vbslq_u8(mask, sel_q0, q0));
            vst1q_u8(dst.add(stride), vbslq_u8(wide_mask, mb_q1, q1));
            vst1q_u8(dst.add(2 * stride), vbslq_u8(wide_mask, mb_q2, q2));
        }
    }
}

/// Dispatched 16-wide vertical normal loop filter (`vp8_v_loop_filter16y`).
#[inline]
pub fn vp8_v_loop_filter16y(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            vp8_v_loop_filter16_neon(
                buf.as_mut_ptr().add(off),
                stride,
                flim_e,
                flim_i,
                hev_thresh,
                false,
            );
        }
        return;
    }
    #[allow(unreachable_code)]
    vp8_v_loop_filter_scalar(buf, off, stride, 16, flim_e, flim_i, hev_thresh, false);
}

/// Dispatched 16-wide vertical inner loop filter (`vp8_v_loop_filter16y_inner`).
#[inline]
pub fn vp8_v_loop_filter16y_inner(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            vp8_v_loop_filter16_neon(
                buf.as_mut_ptr().add(off),
                stride,
                flim_e,
                flim_i,
                hev_thresh,
                true,
            );
        }
        return;
    }
    #[allow(unreachable_code)]
    vp8_v_loop_filter_scalar(buf, off, stride, 16, flim_e, flim_i, hev_thresh, true);
}

#[inline]
pub fn vp8_h_loop_filter16y(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
) {
    vp8_h_loop_filter_scalar(buf, off, stride, 16, flim_e, flim_i, hev_thresh, false);
}

#[inline]
pub fn vp8_h_loop_filter16y_inner(
    buf: &mut [u8],
    off: usize,
    stride: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
) {
    vp8_h_loop_filter_scalar(buf, off, stride, 16, flim_e, flim_i, hev_thresh, true);
}

#[inline]
pub fn vp8_v_loop_filter8uv(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
) {
    vp8_v_loop_filter_scalar(u, off, stride, 8, flim_e, flim_i, hev_thresh, false);
    vp8_v_loop_filter_scalar(v, off, stride, 8, flim_e, flim_i, hev_thresh, false);
}

#[inline]
pub fn vp8_v_loop_filter8uv_inner(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
) {
    vp8_v_loop_filter_scalar(u, off, stride, 8, flim_e, flim_i, hev_thresh, true);
    vp8_v_loop_filter_scalar(v, off, stride, 8, flim_e, flim_i, hev_thresh, true);
}

#[inline]
pub fn vp8_h_loop_filter8uv(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
) {
    vp8_h_loop_filter_scalar(u, off, stride, 8, flim_e, flim_i, hev_thresh, false);
    vp8_h_loop_filter_scalar(v, off, stride, 8, flim_e, flim_i, hev_thresh, false);
}

#[inline]
pub fn vp8_h_loop_filter8uv_inner(
    u: &mut [u8],
    v: &mut [u8],
    off: usize,
    stride: usize,
    flim_e: i32,
    flim_i: i32,
    hev_thresh: i32,
) {
    vp8_h_loop_filter_scalar(u, off, stride, 8, flim_e, flim_i, hev_thresh, true);
    vp8_h_loop_filter_scalar(v, off, stride, 8, flim_e, flim_i, hev_thresh, true);
}

/// Scalar vertical simple loop filter (`vp8_v_loop_filter_simple_c`).
pub fn vp8_v_loop_filter_simple_scalar(buf: &mut [u8], off: usize, stride: usize, flim: i32) {
    for i in 0..16 {
        let pos = off + i;
        let mut p1 = buf[pos - 2 * stride];
        let mut p0 = buf[pos - stride];
        let mut q0 = buf[pos];
        let mut q1 = buf[pos + stride];
        if vp8_simple_limit_edge(p1 as i32, p0 as i32, q0 as i32, q1 as i32, flim) {
            vp8_filter_common_px(&mut p1, &mut p0, &mut q0, &mut q1, true);
            buf[pos - stride] = p0;
            buf[pos] = q0;
        }
    }
}

/// Dispatched vertical simple loop filter (`vp8_v_loop_filter_simple`).
#[inline]
pub fn vp8_v_loop_filter_simple(buf: &mut [u8], off: usize, stride: usize, flim: i32) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            vp8_v_loop_filter_simple_neon(buf.as_mut_ptr().add(off), stride, flim);
        }
        return;
    }
    #[allow(unreachable_code)]
    vp8_v_loop_filter_simple_scalar(buf, off, stride, flim);
}

/// Horizontal simple loop filter (`vp8_h_loop_filter_simple_c`).
pub fn vp8_h_loop_filter_simple(buf: &mut [u8], off: usize, stride: usize, flim: i32) {
    for i in 0..16 {
        let pos = off + i * stride;
        let mut p1 = buf[pos - 2];
        let mut p0 = buf[pos - 1];
        let mut q0 = buf[pos];
        let mut q1 = buf[pos + 1];
        if vp8_simple_limit_edge(p1 as i32, p0 as i32, q0 as i32, q1 as i32, flim) {
            vp8_filter_common_px(&mut p1, &mut p0, &mut q0, &mut q1, true);
            buf[pos - 1] = p0;
            buf[pos] = q0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    #[test]
    fn simd_matches_scalar_idct_and_dc_add() {
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..500 {
            let mut dst_a = [0u8; 4 * 16];
            for b in &mut dst_a {
                *b = (lcg(&mut rng) >> 56) as u8;
            }
            let mut dst_b = dst_a;
            let mut blk_a = [0i16; 16];
            for c in &mut blk_a {
                *c = ((lcg(&mut rng) >> 48) as i16) >> 3;
            }
            let mut blk_b = blk_a;

            vp8_idct_add(&mut dst_a, 4, 16, &mut blk_a);
            vp8_idct_add_scalar(&mut dst_b, 4, 16, &mut blk_b);
            assert_eq!(dst_a, dst_b);
            assert_eq!(blk_a, [0; 16]);
            assert_eq!(blk_b, [0; 16]);

            let mut dc_a = [0i16; 16];
            dc_a[0] = ((lcg(&mut rng) >> 48) as i16) >> 4;
            let mut dc_b = dc_a;
            vp8_idct_dc_add(&mut dst_a, 4, 16, &mut dc_a);
            vp8_idct_dc_add_scalar(&mut dst_b, 4, 16, &mut dc_b);
            assert_eq!(dst_a, dst_b);
        }
    }

    #[test]
    fn simd_matches_scalar_epel_and_loop_filters() {
        let mut rng = 0xCAFE_BABE_DEAD_BEEFu64;
        let mut src = [0u8; 32 * 32];
        for b in &mut src {
            *b = (lcg(&mut rng) >> 56) as u8;
        }
        for mx in 1..=7 {
            for &taps in &[4usize, 6] {
                for &w in &[8usize, 16] {
                    let mut a = [0u8; 16 * 16];
                    let mut b = [0u8; 16 * 16];
                    put_vp8_epel_h(&mut a, 0, 16, &src, 4 * 32 + 4, 32, w, 16, mx, taps);
                    put_vp8_epel_h_scalar(&mut b, 0, 16, &src, 4 * 32 + 4, 32, w, 16, mx, taps);
                    assert_eq!(a, b, "epel_h mismatch mx={mx} taps={taps} w={w}");

                    put_vp8_epel_v(&mut a, 0, 16, &src, 4 * 32 + 4, 32, w, 16, mx, taps);
                    put_vp8_epel_v_scalar(&mut b, 0, 16, &src, 4 * 32 + 4, 32, w, 16, mx, taps);
                    assert_eq!(a, b, "epel_v mismatch my={mx} taps={taps} w={w}");
                }
            }
        }

        // Loop filters: normal MB edge, inner edge, and simple edge.
        for _ in 0..300 {
            let mut buf_a = [0u8; 8 * 16];
            for b in &mut buf_a {
                *b = (lcg(&mut rng) >> 56) as u8;
            }
            let mut buf_b = buf_a;
            let flim_e = ((lcg(&mut rng) >> 56) % 180) as i32;
            let flim_i = ((lcg(&mut rng) >> 56) % 64) as i32;
            let hev = ((lcg(&mut rng) >> 56) % 4) as i32;

            vp8_v_loop_filter16y(&mut buf_a, 4 * 16, 16, flim_e, flim_i, hev);
            vp8_v_loop_filter_scalar(&mut buf_b, 4 * 16, 16, 16, flim_e, flim_i, hev, false);
            assert_eq!(buf_a, buf_b, "v_loop_filter16y mismatch");

            vp8_v_loop_filter16y_inner(&mut buf_a, 4 * 16, 16, flim_e, flim_i, hev);
            vp8_v_loop_filter_scalar(&mut buf_b, 4 * 16, 16, 16, flim_e, flim_i, hev, true);
            assert_eq!(buf_a, buf_b, "v_loop_filter16y_inner mismatch");

            vp8_v_loop_filter_simple(&mut buf_a, 4 * 16, 16, flim_e);
            vp8_v_loop_filter_simple_scalar(&mut buf_b, 4 * 16, 16, flim_e);
            assert_eq!(buf_a, buf_b, "v_loop_filter_simple mismatch");
        }
    }

    #[test]
    fn simd_matches_scalar_pred16x16_tm() {
        let mut rng = 0x55AA_1234_9988_7766u64;
        for _ in 0..100 {
            let mut a = [0u8; 20 * 24];
            for b in &mut a {
                *b = (lcg(&mut rng) >> 56) as u8;
            }
            let mut b = a;
            pred16x16(PLANE_PRED8X8, &mut a, 24 + 4, 24);
            pred16x16_tm_scalar(&mut b, 24 + 4, 24);
            assert_eq!(a, b);
        }
    }
}
