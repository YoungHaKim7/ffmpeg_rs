//! Dual-architecture H.264 DSP SIMD kernels (`aarch64` NEON + `x86_64` SSE2/SSE4.1):
//!
//! * `h264_idct_add` (`FFmpeg/libavcodec/aarch64/h264idct_neon.S`, `x86/h264_idct.asm`)
//! * `h264_idct_dc_add`
//! * `h264_avg_pixels_16` (`vrhaddq_u8` / `_mm_avg_epu8`)
//! * `h264_weight_pixels_16` & `h264_biweight_pixels_16` (`h264dsp_neon.S`, `x86/h264_weight.asm`)
//!
//! Every kernel is **bit-exact** with the scalar H.264 spec reference and
//! pinned against system `ffmpeg` across all 15 CAVLC + CABAC + B-slice fixtures.

use crate::util::cpu;
#[cfg(target_arch = "aarch64")]
use crate::util::cpu::AV_CPU_FLAG_NEON;
#[cfg(target_arch = "x86_64")]
use crate::util::cpu::{AV_CPU_FLAG_SSE2, AV_CPU_FLAG_SSE4};

#[inline]
fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Bit-exact SIMD `ff_h264_idct_add` (4×4 integer inverse transform + add).
pub(super) fn idct_add(dst: &mut [u8], dstride: usize, block: &mut [i16; 16]) {
    let flags = cpu::av_get_cpu_flags() as u32;
    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 {
        unsafe { neon::idct_add(dst, dstride, block) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if flags & AV_CPU_FLAG_SSE2 != 0 {
        unsafe { x86::idct_add_sse2(dst, dstride, block) };
        return;
    }
    let _ = flags;
    idct_add_scalar(dst, dstride, block);
}

pub(super) fn idct_add_scalar(dst: &mut [u8], dstride: usize, block: &mut [i16; 16]) {
    block[0] = block[0].wrapping_add(1 << 5);
    for i in 0..4 {
        let z0 = block[i] as i32 + block[i + 8] as i32;
        let z1 = block[i] as i32 - block[i + 8] as i32;
        let z2 = (block[i + 4] >> 1) as i32 - block[i + 12] as i32;
        let z3 = block[i + 4] as i32 + (block[i + 12] >> 1) as i32;
        block[i] = (z0 + z3) as i16;
        block[i + 4] = (z1 + z2) as i16;
        block[i + 8] = (z1 - z2) as i16;
        block[i + 12] = (z0 - z3) as i16;
    }
    for i in 0..4 {
        let z0 = block[4 * i] as i32 + block[4 * i + 2] as i32;
        let z1 = block[4 * i] as i32 - block[4 * i + 2] as i32;
        let z2 = (block[4 * i + 1] >> 1) as i32 - block[4 * i + 3] as i32;
        let z3 = block[4 * i + 1] as i32 + (block[4 * i + 3] >> 1) as i32;
        dst[i] = clip8(dst[i] as i32 + ((z0 + z3) >> 6));
        dst[i + dstride] = clip8(dst[i + dstride] as i32 + ((z1 + z2) >> 6));
        dst[i + 2 * dstride] = clip8(dst[i + 2 * dstride] as i32 + ((z1 - z2) >> 6));
        dst[i + 3 * dstride] = clip8(dst[i + 3 * dstride] as i32 + ((z0 - z3) >> 6));
    }
    *block = [0; 16];
}

/// Bit-exact SIMD `ff_h264_idct_dc_add`.
pub(super) fn idct_dc_add(dst: &mut [u8], dstride: usize, block: &mut [i16; 16]) {
    let flags = cpu::av_get_cpu_flags() as u32;
    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 {
        unsafe { neon::idct_dc_add(dst, dstride, block) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if flags & AV_CPU_FLAG_SSE2 != 0 {
        unsafe { x86::idct_dc_add_sse2(dst, dstride, block) };
        return;
    }
    let _ = flags;
    idct_dc_add_scalar(dst, dstride, block);
}

pub(super) fn idct_dc_add_scalar(dst: &mut [u8], dstride: usize, block: &mut [i16; 16]) {
    let dc = (block[0] as i32 + 32) >> 6;
    block[0] = 0;
    for r in 0..4 {
        for c in 0..4 {
            let at = r * dstride + c;
            dst[at] = clip8(dst[at] as i32 + dc);
        }
    }
}

/// Bit-exact SIMD 16-byte rounding average `dst[k] = (dst[k] + src[k] + 1) >> 1`.
#[inline]
pub(super) fn avg_pixels_16(dst: &mut [u8; 16], src: &[u8; 16]) {
    let flags = cpu::av_get_cpu_flags() as u32;
    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 {
        unsafe { neon::avg_pixels_16(dst, src) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if flags & AV_CPU_FLAG_SSE2 != 0 {
        unsafe { x86::avg_pixels_16_sse2(dst, src) };
        return;
    }
    let _ = flags;
    for k in 0..16 {
        dst[k] = ((dst[k] as u32 + src[k] as u32 + 1) >> 1) as u8;
    }
}

/// Bit-exact SIMD uni-directional explicit weighting over a 4×4 (16-byte) block.
#[inline]
pub(super) fn weight_pixels_16(dst: &mut [u8; 16], w: i32, o: i32, log2d: i32) {
    let flags = cpu::av_get_cpu_flags() as u32;
    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 {
        unsafe { neon::weight_pixels_16(dst, w, o, log2d) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if flags & AV_CPU_FLAG_SSE4 != 0 {
        unsafe { x86::weight_pixels_16_sse41(dst, w, o, log2d) };
        return;
    }
    let _ = flags;
    let mut off = o << log2d;
    if log2d > 0 {
        off += 1 << (log2d - 1);
    }
    for v in dst.iter_mut() {
        *v = ((*v as i32 * w + off) >> log2d).clamp(0, 255) as u8;
    }
}

/// Bit-exact SIMD bi-directional weighting over a 4×4 (16-byte) block.
#[inline]
pub(super) fn biweight_pixels_16(
    dst: &mut [u8; 16],
    src: &[u8; 16],
    w0: i32,
    w1: i32,
    o: i32,
    log2d: i32,
) {
    let flags = cpu::av_get_cpu_flags() as u32;
    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 {
        unsafe { neon::biweight_pixels_16(dst, src, w0, w1, o, log2d) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if flags & AV_CPU_FLAG_SSE4 != 0 {
        unsafe { x86::biweight_pixels_16_sse41(dst, src, w0, w1, o, log2d) };
        return;
    }
    let _ = flags;
    let off = ((o + 1) | 1) << log2d;
    for k in 0..16 {
        dst[k] =
            ((dst[k] as i32 * w0 + src[k] as i32 * w1 + off) >> (log2d + 1)).clamp(0, 255) as u8;
    }
}

// ===========================================================================
// AArch64 NEON H.264 DSP kernels
// ===========================================================================

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn idct_add(dst: &mut [u8], dstride: usize, block: &mut [i16; 16]) {
        block[0] = block[0].wrapping_add(1 << 5);
        // Load 4 rows of 4 i16 coefficients; operate in i32x4 so intermediate
        // sums match scalar i32 bit-for-bit without overflow.
        let r0 = vmovl_s16(unsafe { vld1_s16(block.as_ptr()) });
        let r1 = vmovl_s16(unsafe { vld1_s16(block.as_ptr().add(4)) });
        let r2 = vmovl_s16(unsafe { vld1_s16(block.as_ptr().add(8)) });
        let r3 = vmovl_s16(unsafe { vld1_s16(block.as_ptr().add(12)) });

        // Column transform (4 columns in parallel)
        let z0 = vaddq_s32(r0, r2);
        let z1 = vsubq_s32(r0, r2);
        let z2 = vsubq_s32(vshrq_n_s32::<1>(r1), r3);
        let z3 = vaddq_s32(r1, vshrq_n_s32::<1>(r3));

        // Narrow to i16 and widen back to match C's `block[...] = (...) as i16`
        let b0 = vmovl_s16(vmovn_s32(vaddq_s32(z0, z3)));
        let b1 = vmovl_s16(vmovn_s32(vaddq_s32(z1, z2)));
        let b2 = vmovl_s16(vmovn_s32(vsubq_s32(z1, z2)));
        let b3 = vmovl_s16(vmovn_s32(vsubq_s32(z0, z3)));

        // Transpose 4×4 matrix of i32: rows become columns (matches C's transposed scan)
        let t0 = vtrn1q_s32(b0, b1);
        let t1 = vtrn2q_s32(b0, b1);
        let t2 = vtrn1q_s32(b2, b3);
        let t3 = vtrn2q_s32(b2, b3);
        let c0 = vreinterpretq_s32_s64(vtrn1q_s64(
            vreinterpretq_s64_s32(t0),
            vreinterpretq_s64_s32(t2),
        ));
        let c1 = vreinterpretq_s32_s64(vtrn1q_s64(
            vreinterpretq_s64_s32(t1),
            vreinterpretq_s64_s32(t3),
        ));
        let c2 = vreinterpretq_s32_s64(vtrn2q_s64(
            vreinterpretq_s64_s32(t0),
            vreinterpretq_s64_s32(t2),
        ));
        let c3 = vreinterpretq_s32_s64(vtrn2q_s64(
            vreinterpretq_s64_s32(t1),
            vreinterpretq_s64_s32(t3),
        ));

        // Row transform (4 rows in parallel), shifted >> 6
        let rz0 = vaddq_s32(c0, c2);
        let rz1 = vsubq_s32(c0, c2);
        let rz2 = vsubq_s32(vshrq_n_s32::<1>(c1), c3);
        let rz3 = vaddq_s32(c1, vshrq_n_s32::<1>(c3));

        let d0 = vshrq_n_s32::<6>(vaddq_s32(rz0, rz3));
        let d1 = vshrq_n_s32::<6>(vaddq_s32(rz1, rz2));
        let d2 = vshrq_n_s32::<6>(vsubq_s32(rz1, rz2));
        let d3 = vshrq_n_s32::<6>(vsubq_s32(rz0, rz3));

        // Add to dst rows and saturate to u8
        let rows = [d0, d1, d2, d3];
        for (r, &dr) in rows.iter().enumerate() {
            let off = r * dstride;
            let p4 = [
                dst[off],
                dst[off + 1],
                dst[off + 2],
                dst[off + 3],
                0,
                0,
                0,
                0,
            ];
            let p_u8 = unsafe { vld1_u8(p4.as_ptr()) };
            let p_i32 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(p_u8))));
            let sum = vaddq_s32(p_i32, dr);
            let sat16 = vqmovn_s32(sum);
            let sat8 = vqmovun_s16(vcombine_s16(sat16, sat16));
            let mut out = [0u8; 8];
            unsafe { vst1_u8(out.as_mut_ptr(), sat8) };
            dst[off..off + 4].copy_from_slice(&out[..4]);
        }
        *block = [0; 16];
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn idct_dc_add(dst: &mut [u8], dstride: usize, block: &mut [i16; 16]) {
        let dc = (block[0] as i32 + 32) >> 6;
        block[0] = 0;
        let vdc = vdupq_n_s32(dc);
        for r in 0..4 {
            let off = r * dstride;
            let p4 = [
                dst[off],
                dst[off + 1],
                dst[off + 2],
                dst[off + 3],
                0,
                0,
                0,
                0,
            ];
            let p_u8 = unsafe { vld1_u8(p4.as_ptr()) };
            let p_i32 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(vmovl_u8(p_u8))));
            let sum = vaddq_s32(p_i32, vdc);
            let sat16 = vqmovn_s32(sum);
            let sat8 = vqmovun_s16(vcombine_s16(sat16, sat16));
            let mut out = [0u8; 8];
            unsafe { vst1_u8(out.as_mut_ptr(), sat8) };
            dst[off..off + 4].copy_from_slice(&out[..4]);
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn avg_pixels_16(dst: &mut [u8; 16], src: &[u8; 16]) {
        let a = unsafe { vld1q_u8(dst.as_ptr()) };
        let b = unsafe { vld1q_u8(src.as_ptr()) };
        // vrhaddq_u8 computes (a + b + 1) >> 1 per byte in a single instruction.
        unsafe { vst1q_u8(dst.as_mut_ptr(), vrhaddq_u8(a, b)) };
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn weight_pixels_16(dst: &mut [u8; 16], w: i32, o: i32, log2d: i32) {
        let mut off = o << log2d;
        if log2d > 0 {
            off += 1 << (log2d - 1);
        }
        let vw = vdupq_n_s32(w);
        let voff = vdupq_n_s32(off);
        let vshift = vdupq_n_s32(-log2d);

        let v = unsafe { vld1q_u8(dst.as_ptr()) };
        let lo16 = vmovl_u8(vget_low_u8(v));
        let hi16 = vmovl_u8(vget_high_u8(v));

        let p0 = vshlq_s32(
            vmlaq_s32(
                voff,
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(lo16))),
                vw,
            ),
            vshift,
        );
        let p1 = vshlq_s32(
            vmlaq_s32(
                voff,
                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(lo16))),
                vw,
            ),
            vshift,
        );
        let p2 = vshlq_s32(
            vmlaq_s32(
                voff,
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(hi16))),
                vw,
            ),
            vshift,
        );
        let p3 = vshlq_s32(
            vmlaq_s32(
                voff,
                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(hi16))),
                vw,
            ),
            vshift,
        );

        let r_lo = vqmovun_s16(vcombine_s16(vqmovn_s32(p0), vqmovn_s32(p1)));
        let r_hi = vqmovun_s16(vcombine_s16(vqmovn_s32(p2), vqmovn_s32(p3)));
        unsafe { vst1q_u8(dst.as_mut_ptr(), vcombine_u8(r_lo, r_hi)) };
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn biweight_pixels_16(
        dst: &mut [u8; 16],
        src: &[u8; 16],
        w0: i32,
        w1: i32,
        o: i32,
        log2d: i32,
    ) {
        let off = ((o + 1) | 1) << log2d;
        let vw0 = vdupq_n_s32(w0);
        let vw1 = vdupq_n_s32(w1);
        let voff = vdupq_n_s32(off);
        let vshift = vdupq_n_s32(-(log2d + 1));

        let a = unsafe { vld1q_u8(dst.as_ptr()) };
        let b = unsafe { vld1q_u8(src.as_ptr()) };
        let alo16 = vmovl_u8(vget_low_u8(a));
        let ahi16 = vmovl_u8(vget_high_u8(a));
        let blo16 = vmovl_u8(vget_low_u8(b));
        let bhi16 = vmovl_u8(vget_high_u8(b));

        let p0 = vshlq_s32(
            vmlaq_s32(
                vmlaq_s32(
                    voff,
                    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(alo16))),
                    vw0,
                ),
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(blo16))),
                vw1,
            ),
            vshift,
        );
        let p1 = vshlq_s32(
            vmlaq_s32(
                vmlaq_s32(
                    voff,
                    vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(alo16))),
                    vw0,
                ),
                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(blo16))),
                vw1,
            ),
            vshift,
        );
        let p2 = vshlq_s32(
            vmlaq_s32(
                vmlaq_s32(
                    voff,
                    vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(ahi16))),
                    vw0,
                ),
                vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(bhi16))),
                vw1,
            ),
            vshift,
        );
        let p3 = vshlq_s32(
            vmlaq_s32(
                vmlaq_s32(
                    voff,
                    vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(ahi16))),
                    vw0,
                ),
                vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(bhi16))),
                vw1,
            ),
            vshift,
        );

        let r_lo = vqmovun_s16(vcombine_s16(vqmovn_s32(p0), vqmovn_s32(p1)));
        let r_hi = vqmovun_s16(vcombine_s16(vqmovn_s32(p2), vqmovn_s32(p3)));
        unsafe { vst1q_u8(dst.as_mut_ptr(), vcombine_u8(r_lo, r_hi)) };
    }
}

// ===========================================================================
// x86_64 SSE2 / SSE4.1 H.264 DSP kernels
// ===========================================================================

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "sse2")]
    unsafe fn sign_extend_4xi16(v: __m128i) -> __m128i {
        _mm_srai_epi32(_mm_unpacklo_epi16(_mm_setzero_si128(), v), 16)
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn idct_add_sse2(dst: &mut [u8], dstride: usize, block: &mut [i16; 16]) {
        block[0] = block[0].wrapping_add(1 << 5);
        let r0 = unsafe { sign_extend_4xi16(_mm_loadl_epi64(block.as_ptr().cast::<__m128i>())) };
        let r1 =
            unsafe { sign_extend_4xi16(_mm_loadl_epi64(block.as_ptr().add(4).cast::<__m128i>())) };
        let r2 =
            unsafe { sign_extend_4xi16(_mm_loadl_epi64(block.as_ptr().add(8).cast::<__m128i>())) };
        let r3 =
            unsafe { sign_extend_4xi16(_mm_loadl_epi64(block.as_ptr().add(12).cast::<__m128i>())) };

        // Column transform
        let z0 = _mm_add_epi32(r0, r2);
        let z1 = _mm_sub_epi32(r0, r2);
        let z2 = _mm_sub_epi32(_mm_srai_epi32(r1, 1), r3);
        let z3 = _mm_add_epi32(r1, _mm_srai_epi32(r3, 1));

        // Truncate to low 16 bits and sign-extend back (exact match to C `as i16`)
        let b0 = _mm_srai_epi32(_mm_slli_epi32(_mm_add_epi32(z0, z3), 16), 16);
        let b1 = _mm_srai_epi32(_mm_slli_epi32(_mm_add_epi32(z1, z2), 16), 16);
        let b2 = _mm_srai_epi32(_mm_slli_epi32(_mm_sub_epi32(z1, z2), 16), 16);
        let b3 = _mm_srai_epi32(_mm_slli_epi32(_mm_sub_epi32(z0, z3), 16), 16);

        // Transpose 4×4 i32
        let t0 = _mm_unpacklo_epi32(b0, b1);
        let t1 = _mm_unpackhi_epi32(b0, b1);
        let t2 = _mm_unpacklo_epi32(b2, b3);
        let t3 = _mm_unpackhi_epi32(b2, b3);
        let c0 = _mm_unpacklo_epi64(t0, t2);
        let c1 = _mm_unpackhi_epi64(t0, t2);
        let c2 = _mm_unpacklo_epi64(t1, t3);
        let c3 = _mm_unpackhi_epi64(t1, t3);

        // Row transform + >> 6
        let rz0 = _mm_add_epi32(c0, c2);
        let rz1 = _mm_sub_epi32(c0, c2);
        let rz2 = _mm_sub_epi32(_mm_srai_epi32(c1, 1), c3);
        let rz3 = _mm_add_epi32(c1, _mm_srai_epi32(c3, 1));

        let rows = [
            _mm_srai_epi32(_mm_add_epi32(rz0, rz3), 6),
            _mm_srai_epi32(_mm_add_epi32(rz1, rz2), 6),
            _mm_srai_epi32(_mm_sub_epi32(rz1, rz2), 6),
            _mm_srai_epi32(_mm_sub_epi32(rz0, rz3), 6),
        ];
        let zero = _mm_setzero_si128();
        for (r, &dr) in rows.iter().enumerate() {
            let off = r * dstride;
            let px4 = u32::from_le_bytes([dst[off], dst[off + 1], dst[off + 2], dst[off + 3]]);
            let p8 = _mm_cvtsi32_si128(px4 as i32);
            let p16 = _mm_unpacklo_epi8(p8, zero);
            let p32 = _mm_unpacklo_epi16(p16, zero);
            let sum = _mm_add_epi32(p32, dr);
            let s16 = _mm_packs_epi32(sum, sum);
            let s8 = _mm_packus_epi16(s16, s16);
            let out = _mm_cvtsi128_si32(s8) as u32;
            dst[off..off + 4].copy_from_slice(&out.to_le_bytes());
        }
        *block = [0; 16];
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn idct_dc_add_sse2(dst: &mut [u8], dstride: usize, block: &mut [i16; 16]) {
        let dc = (block[0] as i32 + 32) >> 6;
        block[0] = 0;
        let vdc = _mm_set1_epi32(dc);
        let zero = _mm_setzero_si128();
        for r in 0..4 {
            let off = r * dstride;
            let px4 = u32::from_le_bytes([dst[off], dst[off + 1], dst[off + 2], dst[off + 3]]);
            let p8 = _mm_cvtsi32_si128(px4 as i32);
            let p16 = _mm_unpacklo_epi8(p8, zero);
            let p32 = _mm_unpacklo_epi16(p16, zero);
            let sum = _mm_add_epi32(p32, vdc);
            let s16 = _mm_packs_epi32(sum, sum);
            let s8 = _mm_packus_epi16(s16, s16);
            let out = _mm_cvtsi128_si32(s8) as u32;
            dst[off..off + 4].copy_from_slice(&out.to_le_bytes());
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn avg_pixels_16_sse2(dst: &mut [u8; 16], src: &[u8; 16]) {
        let a = unsafe { _mm_loadu_si128(dst.as_ptr().cast::<__m128i>()) };
        let b = unsafe { _mm_loadu_si128(src.as_ptr().cast::<__m128i>()) };
        unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast::<__m128i>(), _mm_avg_epu8(a, b)) };
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn weight_pixels_16_sse41(dst: &mut [u8; 16], w: i32, o: i32, log2d: i32) {
        let mut off = o << log2d;
        if log2d > 0 {
            off += 1 << (log2d - 1);
        }
        let vw = _mm_set1_epi32(w);
        let voff = _mm_set1_epi32(off);
        let vshift = _mm_cvtsi32_si128(log2d);
        for chunk in dst.chunks_exact_mut(4) {
            let px4 = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let p32 = _mm_cvtepu8_epi32(_mm_cvtsi32_si128(px4 as i32));
            let res = _mm_sra_epi32(_mm_add_epi32(_mm_mullo_epi32(p32, vw), voff), vshift);
            let s16 = _mm_packs_epi32(res, res);
            let s8 = _mm_packus_epi16(s16, s16);
            chunk.copy_from_slice(&(_mm_cvtsi128_si32(s8) as u32).to_le_bytes());
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn biweight_pixels_16_sse41(
        dst: &mut [u8; 16],
        src: &[u8; 16],
        w0: i32,
        w1: i32,
        o: i32,
        log2d: i32,
    ) {
        let off = ((o + 1) | 1) << log2d;
        let vw0 = _mm_set1_epi32(w0);
        let vw1 = _mm_set1_epi32(w1);
        let voff = _mm_set1_epi32(off);
        let vshift = _mm_cvtsi32_si128(log2d + 1);
        for (dc, sc) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            let a =
                _mm_cvtepu8_epi32(_mm_cvtsi32_si128(
                    u32::from_le_bytes([dc[0], dc[1], dc[2], dc[3]]) as i32,
                ));
            let b =
                _mm_cvtepu8_epi32(_mm_cvtsi32_si128(
                    u32::from_le_bytes([sc[0], sc[1], sc[2], sc[3]]) as i32,
                ));
            let sum = _mm_add_epi32(
                _mm_add_epi32(_mm_mullo_epi32(a, vw0), _mm_mullo_epi32(b, vw1)),
                voff,
            );
            let res = _mm_sra_epi32(sum, vshift);
            let s16 = _mm_packs_epi32(res, res);
            let s8 = _mm_packus_epi16(s16, s16);
            dc.copy_from_slice(&(_mm_cvtsi128_si32(s8) as u32).to_le_bytes());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h264_simd_dsp_matches_scalar_bit_exact() {
        let mut blk_s = [
            120i16, -45, 31, -12, 88, 17, -64, 9, -23, 55, -8, 41, 14, -33, 72, -19,
        ];
        let mut blk_c = blk_s;
        let mut dst_s = [100u8; 32];
        let mut dst_c = [100u8; 32];
        for i in 0..32 {
            dst_s[i] = ((i * 37) & 0xFF) as u8;
            dst_c[i] = dst_s[i];
        }
        idct_add(&mut dst_s, 8, &mut blk_s);
        idct_add_scalar(&mut dst_c, 8, &mut blk_c);
        assert_eq!(dst_s, dst_c);
        assert_eq!(blk_s, [0; 16]);

        let mut dc_s = [0i16; 16];
        dc_s[0] = -1400;
        let mut dc_c = dc_s;
        idct_dc_add(&mut dst_s, 8, &mut dc_s);
        idct_dc_add_scalar(&mut dst_c, 8, &mut dc_c);
        assert_eq!(dst_s, dst_c);

        let a: [u8; 16] = std::array::from_fn(|i| (i as u8).wrapping_mul(17));
        let b: [u8; 16] = std::array::from_fn(|i| (i as u8).wrapping_mul(29).wrapping_add(7));
        let mut avg = a;
        avg_pixels_16(&mut avg, &b);
        for k in 0..16 {
            assert_eq!(avg[k], ((a[k] as u32 + b[k] as u32 + 1) >> 1) as u8);
        }

        let mut wt = a;
        weight_pixels_16(&mut wt, 42, -5, 5);
        for k in 0..16 {
            let off = (-5 << 5) + (1 << 4);
            assert_eq!(wt[k], ((a[k] as i32 * 42 + off) >> 5).clamp(0, 255) as u8);
        }

        let mut bi = a;
        biweight_pixels_16(&mut bi, &b, 21, 43, 3, 5);
        for k in 0..16 {
            let off = ((3 + 1) | 1) << 5;
            assert_eq!(
                bi[k],
                ((a[k] as i32 * 21 + b[k] as i32 * 43 + off) >> 6).clamp(0, 255) as u8
            );
        }
    }
}
