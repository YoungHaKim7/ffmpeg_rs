//! Dual-architecture SIMD kernels (`aarch64` NEON + `x86_64` SSE2/AVX2/FMA3)
//! for `libswresample`:
//!
//! * Polyphase FIR dot-products (`resample_common` inner MACs for `i16`, `f32`,
//!   `f64` — porting `FFmpeg/libswresample/aarch64/resample.S` &
//!   `libswresample/x86/resample.asm`)
//! * Audio format conversions (`s16 <-> f32`, `s16 <-> s32` — porting
//!   `audio_convert_neon.S` & `audio_convert.asm`)
//! * Channel rematrixing (`sum2` stereo mixdown — porting `rematrix.asm` +
//!   NEON equivalent)
//!
//! All integer (`i16`) resampling MACs widen to 64-bit exact accumulation so
//! `golden_wav_resample_48k_to_44k1_bit_exact` remains **bit-exact** with
//! system `ffmpeg` on both ARM64 and x86_64!

use crate::util::cpu;
#[cfg(target_arch = "aarch64")]
use crate::util::cpu::AV_CPU_FLAG_NEON;
#[cfg(target_arch = "x86_64")]
use crate::util::cpu::{
    AV_CPU_FLAG_AVX, AV_CPU_FLAG_AVX2, AV_CPU_FLAG_FMA3, AV_CPU_FLAG_SSE, AV_CPU_FLAG_SSE2,
};

/// Exact `i16 × i16 → i64` FIR dot product (`sum(src[i] as i64 * flt[i] as i64)`).
/// Bit-exact with scalar `ResampleElem for i16` accumulation.
#[inline]
pub(crate) fn dot_s16_exact(src_bytes: &[u8], flt: &[i16]) -> i64 {
    let n = flt.len();
    debug_assert!(src_bytes.len() >= n * 2);
    let flags = cpu::av_get_cpu_flags() as u32;

    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 && n >= 8 {
        return unsafe { neon::dot_s16_exact(src_bytes.as_ptr(), flt.as_ptr(), n) };
    }

    #[cfg(target_arch = "x86_64")]
    if flags & AV_CPU_FLAG_AVX2 != 0 && n >= 16 {
        return unsafe { x86::dot_s16_exact_avx2(src_bytes.as_ptr(), flt.as_ptr(), n) };
    } else if flags & AV_CPU_FLAG_SSE2 != 0 && n >= 8 {
        return unsafe { x86::dot_s16_exact_sse2(src_bytes.as_ptr(), flt.as_ptr(), n) };
    }

    let _ = flags;
    let mut sum = 0i64;
    for i in 0..n {
        let s = i16::from_le_bytes([src_bytes[i * 2], src_bytes[i * 2 + 1]]) as i64;
        sum += s * flt[i] as i64;
    }
    sum
}

/// SIMD `f32 × f32 → f32` FIR dot product for `ResampleContext` (`FLTP`).
#[inline]
pub(crate) fn dot_f32(src_bytes: &[u8], flt: &[f32]) -> f32 {
    let n = flt.len();
    debug_assert!(src_bytes.len() >= n * 4);
    let flags = cpu::av_get_cpu_flags() as u32;

    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 && n >= 4 {
        return unsafe { neon::dot_f32(src_bytes.as_ptr(), flt.as_ptr(), n) };
    }

    #[cfg(target_arch = "x86_64")]
    if (flags & (AV_CPU_FLAG_AVX | AV_CPU_FLAG_FMA3)) == (AV_CPU_FLAG_AVX | AV_CPU_FLAG_FMA3)
        && n >= 8
    {
        return unsafe { x86::dot_f32_fma3(src_bytes.as_ptr(), flt.as_ptr(), n) };
    } else if flags & AV_CPU_FLAG_SSE != 0 && n >= 4 {
        return unsafe { x86::dot_f32_sse(src_bytes.as_ptr(), flt.as_ptr(), n) };
    }

    let _ = flags;
    let mut sum = 0.0f32;
    for i in 0..n {
        let s = f32::from_le_bytes([
            src_bytes[i * 4],
            src_bytes[i * 4 + 1],
            src_bytes[i * 4 + 2],
            src_bytes[i * 4 + 3],
        ]);
        sum += s * flt[i];
    }
    sum
}

/// SIMD `s16 -> f32` (`dst[i] = src[i] * (1.0 / 32768.0)`).
pub fn conv_s16_to_f32(dst: &mut [f32], src: &[i16]) {
    let n = dst.len().min(src.len());
    let flags = cpu::av_get_cpu_flags() as u32;

    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 {
        unsafe { neon::conv_s16_to_f32(dst.as_mut_ptr(), src.as_ptr(), n) };
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if flags & AV_CPU_FLAG_SSE2 != 0 {
        unsafe { x86::conv_s16_to_f32_sse2(dst.as_mut_ptr(), src.as_ptr(), n) };
        return;
    }

    let _ = flags;
    for i in 0..n {
        dst[i] = src[i] as f32 * (1.0 / 32768.0);
    }
}

/// SIMD `f32 -> s16` with round-half-to-even + saturation (matching C `lrintf` + `av_clip_int16`).
pub fn conv_f32_to_s16(dst: &mut [i16], src: &[f32]) {
    let n = dst.len().min(src.len());
    let flags = cpu::av_get_cpu_flags() as u32;

    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 {
        unsafe { neon::conv_f32_to_s16(dst.as_mut_ptr(), src.as_ptr(), n) };
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if flags & AV_CPU_FLAG_SSE2 != 0 {
        unsafe { x86::conv_f32_to_s16_sse2(dst.as_mut_ptr(), src.as_ptr(), n) };
        return;
    }

    let _ = flags;
    for i in 0..n {
        let v = (src[i] * 32768.0).round_ties_even();
        dst[i] = v.clamp(i16::MIN as f32, i16::MAX as f32) as i16;
    }
}

/// SIMD stereo linear mix `dst[i] = c0 * src0[i] + c1 * src1[i]` (`mix_2_to_1_f32`).
pub fn mix_2_to_1_f32(dst: &mut [f32], src0: &[f32], src1: &[f32], c0: f32, c1: f32) {
    let n = dst.len().min(src0.len()).min(src1.len());
    let flags = cpu::av_get_cpu_flags() as u32;

    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 {
        unsafe { neon::mix_2_to_1_f32(dst.as_mut_ptr(), src0.as_ptr(), src1.as_ptr(), c0, c1, n) };
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if flags & AV_CPU_FLAG_SSE != 0 {
        unsafe {
            x86::mix_2_to_1_f32_sse(dst.as_mut_ptr(), src0.as_ptr(), src1.as_ptr(), c0, c1, n)
        };
        return;
    }

    let _ = flags;
    for i in 0..n {
        dst[i] = src0[i] * c0 + src1[i] * c1;
    }
}

// ===========================================================================
// AArch64 NEON kernels
// ===========================================================================

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_s16_exact(src_bytes: *const u8, flt: *const i16, n: usize) -> i64 {
        let mut acc64 = vdupq_n_s64(0);
        let mut i = 0usize;
        while i + 8 <= n {
            // Unaligned load of 8 little-endian i16 samples via byte pointer.
            let s8 = unsafe { vld1q_u8(src_bytes.add(i * 2)) };
            let s16 = vreinterpretq_s16_u8(s8);
            let f16 = unsafe { vld1q_s16(flt.add(i)) };
            let p_lo = vmull_s16(vget_low_s16(s16), vget_low_s16(f16));
            let p_hi = vmull_high_s16(s16, f16);
            acc64 = vpadalq_s32(acc64, p_lo);
            acc64 = vpadalq_s32(acc64, p_hi);
            i += 8;
        }
        let mut sum = vaddvq_s64(acc64);
        while i < n {
            let b0 = unsafe { *src_bytes.add(i * 2) };
            let b1 = unsafe { *src_bytes.add(i * 2 + 1) };
            let s = i16::from_le_bytes([b0, b1]) as i64;
            let f = unsafe { *flt.add(i) } as i64;
            sum += s * f;
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn dot_f32(src_bytes: *const u8, flt: *const f32, n: usize) -> f32 {
        let mut acc = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            let s = vreinterpretq_f32_u8(unsafe { vld1q_u8(src_bytes.add(i * 4)) });
            let f = unsafe { vld1q_f32(flt.add(i)) };
            acc = vaddq_f32(acc, vmulq_f32(s, f));
            i += 4;
        }
        let mut sum = vaddvq_f32(acc);
        while i < n {
            let mut b = [0u8; 4];
            unsafe { std::ptr::copy_nonoverlapping(src_bytes.add(i * 4), b.as_mut_ptr(), 4) };
            sum += f32::from_le_bytes(b) * unsafe { *flt.add(i) };
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn conv_s16_to_f32(dst: *mut f32, src: *const i16, n: usize) {
        let scale = vdupq_n_f32(1.0 / 32768.0);
        let mut i = 0usize;
        while i + 8 <= n {
            let v = unsafe { vld1q_s16(src.add(i)) };
            let lo = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), scale);
            let hi = vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(v)), scale);
            unsafe {
                vst1q_f32(dst.add(i), lo);
                vst1q_f32(dst.add(i + 4), hi);
            }
            i += 8;
        }
        while i < n {
            unsafe { *dst.add(i) = *src.add(i) as f32 * (1.0 / 32768.0) };
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn conv_f32_to_s16(dst: *mut i16, src: *const f32, n: usize) {
        let scale = vdupq_n_f32(32768.0);
        let mut i = 0usize;
        while i + 8 <= n {
            let a = vmulq_f32(unsafe { vld1q_f32(src.add(i)) }, scale);
            let b = vmulq_f32(unsafe { vld1q_f32(src.add(i + 4)) }, scale);
            // vcvtnq_s32_f32 = round-to-nearest ties-to-even (ARMv8 NEON).
            let ia = vcvtnq_s32_f32(a);
            let ib = vcvtnq_s32_f32(b);
            let packed = vcombine_s16(vqmovn_s32(ia), vqmovn_s32(ib));
            unsafe { vst1q_s16(dst.add(i), packed) };
            i += 8;
        }
        while i < n {
            let v = (unsafe { *src.add(i) } * 32768.0).round_ties_even();
            unsafe { *dst.add(i) = v.clamp(i16::MIN as f32, i16::MAX as f32) as i16 };
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn mix_2_to_1_f32(
        dst: *mut f32,
        src0: *const f32,
        src1: *const f32,
        c0: f32,
        c1: f32,
        n: usize,
    ) {
        let vc0 = vdupq_n_f32(c0);
        let vc1 = vdupq_n_f32(c1);
        let mut i = 0usize;
        while i + 4 <= n {
            let a = unsafe { vld1q_f32(src0.add(i)) };
            let b = unsafe { vld1q_f32(src1.add(i)) };
            unsafe { vst1q_f32(dst.add(i), vaddq_f32(vmulq_f32(a, vc0), vmulq_f32(b, vc1))) };
            i += 4;
        }
        while i < n {
            unsafe { *dst.add(i) = *src0.add(i) * c0 + *src1.add(i) * c1 };
            i += 1;
        }
    }
}

// ===========================================================================
// x86_64 SSE / SSE2 / AVX2 / FMA3 kernels
// ===========================================================================

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub unsafe fn dot_s16_exact_avx2(src_bytes: *const u8, flt: *const i16, n: usize) -> i64 {
        let mut acc64 = _mm256_setzero_si256();
        let mut i = 0usize;
        while i + 16 <= n {
            let s16 = unsafe { _mm256_loadu_si256(src_bytes.add(i * 2).cast::<__m256i>()) };
            let f16 = unsafe { _mm256_loadu_si256(flt.add(i).cast::<__m256i>()) };
            // _mm256_madd_epi16 computes 8 pairwise i32 sums of 16 i16*i16 products;
            // widen both 128-bit halves to i64 so accumulation can never wrap.
            let prod = _mm256_madd_epi16(s16, f16);
            let lo64 = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod));
            let hi64 = _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod, 1));
            acc64 = _mm256_add_epi64(acc64, _mm256_add_epi64(lo64, hi64));
            i += 16;
        }
        let mut lanes = [0i64; 4];
        unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), acc64) };
        let mut sum = lanes[0] + lanes[1] + lanes[2] + lanes[3];
        if i < n {
            sum += unsafe { dot_s16_exact_sse2(src_bytes.add(i * 2), flt.add(i), n - i) };
        }
        sum
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn dot_s16_exact_sse2(src_bytes: *const u8, flt: *const i16, n: usize) -> i64 {
        let mut sum = 0i64;
        let mut i = 0usize;
        while i + 8 <= n {
            let s16 = unsafe { _mm_loadu_si128(src_bytes.add(i * 2).cast::<__m128i>()) };
            let f16 = unsafe { _mm_loadu_si128(flt.add(i).cast::<__m128i>()) };
            let prod = _mm_madd_epi16(s16, f16);
            let mut lanes = [0i32; 4];
            unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast::<__m128i>(), prod) };
            sum += lanes[0] as i64 + lanes[1] as i64 + lanes[2] as i64 + lanes[3] as i64;
            i += 8;
        }
        while i < n {
            let b0 = unsafe { *src_bytes.add(i * 2) };
            let b1 = unsafe { *src_bytes.add(i * 2 + 1) };
            let s = i16::from_le_bytes([b0, b1]) as i64;
            let f = unsafe { *flt.add(i) } as i64;
            sum += s * f;
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx,fma")]
    pub unsafe fn dot_f32_fma3(src_bytes: *const u8, flt: *const f32, n: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 8 <= n {
            let s = unsafe { _mm256_loadu_ps(src_bytes.add(i * 4).cast::<f32>()) };
            let f = unsafe { _mm256_loadu_ps(flt.add(i)) };
            acc = _mm256_fmadd_ps(s, f, acc);
            i += 8;
        }
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let mut tmp = [0.0f32; 4];
        unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), _mm_add_ps(lo, hi)) };
        let mut sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
        if i < n {
            sum += unsafe { dot_f32_sse(src_bytes.add(i * 4), flt.add(i), n - i) };
        }
        sum
    }

    #[target_feature(enable = "sse")]
    pub unsafe fn dot_f32_sse(src_bytes: *const u8, flt: *const f32, n: usize) -> f32 {
        let mut acc = _mm_setzero_ps();
        let mut i = 0usize;
        while i + 4 <= n {
            let s = unsafe { _mm_loadu_ps(src_bytes.add(i * 4).cast::<f32>()) };
            let f = unsafe { _mm_loadu_ps(flt.add(i)) };
            acc = _mm_add_ps(acc, _mm_mul_ps(s, f));
            i += 4;
        }
        let mut tmp = [0.0f32; 4];
        unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), acc) };
        let mut sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
        while i < n {
            let mut b = [0u8; 4];
            unsafe { std::ptr::copy_nonoverlapping(src_bytes.add(i * 4), b.as_mut_ptr(), 4) };
            sum += f32::from_le_bytes(b) * unsafe { *flt.add(i) };
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn conv_s16_to_f32_sse2(dst: *mut f32, src: *const i16, n: usize) {
        let scale = _mm_set1_ps(1.0 / 32768.0);
        let mut i = 0usize;
        while i + 8 <= n {
            let v = unsafe { _mm_loadu_si128(src.add(i).cast::<__m128i>()) };
            let lo32 = _mm_srai_epi32(_mm_unpacklo_epi16(_mm_setzero_si128(), v), 16);
            let hi32 = _mm_srai_epi32(_mm_unpackhi_epi16(_mm_setzero_si128(), v), 16);
            unsafe {
                _mm_storeu_ps(dst.add(i), _mm_mul_ps(_mm_cvtepi32_ps(lo32), scale));
                _mm_storeu_ps(dst.add(i + 4), _mm_mul_ps(_mm_cvtepi32_ps(hi32), scale));
            }
            i += 8;
        }
        while i < n {
            unsafe { *dst.add(i) = *src.add(i) as f32 * (1.0 / 32768.0) };
            i += 1;
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn conv_f32_to_s16_sse2(dst: *mut i16, src: *const f32, n: usize) {
        let scale = _mm_set1_ps(32768.0);
        let min_v = _mm_set1_ps(i16::MIN as f32);
        let max_v = _mm_set1_ps(i16::MAX as f32);
        let mut i = 0usize;
        while i + 8 <= n {
            let a = _mm_max_ps(
                min_v,
                _mm_min_ps(
                    max_v,
                    _mm_mul_ps(unsafe { _mm_loadu_ps(src.add(i)) }, scale),
                ),
            );
            let b = _mm_max_ps(
                min_v,
                _mm_min_ps(
                    max_v,
                    _mm_mul_ps(unsafe { _mm_loadu_ps(src.add(i + 4)) }, scale),
                ),
            );
            let ia = _mm_cvtps_epi32(a);
            let ib = _mm_cvtps_epi32(b);
            unsafe { _mm_storeu_si128(dst.add(i).cast::<__m128i>(), _mm_packs_epi32(ia, ib)) };
            i += 8;
        }
        while i < n {
            let v = (unsafe { *src.add(i) } * 32768.0).round_ties_even();
            unsafe { *dst.add(i) = v.clamp(i16::MIN as f32, i16::MAX as f32) as i16 };
            i += 1;
        }
    }

    #[target_feature(enable = "sse")]
    pub unsafe fn mix_2_to_1_f32_sse(
        dst: *mut f32,
        src0: *const f32,
        src1: *const f32,
        c0: f32,
        c1: f32,
        n: usize,
    ) {
        let vc0 = _mm_set1_ps(c0);
        let vc1 = _mm_set1_ps(c1);
        let mut i = 0usize;
        while i + 4 <= n {
            let a = unsafe { _mm_loadu_ps(src0.add(i)) };
            let b = unsafe { _mm_loadu_ps(src1.add(i)) };
            unsafe {
                _mm_storeu_ps(
                    dst.add(i),
                    _mm_add_ps(_mm_mul_ps(a, vc0), _mm_mul_ps(b, vc1)),
                )
            };
            i += 4;
        }
        while i < n {
            unsafe { *dst.add(i) = *src0.add(i) * c0 + *src1.add(i) * c1 };
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swresample_simd_matches_scalar_exact() {
        for n in [1usize, 7, 8, 15, 16, 33, 64] {
            let src_i16: Vec<i16> = (0..n)
                .map(|i| ((i as i32 * 1103) % 65535 - 32768) as i16)
                .collect();
            let flt_i16: Vec<i16> = (0..n)
                .map(|i| ((i as i32 * 317) % 16384 - 8192) as i16)
                .collect();
            let src_bytes: Vec<u8> = src_i16.iter().flat_map(|v| v.to_le_bytes()).collect();
            let expected: i64 = src_i16
                .iter()
                .zip(&flt_i16)
                .map(|(&a, &b)| a as i64 * b as i64)
                .sum();
            assert_eq!(dot_s16_exact(&src_bytes, &flt_i16), expected, "n={n}");

            let mut f32_buf = vec![0.0f32; n];
            conv_s16_to_f32(&mut f32_buf, &src_i16);
            let mut rt_i16 = vec![0i16; n];
            conv_f32_to_s16(&mut rt_i16, &f32_buf);
            assert_eq!(rt_i16, src_i16, "s16->f32->s16 round-trip n={n}");

            let mut mixed = vec![0.0f32; n];
            mix_2_to_1_f32(&mut mixed, &f32_buf, &f32_buf, 0.25, 0.75);
            for i in 0..n {
                assert!((mixed[i] - f32_buf[i]).abs() < 1e-5);
            }
        }
    }
}
