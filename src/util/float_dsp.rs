//! `libavutil/float_dsp.{h,c}` + `libavutil/aarch64/float_dsp_neon.S` +
//! `libavutil/x86/float_dsp.asm` — SIMD-accelerated floating-point vector DSP
//! kernels shared by audio codecs (AAC, MP3, Vorbis, Opus) and `swresample`.
//!
//! Dispatches at runtime based on [`crate::util::cpu::av_get_cpu_flags`]:
//! * **AArch64**: NEON (`vld1q_f32`, `vmulq_f32`, `vmlaq_f32`, `vrev64q_f32`, `vld1q_f64`)
//! * **x86_64**: AVX2 + FMA3 (`_mm256_fmadd_ps`, `_mm256_mul_ps`) and SSE/SSE2
//!   (`_mm_mul_ps`, `_mm_add_ps`, `_mm_mul_pd`)
//! * **Fallback**: exact scalar reference matching `FFmpeg/libavutil/float_dsp.c`.

use crate::util::cpu;
#[cfg(target_arch = "aarch64")]
use crate::util::cpu::AV_CPU_FLAG_NEON;
#[cfg(target_arch = "x86_64")]
use crate::util::cpu::{AV_CPU_FLAG_AVX, AV_CPU_FLAG_FMA3, AV_CPU_FLAG_SSE};

/// Runtime-dispatched `AVFloatDSPContext` (`libavutil/float_dsp.h`).
#[derive(Clone, Copy, Debug)]
pub struct FloatDspContext {
    flags: u32,
}

impl Default for FloatDspContext {
    fn default() -> Self {
        Self::new()
    }
}

impl FloatDspContext {
    /// Allocate/initialize using current `av_get_cpu_flags()`.
    pub fn new() -> Self {
        Self {
            flags: cpu::av_get_cpu_flags() as u32,
        }
    }

    /// Force a scalar-only context (useful for testing SIMD vs scalar parity).
    pub fn scalar() -> Self {
        Self { flags: 0 }
    }

    /// `dst[i] = src0[i] * src1[i]` (`vector_fmul_c`).
    pub fn vector_fmul(&self, dst: &mut [f32], src0: &[f32], src1: &[f32]) {
        let len = dst.len().min(src0.len()).min(src1.len());
        #[cfg(target_arch = "aarch64")]
        if self.flags & AV_CPU_FLAG_NEON != 0 {
            unsafe { neon::vector_fmul(dst.as_mut_ptr(), src0.as_ptr(), src1.as_ptr(), len) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.flags & AV_CPU_FLAG_AVX != 0 {
            unsafe { x86::vector_fmul_avx(dst.as_mut_ptr(), src0.as_ptr(), src1.as_ptr(), len) };
            return;
        } else if self.flags & AV_CPU_FLAG_SSE != 0 {
            unsafe { x86::vector_fmul_sse(dst.as_mut_ptr(), src0.as_ptr(), src1.as_ptr(), len) };
            return;
        }
        for i in 0..len {
            dst[i] = src0[i] * src1[i];
        }
    }

    /// `dst[i] = src0[i] * src1[i]` (`vector_dmul_c`).
    pub fn vector_dmul(&self, dst: &mut [f64], src0: &[f64], src1: &[f64]) {
        let len = dst.len().min(src0.len()).min(src1.len());
        #[cfg(target_arch = "aarch64")]
        if self.flags & AV_CPU_FLAG_NEON != 0 {
            unsafe { neon::vector_dmul(dst.as_mut_ptr(), src0.as_ptr(), src1.as_ptr(), len) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.flags & AV_CPU_FLAG_AVX != 0 {
            unsafe { x86::vector_dmul_avx(dst.as_mut_ptr(), src0.as_ptr(), src1.as_ptr(), len) };
            return;
        } else if self.flags & AV_CPU_FLAG_SSE != 0 {
            unsafe { x86::vector_dmul_sse2(dst.as_mut_ptr(), src0.as_ptr(), src1.as_ptr(), len) };
            return;
        }
        for i in 0..len {
            dst[i] = src0[i] * src1[i];
        }
    }

    /// `dst[i] += src[i] * mul` (`vector_fmac_scalar_c`).
    pub fn vector_fmac_scalar(&self, dst: &mut [f32], src: &[f32], mul: f32) {
        let len = dst.len().min(src.len());
        #[cfg(target_arch = "aarch64")]
        if self.flags & AV_CPU_FLAG_NEON != 0 {
            unsafe { neon::vector_fmac_scalar(dst.as_mut_ptr(), src.as_ptr(), mul, len) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if (self.flags & (AV_CPU_FLAG_AVX | AV_CPU_FLAG_FMA3))
            == (AV_CPU_FLAG_AVX | AV_CPU_FLAG_FMA3)
        {
            unsafe { x86::vector_fmac_scalar_fma3(dst.as_mut_ptr(), src.as_ptr(), mul, len) };
            return;
        } else if self.flags & AV_CPU_FLAG_SSE != 0 {
            unsafe { x86::vector_fmac_scalar_sse(dst.as_mut_ptr(), src.as_ptr(), mul, len) };
            return;
        }
        for i in 0..len {
            dst[i] += src[i] * mul;
        }
    }

    /// `dst[i] = src[i] * mul` (`vector_fmul_scalar_c`).
    pub fn vector_fmul_scalar(&self, dst: &mut [f32], src: &[f32], mul: f32) {
        let len = dst.len().min(src.len());
        #[cfg(target_arch = "aarch64")]
        if self.flags & AV_CPU_FLAG_NEON != 0 {
            unsafe { neon::vector_fmul_scalar(dst.as_mut_ptr(), src.as_ptr(), mul, len) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.flags & AV_CPU_FLAG_AVX != 0 {
            unsafe { x86::vector_fmul_scalar_avx(dst.as_mut_ptr(), src.as_ptr(), mul, len) };
            return;
        } else if self.flags & AV_CPU_FLAG_SSE != 0 {
            unsafe { x86::vector_fmul_scalar_sse(dst.as_mut_ptr(), src.as_ptr(), mul, len) };
            return;
        }
        for i in 0..len {
            dst[i] = src[i] * mul;
        }
    }

    /// `dst[i] = src0[i] * src1[i] + src2[i]` (`vector_fmul_add_c`).
    pub fn vector_fmul_add(&self, dst: &mut [f32], src0: &[f32], src1: &[f32], src2: &[f32]) {
        let len = dst.len().min(src0.len()).min(src1.len()).min(src2.len());
        #[cfg(target_arch = "aarch64")]
        if self.flags & AV_CPU_FLAG_NEON != 0 {
            unsafe {
                neon::vector_fmul_add(
                    dst.as_mut_ptr(),
                    src0.as_ptr(),
                    src1.as_ptr(),
                    src2.as_ptr(),
                    len,
                )
            };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if (self.flags & (AV_CPU_FLAG_AVX | AV_CPU_FLAG_FMA3))
            == (AV_CPU_FLAG_AVX | AV_CPU_FLAG_FMA3)
        {
            unsafe {
                x86::vector_fmul_add_fma3(
                    dst.as_mut_ptr(),
                    src0.as_ptr(),
                    src1.as_ptr(),
                    src2.as_ptr(),
                    len,
                )
            };
            return;
        } else if self.flags & AV_CPU_FLAG_SSE != 0 {
            unsafe {
                x86::vector_fmul_add_sse(
                    dst.as_mut_ptr(),
                    src0.as_ptr(),
                    src1.as_ptr(),
                    src2.as_ptr(),
                    len,
                )
            };
            return;
        }
        for i in 0..len {
            dst[i] = src0[i] * src1[i] + src2[i];
        }
    }

    /// `dst[i] = src0[i] * src1[len - 1 - i]` (`vector_fmul_reverse_c`).
    pub fn vector_fmul_reverse(&self, dst: &mut [f32], src0: &[f32], src1: &[f32]) {
        let len = dst.len().min(src0.len()).min(src1.len());
        #[cfg(target_arch = "aarch64")]
        if self.flags & AV_CPU_FLAG_NEON != 0 {
            unsafe {
                neon::vector_fmul_reverse(dst.as_mut_ptr(), src0.as_ptr(), src1.as_ptr(), len)
            };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.flags & AV_CPU_FLAG_SSE != 0 {
            unsafe {
                x86::vector_fmul_reverse_sse(dst.as_mut_ptr(), src0.as_ptr(), src1.as_ptr(), len)
            };
            return;
        }
        for i in 0..len {
            dst[i] = src0[i] * src1[len - 1 - i];
        }
    }

    /// Overlapping IMDCT windowing (`vector_fmul_window_c`, `float_dsp.c:69-87`):
    /// `dst` and `win` have length `2 * half_len`, `src0` and `src1` have length `half_len`.
    pub fn vector_fmul_window(
        &self,
        dst: &mut [f32],
        src0: &[f32],
        src1: &[f32],
        win: &[f32],
        half_len: usize,
    ) {
        assert!(dst.len() >= 2 * half_len && win.len() >= 2 * half_len);
        assert!(src0.len() >= half_len && src1.len() >= half_len);
        #[cfg(target_arch = "aarch64")]
        if self.flags & AV_CPU_FLAG_NEON != 0 {
            unsafe {
                neon::vector_fmul_window(
                    dst.as_mut_ptr(),
                    src0.as_ptr(),
                    src1.as_ptr(),
                    win.as_ptr(),
                    half_len,
                )
            };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.flags & AV_CPU_FLAG_SSE != 0 {
            unsafe {
                x86::vector_fmul_window_sse(
                    dst.as_mut_ptr(),
                    src0.as_ptr(),
                    src1.as_ptr(),
                    win.as_ptr(),
                    half_len,
                )
            };
            return;
        }
        for i in 0..half_len {
            let j = half_len - 1 - i;
            let s0 = src0[i];
            let s1 = src1[j];
            let wi = win[i];
            let wj = win[half_len + j];
            dst[i] = s0 * wj - s1 * wi;
            dst[half_len + j] = s0 * wi + s1 * wj;
        }
    }

    /// In-place butterfly: `(v1[i], v2[i]) = (v1[i] + v2[i], v1[i] - v2[i])` (`butterflies_float_c`).
    pub fn butterflies_float(&self, v1: &mut [f32], v2: &mut [f32]) {
        let len = v1.len().min(v2.len());
        #[cfg(target_arch = "aarch64")]
        if self.flags & AV_CPU_FLAG_NEON != 0 {
            unsafe { neon::butterflies_float(v1.as_mut_ptr(), v2.as_mut_ptr(), len) };
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.flags & AV_CPU_FLAG_AVX != 0 {
            unsafe { x86::butterflies_float_avx(v1.as_mut_ptr(), v2.as_mut_ptr(), len) };
            return;
        } else if self.flags & AV_CPU_FLAG_SSE != 0 {
            unsafe { x86::butterflies_float_sse(v1.as_mut_ptr(), v2.as_mut_ptr(), len) };
            return;
        }
        for i in 0..len {
            let t = v1[i] - v2[i];
            v1[i] += v2[i];
            v2[i] = t;
        }
    }

    /// Dot product `sum(v1[i] * v2[i])` (`scalarproduct_float_c`).
    pub fn scalarproduct_float(&self, v1: &[f32], v2: &[f32]) -> f32 {
        let len = v1.len().min(v2.len());
        #[cfg(target_arch = "aarch64")]
        if self.flags & AV_CPU_FLAG_NEON != 0 {
            return unsafe { neon::scalarproduct_float(v1.as_ptr(), v2.as_ptr(), len) };
        }
        #[cfg(target_arch = "x86_64")]
        if (self.flags & (AV_CPU_FLAG_AVX | AV_CPU_FLAG_FMA3))
            == (AV_CPU_FLAG_AVX | AV_CPU_FLAG_FMA3)
        {
            return unsafe { x86::scalarproduct_float_fma3(v1.as_ptr(), v2.as_ptr(), len) };
        } else if self.flags & AV_CPU_FLAG_SSE != 0 {
            return unsafe { x86::scalarproduct_float_sse(v1.as_ptr(), v2.as_ptr(), len) };
        }
        let mut sum = 0.0f32;
        for i in 0..len {
            sum += v1[i] * v2[i];
        }
        sum
    }

    /// Double-precision dot product (`ff_scalarproduct_double_c`).
    pub fn scalarproduct_double(&self, v1: &[f64], v2: &[f64]) -> f64 {
        let len = v1.len().min(v2.len());
        #[cfg(target_arch = "aarch64")]
        if self.flags & AV_CPU_FLAG_NEON != 0 {
            return unsafe { neon::scalarproduct_double(v1.as_ptr(), v2.as_ptr(), len) };
        }
        #[cfg(target_arch = "x86_64")]
        if (self.flags & (AV_CPU_FLAG_AVX | AV_CPU_FLAG_FMA3))
            == (AV_CPU_FLAG_AVX | AV_CPU_FLAG_FMA3)
        {
            return unsafe { x86::scalarproduct_double_fma3(v1.as_ptr(), v2.as_ptr(), len) };
        } else if self.flags & AV_CPU_FLAG_SSE != 0 {
            return unsafe { x86::scalarproduct_double_sse2(v1.as_ptr(), v2.as_ptr(), len) };
        }
        let mut sum = 0.0f64;
        for i in 0..len {
            sum += v1[i] * v2[i];
        }
        sum
    }
}

// ===========================================================================
// AArch64 NEON kernels (porting FFmpeg/libavutil/aarch64/float_dsp_neon.S)
// ===========================================================================

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn vector_fmul(dst: *mut f32, src0: *const f32, src1: *const f32, len: usize) {
        let mut i = 0;
        while i + 8 <= len {
            let a0 = unsafe { vld1q_f32(src0.add(i)) };
            let b0 = unsafe { vld1q_f32(src1.add(i)) };
            let a1 = unsafe { vld1q_f32(src0.add(i + 4)) };
            let b1 = unsafe { vld1q_f32(src1.add(i + 4)) };
            unsafe {
                vst1q_f32(dst.add(i), vmulq_f32(a0, b0));
                vst1q_f32(dst.add(i + 4), vmulq_f32(a1, b1));
            }
            i += 8;
        }
        while i + 4 <= len {
            let a = unsafe { vld1q_f32(src0.add(i)) };
            let b = unsafe { vld1q_f32(src1.add(i)) };
            unsafe { vst1q_f32(dst.add(i), vmulq_f32(a, b)) };
            i += 4;
        }
        while i < len {
            unsafe { *dst.add(i) = *src0.add(i) * *src1.add(i) };
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn vector_dmul(dst: *mut f64, src0: *const f64, src1: *const f64, len: usize) {
        let mut i = 0;
        while i + 4 <= len {
            let a0 = unsafe { vld1q_f64(src0.add(i)) };
            let b0 = unsafe { vld1q_f64(src1.add(i)) };
            let a1 = unsafe { vld1q_f64(src0.add(i + 2)) };
            let b1 = unsafe { vld1q_f64(src1.add(i + 2)) };
            unsafe {
                vst1q_f64(dst.add(i), vmulq_f64(a0, b0));
                vst1q_f64(dst.add(i + 2), vmulq_f64(a1, b1));
            }
            i += 4;
        }
        while i < len {
            unsafe { *dst.add(i) = *src0.add(i) * *src1.add(i) };
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn vector_fmac_scalar(dst: *mut f32, src: *const f32, mul: f32, len: usize) {
        let vm = vdupq_n_f32(mul);
        let mut i = 0;
        while i + 8 <= len {
            let d0 = unsafe { vld1q_f32(dst.add(i)) };
            let s0 = unsafe { vld1q_f32(src.add(i)) };
            let d1 = unsafe { vld1q_f32(dst.add(i + 4)) };
            let s1 = unsafe { vld1q_f32(src.add(i + 4)) };
            unsafe {
                vst1q_f32(dst.add(i), vaddq_f32(d0, vmulq_f32(s0, vm)));
                vst1q_f32(dst.add(i + 4), vaddq_f32(d1, vmulq_f32(s1, vm)));
            }
            i += 8;
        }
        while i + 4 <= len {
            let d = unsafe { vld1q_f32(dst.add(i)) };
            let s = unsafe { vld1q_f32(src.add(i)) };
            unsafe { vst1q_f32(dst.add(i), vaddq_f32(d, vmulq_f32(s, vm))) };
            i += 4;
        }
        while i < len {
            unsafe { *dst.add(i) += *src.add(i) * mul };
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn vector_fmul_scalar(dst: *mut f32, src: *const f32, mul: f32, len: usize) {
        let vm = vdupq_n_f32(mul);
        let mut i = 0;
        while i + 8 <= len {
            let s0 = unsafe { vld1q_f32(src.add(i)) };
            let s1 = unsafe { vld1q_f32(src.add(i + 4)) };
            unsafe {
                vst1q_f32(dst.add(i), vmulq_f32(s0, vm));
                vst1q_f32(dst.add(i + 4), vmulq_f32(s1, vm));
            }
            i += 8;
        }
        while i + 4 <= len {
            let s = unsafe { vld1q_f32(src.add(i)) };
            unsafe { vst1q_f32(dst.add(i), vmulq_f32(s, vm)) };
            i += 4;
        }
        while i < len {
            unsafe { *dst.add(i) = *src.add(i) * mul };
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn vector_fmul_add(
        dst: *mut f32,
        src0: *const f32,
        src1: *const f32,
        src2: *const f32,
        len: usize,
    ) {
        let mut i = 0;
        while i + 4 <= len {
            let a = unsafe { vld1q_f32(src0.add(i)) };
            let b = unsafe { vld1q_f32(src1.add(i)) };
            let c = unsafe { vld1q_f32(src2.add(i)) };
            unsafe { vst1q_f32(dst.add(i), vaddq_f32(vmulq_f32(a, b), c)) };
            i += 4;
        }
        while i < len {
            unsafe { *dst.add(i) = *src0.add(i) * *src1.add(i) + *src2.add(i) };
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    unsafe fn rev4(v: float32x4_t) -> float32x4_t {
        let swapped = vrev64q_f32(v);
        vextq_f32(swapped, swapped, 2)
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn vector_fmul_reverse(
        dst: *mut f32,
        src0: *const f32,
        src1: *const f32,
        len: usize,
    ) {
        let mut i = 0;
        while i + 4 <= len {
            let a = unsafe { vld1q_f32(src0.add(i)) };
            let b = unsafe { rev4(vld1q_f32(src1.add(len - i - 4))) };
            unsafe { vst1q_f32(dst.add(i), vmulq_f32(a, b)) };
            i += 4;
        }
        while i < len {
            unsafe { *dst.add(i) = *src0.add(i) * *src1.add(len - 1 - i) };
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn vector_fmul_window(
        dst: *mut f32,
        src0: *const f32,
        src1: *const f32,
        win: *const f32,
        half_len: usize,
    ) {
        let mut i = 0;
        while i + 4 <= half_len {
            let j_lo = half_len - i - 4;
            let s0 = unsafe { vld1q_f32(src0.add(i)) };
            let s1 = unsafe { rev4(vld1q_f32(src1.add(j_lo))) };
            let wi = unsafe { vld1q_f32(win.add(i)) };
            let wj = unsafe { rev4(vld1q_f32(win.add(half_len + j_lo))) };
            let d_lo = vsubq_f32(vmulq_f32(s0, wj), vmulq_f32(s1, wi));
            let d_hi = vaddq_f32(vmulq_f32(s0, wi), vmulq_f32(s1, wj));
            unsafe {
                vst1q_f32(dst.add(i), d_lo);
                vst1q_f32(dst.add(half_len + j_lo), rev4(d_hi));
            }
            i += 4;
        }
        while i < half_len {
            let j = half_len - 1 - i;
            unsafe {
                let s0 = *src0.add(i);
                let s1 = *src1.add(j);
                let wi = *win.add(i);
                let wj = *win.add(half_len + j);
                *dst.add(i) = s0 * wj - s1 * wi;
                *dst.add(half_len + j) = s0 * wi + s1 * wj;
            }
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn butterflies_float(v1: *mut f32, v2: *mut f32, len: usize) {
        let mut i = 0;
        while i + 4 <= len {
            let a = unsafe { vld1q_f32(v1.add(i)) };
            let b = unsafe { vld1q_f32(v2.add(i)) };
            unsafe {
                vst1q_f32(v1.add(i), vaddq_f32(a, b));
                vst1q_f32(v2.add(i), vsubq_f32(a, b));
            }
            i += 4;
        }
        while i < len {
            unsafe {
                let a = *v1.add(i);
                let b = *v2.add(i);
                *v1.add(i) = a + b;
                *v2.add(i) = a - b;
            }
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn scalarproduct_float(v1: *const f32, v2: *const f32, len: usize) -> f32 {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 8 <= len {
            let a0 = unsafe { vld1q_f32(v1.add(i)) };
            let b0 = unsafe { vld1q_f32(v2.add(i)) };
            let a1 = unsafe { vld1q_f32(v1.add(i + 4)) };
            let b1 = unsafe { vld1q_f32(v2.add(i + 4)) };
            acc0 = vaddq_f32(acc0, vmulq_f32(a0, b0));
            acc1 = vaddq_f32(acc1, vmulq_f32(a1, b1));
            i += 8;
        }
        acc0 = vaddq_f32(acc0, acc1);
        while i + 4 <= len {
            let a = unsafe { vld1q_f32(v1.add(i)) };
            let b = unsafe { vld1q_f32(v2.add(i)) };
            acc0 = vaddq_f32(acc0, vmulq_f32(a, b));
            i += 4;
        }
        let mut sum = vaddvq_f32(acc0);
        while i < len {
            sum += unsafe { *v1.add(i) * *v2.add(i) };
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn scalarproduct_double(v1: *const f64, v2: *const f64, len: usize) -> f64 {
        let mut acc = vdupq_n_f64(0.0);
        let mut i = 0;
        while i + 2 <= len {
            let a = unsafe { vld1q_f64(v1.add(i)) };
            let b = unsafe { vld1q_f64(v2.add(i)) };
            acc = vaddq_f64(acc, vmulq_f64(a, b));
            i += 2;
        }
        let mut sum = vaddvq_f64(acc);
        while i < len {
            sum += unsafe { *v1.add(i) * *v2.add(i) };
            i += 1;
        }
        sum
    }
}

// ===========================================================================
// x86_64 SSE / SSE2 / AVX / FMA3 kernels (porting FFmpeg/libavutil/x86/float_dsp.asm)
// ===========================================================================

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx")]
    pub unsafe fn vector_fmul_avx(dst: *mut f32, src0: *const f32, src1: *const f32, len: usize) {
        let mut i = 0;
        while i + 8 <= len {
            let a = unsafe { _mm256_loadu_ps(src0.add(i)) };
            let b = unsafe { _mm256_loadu_ps(src1.add(i)) };
            unsafe { _mm256_storeu_ps(dst.add(i), _mm256_mul_ps(a, b)) };
            i += 8;
        }
        if i < len {
            unsafe { vector_fmul_sse(dst.add(i), src0.add(i), src1.add(i), len - i) };
        }
    }

    #[target_feature(enable = "sse")]
    pub unsafe fn vector_fmul_sse(dst: *mut f32, src0: *const f32, src1: *const f32, len: usize) {
        let mut i = 0;
        while i + 4 <= len {
            let a = unsafe { _mm_loadu_ps(src0.add(i)) };
            let b = unsafe { _mm_loadu_ps(src1.add(i)) };
            unsafe { _mm_storeu_ps(dst.add(i), _mm_mul_ps(a, b)) };
            i += 4;
        }
        while i < len {
            unsafe { *dst.add(i) = *src0.add(i) * *src1.add(i) };
            i += 1;
        }
    }

    #[target_feature(enable = "avx")]
    pub unsafe fn vector_dmul_avx(dst: *mut f64, src0: *const f64, src1: *const f64, len: usize) {
        let mut i = 0;
        while i + 4 <= len {
            let a = unsafe { _mm256_loadu_pd(src0.add(i)) };
            let b = unsafe { _mm256_loadu_pd(src1.add(i)) };
            unsafe { _mm256_storeu_pd(dst.add(i), _mm256_mul_pd(a, b)) };
            i += 4;
        }
        if i < len {
            unsafe { vector_dmul_sse2(dst.add(i), src0.add(i), src1.add(i), len - i) };
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn vector_dmul_sse2(dst: *mut f64, src0: *const f64, src1: *const f64, len: usize) {
        let mut i = 0;
        while i + 2 <= len {
            let a = unsafe { _mm_loadu_pd(src0.add(i)) };
            let b = unsafe { _mm_loadu_pd(src1.add(i)) };
            unsafe { _mm_storeu_pd(dst.add(i), _mm_mul_pd(a, b)) };
            i += 2;
        }
        while i < len {
            unsafe { *dst.add(i) = *src0.add(i) * *src1.add(i) };
            i += 1;
        }
    }

    #[target_feature(enable = "avx,fma")]
    pub unsafe fn vector_fmac_scalar_fma3(dst: *mut f32, src: *const f32, mul: f32, len: usize) {
        let vm = _mm256_set1_ps(mul);
        let mut i = 0;
        while i + 8 <= len {
            let d = unsafe { _mm256_loadu_ps(dst.add(i)) };
            let s = unsafe { _mm256_loadu_ps(src.add(i)) };
            unsafe { _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(s, vm, d)) };
            i += 8;
        }
        if i < len {
            unsafe { vector_fmac_scalar_sse(dst.add(i), src.add(i), mul, len - i) };
        }
    }

    #[target_feature(enable = "sse")]
    pub unsafe fn vector_fmac_scalar_sse(dst: *mut f32, src: *const f32, mul: f32, len: usize) {
        let vm = _mm_set1_ps(mul);
        let mut i = 0;
        while i + 4 <= len {
            let d = unsafe { _mm_loadu_ps(dst.add(i)) };
            let s = unsafe { _mm_loadu_ps(src.add(i)) };
            unsafe { _mm_storeu_ps(dst.add(i), _mm_add_ps(d, _mm_mul_ps(s, vm))) };
            i += 4;
        }
        while i < len {
            unsafe { *dst.add(i) += *src.add(i) * mul };
            i += 1;
        }
    }

    #[target_feature(enable = "avx")]
    pub unsafe fn vector_fmul_scalar_avx(dst: *mut f32, src: *const f32, mul: f32, len: usize) {
        let vm = _mm256_set1_ps(mul);
        let mut i = 0;
        while i + 8 <= len {
            let s = unsafe { _mm256_loadu_ps(src.add(i)) };
            unsafe { _mm256_storeu_ps(dst.add(i), _mm256_mul_ps(s, vm)) };
            i += 8;
        }
        if i < len {
            unsafe { vector_fmul_scalar_sse(dst.add(i), src.add(i), mul, len - i) };
        }
    }

    #[target_feature(enable = "sse")]
    pub unsafe fn vector_fmul_scalar_sse(dst: *mut f32, src: *const f32, mul: f32, len: usize) {
        let vm = _mm_set1_ps(mul);
        let mut i = 0;
        while i + 4 <= len {
            let s = unsafe { _mm_loadu_ps(src.add(i)) };
            unsafe { _mm_storeu_ps(dst.add(i), _mm_mul_ps(s, vm)) };
            i += 4;
        }
        while i < len {
            unsafe { *dst.add(i) = *src.add(i) * mul };
            i += 1;
        }
    }

    #[target_feature(enable = "avx,fma")]
    pub unsafe fn vector_fmul_add_fma3(
        dst: *mut f32,
        src0: *const f32,
        src1: *const f32,
        src2: *const f32,
        len: usize,
    ) {
        let mut i = 0;
        while i + 8 <= len {
            let a = unsafe { _mm256_loadu_ps(src0.add(i)) };
            let b = unsafe { _mm256_loadu_ps(src1.add(i)) };
            let c = unsafe { _mm256_loadu_ps(src2.add(i)) };
            unsafe { _mm256_storeu_ps(dst.add(i), _mm256_fmadd_ps(a, b, c)) };
            i += 8;
        }
        if i < len {
            unsafe {
                vector_fmul_add_sse(dst.add(i), src0.add(i), src1.add(i), src2.add(i), len - i)
            };
        }
    }

    #[target_feature(enable = "sse")]
    pub unsafe fn vector_fmul_add_sse(
        dst: *mut f32,
        src0: *const f32,
        src1: *const f32,
        src2: *const f32,
        len: usize,
    ) {
        let mut i = 0;
        while i + 4 <= len {
            let a = unsafe { _mm_loadu_ps(src0.add(i)) };
            let b = unsafe { _mm_loadu_ps(src1.add(i)) };
            let c = unsafe { _mm_loadu_ps(src2.add(i)) };
            unsafe { _mm_storeu_ps(dst.add(i), _mm_add_ps(_mm_mul_ps(a, b), c)) };
            i += 4;
        }
        while i < len {
            unsafe { *dst.add(i) = *src0.add(i) * *src1.add(i) + *src2.add(i) };
            i += 1;
        }
    }

    #[target_feature(enable = "sse")]
    pub unsafe fn vector_fmul_reverse_sse(
        dst: *mut f32,
        src0: *const f32,
        src1: *const f32,
        len: usize,
    ) {
        let mut i = 0;
        while i + 4 <= len {
            let a = unsafe { _mm_loadu_ps(src0.add(i)) };
            let b_raw = unsafe { _mm_loadu_ps(src1.add(len - i - 4)) };
            let b = _mm_shuffle_ps(b_raw, b_raw, 0b00_01_10_11);
            unsafe { _mm_storeu_ps(dst.add(i), _mm_mul_ps(a, b)) };
            i += 4;
        }
        while i < len {
            unsafe { *dst.add(i) = *src0.add(i) * *src1.add(len - 1 - i) };
            i += 1;
        }
    }

    #[target_feature(enable = "sse")]
    pub unsafe fn vector_fmul_window_sse(
        dst: *mut f32,
        src0: *const f32,
        src1: *const f32,
        win: *const f32,
        half_len: usize,
    ) {
        let mut i = 0;
        while i + 4 <= half_len {
            let j_lo = half_len - i - 4;
            let s0 = unsafe { _mm_loadu_ps(src0.add(i)) };
            let s1_raw = unsafe { _mm_loadu_ps(src1.add(j_lo)) };
            let s1 = _mm_shuffle_ps(s1_raw, s1_raw, 0b00_01_10_11);
            let wi = unsafe { _mm_loadu_ps(win.add(i)) };
            let wj_raw = unsafe { _mm_loadu_ps(win.add(half_len + j_lo)) };
            let wj = _mm_shuffle_ps(wj_raw, wj_raw, 0b00_01_10_11);
            let d_lo = _mm_sub_ps(_mm_mul_ps(s0, wj), _mm_mul_ps(s1, wi));
            let d_hi = _mm_add_ps(_mm_mul_ps(s0, wi), _mm_mul_ps(s1, wj));
            let d_hi_rev = _mm_shuffle_ps(d_hi, d_hi, 0b00_01_10_11);
            unsafe {
                _mm_storeu_ps(dst.add(i), d_lo);
                _mm_storeu_ps(dst.add(half_len + j_lo), d_hi_rev);
            }
            i += 4;
        }
        while i < half_len {
            let j = half_len - 1 - i;
            unsafe {
                let s0 = *src0.add(i);
                let s1 = *src1.add(j);
                let wi = *win.add(i);
                let wj = *win.add(half_len + j);
                *dst.add(i) = s0 * wj - s1 * wi;
                *dst.add(half_len + j) = s0 * wi + s1 * wj;
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx")]
    pub unsafe fn butterflies_float_avx(v1: *mut f32, v2: *mut f32, len: usize) {
        let mut i = 0;
        while i + 8 <= len {
            let a = unsafe { _mm256_loadu_ps(v1.add(i)) };
            let b = unsafe { _mm256_loadu_ps(v2.add(i)) };
            unsafe {
                _mm256_storeu_ps(v1.add(i), _mm256_add_ps(a, b));
                _mm256_storeu_ps(v2.add(i), _mm256_sub_ps(a, b));
            }
            i += 8;
        }
        if i < len {
            unsafe { butterflies_float_sse(v1.add(i), v2.add(i), len - i) };
        }
    }

    #[target_feature(enable = "sse")]
    pub unsafe fn butterflies_float_sse(v1: *mut f32, v2: *mut f32, len: usize) {
        let mut i = 0;
        while i + 4 <= len {
            let a = unsafe { _mm_loadu_ps(v1.add(i)) };
            let b = unsafe { _mm_loadu_ps(v2.add(i)) };
            unsafe {
                _mm_storeu_ps(v1.add(i), _mm_add_ps(a, b));
                _mm_storeu_ps(v2.add(i), _mm_sub_ps(a, b));
            }
            i += 4;
        }
        while i < len {
            unsafe {
                let a = *v1.add(i);
                let b = *v2.add(i);
                *v1.add(i) = a + b;
                *v2.add(i) = a - b;
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx,fma")]
    pub unsafe fn scalarproduct_float_fma3(v1: *const f32, v2: *const f32, len: usize) -> f32 {
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i + 8 <= len {
            let a = unsafe { _mm256_loadu_ps(v1.add(i)) };
            let b = unsafe { _mm256_loadu_ps(v2.add(i)) };
            acc = _mm256_fmadd_ps(a, b, acc);
            i += 8;
        }
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let s4 = _mm_add_ps(lo, hi);
        let mut tmp = [0.0f32; 4];
        unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), s4) };
        let mut sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
        while i < len {
            sum += unsafe { *v1.add(i) * *v2.add(i) };
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "sse")]
    pub unsafe fn scalarproduct_float_sse(v1: *const f32, v2: *const f32, len: usize) -> f32 {
        let mut acc = _mm_setzero_ps();
        let mut i = 0;
        while i + 4 <= len {
            let a = unsafe { _mm_loadu_ps(v1.add(i)) };
            let b = unsafe { _mm_loadu_ps(v2.add(i)) };
            acc = _mm_add_ps(acc, _mm_mul_ps(a, b));
            i += 4;
        }
        let mut tmp = [0.0f32; 4];
        unsafe { _mm_storeu_ps(tmp.as_mut_ptr(), acc) };
        let mut sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
        while i < len {
            sum += unsafe { *v1.add(i) * *v2.add(i) };
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "avx,fma")]
    pub unsafe fn scalarproduct_double_fma3(v1: *const f64, v2: *const f64, len: usize) -> f64 {
        let mut acc = _mm256_setzero_pd();
        let mut i = 0;
        while i + 4 <= len {
            let a = unsafe { _mm256_loadu_pd(v1.add(i)) };
            let b = unsafe { _mm256_loadu_pd(v2.add(i)) };
            acc = _mm256_fmadd_pd(a, b, acc);
            i += 4;
        }
        let lo = _mm256_castpd256_pd128(acc);
        let hi = _mm256_extractf128_pd(acc, 1);
        let s2 = _mm_add_pd(lo, hi);
        let mut tmp = [0.0f64; 2];
        unsafe { _mm_storeu_pd(tmp.as_mut_ptr(), s2) };
        let mut sum = tmp[0] + tmp[1];
        while i < len {
            sum += unsafe { *v1.add(i) * *v2.add(i) };
            i += 1;
        }
        sum
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn scalarproduct_double_sse2(v1: *const f64, v2: *const f64, len: usize) -> f64 {
        let mut acc = _mm_setzero_pd();
        let mut i = 0;
        while i + 2 <= len {
            let a = unsafe { _mm_loadu_pd(v1.add(i)) };
            let b = unsafe { _mm_loadu_pd(v2.add(i)) };
            acc = _mm_add_pd(acc, _mm_mul_pd(a, b));
            i += 2;
        }
        let mut tmp = [0.0f64; 2];
        unsafe { _mm_storeu_pd(tmp.as_mut_ptr(), acc) };
        let mut sum = tmp[0] + tmp[1];
        while i < len {
            sum += unsafe { *v1.add(i) * *v2.add(i) };
            i += 1;
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_matches_scalar_across_all_float_dsp_ops() {
        let simd = FloatDspContext::new();
        let scalar = FloatDspContext::scalar();

        for len in [0usize, 1, 3, 4, 7, 8, 15, 37, 128] {
            let a: Vec<f32> = (0..len).map(|i| (i as f32 * 0.13) - 3.5).collect();
            let b: Vec<f32> = (0..len).map(|i| (i as f32 * -0.07) + 1.25).collect();
            let c: Vec<f32> = (0..len).map(|i| (i as f32 * 0.05) + 0.5).collect();

            let (mut d_simd, mut d_sc) = (vec![0.0; len], vec![0.0; len]);
            simd.vector_fmul(&mut d_simd, &a, &b);
            scalar.vector_fmul(&mut d_sc, &a, &b);
            for (x, y) in d_simd.iter().zip(&d_sc) {
                assert!((x - y).abs() < 1e-5, "fmul len={len}: {x} vs {y}");
            }

            let (mut m_simd, mut m_sc) = (c.clone(), c.clone());
            simd.vector_fmac_scalar(&mut m_simd, &a, 2.75);
            scalar.vector_fmac_scalar(&mut m_sc, &a, 2.75);
            for (x, y) in m_simd.iter().zip(&m_sc) {
                assert!((x - y).abs() < 1e-4, "fmac len={len}: {x} vs {y}");
            }

            simd.vector_fmul_scalar(&mut d_simd, &a, -0.5);
            scalar.vector_fmul_scalar(&mut d_sc, &a, -0.5);
            for (x, y) in d_simd.iter().zip(&d_sc) {
                assert!((x - y).abs() < 1e-5, "fmul_scalar len={len}: {x} vs {y}");
            }

            simd.vector_fmul_add(&mut d_simd, &a, &b, &c);
            scalar.vector_fmul_add(&mut d_sc, &a, &b, &c);
            for (x, y) in d_simd.iter().zip(&d_sc) {
                assert!((x - y).abs() < 1e-4, "fmul_add len={len}: {x} vs {y}");
            }

            simd.vector_fmul_reverse(&mut d_simd, &a, &b);
            scalar.vector_fmul_reverse(&mut d_sc, &a, &b);
            for (x, y) in d_simd.iter().zip(&d_sc) {
                assert!((x - y).abs() < 1e-5, "fmul_rev len={len}: {x} vs {y}");
            }

            let (mut b1_s, mut b2_s) = (a.clone(), b.clone());
            let (mut b1_c, mut b2_c) = (a.clone(), b.clone());
            simd.butterflies_float(&mut b1_s, &mut b2_s);
            scalar.butterflies_float(&mut b1_c, &mut b2_c);
            for i in 0..len {
                assert!((b1_s[i] - b1_c[i]).abs() < 1e-5);
                assert!((b2_s[i] - b2_c[i]).abs() < 1e-5);
            }

            let dot_s = simd.scalarproduct_float(&a, &b);
            let dot_c = scalar.scalarproduct_float(&a, &b);
            assert!(
                (dot_s - dot_c).abs() < 1e-3,
                "dot_f32 len={len}: {dot_s} vs {dot_c}"
            );

            let ad: Vec<f64> = a.iter().map(|&v| v as f64).collect();
            let bd: Vec<f64> = b.iter().map(|&v| v as f64).collect();
            let (mut dd_s, mut dd_c) = (vec![0.0; len], vec![0.0; len]);
            simd.vector_dmul(&mut dd_s, &ad, &bd);
            scalar.vector_dmul(&mut dd_c, &ad, &bd);
            for (x, y) in dd_s.iter().zip(&dd_c) {
                assert!((x - y).abs() < 1e-12);
            }
            let dot_ds = simd.scalarproduct_double(&ad, &bd);
            let dot_dc = scalar.scalarproduct_double(&ad, &bd);
            assert!((dot_ds - dot_dc).abs() < 1e-9);

            if len > 0 {
                let win: Vec<f32> = (0..2 * len).map(|i| (i as f32 + 1.0) * 0.01).collect();
                let (mut w_s, mut w_c) = (vec![0.0; 2 * len], vec![0.0; 2 * len]);
                simd.vector_fmul_window(&mut w_s, &a, &b, &win, len);
                scalar.vector_fmul_window(&mut w_c, &a, &b, &win, len);
                for (x, y) in w_s.iter().zip(&w_c) {
                    assert!((x - y).abs() < 1e-4, "window len={len}: {x} vs {y}");
                }
            }
        }
    }
}
