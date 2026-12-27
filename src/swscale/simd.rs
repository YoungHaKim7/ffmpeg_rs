//! Dual-architecture SIMD kernels (`aarch64` NEON + `x86_64` SSE2/AVX2) and
//! multi-threaded parallel row-slicing for `libswscale`.
//!
//! Porting the integer-exact arithmetic of:
//! * `FFmpeg/libswscale/aarch64/hscale.S` & `output.S`
//! * `FFmpeg/libswscale/x86/scale.asm` & `output.asm`
//! * `FFmpeg/libswscale/slice.c` (row-strip parallelism)
//!
//! Every SIMD kernel is **bit-exact** with its scalar reference in
//! [`super::filter`] (`h_scale8_to15` and `yuv2plane_x_8`).

use crate::util::cpu;
#[cfg(target_arch = "aarch64")]
use crate::util::cpu::AV_CPU_FLAG_NEON;
#[cfg(target_arch = "x86_64")]
use crate::util::cpu::{AV_CPU_FLAG_AVX2, AV_CPU_FLAG_SSE2, AV_CPU_FLAG_SSE4};

use super::filter::SwsFilter;

/// Minimum pixel area before spawning parallel row-slice worker threads.
const PARALLEL_PIXEL_THRESHOLD: usize = 16_384;

/// Bit-exact SIMD `hScale8To15` (`h_scale8_to15`): multiplies 8-bit source
/// pixels by 14-bit signed filter taps, accumulates in `i32`, shifts `>> 7`,
/// clamps upper bound to `32767`, and stores as `i16`.
pub(crate) fn h_scale8_to15_simd(dst: &mut [i16], src_row: &[u8], f: &SwsFilter) {
    let flags = cpu::av_get_cpu_flags() as u32;
    let fsize = f.size;
    let src_len = src_row.len();

    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 && fsize >= 8 {
        unsafe { neon::h_scale8_to15(dst, src_row, f) };
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if flags & AV_CPU_FLAG_AVX2 != 0 && fsize >= 16 {
        unsafe { x86::h_scale8_to15_avx2(dst, src_row, f) };
        return;
    } else if flags & AV_CPU_FLAG_SSE2 != 0 && fsize >= 8 {
        unsafe { x86::h_scale8_to15_sse2(dst, src_row, f) };
        return;
    }

    let _ = (flags, fsize, src_len);
    super::filter::h_scale8_to15_scalar(dst, src_row, f);
}

/// Bit-exact SIMD `yuv2planeX_8` (`yuv2plane_x_8`): vertically combines
/// `lines.len()` i16 intermediate rows using `coeffs`, initialized with
/// `64 << 12`, shifting `>> 19`, and saturating to `0..=255`.
pub(crate) fn yuv2plane_x_8_simd(dest_row: &mut [u8], lines: &[&[i16]], coeffs: &[i16]) {
    let flags = cpu::av_get_cpu_flags() as u32;
    let w = dest_row.len();

    #[cfg(target_arch = "aarch64")]
    if flags & AV_CPU_FLAG_NEON != 0 && w >= 8 {
        unsafe { neon::yuv2plane_x_8(dest_row, lines, coeffs) };
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if flags & AV_CPU_FLAG_AVX2 != 0 && w >= 8 {
        unsafe { x86::yuv2plane_x_8_avx2(dest_row, lines, coeffs) };
        return;
    } else if flags & AV_CPU_FLAG_SSE4 != 0 && w >= 4 {
        unsafe { x86::yuv2plane_x_8_sse41(dest_row, lines, coeffs) };
        return;
    }

    let _ = (flags, w);
    super::filter::yuv2plane_x_8_scalar(dest_row, lines, coeffs);
}

/// Parallel + SIMD two-pass plane scaler (`scale_plane`):
/// splits both H-pass rows and V-pass rows across `av_cpu_count()` threads
/// via `std::thread::scope` when the plane exceeds [`PARALLEL_PIXEL_THRESHOLD`].
pub(crate) fn scale_plane_parallel(
    src_plane: &[u8],
    src_ls: usize,
    src_wh: (i32, i32),
    dst_plane: &mut [u8],
    dst_ls: usize,
    h: &SwsFilter,
    v: &SwsFilter,
) {
    let (src_w, src_h) = (src_wh.0 as usize, src_wh.1 as usize);
    let dst_w = h.filter_pos.len();
    let dst_h = v.filter_pos.len();
    let mut inter = vec![0i16; src_h * dst_w];

    let nthreads = cpu::av_cpu_count().min(src_h.max(1)).min(dst_h.max(1));
    let use_parallel = nthreads > 1 && (src_h * dst_w >= PARALLEL_PIXEL_THRESHOLD);

    if !use_parallel {
        for y in 0..src_h {
            h_scale8_to15_simd(
                &mut inter[y * dst_w..(y + 1) * dst_w],
                &src_plane[y * src_ls..y * src_ls + src_w],
                h,
            );
        }
        let mut lines: Vec<&[i16]> = Vec::with_capacity(v.size);
        for yy in 0..dst_h {
            let first = (1 - v.size as i32).max(v.filter_pos[yy]).max(0) as usize;
            lines.clear();
            for j in 0..v.size {
                let y = first + j;
                if y >= src_h {
                    break;
                }
                lines.push(&inter[y * dst_w..(y + 1) * dst_w]);
            }
            yuv2plane_x_8_simd(
                &mut dst_plane[yy * dst_ls..yy * dst_ls + dst_w],
                &lines,
                v.row(yy),
            );
        }
        return;
    }

    // Pass 1: Parallel H-scale across source row bands.
    let h_rows_per = src_h.div_ceil(nthreads);
    std::thread::scope(|s| {
        for (band_idx, inter_band) in inter.chunks_mut(h_rows_per * dst_w).enumerate() {
            let y_start = band_idx * h_rows_per;
            let band_rows = inter_band.len() / dst_w;
            s.spawn(move || {
                for dy in 0..band_rows {
                    let y = y_start + dy;
                    h_scale8_to15_simd(
                        &mut inter_band[dy * dst_w..(dy + 1) * dst_w],
                        &src_plane[y * src_ls..y * src_ls + src_w],
                        h,
                    );
                }
            });
        }
    });

    // Pass 2: Parallel V-scale across destination row bands.
    let v_rows_per = dst_h.div_ceil(nthreads);
    let inter_ref: &[i16] = &inter;
    std::thread::scope(|s| {
        for (band_idx, dst_band) in dst_plane.chunks_mut(v_rows_per * dst_ls).enumerate() {
            let yy_start = band_idx * v_rows_per;
            if yy_start >= dst_h {
                break;
            }
            let band_rows = (dst_h - yy_start).min(dst_band.len() / dst_ls.max(1));
            s.spawn(move || {
                let mut lines: Vec<&[i16]> = Vec::with_capacity(v.size);
                for dy in 0..band_rows {
                    let yy = yy_start + dy;
                    let first = (1 - v.size as i32).max(v.filter_pos[yy]).max(0) as usize;
                    lines.clear();
                    for j in 0..v.size {
                        let y = first + j;
                        if y >= src_h {
                            break;
                        }
                        lines.push(&inter_ref[y * dst_w..(y + 1) * dst_w]);
                    }
                    yuv2plane_x_8_simd(
                        &mut dst_band[dy * dst_ls..dy * dst_ls + dst_w],
                        &lines,
                        v.row(yy),
                    );
                }
            });
        }
    });
}

// ===========================================================================
// AArch64 NEON kernels (FFmpeg/libswscale/aarch64/hscale.S + output.S)
// ===========================================================================

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::SwsFilter;
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn h_scale8_to15(dst: &mut [i16], src_row: &[u8], f: &SwsFilter) {
        let fsize = f.size;
        let src_len = src_row.len();
        let src_ptr = src_row.as_ptr();
        for i in 0..dst.len() {
            let src_pos = f.filter_pos[i] as usize;
            let row = f.row(i);
            let max_j = fsize.min(src_len.saturating_sub(src_pos));
            let mut acc = vdupq_n_s32(0);
            let mut j = 0usize;
            while j + 8 <= max_j {
                let s8 = unsafe { vld1_u8(src_ptr.add(src_pos + j)) };
                let s16 = vreinterpretq_s16_u16(vmovl_u8(s8));
                let c16 = unsafe { vld1q_s16(row.as_ptr().add(j)) };
                acc = vmlal_s16(acc, vget_low_s16(s16), vget_low_s16(c16));
                acc = vmlal_high_s16(acc, s16, c16);
                j += 8;
            }
            let mut val = vaddvq_s32(acc);
            while j < max_j {
                val += unsafe { *src_ptr.add(src_pos + j) as i32 * *row.get_unchecked(j) as i32 };
                j += 1;
            }
            dst[i] = (val >> 7).min(32767) as i16;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn yuv2plane_x_8(dest_row: &mut [u8], lines: &[&[i16]], coeffs: &[i16]) {
        let w = dest_row.len();
        let bias = vdupq_n_s32(64 << 12);
        let mut i = 0usize;
        while i + 8 <= w {
            let mut acc_lo = bias;
            let mut acc_hi = bias;
            for (j, line) in lines.iter().enumerate() {
                let v = unsafe { vld1q_s16(line.as_ptr().add(i)) };
                let c = vdup_n_s16(coeffs[j]);
                acc_lo = vmlal_s16(acc_lo, vget_low_s16(v), c);
                acc_hi = vmlal_s16(acc_hi, vget_high_s16(v), c);
            }
            // Arithmetic shift right by 19, narrow i32 -> i16 -> saturating u8 [0..255].
            let s_lo = vshrq_n_s32::<19>(acc_lo);
            let s_hi = vshrq_n_s32::<19>(acc_hi);
            let n16 = vcombine_s16(vqmovn_s32(s_lo), vqmovn_s32(s_hi));
            let u8x8 = vqmovun_s16(n16);
            unsafe { vst1_u8(dest_row.as_mut_ptr().add(i), u8x8) };
            i += 8;
        }
        while i < w {
            let mut val: i32 = 64 << 12;
            for (j, line) in lines.iter().enumerate() {
                val = val.wrapping_add(line[i] as i32 * coeffs[j] as i32);
            }
            dest_row[i] = (val >> 19).clamp(0, 255) as u8;
            i += 1;
        }
    }
}

// ===========================================================================
// x86_64 SSE2 / SSE4.1 / AVX2 kernels (FFmpeg/libswscale/x86/scale.asm)
// ===========================================================================

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::SwsFilter;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub unsafe fn h_scale8_to15_avx2(dst: &mut [i16], src_row: &[u8], f: &SwsFilter) {
        let fsize = f.size;
        let src_len = src_row.len();
        let src_ptr = src_row.as_ptr();
        for i in 0..dst.len() {
            let src_pos = f.filter_pos[i] as usize;
            let row = f.row(i);
            let max_j = fsize.min(src_len.saturating_sub(src_pos));
            let mut acc = _mm256_setzero_si256();
            let mut j = 0usize;
            while j + 16 <= max_j {
                let s8 = unsafe { _mm_loadu_si128(src_ptr.add(src_pos + j).cast::<__m128i>()) };
                let s16 = _mm256_cvtepu8_epi16(s8);
                let c16 = unsafe { _mm256_loadu_si256(row.as_ptr().add(j).cast::<__m256i>()) };
                let prod = _mm256_madd_epi16(s16, c16);
                acc = _mm256_add_epi32(acc, prod);
                j += 16;
            }
            let lo = _mm256_castsi256_si128(acc);
            let hi = _mm256_extracti128_si256(acc, 1);
            let mut sum4 = _mm_add_epi32(lo, hi);
            let zero = _mm_setzero_si128();
            while j + 8 <= max_j {
                let s8 = unsafe { _mm_loadl_epi64(src_ptr.add(src_pos + j).cast::<__m128i>()) };
                let s16 = _mm_unpacklo_epi8(s8, zero);
                let c16 = unsafe { _mm_loadu_si128(row.as_ptr().add(j).cast::<__m128i>()) };
                sum4 = _mm_add_epi32(sum4, _mm_madd_epi16(s16, c16));
                j += 8;
            }
            let mut lanes = [0i32; 4];
            unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast::<__m128i>(), sum4) };
            let mut val = lanes[0] + lanes[1] + lanes[2] + lanes[3];
            while j < max_j {
                val += unsafe { *src_ptr.add(src_pos + j) as i32 * *row.get_unchecked(j) as i32 };
                j += 1;
            }
            dst[i] = (val >> 7).min(32767) as i16;
        }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn h_scale8_to15_sse2(dst: &mut [i16], src_row: &[u8], f: &SwsFilter) {
        let fsize = f.size;
        let src_len = src_row.len();
        let src_ptr = src_row.as_ptr();
        let zero = _mm_setzero_si128();
        for i in 0..dst.len() {
            let src_pos = f.filter_pos[i] as usize;
            let row = f.row(i);
            let max_j = fsize.min(src_len.saturating_sub(src_pos));
            let mut acc = _mm_setzero_si128();
            let mut j = 0usize;
            while j + 8 <= max_j {
                let s8 = unsafe { _mm_loadl_epi64(src_ptr.add(src_pos + j).cast::<__m128i>()) };
                let s16 = _mm_unpacklo_epi8(s8, zero);
                let c16 = unsafe { _mm_loadu_si128(row.as_ptr().add(j).cast::<__m128i>()) };
                acc = _mm_add_epi32(acc, _mm_madd_epi16(s16, c16));
                j += 8;
            }
            let mut lanes = [0i32; 4];
            unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast::<__m128i>(), acc) };
            let mut val = lanes[0] + lanes[1] + lanes[2] + lanes[3];
            while j < max_j {
                val += unsafe { *src_ptr.add(src_pos + j) as i32 * *row.get_unchecked(j) as i32 };
                j += 1;
            }
            dst[i] = (val >> 7).min(32767) as i16;
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn yuv2plane_x_8_avx2(dest_row: &mut [u8], lines: &[&[i16]], coeffs: &[i16]) {
        let w = dest_row.len();
        let bias = _mm256_set1_epi32(64 << 12);
        let mut i = 0usize;
        while i + 8 <= w {
            let mut acc = bias;
            for (j, line) in lines.iter().enumerate() {
                let v16 = unsafe { _mm_loadu_si128(line.as_ptr().add(i).cast::<__m128i>()) };
                let v32 = _mm256_cvtepi16_epi32(v16);
                let c32 = _mm256_set1_epi32(coeffs[j] as i32);
                acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(v32, c32));
            }
            let shifted = _mm256_srai_epi32(acc, 19);
            let lo = _mm256_castsi256_si128(shifted);
            let hi = _mm256_extracti128_si256(shifted, 1);
            let p16 = _mm_packs_epi32(lo, hi);
            let p8 = _mm_packus_epi16(p16, p16);
            unsafe { _mm_storel_epi64(dest_row.as_mut_ptr().add(i).cast::<__m128i>(), p8) };
            i += 8;
        }
        while i < w {
            let mut val: i32 = 64 << 12;
            for (j, line) in lines.iter().enumerate() {
                val = val.wrapping_add(line[i] as i32 * coeffs[j] as i32);
            }
            dest_row[i] = (val >> 19).clamp(0, 255) as u8;
            i += 1;
        }
    }

    #[target_feature(enable = "sse4.1")]
    pub unsafe fn yuv2plane_x_8_sse41(dest_row: &mut [u8], lines: &[&[i16]], coeffs: &[i16]) {
        let w = dest_row.len();
        let bias = _mm_set1_epi32(64 << 12);
        let mut i = 0usize;
        while i + 4 <= w {
            let mut acc = bias;
            for (j, line) in lines.iter().enumerate() {
                let v16 = unsafe { _mm_loadl_epi64(line.as_ptr().add(i).cast::<__m128i>()) };
                let v32 = _mm_cvtepi16_epi32(v16);
                let c32 = _mm_set1_epi32(coeffs[j] as i32);
                acc = _mm_add_epi32(acc, _mm_mullo_epi32(v32, c32));
            }
            let shifted = _mm_srai_epi32(acc, 19);
            let p16 = _mm_packs_epi32(shifted, shifted);
            let p8 = _mm_packus_epi16(p16, p16);
            let val32 = _mm_cvtsi128_si32(p8) as u32;
            dest_row[i..i + 4].copy_from_slice(&val32.to_le_bytes());
            i += 4;
        }
        while i < w {
            let mut val: i32 = 64 << 12;
            for (j, line) in lines.iter().enumerate() {
                val = val.wrapping_add(line[i] as i32 * coeffs[j] as i32);
            }
            dest_row[i] = (val >> 19).clamp(0, 255) as u8;
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::swscale::filter::{ONE_H, TableScaler, init_filter, x_inc};

    #[test]
    fn swscale_simd_and_parallel_match_scalar_bit_exact() {
        let (sw, sh, dw, dh) = (256usize, 192usize, 128usize, 96usize);
        let src: Vec<u8> = (0..sw * sh)
            .map(|i| ((i * 73 + (i / sw) * 19) & 0xFF) as u8)
            .collect();
        for scaler in [
            TableScaler::Area,
            TableScaler::Gauss,
            TableScaler::Lanczos,
            TableScaler::Sinc,
            TableScaler::Spline,
        ] {
            let h = init_filter(
                x_inc(sw as i32, dw as i32),
                sw as i32,
                dw as i32,
                ONE_H,
                scaler,
                128,
                128,
            )
            .unwrap();
            let v = init_filter(
                x_inc(sh as i32, dh as i32),
                sh as i32,
                dh as i32,
                ONE_H,
                scaler,
                128,
                128,
            )
            .unwrap();

            let mut dst_simd = vec![0u8; dw * dh];
            scale_plane_parallel(&src, sw, (sw as i32, sh as i32), &mut dst_simd, dw, &h, &v);

            // Force scalar path for reference
            let mut inter = vec![0i16; sh * dw];
            for y in 0..sh {
                crate::swscale::filter::h_scale8_to15_scalar(
                    &mut inter[y * dw..(y + 1) * dw],
                    &src[y * sw..(y + 1) * sw],
                    &h,
                );
            }
            let mut dst_scalar = vec![0u8; dw * dh];
            let mut lines = Vec::with_capacity(v.size);
            for yy in 0..dh {
                let first = (1 - v.size as i32).max(v.filter_pos[yy]).max(0) as usize;
                lines.clear();
                for j in 0..v.size {
                    let y = first + j;
                    if y >= sh {
                        break;
                    }
                    lines.push(&inter[y * dw..(y + 1) * dw]);
                }
                crate::swscale::filter::yuv2plane_x_8_scalar(
                    &mut dst_scalar[yy * dw..(yy + 1) * dw],
                    &lines,
                    v.row(yy),
                );
            }
            assert_eq!(dst_simd, dst_scalar, "SIMD+parallel diverged on {scaler:?}");
        }
    }
}
