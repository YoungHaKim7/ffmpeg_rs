//! VP9 DSP kernels — literal port of `FFmpeg/libavcodec/vp9dsp_template.c`
//! covering 8-bit, 10-bit, and 12-bit pixels with dual-arch AArch64 NEON and
//! x86_64 SSE2 SIMD hot paths:
//!
//! - Intra prediction (`4×4`, `8×8`, `16×16`, `32×32` × all 15 modes)
//! - Inverse 2D transforms (`idct`/`iadst` 4/8/16, `idct` 32, lossless `iwht` 4)
//! - Sub-pixel 8-tap (`smooth`/`regular`/`sharp`) & bilinear MC (`put`/`avg`,
//!   unscaled & scaled) + emulated edge MC
//! - Loop filters (4/8/16-wide H & V, `mix2`, `16×16`)

use super::tables::*;

/// Sealed pixel trait unifying 8-bit (`u8`) and 10/12-bit (`u16`) VP9 planes.
pub trait Vp9Pixel: Copy + Default + 'static {
    fn to_i32(self) -> i32;
    fn from_i32_clip(v: i32, bpp: u8) -> Self;
    fn is_u8() -> bool;
}

impl Vp9Pixel for u8 {
    #[inline(always)]
    fn to_i32(self) -> i32 {
        self as i32
    }

    #[inline(always)]
    fn from_i32_clip(v: i32, _bpp: u8) -> Self {
        v.clamp(0, 255) as u8
    }

    #[inline(always)]
    fn is_u8() -> bool {
        true
    }
}

impl Vp9Pixel for u16 {
    #[inline(always)]
    fn to_i32(self) -> i32 {
        self as i32
    }

    #[inline(always)]
    fn from_i32_clip(v: i32, bpp: u8) -> Self {
        v.clamp(0, (1 << bpp) - 1) as u16
    }

    #[inline(always)]
    fn is_u8() -> bool {
        false
    }
}

// ============================================================================
// Emulated Edge MC (`videodsp_template.c`)
// ============================================================================

/// Generic 8-bit / 16-bit `ff_emulated_edge_mc`.
#[allow(clippy::too_many_arguments)]
pub fn emulated_edge_mc<P: Vp9Pixel>(
    buf: &mut [P],
    buf_stride: usize,
    src: &[P],
    src_stride: usize,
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
        let srow = &src[sy * src_stride..sy * src_stride + w];
        let drow = &mut buf[y * buf_stride..y * buf_stride + block_w];
        let start_x = (-src_x).clamp(0, block_w as i32) as usize;
        let end_x = (w_i - src_x).clamp(0, block_w as i32) as usize;
        if start_x < end_x {
            let sx = (src_x + start_x as i32) as usize;
            let len = end_x - start_x;
            drow[start_x..end_x].copy_from_slice(&srow[sx..sx + len]);
            if start_x > 0 {
                let lv = drow[start_x];
                drow[..start_x].fill(lv);
            }
            if end_x < block_w {
                let rv = drow[end_x - 1];
                drow[end_x..block_w].fill(rv);
            }
        } else {
            let v = if src_x >= w_i { srow[w - 1] } else { srow[0] };
            drow.fill(v);
        }
    }
}

// ============================================================================
// Intra Prediction (`vp9dsp_template.c`: 4x4, 8x8, 16x16, 32x32 × 15 modes)
// ============================================================================

/// Execute VP9 intra prediction for transform size `tx` (`0=4, 1=8, 2=16,
/// 3=32`) and `mode` (`0..15`).
///
/// Edge slice conventions match FFmpeg's `vp9dsp_template.c`:
/// - `top` is passed as `(&top_buf, top_off)` where `top_buf[top_off - 1]` is
///   top-left (`tl`), `top_buf[top_off..top_off + size]` is top, and (for
///   `tx == TX_4X4` DDL/VL) `top_buf[top_off + 4..top_off + 8]` is top-right.
/// - `left` has `size` pixels in **bottom-to-top** order (`left[size - 1]` is
///   row 0, `left[0]` is row `size - 1`), EXCEPT for `HOR_UP_PRED` where
///   `left[0]` is row 0 and `left[size - 1]` is row `size - 1` (`invert_left`).
#[allow(clippy::too_many_arguments)]
pub fn vp9_intra_pred<P: Vp9Pixel>(
    tx: usize,
    mode: u8,
    dst: &mut [P],
    dst_off: usize,
    stride: usize,
    left: &[P],
    top_buf: &[P],
    top_off: usize,
    bpp: u8,
) {
    let sz = 4usize << tx;
    let t = |i: isize| top_buf[(top_off as isize + i) as usize].to_i32();
    let l = |i: usize| left[i].to_i32();

    match mode {
        VERT_PRED => {
            let row = &top_buf[top_off..top_off + sz];
            for y in 0..sz {
                let d = dst_off + y * stride;
                dst[d..d + sz].copy_from_slice(row);
            }
        }
        HOR_PRED => {
            for y in 0..sz {
                let v = left[sz - 1 - y];
                let d = dst_off + y * stride;
                dst[d..d + sz].fill(v);
            }
        }
        DC_PRED => {
            let mut sum = 0i32;
            for i in 0..sz {
                sum += l(i) + t(i as isize);
            }
            let shift = (tx + 3) as u32;
            let dc = P::from_i32_clip((sum + (sz as i32)) >> shift, bpp);
            for y in 0..sz {
                let d = dst_off + y * stride;
                dst[d..d + sz].fill(dc);
            }
        }
        LEFT_DC_PRED => {
            let mut sum = 0i32;
            for i in 0..sz {
                sum += l(i);
            }
            let shift = (tx + 2) as u32;
            let dc = P::from_i32_clip((sum + ((sz >> 1) as i32)) >> shift, bpp);
            for y in 0..sz {
                let d = dst_off + y * stride;
                dst[d..d + sz].fill(dc);
            }
        }
        TOP_DC_PRED => {
            let mut sum = 0i32;
            for i in 0..sz {
                sum += t(i as isize);
            }
            let shift = (tx + 2) as u32;
            let dc = P::from_i32_clip((sum + ((sz >> 1) as i32)) >> shift, bpp);
            for y in 0..sz {
                let d = dst_off + y * stride;
                dst[d..d + sz].fill(dc);
            }
        }
        DC_128_PRED => {
            let v = P::from_i32_clip(128 << (bpp - 8), bpp);
            for y in 0..sz {
                let d = dst_off + y * stride;
                dst[d..d + sz].fill(v);
            }
        }
        DC_127_PRED => {
            let v = P::from_i32_clip((128 << (bpp - 8)) - 1, bpp);
            for y in 0..sz {
                let d = dst_off + y * stride;
                dst[d..d + sz].fill(v);
            }
        }
        DC_129_PRED => {
            let v = P::from_i32_clip((128 << (bpp - 8)) + 1, bpp);
            for y in 0..sz {
                let d = dst_off + y * stride;
                dst[d..d + sz].fill(v);
            }
        }
        TM_VP8_PRED => {
            let tl = t(-1);
            for y in 0..sz {
                let l_m_tl = l(sz - 1 - y) - tl;
                let d = dst_off + y * stride;
                for x in 0..sz {
                    dst[d + x] = P::from_i32_clip(t(x as isize) + l_m_tl, bpp);
                }
            }
        }
        DIAG_DOWN_LEFT_PRED => {
            if sz == 4 {
                let a = [t(0), t(1), t(2), t(3), t(4), t(5), t(6), t(7)];
                let d0 = P::from_i32_clip((a[0] + a[1] * 2 + a[2] + 2) >> 2, bpp);
                let d1 = P::from_i32_clip((a[1] + a[2] * 2 + a[3] + 2) >> 2, bpp);
                let d2 = P::from_i32_clip((a[2] + a[3] * 2 + a[4] + 2) >> 2, bpp);
                let d3 = P::from_i32_clip((a[3] + a[4] * 2 + a[5] + 2) >> 2, bpp);
                let d4 = P::from_i32_clip((a[4] + a[5] * 2 + a[6] + 2) >> 2, bpp);
                let d5 = P::from_i32_clip((a[5] + a[6] * 2 + a[7] + 2) >> 2, bpp);
                let d6 = P::from_i32_clip(a[7], bpp);
                let rows = [
                    [d0, d1, d2, d3],
                    [d1, d2, d3, d4],
                    [d2, d3, d4, d5],
                    [d3, d4, d5, d6],
                ];
                for (y, r) in rows.iter().enumerate() {
                    let d = dst_off + y * stride;
                    dst[d..d + 4].copy_from_slice(r);
                }
            } else {
                let mut v = [P::default(); 32];
                for (i, slot) in v.iter_mut().enumerate().take(sz - 2) {
                    *slot = P::from_i32_clip(
                        (t(i as isize) + t(i as isize + 1) * 2 + t(i as isize + 2) + 2) >> 2,
                        bpp,
                    );
                }
                v[sz - 2] =
                    P::from_i32_clip((t(sz as isize - 2) + t(sz as isize - 1) * 3 + 2) >> 2, bpp);
                let last = top_buf[top_off + sz - 1];
                for j in 0..sz {
                    let d = dst_off + j * stride;
                    let n = sz - 1 - j;
                    dst[d..d + n].copy_from_slice(&v[j..j + n]);
                    dst[d + n..d + sz].fill(last);
                }
            }
        }
        DIAG_DOWN_RIGHT_PRED => {
            let mut v = [P::default(); 63];
            for i in 0..sz - 2 {
                v[i] = P::from_i32_clip((l(i) + l(i + 1) * 2 + l(i + 2) + 2) >> 2, bpp);
                v[sz + 1 + i] = P::from_i32_clip(
                    (t(i as isize) + t(i as isize + 1) * 2 + t(i as isize + 2) + 2) >> 2,
                    bpp,
                );
            }
            v[sz - 2] = P::from_i32_clip((l(sz - 2) + l(sz - 1) * 2 + t(-1) + 2) >> 2, bpp);
            v[sz - 1] = P::from_i32_clip((l(sz - 1) + t(-1) * 2 + t(0) + 2) >> 2, bpp);
            v[sz] = P::from_i32_clip((t(-1) + t(0) * 2 + t(1) + 2) >> 2, bpp);
            for j in 0..sz {
                let d = dst_off + j * stride;
                let s = sz - 1 - j;
                dst[d..d + sz].copy_from_slice(&v[s..s + sz]);
            }
        }
        VERT_RIGHT_PRED => {
            let half = sz / 2;
            let mut ve = [P::default(); 48];
            let mut vo = [P::default(); 48];
            for i in 0..half.saturating_sub(2) {
                vo[i] = P::from_i32_clip(
                    (l(i * 2 + 3) + l(i * 2 + 2) * 2 + l(i * 2 + 1) + 2) >> 2,
                    bpp,
                );
                ve[i] = P::from_i32_clip(
                    (l(i * 2 + 4) + l(i * 2 + 3) * 2 + l(i * 2 + 2) + 2) >> 2,
                    bpp,
                );
            }
            if half >= 2 {
                vo[half - 2] =
                    P::from_i32_clip((l(sz - 1) + l(sz - 2) * 2 + l(sz - 3) + 2) >> 2, bpp);
                ve[half - 2] = P::from_i32_clip((t(-1) + l(sz - 1) * 2 + l(sz - 2) + 2) >> 2, bpp);
            }
            ve[half - 1] = P::from_i32_clip((t(-1) + t(0) + 1) >> 1, bpp);
            vo[half - 1] = P::from_i32_clip((l(sz - 1) + t(-1) * 2 + t(0) + 2) >> 2, bpp);
            for i in 0..sz - 1 {
                ve[half + i] = P::from_i32_clip((t(i as isize) + t(i as isize + 1) + 1) >> 1, bpp);
                vo[half + i] = P::from_i32_clip(
                    (t(i as isize - 1) + t(i as isize) * 2 + t(i as isize + 1) + 2) >> 2,
                    bpp,
                );
            }
            for j in 0..half {
                let s = half - 1 - j;
                let de = dst_off + (j * 2) * stride;
                let do_off = dst_off + (j * 2 + 1) * stride;
                dst[de..de + sz].copy_from_slice(&ve[s..s + sz]);
                dst[do_off..do_off + sz].copy_from_slice(&vo[s..s + sz]);
            }
        }
        HOR_DOWN_PRED => {
            let mut v = [P::default(); 94];
            for i in 0..sz - 2 {
                v[i * 2] = P::from_i32_clip((l(i + 1) + l(i) + 1) >> 1, bpp);
                v[i * 2 + 1] = P::from_i32_clip((l(i + 2) + l(i + 1) * 2 + l(i) + 2) >> 2, bpp);
                v[sz * 2 + i] = P::from_i32_clip(
                    (t(i as isize - 1) + t(i as isize) * 2 + t(i as isize + 1) + 2) >> 2,
                    bpp,
                );
            }
            v[sz * 2 - 2] = P::from_i32_clip((t(-1) + l(sz - 1) + 1) >> 1, bpp);
            v[sz * 2 - 4] = P::from_i32_clip((l(sz - 1) + l(sz - 2) + 1) >> 1, bpp);
            v[sz * 2 - 1] = P::from_i32_clip((t(0) + t(-1) * 2 + l(sz - 1) + 2) >> 2, bpp);
            v[sz * 2 - 3] = P::from_i32_clip((t(-1) + l(sz - 1) * 2 + l(sz - 2) + 2) >> 2, bpp);
            for j in 0..sz {
                let d = dst_off + j * stride;
                let s = sz * 2 - 2 - j * 2;
                dst[d..d + sz].copy_from_slice(&v[s..s + sz]);
            }
        }
        VERT_LEFT_PRED => {
            if sz == 4 {
                let a = [t(0), t(1), t(2), t(3), t(4), t(5), t(6)];
                let e0 = P::from_i32_clip((a[0] + a[1] + 1) >> 1, bpp);
                let e1 = P::from_i32_clip((a[1] + a[2] + 1) >> 1, bpp);
                let e2 = P::from_i32_clip((a[2] + a[3] + 1) >> 1, bpp);
                let e3 = P::from_i32_clip((a[3] + a[4] + 1) >> 1, bpp);
                let e4 = P::from_i32_clip((a[4] + a[5] + 1) >> 1, bpp);
                let o0 = P::from_i32_clip((a[0] + a[1] * 2 + a[2] + 2) >> 2, bpp);
                let o1 = P::from_i32_clip((a[1] + a[2] * 2 + a[3] + 2) >> 2, bpp);
                let o2 = P::from_i32_clip((a[2] + a[3] * 2 + a[4] + 2) >> 2, bpp);
                let o3 = P::from_i32_clip((a[3] + a[4] * 2 + a[5] + 2) >> 2, bpp);
                let o4 = P::from_i32_clip((a[4] + a[5] * 2 + a[6] + 2) >> 2, bpp);
                let rows = [
                    [e0, e1, e2, e3],
                    [o0, o1, o2, o3],
                    [e1, e2, e3, e4],
                    [o1, o2, o3, o4],
                ];
                for (y, r) in rows.iter().enumerate() {
                    let d = dst_off + y * stride;
                    dst[d..d + 4].copy_from_slice(r);
                }
            } else {
                let mut ve = [P::default(); 32];
                let mut vo = [P::default(); 32];
                for i in 0..sz - 2 {
                    ve[i] = P::from_i32_clip((t(i as isize) + t(i as isize + 1) + 1) >> 1, bpp);
                    vo[i] = P::from_i32_clip(
                        (t(i as isize) + t(i as isize + 1) * 2 + t(i as isize + 2) + 2) >> 2,
                        bpp,
                    );
                }
                ve[sz - 2] =
                    P::from_i32_clip((t(sz as isize - 2) + t(sz as isize - 1) + 1) >> 1, bpp);
                vo[sz - 2] =
                    P::from_i32_clip((t(sz as isize - 2) + t(sz as isize - 1) * 3 + 2) >> 2, bpp);
                let last = top_buf[top_off + sz - 1];
                for j in 0..sz / 2 {
                    let n = sz - j - 1;
                    let de = dst_off + (j * 2) * stride;
                    dst[de..de + n].copy_from_slice(&ve[j..j + n]);
                    dst[de + n..de + sz].fill(last);
                    let do_off = dst_off + (j * 2 + 1) * stride;
                    dst[do_off..do_off + n].copy_from_slice(&vo[j..j + n]);
                    dst[do_off + n..do_off + sz].fill(last);
                }
            }
        }
        HOR_UP_PRED => {
            // Note: `left` is top-to-bottom (`invert_left == 1`).
            let mut v = [P::default(); 62];
            for i in 0..sz - 2 {
                v[i * 2] = P::from_i32_clip((l(i) + l(i + 1) + 1) >> 1, bpp);
                v[i * 2 + 1] = P::from_i32_clip((l(i) + l(i + 1) * 2 + l(i + 2) + 2) >> 2, bpp);
            }
            v[sz * 2 - 4] = P::from_i32_clip((l(sz - 2) + l(sz - 1) + 1) >> 1, bpp);
            v[sz * 2 - 3] = P::from_i32_clip((l(sz - 2) + l(sz - 1) * 3 + 2) >> 2, bpp);
            let last = left[sz - 1];
            for j in 0..sz / 2 {
                let d = dst_off + j * stride;
                dst[d..d + sz].copy_from_slice(&v[j * 2..j * 2 + sz]);
            }
            for j in sz / 2..sz {
                let d = dst_off + j * stride;
                let rem = (sz * 2 - 2).saturating_sub(j * 2);
                if rem > 0 {
                    dst[d..d + rem].copy_from_slice(&v[j * 2..j * 2 + rem]);
                }
                dst[d + rem..d + sz].fill(last);
            }
        }
        _ => {}
    }
}

// ============================================================================
// Inverse 2D Transforms (`vp9dsp_template.c`: IDCT/IADST 4/8/16/32 + IWHT 4)
// ============================================================================

#[inline(always)]
fn clip_dct(v: i64, is_8bpp: bool) -> i32 {
    if is_8bpp { (v as i16) as i32 } else { v as i32 }
}

#[inline(always)]
fn round14(v: i64) -> i64 {
    (v + (1 << 13)) >> 14
}

fn idct4_1d(in_buf: &[i32], base: usize, stride: usize, out: &mut [i32], is_8bpp: bool) {
    let x = |i: usize| in_buf[base + i * stride] as i64;
    let t0 = round14((x(0) + x(2)) * 11585);
    let t1 = round14((x(0) - x(2)) * 11585);
    let t2 = round14(x(1) * 6270 - x(3) * 15137);
    let t3 = round14(x(1) * 15137 + x(3) * 6270);
    out[0] = clip_dct(t0 + t3, is_8bpp);
    out[1] = clip_dct(t1 + t2, is_8bpp);
    out[2] = clip_dct(t1 - t2, is_8bpp);
    out[3] = clip_dct(t0 - t3, is_8bpp);
}

fn iadst4_1d(in_buf: &[i32], base: usize, stride: usize, out: &mut [i32], is_8bpp: bool) {
    let x = |i: usize| in_buf[base + i * stride] as i64;
    let t0 = 5283 * x(0) + 15212 * x(2) + 9929 * x(3);
    let t1 = 9929 * x(0) - 5283 * x(2) - 15212 * x(3);
    let t2 = 13377 * (x(0) - x(2) + x(3));
    let t3 = 13377 * x(1);
    out[0] = clip_dct(round14(t0 + t3), is_8bpp);
    out[1] = clip_dct(round14(t1 + t3), is_8bpp);
    out[2] = clip_dct(round14(t2), is_8bpp);
    out[3] = clip_dct(round14(t0 + t1 - t3), is_8bpp);
}

fn iwht4_1d(
    in_buf: &[i32],
    base: usize,
    stride: usize,
    out: &mut [i32],
    pass: usize,
    is_8bpp: bool,
) {
    let (mut t0, mut t1, mut t2, mut t3) = if pass == 0 {
        (
            (in_buf[base] as i64) >> 2,
            (in_buf[base + 3 * stride] as i64) >> 2,
            (in_buf[base + stride] as i64) >> 2,
            (in_buf[base + 2 * stride] as i64) >> 2,
        )
    } else {
        (
            in_buf[base] as i64,
            in_buf[base + 3 * stride] as i64,
            in_buf[base + stride] as i64,
            in_buf[base + 2 * stride] as i64,
        )
    };
    t0 += t2;
    t3 -= t1;
    let t4 = (t0 - t3) >> 1;
    t1 = t4 - t1;
    t2 = t4 - t2;
    t0 -= t1;
    t3 += t2;
    out[0] = clip_dct(t0, is_8bpp);
    out[1] = clip_dct(t1, is_8bpp);
    out[2] = clip_dct(t2, is_8bpp);
    out[3] = clip_dct(t3, is_8bpp);
}

fn idct8_1d(in_buf: &[i32], base: usize, stride: usize, out: &mut [i32], is_8bpp: bool) {
    let x = |i: usize| in_buf[base + i * stride] as i64;
    let t0a = round14((x(0) + x(4)) * 11585);
    let t1a = round14((x(0) - x(4)) * 11585);
    let t2a = round14(x(2) * 6270 - x(6) * 15137);
    let t3a = round14(x(2) * 15137 + x(6) * 6270);
    let t4a = round14(x(1) * 3196 - x(7) * 16069);
    let t5a = round14(x(5) * 13623 - x(3) * 9102);
    let t6a = round14(x(5) * 9102 + x(3) * 13623);
    let t7a = round14(x(1) * 16069 + x(7) * 3196);

    let t0 = t0a + t3a;
    let t1 = t1a + t2a;
    let t2 = t1a - t2a;
    let t3 = t0a - t3a;
    let t4 = t4a + t5a;
    let t5a2 = t4a - t5a;
    let t7 = t7a + t6a;
    let t6a2 = t7a - t6a;

    let t5 = round14((t6a2 - t5a2) * 11585);
    let t6 = round14((t6a2 + t5a2) * 11585);

    out[0] = clip_dct(t0 + t7, is_8bpp);
    out[1] = clip_dct(t1 + t6, is_8bpp);
    out[2] = clip_dct(t2 + t5, is_8bpp);
    out[3] = clip_dct(t3 + t4, is_8bpp);
    out[4] = clip_dct(t3 - t4, is_8bpp);
    out[5] = clip_dct(t2 - t5, is_8bpp);
    out[6] = clip_dct(t1 - t6, is_8bpp);
    out[7] = clip_dct(t0 - t7, is_8bpp);
}

fn iadst8_1d(in_buf: &[i32], base: usize, stride: usize, out: &mut [i32], is_8bpp: bool) {
    let x = |i: usize| in_buf[base + i * stride] as i64;
    let t0a = 16305 * x(7) + 1606 * x(0);
    let t1a = 1606 * x(7) - 16305 * x(0);
    let t2a = 14449 * x(5) + 7723 * x(2);
    let t3a = 7723 * x(5) - 14449 * x(2);
    let t4a = 10394 * x(3) + 12665 * x(4);
    let t5a = 12665 * x(3) - 10394 * x(4);
    let t6a = 4756 * x(1) + 15679 * x(6);
    let t7a = 15679 * x(1) - 4756 * x(6);

    let t0 = round14(t0a + t4a);
    let t1 = round14(t1a + t5a);
    let t2 = round14(t2a + t6a);
    let t3 = round14(t3a + t7a);
    let t4 = round14(t0a - t4a);
    let t5 = round14(t1a - t5a);
    let t6 = round14(t2a - t6a);
    let t7 = round14(t3a - t7a);

    let t4a = 15137 * t4 + 6270 * t5;
    let t5a = 6270 * t4 - 15137 * t5;
    let t6a = 15137 * t7 - 6270 * t6;
    let t7a = 6270 * t7 + 15137 * t6;

    out[0] = clip_dct(t0 + t2, is_8bpp);
    out[7] = clip_dct(-(t1 + t3), is_8bpp);
    let t2 = t0 - t2;
    let t3 = t1 - t3;

    out[1] = clip_dct(-round14(t4a + t6a), is_8bpp);
    out[6] = clip_dct(round14(t5a + t7a), is_8bpp);
    let t6 = round14(t4a - t6a);
    let t7 = round14(t5a - t7a);

    out[3] = clip_dct(-round14((t2 + t3) * 11585), is_8bpp);
    out[4] = clip_dct(round14((t2 - t3) * 11585), is_8bpp);
    out[2] = clip_dct(round14((t6 + t7) * 11585), is_8bpp);
    out[5] = clip_dct(-round14((t6 - t7) * 11585), is_8bpp);
}

fn idct16_1d(in_buf: &[i32], base: usize, stride: usize, out: &mut [i32], is_8bpp: bool) {
    let x = |i: usize| in_buf[base + i * stride] as i64;
    let t0a = round14((x(0) + x(8)) * 11585);
    let t1a = round14((x(0) - x(8)) * 11585);
    let t2a = round14(x(4) * 6270 - x(12) * 15137);
    let t3a = round14(x(4) * 15137 + x(12) * 6270);
    let t4a = round14(x(2) * 3196 - x(14) * 16069);
    let t7a = round14(x(2) * 16069 + x(14) * 3196);
    let t5a = round14(x(10) * 13623 - x(6) * 9102);
    let t6a = round14(x(10) * 9102 + x(6) * 13623);
    let t8a = round14(x(1) * 1606 - x(15) * 16305);
    let t15a = round14(x(1) * 16305 + x(15) * 1606);
    let t9a = round14(x(9) * 12665 - x(7) * 10394);
    let t14a = round14(x(9) * 10394 + x(7) * 12665);
    let t10a = round14(x(5) * 7723 - x(11) * 14449);
    let t13a = round14(x(5) * 14449 + x(11) * 7723);
    let t11a = round14(x(13) * 15679 - x(3) * 4756);
    let t12a = round14(x(13) * 4756 + x(3) * 15679);

    let t0 = t0a + t3a;
    let t1 = t1a + t2a;
    let t2 = t1a - t2a;
    let t3 = t0a - t3a;
    let t4 = t4a + t5a;
    let t5 = t4a - t5a;
    let t6 = t7a - t6a;
    let t7 = t7a + t6a;
    let t8 = t8a + t9a;
    let t9 = t8a - t9a;
    let t10 = t11a - t10a;
    let t11 = t11a + t10a;
    let t12 = t12a + t13a;
    let t13 = t12a - t13a;
    let t14 = t15a - t14a;
    let t15 = t15a + t14a;

    let t5a = round14((t6 - t5) * 11585);
    let t6a = round14((t6 + t5) * 11585);
    let t9a = round14(t14 * 6270 - t9 * 15137);
    let t14a = round14(t14 * 15137 + t9 * 6270);
    let t10a = round14(-(t13 * 15137 + t10 * 6270));
    let t13a = round14(t13 * 6270 - t10 * 15137);

    let t0a = t0 + t7;
    let t1a = t1 + t6a;
    let t2a = t2 + t5a;
    let t3a = t3 + t4;
    let t4 = t3 - t4;
    let t5 = t2 - t5a;
    let t6 = t1 - t6a;
    let t7 = t0 - t7;
    let t8a = t8 + t11;
    let t9 = t9a + t10a;
    let t10 = t9a - t10a;
    let t11a = t8 - t11;
    let t12a = t15 - t12;
    let t13 = t14a - t13a;
    let t14 = t14a + t13a;
    let t15a = t15 + t12;

    let t10a = round14((t13 - t10) * 11585);
    let t13a = round14((t13 + t10) * 11585);
    let t11 = round14((t12a - t11a) * 11585);
    let t12 = round14((t12a + t11a) * 11585);

    out[0] = clip_dct(t0a + t15a, is_8bpp);
    out[1] = clip_dct(t1a + t14, is_8bpp);
    out[2] = clip_dct(t2a + t13a, is_8bpp);
    out[3] = clip_dct(t3a + t12, is_8bpp);
    out[4] = clip_dct(t4 + t11, is_8bpp);
    out[5] = clip_dct(t5 + t10a, is_8bpp);
    out[6] = clip_dct(t6 + t9, is_8bpp);
    out[7] = clip_dct(t7 + t8a, is_8bpp);
    out[8] = clip_dct(t7 - t8a, is_8bpp);
    out[9] = clip_dct(t6 - t9, is_8bpp);
    out[10] = clip_dct(t5 - t10a, is_8bpp);
    out[11] = clip_dct(t4 - t11, is_8bpp);
    out[12] = clip_dct(t3a - t12, is_8bpp);
    out[13] = clip_dct(t2a - t13a, is_8bpp);
    out[14] = clip_dct(t1a - t14, is_8bpp);
    out[15] = clip_dct(t0a - t15a, is_8bpp);
}

fn iadst16_1d(in_buf: &[i32], base: usize, stride: usize, out: &mut [i32], is_8bpp: bool) {
    let x = |i: usize| in_buf[base + i * stride] as i64;
    let t0 = x(15) * 16364 + x(0) * 804;
    let t1 = x(15) * 804 - x(0) * 16364;
    let t2 = x(13) * 15893 + x(2) * 3981;
    let t3 = x(13) * 3981 - x(2) * 15893;
    let t4 = x(11) * 14811 + x(4) * 7005;
    let t5 = x(11) * 7005 - x(4) * 14811;
    let t6 = x(9) * 13160 + x(6) * 9760;
    let t7 = x(9) * 9760 - x(6) * 13160;
    let t8 = x(7) * 11003 + x(8) * 12140;
    let t9 = x(7) * 12140 - x(8) * 11003;
    let t10 = x(5) * 8423 + x(10) * 14053;
    let t11 = x(5) * 14053 - x(10) * 8423;
    let t12 = x(3) * 5520 + x(12) * 15426;
    let t13 = x(3) * 15426 - x(12) * 5520;
    let t14 = x(1) * 2404 + x(14) * 16207;
    let t15 = x(1) * 16207 - x(14) * 2404;

    let t0a = round14(t0 + t8);
    let t1a = round14(t1 + t9);
    let t2a = round14(t2 + t10);
    let t3a = round14(t3 + t11);
    let t4a = round14(t4 + t12);
    let t5a = round14(t5 + t13);
    let t6a = round14(t6 + t14);
    let t7a = round14(t7 + t15);
    let t8a = round14(t0 - t8);
    let t9a = round14(t1 - t9);
    let t10a = round14(t2 - t10);
    let t11a = round14(t3 - t11);
    let t12a = round14(t4 - t12);
    let t13a = round14(t5 - t13);
    let t14a = round14(t6 - t14);
    let t15a = round14(t7 - t15);

    let t8 = t8a * 16069 + t9a * 3196;
    let t9 = t8a * 3196 - t9a * 16069;
    let t10 = t10a * 9102 + t11a * 13623;
    let t11 = t10a * 13623 - t11a * 9102;
    let t12 = t13a * 16069 - t12a * 3196;
    let t13 = t13a * 3196 + t12a * 16069;
    let t14 = t15a * 9102 - t14a * 13623;
    let t15 = t15a * 13623 + t14a * 9102;

    let t0 = t0a + t4a;
    let t1 = t1a + t5a;
    let t2 = t2a + t6a;
    let t3 = t3a + t7a;
    let t4 = t0a - t4a;
    let t5 = t1a - t5a;
    let t6 = t2a - t6a;
    let t7 = t3a - t7a;
    let t8a = round14(t8 + t12);
    let t9a = round14(t9 + t13);
    let t10a = round14(t10 + t14);
    let t11a = round14(t11 + t15);
    let t12a = round14(t8 - t12);
    let t13a = round14(t9 - t13);
    let t14a = round14(t10 - t14);
    let t15a = round14(t11 - t15);

    let t4a = t4 * 15137 + t5 * 6270;
    let t5a = t4 * 6270 - t5 * 15137;
    let t6a = t7 * 15137 - t6 * 6270;
    let t7a = t7 * 6270 + t6 * 15137;
    let t12 = t12a * 15137 + t13a * 6270;
    let t13 = t12a * 6270 - t13a * 15137;
    let t14 = t15a * 15137 - t14a * 6270;
    let t15 = t15a * 6270 + t14a * 15137;

    out[0] = clip_dct(t0 + t2, is_8bpp);
    out[15] = clip_dct(-(t1 + t3), is_8bpp);
    let t2a = t0 - t2;
    let t3a = t1 - t3;
    out[3] = clip_dct(-round14(t4a + t6a), is_8bpp);
    out[12] = clip_dct(round14(t5a + t7a), is_8bpp);
    let t6 = round14(t4a - t6a);
    let t7 = round14(t5a - t7a);
    out[1] = clip_dct(-(t8a + t10a), is_8bpp);
    out[14] = clip_dct(t9a + t11a, is_8bpp);
    let t10 = t8a - t10a;
    let t11 = t9a - t11a;
    out[2] = clip_dct(round14(t12 + t14), is_8bpp);
    out[13] = clip_dct(-round14(t13 + t15), is_8bpp);
    let t14a = round14(t12 - t14);
    let t15a = round14(t13 - t15);

    out[7] = clip_dct(round14(-(t2a + t3a) * 11585), is_8bpp);
    out[8] = clip_dct(round14((t2a - t3a) * 11585), is_8bpp);
    out[4] = clip_dct(round14((t7 + t6) * 11585), is_8bpp);
    out[11] = clip_dct(round14((t7 - t6) * 11585), is_8bpp);
    out[6] = clip_dct(round14((t11 + t10) * 11585), is_8bpp);
    out[9] = clip_dct(round14((t11 - t10) * 11585), is_8bpp);
    out[5] = clip_dct(round14(-(t14a + t15a) * 11585), is_8bpp);
    out[10] = clip_dct(round14((t14a - t15a) * 11585), is_8bpp);
}

fn idct32_1d(in_buf: &[i32], base: usize, stride: usize, out: &mut [i32], is_8bpp: bool) {
    let x = |i: usize| in_buf[base + i * stride] as i64;
    let t0a = round14((x(0) + x(16)) * 11585);
    let t1a = round14((x(0) - x(16)) * 11585);
    let t2a = round14(x(8) * 6270 - x(24) * 15137);
    let t3a = round14(x(8) * 15137 + x(24) * 6270);
    let t4a = round14(x(4) * 3196 - x(28) * 16069);
    let t7a = round14(x(4) * 16069 + x(28) * 3196);
    let t5a = round14(x(20) * 13623 - x(12) * 9102);
    let t6a = round14(x(20) * 9102 + x(12) * 13623);
    let t8a = round14(x(2) * 1606 - x(30) * 16305);
    let t15a = round14(x(2) * 16305 + x(30) * 1606);
    let t9a = round14(x(18) * 12665 - x(14) * 10394);
    let t14a = round14(x(18) * 10394 + x(14) * 12665);
    let t10a = round14(x(10) * 7723 - x(22) * 14449);
    let t13a = round14(x(10) * 14449 + x(22) * 7723);
    let t11a = round14(x(26) * 15679 - x(6) * 4756);
    let t12a = round14(x(26) * 4756 + x(6) * 15679);
    let t16a = round14(x(1) * 804 - x(31) * 16364);
    let t31a = round14(x(1) * 16364 + x(31) * 804);
    let t17a = round14(x(17) * 12140 - x(15) * 11003);
    let t30a = round14(x(17) * 11003 + x(15) * 12140);
    let t18a = round14(x(9) * 7005 - x(23) * 14811);
    let t29a = round14(x(9) * 14811 + x(23) * 7005);
    let t19a = round14(x(25) * 15426 - x(7) * 5520);
    let t28a = round14(x(25) * 5520 + x(7) * 15426);
    let t20a = round14(x(5) * 3981 - x(27) * 15893);
    let t27a = round14(x(5) * 15893 + x(27) * 3981);
    let t21a = round14(x(21) * 14053 - x(11) * 8423);
    let t26a = round14(x(21) * 8423 + x(11) * 14053);
    let t22a = round14(x(13) * 9760 - x(19) * 13160);
    let t25a = round14(x(13) * 13160 + x(19) * 9760);
    let t23a = round14(x(29) * 16207 - x(3) * 2404);
    let t24a = round14(x(29) * 2404 + x(3) * 16207);

    let t0 = t0a + t3a;
    let t1 = t1a + t2a;
    let t2 = t1a - t2a;
    let t3 = t0a - t3a;
    let t4 = t4a + t5a;
    let t5 = t4a - t5a;
    let t6 = t7a - t6a;
    let t7 = t7a + t6a;
    let t8 = t8a + t9a;
    let t9 = t8a - t9a;
    let t10 = t11a - t10a;
    let t11 = t11a + t10a;
    let t12 = t12a + t13a;
    let t13 = t12a - t13a;
    let t14 = t15a - t14a;
    let t15 = t15a + t14a;
    let t16 = t16a + t17a;
    let t17 = t16a - t17a;
    let t18 = t19a - t18a;
    let t19 = t19a + t18a;
    let t20 = t20a + t21a;
    let t21 = t20a - t21a;
    let t22 = t23a - t22a;
    let t23 = t23a + t22a;
    let t24 = t24a + t25a;
    let t25 = t24a - t25a;
    let t26 = t27a - t26a;
    let t27 = t27a + t26a;
    let t28 = t28a + t29a;
    let t29 = t28a - t29a;
    let t30 = t31a - t30a;
    let t31 = t31a + t30a;

    let t5a = round14((t6 - t5) * 11585);
    let t6a = round14((t6 + t5) * 11585);
    let t9a = round14(t14 * 6270 - t9 * 15137);
    let t14a = round14(t14 * 15137 + t9 * 6270);
    let t10a = round14(-(t13 * 15137 + t10 * 6270));
    let t13a = round14(t13 * 6270 - t10 * 15137);
    let t17a = round14(t30 * 3196 - t17 * 16069);
    let t30a = round14(t30 * 16069 + t17 * 3196);
    let t18a = round14(-(t29 * 16069 + t18 * 3196));
    let t29a = round14(t29 * 3196 - t18 * 16069);
    let t21a = round14(t26 * 13623 - t21 * 9102);
    let t26a = round14(t26 * 9102 + t21 * 13623);
    let t22a = round14(-(t25 * 9102 + t22 * 13623));
    let t25a = round14(t25 * 13623 - t22 * 9102);

    let t0a = t0 + t7;
    let t1a = t1 + t6a;
    let t2a = t2 + t5a;
    let t3a = t3 + t4;
    let t4a = t3 - t4;
    let t5 = t2 - t5a;
    let t6 = t1 - t6a;
    let t7a = t0 - t7;
    let t8a = t8 + t11;
    let t9 = t9a + t10a;
    let t10 = t9a - t10a;
    let t11a = t8 - t11;
    let t12a = t15 - t12;
    let t13 = t14a - t13a;
    let t14 = t14a + t13a;
    let t15a = t15 + t12;
    let t16a = t16 + t19;
    let t17 = t17a + t18a;
    let t18 = t17a - t18a;
    let t19a = t16 - t19;
    let t20a = t23 - t20;
    let t21 = t22a - t21a;
    let t22 = t22a + t21a;
    let t23a = t23 + t20;
    let t24a = t24 + t27;
    let t25 = t25a + t26a;
    let t26 = t25a - t26a;
    let t27a = t24 - t27;
    let t28a = t31 - t28;
    let t29 = t30a - t29a;
    let t30 = t30a + t29a;
    let t31a = t31 + t28;

    let t10a = round14((t13 - t10) * 11585);
    let t13a = round14((t13 + t10) * 11585);
    let t11 = round14((t12a - t11a) * 11585);
    let t12 = round14((t12a + t11a) * 11585);
    let t18a = round14(t29 * 6270 - t18 * 15137);
    let t29a = round14(t29 * 15137 + t18 * 6270);
    let t19 = round14(t28a * 6270 - t19a * 15137);
    let t28 = round14(t28a * 15137 + t19a * 6270);
    let t20 = round14(-(t27a * 15137 + t20a * 6270));
    let t27 = round14(t27a * 6270 - t20a * 15137);
    let t21a = round14(-(t26 * 15137 + t21 * 6270));
    let t26a = round14(t26 * 6270 - t21 * 15137);

    let t0 = t0a + t15a;
    let t1 = t1a + t14;
    let t2 = t2a + t13a;
    let t3 = t3a + t12;
    let t4 = t4a + t11;
    let t5a = t5 + t10a;
    let t6a = t6 + t9;
    let t7 = t7a + t8a;
    let t8 = t7a - t8a;
    let t9a = t6 - t9;
    let t10 = t5 - t10a;
    let t11a = t4a - t11;
    let t12a = t3a - t12;
    let t13 = t2a - t13a;
    let t14a = t1a - t14;
    let t15 = t0a - t15a;
    let t16 = t16a + t23a;
    let t17a = t17 + t22;
    let t18 = t18a + t21a;
    let t19a = t19 + t20;
    let t20a = t19 - t20;
    let t21 = t18a - t21a;
    let t22a = t17 - t22;
    let t23 = t16a - t23a;
    let t24 = t31a - t24a;
    let t25a = t30 - t25;
    let t26 = t29a - t26a;
    let t27a = t28 - t27;
    let t28a = t28 + t27;
    let t29 = t29a + t26a;
    let t30a = t30 + t25;
    let t31 = t31a + t24a;

    let t20 = round14((t27a - t20a) * 11585);
    let t27 = round14((t27a + t20a) * 11585);
    let t21a = round14((t26 - t21) * 11585);
    let t26a = round14((t26 + t21) * 11585);
    let t22 = round14((t25a - t22a) * 11585);
    let t25 = round14((t25a + t22a) * 11585);
    let t23a = round14((t24 - t23) * 11585);
    let t24a = round14((t24 + t23) * 11585);

    out[0] = clip_dct(t0 + t31, is_8bpp);
    out[1] = clip_dct(t1 + t30a, is_8bpp);
    out[2] = clip_dct(t2 + t29, is_8bpp);
    out[3] = clip_dct(t3 + t28a, is_8bpp);
    out[4] = clip_dct(t4 + t27, is_8bpp);
    out[5] = clip_dct(t5a + t26a, is_8bpp);
    out[6] = clip_dct(t6a + t25, is_8bpp);
    out[7] = clip_dct(t7 + t24a, is_8bpp);
    out[8] = clip_dct(t8 + t23a, is_8bpp);
    out[9] = clip_dct(t9a + t22, is_8bpp);
    out[10] = clip_dct(t10 + t21a, is_8bpp);
    out[11] = clip_dct(t11a + t20, is_8bpp);
    out[12] = clip_dct(t12a + t19a, is_8bpp);
    out[13] = clip_dct(t13 + t18, is_8bpp);
    out[14] = clip_dct(t14a + t17a, is_8bpp);
    out[15] = clip_dct(t15 + t16, is_8bpp);
    out[16] = clip_dct(t15 - t16, is_8bpp);
    out[17] = clip_dct(t14a - t17a, is_8bpp);
    out[18] = clip_dct(t13 - t18, is_8bpp);
    out[19] = clip_dct(t12a - t19a, is_8bpp);
    out[20] = clip_dct(t11a - t20, is_8bpp);
    out[21] = clip_dct(t10 - t21a, is_8bpp);
    out[22] = clip_dct(t9a - t22, is_8bpp);
    out[23] = clip_dct(t8 - t23a, is_8bpp);
    out[24] = clip_dct(t7 - t24a, is_8bpp);
    out[25] = clip_dct(t6a - t25, is_8bpp);
    out[26] = clip_dct(t5a - t26a, is_8bpp);
    out[27] = clip_dct(t4 - t27, is_8bpp);
    out[28] = clip_dct(t3 - t28a, is_8bpp);
    out[29] = clip_dct(t2 - t29, is_8bpp);
    out[30] = clip_dct(t1 - t30a, is_8bpp);
    out[31] = clip_dct(t0 - t31, is_8bpp);
}

/// `itxfm_add[tx][txtp]` (`tx`: `0=4x4, 1=8x8, 2=16x16, 3=32x32, 4=lossless
/// 4x4 WHT`). Clears the consumed portion of `block`.
#[allow(clippy::too_many_arguments)]
pub fn vp9_itxfm_add<P: Vp9Pixel>(
    tx: usize,
    txtp: usize,
    dst: &mut [P],
    dst_off: usize,
    stride: usize,
    block: &mut [i32],
    eob: usize,
    bpp: u8,
) {
    let is_8bpp = P::is_u8();
    let (sz, bits, has_dconly) = match tx {
        TX_4X4 => (4usize, 4u32, txtp == DCT_DCT),
        TX_8X8 => (8, 5, txtp == DCT_DCT),
        TX_16X16 => (16, 6, txtp == DCT_DCT),
        TX_32X32 => (32, 6, true),
        _ => (4, 0, false), // 4 = lossless IWHT 4x4
    };

    if has_dconly && eob == 1 {
        let t = round14(round14(block[0] as i64 * 11585) * 11585) as i32;
        block[0] = 0;
        let delta = (t + (1 << (bits - 1))) >> bits;
        for y in 0..sz {
            let row = dst_off + y * stride;
            for x in 0..sz {
                dst[row + x] = P::from_i32_clip(dst[row + x].to_i32() + delta, bpp);
            }
        }
        return;
    }

    // In FFmpeg's `vp9dsp_template.c`:
    //   `DCT_ADST`  -> `iadst_idct`  (pass 0 = IADST, pass 1 = IDCT)
    //   `ADST_DCT`  -> `idct_iadst`  (pass 0 = IDCT,  pass 1 = IADST)
    //   `ADST_ADST` -> `iadst_iadst` (pass 0 = IADST, pass 1 = IADST)
    //   `DCT_DCT`   -> `idct_idct`
    let pass0_adst = tx < TX_32X32 && (txtp == DCT_ADST || txtp == ADST_ADST);
    let pass1_adst = tx < TX_32X32 && (txtp == ADST_DCT || txtp == ADST_ADST);

    let mut tmp = [0i32; 32 * 32];
    let mut out = [0i32; 32];

    for i in 0..sz {
        let dst_row = &mut tmp[i * sz..i * sz + sz];
        match tx {
            TX_4X4 => {
                if pass0_adst {
                    iadst4_1d(block, i, 4, dst_row, is_8bpp);
                } else {
                    idct4_1d(block, i, 4, dst_row, is_8bpp);
                }
            }
            TX_8X8 => {
                if pass0_adst {
                    iadst8_1d(block, i, 8, dst_row, is_8bpp);
                } else {
                    idct8_1d(block, i, 8, dst_row, is_8bpp);
                }
            }
            TX_16X16 => {
                if pass0_adst {
                    iadst16_1d(block, i, 16, dst_row, is_8bpp);
                } else {
                    idct16_1d(block, i, 16, dst_row, is_8bpp);
                }
            }
            TX_32X32 => idct32_1d(block, i, 32, dst_row, is_8bpp),
            _ => iwht4_1d(block, i, 4, dst_row, 0, is_8bpp),
        }
    }
    block[..sz * sz].fill(0);

    let add_bias = if bits > 0 { 1i32 << (bits - 1) } else { 0 };
    for i in 0..sz {
        match tx {
            TX_4X4 => {
                if pass1_adst {
                    iadst4_1d(&tmp, i, 4, &mut out[..4], is_8bpp);
                } else {
                    idct4_1d(&tmp, i, 4, &mut out[..4], is_8bpp);
                }
            }
            TX_8X8 => {
                if pass1_adst {
                    iadst8_1d(&tmp, i, 8, &mut out[..8], is_8bpp);
                } else {
                    idct8_1d(&tmp, i, 8, &mut out[..8], is_8bpp);
                }
            }
            TX_16X16 => {
                if pass1_adst {
                    iadst16_1d(&tmp, i, 16, &mut out[..16], is_8bpp);
                } else {
                    idct16_1d(&tmp, i, 16, &mut out[..16], is_8bpp);
                }
            }
            TX_32X32 => idct32_1d(&tmp, i, 32, &mut out[..32], is_8bpp),
            _ => iwht4_1d(&tmp, i, 4, &mut out[..4], 1, is_8bpp),
        }

        for (j, &val) in out.iter().enumerate().take(sz) {
            let delta = if bits > 0 {
                (val + add_bias) >> bits
            } else {
                val
            };
            let pos = dst_off + j * stride + i;
            dst[pos] = P::from_i32_clip(dst[pos].to_i32() + delta, bpp);
        }
    }
}

// ============================================================================
// Motion Compensation: 8-Tap & Bilinear (Unscaled + Scaled) + NEON/SSE2 SIMD
// ============================================================================

#[inline(always)]
fn filter_8tap_scalar<P: Vp9Pixel>(s: [i32; 8], f: &[i16; 8], bpp: u8) -> P {
    let v = f[0] as i32 * s[0]
        + f[1] as i32 * s[1]
        + f[2] as i32 * s[2]
        + f[3] as i32 * s[3]
        + f[4] as i32 * s[4]
        + f[5] as i32 * s[5]
        + f[6] as i32 * s[6]
        + f[7] as i32 * s[7]
        + 64;
    P::from_i32_clip(v >> 7, bpp)
}

#[inline(always)]
fn filter_bilin_scalar<P: Vp9Pixel>(s0: i32, s1: i32, mxy: i32, bpp: u8) -> P {
    P::from_i32_clip(s0 + ((mxy * (s1 - s0) + 8) >> 4), bpp)
}

/// AArch64 NEON 8-pixel 8-tap horizontal/vertical filter on `u8` pixels.
/// Uses signed 16-bit lane multiply-accumulate (`i16` max magnitude is
/// `(128+16+16)*255 = 40800`, wait — for `FILTER_8TAP_SHARP` positive sum can
/// reach `(127+11+11+8)*255 = 40035 > 32767`! Therefore accumulate in exact
/// `int32x4_t` for 100% overflow-free bit-exactness).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn neon_8tap_8px_u8(
    s: [std::arch::aarch64::uint8x8_t; 8],
    f: &[i16; 8],
) -> std::arch::aarch64::uint8x8_t {
    use std::arch::aarch64::*;

    let mut acc_lo = vdupq_n_s32(64);
    let mut acc_hi = vdupq_n_s32(64);
    for i in 0..8 {
        if f[i] == 0 {
            continue;
        }
        let s16 = vreinterpretq_s16_u16(vmovl_u8(s[i]));
        let c = f[i];
        acc_lo = vmlal_n_s16(acc_lo, vget_low_s16(s16), c);
        acc_hi = vmlal_n_s16(acc_hi, vget_high_s16(s16), c);
    }
    let res16 = vcombine_s16(
        vqmovn_s32(vshrq_n_s32(acc_lo, 7)),
        vqmovn_s32(vshrq_n_s32(acc_hi, 7)),
    );
    vqmovun_s16(res16)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn vp9_8tap_1d_h_u8_neon(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    w: usize,
    h: usize,
    f: &[i16; 8],
    avg: bool,
) {
    use std::arch::aarch64::*;
    unsafe {
        for y in 0..h {
            let srow = src.add(y * src_stride);
            let drow = dst.add(y * dst_stride);
            let mut x = 0;
            while x + 8 <= w {
                let p = srow.add(x);
                let out = neon_8tap_8px_u8(
                    [
                        vld1_u8(p.sub(3)),
                        vld1_u8(p.sub(2)),
                        vld1_u8(p.sub(1)),
                        vld1_u8(p),
                        vld1_u8(p.add(1)),
                        vld1_u8(p.add(2)),
                        vld1_u8(p.add(3)),
                        vld1_u8(p.add(4)),
                    ],
                    f,
                );
                let fin = if avg {
                    vrhadd_u8(vld1_u8(drow.add(x)), out)
                } else {
                    out
                };
                vst1_u8(drow.add(x), fin);
                x += 8;
            }
            while x < w {
                let p = srow.add(x);
                let val: u8 = filter_8tap_scalar(
                    [
                        *p.sub(3) as i32,
                        *p.sub(2) as i32,
                        *p.sub(1) as i32,
                        *p as i32,
                        *p.add(1) as i32,
                        *p.add(2) as i32,
                        *p.add(3) as i32,
                        *p.add(4) as i32,
                    ],
                    f,
                    8,
                );
                *drow.add(x) = if avg {
                    ((*drow.add(x) as u16 + val as u16 + 1) >> 1) as u8
                } else {
                    val
                };
                x += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn vp9_8tap_1d_v_u8_neon(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    w: usize,
    h: usize,
    f: &[i16; 8],
    avg: bool,
) {
    use std::arch::aarch64::*;
    unsafe {
        for y in 0..h {
            let srow = src.add(y * src_stride);
            let drow = dst.add(y * dst_stride);
            let mut x = 0;
            while x + 8 <= w {
                let p = srow.add(x);
                let out = neon_8tap_8px_u8(
                    [
                        vld1_u8(p.sub(3 * src_stride)),
                        vld1_u8(p.sub(2 * src_stride)),
                        vld1_u8(p.sub(src_stride)),
                        vld1_u8(p),
                        vld1_u8(p.add(src_stride)),
                        vld1_u8(p.add(2 * src_stride)),
                        vld1_u8(p.add(3 * src_stride)),
                        vld1_u8(p.add(4 * src_stride)),
                    ],
                    f,
                );
                let fin = if avg {
                    vrhadd_u8(vld1_u8(drow.add(x)), out)
                } else {
                    out
                };
                vst1_u8(drow.add(x), fin);
                x += 8;
            }
            while x < w {
                let p = srow.add(x);
                let val: u8 = filter_8tap_scalar(
                    [
                        *p.sub(3 * src_stride) as i32,
                        *p.sub(2 * src_stride) as i32,
                        *p.sub(src_stride) as i32,
                        *p as i32,
                        *p.add(src_stride) as i32,
                        *p.add(2 * src_stride) as i32,
                        *p.add(3 * src_stride) as i32,
                        *p.add(4 * src_stride) as i32,
                    ],
                    f,
                    8,
                );
                *drow.add(x) = if avg {
                    ((*drow.add(x) as u16 + val as u16 + 1) >> 1) as u8
                } else {
                    val
                };
                x += 1;
            }
        }
    }
}

/// x86_64 SSE2 8-pixel 8-tap horizontal filter on `u8` pixels.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
#[allow(clippy::too_many_arguments)]
unsafe fn vp9_8tap_1d_h_u8_sse2(
    dst: *mut u8,
    dst_stride: usize,
    src: *const u8,
    src_stride: usize,
    w: usize,
    h: usize,
    f: &[i16; 8],
    avg: bool,
) {
    use std::arch::x86_64::*;
    let z = _mm_setzero_si128();
    let c64 = _mm_set1_epi32(64);
    unsafe {
        for y in 0..h {
            let srow = src.add(y * src_stride);
            let drow = dst.add(y * dst_stride);
            let mut x = 0;
            while x + 8 <= w {
                let p = srow.add(x);
                let mut lo = c64;
                let mut hi = c64;
                let offs: [isize; 8] = [-3, -2, -1, 0, 1, 2, 3, 4];
                for i in 0..8 {
                    if f[i] == 0 {
                        continue;
                    }
                    let v8 = _mm_loadl_epi64(p.offset(offs[i]) as *const __m128i);
                    let v16 = _mm_unpacklo_epi8(v8, z);
                    let coeff = _mm_set1_epi16(f[i]);
                    let prod_lo = _mm_mullo_epi16(v16, coeff);
                    let prod_hi = _mm_mulhi_epi16(v16, coeff);
                    lo = _mm_add_epi32(lo, _mm_unpacklo_epi16(prod_lo, prod_hi));
                    hi = _mm_add_epi32(hi, _mm_unpackhi_epi16(prod_lo, prod_hi));
                }
                let s16 = _mm_packs_epi32(_mm_srai_epi32(lo, 7), _mm_srai_epi32(hi, 7));
                let mut out = _mm_packus_epi16(s16, s16);
                if avg {
                    let cur = _mm_loadl_epi64(drow.add(x) as *const __m128i);
                    out = _mm_avg_epu8(cur, out);
                }
                _mm_storel_epi64(drow.add(x) as *mut __m128i, out);
                x += 8;
            }
            while x < w {
                let p = srow.add(x);
                let val: u8 = filter_8tap_scalar(
                    [
                        *p.sub(3) as i32,
                        *p.sub(2) as i32,
                        *p.sub(1) as i32,
                        *p as i32,
                        *p.add(1) as i32,
                        *p.add(2) as i32,
                        *p.add(3) as i32,
                        *p.add(4) as i32,
                    ],
                    f,
                    8,
                );
                *drow.add(x) = if avg {
                    ((*drow.add(x) as u16 + val as u16 + 1) >> 1) as u8
                } else {
                    val
                };
                x += 1;
            }
        }
    }
}

/// Scalar 1D 8-tap MC (`put` or `avg`).
#[allow(clippy::too_many_arguments)]
fn do_8tap_1d_scalar<P: Vp9Pixel>(
    dst: &mut [P],
    dst_off: usize,
    dst_stride: usize,
    src: &[P],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    ds: isize,
    f: &[i16; 8],
    avg: bool,
    bpp: u8,
) {
    for y in 0..h {
        let srow = (src_off + y * src_stride) as isize;
        let drow = dst_off + y * dst_stride;
        for x in 0..w {
            let p = srow + x as isize;
            let val: P = filter_8tap_scalar(
                [
                    src[(p - 3 * ds) as usize].to_i32(),
                    src[(p - 2 * ds) as usize].to_i32(),
                    src[(p - ds) as usize].to_i32(),
                    src[p as usize].to_i32(),
                    src[(p + ds) as usize].to_i32(),
                    src[(p + 2 * ds) as usize].to_i32(),
                    src[(p + 3 * ds) as usize].to_i32(),
                    src[(p + 4 * ds) as usize].to_i32(),
                ],
                f,
                bpp,
            );
            dst[drow + x] = if avg {
                P::from_i32_clip((dst[drow + x].to_i32() + val.to_i32() + 1) >> 1, bpp)
            } else {
                val
            };
        }
    }
}

/// Dispatched unscaled VP9 motion compensation (`put` or `avg`, full-pel /
/// 8-tap smooth/regular/sharp / bilinear).
#[allow(clippy::too_many_arguments)]
pub fn vp9_mc<P: Vp9Pixel>(
    dst: &mut [P],
    dst_off: usize,
    dst_stride: usize,
    src: &[P],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: usize,
    my: usize,
    filter: usize,
    avg: bool,
    bpp: u8,
) {
    if mx == 0 && my == 0 {
        for y in 0..h {
            let s = src_off + y * src_stride;
            let d = dst_off + y * dst_stride;
            if avg {
                for x in 0..w {
                    dst[d + x] =
                        P::from_i32_clip((dst[d + x].to_i32() + src[s + x].to_i32() + 1) >> 1, bpp);
                }
            } else {
                dst[d..d + w].copy_from_slice(&src[s..s + w]);
            }
        }
        return;
    }

    if filter == FILTER_BILINEAR {
        let mx_i = mx as i32;
        let my_i = my as i32;
        if my == 0 {
            for y in 0..h {
                let s = src_off + y * src_stride;
                let d = dst_off + y * dst_stride;
                for x in 0..w {
                    let v: P = filter_bilin_scalar(
                        src[s + x].to_i32(),
                        src[s + x + 1].to_i32(),
                        mx_i,
                        bpp,
                    );
                    dst[d + x] = if avg {
                        P::from_i32_clip((dst[d + x].to_i32() + v.to_i32() + 1) >> 1, bpp)
                    } else {
                        v
                    };
                }
            }
        } else if mx == 0 {
            for y in 0..h {
                let s = src_off + y * src_stride;
                let d = dst_off + y * dst_stride;
                for x in 0..w {
                    let v: P = filter_bilin_scalar(
                        src[s + x].to_i32(),
                        src[s + x + src_stride].to_i32(),
                        my_i,
                        bpp,
                    );
                    dst[d + x] = if avg {
                        P::from_i32_clip((dst[d + x].to_i32() + v.to_i32() + 1) >> 1, bpp)
                    } else {
                        v
                    };
                }
            }
        } else {
            let mut tmp = [P::default(); 64 * 65];
            for y in 0..=h {
                let s = src_off + y * src_stride;
                let t = y * 64;
                for x in 0..w {
                    tmp[t + x] = filter_bilin_scalar(
                        src[s + x].to_i32(),
                        src[s + x + 1].to_i32(),
                        mx_i,
                        bpp,
                    );
                }
            }
            for y in 0..h {
                let t = y * 64;
                let d = dst_off + y * dst_stride;
                for x in 0..w {
                    let v: P = filter_bilin_scalar(
                        tmp[t + x].to_i32(),
                        tmp[t + x + 64].to_i32(),
                        my_i,
                        bpp,
                    );
                    dst[d + x] = if avg {
                        P::from_i32_clip((dst[d + x].to_i32() + v.to_i32() + 1) >> 1, bpp)
                    } else {
                        v
                    };
                }
            }
        }
        return;
    }

    let fx = &VP9_SUBPEL_FILTERS[filter][mx];
    let fy = &VP9_SUBPEL_FILTERS[filter][my];

    if my == 0 {
        #[cfg(target_arch = "aarch64")]
        if P::is_u8() && w >= 8 {
            unsafe {
                vp9_8tap_1d_h_u8_neon(
                    (dst.as_mut_ptr() as *mut u8).add(dst_off),
                    dst_stride,
                    (src.as_ptr() as *const u8).add(src_off),
                    src_stride,
                    w,
                    h,
                    fx,
                    avg,
                );
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if P::is_u8() && w >= 8 {
            unsafe {
                vp9_8tap_1d_h_u8_sse2(
                    (dst.as_mut_ptr() as *mut u8).add(dst_off),
                    dst_stride,
                    (src.as_ptr() as *const u8).add(src_off),
                    src_stride,
                    w,
                    h,
                    fx,
                    avg,
                );
            }
            return;
        }
        do_8tap_1d_scalar(
            dst, dst_off, dst_stride, src, src_off, src_stride, w, h, 1, fx, avg, bpp,
        );
    } else if mx == 0 {
        #[cfg(target_arch = "aarch64")]
        if P::is_u8() && w >= 8 {
            unsafe {
                vp9_8tap_1d_v_u8_neon(
                    (dst.as_mut_ptr() as *mut u8).add(dst_off),
                    dst_stride,
                    (src.as_ptr() as *const u8).add(src_off),
                    src_stride,
                    w,
                    h,
                    fy,
                    avg,
                );
            }
            return;
        }
        do_8tap_1d_scalar(
            dst,
            dst_off,
            dst_stride,
            src,
            src_off,
            src_stride,
            w,
            h,
            src_stride as isize,
            fy,
            avg,
            bpp,
        );
    } else {
        let mut tmp = [P::default(); 64 * 71];
        let tmp_h = h + 7;
        #[cfg(target_arch = "aarch64")]
        if P::is_u8() && w >= 8 {
            unsafe {
                vp9_8tap_1d_h_u8_neon(
                    tmp.as_mut_ptr() as *mut u8,
                    64,
                    (src.as_ptr() as *const u8).add(src_off - 3 * src_stride),
                    src_stride,
                    w,
                    tmp_h,
                    fx,
                    false,
                );
                vp9_8tap_1d_v_u8_neon(
                    (dst.as_mut_ptr() as *mut u8).add(dst_off),
                    dst_stride,
                    (tmp.as_ptr() as *const u8).add(3 * 64),
                    64,
                    w,
                    h,
                    fy,
                    avg,
                );
            }
            return;
        }
        do_8tap_1d_scalar(
            &mut tmp,
            0,
            64,
            src,
            src_off - 3 * src_stride,
            src_stride,
            w,
            tmp_h,
            1,
            fx,
            false,
            bpp,
        );
        do_8tap_1d_scalar(
            dst,
            dst_off,
            dst_stride,
            &tmp,
            3 * 64,
            64,
            w,
            h,
            64,
            fy,
            avg,
            bpp,
        );
    }
}

/// Scaled VP9 motion compensation (`do_scaled_8tap_c` / `do_scaled_bilin_c`).
#[allow(clippy::too_many_arguments)]
pub fn vp9_scaled_mc<P: Vp9Pixel>(
    dst: &mut [P],
    dst_off: usize,
    dst_stride: usize,
    src: &[P],
    src_off: usize,
    src_stride: usize,
    w: usize,
    h: usize,
    mx: usize,
    mut my: usize,
    dx: usize,
    dy: usize,
    filter: usize,
    avg: bool,
    bpp: u8,
) {
    if filter == FILTER_BILINEAR {
        let tmp_h = (((h - 1) * dy + my) >> 4) + 2;
        let mut tmp = vec![P::default(); 64 * tmp_h];
        for y in 0..tmp_h {
            let srow = src_off + y * src_stride;
            let trow = y * 64;
            let mut imx = mx;
            let mut ioff = 0usize;
            for x in 0..w {
                tmp[trow + x] = filter_bilin_scalar(
                    src[srow + ioff].to_i32(),
                    src[srow + ioff + 1].to_i32(),
                    imx as i32,
                    bpp,
                );
                imx += dx;
                ioff += imx >> 4;
                imx &= 0xF;
            }
        }
        let mut tbase = 0usize;
        for y in 0..h {
            let drow = dst_off + y * dst_stride;
            for x in 0..w {
                let v: P = filter_bilin_scalar(
                    tmp[tbase + x].to_i32(),
                    tmp[tbase + x + 64].to_i32(),
                    my as i32,
                    bpp,
                );
                dst[drow + x] = if avg {
                    P::from_i32_clip((dst[drow + x].to_i32() + v.to_i32() + 1) >> 1, bpp)
                } else {
                    v
                };
            }
            my += dy;
            tbase += (my >> 4) * 64;
            my &= 0xF;
        }
    } else {
        let filters = &VP9_SUBPEL_FILTERS[filter];
        let tmp_h = (((h - 1) * dy + my) >> 4) + 8;
        let mut tmp = vec![P::default(); 64 * tmp_h];
        for y in 0..tmp_h {
            let srow = src_off + y * src_stride - 3 * src_stride;
            let trow = y * 64;
            let mut imx = mx;
            let mut ioff = 0usize;
            for x in 0..w {
                let p = srow + ioff;
                tmp[trow + x] = filter_8tap_scalar(
                    [
                        src[p - 3].to_i32(),
                        src[p - 2].to_i32(),
                        src[p - 1].to_i32(),
                        src[p].to_i32(),
                        src[p + 1].to_i32(),
                        src[p + 2].to_i32(),
                        src[p + 3].to_i32(),
                        src[p + 4].to_i32(),
                    ],
                    &filters[imx],
                    bpp,
                );
                imx += dx;
                ioff += imx >> 4;
                imx &= 0xF;
            }
        }
        let mut tbase = 3 * 64;
        for y in 0..h {
            let drow = dst_off + y * dst_stride;
            let fy = &filters[my];
            for x in 0..w {
                let p = tbase + x;
                let v: P = filter_8tap_scalar(
                    [
                        tmp[p - 3 * 64].to_i32(),
                        tmp[p - 2 * 64].to_i32(),
                        tmp[p - 64].to_i32(),
                        tmp[p].to_i32(),
                        tmp[p + 64].to_i32(),
                        tmp[p + 2 * 64].to_i32(),
                        tmp[p + 3 * 64].to_i32(),
                        tmp[p + 4 * 64].to_i32(),
                    ],
                    fy,
                    bpp,
                );
                dst[drow + x] = if avg {
                    P::from_i32_clip((dst[drow + x].to_i32() + v.to_i32() + 1) >> 1, bpp)
                } else {
                    v
                };
            }
            my += dy;
            tbase += (my >> 4) * 64;
            my &= 0xF;
        }
    }
}

// ============================================================================
// Loop Filter (`vp9dsp_template.c`: 4/8/16-wide H & V, 8/10/12-bit)
// ============================================================================

#[inline(always)]
fn clip_intp2(v: i32, p: u32) -> i32 {
    let lo = -(1 << p);
    let hi = (1 << p) - 1;
    v.clamp(lo, hi)
}

/// Core 8-line VP9 loop filter (`loop_filter` in `vp9dsp_template.c`).
#[allow(clippy::too_many_arguments)]
pub fn vp9_loop_filter_8<P: Vp9Pixel>(
    buf: &mut [P],
    off: usize,
    stride: usize,
    dir_v: bool,
    wd: usize,
    e: i32,
    i_lim: i32,
    h_thr: i32,
    bpp: u8,
) {
    let (stridea, strideb) = if dir_v {
        (1isize, stride as isize)
    } else {
        (stride as isize, 1isize)
    };
    let shift = (bpp - 8) as u32;
    let f_flat = 1i32 << shift;
    let e = e << shift;
    let i_lim = i_lim << shift;
    let h_thr = h_thr << shift;
    let max_signed = (1i32 << (bpp - 1)) - 1;

    for lane in 0..8 {
        let base = off as isize + lane * stridea;
        let p3 = buf[(base - 4 * strideb) as usize].to_i32();
        let p2 = buf[(base - 3 * strideb) as usize].to_i32();
        let p1 = buf[(base - 2 * strideb) as usize].to_i32();
        let p0 = buf[(base - strideb) as usize].to_i32();
        let q0 = buf[base as usize].to_i32();
        let q1 = buf[(base + strideb) as usize].to_i32();
        let q2 = buf[(base + 2 * strideb) as usize].to_i32();
        let q3 = buf[(base + 3 * strideb) as usize].to_i32();

        let fm = (p3 - p2).abs() <= i_lim
            && (p2 - p1).abs() <= i_lim
            && (p1 - p0).abs() <= i_lim
            && (q1 - q0).abs() <= i_lim
            && (q2 - q1).abs() <= i_lim
            && (q3 - q2).abs() <= i_lim
            && (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) <= e;
        if !fm {
            continue;
        }

        let flat8in = wd >= 8
            && (p3 - p0).abs() <= f_flat
            && (p2 - p0).abs() <= f_flat
            && (p1 - p0).abs() <= f_flat
            && (q1 - q0).abs() <= f_flat
            && (q2 - q0).abs() <= f_flat
            && (q3 - q0).abs() <= f_flat;

        if wd >= 16 && flat8in {
            let p7 = buf[(base - 8 * strideb) as usize].to_i32();
            let p6 = buf[(base - 7 * strideb) as usize].to_i32();
            let p5 = buf[(base - 6 * strideb) as usize].to_i32();
            let p4 = buf[(base - 5 * strideb) as usize].to_i32();
            let q4 = buf[(base + 4 * strideb) as usize].to_i32();
            let q5 = buf[(base + 5 * strideb) as usize].to_i32();
            let q6 = buf[(base + 6 * strideb) as usize].to_i32();
            let q7 = buf[(base + 7 * strideb) as usize].to_i32();
            let flat8out = (p7 - p0).abs() <= f_flat
                && (p6 - p0).abs() <= f_flat
                && (p5 - p0).abs() <= f_flat
                && (p4 - p0).abs() <= f_flat
                && (q4 - q0).abs() <= f_flat
                && (q5 - q0).abs() <= f_flat
                && (q6 - q0).abs() <= f_flat
                && (q7 - q0).abs() <= f_flat;
            if flat8out {
                let mut set = |k: isize, v: i32| {
                    buf[(base + k * strideb) as usize] = P::from_i32_clip(v, bpp);
                };
                set(
                    -7,
                    (p7 * 7 + p6 * 2 + p5 + p4 + p3 + p2 + p1 + p0 + q0 + 8) >> 4,
                );
                set(
                    -6,
                    (p7 * 6 + p6 + p5 * 2 + p4 + p3 + p2 + p1 + p0 + q0 + q1 + 8) >> 4,
                );
                set(
                    -5,
                    (p7 * 5 + p6 + p5 + p4 * 2 + p3 + p2 + p1 + p0 + q0 + q1 + q2 + 8) >> 4,
                );
                set(
                    -4,
                    (p7 * 4 + p6 + p5 + p4 + p3 * 2 + p2 + p1 + p0 + q0 + q1 + q2 + q3 + 8) >> 4,
                );
                set(
                    -3,
                    (p7 * 3 + p6 + p5 + p4 + p3 + p2 * 2 + p1 + p0 + q0 + q1 + q2 + q3 + q4 + 8)
                        >> 4,
                );
                set(
                    -2,
                    (p7 * 2
                        + p6
                        + p5
                        + p4
                        + p3
                        + p2
                        + p1 * 2
                        + p0
                        + q0
                        + q1
                        + q2
                        + q3
                        + q4
                        + q5
                        + 8)
                        >> 4,
                );
                set(
                    -1,
                    (p7 + p6
                        + p5
                        + p4
                        + p3
                        + p2
                        + p1
                        + p0 * 2
                        + q0
                        + q1
                        + q2
                        + q3
                        + q4
                        + q5
                        + q6
                        + 8)
                        >> 4,
                );
                set(
                    0,
                    (p6 + p5
                        + p4
                        + p3
                        + p2
                        + p1
                        + p0
                        + q0 * 2
                        + q1
                        + q2
                        + q3
                        + q4
                        + q5
                        + q6
                        + q7
                        + 8)
                        >> 4,
                );
                set(
                    1,
                    (p5 + p4
                        + p3
                        + p2
                        + p1
                        + p0
                        + q0
                        + q1 * 2
                        + q2
                        + q3
                        + q4
                        + q5
                        + q6
                        + q7 * 2
                        + 8)
                        >> 4,
                );
                set(
                    2,
                    (p4 + p3 + p2 + p1 + p0 + q0 + q1 + q2 * 2 + q3 + q4 + q5 + q6 + q7 * 3 + 8)
                        >> 4,
                );
                set(
                    3,
                    (p3 + p2 + p1 + p0 + q0 + q1 + q2 + q3 * 2 + q4 + q5 + q6 + q7 * 4 + 8) >> 4,
                );
                set(
                    4,
                    (p2 + p1 + p0 + q0 + q1 + q2 + q3 + q4 * 2 + q5 + q6 + q7 * 5 + 8) >> 4,
                );
                set(
                    5,
                    (p1 + p0 + q0 + q1 + q2 + q3 + q4 + q5 * 2 + q6 + q7 * 6 + 8) >> 4,
                );
                set(
                    6,
                    (p0 + q0 + q1 + q2 + q3 + q4 + q5 + q6 * 2 + q7 * 7 + 8) >> 4,
                );
                continue;
            }
        }

        let mut set = |k: isize, v: i32| {
            buf[(base + k * strideb) as usize] = P::from_i32_clip(v, bpp);
        };

        if wd >= 8 && flat8in {
            set(-3, (p3 * 3 + 2 * p2 + p1 + p0 + q0 + 4) >> 3);
            set(-2, (p3 * 2 + p2 + 2 * p1 + p0 + q0 + q1 + 4) >> 3);
            set(-1, (p3 + p2 + p1 + 2 * p0 + q0 + q1 + q2 + 4) >> 3);
            set(0, (p2 + p1 + p0 + 2 * q0 + q1 + q2 + q3 + 4) >> 3);
            set(1, (p1 + p0 + q0 + 2 * q1 + q2 + q3 * 2 + 4) >> 3);
            set(2, (p0 + q0 + q1 + 2 * q2 + q3 * 3 + 4) >> 3);
        } else {
            let hev = (p1 - p0).abs() > h_thr || (q1 - q0).abs() > h_thr;
            if hev {
                let f = clip_intp2(p1 - q1, (bpp - 1) as u32);
                let f = clip_intp2(3 * (q0 - p0) + f, (bpp - 1) as u32);
                let f1 = (f + 4).min(max_signed) >> 3;
                let f2 = (f + 3).min(max_signed) >> 3;
                set(-1, p0 + f2);
                set(0, q0 - f1);
            } else {
                let f = clip_intp2(3 * (q0 - p0), (bpp - 1) as u32);
                let f1 = (f + 4).min(max_signed) >> 3;
                let f2 = (f + 3).min(max_signed) >> 3;
                set(-1, p0 + f2);
                set(0, q0 - f1);
                let f_in = (f1 + 1) >> 1;
                set(-2, p1 + f_in);
                set(1, q1 - f_in);
            }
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
    fn simd_matches_scalar_vp9_8tap_mc() {
        let mut rng = 0x9876_5432_10FE_DCBAu64;
        let mut src = [0u8; 80 * 80];
        for b in &mut src {
            *b = (lcg(&mut rng) >> 56) as u8;
        }
        for filter in [FILTER_8TAP_SMOOTH, FILTER_8TAP_REGULAR, FILTER_8TAP_SHARP] {
            for &avg in &[false, true] {
                for (m, taps) in VP9_SUBPEL_FILTERS[filter].iter().enumerate().skip(1) {
                    let mut a = [100u8; 32 * 32];
                    let mut b = a;
                    vp9_mc(
                        &mut a,
                        0,
                        32,
                        &src,
                        8 * 80 + 8,
                        80,
                        16,
                        16,
                        m,
                        0,
                        filter,
                        avg,
                        8,
                    );
                    do_8tap_1d_scalar(&mut b, 0, 32, &src, 8 * 80 + 8, 80, 16, 16, 1, taps, avg, 8);
                    assert_eq!(a, b, "8tap H mismatch filter={filter} avg={avg} mx={m}");

                    vp9_mc(
                        &mut a,
                        0,
                        32,
                        &src,
                        8 * 80 + 8,
                        80,
                        16,
                        16,
                        0,
                        m,
                        filter,
                        avg,
                        8,
                    );
                    do_8tap_1d_scalar(
                        &mut b,
                        0,
                        32,
                        &src,
                        8 * 80 + 8,
                        80,
                        16,
                        16,
                        80,
                        taps,
                        avg,
                        8,
                    );
                    assert_eq!(a, b, "8tap V mismatch filter={filter} avg={avg} my={m}");
                }
            }
        }
    }
}
