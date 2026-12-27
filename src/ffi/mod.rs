//! C-ABI & FFI interface for `ffmpeg_rs` (`#[repr(C)]` types + `extern "C"`
//! exports matching `./FFmpeg` headers).
//!
//! Exports `ffrs_*` symbols (prefix avoids collisions when linked alongside
//! upstream `libav*` libraries) so C/C++/Swift/Python callers on both
//! `aarch64` (macOS/Linux) and `x86_64` (Linux/macOS/Windows) can invoke our
//! SIMD + parallel Rust `libavutil`, `libswscale`, and `libswresample` engines
//! directly across the C ABI.
//!
//! See `include/ffmpeg_rs.h` for the matching C header.

use std::ffi::{CStr, c_char, c_int, c_void};

use crate::{
    swresample::{SwrContext, resample::bessel_i0},
    swscale::{ScaleAlgorithm, ScaleContext, ScaleEngine, ScaleOptions},
    util::{
        channel_layout::ChannelLayout,
        cpu,
        float_dsp::FloatDspContext,
        frame::Frame,
        mathematics::{self, Rounding},
        mem,
        pixfmt::PixelFormat,
        rational::Rational,
        samplefmt::SampleFormat,
    },
};

/// ABI-identical mirror of `AVRational` (`FFmpeg/libavutil/rational.h:58`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AVRational {
    pub num: c_int,
    pub den: c_int,
}

impl From<Rational> for AVRational {
    fn from(r: Rational) -> Self {
        Self {
            num: r.num as c_int,
            den: r.den as c_int,
        }
    }
}

impl From<AVRational> for Rational {
    fn from(r: AVRational) -> Self {
        Rational::new(r.num, r.den)
    }
}

/// Opaque C handle wrapping [`ScaleContext`].
pub struct FfrsSwsContext {
    ctx: ScaleContext,
    src_fmt: PixelFormat,
    src_w: u32,
    src_h: u32,
    dst_fmt: PixelFormat,
    dst_w: u32,
    dst_h: u32,
}

/// Opaque C handle wrapping [`SwrContext`].
pub struct FfrsSwrContext {
    ctx: SwrContext,
    in_fmt: SampleFormat,
    out_fmt: SampleFormat,
    in_ch: usize,
    out_ch: usize,
}

/// Opaque C handle wrapping [`crate::codec::video::h264::H264Decoder`].
pub struct FfrsH264Decoder {
    dec: crate::codec::video::h264::H264Decoder,
}

// ===========================================================================
// libavutil: CPU flags, OS time, 64B-aligned SIMD memory, math, formats
// ===========================================================================

#[unsafe(no_mangle)]
pub extern "C" fn ffrs_av_get_cpu_flags() -> c_int {
    cpu::av_get_cpu_flags() as c_int
}

#[unsafe(no_mangle)]
pub extern "C" fn ffrs_av_force_cpu_flags(flags: c_int) {
    cpu::av_force_cpu_flags(flags);
}

#[unsafe(no_mangle)]
pub extern "C" fn ffrs_av_cpu_count() -> c_int {
    cpu::av_cpu_count() as c_int
}

#[unsafe(no_mangle)]
pub extern "C" fn ffrs_av_cpu_force_count(count: c_int) {
    cpu::av_cpu_force_count(count);
}

#[unsafe(no_mangle)]
pub extern "C" fn ffrs_av_cpu_max_align() -> usize {
    cpu::av_cpu_max_align()
}

#[unsafe(no_mangle)]
pub extern "C" fn ffrs_av_gettime_relative() -> i64 {
    cpu::av_gettime_relative()
}

/// # Safety
/// Returned pointer must be released with [`ffrs_av_free`] or [`ffrs_av_freep`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_av_malloc(size: usize) -> *mut c_void {
    unsafe { mem::av_malloc(size) }
}

/// # Safety
/// Returned pointer must be released with [`ffrs_av_free`] or [`ffrs_av_freep`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_av_mallocz(size: usize) -> *mut c_void {
    unsafe { mem::av_mallocz(size) }
}

/// # Safety
/// `ptr` must be null or from [`ffrs_av_malloc`]/[`ffrs_av_mallocz`]/[`ffrs_av_realloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_av_realloc(ptr: *mut c_void, size: usize) -> *mut c_void {
    unsafe { mem::av_realloc(ptr, size) }
}

/// # Safety
/// `ptr` must be null or from [`ffrs_av_malloc*`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_av_free(ptr: *mut c_void) {
    unsafe { mem::av_free(ptr) }
}

/// # Safety
/// `arg` must be null or point to a pointer obtained from [`ffrs_av_malloc*`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_av_freep(arg: *mut *mut c_void) {
    unsafe { mem::av_freep(arg) }
}

#[unsafe(no_mangle)]
pub extern "C" fn ffrs_av_gcd(a: i64, b: i64) -> i64 {
    mathematics::gcd(a, b)
}

#[unsafe(no_mangle)]
pub extern "C" fn ffrs_av_rescale(a: i64, b: i64, c: i64) -> i64 {
    mathematics::rescale(a, b, c)
}

#[unsafe(no_mangle)]
pub extern "C" fn ffrs_av_rescale_rnd(a: i64, b: i64, c: i64, rnd: c_int) -> i64 {
    let r = match rnd & 7 {
        0 => Rounding::Zero,
        1 => Rounding::Inf,
        2 => Rounding::Down,
        3 => Rounding::Up,
        _ => Rounding::NearInf,
    };
    let pass_minmax = (rnd & 8192) != 0;
    mathematics::rescale_rnd(a, b, c, r, pass_minmax)
}

#[unsafe(no_mangle)]
pub extern "C" fn ffrs_av_rescale_q(a: i64, bq: AVRational, cq: AVRational) -> i64 {
    mathematics::rescale_q(a, bq.into(), cq.into())
}

/// # Safety
/// `dst_num` and `dst_den` must be valid writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_av_reduce(
    dst_num: *mut c_int,
    dst_den: *mut c_int,
    num: i64,
    den: i64,
    max: i64,
) -> c_int {
    if dst_num.is_null() || dst_den.is_null() {
        return 0;
    }
    let (r, exact) = Rational::reduce(num, den, max);
    unsafe {
        *dst_num = r.num as c_int;
        *dst_den = r.den as c_int;
    }
    exact as c_int
}

#[unsafe(no_mangle)]
pub extern "C" fn ffrs_av_d2q(d: f64, max: c_int) -> AVRational {
    Rational::from_f64(d, max).into()
}

#[unsafe(no_mangle)]
pub extern "C" fn ffrs_av_bessel_i0(x: f64) -> f64 {
    bessel_i0(x)
}

/// # Safety
/// `name` must be a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_av_get_pix_fmt(name: *const c_char) -> c_int {
    if name.is_null() {
        return -1;
    }
    let Ok(s) = (unsafe { CStr::from_ptr(name) }).to_str() else {
        return -1;
    };
    PixelFormat::from_name(s).map_or(-1, pix_fmt_to_c)
}

fn pix_fmt_to_c(fmt: PixelFormat) -> c_int {
    match fmt {
        PixelFormat::Yuv420p => 0,
        PixelFormat::Rgb24 => 2,
        PixelFormat::Bgr24 => 3,
        PixelFormat::Gray8 => 8,
        PixelFormat::Argb => 25,
        PixelFormat::Rgba => 26,
        PixelFormat::Abgr => 27,
        PixelFormat::Bgra => 28,
        other => other as c_int + 1000,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ffrs_av_get_bytes_per_sample(sample_fmt: c_int) -> c_int {
    sample_fmt_from_c(sample_fmt).map_or(0, |f| f.bytes_per_sample() as c_int)
}

// ===========================================================================
// libavutil/float_dsp: C-callable NEON / SSE / AVX2+FMA3 SIMD kernels
// ===========================================================================

/// # Safety
/// `dst`, `src0`, `src1` must be valid for `len` `f32` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_vector_fmul(
    dst: *mut f32,
    src0: *const f32,
    src1: *const f32,
    len: c_int,
) {
    if dst.is_null() || src0.is_null() || src1.is_null() || len <= 0 {
        return;
    }
    let n = len as usize;
    let d = unsafe { std::slice::from_raw_parts_mut(dst, n) };
    let a = unsafe { std::slice::from_raw_parts(src0, n) };
    let b = unsafe { std::slice::from_raw_parts(src1, n) };
    FloatDspContext::new().vector_fmul(d, a, b);
}

/// # Safety
/// `dst` and `src` must be valid for `len` `f32` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_vector_fmac_scalar(
    dst: *mut f32,
    src: *const f32,
    mul: f32,
    len: c_int,
) {
    if dst.is_null() || src.is_null() || len <= 0 {
        return;
    }
    let n = len as usize;
    let d = unsafe { std::slice::from_raw_parts_mut(dst, n) };
    let s = unsafe { std::slice::from_raw_parts(src, n) };
    FloatDspContext::new().vector_fmac_scalar(d, s, mul);
}

/// # Safety
/// `v1` and `v2` must be valid for `len` `f32` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_scalarproduct_float(
    v1: *const f32,
    v2: *const f32,
    len: c_int,
) -> f32 {
    if v1.is_null() || v2.is_null() || len <= 0 {
        return 0.0;
    }
    let n = len as usize;
    let a = unsafe { std::slice::from_raw_parts(v1, n) };
    let b = unsafe { std::slice::from_raw_parts(v2, n) };
    FloatDspContext::new().scalarproduct_float(a, b)
}

// ===========================================================================
// libswscale: C-ABI wrapper around SIMD + parallel ScaleContext
// ===========================================================================

fn pix_fmt_from_c(fmt: c_int) -> Option<PixelFormat> {
    match fmt {
        0 => Some(PixelFormat::Yuv420p),
        2 => Some(PixelFormat::Rgb24),
        3 => Some(PixelFormat::Bgr24),
        8 => Some(PixelFormat::Gray8),
        25 => Some(PixelFormat::Argb),
        26 => Some(PixelFormat::Rgba),
        27 => Some(PixelFormat::Abgr),
        28 => Some(PixelFormat::Bgra),
        _ => None,
    }
}

fn scale_algo_from_flags(flags: c_int) -> ScaleAlgorithm {
    match flags {
        0x10 => ScaleAlgorithm::Nearest,  // SWS_POINT
        0x02 => ScaleAlgorithm::Bilinear, // SWS_BILINEAR
        0x04 => ScaleAlgorithm::Bicubic,  // SWS_BICUBIC
        0x20 => ScaleAlgorithm::Area,     // SWS_AREA
        0x80 => ScaleAlgorithm::Gauss,    // SWS_GAUSS
        0x100 => ScaleAlgorithm::Sinc,    // SWS_SINC
        0x200 => ScaleAlgorithm::Lanczos, // SWS_LANCZOS
        0x400 => ScaleAlgorithm::Spline,  // SWS_SPLINE
        _ => ScaleAlgorithm::Bicubic,
    }
}

/// Allocate a `ScaleContext` matching `sws_getContext` (`libswscale/swscale.h`).
/// `src_fmt`/`dst_fmt` use FFmpeg `AVPixelFormat` numeric IDs (0=YUV420P, 2=RGB24, 8=GRAY8, ...);
/// `flags` uses `SWS_*` algorithm flags (0x200=SWS_LANCZOS, 0x04=SWS_BICUBIC, etc.).
#[unsafe(no_mangle)]
pub extern "C" fn ffrs_sws_getContext(
    src_w: c_int,
    src_h: c_int,
    src_fmt: c_int,
    dst_w: c_int,
    dst_h: c_int,
    dst_fmt: c_int,
    flags: c_int,
) -> *mut FfrsSwsContext {
    if src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0 {
        return std::ptr::null_mut();
    }
    let (Some(sf), Some(df)) = (pix_fmt_from_c(src_fmt), pix_fmt_from_c(dst_fmt)) else {
        return std::ptr::null_mut();
    };
    let opts = ScaleOptions {
        algorithm: scale_algo_from_flags(flags),
        engine: ScaleEngine::Cpu,
    };
    let Ok(ctx) = ScaleContext::new(
        (sf, src_w as u32, src_h as u32),
        (df, dst_w as u32, dst_h as u32),
        opts,
    ) else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(FfrsSwsContext {
        ctx,
        src_fmt: sf,
        src_w: src_w as u32,
        src_h: src_h as u32,
        dst_fmt: df,
        dst_w: dst_w as u32,
        dst_h: dst_h as u32,
    }))
}

/// Free a context created by [`ffrs_sws_getContext`].
///
/// # Safety
/// `ctx` must be null or a live pointer returned by [`ffrs_sws_getContext`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_sws_freeContext(ctx: *mut FfrsSwsContext) {
    if !ctx.is_null() {
        drop(unsafe { Box::from_raw(ctx) });
    }
}

/// Scale one frame via C plane pointers & strides (`sws_scale`).
/// Returns `dst_h` on success or a negative error code on failure.
///
/// # Safety
/// Plane pointers and strides must cover the full `src_w × src_h` and `dst_w × dst_h` images.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_sws_scale(
    ctx: *mut FfrsSwsContext,
    src_slice: *const *const u8,
    src_stride: *const c_int,
    dst: *const *mut u8,
    dst_stride: *const c_int,
) -> c_int {
    if ctx.is_null()
        || src_slice.is_null()
        || src_stride.is_null()
        || dst.is_null()
        || dst_stride.is_null()
    {
        return -22; // -EINVAL
    }
    let h = unsafe { &mut *ctx };
    let Ok(mut src_frame) = Frame::alloc(h.src_fmt, h.src_w, h.src_h) else {
        return -12;
    };
    let Ok(mut dst_frame) = Frame::alloc(h.dst_fmt, h.dst_w, h.dst_h) else {
        return -12;
    };

    // Copy input planes from caller C buffers
    for p in 0..src_frame.planes.len() {
        let sp = unsafe { *src_slice.add(p) };
        let sls = unsafe { *src_stride.add(p) } as usize;
        if sp.is_null() || sls == 0 {
            return -22;
        }
        let rows = src_frame.planes[p].rows;
        let dls = src_frame.linesize(p);
        let copy_w = sls.min(dls);
        let dst_p = src_frame.plane_mut(p);
        for r in 0..rows {
            let src_row = unsafe { std::slice::from_raw_parts(sp.add(r * sls), copy_w) };
            dst_p[r * dls..r * dls + copy_w].copy_from_slice(src_row);
        }
    }

    if h.ctx.scale(&src_frame, &mut dst_frame).is_err() {
        return -1;
    }

    // Copy output planes into caller C buffers
    for p in 0..dst_frame.planes.len() {
        let dp = unsafe { *dst.add(p) };
        let dls = unsafe { *dst_stride.add(p) } as usize;
        if dp.is_null() || dls == 0 {
            return -22;
        }
        let rows = dst_frame.planes[p].rows;
        let sls = dst_frame.linesize(p);
        let copy_w = sls.min(dls);
        let src_p = dst_frame.plane(p);
        for r in 0..rows {
            let dst_row = unsafe { std::slice::from_raw_parts_mut(dp.add(r * dls), copy_w) };
            dst_row.copy_from_slice(&src_p[r * sls..r * sls + copy_w]);
        }
    }

    h.dst_h as c_int
}

// ===========================================================================
// libswresample: C-ABI wrapper around SIMD + parallel SwrContext
// ===========================================================================

fn sample_fmt_from_c(fmt: c_int) -> Option<SampleFormat> {
    match fmt {
        0 => Some(SampleFormat::U8),
        1 => Some(SampleFormat::S16),
        2 => Some(SampleFormat::S32),
        3 => Some(SampleFormat::Flt),
        4 => Some(SampleFormat::Dbl),
        5 => Some(SampleFormat::U8p),
        6 => Some(SampleFormat::S16p),
        7 => Some(SampleFormat::S32p),
        8 => Some(SampleFormat::Fltp),
        9 => Some(SampleFormat::Dblp),
        _ => None,
    }
}

/// Allocate and initialize an `SwrContext` (C-ABI `swr_alloc_set_opts2` analog).
/// `in_fmt`/`out_fmt` use FFmpeg `AVSampleFormat` numeric IDs (1=S16, 3=FLT, 6=S16P, 8=FLTP, ...).
#[unsafe(no_mangle)]
pub extern "C" fn ffrs_swr_alloc_init(
    out_ch: c_int,
    out_fmt: c_int,
    out_rate: c_int,
    in_ch: c_int,
    in_fmt: c_int,
    in_rate: c_int,
) -> *mut FfrsSwrContext {
    if out_ch <= 0 || in_ch <= 0 || out_rate <= 0 || in_rate <= 0 {
        return std::ptr::null_mut();
    }
    let (Some(ofmt), Some(ifmt)) = (sample_fmt_from_c(out_fmt), sample_fmt_from_c(in_fmt)) else {
        return std::ptr::null_mut();
    };
    let out_layout = ChannelLayout::default_for(out_ch as usize);
    let in_layout = ChannelLayout::default_for(in_ch as usize);
    let Ok(mut ctx) =
        SwrContext::alloc_set_opts2(None, &out_layout, ofmt, out_rate, &in_layout, ifmt, in_rate)
    else {
        return std::ptr::null_mut();
    };
    if ctx.init().is_err() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(FfrsSwrContext {
        ctx,
        in_fmt: ifmt,
        out_fmt: ofmt,
        in_ch: in_ch as usize,
        out_ch: out_ch as usize,
    }))
}

/// Convert / resample interleaved or planar audio buffers (`swr_convert`).
/// Returns number of output samples per channel, or negative error code.
///
/// # Safety
/// `out` must point to `out_planes` writable buffers covering `out_count` samples;
/// `in_` (if non-null and `in_count > 0`) must point to `in_planes` readable buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_swr_convert(
    ctx: *mut FfrsSwrContext,
    out: *const *mut u8,
    out_count: c_int,
    in_: *const *const u8,
    in_count: c_int,
) -> c_int {
    if ctx.is_null() || out.is_null() || out_count <= 0 {
        return -22;
    }
    let h = unsafe { &mut *ctx };
    let out_planes = if h.out_fmt.is_planar() { h.out_ch } else { 1 };
    let out_bps = h.out_fmt.bytes_per_sample();
    let out_stride = if h.out_fmt.is_planar() {
        out_count as usize * out_bps
    } else {
        out_count as usize * h.out_ch * out_bps
    };
    let mut out_slices: Vec<&mut [u8]> = Vec::with_capacity(out_planes);
    for p in 0..out_planes {
        let ptr = unsafe { *out.add(p) };
        if ptr.is_null() {
            return -22;
        }
        out_slices.push(unsafe { std::slice::from_raw_parts_mut(ptr, out_stride) });
    }

    let in_slices_opt: Option<Vec<&[u8]>> = if in_.is_null() || in_count <= 0 {
        None
    } else {
        let in_planes = if h.in_fmt.is_planar() { h.in_ch } else { 1 };
        let in_bps = h.in_fmt.bytes_per_sample();
        let in_stride = if h.in_fmt.is_planar() {
            in_count as usize * in_bps
        } else {
            in_count as usize * h.in_ch * in_bps
        };
        let mut v = Vec::with_capacity(in_planes);
        for p in 0..in_planes {
            let ptr = unsafe { *in_.add(p) };
            if ptr.is_null() {
                return -22;
            }
            v.push(unsafe { std::slice::from_raw_parts(ptr, in_stride) });
        }
        Some(v)
    };

    let res = match &in_slices_opt {
        Some(inp) => h.ctx.convert(
            Some(&mut out_slices),
            out_count as usize,
            Some(inp),
            in_count as usize,
        ),
        None => h
            .ctx
            .convert(Some(&mut out_slices), out_count as usize, None, 0),
    };
    match res {
        Ok(n) => n as c_int,
        Err(_) => -1,
    }
}

/// Free a context created by [`ffrs_swr_alloc_init`].
///
/// # Safety
/// `ctx` must be null or a live pointer returned by [`ffrs_swr_alloc_init`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_swr_free(ctx: *mut FfrsSwrContext) {
    if !ctx.is_null() {
        drop(unsafe { Box::from_raw(ctx) });
    }
}

// ===========================================================================
// libavcodec: H.264 High-profile Annex-B decoder C-ABI
// ===========================================================================

/// Allocate and initialize an H.264 decoder handle (`Baseline`/`Main`/`High`).
#[unsafe(no_mangle)]
pub extern "C" fn ffrs_h264_decoder_alloc() -> *mut FfrsH264Decoder {
    use crate::codec::{CodecId, CodecParameters, traits::Decoder};
    let mut dec = crate::codec::video::h264::H264Decoder::new();
    let par = CodecParameters {
        codec_id: CodecId::H264,
        ..CodecParameters::default()
    };
    if dec.init(&par).is_err() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(FfrsH264Decoder { dec }))
}

/// Decode an Annex-B H.264 bitstream into tightly packed YUV420p frames.
///
/// - If `out_yuv` is non-null, writes up to `out_cap` bytes of planar YUV420p
///   frames (Y then U then V per frame) and stores total bytes written in `*out_bytes`.
/// - Stores `(width, height)` in `out_w`/`out_h` if non-null.
/// - Returns the number of decoded frames (`>= 0`), or negative on error.
///
/// # Safety
/// `ctx` and `data` must be valid for `data_len` bytes; `out_yuv` must be
/// writable for `out_cap` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_h264_decode_annex_b(
    ctx: *mut FfrsH264Decoder,
    data: *const u8,
    data_len: usize,
    out_yuv: *mut u8,
    out_cap: usize,
    out_bytes: *mut usize,
    out_w: *mut c_int,
    out_h: *mut c_int,
) -> c_int {
    use crate::codec::{Packet, traits::Decoder};
    if ctx.is_null() || (data.is_null() && data_len > 0) {
        return -22;
    }
    let h = unsafe { &mut *ctx };
    let slice = if data_len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(data, data_len) }
    };
    let pkt = Packet::from_vec(slice.to_vec());
    if h.dec.send_packet(Some(&pkt)).is_err() || h.dec.send_packet(None).is_err() {
        return -1;
    }
    let mut frames = Vec::new();
    while let Ok(f) = h.dec.receive_frame() {
        frames.push(f);
    }
    if let Some(first) = frames.first() {
        if !out_w.is_null() {
            unsafe { *out_w = first.width as c_int };
        }
        if !out_h.is_null() {
            unsafe { *out_h = first.height as c_int };
        }
    }
    let mut written = 0usize;
    if !out_yuv.is_null() {
        let dst = unsafe { std::slice::from_raw_parts_mut(out_yuv, out_cap) };
        for f in &frames {
            let w = f.width as usize;
            let h = f.height as usize;
            let need = w * h * 3 / 2;
            if written + need > dst.len() {
                break;
            }
            let ls0 = f.linesize(0);
            let p0 = f.plane(0);
            for r in 0..h {
                dst[written..written + w].copy_from_slice(&p0[r * ls0..r * ls0 + w]);
                written += w;
            }
            for plane_idx in 1..3 {
                let ls = f.linesize(plane_idx);
                let p = f.plane(plane_idx);
                let cw = w / 2;
                let ch = h / 2;
                for r in 0..ch {
                    dst[written..written + cw].copy_from_slice(&p[r * ls..r * ls + cw]);
                    written += cw;
                }
            }
        }
    }
    if !out_bytes.is_null() {
        unsafe { *out_bytes = written };
    }
    frames.len() as c_int
}

/// Free a decoder allocated by [`ffrs_h264_decoder_alloc`].
///
/// # Safety
/// `ctx` must be null or a live pointer returned by [`ffrs_h264_decoder_alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_h264_decoder_free(ctx: *mut FfrsH264Decoder) {
    if !ctx.is_null() {
        drop(unsafe { Box::from_raw(ctx) });
    }
}
