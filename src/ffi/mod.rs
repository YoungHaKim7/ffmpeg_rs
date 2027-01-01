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

/// Opaque C handle wrapping any streaming video [`crate::codec::traits::Decoder`]
/// (`vp8`, `vp9`, `av1`, `h264`, `mpeg1video`, `mpeg2video`).
pub struct FfrsVideoDecoder {
    dec: Box<dyn crate::codec::traits::Decoder>,
}

/// Opaque C handle wrapping [`crate::codec::audio::adpcm::AdpcmDecoder`].
pub struct FfrsAdpcmDecoder {
    dec: crate::codec::audio::adpcm::AdpcmDecoder,
    channels: usize,
}

/// Opaque C handle wrapping [`crate::codec::audio::g728::G728Decoder`].
pub struct FfrsG728Decoder {
    dec: crate::codec::audio::g728::G728Decoder,
}

/// Opaque C handle wrapping per-channel SIMD DSD-to-PCM state.
pub struct FfrsDsd2Pcm {
    ch: crate::codec::audio::dsd::Dsd2PcmChannel,
}

/// ABI-identical mirror of `AVPacketSideData` (`FFmpeg/libavcodec/packet.h`)
/// for passing side data into C-ABI bitstream filter functions.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct FfrsPacketSideData {
    /// `AVPacketSideDataType` enum value (`0..=43`).
    pub kind: c_int,
    pub data: *const u8,
    pub size: usize,
}

/// Opaque C handle wrapping [`crate::codec::audio::dsd::DsdEncoder`].
pub struct FfrsDsdEncoder {
    enc: crate::codec::audio::dsd::DsdEncoder,
    channels: usize,
}

/// Opaque C handle wrapping [`crate::codec::bsf::BsfContext`] (`AVBSFContext`).
pub struct FfrsBsfContext {
    ctx: crate::codec::bsf::BsfContext,
}

/// Opaque C handle wrapping [`crate::codec::bsf::BsfGraph`] (`AVBitStreamFilterGraph`, FFmpeg 9.1).
pub struct FfrsBsfGraph {
    graph: crate::codec::bsf::BsfGraph,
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
        n if n >= 1000 => {
            let idx = (n - 1000) as usize;
            PixelFormat::ALL
                .iter()
                .copied()
                .find(|&f| (f as usize) == idx)
        }
        _ => None,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ffrs_av_get_bits_per_pixel(pix_fmt: c_int) -> c_int {
    pix_fmt_from_c(pix_fmt).map_or(0, |f| crate::util::pixdesc::bits_per_pixel(f) as c_int)
}

#[unsafe(no_mangle)]
pub extern "C" fn ffrs_av_image_get_buffer_size(
    pix_fmt: c_int,
    width: c_int,
    height: c_int,
    align: c_int,
) -> c_int {
    if width <= 0 || height <= 0 || align <= 0 {
        return -22;
    }
    let Some(fmt) = pix_fmt_from_c(pix_fmt) else {
        return -22;
    };
    match crate::util::imgutils::get_buffer_size(fmt, width as u32, height as u32, align as usize) {
        Ok(sz) => sz as c_int,
        Err(ref e) => ffrs_err_code(e),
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

// ===========================================================================
// libavcodec: ADPCM family (59 codecs) C-ABI
// ===========================================================================

/// Allocate and initialize an ADPCM decoder by canonical FFmpeg codec name
/// (e.g. `"adpcm_ima_wav"`, `"adpcm_ms"`, `"adpcm_ima_xbox"`,
/// `"adpcm_ima_citrix"`, `"adpcm_rhetorex"`, ...).
///
/// # Safety
/// `codec_name` must be a valid NUL-terminated UTF-8 string; `extradata` must
/// be readable for `extradata_size` bytes when non-null and `extradata_size > 0`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_adpcm_decoder_alloc(
    codec_name: *const c_char,
    channels: c_int,
    sample_rate: c_int,
    block_align: c_int,
    bits_per_coded_sample: c_int,
    extradata: *const u8,
    extradata_size: usize,
) -> *mut FfrsAdpcmDecoder {
    use crate::codec::{CodecId, CodecParameters, MediaType, traits::AudioDecoder};
    if codec_name.is_null() || channels <= 0 || sample_rate <= 0 {
        return std::ptr::null_mut();
    }
    let Ok(name) = unsafe { CStr::from_ptr(codec_name) }.to_str() else {
        return std::ptr::null_mut();
    };
    let Some(codec_id) = CodecId::from_name(name) else {
        return std::ptr::null_mut();
    };
    if !codec_id.is_adpcm() {
        return std::ptr::null_mut();
    }
    let ed = if !extradata.is_null() && extradata_size > 0 {
        unsafe { std::slice::from_raw_parts(extradata, extradata_size) }.to_vec()
    } else {
        Vec::new()
    };
    let par = CodecParameters {
        codec_type: MediaType::Audio,
        codec_id,
        sample_rate,
        ch_layout: ChannelLayout::default_for(channels as usize),
        block_align,
        bits_per_coded_sample,
        extradata: ed,
        ..CodecParameters::default()
    };
    let mut dec = crate::codec::audio::adpcm::AdpcmDecoder::new();
    if dec.init(&par).is_err() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(FfrsAdpcmDecoder {
        dec,
        channels: channels as usize,
    }))
}

/// Decode one ADPCM packet into interleaved `int16_t` PCM samples.
/// Returns total samples per channel written (`>= 0`), or negative on error.
///
/// # Safety
/// `ctx` must be valid; `data` readable for `data_len` bytes; `out_i16`
/// writable for `max_samples_per_ch * channels` `i16` elements when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_adpcm_decode(
    ctx: *mut FfrsAdpcmDecoder,
    data: *const u8,
    data_len: usize,
    out_i16: *mut i16,
    max_samples_per_ch: usize,
) -> c_int {
    use crate::codec::{Packet, traits::AudioDecoder};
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
    if h.dec.send_packet(Some(&pkt)).is_err() {
        return -1;
    }
    let ch = h.channels;
    let mut total_per_ch = 0usize;
    let dst = if !out_i16.is_null() {
        Some(unsafe { std::slice::from_raw_parts_mut(out_i16, max_samples_per_ch * ch) })
    } else {
        None
    };
    while let Ok(f) = h.dec.receive_frame() {
        if let Some(ref dst_buf) = dst {
            let cap = max_samples_per_ch.saturating_sub(total_per_ch);
            let n = f.nb_samples.min(cap);
            if f.format.is_planar() {
                for s in 0..n {
                    for c in 0..ch {
                        let p = f.plane(c);
                        let val = i16::from_le_bytes([p[s * 2], p[s * 2 + 1]]);
                        // SAFETY: dst_buf is unique for this call
                        let idx = (total_per_ch + s) * ch + c;
                        unsafe { *out_i16.add(idx) = val };
                    }
                }
            } else {
                let p = f.plane(0);
                for i in 0..(n * ch) {
                    let val = i16::from_le_bytes([p[i * 2], p[i * 2 + 1]]);
                    let idx = total_per_ch * ch + i;
                    unsafe { *out_i16.add(idx) = val };
                }
            }
            let _ = dst_buf;
            total_per_ch += n;
        } else {
            total_per_ch += f.nb_samples;
        }
    }
    total_per_ch as c_int
}

/// Free an ADPCM decoder allocated by [`ffrs_adpcm_decoder_alloc`].
///
/// # Safety
/// `ctx` must be null or a live pointer returned by [`ffrs_adpcm_decoder_alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_adpcm_decoder_free(ctx: *mut FfrsAdpcmDecoder) {
    if !ctx.is_null() {
        drop(unsafe { Box::from_raw(ctx) });
    }
}

/// Reset an ADPCM decoder's internal predictor/step state (`adpcm_flush`).
///
/// # Safety
/// `ctx` must be null or a valid pointer returned by [`ffrs_adpcm_decoder_alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_adpcm_flush(ctx: *mut FfrsAdpcmDecoder) {
    if !ctx.is_null() {
        unsafe { &mut *ctx }.dec.flush();
    }
}

/// Returns `1` if `codec_name` is one of the 59 supported ADPCM decoders, `0` otherwise.
///
/// # Safety
/// `codec_name` must be null or a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_adpcm_codec_supported(codec_name: *const c_char) -> c_int {
    if codec_name.is_null() {
        return 0;
    }
    let Ok(name) = unsafe { CStr::from_ptr(codec_name) }.to_str() else {
        return 0;
    };
    i32::from(crate::codec::CodecId::from_name(name).is_some_and(|c| c.is_adpcm()))
}

// ===========================================================================
// libavcodec: ITU-T G.728 LD-CELP decoder C-ABI (SIMD synthesis)
// ===========================================================================

/// Allocate and initialize a G.728 decoder handle (8 kHz mono float32 output).
#[unsafe(no_mangle)]
pub extern "C" fn ffrs_g728_decoder_alloc() -> *mut FfrsG728Decoder {
    use crate::codec::{CodecId, CodecParameters, MediaType, traits::AudioDecoder};
    let mut dec = crate::codec::audio::g728::G728Decoder::new();
    let par = CodecParameters {
        codec_type: MediaType::Audio,
        codec_id: CodecId::G728,
        sample_rate: 8000,
        ch_layout: ChannelLayout::MONO,
        ..CodecParameters::default()
    };
    if dec.init(&par).is_err() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(FfrsG728Decoder { dec }))
}

/// Decode `data_len / 5` G.728 frames (20 float32 samples each) into `out_f32`.
/// Returns total samples written (`>= 0`), or negative on error.
///
/// # Safety
/// `ctx` must be valid; `data` readable for `data_len` bytes; `out_f32`
/// writable for `max_samples` floats when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_g728_decode(
    ctx: *mut FfrsG728Decoder,
    data: *const u8,
    data_len: usize,
    out_f32: *mut f32,
    max_samples: usize,
) -> c_int {
    if ctx.is_null() || (data.is_null() && data_len > 0) {
        return -22;
    }
    let h = unsafe { &mut *ctx };
    let slice = if data_len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(data, data_len) }
    };
    let nb_frames = slice.len() / 5;
    if nb_frames == 0 {
        return -1;
    }
    let mut written = 0usize;
    for f in 0..nb_frames {
        let chunk: [u8; 5] = slice[f * 5..f * 5 + 5].try_into().unwrap();
        let mut out20 = [0.0f32; 20];
        h.dec.decode_5bytes(&chunk, &mut out20);
        if !out_f32.is_null() {
            let take = 20usize.min(max_samples.saturating_sub(written));
            for (i, &s) in out20[..take].iter().enumerate() {
                unsafe { *out_f32.add(written + i) = s };
            }
            written += take;
        } else {
            written += 20;
        }
    }
    written as c_int
}

/// Free a G.728 decoder allocated by [`ffrs_g728_decoder_alloc`].
///
/// # Safety
/// `ctx` must be null or a live pointer returned by [`ffrs_g728_decoder_alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_g728_decoder_free(ctx: *mut FfrsG728Decoder) {
    if !ctx.is_null() {
        drop(unsafe { Box::from_raw(ctx) });
    }
}

/// Reset a G.728 decoder's LPC, gain, and postfilter state.
///
/// # Safety
/// `ctx` must be null or a valid pointer returned by [`ffrs_g728_decoder_alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_g728_flush(ctx: *mut FfrsG728Decoder) {
    if !ctx.is_null() {
        unsafe { &mut *ctx }.dec.reset();
    }
}

/// Enable (`enable != 0`) or disable (`enable == 0`, FFmpeg 9.1 default) the
/// SIMD ITU-T G.728 §4.2 adaptive postfilter on `ctx`.
///
/// # Safety
/// `ctx` must be null or a valid pointer returned by [`ffrs_g728_decoder_alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_g728_set_postfilter(ctx: *mut FfrsG728Decoder, enable: c_int) {
    if !ctx.is_null() {
        unsafe { &mut *ctx }.dec.set_postfilter(enable != 0);
    }
}

// ===========================================================================
// libavcodec / libswresample: DSD (dsd2pcm SIMD + 9.1 dsd_msbf/planar pack)
// ===========================================================================

/// Allocate a single-channel SIMD `dsd2pcm` converter (96-tap symmetric FIR).
#[unsafe(no_mangle)]
pub extern "C" fn ffrs_dsd2pcm_alloc() -> *mut FfrsDsd2Pcm {
    Box::into_raw(Box::new(FfrsDsd2Pcm {
        ch: crate::codec::audio::dsd::Dsd2PcmChannel::new(),
    }))
}

/// Convert `samples` MSB-first DSD bytes (`src`, stride `src_stride` bytes) to
/// `f32` PCM (`dst`, stride `dst_stride` elements). Returns 0 on success.
///
/// # Safety
/// `ctx`, `src`, and `dst` must be valid for the strided ranges.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_dsd2pcm_translate(
    ctx: *mut FfrsDsd2Pcm,
    samples: usize,
    src: *const u8,
    src_stride: usize,
    dst: *mut f32,
    dst_stride: usize,
) -> c_int {
    if ctx.is_null() || src.is_null() || dst.is_null() || src_stride == 0 || dst_stride == 0 {
        return -22;
    }
    if samples == 0 {
        return 0;
    }
    let h = unsafe { &mut *ctx };
    let src_len = (samples - 1) * src_stride + 1;
    let dst_len = (samples - 1) * dst_stride + 1;
    let src_sl = unsafe { std::slice::from_raw_parts(src, src_len) };
    let dst_sl = unsafe { std::slice::from_raw_parts_mut(dst, dst_len) };
    h.ch.translate(samples, src_sl, src_stride, dst_sl, dst_stride);
    0
}

/// Free a converter allocated by [`ffrs_dsd2pcm_alloc`].
///
/// # Safety
/// `ctx` must be null or a live pointer returned by [`ffrs_dsd2pcm_alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_dsd2pcm_free(ctx: *mut FfrsDsd2Pcm) {
    if !ctx.is_null() {
        drop(unsafe { Box::from_raw(ctx) });
    }
}

/// Reset a `dsd2pcm` channel's FIR history back to `0x69` DSD silence.
///
/// # Safety
/// `ctx` must be null or a valid pointer returned by [`ffrs_dsd2pcm_alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_dsd2pcm_reset(ctx: *mut FfrsDsd2Pcm) {
    if !ctx.is_null() {
        unsafe { &mut *ctx }.ch.reset();
    }
}

/// SIMD bytewise bit-reversal (NEON `vrbitq_u8` / x86_64 SSSE3 `pshufb`).
///
/// # Safety
/// `src` and `dst` must be valid for `len` bytes and non-overlapping.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_dsd_reverse_bits(src: *const u8, dst: *mut u8, len: usize) -> c_int {
    if (src.is_null() || dst.is_null()) && len > 0 {
        return -22;
    }
    if len == 0 {
        return 0;
    }
    let s = unsafe { std::slice::from_raw_parts(src, len) };
    let d = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    crate::codec::audio::dsd::reverse_bits_slice(s, d);
    0
}

/// Allocate a DSD encoder (`mode`: 0=`dsd_msbf`, 1=`dsd_lsbf`,
/// 2=`dsd_msbf_planar`, 3=`dsd_lsbf_planar`).
#[unsafe(no_mangle)]
pub extern "C" fn ffrs_dsd_encoder_alloc(
    mode: c_int,
    channels: c_int,
    sample_rate: c_int,
) -> *mut FfrsDsdEncoder {
    use crate::codec::{CodecId, CodecParameters, MediaType, traits::AudioEncoder};
    if channels <= 0 || sample_rate <= 0 {
        return std::ptr::null_mut();
    }
    let cid = match mode {
        0 => CodecId::DsdMsbf,
        1 => CodecId::DsdLsbf,
        2 => CodecId::DsdMsbfPlanar,
        3 => CodecId::DsdLsbfPlanar,
        _ => return std::ptr::null_mut(),
    };
    let mut enc = crate::codec::audio::dsd::DsdEncoder::new();
    let par = CodecParameters {
        codec_type: MediaType::Audio,
        codec_id: cid,
        sample_rate,
        ch_layout: ChannelLayout::default_for(channels as usize),
        ..CodecParameters::default()
    };
    if enc.init(&par).is_err() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(FfrsDsdEncoder {
        enc,
        channels: channels as usize,
    }))
}

/// Encode `nb_samples` interleaved `float32` PCM samples per channel into DSD
/// bytes (or pass `pcm == NULL && nb_samples == 0` to flush trailing planar data).
/// Returns total DSD bytes written (`>= 0`), or negative on error.
///
/// # Safety
/// `ctx` must be valid; `pcm` readable for `nb_samples * channels` floats when
/// non-null; `out_buf` writable for `out_cap` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_dsd_encode_f32(
    ctx: *mut FfrsDsdEncoder,
    pcm: *const f32,
    nb_samples: usize,
    out_buf: *mut u8,
    out_cap: usize,
) -> c_int {
    use crate::codec::traits::AudioEncoder;
    use crate::util::audio_frame::AudioFrame;
    if ctx.is_null() || (pcm.is_null() && nb_samples > 0) {
        return -22;
    }
    let h = unsafe { &mut *ctx };
    if pcm.is_null() && nb_samples == 0 {
        if h.enc.send_frame(None).is_err() {
            return -1;
        }
    } else {
        let Ok(mut frame) = AudioFrame::alloc(
            SampleFormat::Flt,
            ChannelLayout::default_for(h.channels),
            nb_samples,
        ) else {
            return -12;
        };
        let src = unsafe { std::slice::from_raw_parts(pcm, nb_samples * h.channels) };
        let dst = frame.plane_mut(0);
        for (i, &v) in src.iter().enumerate() {
            dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
        if h.enc.send_frame(Some(&frame)).is_err() {
            return -1;
        }
    }
    let mut written = 0usize;
    while let Ok(pkt) = h.enc.receive_packet() {
        let sl = pkt.as_slice();
        if !out_buf.is_null() {
            if written + sl.len() > out_cap {
                return -34;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(sl.as_ptr(), out_buf.add(written), sl.len());
            }
        }
        written += sl.len();
    }
    written as c_int
}

/// Free a DSD encoder allocated by [`ffrs_dsd_encoder_alloc`].
///
/// # Safety
/// `ctx` must be null or a valid pointer returned by [`ffrs_dsd_encoder_alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_dsd_encoder_free(ctx: *mut FfrsDsdEncoder) {
    if !ctx.is_null() {
        drop(unsafe { Box::from_raw(ctx) });
    }
}

/// Pack interleaved MSB-first DSD bytes into `dsd_msbf` (0), `dsd_lsbf` (1),
/// `dsd_msbf_planar` (2), or `dsd_lsbf_planar` (3). Returns bytes written (`>= 0`).
///
/// # Safety
/// `src` and `dst` must be valid for `nb_samples * channels` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_dsd_encode_pack(
    mode: c_int,
    channels: usize,
    nb_samples: usize,
    src: *const u8,
    dst: *mut u8,
) -> c_int {
    use crate::codec::CodecId;
    if src.is_null() || dst.is_null() || channels == 0 {
        return -22;
    }
    let cid = match mode {
        0 => CodecId::DsdMsbf,
        1 => CodecId::DsdLsbf,
        2 => CodecId::DsdMsbfPlanar,
        3 => CodecId::DsdLsbfPlanar,
        _ => return -22,
    };
    let len = nb_samples * channels;
    let src_sl = unsafe { std::slice::from_raw_parts(src, len) };
    let dst_sl = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    crate::codec::audio::dsd::pack_from_msbf_interleaved(cid, channels, src_sl, dst_sl) as c_int
}

// ===========================================================================
// libavcodec: Bitstream Filter API (bsf.c + FFmpeg 9.1 bsfgraph.c)
// ===========================================================================

/// Return code matching FFmpeg's `AVERROR(EAGAIN)` (`-11`) and `AVERROR_EOF` (`-541478725`).
const FFRS_EAGAIN: c_int = -11;
const FFRS_EOF: c_int = -541_478_725;

fn ffrs_err_code(e: &crate::fferror::Error) -> c_int {
    match e {
        crate::fferror::Error::Again => FFRS_EAGAIN,
        crate::fferror::Error::Eof => FFRS_EOF,
        crate::fferror::Error::InvalidArgument(_) => -22,
        crate::fferror::Error::BufferTooSmall => -34,
        _ => -1,
    }
}

fn media_type_from_c(v: c_int) -> crate::codec::MediaType {
    match v {
        0 => crate::codec::MediaType::Video,
        1 => crate::codec::MediaType::Audio,
        2 => crate::codec::MediaType::Data,
        3 => crate::codec::MediaType::Subtitle,
        _ => crate::codec::MediaType::Unknown,
    }
}

/// Query whether a bitstream filter with `name` is registered (`av_bsf_get_by_name`).
/// Returns `1` if found, `0` otherwise.
///
/// # Safety
/// `name` must be null or a valid NUL-terminated UTF-8 C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_exists(name: *const c_char) -> c_int {
    if name.is_null() {
        return 0;
    }
    let Ok(s) = unsafe { CStr::from_ptr(name) }.to_str() else {
        return 0;
    };
    i32::from(crate::codec::bsf::bsf_get_by_name(s).is_some())
}

/// Parse a bitstream filter chain string (`bsf1=k=v:k2=v2,bsf2`) into a single
/// [`FfrsBsfContext`] (`av_bsf_list_parse_str`).
///
/// # Safety
/// `desc` must be null (creates a `null` pass-through filter) or a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_list_parse_str(desc: *const c_char) -> *mut FfrsBsfContext {
    let ctx = if desc.is_null() {
        crate::codec::bsf::bsf_get_null_filter()
    } else {
        let Ok(s) = unsafe { CStr::from_ptr(desc) }.to_str() else {
            return std::ptr::null_mut();
        };
        crate::codec::bsf::BsfList::parse_str(s)
    };
    match ctx {
        Ok(ctx) => Box::into_raw(Box::new(FfrsBsfContext { ctx })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Configure input stream parameters and timebase on an uninitialized BSF context.
/// `media_type`: `0 = video`, `1 = audio`, `2 = data`, `3 = subtitle`, `-1 = unknown`.
///
/// # Safety
/// `ctx` must be valid; `codec_name` may be null or a valid NUL-terminated UTF-8 codec name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_set_params(
    ctx: *mut FfrsBsfContext,
    codec_name: *const c_char,
    media_type: c_int,
    sample_rate: c_int,
    channels: c_int,
    tb_num: c_int,
    tb_den: c_int,
) -> c_int {
    if ctx.is_null() {
        return -22;
    }
    let h = unsafe { &mut *ctx };
    h.ctx.par_in.codec_type = media_type_from_c(media_type);
    if !codec_name.is_null() {
        let Ok(name) = unsafe { CStr::from_ptr(codec_name) }.to_str() else {
            return -22;
        };
        if let Some(id) = crate::codec::CodecId::from_name(name) {
            h.ctx.par_in.codec_id = id;
        }
    }
    if sample_rate > 0 {
        h.ctx.par_in.sample_rate = sample_rate;
    }
    if channels > 0 {
        h.ctx.par_in.ch_layout = ChannelLayout::default_for(channels as usize);
    }
    if tb_num > 0 && tb_den > 0 {
        h.ctx.time_base_in = Rational::new(tb_num, tb_den);
    }
    0
}

/// Initialize a bitstream filter context (`av_bsf_init`). Returns `0` on success.
///
/// # Safety
/// `ctx` must be a valid pointer returned by [`ffrs_bsf_list_parse_str`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_init(ctx: *mut FfrsBsfContext) -> c_int {
    if ctx.is_null() {
        return -22;
    }
    let h = unsafe { &mut *ctx };
    match h.ctx.init() {
        Ok(()) => 0,
        Err(ref e) => ffrs_err_code(e),
    }
}

/// Submit a packet to a bitstream filter (`av_bsf_send_packet`).
/// Pass `data == NULL && data_len == 0` to signal EOF.
///
/// # Safety
/// `ctx` must be valid; `data` must be readable for `data_len` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_send_packet(
    ctx: *mut FfrsBsfContext,
    data: *const u8,
    data_len: usize,
    pts: i64,
    dts: i64,
    duration: i64,
    flags: u32,
) -> c_int {
    if ctx.is_null() || (data.is_null() && data_len > 0) {
        return -22;
    }
    let h = unsafe { &mut *ctx };
    let pkt = if data.is_null() && data_len == 0 {
        None
    } else {
        let sl = unsafe { std::slice::from_raw_parts(data, data_len) };
        let mut p = crate::codec::Packet::from_vec(sl.to_vec());
        p.pts = pts;
        p.dts = dts;
        p.duration = duration;
        p.flags = crate::codec::PacketFlags(flags);
        Some(p)
    };
    match h.ctx.send_packet(pkt) {
        Ok(()) => 0,
        Err(ref e) => ffrs_err_code(e),
    }
}

/// Receive a filtered packet (`av_bsf_receive_packet`).
/// Returns `0` on success, `-11` (`EAGAIN`), `-541478725` (`AVERROR_EOF`), or negative on error.
///
/// # Safety
/// `ctx` must be valid; `out_buf` writable for `out_cap` bytes when non-null;
/// metadata pointers may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_receive_packet(
    ctx: *mut FfrsBsfContext,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
    out_pts: *mut i64,
    out_dts: *mut i64,
    out_duration: *mut i64,
    out_flags: *mut u32,
) -> c_int {
    if ctx.is_null() {
        return -22;
    }
    let h = unsafe { &mut *ctx };
    let pkt = match h.ctx.receive_packet() {
        Ok(p) => p,
        Err(ref e) => return ffrs_err_code(e),
    };
    write_packet_to_c(
        &pkt,
        out_buf,
        out_cap,
        out_len,
        out_pts,
        out_dts,
        out_duration,
        out_flags,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_packet_to_c(
    pkt: &crate::codec::Packet,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
    out_pts: *mut i64,
    out_dts: *mut i64,
    out_duration: *mut i64,
    out_flags: *mut u32,
) -> c_int {
    let sl = pkt.as_slice();
    if !out_len.is_null() {
        unsafe { *out_len = sl.len() };
    }
    if !out_pts.is_null() {
        unsafe { *out_pts = pkt.pts };
    }
    if !out_dts.is_null() {
        unsafe { *out_dts = pkt.dts };
    }
    if !out_duration.is_null() {
        unsafe { *out_duration = pkt.duration };
    }
    if !out_flags.is_null() {
        unsafe { *out_flags = pkt.flags.0 };
    }
    if !out_buf.is_null() {
        if sl.len() > out_cap {
            return -34;
        }
        unsafe { std::ptr::copy_nonoverlapping(sl.as_ptr(), out_buf, sl.len()) };
    }
    0
}

/// Reset bitstream filter internal state (`av_bsf_flush`).
///
/// # Safety
/// `ctx` must be null or valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_flush(ctx: *mut FfrsBsfContext) {
    if !ctx.is_null() {
        unsafe { &mut *ctx }.ctx.flush();
    }
}

/// Free a bitstream filter context (`av_bsf_free`).
///
/// # Safety
/// `ctx` must be null or returned by [`ffrs_bsf_list_parse_str`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_free(ctx: *mut FfrsBsfContext) {
    if !ctx.is_null() {
        drop(unsafe { Box::from_raw(ctx) });
    }
}

/// Allocate an FFmpeg 9.1 bitstream filter graph (`av_bsf_graph_alloc`).
#[unsafe(no_mangle)]
pub extern "C" fn ffrs_bsf_graph_alloc() -> *mut FfrsBsfGraph {
    Box::into_raw(Box::new(FfrsBsfGraph {
        graph: crate::codec::bsf::BsfGraph::new(),
    }))
}

/// Create a filter node (`"source"`, `"sink"`, `"null"`, `"trim"`, `"side_data"`,
/// `"jpegapp"`) in a BSF graph (`av_bsf_graph_create_filter`).
/// Returns node index `>= 0`, or negative on error.
///
/// # Safety
/// `graph` and `filter_name` must be valid; `instance_name` and `args` may be null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_graph_create_filter(
    graph: *mut FfrsBsfGraph,
    filter_name: *const c_char,
    instance_name: *const c_char,
    args: *const c_char,
) -> c_int {
    if graph.is_null() || filter_name.is_null() {
        return -22;
    }
    let g = unsafe { &mut *graph };
    let Ok(fname) = unsafe { CStr::from_ptr(filter_name) }.to_str() else {
        return -22;
    };
    let iname = if instance_name.is_null() {
        None
    } else {
        match unsafe { CStr::from_ptr(instance_name) }.to_str() {
            Ok(s) => Some(s),
            Err(_) => return -22,
        }
    };
    let args_opt = if args.is_null() {
        None
    } else {
        match unsafe { CStr::from_ptr(args) }.to_str() {
            Ok(s) => Some(s),
            Err(_) => return -22,
        }
    };
    match g.graph.create_filter(fname, iname, args_opt) {
        Ok(id) => id.0 as c_int,
        Err(ref e) => ffrs_err_code(e),
    }
}

/// Configure parameters and timebase on a graph `"source"` node (`av_bsf_source_parameters_set`).
///
/// # Safety
/// `graph` must be valid; `codec_name` may be null or a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_graph_source_set_params(
    graph: *mut FfrsBsfGraph,
    src_id: c_int,
    codec_name: *const c_char,
    media_type: c_int,
    sample_rate: c_int,
    channels: c_int,
    tb_num: c_int,
    tb_den: c_int,
) -> c_int {
    if graph.is_null() || src_id < 0 {
        return -22;
    }
    let g = unsafe { &mut *graph };
    let mut par = crate::codec::CodecParameters {
        codec_type: media_type_from_c(media_type),
        ..crate::codec::CodecParameters::default()
    };
    if !codec_name.is_null() {
        let Ok(name) = unsafe { CStr::from_ptr(codec_name) }.to_str() else {
            return -22;
        };
        if let Some(id) = crate::codec::CodecId::from_name(name) {
            par.codec_id = id;
        }
    }
    if sample_rate > 0 {
        par.sample_rate = sample_rate;
    }
    if channels > 0 {
        par.ch_layout = ChannelLayout::default_for(channels as usize);
    }
    let tb = if tb_num > 0 && tb_den > 0 {
        Some(Rational::new(tb_num, tb_den))
    } else {
        None
    };
    match g
        .graph
        .source_parameters_set(crate::codec::bsf::BsfNodeId(src_id as usize), par, tb)
    {
        Ok(()) => 0,
        Err(ref e) => ffrs_err_code(e),
    }
}

/// Link `src_id:src_pad -> dst_id:dst_pad` in a BSF graph (`av_bsf_link`).
///
/// # Safety
/// `graph` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_graph_link(
    graph: *mut FfrsBsfGraph,
    src_id: c_int,
    src_pad: c_int,
    dst_id: c_int,
    dst_pad: c_int,
) -> c_int {
    if graph.is_null() || src_id < 0 || dst_id < 0 || src_pad < 0 || dst_pad < 0 {
        return -22;
    }
    let g = unsafe { &mut *graph };
    match g.graph.link(
        crate::codec::bsf::BsfNodeId(src_id as usize),
        src_pad as usize,
        crate::codec::bsf::BsfNodeId(dst_id as usize),
        dst_pad as usize,
    ) {
        Ok(()) => 0,
        Err(ref e) => ffrs_err_code(e),
    }
}

/// Validate and configure all links and filters in a BSF graph (`av_bsf_graph_config`).
///
/// # Safety
/// `graph` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_graph_config(graph: *mut FfrsBsfGraph) -> c_int {
    if graph.is_null() {
        return -22;
    }
    let g = unsafe { &mut *graph };
    match g.graph.config() {
        Ok(()) => 0,
        Err(ref e) => ffrs_err_code(e),
    }
}

/// Push a packet (or NULL+0 for EOF) into a graph source (`av_bsf_source_add_packet`).
///
/// # Safety
/// `graph` must be valid; `data` readable for `data_len` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_graph_source_add_packet(
    graph: *mut FfrsBsfGraph,
    src_id: c_int,
    data: *const u8,
    data_len: usize,
    pts: i64,
    dts: i64,
    duration: i64,
    pkt_flags: u32,
    src_flags: u32,
) -> c_int {
    if graph.is_null() || src_id < 0 || (data.is_null() && data_len > 0) {
        return -22;
    }
    let g = unsafe { &mut *graph };
    let pkt = if data.is_null() && data_len == 0 {
        None
    } else {
        let sl = unsafe { std::slice::from_raw_parts(data, data_len) };
        let mut p = crate::codec::Packet::from_vec(sl.to_vec());
        p.pts = pts;
        p.dts = dts;
        p.duration = duration;
        p.flags = crate::codec::PacketFlags(pkt_flags);
        Some(p)
    };
    match g.graph.source_add_packet(
        crate::codec::bsf::BsfNodeId(src_id as usize),
        pkt,
        src_flags,
    ) {
        Ok(()) => 0,
        Err(ref e) => ffrs_err_code(e),
    }
}

/// Pull a filtered packet from a graph sink (`av_bsf_sink_get_packet`).
///
/// # Safety
/// `graph` must be valid; `out_buf` writable for `out_cap` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_graph_sink_get_packet(
    graph: *mut FfrsBsfGraph,
    sink_id: c_int,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
    out_pts: *mut i64,
    out_dts: *mut i64,
    out_duration: *mut i64,
    out_flags: *mut u32,
    sink_flags: u32,
) -> c_int {
    if graph.is_null() || sink_id < 0 {
        return -22;
    }
    let g = unsafe { &mut *graph };
    let pkt = match g
        .graph
        .sink_get_packet(crate::codec::bsf::BsfNodeId(sink_id as usize), sink_flags)
    {
        Ok(p) => p,
        Err(ref e) => return ffrs_err_code(e),
    };
    write_packet_to_c(
        &pkt,
        out_buf,
        out_cap,
        out_len,
        out_pts,
        out_dts,
        out_duration,
        out_flags,
    )
}

/// Free a bitstream filter graph (`av_bsf_graph_free`).
///
/// # Safety
/// `graph` must be null or returned by [`ffrs_bsf_graph_alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_graph_free(graph: *mut FfrsBsfGraph) {
    if !graph.is_null() {
        drop(unsafe { Box::from_raw(graph) });
    }
}

/// Set a raw binary option (`av_opt_set_bin`), e.g. `jpegapp`'s `"sidecar"`, on
/// an uninitialized BSF context.
///
/// # Safety
/// `ctx` and `key` must be valid; `data` readable for `data_len` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_set_option_bin(
    ctx: *mut FfrsBsfContext,
    key: *const c_char,
    data: *const u8,
    data_len: usize,
) -> c_int {
    if ctx.is_null() || key.is_null() || (data.is_null() && data_len > 0) {
        return -22;
    }
    let h = unsafe { &mut *ctx };
    let Ok(k) = unsafe { CStr::from_ptr(key) }.to_str() else {
        return -22;
    };
    let sl = if data_len == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(data, data_len) }
    };
    match h.ctx.set_option_bin(k, sl) {
        Ok(()) => 0,
        Err(ref e) => ffrs_err_code(e),
    }
}

/// Attach a `coded_side_data` entry on `ctx->par_in` before [`ffrs_bsf_init`].
///
/// # Safety
/// `ctx` must be valid; `data` readable for `size` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_set_coded_side_data(
    ctx: *mut FfrsBsfContext,
    kind: c_int,
    data: *const u8,
    size: usize,
) -> c_int {
    if ctx.is_null() || (data.is_null() && size > 0) {
        return -22;
    }
    let Some(sd_type) = crate::codec::PacketSideDataType::from_c_int(kind) else {
        return -22;
    };
    let sl = if size == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(data, size) }.to_vec()
    };
    unsafe { &mut *ctx }
        .ctx
        .par_in
        .set_coded_side_data(sd_type, sl);
    0
}

/// Query a `coded_side_data` entry on `ctx->par_out` after [`ffrs_bsf_init`].
/// Returns `1` if present (copying into `out_buf` if non-null), `0` if absent,
/// or negative on error.
///
/// # Safety
/// `ctx` must be valid; `out_buf` writable for `out_cap` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_get_out_coded_side_data(
    ctx: *const FfrsBsfContext,
    kind: c_int,
    out_buf: *mut u8,
    out_cap: usize,
    out_size: *mut usize,
) -> c_int {
    if ctx.is_null() {
        return -22;
    }
    let Some(sd_type) = crate::codec::PacketSideDataType::from_c_int(kind) else {
        return -22;
    };
    let h = unsafe { &*ctx };
    let Some(sl) = h.ctx.par_out.get_coded_side_data(sd_type) else {
        if !out_size.is_null() {
            unsafe { *out_size = 0 };
        }
        return 0;
    };
    if !out_size.is_null() {
        unsafe { *out_size = sl.len() };
    }
    if !out_buf.is_null() {
        if sl.len() > out_cap {
            return -34;
        }
        unsafe { std::ptr::copy_nonoverlapping(sl.as_ptr(), out_buf, sl.len()) };
    }
    1
}

/// Submit a packet with `nb_side_data` [`FfrsPacketSideData`] entries to a BSF.
///
/// # Safety
/// `ctx` must be valid; `data` readable for `data_len` bytes when non-null;
/// `side_data` readable for `nb_side_data` elements when non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ffrs_bsf_send_packet_ex(
    ctx: *mut FfrsBsfContext,
    data: *const u8,
    data_len: usize,
    pts: i64,
    dts: i64,
    duration: i64,
    flags: u32,
    side_data: *const FfrsPacketSideData,
    nb_side_data: usize,
) -> c_int {
    if ctx.is_null()
        || (data.is_null() && data_len > 0)
        || (side_data.is_null() && nb_side_data > 0)
    {
        return -22;
    }
    let h = unsafe { &mut *ctx };
    if data.is_null() && data_len == 0 && nb_side_data == 0 {
        return match h.ctx.send_packet(None) {
            Ok(()) => 0,
            Err(ref e) => ffrs_err_code(e),
        };
    }
    let sl = if data_len == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(data, data_len) }.to_vec()
    };
    let mut pkt = crate::codec::Packet::from_vec(sl);
    pkt.pts = pts;
    pkt.dts = dts;
    pkt.duration = duration;
    pkt.flags = crate::codec::PacketFlags(flags);
    if nb_side_data > 0 {
        let entries = unsafe { std::slice::from_raw_parts(side_data, nb_side_data) };
        for e in entries {
            let Some(sd_type) = crate::codec::PacketSideDataType::from_c_int(e.kind) else {
                return -22;
            };
            if e.data.is_null() && e.size > 0 {
                return -22;
            }
            let bytes = if e.size == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(e.data, e.size) }.to_vec()
            };
            pkt.set_side_data(sd_type, bytes);
        }
    }
    match h.ctx.send_packet(Some(pkt)) {
        Ok(()) => 0,
        Err(ref e) => ffrs_err_code(e),
    }
}

/// Receive a filtered packet and optionally inspect whether a specific
/// `AVPacketSideDataType` (`query_sd_kind >= 0`) is present on the returned packet.
///
/// # Safety
/// `ctx` must be valid; output pointers writable when non-null.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ffrs_bsf_receive_packet_ex(
    ctx: *mut FfrsBsfContext,
    out_buf: *mut u8,
    out_cap: usize,
    out_len: *mut usize,
    out_pts: *mut i64,
    out_dts: *mut i64,
    out_duration: *mut i64,
    out_flags: *mut u32,
    query_sd_kind: c_int,
    out_sd_present: *mut c_int,
    out_sd_count: *mut usize,
) -> c_int {
    if ctx.is_null() {
        return -22;
    }
    let h = unsafe { &mut *ctx };
    let pkt = match h.ctx.receive_packet() {
        Ok(p) => p,
        Err(ref e) => return ffrs_err_code(e),
    };
    if !out_sd_count.is_null() {
        unsafe { *out_sd_count = pkt.side_data.len() };
    }
    if !out_sd_present.is_null() {
        let present = crate::codec::PacketSideDataType::from_c_int(query_sd_kind)
            .is_some_and(|t| pkt.get_side_data(t).is_some());
        unsafe { *out_sd_present = i32::from(present) };
    }
    write_packet_to_c(
        &pkt,
        out_buf,
        out_cap,
        out_len,
        out_pts,
        out_dts,
        out_duration,
        out_flags,
    )
}

/// Attach `coded_side_data` on a BSF graph source node before `config()`.
///
/// # Safety
/// `graph` must be valid; `data` readable for `size` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_graph_source_set_coded_side_data(
    graph: *mut FfrsBsfGraph,
    src_id: c_int,
    kind: c_int,
    data: *const u8,
    size: usize,
) -> c_int {
    if graph.is_null() || src_id < 0 || (data.is_null() && size > 0) {
        return -22;
    }
    let Some(sd_type) = crate::codec::PacketSideDataType::from_c_int(kind) else {
        return -22;
    };
    let bytes = if size == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(data, size) }.to_vec()
    };
    match unsafe { &mut *graph }.graph.source_set_coded_side_data(
        crate::codec::bsf::BsfNodeId(src_id as usize),
        sd_type,
        bytes,
    ) {
        Ok(()) => 0,
        Err(ref e) => ffrs_err_code(e),
    }
}

/// Returns `1` if `sink_id`'s configured parameters carry `coded_side_data` of `kind`,
/// `0` if absent, or negative on error.
///
/// # Safety
/// `graph` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_graph_sink_has_coded_side_data(
    graph: *const FfrsBsfGraph,
    sink_id: c_int,
    kind: c_int,
) -> c_int {
    if graph.is_null() || sink_id < 0 {
        return -22;
    }
    let Some(sd_type) = crate::codec::PacketSideDataType::from_c_int(kind) else {
        return -22;
    };
    match unsafe { &*graph }
        .graph
        .sink_get_parameters(crate::codec::bsf::BsfNodeId(sink_id as usize))
    {
        Ok(par) => i32::from(par.get_coded_side_data(sd_type).is_some()),
        Err(ref e) => ffrs_err_code(e),
    }
}

/// Close a graph source at `pts` (`av_bsf_source_close`).
///
/// # Safety
/// `graph` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_graph_source_close(
    graph: *mut FfrsBsfGraph,
    src_id: c_int,
    pts: i64,
    flags: u32,
) -> c_int {
    if graph.is_null() || src_id < 0 {
        return -22;
    }
    match unsafe { &mut *graph }.graph.source_close(
        crate::codec::bsf::BsfNodeId(src_id as usize),
        pts,
        flags,
    ) {
        Ok(()) => 0,
        Err(ref e) => ffrs_err_code(e),
    }
}

/// Query which source needs input most urgently (`av_bsf_graph_source_needs_input`).
/// Returns source index `>= 0`, or `FFRS_EOF` if all sources are closed.
///
/// # Safety
/// `graph` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_graph_source_needs_input(graph: *const FfrsBsfGraph) -> c_int {
    if graph.is_null() {
        return -22;
    }
    match unsafe { &*graph }.graph.source_needs_input() {
        Ok(idx) => idx as c_int,
        Err(ref e) => ffrs_err_code(e),
    }
}

/// Query the configured output timebase of a graph sink (`av_bsf_sink_get_time_base`).
///
/// # Safety
/// `graph` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_graph_sink_get_time_base(
    graph: *const FfrsBsfGraph,
    sink_id: c_int,
) -> AVRational {
    if graph.is_null() || sink_id < 0 {
        return AVRational { num: 0, den: 1 };
    }
    match unsafe { &*graph }
        .graph
        .sink_get_time_base(crate::codec::bsf::BsfNodeId(sink_id as usize))
    {
        Ok(tb) => tb.into(),
        Err(_) => AVRational { num: 0, den: 1 },
    }
}

/// Activate the highest-priority ready filter in the graph once (`ff_bsf_graph_run_once`).
///
/// # Safety
/// `graph` must be valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_bsf_graph_run_once(graph: *mut FfrsBsfGraph) -> c_int {
    if graph.is_null() {
        return -22;
    }
    match unsafe { &mut *graph }.graph.run_once() {
        Ok(()) => 0,
        Err(ref e) => ffrs_err_code(e),
    }
}

// ===========================================================================
// libavformat/image2 + libavcodec image codecs, PNG SIMD DSP, & zlib FFI
// ===========================================================================

/// `av_get_frame_filename2` (`libavformat/utils.c`) — expand `%03d`-style
/// `image2` sequence patterns into a caller-supplied C buffer.
///
/// # Safety
/// `buf` must be writable for `buf_size` bytes; `path` must be NUL-terminated.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_av_get_frame_filename2(
    buf: *mut c_char,
    buf_size: c_int,
    path: *const c_char,
    number: c_int,
    flags: c_int,
) -> c_int {
    if buf.is_null() || path.is_null() || buf_size <= 0 {
        return -22;
    }
    let Ok(pat) = (unsafe { CStr::from_ptr(path) }).to_str() else {
        return -22;
    };
    match crate::format::image2::get_frame_filename2(pat, number as i64, flags as u32) {
        Ok(expanded) => {
            let bytes = expanded.as_bytes();
            if bytes.len() + 1 > buf_size as usize {
                return -12; // ENOMEM / buffer too small
            }
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), bytes.len());
                *buf.add(bytes.len()) = 0;
            }
            0
        }
        Err(_) => -1,
    }
}

/// `av_filename_number_test` — returns `1` if `filename` contains a valid
/// `image2` numeric placeholder, else `0`.
///
/// # Safety
/// `filename` must be a valid NUL-terminated C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_av_filename_number_test(filename: *const c_char) -> c_int {
    if filename.is_null() {
        return 0;
    }
    let Ok(s) = (unsafe { CStr::from_ptr(filename) }).to_str() else {
        return 0;
    };
    c_int::from(crate::format::image2::filename_number_test(s))
}

/// Query runtime `dlopen`'d system `zlib` version string into `out_buf`.
/// Returns string length (`>= 0`) or negative error if `libz` could not load.
///
/// # Safety
/// `out_buf` must be writable for `out_cap` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_zlib_version(out_buf: *mut c_char, out_cap: usize) -> c_int {
    if out_buf.is_null() || out_cap == 0 {
        return -22;
    }
    match crate::codec::video::image::zlib_ffi::zlib_version() {
        Ok(ver) => {
            let bytes = ver.as_bytes();
            let n = bytes.len().min(out_cap - 1);
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf.cast::<u8>(), n);
                *out_buf.add(n) = 0;
            }
            n as c_int
        }
        Err(ref e) => ffrs_err_code(e),
    }
}

/// NEON/SSE2 PNG `add_bytes_l2` DSP (`dst[i] = src1[i].wrapping_add(src2[i])`).
///
/// # Safety
/// `dst`, `src1`, `src2` must be valid for `len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_png_add_bytes_l2(
    dst: *mut u8,
    src1: *const u8,
    src2: *const u8,
    len: usize,
) {
    if dst.is_null() || src1.is_null() || src2.is_null() || len == 0 {
        return;
    }
    let d = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    let s1 = unsafe { std::slice::from_raw_parts(src1, len) };
    let s2 = unsafe { std::slice::from_raw_parts(src2, len) };
    crate::codec::video::image::png::PngDsp::new().add_bytes_l2(d, s1, s2);
}

/// NEON/SSE2 PNG `add_paeth_prediction` DSP.
///
/// # Safety
/// `dst`, `src`, `top` must be valid for `len` bytes (`len >= bpp`, `bpp >= 1`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_png_add_paeth_prediction(
    dst: *mut u8,
    src: *const u8,
    top: *const u8,
    len: usize,
    bpp: usize,
) {
    if dst.is_null() || src.is_null() || top.is_null() || bpp == 0 || len < bpp {
        return;
    }
    let d = unsafe { std::slice::from_raw_parts_mut(dst, len) };
    let s = unsafe { std::slice::from_raw_parts(src, len) };
    let t = unsafe { std::slice::from_raw_parts(top, len) };
    crate::codec::video::image::png::PngDsp::new().add_paeth_prediction(d, s, t, bpp);
}

/// One-shot decode of an encoded image buffer (`png`, `mjpeg`, `gif`, `bmp`,
/// `targa`, `qoi`, `sgi`, `pcx`, `sunrast`, `ppm`, `pgm`, `pbm`, `pam`, `pfm`,
/// `xwd`, `xpm`) into packed raw pixel bytes (`align=1`).
///
/// # Safety
/// Pointers must be valid for their declared lengths; nullable output pointers
/// are ignored.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_image_decode(
    codec_name: *const c_char,
    data: *const u8,
    data_len: usize,
    out_buf: *mut u8,
    out_cap: usize,
    out_bytes: *mut usize,
    out_w: *mut c_int,
    out_h: *mut c_int,
    out_pix_fmt: *mut c_int,
) -> c_int {
    if codec_name.is_null() || data.is_null() || data_len == 0 {
        return -22;
    }
    let Ok(name) = (unsafe { CStr::from_ptr(codec_name) }).to_str() else {
        return -22;
    };
    let Some(codec_id) = crate::codec::params::CodecId::from_name(name) else {
        return -2;
    };
    let Some(mut dec) = crate::codec::video::image::create_image_decoder(codec_id) else {
        return -38;
    };
    let par = crate::codec::params::CodecParameters {
        codec_id,
        ..Default::default()
    };
    if let Err(ref e) = dec.init(&par) {
        return ffrs_err_code(e);
    }
    let slice = unsafe { std::slice::from_raw_parts(data, data_len) };
    let pkt = crate::codec::packet::Packet::from_vec(slice.to_vec());
    if let Err(ref e) = dec.send_packet(Some(&pkt)) {
        return ffrs_err_code(e);
    }
    let frame = match dec.receive_frame() {
        Ok(f) => f,
        Err(ref e) => return ffrs_err_code(e),
    };
    let planes: Vec<&[u8]> = frame.planes.iter().map(|p| p.data()).collect();
    let mut ls = [0usize; 4];
    for (i, p) in frame.planes.iter().enumerate().take(4) {
        ls[i] = p.linesize;
    }
    let raw = match crate::util::imgutils::copy_to_buffer(
        frame.format,
        frame.width,
        frame.height,
        1,
        &planes,
        &ls,
    ) {
        Ok(b) => b,
        Err(ref e) => return ffrs_err_code(e),
    };
    if !out_w.is_null() {
        unsafe { *out_w = frame.width as c_int };
    }
    if !out_h.is_null() {
        unsafe { *out_h = frame.height as c_int };
    }
    if !out_pix_fmt.is_null() {
        unsafe { *out_pix_fmt = pix_fmt_to_c(frame.format) };
    }
    if !out_bytes.is_null() {
        unsafe { *out_bytes = raw.len() };
    }
    if out_buf.is_null() || out_cap < raw.len() {
        return -12;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(raw.as_ptr(), out_buf, raw.len());
    }
    0
}

/// One-shot encode of packed raw pixels (`align=1`) with an image encoder
/// (`png`, `gif`, `bmp`, `targa`, `qoi`, `sgi`, `pcx`, `sunrast`, `ppm`,
/// `pgm`, `pgmyuv`, `pbm`, `pam`, `pfm`).
///
/// # Safety
/// `codec_name`, `src_buf`, `out_buf` must be valid for their declared lengths.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_image_encode(
    codec_name: *const c_char,
    pix_fmt: c_int,
    width: c_int,
    height: c_int,
    src_buf: *const u8,
    src_len: usize,
    out_buf: *mut u8,
    out_cap: usize,
    out_bytes: *mut usize,
) -> c_int {
    if codec_name.is_null() || src_buf.is_null() || width <= 0 || height <= 0 {
        return -22;
    }
    let Ok(name) = (unsafe { CStr::from_ptr(codec_name) }).to_str() else {
        return -22;
    };
    let Some(codec_id) = crate::codec::params::CodecId::from_name(name) else {
        return -2;
    };
    let Some(fmt) = pix_fmt_from_c(pix_fmt) else {
        return -22;
    };
    let Some(mut enc) = crate::codec::video::image::create_image_encoder(codec_id) else {
        return -38;
    };
    let (w, h) = (width as u32, height as u32);
    let expected = match crate::util::imgutils::get_buffer_size(fmt, w, h, 1) {
        Ok(n) => n,
        Err(ref e) => return ffrs_err_code(e),
    };
    if src_len < expected {
        return -22;
    }
    let src = unsafe { std::slice::from_raw_parts(src_buf, expected) };
    let frame = match Frame::wrap_buffer(src.to_vec().into(), fmt, w, h) {
        Ok(f) => f,
        Err(ref e) => return ffrs_err_code(e),
    };
    let par = crate::codec::params::CodecParameters {
        codec_id,
        format: fmt,
        width: w,
        height: h,
        ..Default::default()
    };
    if let Err(ref e) = enc.init(&par) {
        return ffrs_err_code(e);
    }
    if let Err(ref e) = enc.send_frame(Some(&frame)) {
        return ffrs_err_code(e);
    }
    let pkt = match enc.receive_packet() {
        Ok(p) => p,
        Err(ref e) => return ffrs_err_code(e),
    };
    if !out_bytes.is_null() {
        unsafe { *out_bytes = pkt.data.len() };
    }
    if out_buf.is_null() || out_cap < pkt.data.len() {
        return -12;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(pkt.data.as_ptr(), out_buf, pkt.data.len());
    }
    0
}

// ===========================================================================
// libavcodec / libavformat: VP8, VP9, AV1 (`libdav1d`), parsers, IVF & MKV
// ===========================================================================

/// Allocate and initialize a streaming video decoder by FFmpeg codec name
/// (`"vp8"`, `"vp9"`, `"av1"`, `"h264"`, `"mpeg1video"`, `"mpeg2video"`).
///
/// # Safety
/// `codec_name` must be a valid NUL-terminated UTF-8 string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_video_decoder_alloc(
    codec_name: *const c_char,
) -> *mut FfrsVideoDecoder {
    use crate::codec::{CodecId, CodecParameters, traits::Decoder};
    if codec_name.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(name) = (unsafe { CStr::from_ptr(codec_name) }).to_str() else {
        return std::ptr::null_mut();
    };
    let Some(codec_id) = CodecId::from_name(name) else {
        return std::ptr::null_mut();
    };
    let mut dec: Box<dyn Decoder> = match codec_id {
        CodecId::Vp8 => Box::new(crate::codec::video::vp8::Vp8Decoder::new()),
        CodecId::Vp9 => Box::new(crate::codec::video::vp9::Vp9Decoder::new()),
        CodecId::Av1 => Box::new(crate::codec::video::av1::Av1Decoder::new()),
        CodecId::H264 => Box::new(crate::codec::video::h264::H264Decoder::new()),
        CodecId::Mpeg1video | CodecId::Mpeg2video => {
            Box::new(crate::codec::video::mpeg2::Mpeg2Decoder::new())
        }
        _ => return std::ptr::null_mut(),
    };
    let par = CodecParameters {
        codec_id,
        ..CodecParameters::default()
    };
    if dec.init(&par).is_err() {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(FfrsVideoDecoder { dec }))
}

/// Submit one compressed video packet (`data == NULL && data_len == 0` enters
/// drain/EOF mode). Returns `0` on success or negative on error.
///
/// # Safety
/// `ctx` must be a live handle from [`ffrs_video_decoder_alloc`]; `data` must
/// be readable for `data_len` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_video_decoder_send_packet(
    ctx: *mut FfrsVideoDecoder,
    data: *const u8,
    data_len: usize,
    pts: i64,
) -> c_int {
    if ctx.is_null() || (data.is_null() && data_len > 0) {
        return -22;
    }
    let h = unsafe { &mut *ctx };
    let res = if data.is_null() && data_len == 0 {
        h.dec.send_packet(None)
    } else {
        let slice = unsafe { std::slice::from_raw_parts(data, data_len) };
        let mut pkt = crate::codec::packet::Packet::from_vec(slice.to_vec());
        pkt.pts = pts;
        pkt.dts = pts;
        h.dec.send_packet(Some(&pkt))
    };
    match res {
        Ok(()) => 0,
        Err(ref e) => ffrs_err_code(e),
    }
}

/// Receive one decoded frame packed at `align=1`.
/// Returns `0` on frame, `-11` (`EAGAIN`) when more input is needed, `1` on
/// `EOF`, `-12` (`ENOMEM`) if `out_cap` is too small (with required size in
/// `*out_bytes`), or negative on error.
///
/// # Safety
/// `ctx` must be live; non-null output pointers must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_video_decoder_receive_frame(
    ctx: *mut FfrsVideoDecoder,
    out_buf: *mut u8,
    out_cap: usize,
    out_bytes: *mut usize,
    out_w: *mut c_int,
    out_h: *mut c_int,
    out_pix_fmt: *mut c_int,
    out_pts: *mut i64,
) -> c_int {
    if ctx.is_null() {
        return -22;
    }
    let h = unsafe { &mut *ctx };
    let frame = match h.dec.receive_frame() {
        Ok(f) => f,
        Err(crate::fferror::Error::Again) => return -11,
        Err(crate::fferror::Error::Eof) => return 1,
        Err(ref e) => return ffrs_err_code(e),
    };
    let planes: Vec<&[u8]> = frame.planes.iter().map(|p| p.data()).collect();
    let mut ls = [0usize; 4];
    for (i, p) in frame.planes.iter().enumerate().take(4) {
        ls[i] = p.linesize;
    }
    let raw = match crate::util::imgutils::copy_to_buffer(
        frame.format,
        frame.width,
        frame.height,
        1,
        &planes,
        &ls,
    ) {
        Ok(b) => b,
        Err(ref e) => return ffrs_err_code(e),
    };
    if !out_w.is_null() {
        unsafe { *out_w = frame.width as c_int };
    }
    if !out_h.is_null() {
        unsafe { *out_h = frame.height as c_int };
    }
    if !out_pix_fmt.is_null() {
        unsafe { *out_pix_fmt = pix_fmt_to_c(frame.format) };
    }
    if !out_pts.is_null() {
        unsafe { *out_pts = frame.pts };
    }
    if !out_bytes.is_null() {
        unsafe { *out_bytes = raw.len() };
    }
    if out_buf.is_null() || out_cap < raw.len() {
        return -12;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(raw.as_ptr(), out_buf, raw.len());
    }
    0
}

/// Free a decoder allocated by [`ffrs_video_decoder_alloc`].
///
/// # Safety
/// `ctx` must be null or a live handle from [`ffrs_video_decoder_alloc`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_video_decoder_free(ctx: *mut FfrsVideoDecoder) {
    if !ctx.is_null() {
        drop(unsafe { Box::from_raw(ctx) });
    }
}

/// Copy the dynamically loaded `libdav1d` version string into `out_buf`.
/// Returns string length (`>= 0`), or negative if `libdav1d` is unavailable.
///
/// # Safety
/// `out_buf` must be writable for `out_cap` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_dav1d_version(out_buf: *mut c_char, out_cap: usize) -> c_int {
    let Ok(ver) = crate::codec::video::av1::dav1d_ffi::dav1d_version() else {
        return -38;
    };
    let bytes = ver.as_bytes();
    if !out_buf.is_null() && out_cap > 0 {
        let copy = bytes.len().min(out_cap - 1);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), out_buf.cast::<u8>(), copy);
            *out_buf.add(copy) = 0;
        }
    }
    bytes.len() as c_int
}

/// Split a VP9 superframe (or single VP9 frame) into sub-frame `(offset, size)`
/// spans. Returns number of frames (`1..=8`), or negative on error.
///
/// # Safety
/// `data` must be readable for `data_len` bytes; `out_offsets`/`out_sizes`
/// writable for `max_frames` entries when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_vp9_split_superframe(
    data: *const u8,
    data_len: usize,
    out_offsets: *mut usize,
    out_sizes: *mut usize,
    max_frames: usize,
) -> c_int {
    if data.is_null() || data_len == 0 {
        return -22;
    }
    let slice = unsafe { std::slice::from_raw_parts(data, data_len) };
    let spans = match crate::codec::bsf::vp9_superframe_split::split_vp9_superframe(slice) {
        Ok(s) => s,
        Err(ref e) => return ffrs_err_code(e),
    };
    let copy_n = spans.len().min(max_frames);
    for (i, &(start, end)) in spans.iter().take(copy_n).enumerate() {
        if !out_offsets.is_null() {
            unsafe { *out_offsets.add(i) = start };
        }
        if !out_sizes.is_null() {
            unsafe { *out_sizes.add(i) = end - start };
        }
    }
    spans.len() as c_int
}

/// Parse one elementary-stream packet using the built-in codec parser
/// (`"vp8"`, `"vp9"`, `"av1"`, `"h264"`, `"aac"`, `"ac3"`, `"mp1"`, `"mp2"`, `"mp3"`).
/// Returns `0` on success, negative if codec has no parser or invalid args.
///
/// # Safety
/// `codec_name` and `data` must be valid; nullable output pointers are ignored.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_parser_probe_packet(
    codec_name: *const c_char,
    data: *const u8,
    data_len: usize,
    out_keyframe: *mut c_int,
    out_w: *mut c_int,
    out_h: *mut c_int,
    out_sample_rate: *mut c_int,
    out_channels: *mut c_int,
) -> c_int {
    if codec_name.is_null() || data.is_null() || data_len == 0 {
        return -22;
    }
    let Ok(name) = (unsafe { CStr::from_ptr(codec_name) }).to_str() else {
        return -22;
    };
    let Some(codec_id) = crate::codec::params::CodecId::from_name(name) else {
        return -2;
    };
    let Some(mut parser) = crate::codec::parser::create_parser(codec_id) else {
        return -38;
    };
    let slice = unsafe { std::slice::from_raw_parts(data, data_len) };
    let info = parser.parse(slice);
    if !out_keyframe.is_null() {
        unsafe {
            *out_keyframe = match info.key_frame {
                Some(true) => 1,
                Some(false) => 0,
                None => -1,
            };
        }
    }
    if !out_w.is_null() {
        unsafe { *out_w = info.width as c_int };
    }
    if !out_h.is_null() {
        unsafe { *out_h = info.height as c_int };
    }
    if !out_sample_rate.is_null() {
        unsafe { *out_sample_rate = info.sample_rate as c_int };
    }
    if !out_channels.is_null() {
        unsafe { *out_channels = info.channels as c_int };
    }
    0
}

/// Probe buffer for On2 IVF container magic (`0..=100`).
///
/// # Safety
/// `data` must be readable for `data_len` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_ivf_probe(data: *const u8, data_len: usize) -> c_int {
    if data.is_null() || data_len == 0 {
        return 0;
    }
    let slice = unsafe { std::slice::from_raw_parts(data, data_len) };
    crate::format::ivf::probe(slice) as c_int
}

/// Probe buffer for Matroska / WebM EBML container magic (`0..=100`).
///
/// # Safety
/// `data` must be readable for `data_len` bytes when non-null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ffrs_matroska_probe(data: *const u8, data_len: usize) -> c_int {
    if data.is_null() || data_len == 0 {
        return 0;
    }
    let slice = unsafe { std::slice::from_raw_parts(data, data_len) };
    crate::format::matroska::probe(slice) as c_int
}
