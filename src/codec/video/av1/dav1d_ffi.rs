//! Runtime `dlopen`/`dlsym` FFI bindings to `libdav1d` (API v7, VideoLAN
//! dav1d 1.x) — port of `FFmpeg/libavcodec/libdav1d.c`.
//!
//! Dynamically loads `libdav1d` at runtime with zero Cargo/build-time link
//! dependencies, verifies the exact ABI v7 struct layouts at compile time and
//! `dav1d_version_api()` at runtime, and provides a safe RAII decoder wrapper.

use std::{
    ffi::{CStr, c_char, c_int, c_uint, c_void},
    mem::{MaybeUninit, offset_of, size_of},
    ptr,
    sync::OnceLock,
};

use crate::{
    fferror::{Error, Result},
    util::{
        color::{ChromaLocation, ColorPrimaries, ColorRange, ColorSpace, ColorTrc},
        frame::{Frame, FrameFlags, NOPTS, PictureType},
        pixfmt::PixelFormat,
    },
};

#[cfg(target_os = "macos")]
const ERR_EAGAIN: c_int = -35;
#[cfg(not(target_os = "macos"))]
const ERR_EAGAIN: c_int = -11;

const DAV1D_PIXEL_LAYOUT_I400: c_int = 0;
const DAV1D_PIXEL_LAYOUT_I420: c_int = 1;
const DAV1D_PIXEL_LAYOUT_I422: c_int = 2;
const DAV1D_PIXEL_LAYOUT_I444: c_int = 3;

const DAV1D_FRAME_TYPE_KEY: c_int = 0;
const DAV1D_FRAME_TYPE_INTER: c_int = 1;
const DAV1D_FRAME_TYPE_INTRA: c_int = 2;
const DAV1D_FRAME_TYPE_SWITCH: c_int = 3;

const DAV1D_MC_IDENTITY: c_int = 0;
const DAV1D_CHR_VERTICAL: c_int = 1;
const DAV1D_CHR_COLOCATED: c_int = 2;

/// Opaque `Dav1dContext`.
#[repr(C)]
pub struct Dav1dContext {
    _private: [u8; 0],
}

/// Opaque `Dav1dRef`.
#[repr(C)]
pub struct Dav1dRef {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Dav1dUserData {
    pub data: *const u8,
    pub ref_ptr: *mut Dav1dRef,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Dav1dDataProps {
    pub timestamp: i64,
    pub duration: i64,
    pub offset: i64,
    pub size: usize,
    pub user_data: Dav1dUserData,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Dav1dData {
    pub data: *const u8,
    pub sz: usize,
    pub ref_ptr: *mut Dav1dRef,
    pub m: Dav1dDataProps,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Dav1dPicAllocator {
    pub cookie: *mut c_void,
    pub alloc_picture_callback:
        Option<unsafe extern "C" fn(*mut Dav1dPicture, *mut c_void) -> c_int>,
    pub release_picture_callback: Option<unsafe extern "C" fn(*mut Dav1dPicture, *mut c_void)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Dav1dLogger {
    pub cookie: *mut c_void,
    pub callback: Option<unsafe extern "C" fn(*mut c_void, *const c_char, *mut c_void)>,
}

/// ABI-exact mirror of `Dav1dSettings` (dav1d API v7).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Dav1dSettings {
    pub n_threads: c_int,
    pub max_frame_delay: c_int,
    pub apply_grain: c_int,
    pub operating_point: c_int,
    pub all_layers: c_int,
    pub frame_size_limit: c_uint,
    pub allocator: Dav1dPicAllocator,
    pub logger: Dav1dLogger,
    pub strict_std_compliance: c_int,
    pub output_invisible_frames: c_int,
    pub inloop_filters: c_int,
    pub decode_frame_type: c_int,
    pub reserved: [u8; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Dav1dPictureParameters {
    pub w: c_int,
    pub h: c_int,
    pub layout: c_int,
    pub bpc: c_int,
}

/// Prefix of `Dav1dSequenceHeader` covering all public color/layout fields.
#[repr(C)]
pub struct Dav1dSequenceHeaderHead {
    pub profile: u8,
    pub max_width: c_int,
    pub max_height: c_int,
    pub layout: c_int,
    pub pri: c_int,
    pub trc: c_int,
    pub mtrx: c_int,
    pub chr: c_int,
    pub hbd: u8,
    pub color_range: u8,
}

/// Prefix of `Dav1dFrameHeader` up to `frame_type`, `width[2]`, `height`.
/// (`Dav1dFilmGrainData` + `present`/`update` occupies bytes 0..232 in API v7.)
#[repr(C)]
pub struct Dav1dFrameHeaderHead {
    pub _film_grain_pad: [u64; 29], // 232 bytes (align 8)
    pub frame_type: c_int,
    pub width: [c_int; 2],
    pub height: c_int,
}

/// ABI-exact mirror of `Dav1dPicture` (dav1d API v7, 272 bytes on 64-bit).
#[repr(C)]
pub struct Dav1dPicture {
    pub seq_hdr: *const Dav1dSequenceHeaderHead,
    pub frame_hdr: *const Dav1dFrameHeaderHead,
    pub data: [*mut c_void; 3],
    pub stride: [isize; 2],
    pub p: Dav1dPictureParameters,
    pub m: Dav1dDataProps,
    pub content_light: *mut c_void,
    pub mastering_display: *mut c_void,
    pub itut_t35: *mut c_void,
    pub n_itut_t35: usize,
    pub reserved: [usize; 4],
    pub frame_hdr_ref: *mut Dav1dRef,
    pub seq_hdr_ref: *mut Dav1dRef,
    pub content_light_ref: *mut Dav1dRef,
    pub mastering_display_ref: *mut Dav1dRef,
    pub itut_t35_ref: *mut Dav1dRef,
    pub reserved_ref: [usize; 4],
    pub ref_ptr: *mut Dav1dRef,
    pub allocator_data: *mut c_void,
}

// Compile-time ABI layout checks against dav1d API v7 (64-bit targets).
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<Dav1dSettings>() == 96);
    assert!(offset_of!(Dav1dSettings, allocator) == 24);
    assert!(offset_of!(Dav1dSettings, logger) == 48);
    assert!(offset_of!(Dav1dSettings, reserved) == 80);
    assert!(size_of::<Dav1dDataProps>() == 48);
    assert!(size_of::<Dav1dData>() == 72);
    assert!(offset_of!(Dav1dData, m) == 24);
    assert!(size_of::<Dav1dPicture>() == 272);
    assert!(offset_of!(Dav1dPicture, data) == 16);
    assert!(offset_of!(Dav1dPicture, stride) == 40);
    assert!(offset_of!(Dav1dPicture, p) == 56);
    assert!(offset_of!(Dav1dPicture, m) == 72);
    assert!(offset_of!(Dav1dSequenceHeaderHead, color_range) == 33);
    assert!(offset_of!(Dav1dFrameHeaderHead, frame_type) == 232);
    assert!(offset_of!(Dav1dFrameHeaderHead, width) == 236);
    assert!(offset_of!(Dav1dFrameHeaderHead, height) == 244);
};

type FnVersion = unsafe extern "C" fn() -> *const c_char;
type FnVersionApi = unsafe extern "C" fn() -> c_uint;
type FnDefaultSettings = unsafe extern "C" fn(*mut Dav1dSettings);
type FnOpen = unsafe extern "C" fn(*mut *mut Dav1dContext, *const Dav1dSettings) -> c_int;
type FnClose = unsafe extern "C" fn(*mut *mut Dav1dContext);
type FnFlush = unsafe extern "C" fn(*mut Dav1dContext);
type FnDataCreate = unsafe extern "C" fn(*mut Dav1dData, usize) -> *mut u8;
type FnDataUnref = unsafe extern "C" fn(*mut Dav1dData);
type FnSendData = unsafe extern "C" fn(*mut Dav1dContext, *mut Dav1dData) -> c_int;
type FnGetPicture = unsafe extern "C" fn(*mut Dav1dContext, *mut Dav1dPicture) -> c_int;
type FnPictureUnref = unsafe extern "C" fn(*mut Dav1dPicture);

struct Dav1dApi {
    _handle: *mut c_void,
    version_ptr: *const c_char,
    api_version: u32,
    default_settings: FnDefaultSettings,
    open: FnOpen,
    close: FnClose,
    flush: FnFlush,
    data_create: FnDataCreate,
    data_unref: FnDataUnref,
    send_data: FnSendData,
    get_picture: FnGetPicture,
    picture_unref: FnPictureUnref,
}

unsafe impl Send for Dav1dApi {}
unsafe impl Sync for Dav1dApi {}

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
fn load_dav1d() -> std::result::Result<Dav1dApi, String> {
    #[cfg(target_os = "macos")]
    const CANDIDATES: &[&[u8]] = &[
        b"libdav1d.7.dylib\0",
        b"libdav1d.dylib\0",
        b"/opt/homebrew/lib/libdav1d.7.dylib\0",
        b"/opt/homebrew/lib/libdav1d.dylib\0",
        b"/usr/local/lib/libdav1d.7.dylib\0",
        b"/usr/local/lib/libdav1d.dylib\0",
    ];
    #[cfg(not(target_os = "macos"))]
    const CANDIDATES: &[&[u8]] = &[b"libdav1d.so.7\0", b"libdav1d.so\0"];

    const RTLD_NOW: c_int = 2;

    let mut handle = ptr::null_mut();
    for cand in CANDIDATES {
        let h = unsafe { dlopen(cand.as_ptr().cast(), RTLD_NOW) };
        if !h.is_null() {
            handle = h;
            break;
        }
    }
    if handle.is_null() {
        return Err("failed to dlopen system libdav1d (API v7)".into());
    }

    unsafe fn sym<T>(handle: *mut c_void, name: &[u8]) -> std::result::Result<T, String> {
        let p = unsafe { dlsym(handle, name.as_ptr().cast()) };
        if p.is_null() {
            let s = String::from_utf8_lossy(&name[..name.len() - 1]);
            return Err(format!("missing libdav1d symbol '{s}'"));
        }
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }

    unsafe {
        let version_fn: FnVersion = sym(handle, b"dav1d_version\0")?;
        let version_api_fn: FnVersionApi = sym(handle, b"dav1d_version_api\0")?;
        let version_ptr = version_fn();
        if version_ptr.is_null() {
            return Err("dav1d_version() returned null".into());
        }
        let api_version = version_api_fn();
        let major = (api_version >> 16) & 0xff;
        if major != 7 {
            return Err(format!(
                "unsupported libdav1d API major version {major} (expected 7)"
            ));
        }
        Ok(Dav1dApi {
            _handle: handle,
            version_ptr,
            api_version,
            default_settings: sym(handle, b"dav1d_default_settings\0")?,
            open: sym(handle, b"dav1d_open\0")?,
            close: sym(handle, b"dav1d_close\0")?,
            flush: sym(handle, b"dav1d_flush\0")?,
            data_create: sym(handle, b"dav1d_data_create\0")?,
            data_unref: sym(handle, b"dav1d_data_unref\0")?,
            send_data: sym(handle, b"dav1d_send_data\0")?,
            get_picture: sym(handle, b"dav1d_get_picture\0")?,
            picture_unref: sym(handle, b"dav1d_picture_unref\0")?,
        })
    }
}

#[cfg(not(unix))]
fn load_dav1d() -> std::result::Result<Dav1dApi, String> {
    Err("dynamic libdav1d FFI loader requires Unix dlopen".into())
}

static DAV1D: OnceLock<std::result::Result<Dav1dApi, String>> = OnceLock::new();

fn api() -> Result<&'static Dav1dApi> {
    DAV1D
        .get_or_init(load_dav1d)
        .as_ref()
        .map_err(|e| Error::Unsupported(e.clone()))
}

/// Version string of the dynamically loaded `libdav1d` library.
pub fn dav1d_version() -> Result<&'static str> {
    let d = api()?;
    let cstr = unsafe { CStr::from_ptr(d.version_ptr) };
    cstr.to_str()
        .map_err(|_| Error::InvalidData("non-UTF8 dav1d version".into()))
}

/// Numeric API version (`0x00XXYYZZ`) of the dynamically loaded `libdav1d`.
pub fn dav1d_version_api() -> Result<u32> {
    Ok(api()?.api_version)
}

/// Safe RAII wrapper around a `Dav1dContext` instance.
pub struct Dav1dSession {
    api: &'static Dav1dApi,
    ctx: *mut Dav1dContext,
    pending: Dav1dData,
}

unsafe impl Send for Dav1dSession {}

impl Dav1dSession {
    /// Open a new `libdav1d` decoder session.
    pub fn open(n_threads: i32, max_frame_delay: i32, apply_grain: bool) -> Result<Self> {
        let api = api()?;
        let mut settings = MaybeUninit::<Dav1dSettings>::zeroed();
        unsafe {
            (api.default_settings)(settings.as_mut_ptr());
        }
        let mut settings = unsafe { settings.assume_init() };
        settings.n_threads = n_threads.max(0);
        settings.max_frame_delay = max_frame_delay.max(0);
        settings.apply_grain = i32::from(apply_grain);
        settings.logger.callback = None;
        settings.logger.cookie = ptr::null_mut();

        let mut ctx: *mut Dav1dContext = ptr::null_mut();
        let rc = unsafe { (api.open)(&mut ctx, &settings) };
        if rc < 0 || ctx.is_null() {
            return Err(Error::InvalidData(format!("dav1d_open failed ({rc})")));
        }
        let pending = unsafe { MaybeUninit::<Dav1dData>::zeroed().assume_init() };
        Ok(Self { api, ctx, pending })
    }

    /// Flush internal decoder state and drop any buffered packet data.
    pub fn flush(&mut self) {
        unsafe {
            if !self.pending.data.is_null() || self.pending.sz > 0 {
                (self.api.data_unref)(&mut self.pending);
            }
            (self.api.flush)(self.ctx);
        }
    }

    /// Submit an encoded AV1 packet and collect all pictures currently ready.
    pub fn send_packet(
        &mut self,
        bytes: &[u8],
        pts: i64,
        duration: i64,
        out: &mut Vec<Frame>,
    ) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        unsafe {
            if !self.pending.data.is_null() || self.pending.sz > 0 {
                (self.api.data_unref)(&mut self.pending);
            }
            let dst = (self.api.data_create)(&mut self.pending, bytes.len());
            if dst.is_null() {
                return Err(Error::InvalidData("dav1d_data_create failed".into()));
            }
            ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            self.pending.m.timestamp = if pts == NOPTS { i64::MIN } else { pts };
            self.pending.m.duration = duration;
        }

        // Standard dav1d send/get pump (see `dav1d.h` usage loop).
        loop {
            let rc = unsafe { (self.api.send_data)(self.ctx, &mut self.pending) };
            if rc < 0 && rc != ERR_EAGAIN {
                unsafe {
                    (self.api.data_unref)(&mut self.pending);
                }
                return Err(Error::InvalidData(format!("dav1d_send_data failed ({rc})")));
            }
            while let Some(frame) = self.poll_picture()? {
                out.push(frame);
            }
            if self.pending.sz == 0 {
                break;
            }
        }
        Ok(())
    }

    /// Drain all remaining delayed pictures at EOF.
    pub fn drain(&mut self, out: &mut Vec<Frame>) -> Result<()> {
        while let Some(frame) = self.poll_picture()? {
            out.push(frame);
        }
        Ok(())
    }

    fn poll_picture(&mut self) -> Result<Option<Frame>> {
        let mut pic = MaybeUninit::<Dav1dPicture>::zeroed();
        let rc = unsafe { (self.api.get_picture)(self.ctx, pic.as_mut_ptr()) };
        if rc == ERR_EAGAIN {
            return Ok(None);
        }
        if rc < 0 {
            return Err(Error::InvalidData(format!(
                "dav1d_get_picture failed ({rc})"
            )));
        }
        let mut pic = unsafe { pic.assume_init() };
        let res = picture_to_frame(&pic);
        unsafe {
            (self.api.picture_unref)(&mut pic);
        }
        res.map(Some)
    }
}

impl Drop for Dav1dSession {
    fn drop(&mut self) {
        unsafe {
            if !self.pending.data.is_null() || self.pending.sz > 0 {
                (self.api.data_unref)(&mut self.pending);
            }
            if !self.ctx.is_null() {
                (self.api.close)(&mut self.ctx);
            }
        }
    }
}

fn picture_to_frame(pic: &Dav1dPicture) -> Result<Frame> {
    let w = pic.p.w.max(0) as u32;
    let h = pic.p.h.max(0) as u32;
    let bpc = pic.p.bpc;
    let seq = unsafe { pic.seq_hdr.as_ref() };
    let fh = unsafe { pic.frame_hdr.as_ref() };

    let is_rgb = seq.is_some_and(|s| s.mtrx == DAV1D_MC_IDENTITY);
    let pix_fmt = match (pic.p.layout, bpc) {
        (DAV1D_PIXEL_LAYOUT_I400, 8) => PixelFormat::Gray8,
        (DAV1D_PIXEL_LAYOUT_I420, 8) => PixelFormat::Yuv420p,
        (DAV1D_PIXEL_LAYOUT_I420, 10) => PixelFormat::Yuv420p10le,
        (DAV1D_PIXEL_LAYOUT_I422, 8) => PixelFormat::Yuv422p,
        (DAV1D_PIXEL_LAYOUT_I422, 10) => PixelFormat::Yuv422p10le,
        (DAV1D_PIXEL_LAYOUT_I444, 8) if is_rgb => PixelFormat::Gbrp,
        (DAV1D_PIXEL_LAYOUT_I444, 8) => PixelFormat::Yuv444p,
        (DAV1D_PIXEL_LAYOUT_I444, 10) => PixelFormat::Yuv444p10le,
        (layout, bits) => {
            return Err(Error::Unsupported(format!(
                "unsupported AV1 picture layout={layout} bpc={bits}"
            )));
        }
    };

    let mut frame = Frame::alloc(pix_fmt, w, h)?;
    let sample_bytes = if bpc > 8 { 2usize } else { 1usize };
    let (cw, ch, n_planes) = match pic.p.layout {
        DAV1D_PIXEL_LAYOUT_I400 => (0usize, 0usize, 1usize),
        DAV1D_PIXEL_LAYOUT_I420 => ((w as usize).div_ceil(2), (h as usize).div_ceil(2), 3),
        DAV1D_PIXEL_LAYOUT_I422 => ((w as usize).div_ceil(2), h as usize, 3),
        DAV1D_PIXEL_LAYOUT_I444 => (w as usize, h as usize, 3),
        _ => unreachable!(),
    };

    // Copy Y plane
    let ls0 = frame.linesize(0);
    copy_plane_from_raw(
        pic.data[0].cast::<u8>(),
        pic.stride[0],
        frame.plane_mut(0),
        ls0,
        w as usize * sample_bytes,
        h as usize,
    );
    if n_planes == 3 {
        let ls1 = frame.linesize(1);
        copy_plane_from_raw(
            pic.data[1].cast::<u8>(),
            pic.stride[1],
            frame.plane_mut(1),
            ls1,
            cw * sample_bytes,
            ch,
        );
        let ls2 = frame.linesize(2);
        copy_plane_from_raw(
            pic.data[2].cast::<u8>(),
            pic.stride[1],
            frame.plane_mut(2),
            ls2,
            cw * sample_bytes,
            ch,
        );
    }

    frame.pts = if pic.m.timestamp == i64::MIN {
        NOPTS
    } else {
        pic.m.timestamp
    };
    frame.duration = pic.m.duration;

    if let Some(s) = seq {
        frame.color_primaries = ColorPrimaries::from_av(s.pri as u8);
        frame.color_trc = ColorTrc::from_av(s.trc as u8);
        frame.color_space = ColorSpace::from_av(s.mtrx as u8);
        frame.color_range = if s.color_range != 0 {
            ColorRange::Jpeg
        } else {
            ColorRange::Mpeg
        };
        frame.chroma_location = match s.chr {
            DAV1D_CHR_VERTICAL => ChromaLocation::Left,
            DAV1D_CHR_COLOCATED => ChromaLocation::TopLeft,
            _ => ChromaLocation::Unspecified,
        };
    }

    if let Some(f) = fh {
        if f.frame_type == DAV1D_FRAME_TYPE_KEY {
            frame.flags = frame.flags.union(FrameFlags::KEY);
        }
        frame.pict_type = match f.frame_type {
            DAV1D_FRAME_TYPE_KEY | DAV1D_FRAME_TYPE_INTRA => PictureType::I,
            DAV1D_FRAME_TYPE_INTER | DAV1D_FRAME_TYPE_SWITCH => PictureType::P,
            _ => PictureType::None,
        };
    }

    Ok(frame)
}

fn copy_plane_from_raw(
    src: *const u8,
    src_stride: isize,
    dst: &mut [u8],
    dst_stride: usize,
    row_bytes: usize,
    rows: usize,
) {
    if src.is_null() || row_bytes == 0 || rows == 0 {
        return;
    }
    for y in 0..rows {
        unsafe {
            let s = src.offset(y as isize * src_stride);
            let d = dst.as_mut_ptr().add(y * dst_stride);
            ptr::copy_nonoverlapping(s, d, row_bytes);
        }
    }
}
