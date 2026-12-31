//! Runtime `dlopen`/`dlsym` FFI bindings to system `zlib` (`libz.1.dylib` on
//! macOS, `libz.so.1` / `libz.so` on Linux).
//!
//! Avoids any Cargo dependency on `flate2`/`libz-sys` while calling the real
//! C `zlib` ABI (`z_stream`, `inflateInit_`, `inflate`, `inflateReset`,
//! `inflateEnd`, `deflateInit_`, `deflate`, `deflateReset`, `deflateEnd`,
//! `deflateBound`, `crc32`) dynamically at runtime.

use std::{
    ffi::{CStr, c_char, c_int, c_uint, c_ulong, c_void},
    mem::MaybeUninit,
    ptr,
    sync::OnceLock,
};

use crate::fferror::{Error, Result};

pub const Z_NO_FLUSH: c_int = 0;
pub const Z_PARTIAL_FLUSH: c_int = 1;
pub const Z_FINISH: c_int = 4;

pub const Z_OK: c_int = 0;
pub const Z_STREAM_END: c_int = 1;
pub const Z_BUF_ERROR: c_int = -5;

pub const Z_DEFAULT_COMPRESSION: c_int = -1;

/// ABI-identical mirror of `struct z_stream_s` (`<zlib.h>`).
#[repr(C)]
pub struct ZStream {
    pub next_in: *const u8,
    pub avail_in: c_uint,
    pub total_in: c_ulong,
    pub next_out: *mut u8,
    pub avail_out: c_uint,
    pub total_out: c_ulong,
    pub msg: *const c_char,
    pub state: *mut c_void,
    pub zalloc: *const c_void,
    pub zfree: *const c_void,
    pub opaque: *mut c_void,
    pub data_type: c_int,
    pub adler: c_ulong,
    pub reserved: c_ulong,
}

type FnZlibVersion = unsafe extern "C" fn() -> *const c_char;
type FnInflateInit = unsafe extern "C" fn(*mut ZStream, *const c_char, c_int) -> c_int;
type FnInflate = unsafe extern "C" fn(*mut ZStream, c_int) -> c_int;
type FnInflateReset = unsafe extern "C" fn(*mut ZStream) -> c_int;
type FnInflateEnd = unsafe extern "C" fn(*mut ZStream) -> c_int;
type FnDeflateInit = unsafe extern "C" fn(*mut ZStream, c_int, *const c_char, c_int) -> c_int;
type FnDeflate = unsafe extern "C" fn(*mut ZStream, c_int) -> c_int;
type FnDeflateReset = unsafe extern "C" fn(*mut ZStream) -> c_int;
type FnDeflateEnd = unsafe extern "C" fn(*mut ZStream) -> c_int;
type FnDeflateBound = unsafe extern "C" fn(*mut ZStream, c_ulong) -> c_ulong;
type FnCrc32 = unsafe extern "C" fn(c_ulong, *const u8, c_uint) -> c_ulong;

struct ZlibApi {
    _handle: *mut c_void,
    version_ptr: *const c_char,
    inflate_init: FnInflateInit,
    inflate: FnInflate,
    inflate_reset: FnInflateReset,
    inflate_end: FnInflateEnd,
    deflate_init: FnDeflateInit,
    deflate: FnDeflate,
    deflate_reset: FnDeflateReset,
    deflate_end: FnDeflateEnd,
    deflate_bound: FnDeflateBound,
    crc32: FnCrc32,
}

// Function pointers and library handle are immutable for process lifetime.
unsafe impl Send for ZlibApi {}
unsafe impl Sync for ZlibApi {}

#[cfg(unix)]
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

#[cfg(unix)]
fn load_zlib() -> std::result::Result<ZlibApi, String> {
    #[cfg(target_os = "macos")]
    const CANDIDATES: &[&[u8]] = &[
        b"libz.1.dylib\0",
        b"libz.dylib\0",
        b"/usr/lib/libz.1.dylib\0",
    ];
    #[cfg(not(target_os = "macos"))]
    const CANDIDATES: &[&[u8]] = &[b"libz.so.1\0", b"libz.so\0"];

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
        return Err("failed to dlopen system zlib".into());
    }

    unsafe fn sym<T>(handle: *mut c_void, name: &[u8]) -> std::result::Result<T, String> {
        let p = unsafe { dlsym(handle, name.as_ptr().cast()) };
        if p.is_null() {
            let s = String::from_utf8_lossy(&name[..name.len() - 1]);
            return Err(format!("missing zlib symbol '{s}'"));
        }
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&p) })
    }

    unsafe {
        let zlib_version: FnZlibVersion = sym(handle, b"zlibVersion\0")?;
        let version_ptr = zlib_version();
        if version_ptr.is_null() {
            return Err("zlibVersion() returned null".into());
        }
        Ok(ZlibApi {
            _handle: handle,
            version_ptr,
            inflate_init: sym(handle, b"inflateInit_\0")?,
            inflate: sym(handle, b"inflate\0")?,
            inflate_reset: sym(handle, b"inflateReset\0")?,
            inflate_end: sym(handle, b"inflateEnd\0")?,
            deflate_init: sym(handle, b"deflateInit_\0")?,
            deflate: sym(handle, b"deflate\0")?,
            deflate_reset: sym(handle, b"deflateReset\0")?,
            deflate_end: sym(handle, b"deflateEnd\0")?,
            deflate_bound: sym(handle, b"deflateBound\0")?,
            crc32: sym(handle, b"crc32\0")?,
        })
    }
}

static ZLIB: OnceLock<std::result::Result<ZlibApi, String>> = OnceLock::new();

fn api() -> Result<&'static ZlibApi> {
    ZLIB.get_or_init(load_zlib)
        .as_ref()
        .map_err(|e| Error::Unsupported(e.clone()))
}

/// Version string of the dynamically loaded system `zlib` library.
pub fn zlib_version() -> Result<&'static str> {
    let z = api()?;
    let cstr = unsafe { CStr::from_ptr(z.version_ptr) };
    cstr.to_str()
        .map_err(|_| Error::InvalidData("non-UTF8 zlib version".into()))
}

/// IEEE CRC-32 via dynamically loaded `zlib::crc32`.
pub fn zlib_crc32(crc: u32, data: &[u8]) -> Result<u32> {
    let z = api()?;
    let mut acc = crc as c_ulong;
    let mut rem = data;
    while !rem.is_empty() {
        let take = rem.len().min(u32::MAX as usize);
        acc = unsafe { (z.crc32)(acc, rem.as_ptr(), take as c_uint) };
        rem = &rem[take..];
    }
    Ok(acc as u32)
}

/// Streaming zlib inflater (`z_stream` + `inflateInit_` / `inflate` / `inflateEnd`).
pub struct ZlibInflater {
    api: &'static ZlibApi,
    stream: Box<ZStream>,
}

impl ZlibInflater {
    pub fn new() -> Result<Self> {
        let z = api()?;
        let mut stream: Box<ZStream> = Box::new(unsafe { MaybeUninit::zeroed().assume_init() });
        let ret = unsafe {
            (z.inflate_init)(
                &mut *stream,
                z.version_ptr,
                std::mem::size_of::<ZStream>() as c_int,
            )
        };
        if ret != Z_OK {
            return Err(Error::InvalidData(format!(
                "zlib inflateInit failed ({ret})"
            )));
        }
        Ok(Self { api: z, stream })
    }

    pub fn reset(&mut self) -> Result<()> {
        let ret = unsafe { (self.api.inflate_reset)(&mut *self.stream) };
        if ret != Z_OK {
            return Err(Error::InvalidData(format!(
                "zlib inflateReset failed ({ret})"
            )));
        }
        Ok(())
    }

    /// Inflate as much of `input` into `output` as possible.
    /// Returns `(consumed_in, produced_out, stream_ended)`.
    pub fn inflate_chunk(
        &mut self,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<(usize, usize, bool)> {
        let in_len = input.len().min(u32::MAX as usize);
        let out_len = output.len().min(u32::MAX as usize);
        self.stream.next_in = input.as_ptr();
        self.stream.avail_in = in_len as c_uint;
        self.stream.next_out = output.as_mut_ptr();
        self.stream.avail_out = out_len as c_uint;

        let ret = unsafe { (self.api.inflate)(&mut *self.stream, Z_PARTIAL_FLUSH) };
        let consumed = in_len - self.stream.avail_in as usize;
        let produced = out_len - self.stream.avail_out as usize;
        match ret {
            Z_OK => Ok((consumed, produced, false)),
            Z_STREAM_END => Ok((consumed, produced, true)),
            Z_BUF_ERROR => Ok((consumed, produced, false)),
            other => Err(Error::InvalidData(format!("zlib inflate failed ({other})"))),
        }
    }
}

impl Drop for ZlibInflater {
    fn drop(&mut self) {
        unsafe {
            (self.api.inflate_end)(&mut *self.stream);
        }
    }
}

/// Streaming zlib deflater (`z_stream` + `deflateInit_` / `deflate` / `deflateEnd`).
pub struct ZlibDeflater {
    api: &'static ZlibApi,
    stream: Box<ZStream>,
}

impl ZlibDeflater {
    pub fn new(level: i32) -> Result<Self> {
        let z = api()?;
        let mut stream: Box<ZStream> = Box::new(unsafe { MaybeUninit::zeroed().assume_init() });
        let ret = unsafe {
            (z.deflate_init)(
                &mut *stream,
                level as c_int,
                z.version_ptr,
                std::mem::size_of::<ZStream>() as c_int,
            )
        };
        if ret != Z_OK {
            return Err(Error::InvalidData(format!(
                "zlib deflateInit failed ({ret})"
            )));
        }
        Ok(Self { api: z, stream })
    }

    pub fn reset(&mut self) -> Result<()> {
        let ret = unsafe { (self.api.deflate_reset)(&mut *self.stream) };
        if ret != Z_OK {
            return Err(Error::InvalidData(format!(
                "zlib deflateReset failed ({ret})"
            )));
        }
        Ok(())
    }

    pub fn bound(&mut self, source_len: usize) -> usize {
        unsafe { (self.api.deflate_bound)(&mut *self.stream, source_len as c_ulong) as usize }
    }

    /// Deflate `input` into `output` with `flush` (`Z_NO_FLUSH` or `Z_FINISH`).
    /// Returns `(consumed_in, produced_out, stream_ended)`.
    pub fn deflate_chunk(
        &mut self,
        input: &[u8],
        output: &mut [u8],
        flush: c_int,
    ) -> Result<(usize, usize, bool)> {
        let in_len = input.len().min(u32::MAX as usize);
        let out_len = output.len().min(u32::MAX as usize);
        self.stream.next_in = if in_len > 0 {
            input.as_ptr()
        } else {
            ptr::null()
        };
        self.stream.avail_in = in_len as c_uint;
        self.stream.next_out = output.as_mut_ptr();
        self.stream.avail_out = out_len as c_uint;

        let ret = unsafe { (self.api.deflate)(&mut *self.stream, flush) };
        let consumed = in_len - self.stream.avail_in as usize;
        let produced = out_len - self.stream.avail_out as usize;
        match ret {
            Z_OK => Ok((consumed, produced, false)),
            Z_STREAM_END => Ok((consumed, produced, true)),
            Z_BUF_ERROR => Ok((consumed, produced, false)),
            other => Err(Error::InvalidData(format!("zlib deflate failed ({other})"))),
        }
    }
}

impl Drop for ZlibDeflater {
    fn drop(&mut self) {
        unsafe {
            (self.api.deflate_end)(&mut *self.stream);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlopen_zlib_deflate_inflate_and_crc() {
        let ver = zlib_version().unwrap();
        assert!(!ver.is_empty());

        // Known IEEE CRC-32 of "123456789" is 0xCBF43926.
        assert_eq!(zlib_crc32(0, b"123456789").unwrap(), 0xCBF4_3926);

        let src: Vec<u8> = (0..2048)
            .map(|i| ((i * 7 + (i >> 3)) & 0xFF) as u8)
            .collect();
        let mut def = ZlibDeflater::new(Z_DEFAULT_COMPRESSION).unwrap();
        let mut comp = vec![0u8; def.bound(src.len()) + 64];
        let (ci, po, done) = def.deflate_chunk(&src, &mut comp, Z_FINISH).unwrap();
        assert_eq!(ci, src.len());
        assert!(done);
        comp.truncate(po);

        let mut inf = ZlibInflater::new().unwrap();
        let mut decomp = vec![0u8; src.len()];
        let (ci2, po2, done2) = inf.inflate_chunk(&comp, &mut decomp).unwrap();
        assert_eq!(ci2, comp.len());
        assert_eq!(po2, src.len());
        assert!(done2);
        assert_eq!(decomp, src);
    }
}
