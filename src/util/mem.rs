//! `libavutil/mem.{h,c}` — 64-byte SIMD-aligned heap allocator (`av_malloc`,
//! `av_mallocz`, `av_realloc`, `av_free`, `av_freep`) plus a safe Rust
//! `AlignedBuf<T>` container guaranteed to be aligned to `AV_SIMD_ALIGN` (64B)
//! for AVX-512 / AVX2 / SSE2 / ARM64 NEON vector loads and stores.

use std::{
    alloc::{Layout, alloc, alloc_zeroed, dealloc},
    ffi::c_void,
    ops::{Deref, DerefMut},
    ptr::NonNull,
};

/// Maximum alignment required by FFmpeg SIMD kernels (`FFmpeg/libavutil/mem.c`:
/// 64 bytes covers AVX-512, AVX2, SSE2, and ARM64 NEON/SVE cache lines).
pub const AV_SIMD_ALIGN: usize = 64;

/// Upper bound matching FFmpeg's default `max_alloc_size = INT_MAX`.
const MAX_ALLOC_SIZE: usize = i32::MAX as usize;

/// Header stored immediately before the aligned user pointer returned by
/// `av_malloc` / `av_mallocz` so `av_free` knows the original base pointer
/// and layout without relying on platform `malloc_usable_size`.
#[repr(C)]
struct AllocHeader {
    magic: u64,
    base: *mut u8,
    total_size: usize,
    user_size: usize,
}

const ALLOC_MAGIC: u64 = 0x4646_4D50_4547_5253; // "FFMPEGRS"

/// `av_malloc` (`libavutil/mem.c:83`) — allocate `size` bytes aligned to 64B.
///
/// # Safety
/// The returned pointer must eventually be released via [`av_free`] or
/// [`av_freep`]. Returns null if `size > MAX_ALLOC_SIZE` or allocation fails.
pub unsafe fn av_malloc(size: usize) -> *mut c_void {
    unsafe { av_malloc_impl(size, false) }
}

/// `av_mallocz` (`libavutil/mem.c:254`) — zero-initialized 64B-aligned allocation.
///
/// # Safety
/// Same ownership rules as [`av_malloc`].
pub unsafe fn av_mallocz(size: usize) -> *mut c_void {
    unsafe { av_malloc_impl(size, true) }
}

unsafe fn av_malloc_impl(size: usize, zeroed: bool) -> *mut c_void {
    if size > MAX_ALLOC_SIZE {
        return std::ptr::null_mut();
    }
    let user_size = size.max(1);
    let hdr_size = std::mem::size_of::<AllocHeader>();
    // Reserve enough space for the header + up to AV_SIMD_ALIGN alignment padding.
    let Some(total_size) = user_size
        .checked_add(hdr_size)
        .and_then(|n| n.checked_add(AV_SIMD_ALIGN))
    else {
        return std::ptr::null_mut();
    };
    let Ok(layout) = Layout::from_size_align(total_size, AV_SIMD_ALIGN) else {
        return std::ptr::null_mut();
    };
    let base = unsafe {
        if zeroed {
            alloc_zeroed(layout)
        } else {
            alloc(layout)
        }
    };
    if base.is_null() {
        return std::ptr::null_mut();
    }
    // `base` is already AV_SIMD_ALIGN-aligned; place user data at `base + AV_SIMD_ALIGN`
    // and store the header immediately preceding it.
    let user_ptr = unsafe { base.add(AV_SIMD_ALIGN) };
    let hdr_ptr = unsafe { user_ptr.sub(hdr_size).cast::<AllocHeader>() };
    unsafe {
        hdr_ptr.write(AllocHeader {
            magic: ALLOC_MAGIC,
            base,
            total_size,
            user_size,
        });
    }
    user_ptr.cast::<c_void>()
}

/// `av_free` (`libavutil/mem.c:236`) — release a pointer obtained from
/// [`av_malloc`], [`av_mallocz`], or [`av_realloc`]. Null is a no-op.
///
/// # Safety
/// `ptr` must be null or a live pointer returned by [`av_malloc`]/[`av_mallocz`]/[`av_realloc`].
pub unsafe fn av_free(ptr: *mut c_void) {
    if ptr.is_null() {
        return;
    }
    let hdr_size = std::mem::size_of::<AllocHeader>();
    let hdr_ptr = unsafe { ptr.cast::<u8>().sub(hdr_size).cast::<AllocHeader>() };
    let hdr = unsafe { hdr_ptr.read() };
    debug_assert_eq!(
        hdr.magic, ALLOC_MAGIC,
        "av_free called on corrupt/foreign pointer"
    );
    if hdr.magic != ALLOC_MAGIC {
        return;
    }
    if let Ok(layout) = Layout::from_size_align(hdr.total_size, AV_SIMD_ALIGN) {
        unsafe { dealloc(hdr.base, layout) };
    }
}

/// `av_freep` (`libavutil/mem.c:244`) — free `*arg` and set `*arg = NULL`.
///
/// # Safety
/// `arg` must be null or point to a valid `*mut c_void` obtained from `av_malloc*`.
pub unsafe fn av_freep(arg: *mut *mut c_void) {
    if arg.is_null() {
        return;
    }
    let ptr = unsafe { *arg };
    unsafe {
        *arg = std::ptr::null_mut();
        av_free(ptr);
    }
}

/// `av_realloc` (`libavutil/mem.c:127`) — resize a 64B-aligned allocation.
///
/// # Safety
/// `ptr` must be null or a live pointer from `av_malloc*`.
pub unsafe fn av_realloc(ptr: *mut c_void, size: usize) -> *mut c_void {
    if ptr.is_null() {
        return unsafe { av_malloc(size) };
    }
    if size == 0 {
        unsafe { av_free(ptr) };
        return std::ptr::null_mut();
    }
    let hdr_size = std::mem::size_of::<AllocHeader>();
    let old_hdr = unsafe { ptr.cast::<u8>().sub(hdr_size).cast::<AllocHeader>().read() };
    if old_hdr.magic != ALLOC_MAGIC {
        return std::ptr::null_mut();
    }
    let new_ptr = unsafe { av_malloc(size) };
    if new_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let copy_len = old_hdr.user_size.min(size);
    unsafe {
        std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), new_ptr.cast::<u8>(), copy_len);
        av_free(ptr);
    }
    new_ptr
}

/// Safe Rust 64-byte SIMD-aligned buffer backed by `std::alloc`.
pub struct AlignedBuf<T: Copy> {
    ptr: NonNull<T>,
    len: usize,
    layout: Layout,
}

unsafe impl<T: Copy + Send> Send for AlignedBuf<T> {}
unsafe impl<T: Copy + Sync> Sync for AlignedBuf<T> {}

impl<T: Copy + Default> AlignedBuf<T> {
    /// Allocate `len` default-initialized elements aligned to `AV_SIMD_ALIGN` (64 bytes).
    pub fn zeroed(len: usize) -> Self {
        let elem_size = std::mem::size_of::<T>().max(1);
        let align = AV_SIMD_ALIGN.max(std::mem::align_of::<T>());
        let bytes = len
            .max(1)
            .checked_mul(elem_size)
            .expect("AlignedBuf size overflow");
        let layout = Layout::from_size_align(bytes, align).expect("invalid AlignedBuf layout");
        let raw = unsafe { alloc_zeroed(layout) }.cast::<T>();
        let ptr = NonNull::new(raw).expect("AlignedBuf allocation failed");
        Self { ptr, len, layout }
    }

    pub fn from_slice(src: &[T]) -> Self {
        let mut buf = Self::zeroed(src.len());
        buf.as_mut_slice().copy_from_slice(src);
        buf
    }
}

impl<T: Copy> AlignedBuf<T> {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Copy> Deref for AlignedBuf<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy> DerefMut for AlignedBuf<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Copy> Drop for AlignedBuf<T> {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr.as_ptr().cast::<u8>(), self.layout) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn av_malloc_alignment_and_realloc() {
        unsafe {
            let mut p = av_mallocz(1024);
            assert!(!p.is_null());
            assert_eq!((p as usize) % AV_SIMD_ALIGN, 0);
            let slice = std::slice::from_raw_parts_mut(p.cast::<u8>(), 1024);
            assert!(slice.iter().all(|&b| b == 0));
            for (i, b) in slice.iter_mut().enumerate() {
                *b = (i & 0xFF) as u8;
            }
            p = av_realloc(p, 4096);
            assert!(!p.is_null());
            assert_eq!((p as usize) % AV_SIMD_ALIGN, 0);
            let slice2 = std::slice::from_raw_parts(p.cast::<u8>(), 1024);
            assert!(
                slice2
                    .iter()
                    .enumerate()
                    .all(|(i, &b)| b == (i & 0xFF) as u8)
            );
            av_freep(&mut p);
            assert!(p.is_null());
        }
    }

    #[test]
    fn aligned_buf_is_64_byte_aligned() {
        let buf = AlignedBuf::<f32>::zeroed(257);
        assert_eq!((buf.as_ptr() as usize) % AV_SIMD_ALIGN, 0);
        assert_eq!(buf.len(), 257);
    }
}
